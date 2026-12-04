"""One independent experiment per GPU, with a shared configuration and work queue."""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def gpu_ids(value):
    result = [v.strip() for v in value.split(",")]
    if any(not v for v in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("GPU IDs must be nonempty and unique, e.g. 0,1,2,3")
    return result


def experiment_jobs(config, config_path, with_imagenet_c):
    jobs = []
    for seed, condition, architecture in itertools.product(config["seeds"], config["conditions"], config["architectures"]):
        command = [sys.executable, "-m", "loop_transformer", "suite", "--config", str(config_path),
                   "--architecture", architecture, "--condition", condition, "--seed", str(seed), "--resume"]
        if not with_imagenet_c:
            command.append("--skip-imagenet-c")
        jobs.append({"name": f"{condition}_{architecture}_seed{seed}", "command": command})
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate experiments in config")
    return jobs


def run_queue(jobs, devices, output, phase):
    """Only terminate processes started by this queue; preserve completed checkpoints."""
    output = Path(output)
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = deque(jobs)
    active = {}
    finished = []
    state_path = output / f"{phase}_queue.json"

    def record(status):
        write_json(state_path, {"status": status, "updated_at": datetime.now(timezone.utc).isoformat(),
                               "pending": [j["name"] for j in pending],
                               "active": [{"gpu": gpu, "name": job["name"], "pid": process.pid,
                                           "log": str(log_path)}
                                          for gpu, (process, handle, job, log_path) in active.items()],
                               "finished": finished})

    def stop_children():
        for process, _, _, _ in active.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 10
        for gpu, (process, handle, job, log_path) in list(active.items()):
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            handle.close()
            finished.append({"name": job["name"], "gpu": gpu, "returncode": process.returncode,
                             "stopped_by_launcher": True, "log": str(log_path)})
            del active[gpu]

    try:
        while pending or active:
            for gpu in devices:
                if gpu in active or not pending:
                    continue
                job = pending.popleft()
                log_path = logs / f"{phase}_{job['name']}.log"
                handle = log_path.open("a", buffering=1)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1",
                       "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
                handle.write(f"\nStart {datetime.now(timezone.utc).isoformat()} GPU={gpu}\n")
                try:
                    process = subprocess.Popen(job["command"], env=env, stdout=handle,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    handle.close()
                    raise
                active[gpu] = (process, handle, job, log_path)
                print(f"[{phase}] GPU {gpu}: {job['name']} (PID {process.pid}) -> {log_path}", flush=True)
                record("running")
            for gpu, (process, handle, job, log_path) in list(active.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                handle.close()
                del active[gpu]
                finished.append({"name": job["name"], "gpu": gpu, "returncode": returncode, "log": str(log_path)})
                record("running")
                if returncode:
                    raise RuntimeError(f"{job['name']} failed on GPU {gpu}; inspect {log_path}")
                print(f"[{phase}] GPU {gpu}: completed {job['name']}", flush=True)
            if active:
                time.sleep(0.2)
        record("complete")
    except BaseException as error:
        stop_children()
        record("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_bs512.json")
    parser.add_argument("--gpus", type=gpu_ids, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    parser.add_argument("--with-imagenet-c", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    jobs = experiment_jobs(config, args.config, args.with_imagenet_c)
    print(f"{len(jobs)} independent jobs on GPUs {','.join(args.gpus)}; "
          f"shared batch_size={config['batch_size']}, lr={config['lr']}, epochs={config['epochs']}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(job["name"])
        return
    if config["device"] != "cuda":
        raise ValueError("The parallel launcher requires device=cuda; each child sees exactly one GPU")
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A launcher already owns {output}")
        snapshot = output / "config.json"
        if snapshot.exists() and json.loads(snapshot.read_text()) != config:
            raise ValueError("Output directory contains a different protocol; use a new output path")
        write_json(snapshot, config)
        # Validate source availability once, before reserving four GPU workers.
        from .data import corruption_records, train_subset
        manifest = json.loads(Path(config["manifest"]).read_text())
        for n in config["samples_per_class"]:
            train_subset(manifest, n)
        if args.with_imagenet_c:
            for corruption in config["corruptions"]:
                for severity in range(1, 6):
                    corruption_records(config["corruption_root"], manifest["classes"], corruption, severity)
        else:
            print("ImageNet-C explicitly skipped; Gaussian, noise memorization and dynamics will run.", flush=True)

        def terminate(signum, frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            # One benchmark is pinned to each GPU, including baseline-128 timing.
            # Submit one job per GPU in the same order as devices; no extras to steal.
            benchmark_jobs = [{"name": f"gpu{i}", "command": [sys.executable, "-m", "loop_transformer.benchmark",
                               "--config", str(snapshot), "--output", str(output / f"benchmark_gpu{i}.json")]}
                              for i in range(len(args.gpus))]
            run_queue(benchmark_jobs, args.gpus, output, "benchmark")
            if args.benchmark_only:
                return
            jobs = experiment_jobs(config, snapshot, args.with_imagenet_c)
            run_queue(jobs, args.gpus, output, "experiments")
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped this launcher's workers. Run the same command to resume completed epochs.", flush=True)
        sys.exit(130)

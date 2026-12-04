"""Run the checkpoint diagnostics on four GPUs using the existing work queue."""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import sys

from loop_transformer.parallel import gpu_ids, run_queue, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/diagnostics.json")
    parser.add_argument("--gpus", type=gpu_ids, default="0,1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    output = Path(config["output"])
    snapshot = output / "config.json"
    jobs = []
    for condition, seed, architecture in itertools.product(config["conditions"], config["seeds"], config["architectures"]):
        source = Path(config["checkpoint_root"]) / f"n{config['n_per_class']}" / condition / architecture / f"seed{seed}"
        if not (source / "best.pt").exists():
            raise FileNotFoundError(source / "best.pt")
        jobs.append({"name": f"{condition}_{architecture}_seed{seed}",
                     "command": [sys.executable, "-m", "loop_transformer.diagnostics", "--config", str(snapshot), "--run-dir", str(source)]})
    print(f"{len(jobs)} checkpoint diagnostics; GPUs={args.gpus}; no backbone training", flush=True)
    if args.dry_run:
        print("\n".join(job["name"] for job in jobs))
        return
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with (output / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if snapshot.exists() and json.loads(snapshot.read_text()) != config:
            raise ValueError("Diagnostic protocol changed; use a new output directory")
        write_json(snapshot, config)
        def terminate(signum, frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            run_queue(jobs, args.gpus, output, "diagnostics")
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

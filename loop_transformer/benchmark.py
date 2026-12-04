"""Short real-data CUDA throughput and memory check; no experiment checkpoints."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import train_subset
from .engine import dataset, loader, save_json, setup
from .evaluate import dynamics
from .model import make_model


def benchmark(config, output):
    device = setup("cuda")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Benchmark worker must see exactly one GPU")
    manifest = json.loads(Path(config["manifest"]).read_text())
    records = train_subset(manifest, config["samples_per_class"][0])
    free, total = torch.cuda.mem_get_info()
    result = {"gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "name": torch.cuda.get_device_name(0),
              "free_memory_gib": free / 2**30, "total_memory_gib": total / 2**30,
              "selected_batch_size": config["batch_size"], "precision": "float32", "cases": [],
              "note": "One warm-up + three measured updates on real fixed-noise training data; not a convergence comparison."}
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}), flush=True)
    for batch_size in sorted({128, config["batch_size"]}):
        trial_config = {**config, "batch_size": batch_size}
        for architecture in config["architectures"]:
            model = make_model(config, architecture, 0, len(manifest["classes"])).to(device).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
            data = dataset(config, manifest, records, training=True, condition="fixed", sigma=config["sigma_train"], seed=0)
            batches = iter(loader(data, trial_config, shuffle=True, seed=0))
            measured_samples = 0
            started = None
            for step in range(4):
                if step == 1:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                x, y, _ = next(batches)
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss in GPU preflight")
                loss.backward()
                optimizer.step()
                if step:
                    measured_samples += len(y)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            row = {"architecture": architecture, "batch_size": batch_size,
                   "images_per_second": measured_samples / seconds, "measured_seconds": seconds,
                   "measured_samples": measured_samples, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
            result["cases"].append(row)
            print(json.dumps(row), flush=True)
            del batches, optimizer, model, loss, logits, x, y
            gc.collect()
            torch.cuda.empty_cache()
    # Also exercise the memory-heavy K=12 clean/noisy hidden-state evaluation.
    model = make_model(config, "tied4", 0, len(manifest["classes"])).to(device)
    data = dataset(config, manifest, records)
    batches = iter(loader(data, config))
    batch = next(batches)
    del batches
    torch.cuda.reset_peak_memory_stats()
    dynamics(model, [batch], device, config["dynamics_sigma"], 0, config["depths"], len(manifest["classes"]))
    torch.cuda.synchronize()
    result["dynamics_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    result["status"] = "passed"
    save_json(output, result)
    print(f"GPU preflight passed: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    benchmark(json.loads(Path(args.config).read_text()), args.output)

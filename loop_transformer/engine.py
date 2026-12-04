import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Images, train_subset
from .model import make_model


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def save_checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def setup(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process; refusing to silently run the experiment on CPU")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return torch.device(device)


def dataset(config, manifest, records, **kwargs):
    return Images(manifest["root"], records, config["image_size"], config["resize_size"], **kwargs)


def loader(data, config, shuffle=False, seed=0):
    return DataLoader(data, batch_size=config["batch_size"], shuffle=shuffle,
                      num_workers=config["workers"], pin_memory=config["device"].startswith("cuda"),
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def accuracy(model, batches, device):
    model.eval()
    count = correct = 0
    loss_sum = 0.0
    for x, y, _ in batches:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
        count += y.numel()
    if not count:
        raise ValueError("Empty evaluation split")
    return {"n": count, "accuracy": correct / count, "loss": loss_sum / count}


def run_dir(config, architecture, condition, seed, n):
    return Path(config["output"]) / f"n{n}" / condition / architecture / f"seed{seed}"


def train(config, architecture, condition, seed, n, resume=False):
    device = setup(config["device"])
    manifest = json.loads(Path(config["manifest"]).read_text())
    records = train_subset(manifest, n)
    directory = run_dir(config, architecture, condition, seed, n)
    directory.mkdir(parents=True, exist_ok=True)
    run = {"config": config, "architecture": architecture, "condition": condition,
           "seed": seed, "n_per_class": n, "num_classes": len(manifest["classes"])}
    model = make_model(config, architecture, seed, len(manifest["classes"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    last_path = directory / "last.pt"
    best_accuracy, start_epoch, history = -1.0, 0, []
    if last_path.exists():
        if not resume:
            raise FileExistsError(f"{last_path} exists; pass --resume")
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["run"] != run or json.loads((directory / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume configuration or data manifest differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_accuracy, start_epoch, history = state["best_accuracy"], state["epoch"] + 1, state["history"]
    else:
        if (directory / "run.json").exists():
            if json.loads((directory / "run.json").read_text()) != run:
                raise ValueError("Existing run metadata differs")
        save_json(directory / "run.json", run)
        save_json(directory / "manifest.json", manifest)
        save_json(directory / "environment.json", {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "deterministic_algorithms": True, "precision": "float32",
        })
    development = loader(dataset(config, manifest, manifest["splits"]["dev"]), config)
    steps_per_epoch = math.ceil(len(records) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    warmup_steps = steps_per_epoch * config["warmup_epochs"]
    print(json.dumps({"run": str(directory), "status": "training", "batch_size": config["batch_size"],
                      "steps_per_epoch": steps_per_epoch, "start_epoch": start_epoch + 1,
                      "epochs": config["epochs"]}), flush=True)
    for epoch in range(start_epoch, config["epochs"]):
        started = time.monotonic()
        data = dataset(config, manifest, records, training=True, condition=condition,
                       sigma=config["sigma_train"], seed=seed, epoch=epoch)
        model.train()
        total_loss = correct = count = 0
        for batch, (x, y, _) in enumerate(loader(data, config, shuffle=True, seed=seed + epoch * 1009)):
            step = epoch * steps_per_epoch + batch
            if step < warmup_steps:
                factor = (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
                factor = 0.5 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * factor
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch={epoch}, step={step}")
            loss.backward()
            optimizer.step()
            count += y.numel()
            correct += (logits.argmax(-1) == y).sum().item()
            total_loss += loss.item() * y.numel()
        train_seconds = time.monotonic() - started
        dev = accuracy(model, development, device)
        elapsed = time.monotonic() - started
        row = {"epoch": epoch + 1, "steps": (epoch + 1) * steps_per_epoch,
               "train_accuracy": correct / count, "train_loss": total_loss / count,
               "dev_accuracy": dev["accuracy"], "dev_loss": dev["loss"],
               "seconds": elapsed, "train_seconds": train_seconds,
               "dev_seconds": elapsed - train_seconds, "train_images_per_second": count / train_seconds}
        history.append(row)
        is_best = dev["accuracy"] > best_accuracy
        best_accuracy = max(best_accuracy, dev["accuracy"])
        state = {"run": run, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "best_accuracy": best_accuracy, "history": history}
        if is_best:
            save_checkpoint(directory / "best.pt", state)
        save_checkpoint(last_path, state)
        save_json(directory / "history.json", history)
        print(json.dumps({"run": str(directory), **row}), flush=True)
    return directory

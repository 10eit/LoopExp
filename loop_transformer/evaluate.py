"""Final testing, same-image noise memorization, and hidden-state dynamics."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Images, corruption_records, gaussian_batch, train_subset
from .engine import accuracy, dataset, loader, save_json, setup
from .model import make_model


def margin(logits, y):
    true = logits.gather(1, y[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, y[:, None], -torch.inf)
    return true - others.max(1).values


@torch.inference_mode()
def gaussian_accuracy(model, batches, device, sigma, seed, draw):
    model.eval()
    count = correct = 0
    total_loss = 0.0
    for x, y, ids in batches:
        x = gaussian_batch(x, ids, sigma, seed, 2000 + draw).to(device)
        y = y.to(device)
        logits = model(x)
        count += y.numel()
        correct += (logits.argmax(-1) == y).sum().item()
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
    return {"n": count, "accuracy": correct / count, "loss": total_loss / count}


@torch.inference_mode()
def dynamics(model, batches, device, sigma, seed, depths, num_classes):
    model.eval()
    max_depth = max(depths) if model.architecture == "tied4" else model.depth
    aggregates = defaultdict(lambda: defaultdict(float))
    feature_stats = {}
    total = 0
    delta = 1e-8
    for x, y, ids in batches:
        noisy = gaussian_batch(x, ids, sigma, seed, 4000).to(device)
        x, y = x.to(device), y.to(device)
        _, clean_states = model(x, depth=max_depth, return_states=True)
        _, noisy_states = model(noisy, depth=max_depth, return_states=True)
        baseline = (noisy_states[0] - clean_states[0]).flatten(1).norm(dim=1)
        total += len(y)
        for k, (clean, noisy) in enumerate(zip(clean_states, noisy_states)):
            norm = (noisy - clean).flatten(1).norm(dim=1)
            gain = norm / (baseline + delta)
            clean_logits, noisy_logits = model.readout(clean), model.readout(noisy)
            values = {"gain": gain, "perturbation_norm": norm,
                      "state_norm": clean.flatten(1).norm(dim=1),
                      "clean_margin": margin(clean_logits, y),
                      "noisy_margin": margin(noisy_logits, y),
                      "clean_accuracy": (clean_logits.argmax(-1) == y).float(),
                      "noisy_accuracy": (noisy_logits.argmax(-1) == y).float()}
            if k:
                values["relative_step"] = (clean - clean_states[k - 1]).flatten(1).norm(dim=1) / (
                    clean_states[k - 1].flatten(1).norm(dim=1) + delta)
            for key, value in values.items():
                aggregates[k][key] += value.double().sum().item()
            aggregates[k]["gain_square"] += gain.double().square().sum().item()
            # Class-conditioned moments measure retained class information and collapse.
            for name, state in (("clean", clean), ("noisy", noisy)):
                features = model.norm(state)[:, 0].double().cpu()
                key = (k, name)
                if key not in feature_stats:
                    feature_stats[key] = [torch.zeros(num_classes, features.shape[1], dtype=torch.double),
                                          torch.zeros(num_classes, dtype=torch.double),
                                          torch.zeros(num_classes, dtype=torch.double)]
                sums, squares, counts = feature_stats[key]
                sums.index_add_(0, y.cpu(), features)
                squares.index_add_(0, y.cpu(), features.square().sum(1))
                counts.index_add_(0, y.cpu(), torch.ones(len(y), dtype=torch.double))
    rows = []
    for k, sums in sorted(aggregates.items()):
        row = {"k": k, "n": total, "sigma": sigma,
               **{key: value / total for key, value in sums.items() if key != "gain_square"}}
        variance = max(0.0, (sums["gain_square"] - total * row["gain"] ** 2) / max(1, total - 1))
        row["gain_image_sem"] = (variance / total) ** 0.5
        for name in ("clean", "noisy"):
            sums_f, squares, counts = feature_stats[k, name]
            valid = counts > 0
            means = sums_f[valid] / counts[valid, None]
            overall = sums_f.sum(0) / total
            between = ((means - overall).square().sum(1) * counts[valid]).sum().item() / total
            within = max(0.0, (squares[valid] - sums_f[valid].square().sum(1) / counts[valid]).sum().item() / total)
            row[f"{name}_between_variance"] = between
            row[f"{name}_within_variance"] = within
            row[f"{name}_feature_variance"] = between + within
            row[f"{name}_fisher_ratio"] = between / (within + delta)
        rows.append(row)
    return rows


def evaluate(directory, skip_imagenet_c=False):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text())
    config = run["config"]
    device = setup(config["device"])
    manifest = json.loads((directory / "manifest.json").read_text())
    model = make_model(config, run["architecture"], run["seed"], run["num_classes"]).to(device)
    state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test = loader(dataset(config, manifest, manifest["splits"]["test"]), config)
    rows = []
    for sigma in config["sigmas"]:
        for draw in range(1 if sigma == 0 else config["fresh_draws"]):
            rows.append({"split": "test", "kind": "gaussian", "sigma": sigma, "draw": draw,
                         **gaussian_accuracy(model, test, device, sigma, run["seed"], draw)})
    training = train_subset(manifest, run["n_per_class"])
    # Memorization: same image, identical center crop, familiar versus unseen noise.
    for split, records in (("train", training), ("test", manifest["splits"]["test"])):
        conditions = [("clean", "clean", 0)]
        if split == "train" and run["condition"] == "fixed":
            conditions.append(("familiar", "fixed", 0))
        conditions.extend(("fresh", "fixed", 1000 + draw) for draw in range(config["fresh_draws"]))
        for kind, noise_condition, stream in conditions:
            data = dataset(config, manifest, records, condition=noise_condition,
                           sigma=config["sigma_train"], seed=run["seed"], stream=stream)
            rows.append({"split": split, "kind": kind, "draw": stream,
                         "sigma": 0 if kind == "clean" else config["sigma_train"],
                         **accuracy(model, loader(data, config), device)})
    trajectory = dynamics(model, test, device, config["dynamics_sigma"], run["seed"],
                          config["depths"], run["num_classes"])
    external = []
    if not skip_imagenet_c:
        root = config["corruption_root"]
        for corruption in config["corruptions"]:
            for severity in range(1, 6):
                records = corruption_records(root, manifest["classes"], corruption, severity)
                data = Images(root, records, config["image_size"], config["resize_size"])
                external.append({"corruption": corruption, "severity": severity,
                                 **accuracy(model, loader(data, config), device)})
    chance = 1 / run["num_classes"]
    clean = next(row for row in rows if row["split"] == "test" and row["kind"] == "clean")
    result = {"run": run, "selected_epoch": state["epoch"] + 1, "metrics": rows,
              "dynamics": trajectory, "imagenet_c": external,
              "imagenet_c_status": "explicitly_skipped" if skip_imagenet_c else "complete",
              "chance_accuracy": chance,
              # A preregistered practical screening rule, not a significance test.
              "clean_accuracy_screen_pass": clean["accuracy"] >= max(0.05, 3 * chance),
              "screen_rule": "test clean >= max(5%, 3 * chance); report only, never used for selection"}
    save_json(directory / "evaluation.json", result)
    print(f"Evaluated {directory}: clean={clean['accuracy']:.4f}", flush=True)
    return result

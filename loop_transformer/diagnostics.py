"""Checkpoint-only noise-direction diagnostics and depth-specific linear probes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import gaussian_batch, train_subset
from .engine import dataset, loader, save_json, setup
from .geometry import fisher, head_geometry, measurements
from .model import make_model
from .probes import fit_probe, probe_logits


@torch.inference_mode()
def extract_clean(model, batches, device, depths):
    features, ids, labels = [], [], []
    for x, y, sample_ids in batches:
        _, states = model(x.to(device), depth=max(depths), return_states=True)
        features.append(torch.stack([model.norm(states[k][:, 0]).cpu() for k in depths], dim=1))
        ids.append(sample_ids)
        labels.append(y)
    return {"features": torch.cat(features), "ids": torch.cat(ids), "labels": torch.cat(labels)}


@torch.inference_mode()
def diagnose_test(model, batches, device, depths, config, classes, output):
    geometry = head_geometry(model.head.weight)
    conditions = [(sigma, draw) for sigma in config["sigmas"] for draw in range(config["noise_draws"])]
    feature_parts = {pair: [] for pair in conditions}
    feature_parts["clean"] = []
    predictions = {pair: [] for pair in conditions}
    predictions["clean"] = []
    measurements_parts = {pair: [] for pair in conditions}
    ids, labels, metric_names = [], [], None
    for batch_index, (x, y, sample_ids) in enumerate(batches):
        gpu_y = y.to(device)
        _, clean_states = model(x.to(device), depth=max(depths), return_states=True)
        feature_parts["clean"].append(torch.stack([model.norm(clean_states[k][:, 0]).cpu() for k in depths], dim=1))
        predictions["clean"].append(torch.stack([model.readout(clean_states[k]).argmax(1).cpu() for k in depths], dim=1))
        ids.append(sample_ids)
        labels.append(y)
        for sigma, draw in conditions:
            noisy = gaussian_batch(x, sample_ids, sigma, config["seed"], config["noise_stream"] + draw).to(device)
            _, noisy_states = model(noisy, depth=max(depths), return_states=True)
            initial = (noisy_states[0] - clean_states[0]).flatten(1).norm(dim=1)
            stats, qs, preds = [], [], []
            for k in depths:
                values, _, qn, _, prediction = measurements(clean_states[k], noisy_states[k], gpu_y,
                                                           model.norm, model.head, geometry, initial)
                if metric_names is None:
                    metric_names = list(values)
                stats.append(torch.stack([values[name] for name in metric_names], dim=1).cpu())
                qs.append(qn.cpu())
                preds.append(prediction.cpu())
            feature_parts[sigma, draw].append(torch.stack(qs, dim=1))
            predictions[sigma, draw].append(torch.stack(preds, dim=1))
            measurements_parts[sigma, draw].append(torch.stack(stats, dim=1))
        print(f"test feature batch {batch_index + 1}/{len(batches)}", flush=True)
    labels, ids = torch.cat(labels), torch.cat(ids)
    features = {key: torch.cat(parts) for key, parts in feature_parts.items()}
    predictions = {key: torch.cat(parts) for key, parts in predictions.items()}
    stats = torch.stack([torch.cat(measurements_parts[pair]) for pair in conditions])
    # CLS, post-LN CLS and logits have zero perturbation at k=0. Their gain uses
    # k=1, explicitly; never divide by the zero k=0 perturbation of constant CLS.
    for base in ("cls_delta_norm", "post_ln_delta_norm", "centered_logit_delta_norm"):
        index = metric_names.index(base)
        denominator = stats[:, :, depths.index(1), index]
        gain = torch.where(denominator[:, :, None] > 1e-8,
                           stats[:, :, :, index] / denominator[:, :, None].clamp_min(1e-8), torch.nan)
        stats = torch.cat([stats, gain[..., None]], dim=-1)
        metric_names.append(base.replace("_delta_norm", "_gain_from_k1"))
    np.savez_compressed(output / "per_sample.npz", ids=ids.numpy(), labels=labels.numpy(),
                        depths=np.array(depths), conditions=np.array(conditions), metric_names=np.array(metric_names),
                        measurements=stats.numpy(), clean_predictions=predictions["clean"].numpy(),
                        noisy_predictions=torch.stack([predictions[pair] for pair in conditions]).numpy())
    fisher_rows = []
    for key, values in features.items():
        sigma, draw = (0, 0) if key == "clean" else key
        for index, k in enumerate(depths):
            fisher_rows.append({"sigma": sigma, "draw": draw, "k": k,
                                **fisher(values[:, index], labels, classes)})
    save_json(output / "fisher.json", fisher_rows)
    save_json(output / "head_geometry.json", {"decision_rank": geometry["rank"], "feature_dimension": model.head.in_features,
              "isotropic_rowspace_fraction": geometry["rank"] / model.head.in_features,
              "centered_weight_spectral_norm": geometry["spectral_norm"].item()})
    return {"features": features, "ids": ids, "labels": labels, "conditions": conditions}


def run_diagnostics(config, run_path):
    run_path = Path(run_path)
    run = json.loads((run_path / "run.json").read_text())
    output = Path(config["output"]) / run["condition"] / run["architecture"] / f"seed{run['seed']}"
    output.mkdir(parents=True, exist_ok=True)
    provenance = {"diagnostic_config": config, "source_run": run, "checkpoint": str((run_path / "best.pt").resolve())}
    receipt = output / "provenance.json"
    if receipt.exists() and json.loads(receipt.read_text()) != provenance:
        raise ValueError("Diagnostics configuration/source differs; use a new output directory")
    save_json(receipt, provenance)
    if (output / "complete.json").exists():
        print(f"Already complete: {output}", flush=True)
        return
    device = setup(config["device"])
    source_config = {**run["config"], "batch_size": config["batch_size"], "workers": config["workers"], "device": config["device"]}
    manifest = json.loads((run_path / "manifest.json").read_text())
    classes = len(manifest["classes"])
    model = make_model(source_config, run["architecture"], run["seed"], classes).to(device)
    checkpoint = torch.load(run_path / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval().requires_grad_(False)
    depths = [k for k in config["depths"] if run["architecture"] == "tied4" or k <= model.depth]
    cache_path = output / "features.pt"
    started = time.monotonic()
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = {}
        for split, records in (("train", train_subset(manifest, run["n_per_class"])), ("dev", manifest["splits"]["dev"])):
            print(f"Extracting frozen clean {split}: {len(records)} images, depths={depths}", flush=True)
            cache[split] = extract_clean(model, loader(dataset(source_config, manifest, records), source_config), device, depths)
        cache["test"] = diagnose_test(model, loader(dataset(source_config, manifest, manifest["splits"]["test"]), source_config),
                                     device, depths, {**config, "seed": run["seed"]}, classes, output)
        temporary = cache_path.with_suffix(".tmp")
        torch.save(cache, temporary)
        temporary.replace(cache_path)
    # Backbone remains frozen. All fitted objects are standalone linear heads.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    probe_rows, fitted, probe_predictions = [], {}, {}
    for index, k in enumerate(depths):
        print(f"Fitting independent linear probe k={k}", flush=True)
        probe = fit_probe(cache["train"]["features"][:, index].to(device), cache["train"]["labels"].to(device),
                          cache["dev"]["features"][:, index].to(device), cache["dev"]["labels"].to(device), classes, config)
        probe_predictions[k] = []
        labels = cache["test"]["labels"].to(device)
        clean_correct = probe_logits(probe, cache["test"]["features"]["clean"][:, index].to(device)).argmax(1).eq(labels)
        for key, features in cache["test"]["features"].items():
            sigma, draw = (0, 0) if key == "clean" else key
            logits = probe_logits(probe, features[:, index].to(device))
            predictions = logits.argmax(1)
            probe_predictions[k].append(predictions.cpu())
            probe_rows.append({"k": k, "sigma": sigma, "draw": draw, "n": len(labels),
                               "accuracy": predictions.eq(labels).float().mean().item(),
                               "loss": torch.nn.functional.cross_entropy(logits, labels).item(), "selected_l2": probe["l2"],
                               "clean_correct_n": clean_correct.sum().item(),
                               "clean_correct_flip_rate": predictions[clean_correct].ne(labels[clean_correct]).float().mean().item()
                                   if clean_correct.any() else None})
        fitted[k] = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in probe.items()}
        save_json(output / f"probe_k{k}_selection.json", {"k": k, "selected_l2": probe["l2"], "candidates": probe["candidates"]})
    torch.save(fitted, output / "probes.pt")
    torch.save({"predictions": probe_predictions, "conditions": list(cache["test"]["features"]),
                "labels": cache["test"]["labels"], "ids": cache["test"]["ids"]}, output / "probe_predictions.pt")
    save_json(output / "probe_metrics.json", probe_rows)
    save_json(output / "complete.json", {"status": "complete", "seconds": time.monotonic() - started,
                                         "depths": depths, "train_n": len(cache["train"]["labels"]),
                                         "dev_n": len(cache["dev"]["labels"]), "test_n": len(cache["test"]["labels"]),
                                         "backbone_retrained": False})
    print(f"Completed diagnostics: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/diagnostics.json")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_diagnostics(json.loads(Path(args.config).read_text()), args.run_dir)

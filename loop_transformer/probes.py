"""Independent convex linear probes; train statistics and clean-dev selection only."""
import torch
from torch import nn
from torch.nn import functional as F


def fit_probe(train_features, train_labels, dev_features, dev_labels, classes, config):
    # Frozen feature extraction uses inference_mode; autograd needs ordinary
    # tensors even for the non-differentiated labels saved by cross entropy.
    train_features, train_labels = train_features.clone(), train_labels.clone()
    dev_features, dev_labels = dev_features.clone(), dev_labels.clone()
    mean = train_features.mean(0)
    std = train_features.std(0, unbiased=False).clamp_min(config["feature_standardization_epsilon"])
    train = (train_features - mean) / std
    dev = (dev_features - mean) / std
    candidates, best, best_score = [], None, None
    for l2 in config["probe_l2"]:
        head = nn.Linear(train.shape[1], classes, device=train.device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        optimizer = torch.optim.LBFGS(head.parameters(), max_iter=config["probe_max_iter"],
                                     history_size=10, tolerance_grad=config["probe_tolerance_grad"],
                                     tolerance_change=1e-9, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(train), train_labels) + 0.5 * l2 * head.weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        objective = closure().item()
        grad_max = max(p.grad.abs().max().item() for p in head.parameters())
        with torch.no_grad():
            logits = head(dev)
            dev_accuracy = logits.argmax(1).eq(dev_labels).float().mean().item()
            dev_loss = F.cross_entropy(logits, dev_labels).item()
        state = optimizer.state[head.weight]
        candidates.append({"l2": l2, "dev_accuracy": dev_accuracy, "dev_loss": dev_loss,
                           "objective": objective, "max_abs_gradient": grad_max,
                           "iterations": state.get("n_iter", 0), "function_evaluations": state.get("func_evals", 0)})
        score = (dev_accuracy, -dev_loss, l2)
        if best_score is None or score > best_score:
            best_score = score
            best = {"weight": head.weight.detach().clone(), "bias": head.bias.detach().clone(),
                    "mean": mean, "std": std, "l2": l2}
    best["candidates"] = candidates
    return best


@torch.no_grad()
def probe_logits(probe, features):
    return F.linear((features - probe["mean"]) / probe["std"], probe["weight"], probe["bias"])

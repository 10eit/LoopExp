"""Per-example perturbations and scale-invariant linear decision geometry."""
import torch


def ratio(numerator, denominator, epsilon=1e-8):
    """Undefined directions remain missing, especially the constant CLS at k=0."""
    return torch.where(denominator > epsilon, numerator / denominator.clamp_min(epsilon), torch.nan)


def head_geometry(weight):
    centered = weight.double() - weight.double().mean(0, keepdim=True)
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    threshold = max(centered.shape) * torch.finfo(centered.dtype).eps * singular[0]
    rank = int((singular > threshold).sum())
    return {"basis": vh[:rank].float(), "spectral_norm": singular[0].float(), "rank": rank}


def layernorm_normal(cls, normal, layernorm):
    centered = cls - cls.mean(-1, keepdim=True)
    inverse_std = (centered.square().mean(-1, keepdim=True) + layernorm.eps).rsqrt()
    standardized = centered * inverse_std
    weighted = normal * layernorm.weight
    return inverse_std * (weighted - weighted.mean(-1, keepdim=True)
                          - standardized * (standardized * weighted).mean(-1, keepdim=True))


def measurements(clean, noisy, labels, layernorm, head, geometry, input_delta_norm):
    """All margins keep the CLEAN strongest rival fixed; flips use actual predictions."""
    clean_cls, noisy_cls = clean[:, 0], noisy[:, 0]
    q, qn = layernorm(clean_cls), layernorm(noisy_cls)
    logits, noisy_logits = head(q), head(qn)
    raw_delta, delta = noisy_cls - clean_cls, qn - q
    raw_norm, post_norm = raw_delta.norm(dim=1), delta.norm(dim=1)
    all_norm = (noisy - clean).flatten(1).norm(dim=1)
    logit_delta = noisy_logits - logits
    centered_delta = logit_delta - logit_delta.mean(1, keepdim=True)
    centered_logits = logits - logits.mean(1, keepdim=True)
    rivals = logits.clone()
    rivals.scatter_(1, labels[:, None], -torch.inf)
    rival = rivals.argmax(1)
    indices = torch.arange(len(labels), device=labels.device)
    normal = head.weight[labels] - head.weight[rival]
    normal_norm = normal.norm(dim=1)
    clean_margin = logits[indices, labels] - logits[indices, rival]
    noisy_fixed_margin = noisy_logits[indices, labels] - noisy_logits[indices, rival]
    delta_margin = noisy_fixed_margin - clean_margin
    raw_normal = layernorm_normal(clean_cls, normal, layernorm)
    linear_delta = (raw_normal * raw_delta).sum(1)
    row_projection = delta @ geometry["basis"].T
    clean_correct = logits.argmax(1).eq(labels)
    noisy_correct = noisy_logits.argmax(1).eq(labels)
    result = {
        "all_delta_norm": all_norm,
        "all_gain_from_input": ratio(all_norm, input_delta_norm),
        "cls_delta_norm": raw_norm,
        "post_ln_delta_norm": post_norm,
        "post_ln_relative_delta": ratio(post_norm, q.norm(dim=1)),
        "logit_delta_norm": logit_delta.norm(dim=1),
        "centered_logit_delta_norm": centered_delta.norm(dim=1),
        "relative_centered_logit_delta": ratio(centered_delta.norm(dim=1), centered_logits.norm(dim=1)),
        "normalized_head_gain": ratio(centered_delta.norm(dim=1), geometry["spectral_norm"] * post_norm),
        "decision_rowspace_fraction": ratio(row_projection.square().sum(1), delta.square().sum(1)),
        "clean_margin": clean_margin,
        "abs_margin_change": delta_margin.abs(),
        "signed_margin_change": delta_margin,
        "boundary_distance": ratio(clean_margin, normal_norm),
        "relative_boundary_distance": ratio(clean_margin, normal_norm * q.norm(dim=1)),
        "abs_normal_projection": ratio(delta_margin.abs(), normal_norm),
        "decision_cosine_abs": ratio(delta_margin.abs(), normal_norm * post_norm),
        "raw_decision_cosine_abs": ratio(linear_delta.abs(), raw_normal.norm(dim=1) * raw_norm),
        "linearization_relative_residual": ratio((delta_margin - linear_delta).abs(), raw_normal.norm(dim=1) * raw_norm),
        "margin_change_over_clean_margin": torch.where(clean_correct, ratio(delta_margin.abs(), clean_margin), torch.nan),
        "clean_correct": clean_correct.float(), "noisy_correct": noisy_correct.float(),
        "prediction_changed": logits.argmax(1).ne(noisy_logits.argmax(1)).float(),
        "clean_correct_flip": (clean_correct & ~noisy_correct).float(),
    }
    return result, q, qn, logits.argmax(1), noisy_logits.argmax(1)


def fisher(features, labels, classes):
    features = features.double()
    sums = torch.zeros(classes, features.shape[-1], dtype=torch.double, device=features.device)
    sums.index_add_(0, labels, features)
    counts = torch.bincount(labels, minlength=classes).double()
    valid = counts > 0
    means = sums[valid] / counts[valid, None]
    overall = features.mean(0)
    between = ((means - overall).square().sum(1) * counts[valid]).sum() / len(labels)
    within = ((features - overall).square().sum() / len(labels) - between).clamp_min(0)
    return {"between_variance": between.item(), "within_variance": within.item(),
            "fisher_ratio": (between / (within + 1e-8)).item(),
            "total_variance": (between + within).item()}

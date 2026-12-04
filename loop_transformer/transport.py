"""Unlabeled, train-fitted transport in the original head's post-LN CLS space."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from .engine import save_json
from .probes import probe_logits


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def apply_map(features, mapping):
    return (features - mapping['source_mean'].to(features)) @ mapping['matrix'].to(features) + mapping['target_mean'].to(features)


def fit_maps(source, target, dev_source, dev_target, ridge_grid, rcond=1e-6):
    """No labels accepted. Means/matrices use train only; ridge uses dev MSE."""
    source, target, dev_source, dev_target = [x.double() for x in (source, target, dev_source, dev_target)]
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    identity = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    u, singular, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
    base = {'source_mean': source_mean, 'target_mean': target_mean}
    mappings = {'mean_only': {**base, 'matrix': identity},
                'orthogonal': {**base, 'matrix': u @ vh}}
    covariance, cross = x.T @ x / len(x), x.T @ y / len(x)
    scale = covariance.trace() / x.shape[1]
    candidates, best, best_score = [], None, None
    for relative_ridge in ridge_grid:
        if relative_ridge == 0:
            matrix = torch.linalg.lstsq(x, y, rcond=rcond, driver='gelsd').solution
        else:
            matrix = torch.linalg.solve(covariance + relative_ridge * scale * identity, cross)
        mapping = {**base, 'matrix': matrix}
        mse = (apply_map(dev_source, mapping) - dev_target).square().mean().item()
        candidates.append({'relative_ridge': relative_ridge, 'dev_feature_mse': mse})
        score = (mse, -relative_ridge)
        if best_score is None or score < best_score:
            best_score, best = score, {**mapping, 'relative_ridge': relative_ridge}
    mappings['affine'] = best
    singular_x = torch.linalg.svdvals(x)
    metadata = {'affine_candidates': candidates, 'selected_relative_ridge': best['relative_ridge'],
                'train_effective_rank': (singular_x > rcond * singular_x[0]).sum().item(),
                'orthogonality_max_error': ((u @ vh).T @ (u @ vh) - identity).abs().max().item(),
                'train_n': len(x), 'dev_n': len(dev_source), 'labels_used': False}
    return mappings, metadata


@torch.no_grad()
def run_one(config, condition, seed):
    source = Path(config['diagnostic_root']) / condition / 'tied4' / f'seed{seed}'
    output = Path(config['output']) / condition / f'seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((source / 'provenance.json').read_text())
    receipt = {'config': config, 'diagnostic_provenance': provenance,
               'space': 'post-final-LayerNorm CLS; original linear head applied directly, no second LN',
               'fit': 'train clean paired features only; affine ridge selected by unlabeled clean-dev feature MSE'}
    if (output / 'provenance.json').exists() and json.loads((output / 'provenance.json').read_text()) != receipt:
        raise ValueError('Changed transport protocol: use a new output directory')
    save_json(output / 'provenance.json', receipt)
    if (output / 'complete.json').exists():
        return json.loads((output / 'metrics.json').read_text())
    completed = json.loads((source / 'complete.json').read_text())
    depths = completed['depths']
    cache = torch.load(source / 'features.pt', map_location='cpu', weights_only=False)
    # Verify disjoint fitting/evaluation image identities; neither labels nor test
    # features are passed to the fitting routine.
    ids = {split: set(cache[split]['ids'].tolist()) for split in ('train', 'dev', 'test')}
    assert not ids['train'] & ids['dev'] and not ids['train'] & ids['test'] and not ids['dev'] & ids['test']
    state = torch.load(provenance['checkpoint'], map_location='cpu', weights_only=False)['model']
    weight, bias = state['head.weight'], state['head.bias']
    probes = torch.load(source / 'probes.pt', map_location='cpu', weights_only=False)
    ref = depths.index(config['reference_depth'])
    labels = cache['test']['labels']
    maps, fits, rows, predictions = {}, [], [], {}
    clean_reference = F.linear(cache['test']['features']['clean'][:, ref], weight, bias).argmax(1)
    reference_correct = clean_reference.eq(labels)
    for k in config['depths']:
        index = depths.index(k)
        mappings, metadata = fit_maps(cache['train']['features'][:, index], cache['train']['features'][:, ref],
                                     cache['dev']['features'][:, index], cache['dev']['features'][:, ref],
                                     config['affine_relative_ridge'], config['lstsq_rcond'])
        maps[k] = mappings
        fits.append({'k': k, **metadata})
        methods = ['original', 'mean_only', 'orthogonal', 'affine', 'independent_probe']
        for method in methods:
            clean = cache['test']['features']['clean'][:, index]
            if method == 'independent_probe':
                clean_logits = probe_logits(probes[k], clean)
            else:
                aligned = apply_map(clean, mappings[method]) if method != 'original' else clean
                clean_logits = F.linear(aligned, weight, bias)
            own_correct = clean_logits.argmax(1).eq(labels)
            for key, features in cache['test']['features'].items():
                sigma, draw = (0, 0) if key == 'clean' else key
                q, qref = features[:, index], features[:, ref]
                reconstruction = None
                if method == 'independent_probe':
                    logits = probe_logits(probes[k], q)
                else:
                    aligned = apply_map(q, mappings[method]) if method != 'original' else q
                    logits = F.linear(aligned, weight, bias)
                    denominator = (qref - maps[k]['orthogonal']['target_mean'].to(qref)).square().sum()
                    reconstruction = ((aligned - qref).square().sum() / denominator).item()
                prediction = logits.argmax(1)
                predictions[k, method, sigma, draw] = prediction
                correct = prediction.eq(labels)
                rows.append({'condition': condition, 'seed': seed, 'k': k, 'method': method,
                             'sigma': sigma, 'draw': draw, 'n': len(labels),
                             'accuracy': correct.double().mean().item(),
                             'loss': F.cross_entropy(logits, labels).item(),
                             'reference_k4_correct_n': reference_correct.sum().item(),
                             'error_on_reference_k4_correct': (~correct[reference_correct]).double().mean().item(),
                             'own_clean_correct_n': own_correct.sum().item(),
                             'own_clean_correct_flip_rate': (~correct[own_correct]).double().mean().item() if own_correct.any() else None,
                             'feature_relative_squared_error': reconstruction})
        print(f'Transport {condition} seed={seed} k={k} ridge={metadata["selected_relative_ridge"]}', flush=True)
    torch.save(maps, output / 'maps.pt')
    torch.save({'ids': cache['test']['ids'], 'labels': labels, 'predictions': predictions}, output / 'predictions.pt')
    save_json(output / 'fits.json', fits)
    save_json(output / 'metrics.json', rows)
    save_json(output / 'complete.json', {'status': 'complete', 'backbone_retrained': False,
                                       'head_refitted': False, 'mapping_labels_used': False})
    return rows


def summarize(config, rows):
    output = Path(config['output']) / 'summary'
    output.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['condition'], row['seed'], row['k'], row['method'], row['sigma']].append(row)
    seed_rows = []
    for (condition, seed, k, method, sigma), group in grouped.items():
        item = dict(condition=condition, seed=seed, k=k, method=method, sigma=sigma, draws=len(group))
        for name in ('accuracy', 'loss', 'error_on_reference_k4_correct', 'own_clean_correct_flip_rate', 'feature_relative_squared_error'):
            values = [r[name] for r in group if r[name] is not None]
            item[name] = mean(values) if values else None
        seed_rows.append(item)
    write_csv(output / 'seed_metrics.csv', seed_rows)
    lookup = {(r['condition'], r['seed'], r['k'], r['method'], r['sigma']): r for r in seed_rows}
    paired = []
    for row in seed_rows:
        condition, seed, k, method, sigma = [row[key] for key in ('condition', 'seed', 'k', 'method', 'sigma')]
        original = lookup[condition, seed, k, 'original', sigma]['accuracy']
        reference = lookup[condition, seed, config['reference_depth'], 'original', sigma]['accuracy']
        paired.append({**{key: row[key] for key in ('condition', 'seed', 'k', 'method', 'sigma')},
                       'accuracy_delta_vs_original': row['accuracy'] - original,
                       'accuracy_delta_vs_k4_head': row['accuracy'] - reference,
                       'recovered_fraction_of_k4_head_drop': (row['accuracy'] - original) / (reference - original)
                           if reference - original > 1e-8 else None})
    write_csv(output / 'paired_seed_differences.csv', paired)
    groups = defaultdict(list)
    for row in paired:
        groups[row['condition'], row['k'], row['method'], row['sigma']].append(row)
    summary = []
    for (condition, k, method, sigma), group in groups.items():
        for metric in ('accuracy_delta_vs_original', 'accuracy_delta_vs_k4_head', 'recovered_fraction_of_k4_head_drop'):
            values = [r[metric] for r in group if r[metric] is not None]
            if not values:
                continue
            avg, sd = mean(values), stdev(values) if len(values) > 1 else None
            half = 4.302652729 * sd / 3**0.5 if len(values) == 3 else None
            summary.append(dict(condition=condition, k=k, method=method, sigma=sigma, metric=metric,
                                paired_seeds=len(values), mean=avg, seed_sd=sd,
                                t95_low=avg-half if half is not None else None, t95_high=avg+half if half is not None else None))
    write_csv(output / 'paired_summary.csv', summary)
    save_json(output / 'notes.json', {'fit_space': 'Post-LN CLS, no repeated LN. Train clean features fit means/matrices without labels.',
        'affine_selection': 'Dimensionless ridge (scaled by mean train feature variance), selected by unlabeled clean-dev reconstruction MSE.',
        'reference': 'K=4 original head. All aligned methods reuse exactly the same frozen original head.',
        'uncertainty': 'Noise draws averaged within seed; paired deltas across three training seeds; t95 df=2 is exploratory.',
        'interpretation': 'Recovery demonstrates transportability to the original head, not a purely rigid global dynamics or causation.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/transport.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads(Path(args.config).read_text())
    rows = []
    for condition in config['conditions']:
        for seed in config['seeds']:
            rows.extend(run_one(config, condition, seed))
    summarize(config, rows)


if __name__ == '__main__':
    main()

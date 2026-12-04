# LoopExp

Tied (looped) vs. untied ViT on few-shot ImageNet-100: overfitting, noise robustness and loop dynamics.

| Model | Block params | Block calls | Params |
|---|---|---|---:|
| `untied1` | 1 | 1 | 0.62M |
| `untied4` | 4 independent | 4 | 1.96M |
| `tied4` | 1 shared | 4 (loop) | 0.62M |

## Layout

```
loop_transformer/
  model.py        ViT with untied / tied (looped) blocks
  data.py         ImageNet-100 manifest, nested per-class subsets, fixed / resampled noise
  engine.py       training loop, checkpointing, resume
  evaluate.py     clean / Gaussian / familiar-vs-fresh noise eval, per-depth dynamics
  geometry.py     perturbation norms, decision-direction projections
  probes.py       per-depth linear probes
  diagnostics.py  frozen-checkpoint geometry + probe diagnostics
  transport.py    unlabeled orthogonal / affine readout alignment across loop depth
  parallel.py     multi-GPU job queue (one run per GPU)
  benchmark.py    throughput / memory check
scripts/
  download_data.py   ImageNet-100 / ImageNet-C download
  run_diagnostics.py multi-GPU launcher for diagnostics
configs/             experiment configs (50 / 200 / 500 per class, diagnostics, transport)
```

## Usage

```bash
pip install -r requirements.txt
bash download.sh                                   # ImageNet-100 + fixed splits
bash train.sh --gpus 0,1,2,3                       # 200/class: 3 archs x {clean, fixed} x 3 seeds
python -m loop_transformer.parallel --config configs/fewshot50_bs512.json  --gpus 0,1,2,3
python -m loop_transformer.parallel --config configs/medium500_bs512.json --gpus 0,1,2,3
python -m scripts.run_diagnostics --gpus 0,1,2,3   # geometry + probes on saved checkpoints
python -m loop_transformer.transport               # readout alignment across K
```

Single run: `python -m loop_transformer suite --config configs/pilot_bs512.json --architecture tied4 --condition fixed --seed 0`.

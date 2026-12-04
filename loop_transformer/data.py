"""Explicit splits and stateless, sample-specific noise (independent of workers)."""
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def rng_seed(seed, sample_id, stream=0, epoch=0):
    return (seed * 1000000007 + sample_id * 1000003 + stream * 10007
            + epoch * 1000000000039 + 17) % (2**63 - 1)


def add_noise(x, sigma, seed):
    if sigma == 0:
        return x
    generator = torch.Generator().manual_seed(seed)
    return (x + sigma * torch.randn(x.shape, generator=generator, dtype=x.dtype)).clamp(0, 1)


def prepare_manifest(root, output, classes=None, dev_per_class=50, seed=20261104):
    root = Path(root).resolve()
    classes = sorted(classes or [p.name for p in (root / "train").iterdir() if p.is_dir()])
    if len(classes) != len(set(classes)) or len(classes) < 2:
        raise ValueError("Need at least two unique classes")
    splits = {"train": [], "dev": [], "test": []}
    next_id = 0
    for label, wnid in enumerate(classes):
        train = sorted(p for p in (root / "train" / wnid).rglob("*") if p.suffix.lower() in EXTENSIONS)
        test = sorted(p for p in (root / "val" / wnid).rglob("*") if p.suffix.lower() in EXTENSIONS)
        if len(train) <= dev_per_class or not test:
            raise ValueError(f"Insufficient train/val images for {wnid}: {len(train)}/{len(test)}")
        random.Random(seed + label).shuffle(train)
        for split, paths in (("dev", train[:dev_per_class]), ("train", train[dev_per_class:]), ("test", test)):
            for path in paths:
                splits[split].append({"path": str(path.relative_to(root)), "label": label, "id": next_id})
                next_id += 1
    manifest = {"root": str(root), "classes": classes, "split_seed": seed,
                "dev_per_class": dev_per_class, "splits": splits}
    if (root / "source.json").exists():
        manifest["source"] = json.loads((root / "source.json").read_text())
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2))
    return manifest


def train_subset(manifest, n):
    counts = [0] * len(manifest["classes"])
    records = []
    for record in manifest["splits"]["train"]:
        label = record["label"]
        if counts[label] < n:
            records.append(record)
            counts[label] += 1
    if any(count != n for count in counts):
        raise ValueError(f"Cannot sample {n}/class without replacement; available selected counts={counts}")
    return records


class Images(Dataset):
    def __init__(self, root, records, image_size=128, resize_size=160, training=False,
                 condition="clean", sigma=0.1, seed=0, epoch=0, stream=0):
        if condition not in {"clean", "fixed", "resampled"}:
            raise ValueError(condition)
        self.root, self.records = Path(root), records
        self.image_size, self.resize_size = image_size, resize_size
        self.training, self.condition, self.sigma = training, condition, sigma
        self.seed, self.epoch, self.stream = seed, epoch, stream

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["path"]) as im:
            x = TF.pil_to_tensor(TF.resize(im.convert("RGB"), self.resize_size,
                                         interpolation=InterpolationMode.BICUBIC)).float() / 255
        if self.condition != "clean":
            # Noise lives on the resized full image BEFORE crop/flip. Fixed noise is
            # therefore attached to image coordinates and remains identical each epoch.
            epoch = self.epoch if self.condition == "resampled" else 0
            x = add_noise(x, self.sigma, rng_seed(self.seed, record["id"], self.stream, epoch))
        if self.training:
            generator = torch.Generator().manual_seed(rng_seed(self.seed, record["id"], 101, self.epoch))
            h, w = x.shape[-2:]
            top = torch.randint(h - self.image_size + 1, (), generator=generator).item()
            left = torch.randint(w - self.image_size + 1, (), generator=generator).item()
            x = TF.crop(x, top, left, self.image_size, self.image_size)
            if torch.rand((), generator=generator).item() < 0.5:
                x = x.flip(-1)
        else:
            x = TF.center_crop(x, [self.image_size, self.image_size])
        return x, record["label"], record["id"]


def gaussian_batch(images, ids, sigma, seed, stream):
    return torch.stack([add_noise(x, sigma, rng_seed(seed, int(i), stream)) for x, i in zip(images, ids)])


def corruption_records(root, classes, corruption, severity, expected_per_class=50):
    records = []
    for label, wnid in enumerate(classes):
        folder = Path(root) / corruption / str(severity) / wnid
        paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in EXTENSIONS)
        if len(paths) != expected_per_class:
            raise ValueError(f"{folder}: expected {expected_per_class} images, found {len(paths)}")
        start = len(records)
        records.extend({"path": str(p.relative_to(root)), "label": label, "id": start + i}
                       for i, p in enumerate(paths))
    return records

"""Download the documented public ImageNet-100 mirror, or official ImageNet-C.

No dataset repository code is executed. Run from the repository root.
"""
import argparse
import json
import os
import shutil
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path


REPO = "clane9/imagenet-100"
EXPECTED_NAMES = [
    "bonnet", "green mamba", "langur", "Doberman", "gyromitra", "Saluki", "vacuum", "window screen",
    "cocktail shaker", "garden spider", "garter snake", "carbonara", "pineapple", "computer keyboard",
    "tripod", "komondor", "American lobster", "bannister", "honeycomb", "tile roof", "papillon", "boathouse",
    "stinkhorn", "jean", "Chihuahua", "Chesapeake Bay retriever", "robin", "tub", "Great Dane", "rotisserie",
    "bottlecap", "throne", "little blue heron", "rock crab", "Rottweiler", "lorikeet", "Gila monster",
    "head cabbage", "car wheel", "coyote", "moped", "milk can", "mixing bowl", "toy terrier", "chocolate sauce",
    "rocking chair", "wing", "park bench", "ambulance", "football helmet", "leafhopper", "cauliflower", "pirate",
    "purse", "hare", "lampshade", "fiddler crab", "standard poodle", "Shih-Tzu", "pedestal", "gibbon",
    "safety pin", "English foxhound", "chime", "American Staffordshire terrier", "bassinet", "wild boar",
    "theater curtain", "dung beetle", "hognose snake", "Mexican hairless", "mortarboard", "Walker hound",
    "red fox", "modem", "slide rule", "walking stick", "cinema", "meerkat", "kuvasz", "obelisk", "harmonica",
    "sarong", "mousetrap", "hard disc", "American coot", "reel", "pickup", "iron", "tabby", "ski mask", "vizsla",
    "laptop", "stretcher", "Dutch oven", "African hunting dog", "boxer", "gasmask", "goose", "borzoi",
]


def download_imagenet100(root):
    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "20")
    from huggingface_hub import HfApi, snapshot_download
    import pyarrow.parquet as pq

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_path = root / "source.json"
    if source_path.exists():
        print(f"Already prepared: {root}; source.json marks a completed conversion")
        return
    # Pin revision BEFORE fetching shards; later runs reuse it after interruptions.
    pin = root / "revision.txt"
    if not pin.exists():
        pin.write_text(HfApi().dataset_info(REPO).sha + "\n")
    revision = pin.read_text().strip()
    source = Path(snapshot_download(REPO, repo_type="dataset", revision=revision,
                                   local_dir=root / "source", allow_patterns=["data/*.parquet", "README.md"],
                                   max_workers=4))
    # The actual feature metadata follows CMC FILE ORDER, despite the card's
    # claim of sorted synsets. Validate every class name before using this map.
    wnids = Path("configs/imagenet100.txt").read_text().split()
    if len(wnids) != 100 or len(EXPECTED_NAMES) != 100:
        raise ValueError("Invalid class mapping")
    split_counts = {}
    for split, output_split, expected_count in (("train", "train", 126689), ("validation", "val", 5000)):
        counts = Counter()
        index = 0
        shards = sorted((source / "data").glob(f"{split}-*.parquet"))
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
            labels = metadata["info"]["features"]["label"]["names"]
            if isinstance(labels, dict):
                labels = [labels[str(i)] for i in range(100)]
            if [name.split(",")[0] for name in labels] != EXPECTED_NAMES:
                raise ValueError("Class metadata differs from the verified CMC mapping; do not guess labels")
            for batch in parquet.iter_batches(batch_size=64, columns=["image", "label"]):
                for record in batch.to_pylist():
                    label = record["label"]
                    payload = record["image"]["bytes"]
                    if not payload:
                        raise ValueError("Parquet image has no embedded bytes")
                    target = root / output_split / wnids[label] / f"{split}_{index:08d}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        temp = target.with_suffix(".tmp")
                        temp.write_bytes(payload)
                        temp.replace(target)
                    counts[wnids[label]] += 1
                    index += 1
            print(f"Converted {shard.name}: cumulative {index}", flush=True)
        if index != expected_count or len(counts) != 100 or (split == "validation" and set(counts.values()) != {50}):
            raise ValueError(f"Unexpected split counts: {split}: {index}, {dict(counts)}")
        split_counts[output_split] = dict(counts)
    source_path.write_text(json.dumps({
        "repo": REPO, "revision": revision, "url": f"https://huggingface.co/datasets/{REPO}",
        "preprocessing": "Publisher resized shorter side to 160 pixels; original filenames are not used",
        "class_mapping": dict(enumerate(wnids)), "counts": split_counts,
        "class_source": "https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt",
        "imagenet_c_caveat": "Class-aligned external evaluation; clean geometry/encoding differs. Not official mCE."
    }, indent=2))


def resumable_download(url, destination):
    destination = Path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        resumed = offset and response.status == 206
        if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise RuntimeError("Invalid HTTP resume range")
        expected = response.headers.get("Content-Length")
        received = 0
        with partial.open("ab" if resumed else "wb") as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
                received += len(chunk)
        if expected and received != int(expected):
            raise IOError(f"Truncated download: {received}/{expected}")
    partial.replace(destination)


def download_imagenet_c(root):
    root = Path(root).resolve()
    classes = set(Path("configs/imagenet100.txt").read_text().split())
    kinds = {"gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "jpeg_compression"}
    for archive in ("noise", "blur", "digital"):
        url = f"https://zenodo.org/records/2235448/files/{archive}.tar?download=1"
        target = root / "archives" / f"{archive}.tar"
        print(f"Downloading {url}", flush=True)
        resumable_download(url, target)
        with tarfile.open(target) as tar:
            for member in tar:
                parts = Path(member.name).parts
                if not member.isfile() or len(parts) < 4:
                    continue
                corruption, severity, wnid, filename = parts[-4:]
                if corruption not in kinds or wnid not in classes or severity not in {"1", "2", "3", "4", "5"}:
                    continue
                if filename in {".", ".."}:
                    raise ValueError("Invalid archive path")
                output = root / corruption / severity / wnid / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists() and output.stat().st_size == member.size:
                    continue
                temp = output.with_suffix(".tmp")
                with tar.extractfile(member) as source, temp.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                temp.replace(output)
        print(f"Extracted requested classes from {archive}.tar", flush=True)
    counts = {}
    for corruption in sorted(kinds):
        for severity in range(1, 6):
            for wnid in classes:
                count = len(list((root / corruption / str(severity) / wnid).glob("*.JPEG")))
                if count != 50:
                    raise ValueError(f"Incomplete ImageNet-C: {corruption}/{severity}/{wnid}: {count}")
            counts[f"{corruption}/{severity}"] = 5000
    (root / "source.json").write_text(json.dumps({"url": "https://zenodo.org/records/2235448", "counts": counts}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["imagenet100", "imagenet-c"])
    parser.add_argument("--root")
    args = parser.parse_args()
    root = args.root or f"data/{args.dataset}"
    if args.dataset == "imagenet100":
        download_imagenet100(root)
    else:
        download_imagenet_c(root)

import argparse
import itertools
import json
from pathlib import Path

from .data import corruption_records, prepare_manifest, train_subset
from .engine import run_dir, setup, train
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Loop Transformer robustness experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--root", default="data/imagenet100")
    prepare.add_argument("--output", default="data/imagenet100/manifest.json")
    prepare.add_argument("--classes", default="configs/imagenet100.txt")
    prepare.add_argument("--dev-per-class", type=int, default=50)
    prepare.add_argument("--seed", type=int, default=20261104)
    suite = sub.add_parser("suite")
    suite.add_argument("--config", default="configs/pilot.json")
    suite.add_argument("--resume", action="store_true")
    suite.add_argument("--skip-imagenet-c", action="store_true")
    suite.add_argument("--dry-run", action="store_true")
    suite.add_argument("--architecture", choices=["untied1", "untied4", "tied4"])
    suite.add_argument("--condition", choices=["clean", "fixed", "resampled"])
    suite.add_argument("--seed", type=int)
    ev = sub.add_parser("evaluate")
    ev.add_argument("directory")
    ev.add_argument("--skip-imagenet-c", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        target = Path(args.output)
        if target.exists():
            raise FileExistsError(f"Refusing to replace existing split: {target}")
        result = prepare_manifest(args.root, args.output, Path(args.classes).read_text().split(),
                                  args.dev_per_class, args.seed)
        print({key: len(records) for key, records in result["splits"].items()})
    elif args.command == "evaluate":
        evaluate(args.directory, args.skip_imagenet_c)
    else:
        config = json.loads(Path(args.config).read_text())
        architectures = [args.architecture] if args.architecture else config["architectures"]
        conditions = [args.condition] if args.condition else config["conditions"]
        seeds = [args.seed] if args.seed is not None else config["seeds"]
        jobs = list(itertools.product(config["samples_per_class"], conditions, architectures, seeds))
        if args.dry_run:
            for n, condition, architecture, seed in jobs:
                print(run_dir(config, architecture, condition, seed, n))
            print(f"{len(jobs)} training runs; {config['epochs']} epochs each")
            return
        setup(config["device"])
        manifest = json.loads(Path(config["manifest"]).read_text())
        for n in config["samples_per_class"]:
            train_subset(manifest, n)
        if not args.skip_imagenet_c:
            for corruption in config["corruptions"]:
                for severity in range(1, 6):
                    corruption_records(config["corruption_root"], manifest["classes"], corruption, severity)
        for n, condition, architecture, seed in jobs:
            directory = train(config, architecture, condition, seed, n, resume=args.resume)
            evaluation = directory / "evaluation.json"
            if evaluation.exists():
                old = json.loads(evaluation.read_text())
                if args.skip_imagenet_c or old["imagenet_c_status"] == "complete":
                    continue
            evaluate(directory, args.skip_imagenet_c)


if __name__ == "__main__":
    main()

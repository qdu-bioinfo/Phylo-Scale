"""Train and use the standalone five-class Phylo-Scale model."""

import argparse
import math
from pathlib import Path

import torch

from .io_utils import read_abundance, read_json, read_labels, write_json
from .metrics import CLASS_NAMES


def fit(args):
    from .prepare import make_split_table, prepare_assets
    from .train import summarize, train_fold

    cfg = read_json(Path(__file__).with_name("five_class.json"))
    if cfg["label_names"] != CLASS_NAMES:
        raise ValueError("The five-class configuration must preserve the model's label order.")
    for key in (
        "epochs", "patience", "batch_size", "lr", "seed", "split_seed",
        "validation_fraction", "abundance_transform", "device",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.seed is not None:
        cfg["prepare"]["seed"] = args.seed
    if cfg["batch_size"] < 2 or cfg["epochs"] < 1 or cfg["patience"] < 1:
        raise ValueError("Batch size must be at least 2; epochs and patience must be positive.")
    if not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    abundance = read_abundance(args.abundance)
    labels = read_labels(args.labels, abundance.index, CLASS_NAMES)
    table, folds = make_split_table(
        labels, cfg, args.splits, cv5=args.cv5, test_fraction=args.test_fraction
    )
    n_features = abundance.shape[1]
    scales = args.scales
    if scales is None:
        scales = [k for k in cfg["scales"] if k <= n_features]
        if len(scales) < 2:
            scales = sorted({2, min(4, n_features), *scales})
    if len(set(scales)) != len(scales) or any(not 2 <= k <= n_features for k in scales):
        raise ValueError("Scales must be distinct and between 2 and the number of features.")
    scales = sorted(scales)
    tree = args.tree.resolve()
    if not tree.is_file():
        raise FileNotFoundError(f"Newick tree not found: {tree}")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    prepared = run / "prepared"
    prepare_assets(abundance, tree, scales, cfg, prepared)
    split_file = prepared / "splits.csv"
    table.to_csv(split_file, index=False)
    write_json(run / "run_config.json", {
        **cfg, "used_scales": scales, "folds": folds, "fixed_splits": args.splits is not None,
    })
    results = [
        train_fold(cfg, fold, prepared, split_file, run / ("model" if len(folds) == 1 else f"fold_{fold}"))
        for fold in folds
    ]
    if len(folds) == 5:
        summarize(results, run, abundance.index)
    write_json(run / "COMPLETE.json", {"folds": folds})
    print(f"Finished five-class training: {run}")


def main(argv=None):
    from .predict import predict

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit", help="Prepare the tree and train the five-class model.")
    training.add_argument("--labels", type=Path, required=True)
    training.add_argument("--tree", type=Path, required=True)
    mode = training.add_mutually_exclusive_group()
    mode.add_argument("--splits", type=Path)
    mode.add_argument("--cv5", action="store_true")
    training.add_argument("--validation-fraction", type=float)
    training.add_argument("--test-fraction", type=float, default=0.1)
    training.add_argument("--scales", nargs="+", type=int)
    training.add_argument("--epochs", type=int)
    training.add_argument("--patience", type=int)
    training.add_argument("--lr", type=float)
    training.add_argument("--seed", type=int)
    training.add_argument("--split-seed", type=int)
    training.add_argument("--abundance-transform", choices=("none", "total"))
    training.add_argument("--batch-size", type=int)
    training.set_defaults(handler=fit)

    inference = commands.add_parser("predict", help="Predict five class probabilities without labels.")
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--fold", type=int)
    inference.add_argument("--batch-size", type=int, default=32)
    inference.set_defaults(handler=predict)

    for command in (training, inference):
        command.add_argument("--abundance", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    try:
        if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available; use --device cpu or select a CUDA environment.")
        args.handler(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

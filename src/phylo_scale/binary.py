"""Prepare, fit, and predict with the standard binary Phylo-Scale model."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .dataset import load_graph_multiscale_assets, transform_abundance
from .model import predict_proba
from .train import build_model, filter_cluster_tensors


SCALE_TARGETS = (20, 30, 40, 50, 80, 100, 150, 200, 300, 500)
SPLITS = ("train", "val", "test")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or any(not column.strip() for column in header):
        raise ValueError(f"{path}: expected a nonempty CSV header.")
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate CSV column names.")
    if "sample_id" not in header:
        raise ValueError(f"{path}: missing sample_id column.")
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if table.empty or table["sample_id"].str.strip().eq("").any():
        raise ValueError(f"{path}: expected nonempty sample IDs.")
    if table["sample_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate sample IDs.")
    return table.set_index("sample_id")


def read_abundance(path):
    table = read_csv(path)
    if table.shape[1] < 2:
        raise ValueError(f"{path}: expected at least two abundance features.")
    values = table.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path}: abundances must be finite and nonnegative.")
    return pd.DataFrame(values, index=table.index, columns=table.columns)


def aligned_metadata(path, sample_ids, column):
    table = read_csv(path)
    if list(table.columns) != [column]:
        raise ValueError(f"{path}: expected only sample_id and {column} columns.")
    missing = sample_ids.difference(table.index)
    extra = table.index.difference(sample_ids)
    if len(missing) or len(extra):
        raise ValueError(f"{path}: sample IDs must match the abundance table.")
    return table.loc[sample_ids, column]


def choose_splits(labels, split_path, val_fraction, test_fraction, seed):
    if split_path is not None:
        split = aligned_metadata(split_path, labels.index, "split")
    else:
        if not (0 < val_fraction < 1 and 0 < test_fraction < 1
                and val_fraction + test_fraction < 1):
            raise ValueError("Validation and test fractions must be positive and sum to less than 1.")
        try:
            fit_ids, test_ids = train_test_split(
                labels.index.to_numpy(), test_size=test_fraction, random_state=seed,
                stratify=labels.to_numpy(),
            )
            train_ids, val_ids = train_test_split(
                fit_ids, test_size=val_fraction / (1 - test_fraction), random_state=seed,
                stratify=labels.loc[fit_ids].to_numpy(),
            )
        except ValueError as exc:
            raise ValueError(
                "Cannot make stratified splits with these sample counts; adjust the fractions "
                "or supply --splits."
            ) from exc
        split = pd.Series(index=labels.index, dtype=object)
        for name, ids in zip(SPLITS, (train_ids, val_ids, test_ids)):
            split.loc[ids] = name
    if set(split) != set(SPLITS):
        raise ValueError("Splits must use train, val, and test.")
    for name in SPLITS:
        if set(labels[split == name]) != {0, 1}:
            raise ValueError(f"The {name} split must contain both classes.")
    return split


def fit(args):
    from .prepare_ibd import main as prepare
    from .train import main as train

    abundance = read_abundance(args.abundance)
    # The historical preparer reserves these two column names.
    if any(name in abundance.columns for name in ("Sample_ID", "Group")):
        raise ValueError("Sample_ID and Group are reserved; rename these feature columns.")
    labels = aligned_metadata(args.labels, abundance.index, "label")
    if set(labels) != {"0", "1"}:
        raise ValueError("Binary labels must contain both 0 (negative) and 1 (positive).")
    labels = labels.astype(int)
    splits = choose_splits(
        labels, args.splits, args.val_fraction, args.test_fraction, args.split_seed
    )
    n_features = abundance.shape[1]
    scales = args.scales
    if scales is None:
        scales = [scale for scale in SCALE_TARGETS if scale <= n_features]
        if len(scales) < 2:
            scales = sorted({2, min(4, n_features), *scales})
    if len(set(scales)) != len(scales) or any(not 2 <= k <= n_features for k in scales):
        raise ValueError("Scales must be distinct and between 2 and the number of features.")
    if args.batch_size < 2 or args.epochs < 1 or args.patience < 1:
        raise ValueError("Batch size must be at least 2; epochs and patience must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    tree = args.tree.resolve()
    if not tree.is_file():
        raise FileNotFoundError(f"Newick tree not found: {tree}")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    inputs = run / "inputs"
    inputs.mkdir()
    legacy_abundance = inputs / "abundance_with_labels.csv"
    split_csv = inputs / "split.csv"
    prepared = run / "prepared"
    abundance.assign(Group=labels).rename_axis("Sample_ID").to_csv(legacy_abundance)
    pd.DataFrame({"fold": 1, "split": splits, "label": labels}).to_csv(split_csv)
    prepare([
        "--abundance_csv", str(legacy_abundance), "--tree_file", str(tree),
        "--split_csv", str(split_csv), "--output_dir", str(prepared),
        "--cluster_sizes", *map(str, scales), "--seed", str(args.seed),
        "--device", args.device,
    ])
    train([
        "--data_dir", str(prepared), "--split_file", str(split_csv),
        "--output_dir", str(run / "model"), "--single_run", "--fold", "1",
        "--fusion", "gate", "--gate_init", "legacy",
        "--phylo_cluster_token_mode", "four_channel",
        "--phylo_four_channel_weight_transform", "log1p",
        "--cluster_input_layernorm", "--scale_fusion", "attention",
        "--scale_attention_activation", "softmax",
        "--abundance_hidden", "256", "--phylo_hidden", "128", "--gcn_hidden_dim", "128",
        "--abundance_transform", args.abundance_transform,
        "--batch_size", str(args.batch_size), "--epochs", str(args.epochs),
        "--patience", str(args.patience), "--lr", str(args.lr),
        "--seed", str(args.seed), "--device", args.device,
    ])


def predict(args):
    if args.batch_size < 1:
        raise ValueError("Prediction batch size must be positive.")
    abundance = read_abundance(args.abundance)
    prepared = args.run_dir / "prepared"
    features = pd.read_csv(
        prepared / "otu_names.txt", header=None, dtype=str, keep_default_na=False
    ).iloc[:, 0].tolist()
    missing = sorted(set(features) - set(abundance.columns))
    extra = sorted(set(abundance.columns) - set(features))
    if missing or extra:
        raise ValueError(f"Prediction features differ from training: missing={missing[:10]}, extra={extra[:10]}")
    device = torch.device(args.device)
    checkpoint = torch.load(
        args.run_dir / "model" / "best_model.pth", map_location=device, weights_only=True
    )
    settings = argparse.Namespace(**checkpoint["args"])
    assets = load_graph_multiscale_assets(prepared, device)
    clusters = filter_cluster_tensors(assets[-1], settings.use_scales)
    model = build_model(settings, (*assets[:-1], clusters), device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    values = abundance[features].to_numpy(dtype=np.float32)
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(values), args.batch_size):
            batch = values[start:start + args.batch_size]
            transformed = np.stack([
                transform_abundance(row, settings.abundance_transform) for row in batch
            ])
            logits = model(torch.from_numpy(transformed).to(device))
            probabilities.extend(predict_proba(logits).cpu().tolist())
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "prob_positive"))
        writer.writerows(zip(abundance.index, probabilities))
    print(f"Saved {len(probabilities)} predictions to: {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fit_parser = subcommands.add_parser("fit", help="Prepare and train a binary model.")
    fit_parser.add_argument("--labels", type=Path, required=True)
    fit_parser.add_argument("--tree", type=Path, required=True)
    fit_parser.add_argument("--splits", type=Path)
    fit_parser.add_argument("--val-fraction", type=float, default=0.1)
    fit_parser.add_argument("--test-fraction", type=float, default=0.1)
    fit_parser.add_argument("--split-seed", type=int, default=42)
    fit_parser.add_argument("--scales", nargs="+", type=int)
    fit_parser.add_argument("--abundance-transform", choices=("none", "total"), default="none")
    fit_parser.add_argument("--epochs", type=int, default=100)
    fit_parser.add_argument("--patience", type=int, default=15)
    fit_parser.add_argument("--lr", type=float, default=2e-4)
    fit_parser.add_argument("--seed", type=int, default=1234)
    fit_parser.set_defaults(handler=fit)

    predict_parser = subcommands.add_parser("predict", help="Predict unlabeled samples.")
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.set_defaults(handler=predict)
    for command in (fit_parser, predict_parser):
        command.add_argument("--abundance", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

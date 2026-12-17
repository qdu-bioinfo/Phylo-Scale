"""Run a paper benchmark from the files shipped with the repository."""

import argparse
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
CV_FOLDS = (1, 2, 3, 4, 5)
SCALES = (20, 30, 40, 50, 80, 100, 150, 200, 300, 500)
BINARY = {
    "ibd_16s": (SCALES[:-1], 15, 1.0, 0.5),
    "crc_16s": (SCALES, 15, 1.0, 0.5),
    "gastritis_16s": (SCALES, 15, 1.0, 0.5),
    "dietary_fiber_16s": (SCALES, 15, 1.0, 0.5),
    "t2d_wgs": (SCALES[:-1], 5, 1.0, 0.5),
    "crc_wgs": (SCALES[:-1], 15, 0.25, 0.25),
}
LODO = {"ibd_14cohort_lodo": ("ibd", "ibd_14cohort"), "crc_16s_lodo": ("crc", "crc_16s")}


def load_biom_inputs(folder):
    from .phylo_scale_lodo.crc.prepare import read_biom_hdf5

    ids, features, matrix = read_biom_hdf5(folder / "table.biom")
    abundance = pd.DataFrame(matrix, index=pd.Index(ids, name="sample_id"), columns=features)
    labels = pd.read_csv(folder / "metadata.tsv", sep="\t", dtype={"sample_id": str})
    return abundance, labels.set_index("sample_id", verify_integrity=True)["group"]


def fixed_splits(path, sample_ids, folds):
    table = pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False)
    if sorted(table.fold.unique()) != list(folds):
        raise ValueError(f"{path}: expected fixed folds {list(folds)}")
    for fold, rows in table.groupby("fold"):
        if rows.sample_id.duplicated().any() or set(rows.sample_id) != set(sample_ids):
            raise ValueError(f"{path}: invalid sample coverage in fold {fold}")
        if set(rows.split) != {"train", "val", "test"}:
            raise ValueError(f"{path}: missing train, val or test samples in fold {fold}")
    test_ids = table.loc[table.split == "test", "sample_id"]
    if len(test_ids) != len(sample_ids) or set(test_ids) != set(sample_ids):
        raise ValueError(f"{path}: each sample must be held out once")
    return table


def binary(dataset, data, run, device, smoke):
    from .phylo_scale.binary import aligned_metadata, read_abundance
    from .phylo_scale.prepare_ibd import main as prepare
    from .phylo_scale.train import main as train

    if dataset == "crc_16s":
        folder = data / "upstream"
        abundance, labels = load_biom_inputs(folder)
    else:
        folder = data
        abundance = read_abundance(data / "abundance.csv")
        labels = aligned_metadata(data / "labels.csv", abundance.index, "label")
    splits = data / "paper_cv5_splits.csv"
    fixed_splits(splits, abundance.index, CV_FOLDS)
    merged = abundance.copy()
    merged.insert(0, "Group", labels.reindex(merged.index).astype(int))
    abundance_file = run / "input_abundance.csv"
    merged.rename_axis("Sample_ID").to_csv(abundance_file)
    prepared = run / "prepared"
    scales, patience, scale_temp, group_temp = BINARY[dataset]
    # The IBD experiment used the preparer's original descending scale order.
    prep_scales = reversed(scales) if dataset == "ibd_16s" else scales
    prepare([
        "--abundance_csv", str(abundance_file), "--tree_file", str(folder / "phylogeny.nwk"),
        "--split_csv", str(splits), "--output_dir", str(prepared),
        "--cluster_sizes", *map(str, prep_scales), "--seed", "1234", "--device", device,
    ])
    train([
        "--data_dir", str(prepared), "--split_file", str(prepared / "ibd_cv5_split_long.csv"),
        "--output_dir", str(run / "model"), "--cv5",
        "--cv_folds", "1" if smoke else ",".join(map(str, CV_FOLDS)),
        "--epochs", "1" if smoke else "100", "--patience", str(patience), "--batch_size", "32",
        "--seed", "1234", "--lr", "0.0002", "--weight_decay", "0.0001", "--lr_scheduler", "constant",
        "--abundance_transform", "none", "--fusion", "gate", "--gate_init", "legacy",
        "--abundance_hidden", "256", "--phylo_hidden", "128", "--gcn_hidden_dim", "128",
        "--cluster_input_layernorm", "--phylo_cluster_token_mode", "four_channel",
        "--phylo_four_channel_weight_transform", "log1p", "--phylo_aux_loss_weight", "0",
        "--scale_fusion", "attention", "--scale_attention_activation", "softmax",
        "--scale_attn_temperature", str(scale_temp), "--attn_temperature", str(group_temp),
        "--scale_residual_lambda", "1.0", "--dropout", "0.2", "--gcn_dropout", "0.1",
        "--use_scales", ",".join(map(str, scales)), "--device", device,
        "--early_stopping_metric", "val_loss" if dataset == "t2d_wgs" else "roc_auc",
    ])


def multiclass(data, run, device, smoke):
    from .phylo_scale_multiclass.__main__ import main as train

    folder = data / "upstream"
    abundance, labels = load_biom_inputs(folder)
    table = fixed_splits(data / "paper_cv5_splits.csv", abundance.index, CV_FOLDS)
    expected = table.sample_id.map(labels.astype(int))
    if not table.label.eq(expected).all():
        raise ValueError("The five-class metadata do not match the archived split labels")
    abundance.to_csv(run / "input_abundance.csv")
    labels.rename("label").to_csv(run / "input_labels.csv")
    if smoke:
        table = table[table.fold == 1]
    table[["sample_id", "split", "fold"]].to_csv(run / "input_splits.csv", index=False)
    train([
        "fit", "--abundance", str(run / "input_abundance.csv"), "--labels", str(run / "input_labels.csv"),
        "--tree", str(folder / "phylogeny.nwk"), "--splits", str(run / "input_splits.csv"),
        "--device", device, "--run-dir", str(run / "model"), "--epochs", "1" if smoke else "100",
    ])


def lodo(dataset, data, run, device, smoke):
    from .phylo_scale_lodo.__main__ import main as prepare
    from .phylo_scale_lodo.workflow import PROTOCOLS, run as train

    protocol = PROTOCOLS[dataset]
    prepared = run / "prepared"
    if dataset == "ibd":
        sources = [
            "--aligned-counts-dir", str(data / "aligned_counts"),
            "--tree", str(data / "14-1853-mydata-fsttree.nwk"),
        ]
    else:
        folder = data / "upstream"
        sources = [
            "--biom", str(folder / "table.biom"), "--metadata", str(folder / "metadata.tsv"),
            "--official-splits", str(folder / "data_loso"), "--tree", str(folder / "phylogeny.nwk"),
        ]
    prepare([dataset, "prepare", *sources, "--output-dir", str(prepared)])

    split_file = prepared / protocol.split_name
    observed = pd.read_csv(split_file, dtype={"sample_id": str}, keep_default_na=False)
    frozen_path = data / "paper_lodo_splits.csv"
    archived = fixed_splits(frozen_path, observed.sample_id.unique(), range(1, protocol.cohort_count + 1))
    keys = ["fold", "sample_id", "split", "label", "project" if dataset == "ibd" else "official_lodo_test"]
    if not observed[keys].sort_values(keys).reset_index(drop=True).equals(
        archived[keys].sort_values(keys).reset_index(drop=True)
    ):
        raise ValueError(f"{dataset.upper()} LODO preparation disagrees with the archived sample assignments")
    split_file.write_bytes(frozen_path.read_bytes())
    train(protocol, prepared, run / "model", device, 32, 1 if smoke else 100, protocol.patience,
          [1] if smoke else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=(*BINARY, "five_class_16s", *LODO))
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for generated assets and results")
    parser.add_argument("--smoke", action="store_true", help="Validate the inputs and train fold 1 for one epoch")
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    if args.dataset in BINARY:
        binary(args.dataset, ROOT / "data" / args.dataset, run, device, args.smoke)
    elif args.dataset in LODO:
        protocol, directory = LODO[args.dataset]
        lodo(protocol, ROOT / "data" / directory, run, device, args.smoke)
    else:
        multiclass(ROOT / "data" / args.dataset, run, device, args.smoke)


if __name__ == "__main__":
    main()

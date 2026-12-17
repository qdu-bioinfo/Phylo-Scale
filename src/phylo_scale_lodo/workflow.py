import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SCALES = (20, 30, 40, 50, 80, 100, 150, 200, 300, 500)
ASSETS = (
    "X_all_aligned.npy", "sample_ids.csv", "otu_names.txt", "tree_graph_nodes.csv",
    "otu_graph_edges.npz", "deepwalk_initial_graph_node_embedding.npy",
    "hac_multiscale_clusters.npz",
)


@dataclass(frozen=True)
class Protocol:
    dataset: str
    split_name: str
    shape: tuple
    cohort_count: int
    seed: int
    patience: int
    selection: str
    scales: tuple = SCALES


PROTOCOLS = {
    "ibd": Protocol("ibd", "ibd_lodo_split_long.csv", (8316, 1853), 14, 1234, 15, "roc_auc"),
    "crc": Protocol("crc", "crc_lodo_split_long.csv", (412, 1495), 6, 42, 5, "val_loss"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prepared(data_dir, protocol):
    abundance = np.load(data_dir / ASSETS[0], allow_pickle=False)
    ids = pd.read_csv(data_dir / ASSETS[1], dtype=str, keep_default_na=False).iloc[:, 0]
    if (abundance.shape != protocol.shape or abundance.dtype != np.float32
            or not np.isfinite(abundance).all() or (abundance < 0).any()):
        raise ValueError(f"Expected a nonnegative float32 abundance array of shape {protocol.shape}")
    if len(ids) != len(abundance) or not ids.is_unique or ids.eq("").any():
        raise ValueError("Expected one unique sample ID per row of the abundance array")
    sums = abundance.sum(axis=1, dtype=np.float64)
    normalized = np.isclose(sums, 1, atol=1e-6, rtol=0)
    if protocol.dataset == "ibd":
        normalized |= sums == 0
    if not normalized.all():
        raise ValueError("Prepared abundance must contain relative abundances, not counts")

    features = (data_dir / ASSETS[2]).read_text(encoding="utf-8-sig").splitlines()
    nodes = pd.read_csv(data_dir / ASSETS[3], dtype={"node_name": str}, keep_default_na=False)
    used = nodes["used_by_model"].astype(str).str.lower().isin(("1", "true", "yes"))
    if (len(set(features)) != abundance.shape[1] or len(features) != abundance.shape[1]
            or features != nodes.loc[used, "node_name"].tolist()
            or not np.array_equal(nodes["node_id"], np.arange(len(nodes)))):
        raise ValueError("Abundance feature order does not match graph-node order")
    with np.load(data_dir / ASSETS[4], allow_pickle=False) as graph:
        edges, weights = graph["edge_index"], graph["edge_weight"]
        if (not weights.size or edges.shape != (2, weights.size)
                or edges.min() < 0 or edges.max() >= len(nodes)
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("Invalid phylogenetic graph edges")
    embedding = np.load(data_dir / ASSETS[5], allow_pickle=False)
    if embedding.shape != (len(nodes), 64) or not np.isfinite(embedding).all():
        raise ValueError("DeepWalk initialization must provide one 64-dimensional vector per node")
    with np.load(data_dir / ASSETS[6], allow_pickle=False) as groups:
        if set(groups.files) != {f"cluster_{k}" for k in protocol.scales}:
            raise ValueError("The prepared data do not have the expected HAC scales")
        for values in (groups[key] for key in groups.files):
            if values.shape != (len(features),) or not np.issubdtype(values.dtype, np.integer):
                raise ValueError("Each HAC scale must have one integer group assignment per feature")

    splits = pd.read_csv(
        data_dir / protocol.split_name, dtype={"sample_id": str, "project": str}, keep_default_na=False
    )
    fold_ids = set(range(1, protocol.cohort_count + 1))
    if (set(splits["fold"]) != fold_ids or set(splits["split"]) != {"train", "val", "test"}
            or set(splits["label"]) != {0, 1}
            or not splits.groupby("sample_id")["label"].nunique().eq(1).all()):
        raise ValueError("Invalid fold identifiers, split types, or inconsistent binary labels")
    tests = {}
    for fold, rows in splits.groupby("fold", sort=True):
        if not rows["sample_id"].is_unique or set(rows["sample_id"]) != set(ids):
            raise ValueError(f"Fold {fold} must assign every sample exactly once")
        for part in ("train", "val"):
            if set(rows.loc[rows["split"] == part, "label"]) != {0, 1}:
                raise ValueError(f"Fold {fold} {part} split must contain both classes")
        is_test = rows["split"] == "test"
        held_out = rows[is_test]
        if held_out.empty:
            raise ValueError(f"Fold {fold} has no test samples")
        if protocol.dataset == "ibd":
            projects = held_out["project"].unique()
            if len(projects) != 1 or not projects[0] or not is_test.equals(rows["project"].eq(projects[0])):
                raise ValueError(f"Fold {fold} must hold out one entire IBD project")
        else:
            official = rows["official_lodo_test"].astype(str).str.lower()
            if not official.isin(("true", "false")).all() or not is_test.equals(official.eq("true")):
                raise ValueError(f"Fold {fold} does not match the official CRC test split")
        tests[fold] = held_out
    held_out = pd.concat(tests.values(), ignore_index=True)
    if not held_out["sample_id"].is_unique or set(held_out["sample_id"]) != set(ids):
        raise ValueError("Each sample must be held out exactly once across the outer folds")
    return tests


def roc_auc(predictions):
    if predictions["label"].nunique() < 2:
        return None
    return float(roc_auc_score(predictions["label"], predictions["prob_positive"]))


def read_predictions(fold_dir, expected, scales):
    path = fold_dir / "scale_attention" / "test_final_scale_attention.csv"
    rows = pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False, float_precision="round_trip")
    if (not rows["split"].eq("test").all()
            or set(rows["scale_name"]) != {f"cluster_{k}" for k in scales}
            or rows.duplicated(["sample_id", "scale_name"]).any()
            or not rows.groupby("sample_id").size().eq(len(scales)).all()):
        raise ValueError(f"Incomplete or duplicate scale records in {path}")
    pred = rows[["sample_id", "label", "prob_ibd"]].drop_duplicates().rename(
        columns={"prob_ibd": "prob_positive"}
    )
    if not pred["sample_id"].is_unique or set(pred["sample_id"]) != set(expected["sample_id"]):
        raise ValueError(f"Predictions do not match the held-out sample IDs in {path}")
    keys = ["fold", "sample_id", "label"]
    if "project" in expected:
        keys.insert(1, "project")
    pred = expected[keys].merge(pred, on=["sample_id", "label"], how="left", validate="one_to_one")
    if not pred["prob_positive"].between(0, 1).all():
        raise ValueError(f"Missing probabilities, invalid scores, or mismatched labels in {path}")
    return pred


def trainer_args(protocol, data_dir, device, batch_size, epochs, patience):
    args = [
        "--single_run", "--data_dir", str(data_dir), "--split_file", str(data_dir / protocol.split_name),
        "--abundance_transform", "none", "--fusion", "gate",
        "--abundance_hidden", "256", "--phylo_hidden", "128", "--gcn_hidden_dim", "128",
        "--lr", "0.0002", "--batch_size", str(batch_size), "--epochs", str(epochs),
        "--patience", str(patience), "--seed", str(protocol.seed), "--device", device,
        "--scale_fusion", "attention", "--scale_attention_activation", "softmax",
        "--scale_attn_temperature", "1.0", "--attn_temperature", "0.5",
        "--cluster_input_layernorm", "--phylo_cluster_token_mode", "four_channel",
        "--phylo_four_channel_weight_transform", "log1p",
        "--use_scales", ",".join(map(str, protocol.scales)),
    ]
    if protocol.dataset == "ibd":
        args.extend(("--gate_init", "legacy"))
    return args


def run(protocol, data_dir, run_dir, device, batch_size, epochs, patience, folds=None):
    data_dir, run_dir = data_dir.resolve(), run_dir.resolve()
    tests = validate_prepared(data_dir, protocol)
    selected = list(tests) if folds is None else folds
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= tests.keys():
        raise ValueError(f"Choose distinct folds from {list(tests)}")
    if min(epochs, patience) < 1 or batch_size < 2:
        raise ValueError("Epochs and patience must be positive and batch size must be at least two")
    if protocol.dataset == "crc":
        splits = pd.read_csv(data_dir / protocol.split_name)
        train_sizes = splits[splits["split"] == "train"].groupby("fold").size()
        if any(train_sizes[fold] % batch_size == 1 for fold in selected):
            raise ValueError("This CRC batch size leaves a singleton training batch in a selected fold")

    trainer = Path(__file__).resolve().parent / protocol.dataset / "train.py"
    command = trainer_args(protocol, data_dir, device, batch_size, epochs, patience)
    config = {
        "dataset": protocol.dataset, "folds": selected, "checkpoint_selection": protocol.selection,
        "trainer_args": command,
        "data_sha256": {name: sha256(data_dir / name) for name in (*ASSETS, protocol.split_name)},
        "code_sha256": {name: sha256(trainer.with_name(name))
                        for name in ("train.py", "model.py", "dataset.py", "metrics.py")},
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "run_config.json", config)
    predictions, metrics = [], []
    for fold in selected:
        fold_dir = run_dir / f"fold_{fold:02d}"
        print(f"Starting {protocol.dataset.upper()} LODO fold {fold}/{protocol.cohort_count}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", str(trainer), *command,
             "--fold", str(fold), "--output_dir", str(fold_dir)],
            check=True,
        )
        pred = read_predictions(fold_dir, tests[fold], protocol.scales)
        result = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
        fold_auc = roc_auc(pred)
        recorded = result["test"]["roc_auc"]
        if not (np.isnan(recorded) if fold_auc is None else np.isclose(recorded, fold_auc)):
            raise ValueError(f"Fold {fold} prediction ROC-AUC disagrees with its trainer metrics")
        row = {"fold": fold, "n_test": len(pred), "roc_auc": fold_auc, "best_epoch": result["best_epoch"]}
        if "project" in pred:
            row["project"] = pred["project"].iloc[0]
        pred.to_csv(fold_dir / "test_predictions.csv", index=False)
        predictions.append(pred)
        metrics.append(row)
    combined = pd.concat(predictions, ignore_index=True)
    complete = set(selected) == tests.keys()
    pooled = roc_auc(combined)
    summary = {
        "dataset": protocol.dataset, "complete_lodo": complete, "folds": selected,
        "n_test_predictions": len(combined),
        "pooled_roc_auc": pooled if complete else None,
        "partial_pooled_roc_auc": pooled if not complete else None,
    }
    combined.to_csv(run_dir / "all_test_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(run_dir / "cohort_metrics.csv", index=False)
    write_json(run_dir / "lodo_summary.json", summary)
    return summary


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")

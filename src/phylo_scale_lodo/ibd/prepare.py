"""Prepare aligned 14-project IBD counts for the published LODO protocol."""

import json
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..workflow import PROTOCOLS, SCALES, sha256

SPLIT_NAME = PROTOCOLS["ibd"].split_name
STRUCTURE_FILES = (
    "sample_ids.csv",
    "ibd_metadata.csv",
    "otu_names.txt",
    "tree_graph_nodes.csv",
    "otu_graph_edges.npz",
    "deepwalk_initial_graph_node_embedding.npy",
    "hac_multiscale_clusters.npz",
)


def load_aligned_counts(source):
    counts = np.load(source / "X_all_aligned.npy", allow_pickle=False)
    ids = pd.read_csv(source / "sample_ids.csv", dtype=str).iloc[:, 0].to_numpy()
    meta = pd.read_csv(source / "ibd_metadata.csv", dtype={"SampleID": str, "project": str})
    if counts.shape != (8316, 1853) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Expected the nonnegative 8316 x 1853 aligned IBD count matrix")
    if not np.array_equal(ids, meta["SampleID"].to_numpy()) or not meta["SampleID"].is_unique:
        raise ValueError("Count rows, sample IDs and metadata must be in one-to-one order")
    if set(meta["label"]) != {0, 1} or meta["project"].isna().any() or meta["project"].nunique() != 14:
        raise ValueError("Expected 14 projects and the binary 0/1 labels")
    totals = counts.sum(axis=1, dtype=np.float64)
    if not np.allclose(totals, meta["count_sum"].to_numpy()):
        raise ValueError("Aligned matrix row totals disagree with the count metadata")
    otu_names = (source / "otu_names.txt").read_text(encoding="utf-8-sig").splitlines()
    nodes = pd.read_csv(source / "tree_graph_nodes.csv", dtype={"node_name": str})
    used = nodes["used_by_model"].astype(str).str.lower().isin(("true", "1", "yes"))
    if len(set(otu_names)) != counts.shape[1] or otu_names != nodes.loc[used, "node_name"].tolist():
        raise ValueError("OTU columns do not match the tree-node order consumed by Phylo-Scale")
    init = np.load(source / "deepwalk_initial_graph_node_embedding.npy", allow_pickle=False)
    with np.load(source / "otu_graph_edges.npz", allow_pickle=False) as graph:
        edges, weights = graph["edge_index"], graph["edge_weight"]
        if (init.shape != (len(nodes), 64) or not np.isfinite(init).all()
                or not np.array_equal(nodes["node_id"], np.arange(len(nodes)))
                or edges.shape != (2, len(weights)) or edges.min() < 0 or edges.max() >= len(nodes)
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("Invalid graph structure or DeepWalk initialization")
    with np.load(source / "hac_multiscale_clusters.npz", allow_pickle=False) as clusters:
        if set(clusters.files) != {f"cluster_{scale}" for scale in SCALES}:
            raise ValueError("Unexpected HAC scale set")
        for scale in SCALES:
            labels = clusters[f"cluster_{scale}"]
            if labels.shape != (counts.shape[1],) or len(np.unique(labels)) != scale:
                raise ValueError(f"Invalid cluster_{scale} membership")
    return counts, totals, ids, meta, otu_names


def make_splits(meta, seed, val_fraction):
    projects = meta["project"].to_numpy()
    labels = meta["label"].to_numpy()
    fold_rows, parts = [], []
    for fold, project in enumerate(sorted(set(projects)), start=1):
        test = np.flatnonzero(projects == project)
        other = np.flatnonzero(projects != project)
        fit, val = train_test_split(other, test_size=val_fraction, random_state=seed,
                                    stratify=labels[other])
        split = np.full(len(meta), "test", dtype=object)
        split[fit], split[val] = "train", "val"
        if set(labels[fit]) != {0, 1} or set(labels[val]) != {0, 1}:
            raise ValueError(f"Fold {fold} training and validation each need both classes")
        if not np.array_equal(split == "test", projects == project):
            raise ValueError(f"Fold {fold} does not hold out exactly project {project}")
        parts.append(pd.DataFrame({
            "fold": fold, "sample_id": meta["SampleID"], "split": split,
            "label": labels, "project": projects,
        }))
        fold_rows.append({
            "fold": fold, "project": project, "n_train": len(fit), "n_val": len(val),
            "n_test": len(test), "n_control": int((labels[test] == 0).sum()),
            "n_ibd": int((labels[test] == 1).sum()),
            "test_auc_defined": len(set(labels[test])) == 2,
        })
    splits = pd.concat(parts, ignore_index=True)
    held_out = splits.loc[splits["split"] == "test", "sample_id"]
    if not held_out.is_unique or set(held_out) != set(meta["SampleID"]):
        raise ValueError("Every sample must be tested exactly once across the 14 folds")
    return splits, pd.DataFrame(fold_rows)


def prepare(source, tree, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    source_files = [source / "X_all_aligned.npy", tree, *(source / n for n in STRUCTURE_FILES)]
    source_hashes = {str(path): sha256(path) for path in source_files}
    counts, totals, ids, meta, otu_names = load_aligned_counts(source)
    splits, folds = make_splits(meta, seed=42, val_fraction=0.10)
    relative = np.divide(counts, totals[:, None], out=np.zeros_like(counts, dtype=np.float32),
                         where=totals[:, None] > 0)
    if not np.allclose(relative.sum(axis=1), (totals > 0).astype(float), atol=1e-6):
        raise ValueError("TSS rows must sum to one, except for zero-count rows")

    output_dir.mkdir(parents=True, exist_ok=False)
    for name in STRUCTURE_FILES:
        shutil.copyfile(source / name, output_dir / name)
    shutil.copyfile(tree, output_dir / "reference_tree.nwk")
    np.save(output_dir / "X_all_aligned.npy", relative, allow_pickle=False)
    splits.to_csv(output_dir / SPLIT_NAME, index=False)
    folds.to_csv(output_dir / "lodo_folds.csv", index=False)
    manifest = {
        "source_sha256": source_hashes,
        "preprocessing": "TSS only: count / sample total; zero-count rows stay zero",
        "training_abundance_transform": "none",
        "n_samples": len(ids), "n_otus": len(otu_names), "n_projects": len(folds),
        "n_zero_count_samples": int((totals == 0).sum()),
        "n_projects_with_auc": int(folds["test_auc_defined"].sum()),
        "scales": list(SCALES), "split_seed": 42, "val_fraction": 0.10,
        "prepared_sha256": {p.name: sha256(p) for p in sorted(output_dir.iterdir())},
    }
    (output_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

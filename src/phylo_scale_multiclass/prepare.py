from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .io_utils import read_samples, write_json
from .metrics import CLASS_NAMES
from .prepare_graph import (
    build_tree_graph,
    graph_diagnostics,
    save_hac_clusters,
    set_seed,
    train_weighted_deepwalk,
    tree_leaf_distance_matrix,
)


SPLITS = ("train", "val", "test")


def make_split_table(labels, cfg, path=None, *, cv5=False, test_fraction=0.1):
    ids = labels.index.to_numpy()
    val_fraction = cfg["validation_fraction"]
    seed = cfg["split_seed"]
    if path is not None:
        table = read_samples(path, unique_ids=False)
        required = {"sample_id", "split"}
        if not required <= set(table.columns) or set(table.columns) - required - {"fold"}:
            raise ValueError("Splits CSV must have sample_id,split and optionally fold.")
        if "fold" not in table:
            table["fold"] = "1"
        if not table.fold.isin(("1", "2", "3", "4", "5")).all():
            raise ValueError("Fold values must be integers between 1 and 5.")
        table["fold"] = table.fold.astype(int)
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("Validation fraction must be between 0 and 1.")
        if not cv5 and not 0 < test_fraction < 1 - val_fraction:
            raise ValueError("Test and validation fractions must be positive and sum to less than 1.")
        frames = []
        try:
            if cv5:
                if labels.value_counts().min() < 5:
                    raise ValueError("Five-fold CV needs at least five samples per class.")
                outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                folds = ((ids[other], ids[test]) for other, test in outer.split(ids, labels))
                inner_fraction = val_fraction
            else:
                folds = [train_test_split(
                    ids, test_size=test_fraction, random_state=seed, stratify=labels
                )]
                inner_fraction = val_fraction / (1 - test_fraction)
            for fold, (other, test) in enumerate(folds, start=1):
                train, val = train_test_split(
                    other, test_size=inner_fraction, random_state=seed, stratify=labels.loc[other]
                )
                assignments = pd.Series(index=labels.index, dtype=object)
                for role, samples in zip(SPLITS, (train, val, test)):
                    assignments.loc[samples] = role
                frames.append(pd.DataFrame({
                    "sample_id": ids, "split": assignments.to_numpy(), "fold": fold,
                }))
        except ValueError as exc:
            raise ValueError(
                "Cannot stratify all five classes; adjust split fractions or supply --splits."
            ) from exc
        table = pd.concat(frames, ignore_index=True)

    folds = sorted(table.fold.unique())
    if folds not in ([1], [1, 2, 3, 4, 5]):
        raise ValueError("Provide either fold 1 only or all five folds numbered 1 through 5.")
    if not table.split.isin(SPLITS).all():
        raise ValueError("Splits must use train, val, and test.")
    for fold, rows in table.groupby("fold"):
        if rows.sample_id.duplicated().any() or set(rows.sample_id) != set(ids):
            raise ValueError(f"Fold {fold}: each abundance sample must appear exactly once.")
        for role, group in rows.groupby("split"):
            if set(labels.loc[group.sample_id]) != set(range(len(CLASS_NAMES))):
                raise ValueError(f"Fold {fold}: {role} must contain all five classes.")
        if set(rows.split) != set(SPLITS):
            raise ValueError(f"Fold {fold}: train, val, and test must all be present.")
        if (rows.split == "train").sum() % cfg["batch_size"] == 1:
            raise ValueError(
                f"Fold {fold} would have a one-sample BatchNorm batch. Choose another --batch-size."
            )
    if len(folds) == 5:
        held_out = table.loc[table.split == "test", "sample_id"]
        if held_out.duplicated().any() or set(held_out) != set(ids):
            raise ValueError("Five-fold CV must hold each sample out exactly once.")
    return table.assign(label=table.sample_id.map(labels)), [int(fold) for fold in folds]


def prepare_assets(abundance, tree, scales, cfg, output):
    prep = SimpleNamespace(**cfg["prepare"])
    set_seed(prep.seed)
    features = abundance.columns.tolist()
    distances = tree_leaf_distance_matrix(tree, features)
    graph = build_tree_graph(tree, features, prep.similarity_mode, prep.similarity_gamma)
    src, dst, lengths, weights, edge_index, edge_weight, _, nodes, tree_info = graph
    output.mkdir()
    np.save(output / "X_all_aligned.npy", abundance.to_numpy(dtype=np.float32))
    pd.DataFrame({"Sample_ID": abundance.index}).to_csv(output / "sample_ids.csv", index=False)
    pd.Series(features).to_csv(output / "otu_names.txt", index=False, header=False)
    nodes.to_csv(output / "tree_graph_nodes.csv", index=False)
    np.savez(
        output / "otu_graph_edges.npz", edge_index=edge_index, edge_weight=edge_weight,
        undirected_src=src, undirected_dst=dst, undirected_branch_length=lengths,
        undirected_weight=weights,
    )
    actual = save_hac_clusters(distances.to_numpy(dtype=np.float32), features, scales, output)
    embedding = train_weighted_deepwalk(
        prep, len(nodes), edge_index, edge_weight, output, torch.device(cfg["device"]),
        save_name="deepwalk_initial_graph_node_embedding.npy",
    )
    if not np.isfinite(embedding).all():
        raise ValueError("DeepWalk produced non-finite features.")
    write_json(output / "prepare_report.json", {
        "samples": len(abundance), "features": len(features), "used_scales": scales,
        "actual_clusters": actual, "tree": tree_info,
        "graph": graph_diagnostics(len(nodes), src, dst), "prepare_args": cfg["prepare"],
    })

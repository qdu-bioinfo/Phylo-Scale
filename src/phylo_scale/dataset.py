from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def transform_abundance(x, transform):
    if transform == "none":
        return x.astype(np.float32)
    if transform == "log1p":
        return np.log1p(x).astype(np.float32)
    if transform == "total":
        denom = x.sum()
        return (x / denom).astype(np.float32) if denom > 0 else x.astype(np.float32)
    if transform == "log_total":
        x = np.log1p(x)
        denom = x.sum()
        return (x / denom).astype(np.float32) if denom > 0 else x.astype(np.float32)
    if transform == "tss_sqrt_total":
        denom = x.sum()
        x = (x / denom) if denom > 0 else x
        x = np.sqrt(x)
        denom = x.sum()
        return (x / denom).astype(np.float32) if denom > 0 else x.astype(np.float32)
    raise ValueError(f"Unknown abundance_transform: {transform}")


class GraphMultiScaleIBDDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split,
        abundance_transform="none",
        split_file="ibd_cv5_split_long.csv",
        fold=None,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.abundance_transform = abundance_transform

        x = np.load(self.data_dir / "X_all_aligned.npy").astype(np.float32)
        sample_ids = pd.read_csv(
            self.data_dir / "sample_ids.csv", dtype=str, keep_default_na=False
        ).iloc[:, 0].to_numpy()
        split_path = Path(split_file)
        if not split_path.is_absolute():
            data_dir_split_path = self.data_dir / split_path
            if data_dir_split_path.exists():
                split_path = data_dir_split_path
        if not split_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_path}")
        split_df = pd.read_csv(
            split_path,
            dtype={name: str for name in ("sample_id", "Sample_ID", "SampleID", "row_index")},
            keep_default_na=False,
        )

        sample_col = next(
            (name for name in ("sample_id", "Sample_ID", "SampleID", "row_index") if name in split_df.columns),
            None,
        )
        if sample_col is None:
            raise ValueError(
                f"Split file must contain sample_id, Sample_ID, SampleID, or row_index: {split_path}"
            )
        split_df[sample_col] = split_df[sample_col].astype(str)

        if fold is not None:
            if "fold" not in split_df.columns:
                raise ValueError(f"--fold requires a 'fold' column in split file: {split_path}")
            split_df = split_df[split_df["fold"].astype(int) == int(fold)].copy()
            if split_df.empty:
                raise ValueError(f"No samples found for fold={fold!r} in split file: {split_path}")

        if "label" in split_df.columns:
            labels = split_df.set_index(sample_col)["label"].astype(np.float32)
        else:
            label_df = pd.read_csv(
                self.data_dir / "ibd_label.csv",
                dtype={"Sample_ID": str},
                keep_default_na=False,
            )
            label_df["Sample_ID"] = label_df["Sample_ID"].astype(str)
            labels = label_df.set_index("Sample_ID")["label"].astype(np.float32)

        if split_df[sample_col].duplicated().any():
            raise ValueError(f"Duplicate sample IDs within fold={fold}: {split_path}")
        missing = sorted(set(sample_ids) - set(split_df[sample_col]))
        extra = sorted(set(split_df[sample_col]) - set(sample_ids))
        if missing or extra:
            raise ValueError(
                f"Prepared data and split samples differ. missing={missing[:10]}, extra={extra[:10]}"
            )

        split_map = split_df.set_index(sample_col)["split"].astype(str)
        keep = np.asarray([split_map[sid] == split for sid in sample_ids], dtype=bool)
        self.sample_ids = sample_ids[keep]
        self.x = x[keep]
        self.y = np.asarray([labels[sid] for sid in self.sample_ids], dtype=np.float32)

        if len(self.x) == 0:
            raise ValueError(f"No samples found for split={split!r}.")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x = transform_abundance(self.x[idx], self.abundance_transform)
        y = self.y[idx]
        return {
            "sample_id": self.sample_ids[idx],
            "abundance": torch.from_numpy(x),
            "label": torch.tensor(y, dtype=torch.float32),
        }

# 加载的是 prepare 阶段生成好的 OTU embedding
def load_graph_multiscale_assets(data_dir, device=None):
    data_dir = Path(data_dir)
    initial_node_embedding = np.load(
        data_dir / "deepwalk_initial_graph_node_embedding.npy"
    ).astype(np.float32)
    edges = np.load(data_dir / "otu_graph_edges.npz")
    edge_index = torch.from_numpy(edges["edge_index"].astype(np.int64))
    edge_weight = torch.from_numpy(edges["edge_weight"].astype(np.float32))

    node_table = pd.read_csv(data_dir / "tree_graph_nodes.csv")
    used = node_table["used_by_model"]
    if used.dtype == object:
        used = used.astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        used = used.astype(bool)
    otu_node_indices = torch.from_numpy(
        node_table.loc[used, "node_id"].to_numpy(dtype=np.int64)
    )

    clusters = np.load(data_dir / "hac_multiscale_clusters.npz")
    cluster_tensors = {}
    for key in sorted(clusters.files, key=lambda x: int(x.split("_")[1])):
        cluster_tensors[key] = torch.from_numpy(clusters[key].astype(np.int64))

    initial_node_embedding = torch.from_numpy(initial_node_embedding)
    if device is not None:
        initial_node_embedding = initial_node_embedding.to(device)
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)
        otu_node_indices = otu_node_indices.to(device)
        cluster_tensors = {k: v.to(device) for k, v in cluster_tensors.items()}
    return initial_node_embedding, edge_index, edge_weight, otu_node_indices, cluster_tensors

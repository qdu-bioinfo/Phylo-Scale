import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.distance import squareform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 检查距离矩阵行列OTU顺序是否一致，是否是对称矩阵，用于后面的HAC聚类
def read_distance_matrix(path):
    dist_df = pd.read_csv(path, index_col=0)
    dist_df.index = dist_df.index.astype(str)
    dist_df.columns = dist_df.columns.astype(str)
    if list(dist_df.index) != list(dist_df.columns):
        raise ValueError("Distance matrix row OTUs and column OTUs are not in the same order.")
    dist = dist_df.to_numpy(dtype=np.float32)
    if not np.allclose(dist, dist.T, atol=1e-5):
        raise ValueError("Distance matrix is not symmetric.")
    return dist_df, dist

def _decode_hdf5_strings(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def read_biom_hdf5(path):
    """Read a BIOM 2.x HDF5 table as samples x OTUs without requiring biom-format."""
    with h5py.File(path, "r") as handle:
        sample_ids = _decode_hdf5_strings(handle["sample/ids"][:])
        otu_ids = _decode_hdf5_strings(handle["observation/ids"][:])
        matrix_group = handle["sample/matrix"]
        matrix = csr_matrix(
            (
                matrix_group["data"][:],
                matrix_group["indices"][:],
                matrix_group["indptr"][:],
            ),
            shape=(len(sample_ids), len(otu_ids)),
        ).toarray().astype(np.float32)
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate sample IDs in BIOM table: {path}")
    if len(otu_ids) != len(set(otu_ids)):
        raise ValueError(f"Duplicate OTU IDs in BIOM table: {path}")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError(f"BIOM table contains invalid abundance values: {path}")
    return sample_ids, otu_ids, matrix


def save_aligned_abundance(sample_ids, otu_order, matrix, output_dir):
    aligned_csv = output_dir / "crc_abundance_aligned_to_tree.csv"
    aligned = pd.DataFrame(matrix, columns=otu_order)
    aligned.insert(0, "sample_id", sample_ids)
    aligned.to_csv(aligned_csv, index=False)
    np.save(output_dir / "X_all_aligned.npy", matrix.astype(np.float32))
    pd.DataFrame({"sample_id": sample_ids}).to_csv(
        output_dir / "sample_ids.csv", index=False
    )
    return aligned_csv

# 把距离转成相似度权重，默认使用fixed_gamma（MDeep）
def distance_to_similarity(edge_distances, mode="adaptive_sigma", gamma=4.0):
    if mode == "adaptive_sigma":
        sigma = float(np.median(edge_distances))
        if sigma <= 0:
            raise ValueError("Median edge distance is non-positive; cannot compute similarity weights.")
        weights = np.exp(-edge_distances / sigma).astype(np.float32)
        return weights, sigma
    if mode == "fixed_gamma":
        if gamma <= 0:
            raise ValueError("--similarity_gamma must be positive when using fixed_gamma.")
        weights = np.exp(-gamma * edge_distances).astype(np.float32)
        sigma = float(np.median(edge_distances))
        return weights, sigma
    raise ValueError(f"Unknown similarity mode: {mode}")


class NewickNode:
    def __init__(self, name="", length=None, children=None):
        self.name = name
        self.length = length
        self.children = children or []

    @property
    def is_leaf(self):
        return len(self.children) == 0


def parse_newick(text):
    text = text.strip()
    if not text:
        raise ValueError("Newick tree is empty.")
    idx = 0

    def skip_ws():
        nonlocal idx
        while idx < len(text) and text[idx].isspace():
            idx += 1

    def parse_label():
        nonlocal idx
        skip_ws()
        start = idx
        while idx < len(text) and text[idx] not in ":,();":
            idx += 1
        return text[start:idx].strip()

    def parse_length():
        nonlocal idx
        skip_ws()
        if idx >= len(text) or text[idx] != ":":
            return None
        idx += 1
        skip_ws()
        start = idx
        while idx < len(text) and text[idx] not in ",();":
            idx += 1
        value = text[start:idx].strip()
        if not value:
            raise ValueError("Encountered an empty branch length in Newick tree.")
        return float(value)

    def parse_subtree():
        nonlocal idx
        skip_ws()
        if idx >= len(text):
            raise ValueError("Unexpected end of Newick tree.")
        if text[idx] == "(":
            idx += 1
            children = []
            while True:
                children.append(parse_subtree())
                skip_ws()
                if idx >= len(text):
                    raise ValueError("Unclosed internal node in Newick tree.")
                if text[idx] == ",":
                    idx += 1
                    continue
                if text[idx] == ")":
                    idx += 1
                    break
                raise ValueError(f"Unexpected character {text[idx]!r} in Newick tree.")
            name = parse_label()
            length = parse_length()
            return NewickNode(name=name, length=length, children=children)
        name = parse_label()
        if not name:
            raise ValueError("Encountered an unnamed leaf in Newick tree.")
        length = parse_length()
        return NewickNode(name=name, length=length)

    root = parse_subtree()
    skip_ws()
    if idx < len(text) and text[idx] == ";":
        idx += 1
    skip_ws()
    if idx != len(text):
        raise ValueError(f"Unexpected trailing Newick text: {text[idx:idx + 20]!r}")
    return root


def iter_leaves(node):
    if node.is_leaf:
        yield node
    else:
        for child in node.children:
            yield from iter_leaves(child)


def tree_leaf_distance_matrix(tree_file, otu_order):
    """Compute patristic leaf distances in the exact abundance-feature order."""
    root = parse_newick(Path(tree_file).read_text(encoding="utf-8"))
    nodes = []
    edges = []

    def visit(node):
        node_id = len(nodes)
        nodes.append(node)
        for child in node.children:
            if child.length is None:
                raise ValueError(f"Missing branch length for child node {child.name!r}.")
            if child.length < 0:
                raise ValueError("Tree contains negative branch lengths.")
            child_id = visit(child)
            edges.append((node_id, child_id, float(child.length)))
        return node_id

    visit(root)
    leaf_to_id = {}
    for node_id, node in enumerate(nodes):
        if node.is_leaf:
            name = str(node.name)
            if name in leaf_to_id:
                raise ValueError(f"Duplicate tree leaf name: {name}")
            leaf_to_id[name] = node_id

    otu_order = [str(x) for x in otu_order]
    missing = sorted(set(otu_order) - set(leaf_to_id))
    extra = sorted(set(leaf_to_id) - set(otu_order))
    if missing or extra:
        raise ValueError(
            f"Abundance/tree OTUs differ. missing_in_tree={missing[:10]}, "
            f"extra_in_tree={extra[:10]}"
        )

    rows = []
    cols = []
    values = []
    for src, dst, length in edges:
        rows.extend([src, dst])
        cols.extend([dst, src])
        values.extend([length, length])
    graph = csr_matrix((values, (rows, cols)), shape=(len(nodes), len(nodes)))
    leaf_ids = np.asarray([leaf_to_id[otu] for otu in otu_order], dtype=np.int64)
    dist = dijkstra(graph, directed=False, indices=leaf_ids)[:, leaf_ids]
    if not np.all(np.isfinite(dist)):
        raise ValueError("Tree is disconnected; leaf distances contain non-finite values.")
    if not np.allclose(dist, dist.T, atol=1e-8):
        raise ValueError("Tree-derived leaf distance matrix is not symmetric.")
    return pd.DataFrame(dist.astype(np.float32), index=otu_order, columns=otu_order)


def build_tree_graph(tree_file, otu_order, similarity_mode="fixed_gamma", similarity_gamma=4.0):
    root = parse_newick(Path(tree_file).read_text(encoding="utf-8"))
    otu_order = [str(x) for x in otu_order]
    otu_set = set(otu_order)
    leaves = list(iter_leaves(root))
    leaf_names = [str(leaf.name) for leaf in leaves]
    leaf_set = set(leaf_names)
    # 检查 tree leaves 是否覆盖全部模型 OTU。没有全部覆盖则报错
    missing = [otu for otu in otu_order if otu not in leaf_set]
    if missing:
        raise ValueError(
            "Tree is missing OTUs that are present in the distance/count data. "
            f"First missing OTUs: {missing[:10]}"
        )
# 给模型真正使用的 OTU 叶节点分配固定编号
    node_ids = {otu: idx for idx, otu in enumerate(otu_order)}
    node_rows = [
        {
            "node_id": idx,
            "node_name": otu,
            "node_type": "otu_leaf",
            "used_by_model": True,
        }
        for idx, otu in enumerate(otu_order)
    ]

    extra_leaf_names = sorted(leaf_set - otu_set)
    for name in extra_leaf_names:
        node_ids[name] = len(node_ids)
        node_rows.append(
            {
                "node_id": node_ids[name],
                "node_name": name,
                "node_type": "extra_leaf",
                "used_by_model": False,
            }
        )

    internal_counter = 0
# 给内部节点分配编号
    def get_node_id(node):
        nonlocal internal_counter
        if node.is_leaf:
            return node_ids[str(node.name)]
        node_id = getattr(node, "_node_id", None)
        if node_id is None:
            node_id = len(node_ids)
            internal_name = f"internal_{internal_counter}"
            internal_counter += 1
            node_ids[internal_name] = node_id
            node._node_id = node_id
            node_rows.append(
                {
                    "node_id": node_id,
                    "node_name": internal_name,
                    "node_type": "internal",
                    "used_by_model": False,
                }
            )
        return node_id

    src = []  #边的起点，也就是父节点 ID
    dst = []  #边的终点，也就是子节点 ID
    branch_lengths = []  #这条边对应的分支长度
# 遍历整棵树，生成边
    def visit(node):
        parent_id = get_node_id(node)
        for child in node.children:
            if child.length is None:
                raise ValueError(
                    "Every non-root tree edge must have a branch length. "
                    f"Missing length for child node {child.name!r}."
                )
            child_id = get_node_id(child)
            src.append(parent_id)
            dst.append(child_id)
            branch_lengths.append(float(child.length))
            visit(child)

    visit(root)
    # 检查边长度是否合法
    edge_distances = np.asarray(branch_lengths, dtype=np.float32)
    if len(edge_distances) == 0:
        raise ValueError("Tree graph has no edges.")
    if np.any(edge_distances < 0):
        raise ValueError("Tree contains negative branch lengths.")
    # 把分支长度转换成边权重
    weights, sigma = distance_to_similarity(
        edge_distances,
        mode=similarity_mode,
        gamma=similarity_gamma,
    )
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    # 构建无向图的 edge_index
    edge_index = np.vstack(
        [np.concatenate([src, dst]), np.concatenate([dst, src])]
    ).astype(np.int64)
    edge_weight = np.concatenate([weights, weights]).astype(np.float32)
    # 生成节点信息表,记录用到的OTU、内部节点、额外的OTU
    node_table = pd.DataFrame(node_rows).sort_values("node_id").reset_index(drop=True)
    # 记录图构建过程的基本信息。
    metadata = {
        "tree_file": str(tree_file),
        "tree_leaf_count": int(len(leaf_names)),
        "tree_extra_leaf_count": int(len(extra_leaf_names)),
        "tree_internal_node_count": int(internal_counter),
        "model_otu_count": int(len(otu_order)),
        "tree_total_node_count": int(len(node_rows)),
        "tree_edge_count": int(len(src)),
        "tree_extra_leaf_names_first10": extra_leaf_names[:10],
    }
    return src, dst, edge_distances, weights, edge_index, edge_weight, sigma, node_table, metadata

# 旧 threshold graph 的构建函数。它还保留在这个文件里，用于对照实验
def build_threshold_graph(dist, distance_quantile, similarity_mode="adaptive_sigma", similarity_gamma=4.0):
    n = dist.shape[0]
    offdiag = ~np.eye(n, dtype=bool)
    valid = offdiag & np.isfinite(dist) & (dist > 0)
    nonzero_distances = dist[valid]
    tau = float(np.quantile(nonzero_distances, distance_quantile))

    upper = np.triu(np.ones_like(dist, dtype=bool), k=1)
    edge_mask = upper & np.isfinite(dist) & (dist > 0) & (dist < tau)
    src, dst = np.where(edge_mask)
    edge_distances = dist[src, dst].astype(np.float32)
    if len(edge_distances) == 0:
        raise ValueError(
            "No edges were created. Increase --distance_quantile or check the distance matrix."
        )
    weights, sigma = distance_to_similarity(
        edge_distances,
        mode=similarity_mode,
        gamma=similarity_gamma,
    )
    edge_index = np.vstack(
        [np.concatenate([src, dst]), np.concatenate([dst, src])]
    ).astype(np.int64)
    edge_weight = np.concatenate([weights, weights]).astype(np.float32)
    return src.astype(np.int64), dst.astype(np.int64), edge_distances, weights, edge_index, edge_weight, tau, sigma

# 统计图的基本性质，节点数、无向边数、平均度、孤立点数量
def graph_diagnostics(num_nodes, undirected_src, undirected_dst):
    num_edges = int(len(undirected_src))
    row = np.concatenate([undirected_src, undirected_dst])
    col = np.concatenate([undirected_dst, undirected_src])
    data = np.ones(len(row), dtype=np.float32)
    adj = coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes)).tocsr()
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    n_components, labels = connected_components(adj, directed=False, return_labels=True)
    component_sizes = np.bincount(labels, minlength=n_components)
    return {
        "num_nodes": int(num_nodes),
        "num_undirected_edges": num_edges,
        "avg_degree": float((2 * num_edges) / num_nodes),
        "isolated_nodes": int(np.sum(degrees == 0)),
        "connected_components": int(n_components),
        "largest_component_size": int(component_sizes.max()) if len(component_sizes) else 0,
    }

# Build the 10 HAC scales from tree-derived OTU distances.
def save_hac_clusters(dist, otu_order, cluster_sizes, output_dir):
    condensed = squareform(dist.astype(np.float64), checks=False)
# 一个 cluster 中所有 OTU 与另一个 cluster 中所有 OTU 两两距离的平均值。
    z = linkage(condensed, method="average")

    clusters = {}
    rows = {"otu": otu_order}
    # fcluster() 把层次聚类树切成不同数量的 cluster，按照“最大 cluster 数量”来切树
    for k in cluster_sizes:
        ids = fcluster(z, t=k, criterion="maxclust").astype(np.int64) - 1
        clusters[f"cluster_{k}"] = ids
        rows[f"cluster_{k}"] = ids
    np.savez(output_dir / "hac_multiscale_clusters.npz", **clusters)
    pd.DataFrame(rows).to_csv(output_dir / "hac_multiscale_clusters.csv", index=False)
    return {str(k): int(len(np.unique(v))) for k, v in zip(cluster_sizes, clusters.values())}


# 把 edge_index 和 edge_weight 转成每个节点的邻居列表和转移概率。权重大，随机游走时更容易走到那个邻居
def make_adjacency_lists(num_nodes, edge_index, edge_weight):
    neighbors = [[] for _ in range(num_nodes)]
    weights = [[] for _ in range(num_nodes)]
    for src, dst, w in zip(edge_index[0], edge_index[1], edge_weight):
        neighbors[int(src)].append(int(dst))
        weights[int(src)].append(float(w))
    probs = []
    for ws in weights:
        arr = np.asarray(ws, dtype=np.float64)
        probs.append(arr / arr.sum() if arr.size else arr)
    return neighbors, probs


def generate_weighted_walks(num_nodes, neighbors, probs, num_walks, walk_length):
    walks = []
    nodes = np.arange(num_nodes)
    for _ in range(num_walks):
        np.random.shuffle(nodes)
        for start in nodes:
            walk = [int(start)]
            cur = int(start)
            for _ in range(walk_length - 1):
                if not neighbors[cur]:
                    break
                cur = int(np.random.choice(neighbors[cur], p=probs[cur]))
                walk.append(cur)
            walks.append(walk)
    return walks


# 完整训练 Weighted DeepWalk，并保存初始图节点 embedding。deepwalk_initial_graph_node_embedding.npy
def train_weighted_deepwalk(
    args,
    num_nodes,
    edge_index,
    edge_weight,
    output_dir,
    device,
    save_name="deepwalk_initial_otu_embedding.npy",
):
    neighbors, probs = make_adjacency_lists(num_nodes, edge_index, edge_weight)
    walks = generate_weighted_walks(
        num_nodes, neighbors, probs, args.deepwalk_num_walks, args.deepwalk_walk_length
    )
    if not walks or all(len(walk) < 2 for walk in walks):
        raise ValueError("Weighted DeepWalk produced no usable walk sentences.")

    sentences = [[str(node) for node in walk] for walk in walks]
    model = Word2Vec(
        sentences=sentences,
        vector_size=args.embedding_dim,
        window=args.deepwalk_window_size,
        sg=1,
        hs=1,
        negative=0,
        min_count=0,
        workers=args.deepwalk_workers,
        epochs=args.deepwalk_epochs,
        seed=args.seed,
    )

    embedding = np.zeros((num_nodes, args.embedding_dim), dtype=np.float32)
    missing = []
    for node_id in range(num_nodes):
        token = str(node_id)
        if token in model.wv:
            embedding[node_id] = model.wv[token]
        else:
            missing.append(node_id)
    if missing:
        raise ValueError(f"Word2Vec did not learn embeddings for nodes: {missing[:10]}")

    np.save(output_dir / save_name, embedding)
    return embedding

# Unused legacy offline GCN autoencoder. This prepare script only writes
# DeepWalk initialization; the classifier trains its own GCN in model.py.
"""

# 两层 GCN encoder。它接收 DeepWalk embedding 作为初始节点特征，然后通过图结构传播信息
class GCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, norm_adj):
        h = torch.sparse.mm(norm_adj, x)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = torch.sparse.mm(norm_adj, h)
        return self.lin2(h)

# 构造 GCN 使用的归一化稀疏邻接矩阵
def make_normalized_sparse_adj(num_nodes, edge_index, edge_weight, device):
    self_edges = np.arange(num_nodes, dtype=np.int64)
    rows = np.concatenate([edge_index[0], self_edges])
    cols = np.concatenate([edge_index[1], self_edges])
    vals = np.concatenate([edge_weight, np.ones(num_nodes, dtype=np.float32)])
    degree = np.bincount(rows, weights=vals, minlength=num_nodes).astype(np.float32)
    norm_vals = vals / np.sqrt(degree[rows] * degree[cols])
    indices = torch.from_numpy(np.vstack([rows, cols])).long().to(device)
    values = torch.from_numpy(norm_vals.astype(np.float32)).to(device)
    return torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()

# Optional standalone GCN autoencoder retained from the original prepare code.
def train_gcn_autoencoder(
    args,
    initial_embedding,
    edge_index,
    edge_weight,
    output_dir,
    device,
    save_name="graph_otu_embedding.npy",
):
    num_nodes = initial_embedding.shape[0]
    norm_adj = make_normalized_sparse_adj(num_nodes, edge_index, edge_weight, device)
    x = torch.from_numpy(initial_embedding).float().to(device)
    undirected_edge_count = edge_index.shape[1] // 2
    pos_edges = torch.from_numpy(edge_index[:, :undirected_edge_count]).long().to(device)
    pos_weight = torch.from_numpy(edge_weight[:undirected_edge_count]).float().to(device)

    edge_set = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    rng = np.random.default_rng(args.seed)

    def sample_negative_edges(num_samples):
        neg = []
        while len(neg) < num_samples:
            src = rng.integers(0, num_nodes, size=num_samples)
            dst = rng.integers(0, num_nodes, size=num_samples)
            for s, d in zip(src, dst):
                s = int(s)
                d = int(d)
                if s != d and (s, d) not in edge_set and (d, s) not in edge_set:
                    neg.append((s, d))
                    if len(neg) == num_samples:
                        break
        return torch.tensor(neg, dtype=torch.long, device=device).t()

    model = GCNEncoder(
        args.embedding_dim, args.gae_hidden_dim, args.gae_output_dim, args.gae_dropout
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.gae_lr, weight_decay=args.gae_weight_decay)

    for epoch in range(args.gae_epochs):
        model.train()
        z = model(x, norm_adj)
        neg_edges = sample_negative_edges(pos_edges.shape[1])
        pos_score = torch.sum(z[pos_edges[0]] * z[pos_edges[1]], dim=1)
        neg_score = torch.sum(z[neg_edges[0]] * z[neg_edges[1]], dim=1)
        pos_target = pos_weight / pos_weight.max().clamp_min(1e-8)
        pos_loss = F.binary_cross_entropy_with_logits(pos_score, pos_target)
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        loss = pos_loss + neg_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"GAE epoch {epoch + 1}/{args.gae_epochs}, loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        final_embedding = model(x, norm_adj).detach().cpu().numpy().astype(np.float32)
    np.save(output_dir / save_name, final_embedding)
    return final_embedding
"""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare PhyloGCNE CRC 16S LODO data for Phylo-Scale."
    )
    parser.add_argument("--biom_file", required=True, type=Path)
    parser.add_argument("--metadata_file", required=True, type=Path)
    parser.add_argument("--tree_file", required=True, type=Path)
    parser.add_argument("--lodo_dir", required=True, type=Path)
    parser.add_argument(
        "--validation_fraction",
        type=float,
        default=0.1,
        help="Stratified fraction split from each official LODO training set.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--graph_source",
        choices=["tree", "threshold"],
        default="tree",
        help=(
            "Graph used for DeepWalk+GCN OTU embedding. 'tree' uses the Newick "
            "phylogenetic tree; 'threshold' keeps the previous OTU-OTU distance "
            "threshold graph."
        ),
    )
    parser.add_argument("--distance_quantile", type=float, default=0.10)
    parser.add_argument(
        "--similarity_mode",
        choices=["adaptive_sigma", "fixed_gamma"],
        default="fixed_gamma",
        help="How to convert selected edge distances into similarity weights.",
    )
    parser.add_argument(
        "--similarity_gamma",
        type=float,
        default=4.0,
        help="Gamma for fixed_gamma similarity: weight = exp(-gamma * distance).",
    )
    parser.add_argument(
        "--cluster_sizes",
        type=int,
        nargs="+",
        default=[500, 300, 200, 150, 100, 80, 50, 40, 30, 20],
        help=(
            "Expanded HAC cut sizes from fine to coarse. Clusters remain hard HAC "
            "assignments; the model learns how to weight these scales."
        ),
    )
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--deepwalk_num_walks", type=int, default=8)
    parser.add_argument("--deepwalk_walk_length", type=int, default=40)
    parser.add_argument("--deepwalk_window_size", type=int, default=5)
    parser.add_argument("--deepwalk_epochs", type=int, default=5)
    parser.add_argument("--deepwalk_workers", type=int, default=1)
    parser.add_argument("--gae_hidden_dim", type=int, default=128)
    parser.add_argument("--gae_output_dim", type=int, default=64)
    parser.add_argument("--gae_epochs", type=int, default=100)
    parser.add_argument("--gae_lr", type=float, default=0.001)
    parser.add_argument("--gae_weight_decay", type=float, default=1e-5)
    parser.add_argument("--gae_dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def prepare(args):
    set_seed(args.seed)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    biom_file = args.biom_file.resolve()
    metadata_file = args.metadata_file.resolve()
    tree_file = args.tree_file.resolve()
    lodo_dir = args.lodo_dir.resolve()

    sample_ids, otu_order, abundance = read_biom_hdf5(biom_file)
    if not np.allclose(abundance.sum(axis=1, dtype=np.float64), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Expected official CRC relative abundances with row sums near one")
    metadata = pd.read_csv(metadata_file, sep="\t", dtype={"sample_id": str}, keep_default_na=False)
    required_columns = {"sample_id", "group"}
    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"Metadata is missing columns: {sorted(required_columns - set(metadata.columns))}"
        )
    if metadata["sample_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate sample IDs.")
    if set(sample_ids) != set(metadata["sample_id"]):
        raise ValueError("Full BIOM and metadata sample IDs do not match exactly.")
    metadata = metadata.set_index("sample_id").loc[sample_ids].reset_index()
    labels = pd.to_numeric(metadata["group"])
    if set(labels) != {0, 1}:
        raise ValueError("CRC group labels must be binary 0/1 values.")
    metadata["label"] = labels.astype(int)
    label_df = metadata[["sample_id", "group", "label"]].copy()

    label_map = label_df.set_index("sample_id")["label"].astype(int)
    split_rows = []
    fold_counts = []
    for fold in range(1, 7):
        official_train_ids, train_otus, _ = read_biom_hdf5(
            lodo_dir / f"train_{fold}.biom"
        )
        official_test_ids, test_otus, _ = read_biom_hdf5(
            lodo_dir / f"test_{fold}.biom"
        )
        if train_otus != otu_order or test_otus != otu_order:
            raise ValueError(f"LODO fold {fold} OTU order differs from table.biom.")
        train_set = set(official_train_ids)
        test_set = set(official_test_ids)
        if train_set & test_set or train_set | test_set != set(sample_ids):
            raise ValueError(f"Invalid official train/test partition for LODO fold {fold}.")

        fit_ids, val_ids = train_test_split(
            official_train_ids,
            test_size=args.validation_fraction,
            stratify=[int(label_map[sid]) for sid in official_train_ids],
            random_state=args.seed,
        )
        split_map = {sid: "train" for sid in fit_ids}
        split_map.update({sid: "val" for sid in val_ids})
        split_map.update({sid: "test" for sid in official_test_ids})
        for sample_index, sid in enumerate(sample_ids):
            split_rows.append(
                {
                    "sample_id": sid,
                    "sample_index": sample_index,
                    "fold": fold,
                    "split": split_map[sid],
                    "label": int(label_map[sid]),
                    "official_lodo_test": sid in test_set,
                }
            )
        fold_counts.append(
            {
                "fold": fold,
                "train": len(fit_ids),
                "val": len(val_ids),
                "test": len(official_test_ids),
            }
        )
    split_df = pd.DataFrame(split_rows)
    held_out = split_df.loc[split_df["split"] == "test", "sample_id"]
    if not held_out.is_unique or set(held_out) != set(sample_ids):
        raise ValueError("Every sample must be tested exactly once across the six official folds")

    dist_df = tree_leaf_distance_matrix(tree_file, otu_order)
    dist = dist_df.to_numpy(dtype=np.float32)
    output_dir.mkdir(parents=True, exist_ok=False)
    dist_df.to_csv(output_dir / "crc_tree_leaf_distances.csv")
    aligned_csv = save_aligned_abundance(sample_ids, otu_order, abundance, output_dir)
    label_df.to_csv(output_dir / "crc_label.csv", index=False)
    split_df.to_csv(output_dir / "crc_lodo_split_long.csv", index=False)
    pd.Series(otu_order).to_csv(output_dir / "otu_names.txt", index=False, header=False)

    if args.graph_source == "tree":
        (
            src,
            dst,
            edge_distances,
            weights,
            edge_index,
            edge_weight,
            sigma,
            node_table,
            tree_metadata,
        ) = build_tree_graph(
            tree_file,
            otu_order,
            similarity_mode=args.similarity_mode,
            similarity_gamma=args.similarity_gamma,
        )
        node_table.to_csv(output_dir / "tree_graph_nodes.csv", index=False)
        graph_num_nodes = int(tree_metadata["tree_total_node_count"])
        otu_embedding_indices = np.arange(len(otu_order), dtype=np.int64)
        diagnostics = graph_diagnostics(graph_num_nodes, src, dst)
        diagnostics.update(
            {
                "graph_source": "tree",
                "distance_quantile": None,
                "similarity_mode": args.similarity_mode,
                "similarity_gamma": float(args.similarity_gamma),
                "tau": None,
                "sigma": sigma,
                "num_directed_edges_in_edge_index": int(edge_index.shape[1]),
                **tree_metadata,
            }
        )
        np.savez(
            output_dir / "otu_graph_edges.npz",
            undirected_src=src,
            undirected_dst=dst,
            undirected_branch_length=edge_distances,
            undirected_weight=weights,
            edge_index=edge_index,
            edge_weight=edge_weight,
            sigma=np.array(sigma, dtype=np.float32),
        )
    else:
        (
            src,
            dst,
            edge_distances,
            weights,
            edge_index,
            edge_weight,
            tau,
            sigma,
        ) = build_threshold_graph(
            dist,
            args.distance_quantile,
            similarity_mode=args.similarity_mode,
            similarity_gamma=args.similarity_gamma,
        )
        graph_num_nodes = dist.shape[0]
        otu_embedding_indices = np.arange(len(otu_order), dtype=np.int64)
        diagnostics = graph_diagnostics(graph_num_nodes, src, dst)
        diagnostics.update(
            {
                "graph_source": "threshold",
                "distance_quantile": float(args.distance_quantile),
                "similarity_mode": args.similarity_mode,
                "similarity_gamma": float(args.similarity_gamma),
                "tau": tau,
                "sigma": sigma,
                "num_directed_edges_in_edge_index": int(edge_index.shape[1]),
            }
        )
        np.savez(
            output_dir / "otu_graph_edges.npz",
            undirected_src=src,
            undirected_dst=dst,
            undirected_distance=edge_distances,
            undirected_weight=weights,
            edge_index=edge_index,
            edge_weight=edge_weight,
            tau=np.array(tau, dtype=np.float32),
            sigma=np.array(sigma, dtype=np.float32),
        )
    cluster_summary = save_hac_clusters(dist, otu_order, args.cluster_sizes, output_dir)
    diagnostics["hac_clusters"] = cluster_summary

    device = torch.device(args.device)
    initial_embedding = train_weighted_deepwalk(
        args,
        graph_num_nodes,
        edge_index,
        edge_weight,
        output_dir,
        device,
        save_name="deepwalk_initial_graph_node_embedding.npy",
    )
    np.save(
        output_dir / "deepwalk_initial_otu_embedding.npy",
        initial_embedding[otu_embedding_indices].astype(np.float32),
    )
    diagnostics["deepwalk_embedding_shape"] = list(initial_embedding.shape)
    diagnostics["deepwalk_otu_embedding_shape"] = list(initial_embedding[otu_embedding_indices].shape)
    diagnostics["trainable_gcn_in_classifier"] = True
    diagnostics["graph_node_embedding_shape"] = None
    diagnostics["graph_otu_embedding_shape"] = None
    diagnostics["aligned_abundance_csv"] = str(aligned_csv)
    diagnostics["sample_count"] = int(len(sample_ids))
    diagnostics["label_counts"] = {
        str(k): int(v) for k, v in label_df["label"].value_counts().items()
    }
    diagnostics["split_file"] = str(output_dir / "crc_lodo_split_long.csv")
    diagnostics["lodo_fold_counts"] = fold_counts
    diagnostics["validation_fraction"] = float(args.validation_fraction)
    diagnostics["official_phylogcne_seed"] = int(args.seed)
    diagnostics["abundance_row_sum_min"] = float(abundance.sum(axis=1).min())
    diagnostics["abundance_row_sum_max"] = float(abundance.sum(axis=1).max())
    diagnostics["tree_leaf_distance_shape"] = list(dist.shape)
    with open(output_dir / "graph_preprocess_summary.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    print(json.dumps(diagnostics, indent=2))
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    prepare(parse_args())
# graph_otu_embedding.npy         OTU 的树图 embedding
# hac_multiscale_clusters.npz     10 个尺度的 HAC cluster assignment

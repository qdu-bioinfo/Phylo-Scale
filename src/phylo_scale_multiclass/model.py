import torch
import torch.nn as nn
import torch.nn.functional as F


def make_normalized_sparse_adj(num_nodes, edge_index, edge_weight, device=None):
    edge_index = edge_index.long()
    edge_weight = edge_weight.float()
    if device is not None:
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)
    self_edges = torch.arange(num_nodes, device=edge_index.device, dtype=torch.long)
    rows = torch.cat([edge_index[0], self_edges])
    cols = torch.cat([edge_index[1], self_edges])
    vals = torch.cat([edge_weight, torch.ones(num_nodes, device=edge_weight.device)])
    degree = torch.bincount(rows, weights=vals, minlength=num_nodes).clamp_min(1e-8)
    norm_vals = vals / torch.sqrt(degree[rows] * degree[cols])
    indices = torch.stack([rows, cols], dim=0)
    return torch.sparse_coo_tensor(
        indices, norm_vals, (num_nodes, num_nodes), device=edge_index.device
    ).coalesce()


def normalize_scale_names(scale_names):
    if scale_names is None:
        return []
    if isinstance(scale_names, str):
        scale_names = [x.strip() for x in scale_names.split(",") if x.strip()]
    normalized = []
    for name in scale_names:
        name = str(name).strip()
        if not name or name.lower() == "none":
            continue
        if name.isdigit():
            name = f"cluster_{name}"
        normalized.append(name)
    return normalized


def sparsemax(logits, dim=-1):
    logits = logits.transpose(dim, -1)
    original_shape = logits.shape
    logits = logits.reshape(-1, logits.size(-1))
    logits = logits - logits.max(dim=1, keepdim=True).values

    sorted_logits = torch.sort(logits, dim=1, descending=True).values
    range_values = torch.arange(
        1,
        sorted_logits.size(1) + 1,
        device=logits.device,
        dtype=logits.dtype,
    ).view(1, -1)
    cumsum = torch.cumsum(sorted_logits, dim=1)
    support = 1 + range_values * sorted_logits > cumsum
    k = support.sum(dim=1, keepdim=True).clamp_min(1)
    tau = (cumsum.gather(1, k.long() - 1) - 1) / k.to(logits.dtype)
    output = torch.clamp(logits - tau, min=0.0)
    return output.reshape(original_shape).transpose(dim, -1)


def topk_softmax(logits, k, dim=-1):
    if k <= 0:
        raise ValueError("scale_top_k must be positive.")
    k = min(int(k), logits.size(dim))
    top_values, top_indices = torch.topk(logits, k=k, dim=dim)
    masked_logits = torch.full_like(logits, -torch.inf)
    masked_logits.scatter_(dim, top_indices, top_values)
    return torch.softmax(masked_logits, dim=dim)


class TrainableGCNEncoder(nn.Module):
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


class MultiScalePhyloAggregation(nn.Module):
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        cluster_tensors,
        dropout=0.2,
        attn_temperature=1.0,
        scale_fusion="attention",
        scale_attn_temperature=1.0,
        scale_mha_heads=4,
        scale_residual_lambda=1.0,
        cluster_prior_scales=None,
        cluster_residual_lambda=1.0,
        cluster_pooling="mean_size",
        cluster_abund_scale=100.0,
        cluster_input_layernorm=False,
        scale_attention_activation="softmax",
        scale_top_k=3,
        phylo_cluster_token_mode="legacy",
        phylo_two_channel_weight_transform="log1p",
        phylo_four_channel_weight_transform="log1p",
        phylo_four_channel_drop_channels="",
        empty_cluster_eps=1e-8,
        mask_empty_clusters=True,
    ):
        super().__init__()
        if attn_temperature <= 0:
            raise ValueError("attn_temperature must be positive.")
        if scale_attn_temperature <= 0:
            raise ValueError("scale_attn_temperature must be positive.")
        if scale_fusion not in {"concat", "attention", "mha"}:
            raise ValueError("scale_fusion must be 'concat', 'attention', or 'mha'.")
        valid_pooling = {
            "mean_size",
            "sum",
            "abund_norm",
            "abund_norm_no_feat",
            "sum_abund",
            "sqrt_size",
        }
        if cluster_pooling not in valid_pooling:
            raise ValueError(
                "cluster_pooling must be one of: " + ", ".join(sorted(valid_pooling))
            )
        valid_token_modes = {"legacy", "two_channel", "four_channel"}
        if phylo_cluster_token_mode not in valid_token_modes:
            raise ValueError(
                "phylo_cluster_token_mode must be one of: "
                + ", ".join(sorted(valid_token_modes))
            )
        valid_weight_transforms = {"log1p", "sqrt", "binary"}
        if phylo_two_channel_weight_transform not in valid_weight_transforms:
            raise ValueError(
                "phylo_two_channel_weight_transform must be one of: "
                + ", ".join(sorted(valid_weight_transforms))
            )
        if phylo_four_channel_weight_transform not in valid_weight_transforms:
            raise ValueError(
                "phylo_four_channel_weight_transform must be one of: "
                + ", ".join(sorted(valid_weight_transforms))
            )
        valid_scale_attention = {"softmax", "sparsemax", "topk_softmax"}
        if scale_attention_activation not in valid_scale_attention:
            raise ValueError(
                "scale_attention_activation must be one of: "
                + ", ".join(sorted(valid_scale_attention))
            )
        if scale_top_k <= 0:
            raise ValueError("scale_top_k must be positive.")
        if empty_cluster_eps < 0:
            raise ValueError("empty_cluster_eps must be non-negative.")
        if hidden_dim % scale_mha_heads != 0:
            raise ValueError("hidden_dim must be divisible by scale_mha_heads.")
        self.attn_temperature = float(attn_temperature)
        self.scale_fusion_mode = scale_fusion
        self.scale_attn_temperature = float(scale_attn_temperature)
        self.scale_residual_lambda = float(scale_residual_lambda)
        self.cluster_pooling = cluster_pooling
        self.cluster_abund_scale = float(cluster_abund_scale)
        self.cluster_input_layernorm = bool(cluster_input_layernorm)
        self.scale_attention_activation = scale_attention_activation
        self.scale_top_k = int(scale_top_k)
        self.phylo_cluster_token_mode = phylo_cluster_token_mode
        self.phylo_two_channel_weight_transform = phylo_two_channel_weight_transform
        self.phylo_four_channel_weight_transform = phylo_four_channel_weight_transform
        self.phylo_four_channel_drop_channels = self._parse_four_channel_drop_channels(
            phylo_four_channel_drop_channels
        )
        self.empty_cluster_eps = float(empty_cluster_eps)
        self.mask_empty_clusters = bool(mask_empty_clusters)
        self.scale_names = list(cluster_tensors.keys())
        self.cluster_prior_scales = normalize_scale_names(cluster_prior_scales)
        invalid_cluster_prior_scales = sorted(
            set(self.cluster_prior_scales) - set(self.scale_names)
        )
        if invalid_cluster_prior_scales:
            raise ValueError(
                "Unknown cluster_prior_scales: "
                + ", ".join(invalid_cluster_prior_scales)
            )
        self.cluster_residual_lambda = float(cluster_residual_lambda)
        for name, clusters in cluster_tensors.items():
            original_clusters = clusters.long()
            original_ids, remapped_clusters = torch.unique(
                original_clusters, sorted=True, return_inverse=True
            )
            self.register_buffer(f"{name}_clusters", remapped_clusters.long())
            self.register_buffer(f"{name}_original_cluster_ids", original_ids.long())
            counts = torch.bincount(remapped_clusters.long()).float().clamp_min(1.0)
            self.register_buffer(f"{name}_counts", counts)
        if self.phylo_cluster_token_mode == "two_channel":
            cluster_input_dim = emb_dim + 1
        elif self.phylo_cluster_token_mode == "four_channel":
            cluster_input_dim = 2 * emb_dim + 2
        else:
            cluster_input_dim = (
                emb_dim + 1
                if cluster_pooling in {"abund_norm", "sum_abund"}
                else emb_dim
            )
        self.cluster_input_norm = nn.ModuleDict(
            {
                name: (
                    nn.LayerNorm(cluster_input_dim)
                    if self.cluster_input_layernorm
                    else nn.Identity()
                )
                for name in self.scale_names
            }
        )
        # 给每一个 HAC 尺度都建立了一个独立的 MLP
        self.cluster_encoder = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(cluster_input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                )
                for name in self.scale_names
            }
        )
        # 为每个尺度建立 cluster attention
        self.attn = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, 1) for name in self.scale_names}
        )
        self.global_cluster_prior = nn.ParameterDict()
        for name in self.cluster_prior_scales:
            num_clusters = int(getattr(self, f"{name}_counts").numel())
            self.global_cluster_prior[name] = nn.Parameter(torch.zeros(num_clusters))
        if scale_fusion == "concat":
            self.scale_fusion = nn.Sequential(
                nn.Linear(hidden_dim * len(self.scale_names), hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            # 每个尺度一个可学习prior分数，初始值全部为0，训练过程中根据分类loss反向传播更新
            self.scale_attn = nn.Linear(hidden_dim, 1)
            self.global_scale_prior = nn.Parameter(torch.zeros(len(self.scale_names)))
            if scale_fusion == "mha":
                self.scale_mha = nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=scale_mha_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.scale_norm1 = nn.LayerNorm(hidden_dim)
                self.scale_norm2 = nn.LayerNorm(hidden_dim)
                self.scale_dropout = nn.Dropout(dropout)
                self.scale_ffn = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )

    def _scale_attention_weights(self, scale_score):
        scaled_score = scale_score / self.scale_attn_temperature
        if self.scale_attention_activation == "softmax":
            return torch.softmax(scaled_score, dim=1)
        if self.scale_attention_activation == "sparsemax":
            return sparsemax(scaled_score, dim=1)
        if self.scale_attention_activation == "topk_softmax":
            return topk_softmax(scaled_score, self.scale_top_k, dim=1)
        raise RuntimeError(
            f"Unhandled scale_attention_activation: {self.scale_attention_activation}"
        )

    @staticmethod
    def _parse_four_channel_drop_channels(drop_channels):
        if drop_channels is None:
            return ()
        if isinstance(drop_channels, str):
            text = drop_channels.strip()
            if not text or text.lower() == "none":
                return ()
            items = [x.strip() for x in text.split(",") if x.strip()]
        else:
            items = list(drop_channels)
        parsed = []
        for item in items:
            channel = int(item)
            if channel not in {1, 2, 3, 4}:
                raise ValueError(
                    "phylo_four_channel_drop_channels can only contain 1, 2, 3, 4."
                )
            parsed.append(channel)
        return tuple(sorted(set(parsed)))

    @staticmethod
    def _transform_abundance_weight(abundance, transform):
        abundance = abundance.clamp_min(0.0)
        if transform == "log1p":
            return torch.log1p(abundance)
        if transform == "sqrt":
            return torch.sqrt(abundance)
        if transform == "binary":
            return (abundance > 0).to(abundance.dtype)
        raise RuntimeError(f"Unhandled abundance weight transform: {transform}")

    def _two_channel_weight(self, abundance):
        return self._transform_abundance_weight(
            abundance, self.phylo_two_channel_weight_transform
        )

    def _four_channel_weight(self, abundance):
        return self._transform_abundance_weight(
            abundance, self.phylo_four_channel_weight_transform
        )

    def forward(
        self,
        weighted_otu_emb=None,
        abundance=None,
        otu_emb=None,
        return_intermediates=False,
    ):
        uses_weighted_otu_emb = self.phylo_cluster_token_mode == "legacy"
        if uses_weighted_otu_emb and weighted_otu_emb is None:
            raise ValueError("legacy token mode requires weighted_otu_emb.")
        needs_abundance = (
            self.phylo_cluster_token_mode in {"two_channel", "four_channel"}
            or self.cluster_pooling in {"abund_norm", "abund_norm_no_feat", "sum_abund"}
        )
        if needs_abundance and abundance is None:
            raise ValueError(
                "This phylo cluster token configuration requires abundance."
            )
        if (
            self.phylo_cluster_token_mode in {"two_channel", "four_channel"}
            and otu_emb is None
        ):
            raise ValueError(
                "two_channel/four_channel token modes require unweighted otu_emb."
            )
        scale_reprs = []
        intermediates = {
            "cluster_attention": {},
            "scale_repr": {},
            "scale_fusion_attention": None,
            "global_scale_prior": None,
            "dynamic_scale_residual": None,
            "scale_attention_score": None,
            "global_cluster_prior": {},
            "dynamic_cluster_residual": {},
            "cluster_attention_score": {},
            "cluster_valid_mask": {},
            "cluster_empty_mask": {},
            "cluster_nonempty_count": {},
            "cluster_abundance": {},
            "cluster_pooling": self.cluster_pooling,
            "empty_cluster_eps": self.empty_cluster_eps,
            "mask_empty_clusters": self.mask_empty_clusters,
            "phylo_cluster_token_mode": self.phylo_cluster_token_mode,
            "phylo_two_channel_weight_transform": (
                self.phylo_two_channel_weight_transform
            ),
            "phylo_four_channel_weight_transform": (
                self.phylo_four_channel_weight_transform
            ),
            "phylo_four_channel_drop_channels": (
                self.phylo_four_channel_drop_channels
            ),
            "two_channel_clade_abund": {},
            "two_channel_weight_sum": {},
            "two_channel_cluster_token": {},
            "four_channel_clade_abund": {},
            "four_channel_presence_count": {},
            "four_channel_weight_sum": {},
            "four_channel_dispersion": {},
            "four_channel_cluster_token": {},
            "scale_attention_activation": self.scale_attention_activation,
            "scale_top_k": self.scale_top_k,
            "pooled_abs_mean": {},
            "scale_mha_attention": None,
        }
        if uses_weighted_otu_emb:
            batch_size, _, emb_dim = weighted_otu_emb.shape
            tensor_ref = weighted_otu_emb
        else:
            batch_size = int(abundance.shape[0])
            emb_dim = int(otu_emb.shape[-1])
            tensor_ref = otu_emb
        # 按每个 HAC 尺度做 cluster pooling
        for name in self.scale_names:
            clusters = getattr(self, f"{name}_clusters")
            counts = getattr(self, f"{name}_counts")
            num_clusters = int(counts.numel())
            weighted_sum = None
            if uses_weighted_otu_emb:
                weighted_sum = weighted_otu_emb.new_zeros(
                    batch_size, num_clusters, emb_dim
                )
            index = clusters.view(1, -1, 1).expand(batch_size, -1, emb_dim)
            # 把属于同一个 cluster 的 OTU embedding 加到同一个 cluster 位置上           
            if uses_weighted_otu_emb:
                weighted_sum.scatter_add_(1, index, weighted_otu_emb)

            cluster_abund = None
            if abundance is not None and (
                self.phylo_cluster_token_mode in {"two_channel", "four_channel"}
                or self.cluster_pooling
                in {"abund_norm", "abund_norm_no_feat", "sum_abund"}
                or self.mask_empty_clusters
                or return_intermediates
            ):
                cluster_abund = tensor_ref.new_zeros(batch_size, num_clusters)
                abund_index = clusters.view(1, -1).expand(batch_size, -1)
                cluster_abund.scatter_add_(1, abund_index, abundance)
            cluster_valid_mask = None
            if (
                cluster_abund is not None
                and self.phylo_cluster_token_mode != "four_channel"
            ):
                cluster_valid_mask = cluster_abund > self.empty_cluster_eps

            if self.phylo_cluster_token_mode == "two_channel":
                if cluster_abund is None:
                    cluster_abund = tensor_ref.new_zeros(batch_size, num_clusters)
                    abund_index = clusters.view(1, -1).expand(batch_size, -1)
                    cluster_abund.scatter_add_(1, abund_index, abundance)
                transformed_weight = self._two_channel_weight(abundance)
                weight_sum = tensor_ref.new_zeros(batch_size, num_clusters)
                weight_sum.scatter_add_(1, abund_index, transformed_weight)
                centroid_sum = tensor_ref.new_zeros(
                    batch_size, num_clusters, emb_dim
                )
                centroid_source = transformed_weight.unsqueeze(-1) * otu_emb.unsqueeze(0)
                centroid_sum.scatter_add_(1, index, centroid_source)
                weighted_centroid = centroid_sum / weight_sum.clamp_min(1e-8).unsqueeze(-1)
                channel1 = torch.log1p(cluster_abund.clamp_min(0.0)).unsqueeze(-1)
                pooled = torch.cat([channel1, weighted_centroid], dim=-1)
            elif self.phylo_cluster_token_mode == "four_channel":
                if cluster_abund is None:
                    cluster_abund = tensor_ref.new_zeros(batch_size, num_clusters)
                    abund_index = clusters.view(1, -1).expand(batch_size, -1)
                    cluster_abund.scatter_add_(1, abund_index, abundance)

                presence_weight = (abundance > 0).to(abundance.dtype)
                presence_count = tensor_ref.new_zeros(batch_size, num_clusters)
                presence_count.scatter_add_(1, abund_index, presence_weight)
                cluster_valid_mask = presence_count > 0
                presence_sum = tensor_ref.new_zeros(
                    batch_size, num_clusters, emb_dim
                )
                presence_source = presence_weight.unsqueeze(-1) * otu_emb.unsqueeze(0)
                presence_sum.scatter_add_(1, index, presence_source)
                presence_centroid = (
                    presence_sum / presence_count.clamp_min(1e-8).unsqueeze(-1)
                )

                transformed_weight = self._four_channel_weight(abundance)
                weight_sum = tensor_ref.new_zeros(batch_size, num_clusters)
                weight_sum.scatter_add_(1, abund_index, transformed_weight)
                centroid_sum = tensor_ref.new_zeros(
                    batch_size, num_clusters, emb_dim
                )
                centroid_source = transformed_weight.unsqueeze(-1) * otu_emb.unsqueeze(0)
                centroid_sum.scatter_add_(1, index, centroid_source)
                weighted_centroid = centroid_sum / weight_sum.clamp_min(1e-8).unsqueeze(-1)

                otu_sq_norm = torch.sum(otu_emb * otu_emb, dim=-1)
                weighted_sq_source = transformed_weight * otu_sq_norm.unsqueeze(0)
                weighted_sq_sum = tensor_ref.new_zeros(batch_size, num_clusters)
                weighted_sq_sum.scatter_add_(1, abund_index, weighted_sq_source)
                weighted_sq_mean = weighted_sq_sum / weight_sum.clamp_min(1e-8)
                dispersion = (
                    weighted_sq_mean
                    - torch.sum(weighted_centroid * weighted_centroid, dim=-1)
                ).clamp_min(0.0).unsqueeze(-1)

                channel1 = torch.log1p(cluster_abund.clamp_min(0.0)).unsqueeze(-1)
                if 1 in self.phylo_four_channel_drop_channels:
                    channel1 = torch.zeros_like(channel1)
                if 2 in self.phylo_four_channel_drop_channels:
                    presence_centroid = torch.zeros_like(presence_centroid)
                if 3 in self.phylo_four_channel_drop_channels:
                    weighted_centroid = torch.zeros_like(weighted_centroid)
                if 4 in self.phylo_four_channel_drop_channels:
                    dispersion = torch.zeros_like(dispersion)
                pooled = torch.cat(
                    [channel1, presence_centroid, weighted_centroid, dispersion],
                    dim=-1,
                )
            elif self.cluster_pooling == "mean_size":
                pooled = weighted_sum / counts.view(1, -1, 1).clamp_min(1.0)
            elif self.cluster_pooling == "sum":
                pooled = weighted_sum
            elif self.cluster_pooling == "sqrt_size":
                pooled = weighted_sum / torch.sqrt(
                    counts.view(1, -1, 1).clamp_min(1.0)
                )
            elif self.cluster_pooling == "abund_norm":
                safe_abund = cluster_abund.clamp_min(1e-8)
                cluster_emb = weighted_sum / safe_abund.unsqueeze(-1)
                abund_feat = torch.log1p(
                    self.cluster_abund_scale * cluster_abund
                ).unsqueeze(-1)
                pooled = torch.cat([cluster_emb, abund_feat], dim=-1)
            elif self.cluster_pooling == "abund_norm_no_feat":
                safe_abund = cluster_abund.clamp_min(1e-8)
                pooled = weighted_sum / safe_abund.unsqueeze(-1)
            elif self.cluster_pooling == "sum_abund":
                abund_feat = torch.log1p(
                    self.cluster_abund_scale * cluster_abund
                ).unsqueeze(-1)
                pooled = torch.cat([weighted_sum, abund_feat], dim=-1)
            else:
                raise RuntimeError(f"Unhandled cluster_pooling: {self.cluster_pooling}")
            pooled = self.cluster_input_norm[name](pooled)

            # 每个 cluster 的原始 embedding，先经过一个 MLP
            h = self.cluster_encoder[name](pooled)
            # 对当前尺度下所有 cluster 分配 attention 权重，然后加权求和，得到这个尺度的整体表示
            dynamic_cluster_residual = self.attn[name](h).squeeze(-1)
            if name in self.global_cluster_prior:
                attn_score = (
                    self.global_cluster_prior[name].unsqueeze(0)
                    + self.cluster_residual_lambda * dynamic_cluster_residual
                )
            else:
                attn_score = dynamic_cluster_residual
            scaled_attn_score = attn_score / self.attn_temperature
            if self.mask_empty_clusters and cluster_valid_mask is not None:
                valid_float = cluster_valid_mask.to(attn_score.dtype)
                scaled_attn_score = scaled_attn_score.masked_fill(
                    ~cluster_valid_mask, -1.0e9
                )
                attn_weight_2d = torch.softmax(scaled_attn_score, dim=1)
                attn_weight_2d = attn_weight_2d * valid_float
                attn_weight_2d = attn_weight_2d / attn_weight_2d.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-8)
            else:
                attn_weight_2d = torch.softmax(scaled_attn_score, dim=1)
            attn_weight = attn_weight_2d.unsqueeze(-1)
            # 把所有 cluster 按 attention 权重加权求和，得到这个 HAC 尺度的整体表示
            scale_repr = torch.sum(h * attn_weight, dim=1)
            scale_reprs.append(scale_repr)
            if return_intermediates:
                intermediates["cluster_attention"][name] = attn_weight.squeeze(-1)
                intermediates["scale_repr"][name] = scale_repr
                intermediates["dynamic_cluster_residual"][name] = dynamic_cluster_residual
                intermediates["cluster_attention_score"][name] = attn_score
                intermediates["pooled_abs_mean"][name] = pooled.abs().mean()
                if cluster_abund is not None:
                    intermediates["cluster_abundance"][name] = cluster_abund
                if cluster_valid_mask is not None:
                    intermediates["cluster_valid_mask"][name] = cluster_valid_mask
                    intermediates["cluster_empty_mask"][name] = ~cluster_valid_mask
                    intermediates["cluster_nonempty_count"][name] = (
                        cluster_valid_mask.sum(dim=1)
                    )
                if self.phylo_cluster_token_mode == "two_channel":
                    intermediates["two_channel_clade_abund"][name] = (
                        cluster_abund.detach()
                    )
                    intermediates["two_channel_weight_sum"][name] = (
                        weight_sum.detach()
                    )
                    intermediates["two_channel_cluster_token"][name] = pooled.detach()
                if self.phylo_cluster_token_mode == "four_channel":
                    intermediates["four_channel_clade_abund"][name] = (
                        cluster_abund.detach()
                    )
                    intermediates["four_channel_presence_count"][name] = (
                        presence_count.detach()
                    )
                    intermediates["four_channel_weight_sum"][name] = (
                        weight_sum.detach()
                    )
                    intermediates["four_channel_dispersion"][name] = (
                        dispersion.squeeze(-1).detach()
                    )
                    intermediates["four_channel_cluster_token"][name] = pooled.detach()
                if name in self.global_cluster_prior:
                    intermediates["global_cluster_prior"][name] = (
                        self.global_cluster_prior[name]
                    )

        if self.scale_fusion_mode == "concat":
            phylo_repr = self.scale_fusion(torch.cat(scale_reprs, dim=1))
        else:
            scale_tokens = torch.stack(scale_reprs, dim=1)
            if self.scale_fusion_mode == "mha":
                mha_out, mha_weights = self.scale_mha(
                    scale_tokens,
                    scale_tokens,
                    scale_tokens,
                    need_weights=return_intermediates,
                    average_attn_weights=False,
                )
                scale_tokens = self.scale_norm1(
                    scale_tokens + self.scale_dropout(mha_out)
                )
                ffn_out = self.scale_ffn(scale_tokens)
                scale_tokens = self.scale_norm2(
                    scale_tokens + self.scale_dropout(ffn_out)
                )
                if return_intermediates:
                    intermediates["scale_mha_attention"] = mha_weights
            # 表示每个样本对每个尺度的动态修正
            dynamic_scale_residual = self.scale_attn(scale_tokens).squeeze(-1)
            # e_i, s = a_s + λ d_i, s
            scale_score = (
                self.global_scale_prior.unsqueeze(0)
                + self.scale_residual_lambda * dynamic_scale_residual
            )
            scale_weight = self._scale_attention_weights(scale_score).unsqueeze(-1)
            phylo_repr = torch.sum(scale_tokens * scale_weight, dim=1)
            if return_intermediates:
                intermediates["scale_fusion_attention"] = scale_weight.squeeze(-1)
                intermediates["global_scale_prior"] = self.global_scale_prior
                intermediates["dynamic_scale_residual"] = dynamic_scale_residual
                intermediates["scale_attention_score"] = scale_score

        if return_intermediates:
            intermediates["phylo_repr"] = phylo_repr
            return phylo_repr, intermediates
        return phylo_repr


class GraphMultiScalePhyloScale(nn.Module):
    def __init__(
        self,
        num_otu,
        initial_node_embedding,
        edge_index,
        edge_weight,
        otu_node_indices,
        cluster_tensors,
        abundance_hidden=256,
        phylo_hidden=128,
        fusion="gate",
        gate_init="legacy",
        dropout=0.2,
        gcn_hidden_dim=128,
        gcn_dropout=0.1,
        attn_temperature=1.0,
        scale_fusion="attention",
        scale_attn_temperature=1.0,
        scale_mha_heads=4,
        scale_residual_lambda=1.0,
        cluster_prior_scales=None,
        cluster_residual_lambda=1.0,
        cluster_pooling="mean_size",
        cluster_abund_scale=100.0,
        cluster_input_layernorm=False,
        scale_attention_activation="softmax",
        scale_top_k=3,
        abundance_branch_dropout_prob=0.0,
        phylo_branch_dropout_prob=0.0,
        phylo_cluster_token_mode="legacy",
        phylo_two_channel_weight_transform="log1p",
        phylo_four_channel_weight_transform="log1p",
        phylo_four_channel_drop_channels="",
        empty_cluster_eps=1e-8,
        mask_empty_clusters=True,
    ):
        super().__init__()
        self.num_otu = num_otu
        self.num_classes = 5
        self.fusion = fusion
        self.gate_init = gate_init
        self.abundance_branch_dropout_prob = float(abundance_branch_dropout_prob)
        self.phylo_branch_dropout_prob = float(phylo_branch_dropout_prob)
        if gate_init not in {"legacy", "balanced_zero"}:
            raise ValueError("gate_init must be 'legacy' or 'balanced_zero'.")
        if gate_init == "balanced_zero" and fusion != "gate":
            raise ValueError("gate_init='balanced_zero' is only valid when fusion='gate'.")
        if not 0.0 <= self.abundance_branch_dropout_prob <= 1.0:
            raise ValueError("abundance_branch_dropout_prob must be in [0, 1].")
        if not 0.0 <= self.phylo_branch_dropout_prob <= 1.0:
            raise ValueError("phylo_branch_dropout_prob must be in [0, 1].")
        self.register_buffer(
            "initial_node_embedding",
            initial_node_embedding.float().clone(),
            persistent=True,
        )
        self.register_buffer(
            "otu_node_indices",
            otu_node_indices.long().clone(),
            persistent=True,
        )
        num_graph_nodes = int(initial_node_embedding.shape[0])
        emb_dim = int(initial_node_embedding.shape[1])
        norm_adj = make_normalized_sparse_adj(
            num_graph_nodes,
            edge_index.long(),
            edge_weight.float(),
            device=initial_node_embedding.device,
        )
        self.register_buffer("norm_adj", norm_adj, persistent=True)
        self.gcn_encoder = TrainableGCNEncoder(
            input_dim=emb_dim,
            hidden_dim=gcn_hidden_dim,
            output_dim=emb_dim,
            dropout=gcn_dropout,
        )

        self.abundance_branch = nn.Sequential(
            # nn.Linear(num_otu, phylo_hidden),
            # nn.BatchNorm1d(phylo_hidden),
            # nn.ReLU(),
            # nn.Dropout(dropout),

            # Original two-layer abundance branch:
            nn.Linear(num_otu, abundance_hidden),
            nn.BatchNorm1d(abundance_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(abundance_hidden, phylo_hidden),
            nn.ReLU(),
        )
        self.phylo_branch = MultiScalePhyloAggregation(
            emb_dim=emb_dim,
            hidden_dim=phylo_hidden,
            cluster_tensors=cluster_tensors,
            dropout=dropout,
            attn_temperature=attn_temperature,
            scale_fusion=scale_fusion,
            scale_attn_temperature=scale_attn_temperature,
            scale_mha_heads=scale_mha_heads,
            scale_residual_lambda=scale_residual_lambda,
            cluster_prior_scales=cluster_prior_scales,
            cluster_residual_lambda=cluster_residual_lambda,
            cluster_pooling=cluster_pooling,
            cluster_abund_scale=cluster_abund_scale,
            cluster_input_layernorm=cluster_input_layernorm,
            scale_attention_activation=scale_attention_activation,
            scale_top_k=scale_top_k,
            phylo_cluster_token_mode=phylo_cluster_token_mode,
            phylo_two_channel_weight_transform=phylo_two_channel_weight_transform,
            phylo_four_channel_weight_transform=phylo_four_channel_weight_transform,
            phylo_four_channel_drop_channels=phylo_four_channel_drop_channels,
            empty_cluster_eps=empty_cluster_eps,
            mask_empty_clusters=mask_empty_clusters,
        )
        self.phylo_aux_classifier = nn.Sequential(
            nn.Linear(phylo_hidden, phylo_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(phylo_hidden, self.num_classes),
        )

        if fusion == "concat":
            self.classifier = nn.Sequential(
                nn.Linear(phylo_hidden * 2, phylo_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(phylo_hidden, self.num_classes),
            )
        elif fusion == "gate":
            self.gate = nn.Sequential(
                nn.Linear(phylo_hidden * 2, phylo_hidden),
                nn.ReLU(),
                nn.Linear(phylo_hidden, phylo_hidden),
                nn.Sigmoid(),
            )
            if self.gate_init == "balanced_zero":
                if not isinstance(self.gate[2], nn.Linear) or not isinstance(
                    self.gate[3], nn.Sigmoid
                ):
                    raise RuntimeError(
                        "gate_init='balanced_zero' expects gate[2] to be Linear "
                        "and gate[3] to be Sigmoid."
                    )
                nn.init.zeros_(self.gate[2].weight)
                nn.init.zeros_(self.gate[2].bias)
            self.classifier = nn.Sequential(
                nn.Linear(phylo_hidden, phylo_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(phylo_hidden, self.num_classes),
            )
        elif fusion in {"phylo_only", "abundance_only"}:
            self.gate = None
            self.classifier = nn.Sequential(
                nn.Linear(phylo_hidden, phylo_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(phylo_hidden, self.num_classes),
            )
        else:
            raise ValueError(
                "fusion must be 'gate', 'concat', 'phylo_only', or 'abundance_only'."
            )

    def _apply_branch_dropout(self, abundance_repr, phylo_repr):
        if not self.training or self.fusion != "gate":
            return abundance_repr, phylo_repr
        drop_abundance = (
            self.abundance_branch_dropout_prob > 0
            and torch.rand((), device=abundance_repr.device).item()
            < self.abundance_branch_dropout_prob
        )
        drop_phylo = (
            self.phylo_branch_dropout_prob > 0
            and torch.rand((), device=phylo_repr.device).item()
            < self.phylo_branch_dropout_prob
        )
        if drop_abundance and drop_phylo:
            drop_phylo = False
        if drop_abundance:
            abundance_repr = torch.zeros_like(abundance_repr)
        if drop_phylo:
            phylo_repr = torch.zeros_like(phylo_repr)
        return abundance_repr, phylo_repr

    def _fuse_representations(self, abundance_repr, phylo_repr, ablation=None):
        if ablation == "no_phylo" and phylo_repr is not None:
            phylo_repr = torch.zeros_like(phylo_repr)
        if ablation == "no_abundance" and abundance_repr is not None:
            abundance_repr = torch.zeros_like(abundance_repr)

        if self.fusion == "phylo_only":
            fused = phylo_repr
            gate = None
        elif self.fusion == "abundance_only":
            fused = abundance_repr
            gate = None
        elif self.fusion == "concat":
            fused = torch.cat([abundance_repr, phylo_repr], dim=1)
            gate = None
        else:
            gate = self.gate(torch.cat([abundance_repr, phylo_repr], dim=1))
            fused = gate * abundance_repr + (1.0 - gate) * phylo_repr
        return fused, gate, abundance_repr, phylo_repr

    def forward(
        self,
        abundance,
        return_intermediates=False,
        return_dict=False,
        ablation=None,
        compute_phylo_aux=False,
    ):
        if self.fusion == "abundance_only":
            abundance_repr = self.abundance_branch(abundance)
            fused, gate, abundance_repr, phylo_repr = self._fuse_representations(
                abundance_repr, None, ablation=ablation
            )
            logits = self.classifier(fused).squeeze(-1)
            info = {
                "logits": logits,
                "phylo_logits": None,
                "abundance_repr": abundance_repr,
                "phylo_repr": phylo_repr,
                "fused_repr": fused,
                "gate": gate,
                "graph_emb": None,
                "graph_node_emb": None,
                "weighted_otu_emb": None,
            }
            if return_dict:
                return info
            if return_intermediates:
                return logits, {
                    "abundance_repr": abundance_repr,
                    "phylo_repr": phylo_repr,
                    "fused_repr": fused,
                    "phylo_logits": None,
                    "gate": gate,
                    "graph_emb": info["graph_emb"],
                    "graph_node_emb": info["graph_node_emb"],
                    "weighted_otu_emb": info["weighted_otu_emb"],
                }
            return logits

        graph_node_emb = self.gcn_encoder(self.initial_node_embedding, self.norm_adj)
        graph_emb = graph_node_emb[self.otu_node_indices]
        weighted_otu_emb = None
        if self.phylo_branch.phylo_cluster_token_mode == "legacy":
            weighted_otu_emb = abundance.unsqueeze(-1) * graph_emb.unsqueeze(0)

        abundance_repr = None
        if self.fusion != "phylo_only":
            abundance_repr = self.abundance_branch(abundance)
        collect_phylo_info = return_intermediates or return_dict
        if collect_phylo_info:
            phylo_repr, phylo_info = self.phylo_branch(
                weighted_otu_emb,
                abundance=abundance,
                otu_emb=graph_emb,
                return_intermediates=True,
            )
        else:
            phylo_repr = self.phylo_branch(
                weighted_otu_emb,
                abundance=abundance,
                otu_emb=graph_emb,
            )

        phylo_logits = None
        if compute_phylo_aux:
            phylo_logits = self.phylo_aux_classifier(phylo_repr).squeeze(-1)
        if self.fusion == "gate" and ablation is None:
            abundance_repr, phylo_repr = self._apply_branch_dropout(
                abundance_repr, phylo_repr
            )
        fused, gate, abundance_repr, phylo_repr = self._fuse_representations(
            abundance_repr, phylo_repr, ablation=ablation
        )

        logits = self.classifier(fused).squeeze(-1)
        info = {
            "logits": logits,
            "phylo_logits": phylo_logits,
            "abundance_repr": abundance_repr,
            "phylo_repr": phylo_repr,
            "fused_repr": fused,
            "gate": gate,
            "graph_emb": graph_emb,
            "graph_node_emb": graph_node_emb,
            "weighted_otu_emb": weighted_otu_emb,
            **(phylo_info if collect_phylo_info else {}),
        }
        if return_dict:
            return info
        if return_intermediates:
            return logits, info
        return logits

    def forward_ablation(self, abundance, ablation):
        return self.forward(abundance, ablation=ablation)

    def phylo_embedding_regularization(self):
        return self.initial_node_embedding.new_tensor(0.0)


def predict_proba(logits):
    return torch.softmax(logits, dim=-1)

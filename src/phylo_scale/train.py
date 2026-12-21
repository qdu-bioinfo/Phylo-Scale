import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import GraphMultiScaleIBDDataset, load_graph_multiscale_assets
from .metrics import binary_metrics
from .model import GraphMultiScalePhyloScale, normalize_scale_names

THIS_DIR = Path(__file__).resolve().parent


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_lr_scheduler(optimizer, args, steps_per_epoch):
    if args.lr_scheduler == "constant":
        return None

    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    min_lr_ratio = args.min_lr / args.lr

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            warmup_progress = step / warmup_steps
            return min_lr_ratio + (1.0 - min_lr_ratio) * warmup_progress

        decay_steps = max(total_steps - warmup_steps, 1)
        decay_progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def resolve_existing_path(path):
    p = Path(path)
    if p.is_absolute():
        return p
    candidates = [
        Path.cwd() / p,
        THIS_DIR / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (THIS_DIR / p).resolve()


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scheduler=None,
    phylo_reg_weight=0.0,
    phylo_aux_loss_weight=0.0,
    compute_phylo_aux=False,
):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_y = []
    all_prob = []
    all_phylo_aux_prob = []
    with torch.set_grad_enabled(is_train):
        for batch in loader:
            x = batch["abundance"].to(device)
            y = batch["label"].to(device)
            logits, info = model(
                x,
                return_intermediates=True,
                compute_phylo_aux=compute_phylo_aux,
            )
            loss = criterion(logits, y)
            phylo_logits = info.get("phylo_logits")
            if (
                is_train
                and phylo_aux_loss_weight > 0
                and phylo_logits is not None
            ):
                loss = loss + phylo_aux_loss_weight * criterion(phylo_logits, y)
            if is_train and phylo_reg_weight > 0:
                loss = loss + phylo_reg_weight * model.phylo_embedding_regularization()
            # 可训练参数更新
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * x.size(0)
            all_y.append(y.detach().cpu().numpy())
            all_prob.append(torch.sigmoid(logits).detach().cpu().numpy())
            if phylo_logits is not None:
                all_phylo_aux_prob.append(
                    torch.sigmoid(phylo_logits).detach().cpu().numpy()
                )
# 计算指标
    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_prob)
    metrics = binary_metrics(y_true, y_prob)
    phylo_aux_metrics = None
    if all_phylo_aux_prob:
        phylo_aux_metrics = binary_metrics(y_true, np.concatenate(all_phylo_aux_prob))
    return total_loss / len(loader.dataset), metrics, phylo_aux_metrics

# 定义命令行参数。
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Phylo-Scale on PhyloSpec IBD.")
    parser.add_argument(
        "--data_dir",
        default=str(THIS_DIR.parent / "prepared_data"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(THIS_DIR.parent / "runs" / "default"),

    )
    parser.add_argument(
        "--split_file",
        default=str(THIS_DIR.parent / "prepared_data" / "ibd_cv5_split_long.csv"),

        help="Five-fold split CSV file.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Fold index to use when --split_file contains a fold column.",
    )
    parser.add_argument(
        "--cv5",
        action="store_true",
        default=True,
        help="Run all five folds and summarize test metrics. Enabled by default.",
    )
    parser.add_argument(
        "--single_run",
        action="store_true",
        help="Run only one split/fold instead of the default five-fold CV.",
    )
    parser.add_argument(
        "--cv_folds",
        default="1,2,3,4,5",
        help="Comma-separated fold IDs used when --cv5 is enabled.",
    )
    parser.add_argument(
        "--fusion",
        choices=["gate", "concat", "phylo_only", "abundance_only"],
        default="gate",
    )
    parser.add_argument(
        "--gate_init",
        choices=["legacy", "balanced_zero"],
        default="legacy",
        help=(
            "Gate initialization. balanced_zero initializes the final gate "
            "linear layer to zero, so the initial gate output is exactly 0.5."
        ),
    )
    parser.add_argument(
        "--abundance_transform",
        choices=["none", "log1p", "total", "log_total", "tss_sqrt_total"],
        default="none",
    )
    parser.add_argument("--abundance_hidden", type=int, default=128)
    parser.add_argument("--phylo_hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gcn_hidden_dim", type=int, default=64)
    parser.add_argument("--gcn_dropout", type=float, default=0.1)
    parser.add_argument(
        "--attn_temperature",
        type=float,
        default=0.5,
        help="Softmax temperature for cluster attention. Values < 1 sharpen attention.",
    )
    parser.add_argument(
        "--scale_fusion",
        choices=["concat", "attention", "mha"],
        default="attention",
        help=(
            "How to fuse HAC scale representations. 'concat' is the original "
            "concat+linear fusion; 'attention' learns scale weights; 'mha' models "
            "cross-scale interactions before scale attention."
        ),
    )
    parser.add_argument(
        "--scale_attn_temperature",
        type=float,
        default=1.0,
        help="Softmax temperature for scale-level attention.",
    )
    parser.add_argument(
        "--scale_attention_activation",
        choices=["softmax", "sparsemax", "topk_softmax"],
        default="softmax",
        help=(
            "Scale-level attention normalization. softmax keeps old behavior; "
            "sparsemax and topk_softmax make scale selection sparse."
        ),
    )
    parser.add_argument(
        "--scale_top_k",
        type=int,
        default=3,
        help="Number of active scales when --scale_attention_activation topk_softmax.",
    )
    parser.add_argument(
        "--scale_mha_heads",
        type=int,
        default=4,
        help="Number of attention heads when --scale_fusion mha.",
    )
    parser.add_argument(
        "--use_scales",
        default="",
        help=(
            "Comma-separated HAC scales to keep during training, e.g. "
            "cluster_80,cluster_150 or 80,150. Empty means use all prepared scales."
        ),
    )
    parser.add_argument(
        "--scale_residual_lambda",
        type=float,
        default=1.0,
        help=(
            "Fixed lambda for scale-level Global prior + Dynamic residual: "
            "score_i,s = global_prior_s + lambda * dynamic_residual_i,s."
        ),
    )
    parser.add_argument(
        "--cluster_prior_scales",
        default="",
        help=(
            "Comma-separated HAC scales that use cluster-level Global prior + "
            "Dynamic residual, e.g. cluster_80,cluster_150 or 80,150. "
            "Empty means scale-prior-only and keeps original cluster attention."
        ),
    )
    parser.add_argument(
        "--cluster_residual_lambda",
        type=float,
        default=1.0,
        help=(
            "Fixed lambda for cluster-level prior-enabled scales: "
            "score_i,c = global_prior_c + lambda * dynamic_residual_i,c."
        ),
    )
    parser.add_argument(
        "--cluster_pooling",
        choices=[
            "mean_size",
            "sum",
            "abund_norm",
            "abund_norm_no_feat",
            "sum_abund",
            "sqrt_size",
        ],
        default="mean_size",
        help="Cluster pooling mode used inside the phylo branch.",
    )
    parser.add_argument(
        "--cluster_abund_scale",
        type=float,
        default=100.0,
        help="Scale factor for log1p cluster abundance feature.",
    )
    parser.add_argument(
        "--cluster_input_layernorm",
        action="store_true",
        help="Apply LayerNorm to pooled cluster features before cluster_encoder.",
    )
    parser.add_argument(
        "--phylo_cluster_token_mode",
        choices=["legacy", "two_channel", "four_channel"],
        default="legacy",
        help=(
            "legacy keeps the current cluster token; two_channel/four_channel "
            "use explicit phylo cluster token channels."
        ),
    )
    parser.add_argument(
        "--phylo_two_channel_weight_transform",
        choices=["log1p", "sqrt", "binary"],
        default="log1p",
        help="Weight transform used for the phylo centroid in two_channel mode.",
    )
    parser.add_argument(
        "--phylo_four_channel_weight_transform",
        choices=["log1p", "sqrt", "binary"],
        default="log1p",
        help="Weight transform used for weighted centroid and dispersion in four_channel mode.",
    )
    parser.add_argument(
        "--phylo_four_channel_drop_channels",
        default="",
        help=(
            "Comma-separated four_channel channels to zero while preserving token "
            "dimension, e.g. 1,4. Only active in four_channel mode."
        ),
    )
    parser.add_argument(
        "--empty_cluster_eps",
        type=float,
        default=1e-8,
        help="Clusters with per-sample abundance <= this value are treated as empty.",
    )
    parser.add_argument(
        "--disable_empty_cluster_mask",
        action="store_true",
        help="Disable masking empty clusters before cluster attention softmax.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--lr_scheduler",
        choices=["constant", "cosine_warmup"],
        default="constant",
        help="Learning-rate schedule. The default keeps the historical fixed LR.",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        help="Linear warmup epochs used by cosine_warmup.",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help="Initial and final learning rate used by cosine_warmup.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--phylo_reg_weight",
        type=float,
        default=0.0,
        help=(
            "Reserved for compatibility. The current DeepWalk-fixed trainable-GCN "
            "model does not use phylo embedding regularization."
        ),
    )
    parser.add_argument("--phylo_aux_loss_weight", type=float, default=0.0)
    parser.add_argument("--abundance_branch_dropout_prob", type=float, default=0.0)
    parser.add_argument("--phylo_branch_dropout_prob", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--early_stopping_metric", choices=("roc_auc", "val_loss"), default="roc_auc")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def filter_cluster_tensors(cluster_tensors, use_scales):
    selected_scales = normalize_scale_names(use_scales)
    if not selected_scales:
        return cluster_tensors

    missing = sorted(set(selected_scales) - set(cluster_tensors.keys()))
    if missing:
        raise ValueError("Unknown use_scales: " + ", ".join(missing))
    return {name: cluster_tensors[name] for name in selected_scales}


def flatten_fold_metrics(fold, result):
    row = {
        "fold": fold,
        "best_epoch": result["best_epoch"],
        "best_val_score": result["best_val_score"],
        "test_loss": result["test_loss"],
    }
    for key, value in result["test"].items():
        row[f"test_{key}"] = value
    for key, value in result.get("diagnostics", {}).items():
        row[key] = value
    return row


def prefix_metrics(metrics, prefix):
    if not metrics:
        return {}
    return {f"{prefix}{key}": value for key, value in metrics.items()}


def evaluate_logits_and_info(
    model, loader, device, ablation=None, compute_phylo_aux=False
):
    model.eval()
    all_y = []
    all_logits = []
    all_prob = []
    all_phylo_aux_prob = []
    gate_values = []
    abundance_contrib = []
    phylo_contrib = []
    with torch.no_grad():
        for batch in loader:
            x = batch["abundance"].to(device)
            y = batch["label"].to(device)
            logits, info = model(
                x,
                return_intermediates=True,
                ablation=ablation,
                compute_phylo_aux=compute_phylo_aux,
            )
            prob = torch.sigmoid(logits)
            all_y.append(y.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_prob.append(prob.cpu().numpy())
            phylo_logits = info.get("phylo_logits")
            if phylo_logits is not None:
                all_phylo_aux_prob.append(torch.sigmoid(phylo_logits).cpu().numpy())
            gate = info.get("gate")
            abundance_repr = info.get("abundance_repr")
            phylo_repr = info.get("phylo_repr")
            if gate is not None and abundance_repr is not None and phylo_repr is not None:
                gate_values.append(gate.detach().cpu().numpy().reshape(-1))
                abundance_part = gate * abundance_repr
                phylo_part = (1.0 - gate) * phylo_repr
                abundance_contrib.append(
                    torch.linalg.vector_norm(abundance_part, dim=1).cpu().numpy()
                )
                phylo_contrib.append(
                    torch.linalg.vector_norm(phylo_part, dim=1).cpu().numpy()
                )
    y_true = np.concatenate(all_y)
    logits = np.concatenate(all_logits)
    probs = np.concatenate(all_prob)
    metrics = binary_metrics(y_true, probs)
    phylo_aux_metrics = None
    if all_phylo_aux_prob:
        phylo_aux_metrics = binary_metrics(y_true, np.concatenate(all_phylo_aux_prob))

    diag = {
        "metrics": metrics,
        "phylo_aux_metrics": phylo_aux_metrics,
        "logits": logits,
        "gate_mean": float("nan"),
        "gate_std": float("nan"),
        "abundance_contribution_ratio": float("nan"),
        "phylo_contribution_ratio": float("nan"),
    }
    if gate_values:
        gate_arr = np.concatenate(gate_values)
        diag["gate_mean"] = float(np.mean(gate_arr))
        diag["gate_std"] = float(np.std(gate_arr))
    if abundance_contrib and phylo_contrib:
        abundance_arr = np.concatenate(abundance_contrib)
        phylo_arr = np.concatenate(phylo_contrib)
        denom = abundance_arr + phylo_arr + 1e-8
        diag["abundance_contribution_ratio"] = float(np.mean(abundance_arr / denom))
        diag["phylo_contribution_ratio"] = float(np.mean(phylo_arr / denom))
    return diag


def test_diagnostics(model, loader, device, compute_phylo_aux=False):
    full = evaluate_logits_and_info(
        model, loader, device, compute_phylo_aux=compute_phylo_aux
    )
    no_phylo = evaluate_logits_and_info(model, loader, device, ablation="no_phylo")
    no_abundance = evaluate_logits_and_info(
        model, loader, device, ablation="no_abundance"
    )
    full_auc = full["metrics"].get("roc_auc", float("nan"))
    no_phylo_auc = no_phylo["metrics"].get("roc_auc", float("nan"))
    no_abundance_auc = no_abundance["metrics"].get("roc_auc", float("nan"))
    diagnostics = {
        "full_auc": full_auc,
        "no_phylo_auc": no_phylo_auc,
        "no_abundance_auc": no_abundance_auc,
        "delta_auc_remove_phylo": full_auc - no_phylo_auc,
        "delta_auc_remove_abundance": full_auc - no_abundance_auc,
        "logit_delta_remove_phylo": float(
            np.mean(np.abs(full["logits"] - no_phylo["logits"]))
        ),
        "logit_delta_remove_abundance": float(
            np.mean(np.abs(full["logits"] - no_abundance["logits"]))
        ),
        "gate_mean": full["gate_mean"],
        "gate_std": full["gate_std"],
        "phylo_contribution_ratio": full["phylo_contribution_ratio"],
        "abundance_contribution_ratio": full["abundance_contribution_ratio"],
    }
    if compute_phylo_aux and full["phylo_aux_metrics"] is not None:
        diagnostics["phylo_aux_auc"] = full["phylo_aux_metrics"].get(
            "roc_auc", float("nan")
        )
    return diagnostics


def summarize_fold_rows(rows):
    summary = {}
    for key in rows[0]:
        if key == "fold":
            continue
        values = [row.get(key) for row in rows]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            continue
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            summary[key] = {"mean": float("nan"), "std": float("nan")}
        else:
            summary[key] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            }
    return summary


def save_cv_summary(output_dir, fold_rows, summary, args):
    with open(output_dir / "cv5_test_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    with open(output_dir / "cv5_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "std"])
        writer.writeheader()
        for metric, stats in summary.items():
            writer.writerow({"metric": metric, "mean": stats["mean"], "std": stats["std"]})

    with open(output_dir / "cv5_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "fold_metrics": fold_rows,
                "summary": summary,
                "args": vars(args),
            },
            f,
            indent=2,
        )


def save_global_scale_prior(model, output_dir):
    phylo_branch = getattr(model, "phylo_branch", None)
    if phylo_branch is None or not hasattr(phylo_branch, "global_scale_prior"):
        return

    prior = phylo_branch.global_scale_prior.detach().cpu()
    prior_weight = torch.softmax(
        prior / phylo_branch.scale_attn_temperature, dim=0
    ).numpy()
    prior = prior.numpy()
    with open(output_dir / "global_scale_prior.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["scale_name", "global_prior_score", "global_prior_weight"]
        )
        writer.writeheader()
        for name, score, weight in zip(phylo_branch.scale_names, prior, prior_weight):
            writer.writerow(
                {
                    "scale_name": name,
                    "global_prior_score": float(score),
                    "global_prior_weight": float(weight),
                }
            )


def save_final_scale_attention(model, loader, device, output_dir, split_name):
    phylo_branch = getattr(model, "phylo_branch", None)
    if phylo_branch is None or not hasattr(phylo_branch, "global_scale_prior"):
        print(f"Skip final scale attention export for {split_name}: no scale prior.")
        return None

    model.eval()
    scale_names = list(phylo_branch.scale_names)
    rows = []
    with torch.no_grad():
        for batch in loader:
            x = batch["abundance"].to(device)
            labels = batch["label"].detach().cpu().numpy()
            sample_ids = list(batch["sample_id"])
            logits, info = model(x, return_intermediates=True)
            logits_np = logits.detach().cpu().numpy()
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            pred_labels = (probs >= 0.5).astype(np.int64)
            scale_weight = info.get("scale_fusion_attention")
            scale_score = info.get("scale_attention_score")
            dynamic_residual = info.get("dynamic_scale_residual")
            global_prior = info.get("global_scale_prior")

            if scale_weight is None or scale_score is None or dynamic_residual is None:
                print(
                    f"Skip final scale attention export for {split_name}: "
                    "scale_fusion does not expose attention weights."
                )
                return None

            scale_weight = scale_weight.detach().cpu().numpy()
            scale_score = scale_score.detach().cpu().numpy()
            dynamic_residual = dynamic_residual.detach().cpu().numpy()
            global_prior_score = global_prior.detach().cpu()
            global_prior_weight = phylo_branch._scale_attention_weights(
                global_prior_score.unsqueeze(0)
            ).squeeze(0).detach().cpu().numpy()
            global_prior_score = global_prior_score.numpy()

            for sample_idx, sample_id in enumerate(sample_ids):
                for scale_idx, scale_name in enumerate(scale_names):
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "split": split_name,
                            "label": int(labels[sample_idx]),
                            "pred_logit": float(logits_np[sample_idx]),
                            "prob_ibd": float(probs[sample_idx]),
                            "pred_label": int(pred_labels[sample_idx]),
                            "scale_name": scale_name,
                            "final_scale_attention": float(
                                scale_weight[sample_idx, scale_idx]
                            ),
                            "scale_attention_score": float(
                                scale_score[sample_idx, scale_idx]
                            ),
                            "dynamic_scale_residual": float(
                                dynamic_residual[sample_idx, scale_idx]
                            ),
                            "global_scale_prior_score": float(
                                global_prior_score[scale_idx]
                            ),
                            "global_scale_prior_weight": float(
                                global_prior_weight[scale_idx]
                            ),
                        }
                    )

    attention_dir = output_dir / "scale_attention"
    attention_dir.mkdir(parents=True, exist_ok=True)
    output_csv = attention_dir / f"{split_name}_final_scale_attention.csv"
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sample_id",
            "split",
            "label",
            "pred_logit",
            "prob_ibd",
            "pred_label",
            "scale_name",
            "final_scale_attention",
            "scale_attention_score",
            "dynamic_scale_residual",
            "global_scale_prior_score",
            "global_scale_prior_weight",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def save_global_cluster_prior(model, output_dir):
    phylo_branch = getattr(model, "phylo_branch", None)
    if phylo_branch is None or not hasattr(phylo_branch, "global_cluster_prior"):
        return

    for scale_name, prior_param in phylo_branch.global_cluster_prior.items():
        prior = prior_param.detach().cpu()
        prior_weight = torch.softmax(prior / phylo_branch.attn_temperature, dim=0).numpy()
        prior = prior.numpy()
        path = output_dir / f"global_cluster_prior_{scale_name}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "scale_name",
                    "cluster_id",
                    "global_cluster_prior_score",
                    "global_cluster_prior_weight",
                ],
            )
            writer.writeheader()
            for cluster_id, (score, weight) in enumerate(zip(prior, prior_weight)):
                writer.writerow(
                    {
                        "scale_name": scale_name,
                        "cluster_id": cluster_id,
                        "global_cluster_prior_score": float(score),
                        "global_cluster_prior_weight": float(weight),
                    }
                )


def save_four_channel_cluster_summary(model, loader, device, output_dir):
    phylo_branch = getattr(model, "phylo_branch", None)
    if phylo_branch is None:
        return None
    if getattr(phylo_branch, "phylo_cluster_token_mode", "legacy") != "four_channel":
        return None

    model.eval()
    stats = {}
    with torch.no_grad():
        for batch in loader:
            x = batch["abundance"].to(device)
            labels = batch["label"].detach().cpu().numpy()
            _, info = model(x, return_intermediates=True)
            for scale_name in phylo_branch.scale_names:
                clade = (
                    info["four_channel_clade_abund"][scale_name]
                    .detach()
                    .cpu()
                    .numpy()
                )
                presence = (
                    info["four_channel_presence_count"][scale_name]
                    .detach()
                    .cpu()
                    .numpy()
                )
                weight_sum = (
                    info["four_channel_weight_sum"][scale_name]
                    .detach()
                    .cpu()
                    .numpy()
                )
                dispersion = (
                    info["four_channel_dispersion"][scale_name]
                    .detach()
                    .cpu()
                    .numpy()
                )
                attention_tensor = info.get("cluster_attention", {}).get(scale_name)
                attention = (
                    attention_tensor.detach().cpu().numpy()
                    if attention_tensor is not None
                    else None
                )
                valid_tensor = info.get("cluster_valid_mask", {}).get(scale_name)
                valid_mask = (
                    valid_tensor.detach().cpu().numpy().astype(bool)
                    if valid_tensor is not None
                    else None
                )

                if scale_name not in stats:
                    num_clusters = clade.shape[1]
                    stats[scale_name] = {
                        "n": 0,
                        "n_label0": 0,
                        "n_label1": 0,
                        "clade": np.zeros(num_clusters, dtype=np.float64),
                        "presence": np.zeros(num_clusters, dtype=np.float64),
                        "weight_sum": np.zeros(num_clusters, dtype=np.float64),
                        "dispersion": np.zeros(num_clusters, dtype=np.float64),
                        "attention": np.zeros(num_clusters, dtype=np.float64),
                        "attention_n": 0,
                        "attention_label0": np.zeros(num_clusters, dtype=np.float64),
                        "attention_label1": np.zeros(num_clusters, dtype=np.float64),
                        "nonempty": np.zeros(num_clusters, dtype=np.float64),
                        "empty": np.zeros(num_clusters, dtype=np.float64),
                        "attention_nonempty": np.zeros(num_clusters, dtype=np.float64),
                        "attention_empty": np.zeros(num_clusters, dtype=np.float64),
                    }
                item = stats[scale_name]
                item["n"] += clade.shape[0]
                item["clade"] += clade.sum(axis=0)
                item["presence"] += presence.sum(axis=0)
                item["weight_sum"] += weight_sum.sum(axis=0)
                item["dispersion"] += dispersion.sum(axis=0)

                if attention is not None:
                    item["attention"] += attention.sum(axis=0)
                    item["attention_n"] += attention.shape[0]
                    label0 = labels == 0
                    label1 = labels == 1
                    if np.any(label0):
                        item["attention_label0"] += attention[label0].sum(axis=0)
                        item["n_label0"] += int(np.sum(label0))
                    if np.any(label1):
                        item["attention_label1"] += attention[label1].sum(axis=0)
                        item["n_label1"] += int(np.sum(label1))
                    if valid_mask is not None:
                        empty_mask = ~valid_mask
                        item["nonempty"] += valid_mask.sum(axis=0)
                        item["empty"] += empty_mask.sum(axis=0)
                        item["attention_nonempty"] += (
                            attention * valid_mask
                        ).sum(axis=0)
                        item["attention_empty"] += (
                            attention * empty_mask
                        ).sum(axis=0)

    if not stats:
        return None

    channels_dir = output_dir / "channels"
    channels_dir.mkdir(parents=True, exist_ok=True)
    output_csv = channels_dir / "four_channel_cluster_summary.csv"
    rows = []
    for scale_name, item in stats.items():
        counts = getattr(phylo_branch, f"{scale_name}_counts").detach().cpu().numpy()
        original_ids = getattr(
            phylo_branch, f"{scale_name}_original_cluster_ids", None
        )
        if original_ids is None:
            cluster_ids = np.arange(len(counts))
        else:
            cluster_ids = original_ids.detach().cpu().numpy()
        n = max(item["n"], 1)
        attention_n = item["attention_n"]
        n_label0 = item["n_label0"]
        n_label1 = item["n_label1"]
        for idx, cluster_id in enumerate(cluster_ids):
            attention_sum = item["attention"][idx]
            nonempty_n = item["nonempty"][idx]
            empty_n = item["empty"][idx]
            rows.append(
                {
                    "scale": scale_name,
                    "cluster_id": int(cluster_id),
                    "cluster_size": int(counts[idx]),
                    "mean_clade_abund": item["clade"][idx] / n,
                    "mean_presence_count": item["presence"][idx] / n,
                    "mean_weight_sum": item["weight_sum"][idx] / n,
                    "mean_dispersion": item["dispersion"][idx] / n,
                    "mean_attention": (
                        attention_sum / attention_n
                        if attention_n > 0
                        else float("nan")
                    ),
                    "mean_attention_label0": (
                        item["attention_label0"][idx] / n_label0
                        if n_label0 > 0
                        else float("nan")
                    ),
                    "mean_attention_label1": (
                        item["attention_label1"][idx] / n_label1
                        if n_label1 > 0
                        else float("nan")
                    ),
                    "nonempty_fraction": nonempty_n / n,
                    "mean_attention_nonempty": (
                        item["attention_nonempty"][idx] / nonempty_n
                        if nonempty_n > 0
                        else float("nan")
                    ),
                    "mean_attention_empty": (
                        item["attention_empty"][idx] / empty_n
                        if empty_n > 0
                        else float("nan")
                    ),
                }
            )

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "scale",
            "cluster_id",
            "cluster_size",
            "mean_clade_abund",
            "mean_presence_count",
            "mean_weight_sum",
            "mean_dispersion",
            "mean_attention",
            "mean_attention_label0",
            "mean_attention_label1",
            "nonempty_fraction",
            "mean_attention_nonempty",
            "mean_attention_empty",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def build_model(args, assets, device):
    embedding, edges, weights, leaf_indices, clusters = assets
    return GraphMultiScalePhyloScale(
        num_otu=len(leaf_indices),
        initial_node_embedding=embedding,
        edge_index=edges,
        edge_weight=weights,
        otu_node_indices=leaf_indices,
        cluster_tensors=clusters,
        abundance_hidden=args.abundance_hidden,
        phylo_hidden=args.phylo_hidden,
        fusion=args.fusion,
        gate_init=args.gate_init,
        dropout=args.dropout,
        gcn_hidden_dim=args.gcn_hidden_dim,
        gcn_dropout=args.gcn_dropout,
        attn_temperature=args.attn_temperature,
        scale_fusion=args.scale_fusion,
        scale_attn_temperature=args.scale_attn_temperature,
        scale_mha_heads=args.scale_mha_heads,
        scale_residual_lambda=args.scale_residual_lambda,
        cluster_prior_scales=args.cluster_prior_scales,
        cluster_residual_lambda=args.cluster_residual_lambda,
        cluster_pooling=args.cluster_pooling,
        cluster_abund_scale=args.cluster_abund_scale,
        cluster_input_layernorm=args.cluster_input_layernorm,
        scale_attention_activation=args.scale_attention_activation,
        scale_top_k=args.scale_top_k,
        abundance_branch_dropout_prob=args.abundance_branch_dropout_prob,
        phylo_branch_dropout_prob=args.phylo_branch_dropout_prob,
        phylo_cluster_token_mode=args.phylo_cluster_token_mode,
        phylo_two_channel_weight_transform=args.phylo_two_channel_weight_transform,
        phylo_four_channel_weight_transform=args.phylo_four_channel_weight_transform,
        phylo_four_channel_drop_channels=args.phylo_four_channel_drop_channels,
        empty_cluster_eps=args.empty_cluster_eps,
        mask_empty_clusters=not args.disable_empty_cluster_mask,
    ).to(device)


def train_one_fold(args, fold, output_dir):
    phylo_aux_enabled = args.phylo_aux_loss_weight > 0
    set_seed(args.seed)
    device = torch.device(args.device)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = GraphMultiScaleIBDDataset(
        args.data_dir,
        "train",
        args.abundance_transform,
        split_file=args.split_file,
        fold=fold,
    )
    val_ds = GraphMultiScaleIBDDataset(
        args.data_dir,
        "val",
        args.abundance_transform,
        split_file=args.split_file,
        fold=fold,
    )
    test_ds = GraphMultiScaleIBDDataset(
        args.data_dir,
        "test",
        args.abundance_transform,
        split_file=args.split_file,
        fold=fold,
    )

    # BatchNorm needs more than one training example per batch.
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) % args.batch_size == 1,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    assets = load_graph_multiscale_assets(args.data_dir, device)
    cluster_tensors = filter_cluster_tensors(assets[-1], args.use_scales)
    print("Model config:")
    print(f"  fusion={args.fusion}")
    print(f"  gate_init={args.gate_init}")
    print(f"  use_scales={args.use_scales or 'all'}")
    print(f"  cluster_prior_scales={args.cluster_prior_scales or 'none'}")
    print(f"  cluster_pooling={args.cluster_pooling}")
    print(f"  cluster_abund_scale={args.cluster_abund_scale}")
    print(f"  cluster_input_layernorm={args.cluster_input_layernorm}")
    print(f"  phylo_cluster_token_mode={args.phylo_cluster_token_mode}")
    print(
        "  phylo_two_channel_weight_transform="
        f"{args.phylo_two_channel_weight_transform}"
    )
    print(
        "  phylo_four_channel_weight_transform="
        f"{args.phylo_four_channel_weight_transform}"
    )
    print(
        "  phylo_four_channel_drop_channels="
        f"{args.phylo_four_channel_drop_channels or 'none'}"
    )
    if args.phylo_cluster_token_mode != "legacy":
        print(
            "  note: phylo_cluster_token_mode="
            f"{args.phylo_cluster_token_mode} overrides legacy cluster_pooling "
            "token construction."
        )
    print(f"  scale_attention_activation={args.scale_attention_activation}")
    print(f"  scale_top_k={args.scale_top_k}")
    if phylo_aux_enabled:
        print(
            "  phylo_auxiliary_head=enabled: "
            f"loss_weight={args.phylo_aux_loss_weight}"
        )
    else:
        print("  phylo_auxiliary_head=disabled: metrics omitted")
    print(f"  abundance_branch_dropout_prob={args.abundance_branch_dropout_prob}")
    print(f"  phylo_branch_dropout_prob={args.phylo_branch_dropout_prob}")
    print(f"  lr={args.lr}")
    print(f"  lr_scheduler={args.lr_scheduler}")
    if args.lr_scheduler == "cosine_warmup":
        print(f"  warmup_epochs={args.warmup_epochs}")
        print(f"  min_lr={args.min_lr}")
    print(f"  empty_cluster_eps={args.empty_cluster_eps}")
    print(f"  mask_empty_clusters={not args.disable_empty_cluster_mask}")
    print(f"  scale_names={list(cluster_tensors.keys())}")
    for scale_name, cluster_ids in cluster_tensors.items():
        print(f"  {scale_name}: num_clusters={int(cluster_ids.max().item()) + 1}")
    model = build_model(args, (*assets[:-1], cluster_tensors), device)

    pos = float(np.sum(train_ds.y == 1))
    neg = float(np.sum(train_ds.y == 0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_lr_scheduler(optimizer, args, len(train_loader))

    minimize_loss = args.early_stopping_metric == "val_loss"
    best_val = float("inf") if minimize_loss else -float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []

    if fold is None:
        print(f"Train/val/test samples: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    else:
        print(f"Fold {fold} train/val/test samples: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics, train_phylo_aux_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scheduler=scheduler,
            phylo_reg_weight=args.phylo_reg_weight,
            phylo_aux_loss_weight=args.phylo_aux_loss_weight,
            compute_phylo_aux=phylo_aux_enabled,
        )
        val_loss, val_metrics, val_phylo_aux_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            compute_phylo_aux=phylo_aux_enabled,
        )
        if minimize_loss:
            score = val_loss
        else:
            score = val_metrics["roc_auc"] if not np.isnan(val_metrics["roc_auc"]) else val_metrics["acc"]
        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train": train_metrics,
            "val": val_metrics,
        }
        if phylo_aux_enabled:
            row["train_phylo_aux"] = train_phylo_aux_metrics
            row["val_phylo_aux"] = val_phylo_aux_metrics
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['acc']:.4f} val_mcc={val_metrics['mcc']:.4f} "
            f"val_auc={val_metrics['roc_auc']:.4f} val_aupr={val_metrics['aupr']:.4f} "
            f"lr={current_lr:.8g}"
        )

        improved = score < best_val if minimize_loss else score > best_val
        if improved:
            best_val = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": {**vars(args), "fold": fold},
                    "best_epoch": best_epoch,
                    "best_val_score": best_val,
                },
                output_dir / "best_model.pth",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping")
                break

    checkpoint = torch.load(output_dir / "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    save_global_scale_prior(model, output_dir)
    save_global_cluster_prior(model, output_dir)
    scale_attention_paths = {}
    train_export_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    for split_name, export_loader in [
        ("train", train_export_loader),
        ("val", val_loader),
        ("test", test_loader),
    ]:
        path = save_final_scale_attention(
            model, export_loader, device, output_dir, split_name
        )
        scale_attention_paths[split_name] = str(path) if path is not None else None
        if path is not None:
            print(f"Saved {split_name} final scale attention to: {path}")
    test_loss, test_metrics, test_phylo_aux_metrics = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        compute_phylo_aux=phylo_aux_enabled,
    )
    test_metrics_with_aux = {
        **test_metrics,
        **prefix_metrics(test_phylo_aux_metrics, "phylo_aux_"),
    }
    diagnostics = test_diagnostics(
        model, test_loader, device, compute_phylo_aux=phylo_aux_enabled
    )
    four_channel_summary = save_four_channel_cluster_summary(
        model, test_loader, device, output_dir
    )
    if four_channel_summary is not None:
        print(f"Saved four-channel cluster summary to: {four_channel_summary}")
    result = {
        "best_epoch": best_epoch,
        "best_val_score": best_val,
        "test_loss": test_loss,
        "test": test_metrics_with_aux,
        "diagnostics": diagnostics,
        "history": history,
        "args": {**vars(args), "fold": fold},
        "four_channel_cluster_summary": (
            str(four_channel_summary) if four_channel_summary is not None else None
        ),
        "final_scale_attention": scale_attention_paths,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(output_dir / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
    with open(output_dir / "diagnostics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(diagnostics.keys()))
        writer.writeheader()
        writer.writerow(diagnostics)
    print("Test metrics:", json.dumps(test_metrics_with_aux, indent=2))
    print("Diagnostics:", json.dumps(diagnostics, indent=2))
    print(f"Saved run to: {output_dir}")
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.lr_scheduler == "cosine_warmup":
        if args.warmup_epochs < 0:
            raise ValueError("--warmup_epochs must be >= 0.")
        if args.warmup_epochs >= args.epochs:
            raise ValueError("--warmup_epochs must be smaller than --epochs.")
        if not (0 < args.min_lr <= args.lr):
            raise ValueError("--min_lr must satisfy 0 < min_lr <= lr.")
    if args.phylo_aux_loss_weight < 0:
        raise ValueError("--phylo_aux_loss_weight must be >= 0.")
    if args.fusion != "gate" and args.gate_init == "balanced_zero":
        raise ValueError("--gate_init balanced_zero is only valid with --fusion gate.")
    if args.fusion == "abundance_only" and args.phylo_aux_loss_weight > 0:
        raise ValueError(
            "--phylo_aux_loss_weight must be 0 when --fusion abundance_only."
        )
    args.data_dir = str(resolve_existing_path(args.data_dir))
    args.split_file = str(resolve_existing_path(args.split_file))
    output_dir = Path(args.output_dir)

    if args.single_run:
        train_one_fold(args, args.fold, output_dir)
        return

    if args.cv5:
        output_dir.mkdir(parents=True, exist_ok=True)
        folds = [int(x.strip()) for x in args.cv_folds.split(",") if x.strip()]
        fold_rows = []
        for fold in folds:
            fold_output_dir = output_dir / f"fold_{fold}"
            print(f"========== CV fold {fold} ==========")
            result = train_one_fold(args, fold, fold_output_dir)
            fold_rows.append(flatten_fold_metrics(fold, result))

        summary = summarize_fold_rows(fold_rows)
        save_cv_summary(output_dir, fold_rows, summary, args)
        print(f"Saved CV fold metrics to: {output_dir / 'cv5_test_metrics.csv'}")
        print(f"Saved CV summary to: {output_dir / 'cv5_summary.csv'}")
        for metric, stats in summary.items():
            if metric.startswith("test_"):
                print(f"{metric}: mean={stats['mean']:.6f}, std={stats['std']:.6f}")
        return

    train_one_fold(args, args.fold, output_dir)


if __name__ == "__main__":
    main()

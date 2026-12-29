"""
Benchmark Comparison
=====================
Compares three approaches on the exact same test split and metrics:
  1. Traditional Geometric Calculation Baseline (direct point-cloud geometry)
  2. PointNet++ WITHOUT Assembly Relationship Module
  3. PointNet++ WITH Assembly Relationship Module
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_dataloaders
from models.backbone import PointNet2Backbone
from models.risk_predictor import AssemblyFitRiskModel, MultiTaskLoss, RiskPredictionHead


# ──────────────────────────────────────────────
# 1. Traditional Geometric Calculation Baseline
# ──────────────────────────────────────────────

def traditional_geometric_baseline(loader, coord_scale: float = 100.0) -> Dict[str, float]:
    """
    Direct geometric baseline from raw point-cloud coordinates (no neural network).
    Computes nearest-neighbor separation, XY centroid offset, and opposing normal
    alignment to estimate fit risks using deterministic geometric heuristics.
    """
    preds_all = {k: [] for k in ["interference_risk", "clearance_risk", "alignment_risk", "overall_risk_score", "risk_level"]}
    targets_all = {k: [] for k in preds_all}

    for pc_batch, labels in loader:
        pc_np = pc_batch.numpy()
        for i in range(len(pc_np)):
            pc = pc_np[i]
            xyz = pc[:, :3] * coord_scale
            pids = pc[:, 6]
            mask_a = pids == 0
            mask_b = pids != 0

            if mask_a.any() and mask_b.any():
                xyz_a, xyz_b = xyz[mask_a], xyz[mask_b]
                tree_b = cKDTree(xyz_b)
                dists, _ = tree_b.query(xyz_a, k=1)
                min_sep = float(dists.min())
                p5_sep = float(np.percentile(dists, 5))
                xy_offset = float(np.linalg.norm(xyz_a[:, :2].mean(axis=0) - xyz_b[:, :2].mean(axis=0)))

                # Heuristic mapping from physical distances (mm)
                interf = float(np.clip((0.15 - min_sep) / 0.15, 0.0, 1.0))
                clear = float(np.clip((p5_sep - 0.15) / 0.45, 0.0, 1.0))
                align = float(np.clip(xy_offset / 0.60, 0.0, 1.0))
            else:
                interf, clear, align = 0.0, 0.0, 0.0

            overall = float(np.clip(0.40 * interf + 0.25 * clear + 0.35 * align, 0.0, 1.0))
            level = 0 if overall < 0.33 else (1 if overall < 0.66 else 2)

            preds_all["interference_risk"].append(interf)
            preds_all["clearance_risk"].append(clear)
            preds_all["alignment_risk"].append(align)
            preds_all["overall_risk_score"].append(overall)
            preds_all["risk_level"].append(level)

        for k in preds_all:
            key = "failure_prob" if k == "overall_risk_score" and k not in labels else k
            targets_all[k].extend(labels[key].numpy().tolist())

    return _summarize_metrics("1. Traditional Geometric Baseline", preds_all, targets_all)


# ──────────────────────────────────────────────
# 2. PointNet++ WITHOUT Assembly Relation Module
# ──────────────────────────────────────────────

class PointNet2WithoutRelation(nn.Module):
    """Ablation model: PointNet++ backbone directly feeding RiskPredictionHead."""

    def __init__(self, part_embed_dim: int = 16, max_parts: int = 8, dropout: float = 0.3):
        super().__init__()
        self.backbone = PointNet2Backbone(part_embed_dim=part_embed_dim, max_parts=max_parts)
        self.risk_head = RiskPredictionHead(
            input_dim=self.backbone.global_feat_dim,
            hidden_dims=[256, 128],
            dropout=dropout,
        )

    def forward(self, point_cloud: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(point_cloud)
        preds = self.risk_head(out["global_feat"])
        preds["trans_input"] = None
        preds["trans_feat"] = None
        return preds


def _summarize_metrics(method: str, preds: Dict, targets: Dict) -> Dict[str, float]:
    y_true = targets["risk_level"]
    y_pred = preds["risk_level"]
    return {
        "method": method,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "interf_mae": float(mean_absolute_error(targets["interference_risk"], preds["interference_risk"])),
        "interf_rmse": float(np.sqrt(mean_squared_error(targets["interference_risk"], preds["interference_risk"]))),
        "clear_mae": float(mean_absolute_error(targets["clearance_risk"], preds["clearance_risk"])),
        "clear_rmse": float(np.sqrt(mean_squared_error(targets["clearance_risk"], preds["clearance_risk"]))),
        "align_mae": float(mean_absolute_error(targets["alignment_risk"], preds["alignment_risk"])),
        "align_rmse": float(np.sqrt(mean_squared_error(targets["alignment_risk"], preds["alignment_risk"]))),
        "overall_mae": float(mean_absolute_error(targets["overall_risk_score"], preds["overall_risk_score"])),
        "overall_rmse": float(np.sqrt(mean_squared_error(targets["overall_risk_score"], preds["overall_risk_score"]))),
    }


def train_and_evaluate_model(
    model: nn.Module,
    train_loader,
    test_loader,
    device: torch.device,
    method_name: str,
    epochs: int = 15,
    class_weights: torch.Tensor = None,
) -> Dict[str, float]:
    model = model.to(device)
    if epochs > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = MultiTaskLoss(class_weights=class_weights)
        model.train()
        for _ in range(epochs):
            for pc, labels in train_loader:
                pc = pc.to(device)
                labels = {k: v.to(device) for k, v in labels.items()}
                optimizer.zero_grad()
                preds = model(pc)
                loss, _ = criterion(preds, labels)
                loss.backward()
                optimizer.step()

    model.eval()
    preds_all = {k: [] for k in ["interference_risk", "clearance_risk", "alignment_risk", "overall_risk_score", "risk_level"]}
    targets_all = {k: [] for k in preds_all}

    with torch.no_grad():
        for pc, labels in test_loader:
            preds = model(pc.to(device))
            for k in preds_all:
                pred_key = "failure_prob" if k == "overall_risk_score" and k not in preds else k
                tgt_key = "failure_prob" if k == "overall_risk_score" and k not in labels else k
                preds_all[k].extend(preds[pred_key].cpu().numpy().tolist())
                targets_all[k].extend(labels[tgt_key].numpy().tolist())

    return _summarize_metrics(method_name, preds_all, targets_all)


def run_benchmark(
    data_dir: str = "data/cad_samples",
    output_dir: str = "evaluation_results",
    num_points: int = 4096,
    coord_scale: float = 100.0,
    epochs: int = 15,
):
    """Run all three benchmark approaches on the same test split."""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark] Device: {device}")

    loaders = create_dataloaders(
        data_dir,
        batch_size=16,
        num_points=num_points,
        coord_scale=coord_scale,
        balanced_sampling=True,
    )
    class_weights = loaders["train"].dataset.get_class_weights().to(device)
    results = []

    print("[1/3] Traditional Geometric Calculation Baseline...")
    results.append(traditional_geometric_baseline(loaders["test"], coord_scale=coord_scale))

    print("[2/3] PointNet++ WITHOUT Assembly Relationship Module...")
    pn2_no_rel = PointNet2WithoutRelation()
    results.append(train_and_evaluate_model(
        pn2_no_rel, loaders["train"], loaders["test"], device,
        method_name="2. PointNet++ (No Relation Module)",
        epochs=epochs, class_weights=class_weights,
    ))

    print("[3/3] PointNet++ WITH Assembly Relationship Module...")
    ckpt_path = "checkpoints/best_model.pth"
    if os.path.exists(ckpt_path):
        from models.predictor_pipeline import load_trained_model
        pn2_rel, _ = load_trained_model(ckpt_path, device=device)
        eval_epochs = 0
    else:
        pn2_rel = AssemblyFitRiskModel(backbone_type="pointnet++")
        eval_epochs = epochs

    results.append(train_and_evaluate_model(
        pn2_rel, loaders["train"], loaders["test"], device,
        method_name="3. PointNet++ + Assembly Relation",
        epochs=eval_epochs, class_weights=class_weights,
    ))

    print(f"\n{'='*96}")
    print(f"{'Method':<36} {'Acc':>6} {'BalAcc':>7} {'F1':>6} {'I_RMSE':>7} {'C_RMSE':>7} {'A_RMSE':>7} {'O_RMSE':>7}")
    print(f"{'-'*96}")
    for r in results:
        print(
            f"{r['method']:<36} {r['accuracy']:>6.3f} {r['balanced_accuracy']:>7.3f} "
            f"{r['f1_macro']:>6.3f} {r['interf_rmse']:>7.4f} {r['clear_rmse']:>7.4f} "
            f"{r['align_rmse']:>7.4f} {r['overall_rmse']:>7.4f}"
        )
    print(f"{'='*96}")

    save_path = os.path.join(output_dir, "benchmark_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved benchmark results: {save_path}")
    return results


if __name__ == "__main__":
    run_benchmark()

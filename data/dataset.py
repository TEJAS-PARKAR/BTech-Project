"""
PyTorch Dataset and DataLoader for Assembly Fit Risk Prediction
================================================================
Loads assembly point clouds (N, 7) [x, y, z, nx, ny, nz, part_id] with labels,
preserves physical scale (no per-assembly unit-sphere normalization),
splits by design_id to prevent data leakage, and supports class-balanced sampling.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class AssemblyFitDataset(Dataset):
    """
    PyTorch Dataset for assembly fit risk prediction.

    Each sample returns:
        point_cloud : torch.Tensor of shape (N, 7) - [x, y, z, nx, ny, nz, part_id]
        labels      : dict of torch.Tensors:
            - interference_risk  : scalar in [0, 1]
            - clearance_risk     : scalar in [0, 1]
            - alignment_risk     : scalar in [0, 1]
            - overall_risk_score : scalar in [0, 1]
            - failure_prob       : alias for overall_risk_score
            - risk_level         : int in {0, 1, 2}
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        num_points: int = 4096,
        coord_scale: float = 100.0,
        augment: bool = True,
        seed: int = 42,
    ):
        """
        Args:
            data_dir:    Directory containing assembly_XXXXX.npy files and labels.json
            split:       One of 'train', 'val', 'test'
            num_points:  Total points per assembly (sampled equally from Part 0 & Part 1)
            coord_scale: Fixed global divisor (e.g. 100.0 converts mm -> decimeters)
                         preserving relative physical dimensions across all assemblies.
            augment:     Whether to apply training augmentation (train split only)
            seed:        Random seed for deterministic design-grouped splitting
        """
        self.data_dir = data_dir
        self.split = split
        self.num_points = num_points
        self.coord_scale = float(coord_scale) if coord_scale > 0 else 1.0
        self.augment = augment and (split == "train")

        labels_path = os.path.join(data_dir, "labels.json")
        with open(labels_path, "r") as f:
            raw_labels = json.load(f)

        # Keep only entries whose point-cloud .npy file exists on disk
        self.all_labels = [
            entry for i, entry in enumerate(raw_labels)
            if os.path.exists(os.path.join(data_dir, f"assembly_{entry.get('index', i):05d}.npy"))
        ]

        self.indices = self._compute_split_indices(split, seed)
        print(f"[AssemblyFitDataset] Loaded {len(self.indices)} samples for '{split}' split")

    def _compute_split_indices(self, split: str, seed: int) -> List[int]:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'.")

        rng = np.random.default_rng(seed)

        # Group by design_id if available to avoid data leakage across unseen geometries
        has_design_id = all("design_id" in entry for entry in self.all_labels)
        if has_design_id:
            design_ids = sorted({entry["design_id"] for entry in self.all_labels})
            rng.shuffle(design_ids)
            n_designs = len(design_ids)
            train_end = max(1, int(n_designs * 0.70))
            val_end = max(train_end + 1, int(n_designs * 0.85))
            if split == "train":
                target_designs = set(design_ids[:train_end])
            elif split == "val":
                target_designs = set(design_ids[train_end:val_end])
            else:
                target_designs = set(design_ids[val_end:])

            indices = [
                i for i, entry in enumerate(self.all_labels)
                if entry["design_id"] in target_designs
            ]
            if indices:
                return indices

        # Fallback: shuffled index split
        all_idx = np.arange(len(self.all_labels))
        rng.shuffle(all_idx)
        total = len(all_idx)
        train_end = int(total * 0.70)
        val_end = int(total * 0.85)
        if split == "train":
            return all_idx[:train_end].tolist()
        if split == "val":
            return all_idx[train_end:val_end].tolist()
        return all_idx[val_end:].tolist()

    def get_risk_levels(self) -> List[int]:
        return [int(self.all_labels[i]["risk_level"]) for i in self.indices]

    def get_class_weights(self, num_classes: int = 3) -> torch.Tensor:
        """Compute inverse-frequency class weights normalized to mean 1.0."""
        levels = np.array(self.get_risk_levels(), dtype=np.int64)
        counts = np.bincount(levels, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        weights = len(levels) / (num_classes * counts)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    def get_sample_weights(self) -> torch.Tensor:
        """Per-sample weights for WeightedRandomSampler."""
        class_w = self.get_class_weights().numpy()
        levels = self.get_risk_levels()
        return torch.tensor([class_w[lvl] for lvl in levels], dtype=torch.double)

    def __len__(self) -> int:
        return len(self.indices)

    def _augment_point_cloud(self, point_cloud: np.ndarray) -> np.ndarray:
        """
        Apply physical-scale-preserving augmentation:
        - Random rotation around Z axis (preserves joint geometry & clearance)
        - Small coordinate jitter (0.01 mm in scaled units)
        - Random point dropout (0-5% replaced by duplicates)
        """
        pc = point_cloud.copy()
        xyz = pc[:, :3]
        normals = pc[:, 3:6]
        part_ids = pc[:, 6:7]

        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_z = np.array(
            [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        xyz = xyz @ rot_z.T
        normals = normals @ rot_z.T
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = normals / np.clip(norms, 1e-8, None)

        # Small physical jitter (~0.01 mm when coord_scale=100)
        jitter_std = 0.01 / self.coord_scale
        xyz += np.random.normal(0.0, jitter_std, xyz.shape).astype(np.float32)

        n = len(xyz)
        n_drop = int(n * np.random.uniform(0.0, 0.05))
        if n_drop > 0:
            drop_idx = np.random.choice(n, n_drop, replace=False)
            keep_idx = np.random.choice(n, n_drop, replace=True)
            xyz[drop_idx] = xyz[keep_idx]
            normals[drop_idx] = normals[keep_idx]
            part_ids[drop_idx] = part_ids[keep_idx]

        return np.concatenate([xyz, normals, part_ids], axis=-1)

    def _resample_per_part(self, pc: np.ndarray, total_points: int) -> np.ndarray:
        """Sample Part 0 and Part 1 separately so both components are equally represented."""
        mask_a = pc[:, 6] == 0
        mask_b = pc[:, 6] != 0
        if not mask_a.any() or not mask_b.any():
            n = len(pc)
            choice = np.random.choice(n, total_points, replace=(n < total_points))
            return pc[choice]

        n_a = total_points // 2
        n_b = total_points - n_a
        pc_a = pc[mask_a]
        pc_b = pc[mask_b]

        idx_a = np.random.choice(len(pc_a), n_a, replace=(len(pc_a) < n_a))
        idx_b = np.random.choice(len(pc_b), n_b, replace=(len(pc_b) < n_b))
        return np.concatenate([pc_a[idx_a], pc_b[idx_b]], axis=0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        actual_idx = self.indices[idx]
        label_entry = self.all_labels[actual_idx]

        pc_path = os.path.join(self.data_dir, f"assembly_{actual_idx:05d}.npy")
        point_cloud = np.load(pc_path).astype(np.float32)

        point_cloud = self._resample_per_part(point_cloud, self.num_points)

        # Center assembly at origin WITHOUT per-sample unit-sphere rescaling
        centroid = point_cloud[:, :3].mean(axis=0)
        point_cloud[:, :3] -= centroid
        point_cloud[:, :3] /= self.coord_scale

        if self.augment:
            point_cloud = self._augment_point_cloud(point_cloud)

        overall_score = label_entry.get("overall_risk_score", label_entry["failure_prob"])
        labels = {
            "interference_risk": torch.tensor(label_entry["interference_risk"], dtype=torch.float32),
            "clearance_risk": torch.tensor(label_entry["clearance_risk"], dtype=torch.float32),
            "alignment_risk": torch.tensor(label_entry["alignment_risk"], dtype=torch.float32),
            "overall_risk_score": torch.tensor(overall_score, dtype=torch.float32),
            "failure_prob": torch.tensor(overall_score, dtype=torch.float32),
            "risk_level": torch.tensor(label_entry["risk_level"], dtype=torch.long),
        }

        return torch.from_numpy(point_cloud), labels


def create_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    num_points: int = 4096,
    coord_scale: float = 100.0,
    num_workers: int = 0,
    balanced_sampling: bool = True,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders with leakage-free splits."""
    loaders = {}
    for split in ["train", "val", "test"]:
        augment = (split == "train")
        ds = AssemblyFitDataset(
            data_dir,
            split=split,
            num_points=num_points,
            coord_scale=coord_scale,
            augment=augment,
            seed=seed,
        )
        sampler = None
        shuffle = (split == "train")
        if split == "train" and balanced_sampling and len(ds) > 0:
            sample_weights = ds.get_sample_weights()
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(ds),
                replacement=True,
            )
            shuffle = False

        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train" and len(ds) >= batch_size),
        )
    return loaders

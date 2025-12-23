from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import torch
from torch.utils.data import Dataset

from .normalization import pelvis_center_and_scale, finite_difference
from .smoothing import exp_smooth, fill_short_gaps


@dataclass(frozen=True)
class WindowSpec:
    input_len: int
    pred_len: int
    stride: int


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(str(path), allow_pickle=True)
    return {k: data[k] for k in data.files}


def _preprocess_sequence(pose_tj4: np.ndarray) -> np.ndarray:
    """
    pose_tj4: (T,33,4) where last dim is x,y,z,visibility
    Returns: features (T,33,7) = x,y,z, vis, dx,dy,dz (canonicalized)
    """
    pose = pose_tj4.astype(np.float32)

    # Handle completely missing frames: replace NaNs with previous or zeros
    nan_mask = np.isnan(pose[..., 0])
    if np.any(nan_mask):
        for t in range(pose.shape[0]):
            if np.all(nan_mask[t]):
                if t > 0:
                    pose[t] = pose[t - 1]
                else:
                    pose[t] = 0.0

    xyz = pose[..., :3]
    vis = pose[..., 3:4]

    # Fill short gaps joint-wise using visibility
    xyz = fill_short_gaps(xyz, vis[..., 0], max_gap=5)

    # Smooth to reduce pose jitter
    xyz = exp_smooth(xyz, alpha=0.7)

    # Canonicalize each frame
    canon = np.zeros_like(xyz)
    for t in range(xyz.shape[0]):
        canon[t], _ = pelvis_center_and_scale(xyz[t])

    dxyz = finite_difference(canon)

    feats = np.concatenate([canon, vis, dxyz], axis=-1)  # (T,33,7)
    return feats


class PoseWindowDataset(Dataset):
    def __init__(self, dataset_dir: str | Path, split: str, spec: WindowSpec) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.seq_dir = self.dataset_dir / "sequences"
        split_path = self.dataset_dir / "splits" / f"{split}.txt"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")

        names = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.seq_paths = [self.seq_dir / n for n in names]
        for p in self.seq_paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing sequence: {p}")

        self.spec = spec

        # Index all possible windows
        self.index: List[Tuple[int, int]] = []  # (seq_idx, start_t)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_max = 8  # keep only 8 sequences preprocessed in RAM

        for s_idx, path in enumerate(self.seq_paths):
            data = _load_npz(path)
            pose = data["pose"]  # (T,33,4)
            T = int(pose.shape[0])
            total = spec.input_len + spec.pred_len
            for start in range(0, T - total + 1, spec.stride):
                self.index.append((s_idx, start))

    def __len__(self) -> int:
        return len(self.index)

    def _get_seq_feats(self, seq_idx: int) -> np.ndarray:
        if seq_idx in self._cache:
            feats = self._cache.pop(seq_idx)
            self._cache[seq_idx] = feats
            return feats

        data = _load_npz(self.seq_paths[seq_idx])
        feats = _preprocess_sequence(data["pose"])

        self._cache[seq_idx] = feats
        if len(self._cache) > self.cache_max:
            self._cache.popitem(last=False)  # evict oldest
        return feats

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_idx, start = self.index[idx]
        feats = self._get_seq_feats(seq_idx)  # (T,33,7)
        in_len = self.spec.input_len
        pr_len = self.spec.pred_len
        x = feats[start:start + in_len]               # (20,33,7)
        y = feats[start + in_len:start + in_len + pr_len]  # (10,33,7)

        # Targets are canonical xyz only (we predict xyz); still include vis for masking
        x_t = torch.from_numpy(x).float()
        y_t = torch.from_numpy(y).float()
        return {"x": x_t, "y": y_t}

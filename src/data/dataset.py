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

# --- ADD BELOW YOUR EXISTING PoseWindowDataset CODE (do not remove old code) ---

from typing import Optional

def _axis_angle_to_rot6d_np(aa: np.ndarray) -> np.ndarray:
    """
    aa: (..., 3) axis-angle
    returns: (..., 6) rotation 6D (first two columns of rotation matrix)
    """
    # Rodrigues formula (numpy)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)  # (...,1)
    axis = aa / np.clip(angle, 1e-8, None)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    ca = np.cos(angle[..., 0])
    sa = np.sin(angle[..., 0])
    C = 1.0 - ca

    # Rotation matrices (...,3,3)
    R = np.zeros(aa.shape[:-1] + (3, 3), dtype=np.float32)
    R[..., 0, 0] = ca + x*x*C
    R[..., 0, 1] = x*y*C - z*sa
    R[..., 0, 2] = x*z*C + y*sa

    R[..., 1, 0] = y*x*C + z*sa
    R[..., 1, 1] = ca + y*y*C
    R[..., 1, 2] = y*z*C - x*sa

    R[..., 2, 0] = z*x*C - y*sa
    R[..., 2, 1] = z*y*C + x*sa
    R[..., 2, 2] = ca + z*z*C

    # rot6d = first two columns
    rot6d = R[..., :, :2].reshape(aa.shape[:-1] + (6,))
    return rot6d.astype(np.float32)


def _load_smplx_npz(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(str(path), allow_pickle=True)
    return {k: data[k] for k in data.files}


def _smplx_extract_sequence(data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      transl: (T,3)
      global_orient_aa: (T,3)
      body_pose_aa: (T,63) or (T,21,3)
      betas: (10,) or (T,10) -> we take first if time-varying
    """
    # Be robust to key naming differences
    def pick(*names):
        for n in names:
            if n in data:
                return data[n]
        raise KeyError(f"SMPL-X npz missing keys. Found: {list(data.keys())}")

    transl = pick("transl", "root_transl", "translation").astype(np.float32)
    global_orient = pick("global_orient", "root_orient", "global_orient_aa").astype(np.float32)
    body_pose = pick("body_pose", "pose_body", "body_pose_aa").astype(np.float32)
    betas = pick("betas", "shape", "beta").astype(np.float32)

    # Shapes normalize
    transl = transl.reshape(-1, 3)
    global_orient = global_orient.reshape(-1, 3)

    if body_pose.ndim == 3 and body_pose.shape[-1] == 3:
        # (T,21,3) -> (T,63)
        body_pose = body_pose.reshape(body_pose.shape[0], -1)
    body_pose = body_pose.reshape(-1, 63)

    if betas.ndim == 2:
        betas = betas[0]
    betas = betas.reshape(-1).astype(np.float32)
    if betas.shape[0] < 10:
        # pad if needed
        tmp = np.zeros((10,), dtype=np.float32)
        tmp[: betas.shape[0]] = betas
        betas = tmp
    elif betas.shape[0] > 10:
        betas = betas[:10]

    return transl, global_orient, body_pose, betas


def _preprocess_smplx_sequence(data: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Builds per-frame features (T, D) for SMPL-X:
      [transl(3), global_orient_rot6d(6), body_pose_rot6d(126), betas(10)]
    D = 145
    """
    transl, global_aa, body_aa, betas = _smplx_extract_sequence(data)

    T = transl.shape[0]
    # Convert axis-angle -> rot6d
    global_r6 = _axis_angle_to_rot6d_np(global_aa)                      # (T,6)
    body_r6 = _axis_angle_to_rot6d_np(body_aa.reshape(T, 21, 3)).reshape(T, 21 * 6)  # (T,126)

    # Optional: root-center translation to reduce drift (keep motion via deltas)
    # You can comment this out if you want absolute camera translation.
    transl = transl - transl[:1]

    betas_rep = np.repeat(betas.reshape(1, 10), T, axis=0)  # (T,10)

    feats = np.concatenate([transl, global_r6, body_r6, betas_rep], axis=-1).astype(np.float32)
    return feats


class SMPLXWindowDataset(Dataset):
    """
    Loads SMPL-X parameter sequences from:
      <dataset_dir>/smplx_sequences/*.npz
    and uses split files:
      <dataset_dir>/splits/train.txt, val.txt
    containing npz filenames (same style as your old dataset).
    """
    def __init__(self, dataset_dir: str | Path, split: str, spec: WindowSpec) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.seq_dir = self.dataset_dir / "smplx_sequences"
        split_path = self.dataset_dir / "splits" / f"{split}.txt"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")

        names = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.seq_paths = [self.seq_dir / n for n in names]
        for p in self.seq_paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing SMPL-X sequence: {p}")

        self.spec = spec

        self.index: List[Tuple[int, int]] = []  # (seq_idx, start_t)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_max = 8

        for s_idx, path in enumerate(self.seq_paths):
            data = _load_smplx_npz(path)
            feats = _preprocess_smplx_sequence(data)  # (T,145)
            T = int(feats.shape[0])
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

        data = _load_smplx_npz(self.seq_paths[seq_idx])
        feats = _preprocess_smplx_sequence(data)  # (T,145)

        self._cache[seq_idx] = feats
        if len(self._cache) > self.cache_max:
            self._cache.popitem(last=False)
        return feats

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_idx, start = self.index[idx]
        feats = self._get_seq_feats(seq_idx)  # (T,145)

        in_len = self.spec.input_len
        pr_len = self.spec.pred_len

        x = feats[start:start + in_len]                 # (Tin,145)
        y = feats[start + in_len:start + in_len + pr_len]  # (Tp,145)

        x_t = torch.from_numpy(x).float()
        y_t = torch.from_numpy(y).float()
        return {"x": x_t, "y": y_t}

# src/data/smplx_dataset.py
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WindowSpec:
    input_len: int
    pred_len: int
    stride: int


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(str(path), allow_pickle=True)
    return {k: data[k] for k in data.files}

def _smplx_vec_from_npz(data: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Convert a single sequence NPZ dict into a fixed per-frame feature tensor (T, D).

    Expected NPZ keys (per frame):
      transl, global_orient, body_pose, left_hand_pose, right_hand_pose,
      jaw_pose, leye_pose, reye_pose, expression, betas

    Shapes can be (T, d) or (T, ..., d). We flatten everything except T.
    Missing keys are filled with zeros (but you SHOULD aim for all keys present).
    """

    def get(name: str, default_dim: int) -> np.ndarray:
        if name not in data:
            # fill zeros if missing
            T = int(next(iter(data.values())).shape[0])
            return np.zeros((T, default_dim), dtype=np.float32)

        arr = data[name].astype(np.float32)
        T = arr.shape[0]
        return arr.reshape(T, -1)

    # ---- define your canonical layout here ----
    transl         = get("transl", 3)
    global_orient  = get("global_orient", 3)
    body_pose      = get("body_pose", 63)
    left_hand      = get("left_hand_pose", 45)
    right_hand     = get("right_hand_pose", 45)
    jaw_pose       = get("jaw_pose", 3)
    leye_pose      = get("leye_pose", 3)
    reye_pose      = get("reye_pose", 3)
    expression     = get("expression", 10)
    betas          = get("betas", 10)

    # betas usually constant per sequence: if it's (10,) expand to (T,10)
    if betas.ndim == 1:
        T = transl.shape[0]
        betas = np.broadcast_to(betas[None, :], (T, betas.shape[0])).astype(np.float32)
    elif betas.shape[0] != transl.shape[0]:
        # sometimes betas stored as (1,10)
        T = transl.shape[0]
        betas = np.broadcast_to(betas[:1], (T, betas.shape[1])).astype(np.float32)

    feats = np.concatenate(
        [transl, global_orient, body_pose, left_hand, right_hand, jaw_pose, leye_pose, reye_pose, expression, betas],
        axis=-1
    )  # (T, D)

    return feats

def _finite_difference(x: np.ndarray) -> np.ndarray:
    # x: (T,D)
    dx = np.zeros_like(x)
    dx[1:] = x[1:] - x[:-1]
    dx[0] = dx[1] if x.shape[0] > 1 else 0.0
    return dx


def _preprocess_params(params_td: np.ndarray, add_deltas: bool = True) -> np.ndarray:
    """
    params_td: (T,D) where D=85, layout [pose72, transl3, betas10]
    Returns features (T,D or T,2D) depending on add_deltas.
    """
    x = params_td.astype(np.float32)

    # Replace NaNs if any (rare in GT, but safety)
    if np.isnan(x).any():
        for t in range(x.shape[0]):
            if np.all(np.isnan(x[t])):
                x[t] = x[t - 1] if t > 0 else 0.0
        x = np.nan_to_num(x, copy=False)

    if not add_deltas:
        return x

    dx = _finite_difference(x)
    feats = np.concatenate([x, dx], axis=-1).astype(np.float32)  # (T, 2D)
    return feats


class SMPLXWindowDataset(Dataset):
    """
    Loads extracted 3DPW GT params windows.

    Each sequence .npz has:
      params: (T,85) [pose72, transl3, betas10]
    We produce features:
      x: (Tin, 2*85)  (params + dparams)
      y: (Tp,  2*85)
    Targets for loss are the *future params* (first 85 dims).
    """

    def __init__(self, dataset_dir: str | Path, split: str, spec: WindowSpec, add_deltas: bool = True) -> None:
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
        self.add_deltas = add_deltas

        # Index all possible windows
        self.index: List[Tuple[int, int]] = []  # (seq_idx, start_t)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_max = 8

        for s_idx, path in enumerate(self.seq_paths):
            data = _load_npz(path)
            params = data["params"]  # (T,85)
            T = int(params.shape[0])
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
        feats = _smplx_vec_from_npz(data)  # (T, D) fixed

        self._cache[seq_idx] = feats
        if len(self._cache) > self.cache_max:
            self._cache.popitem(last=False)
        return feats

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_idx, start = self.index[idx]
        feats = self._get_seq_feats(seq_idx)  # (T, Din)
        in_len = self.spec.input_len
        pr_len = self.spec.pred_len

        x = feats[start:start + in_len]  # (Tin, D)
        y = feats[start + in_len:start + in_len + pr_len]  # (Tp, D)

        x_t = torch.from_numpy(x.copy()).float()
        y_t = torch.from_numpy(y.copy()).float()

        if x.shape[-1] != y.shape[-1]:
            raise RuntimeError(f"Feature dim mismatch x={x.shape} y={y.shape} in idx={idx}")

        return {"x": x_t, "y": y_t}

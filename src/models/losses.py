from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn

from ..data.skeleton import MEDIAPIPE_SKELETON


@dataclass(frozen=True)
class LossConfig:
    mpjpe_weight: float
    velocity_weight: float
    bone_weight: float
    smooth_weight: float


def mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    pred, gt: (B,T,33,3)
    """
    return torch.mean(torch.norm(pred - gt, dim=-1))


def velocity_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Penalize mismatch in temporal velocity.
    """
    dp = pred[:, 1:] - pred[:, :-1]
    dg = gt[:, 1:] - gt[:, :-1]
    return torch.mean(torch.norm(dp - dg, dim=-1))


def bone_length_loss(pred: torch.Tensor) -> torch.Tensor:
    """
    Encourage consistent bone lengths across time.
    pred: (B,T,33,3)
    """
    bones: List[Tuple[int, int]] = MEDIAPIPE_SKELETON.bone_pairs()
    B, T, _, _ = pred.shape
    lens = []
    for a, b in bones:
        v = pred[:, :, a] - pred[:, :, b]  # (B,T,3)
        lens.append(torch.norm(v, dim=-1)) # (B,T)
    L = torch.stack(lens, dim=-1)          # (B,T,num_bones)
    # variance across time should be small
    return torch.mean(torch.var(L, dim=1))


def smooth_accel_loss(pred: torch.Tensor) -> torch.Tensor:
    """
    Penalize excessive acceleration (second difference).
    """
    v = pred[:, 1:] - pred[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    return torch.mean(torch.norm(a, dim=-1))


class WorldModelLoss(nn.Module):
    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(self, pred_xyz: torch.Tensor, gt_xyz: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        loss = loss + self.cfg.mpjpe_weight * mpjpe(pred_xyz, gt_xyz)
        loss = loss + self.cfg.velocity_weight * velocity_loss(pred_xyz, gt_xyz)
        loss = loss + self.cfg.bone_weight * bone_length_loss(pred_xyz)
        loss = loss + self.cfg.smooth_weight * smooth_accel_loss(pred_xyz)
        return loss

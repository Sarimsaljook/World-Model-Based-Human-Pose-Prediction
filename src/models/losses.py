# src/models/losses.py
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
    nll_weight: float
    kl_weight: float
    free_bits: float = 0.0  # in nats, applied to KL


def mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.norm(pred - gt, dim=-1))


def velocity_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    dp = pred[:, 1:] - pred[:, :-1]
    dg = gt[:, 1:] - gt[:, :-1]
    return torch.mean(torch.norm(dp - dg, dim=-1))


def bone_length_loss(pred: torch.Tensor) -> torch.Tensor:
    bones: List[Tuple[int, int]] = MEDIAPIPE_SKELETON.bone_pairs()
    lens = []
    for a, b in bones:
        v = pred[:, :, a] - pred[:, :, b]      # (B,T,3)
        lens.append(torch.norm(v, dim=-1))     # (B,T)
    L = torch.stack(lens, dim=-1)              # (B,T,num_bones)
    return torch.mean(torch.var(L, dim=1))


def smooth_accel_loss(pred: torch.Tensor) -> torch.Tensor:
    v = pred[:, 1:] - pred[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    return torch.mean(torch.norm(a, dim=-1))


def gaussian_nll(mu: torch.Tensor, log_std: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    # mu, log_std, gt: (B,T,33,3)
    # NLL per element: 0.5*((x-mu)/sigma)^2 + log(sigma) + const
    # omit constant term
    inv_sigma = torch.exp(-log_std)
    sq = (gt - mu) * inv_sigma
    nll = 0.5 * (sq * sq) + log_std
    return nll.mean()


class WorldModelLoss(nn.Module):
    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        pred_mu_xyz: torch.Tensor,
        pred_logstd_xyz: torch.Tensor,
        gt_xyz: torch.Tensor,
        kl: torch.Tensor,
    ) -> torch.Tensor:
        loss = 0.0

        # Deterministic accuracy term (keeps tight geometry)
        loss = loss + self.cfg.mpjpe_weight * mpjpe(pred_mu_xyz, gt_xyz)

        # Probabilistic term (improves multimodality + sharpness)
        loss = loss + self.cfg.nll_weight * gaussian_nll(pred_mu_xyz, pred_logstd_xyz, gt_xyz)

        # Temporal realism
        loss = loss + self.cfg.velocity_weight * velocity_loss(pred_mu_xyz, gt_xyz)
        loss = loss + self.cfg.bone_weight * bone_length_loss(pred_mu_xyz)
        loss = loss + self.cfg.smooth_weight * smooth_accel_loss(pred_mu_xyz)

        # KL with free-bits
        if self.cfg.kl_weight > 0:
            fb = float(self.cfg.free_bits)
            if fb > 0:
                kl_eff = torch.clamp(kl, min=fb)
            else:
                kl_eff = kl
            loss = loss + self.cfg.kl_weight * kl_eff

        return loss

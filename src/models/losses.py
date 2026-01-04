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
    free_bits: float = 0.0
    accel_weight: float = 0.2
    anti_freeze_weight: float = 0.05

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


def l2_vec(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - gt) ** 2)

def vec_velocity_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    dp = pred[:, 1:] - pred[:, :-1]
    dg = gt[:, 1:] - gt[:, :-1]
    return torch.mean((dp - dg) ** 2)

def vec_accel_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    vp = pred[:, 1:] - pred[:, :-1]
    vg = gt[:, 1:] - gt[:, :-1]
    ap = vp[:, 1:] - vp[:, :-1]
    ag = vg[:, 1:] - vg[:, :-1]
    return torch.mean((ap - ag) ** 2)

def temporal_anti_freeze_loss(pred: torch.Tensor) -> torch.Tensor:
    """
    Penalize degenerate "almost constant across time" predictions.
    If std over horizon is tiny -> add penalty.
    """
    # pred: (B,T,D)
    std = pred.std(dim=1).mean()
    return 1.0 / (std + 1e-4)  # larger when motion is frozen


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

        # Vector accuracy (SMPL-X param space)
        loss = loss + self.cfg.mpjpe_weight * l2_vec(pred_mu_xyz, gt_xyz)

        # Probabilistic term (improves multimodality + sharpness)
        loss = loss + self.cfg.nll_weight * gaussian_nll(pred_mu_xyz, pred_logstd_xyz, gt_xyz)

        # Temporal realism
        loss = loss + self.cfg.velocity_weight * vec_velocity_loss(pred_mu_xyz, gt_xyz)
        loss = loss + self.cfg.smooth_weight * vec_accel_loss(pred_mu_xyz, gt_xyz)
        loss = loss + self.cfg.anti_freeze_weight * temporal_anti_freeze_loss(pred_mu_xyz)

        # KL with free-bits
        if self.cfg.kl_weight > 0:
            fb = float(self.cfg.free_bits)
            if fb > 0:
                kl_eff = torch.clamp(kl, min=fb)
            else:
                kl_eff = kl
            loss = loss + self.cfg.kl_weight * kl_eff

        return loss

try:
    import smplx
except Exception:
    smplx = None

def split_smplx_179(params: torch.Tensor):
    # params: (..., 179)
    D = params.shape[-1]
    assert D == 179, f"Expected 179, got {D}"

    # Common SMPL-X core (172 dims)
    global_orient = params[..., 0:3]
    body_pose     = params[..., 3:66]      # 63
    left_hand     = params[..., 66:111]    # 45
    right_hand    = params[..., 111:156]   # 45
    jaw_pose      = params[..., 156:159]   # 3
    expression10  = params[..., 159:169]   # 10
    transl        = params[..., 169:172]   # 3

    extra         = params[..., 172:179]   # 7 (unknown; ignore or map if you know)

    return global_orient, body_pose, left_hand, right_hand, jaw_pose, expression10, transl, extra

class SMPLXJointDecoder(nn.Module):
    """
    Decodes our 3DPW GT params (pose72/trans/betas) into SMPL-X joints.
    We map:
      global_orient = pose72[:, :3]
      body_pose     = pose72[:, 3:66]   (21*3 axis-angle)
      betas         = betas
      transl        = transl
    Hands/face are left as default zeros inside SMPL-X.
    """
    def __init__(self, model_dir: str, device: torch.device) -> None:
        super().__init__()
        if smplx is None:
            raise RuntimeError("smplx is not installed. Run: pip install smplx")

        self.model = smplx.create(
            model_path=model_dir,
            model_type="smplx",
            gender="neutral",
            use_pca=False,
        ).to(device)

        print("SMPLX model batch_size field:", getattr(self.model, "batch_size", None))

    def forward(self, params_btd: torch.Tensor) -> torch.Tensor:
        B, T, D = params_btd.shape
        assert D == 179, f"Expected 179-dim params, got {D}"

        # flatten time into batch
        params = params_btd.reshape(B * T, D)

        (global_orient, body_pose, left_hand, right_hand,
         jaw_pose, expression, transl, extra) = split_smplx_179(params)

        N = B * T
        betas = torch.zeros(N, 10, device=params.device, dtype=params.dtype)  # shape is constant identity

        N = B * T
        leye_pose = torch.zeros(N, 3, device=params.device, dtype=params.dtype)
        reye_pose = torch.zeros(N, 3, device=params.device, dtype=params.dtype)

        out = self.model(
            betas=betas,
            global_orient=global_orient,
            body_pose=body_pose,
            left_hand_pose=left_hand,
            right_hand_pose=right_hand,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            expression=expression,
            transl=transl,
        )

        joints = out.joints  # (N, J, 3)
        return joints.reshape(B, T, joints.shape[1], 3)


@dataclass(frozen=True)
class SMPLXLossConfig:
    mpjpe_weight: float
    velocity_weight: float
    accel_weight: float
    anti_freeze_weight: float
    nll_weight: float
    kl_weight: float
    free_bits: float = 0.0


def accel_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    vp = pred[:, 1:] - pred[:, :-1]
    vg = gt[:, 1:] - gt[:, :-1]
    ap = vp[:, 1:] - vp[:, :-1]
    ag = vg[:, 1:] - vg[:, :-1]
    return torch.mean(torch.norm(ap - ag, dim=-1))


class SMPLXWorldModelLoss(nn.Module):
    """
    Loss for SMPL-X param prediction:
      - Decode params -> joints with SMPL-X
      - MPJPE + vel + accel in joint space (forces real motion)
      - Gaussian NLL in param space (uncertainty useful for rollouts)
      - KL warmup/freebits like before
    """
    def __init__(self, cfg: SMPLXLossConfig, smplx_model_dir: str, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.decoder = SMPLXJointDecoder(smplx_model_dir, device)

    def forward(
            self,
            pred_mu_params: torch.Tensor,  # (B,T,179)
            pred_logstd_params: torch.Tensor,  # (B,T,179)
            gt_params: torch.Tensor,  # (B,T,179)
            kl: torch.Tensor,
    ):
        metrics = {}

        # --- Decode to joints ---
        gt_j = self.decoder(gt_params)
        pred_j = self.decoder(pred_mu_params)

        # --- Joint-space losses ---
        mpjpe = torch.mean(torch.norm(pred_j - gt_j, dim=-1))
        vel = torch.mean(torch.norm(
            (pred_j[:, 1:] - pred_j[:, :-1]) -
            (gt_j[:, 1:] - gt_j[:, :-1]), dim=-1
        ))
        accel = accel_loss(pred_j, gt_j)

        metrics["mpjpe"] = mpjpe.detach()
        metrics["vel"] = vel.detach()
        metrics["accel"] = accel.detach()

        loss = (
                self.cfg.mpjpe_weight * mpjpe +
                self.cfg.velocity_weight * vel +
                self.cfg.accel_weight * accel
        )

        # --- Param-space NLL ---
        inv_sigma = torch.exp(-pred_logstd_params)
        sq = (gt_params - pred_mu_params) * inv_sigma
        nll = (0.5 * (sq * sq) + pred_logstd_params).mean()

        metrics["nll"] = nll.detach()
        loss = loss + self.cfg.nll_weight * nll

        # --- Anti-freeze ---
        anti_freeze = temporal_anti_freeze_loss(pred_mu_params)
        metrics["anti_freeze"] = anti_freeze.detach()
        loss = loss + self.cfg.anti_freeze_weight * anti_freeze

        # --- KL ---
        kl_eff = kl
        if self.cfg.free_bits > 0:
            kl_eff = torch.clamp(kl, min=self.cfg.free_bits)

        metrics["kl"] = kl_eff.detach()
        loss = loss + self.cfg.kl_weight * kl_eff

        return loss, metrics


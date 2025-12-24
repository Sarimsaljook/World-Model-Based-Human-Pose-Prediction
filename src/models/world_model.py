# src/models/world_model.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.skeleton import MEDIAPIPE_SKELETON
from .gcn import PoseGCNEncoder


@dataclass(frozen=True)
class WorldModelConfig:
    joint_dim: int
    hidden_dim: int
    latent_dim: int
    gcn_layers: int
    dyn_layers: int
    dropout: float

    # World-model specific
    belief_dim: int = 256
    obs_dim: int = 256
    min_log_std: float = -4.0
    max_log_std: float = 1.0


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        assert layers >= 1
        mods = []
        d = in_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(d, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        mods += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _diag_normal_sample(mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    eps = torch.randn_like(mu)
    return mu + eps * torch.exp(log_std)


def _kl_diag_normals(q_mu, q_log_std, p_mu, p_log_std) -> torch.Tensor:
    # KL(q||p) for diagonal Gaussians, returns (B,) then mean outside if desired
    q_var = torch.exp(2.0 * q_log_std)
    p_var = torch.exp(2.0 * p_log_std)
    kl = (p_log_std - q_log_std) + (q_var + (q_mu - p_mu) ** 2) / (2.0 * p_var) - 0.5
    return kl.sum(dim=-1)


class PoseWorldModel(nn.Module):
    """
    Belief-State Pose World Model (RSSM-style):

    - encodes per-frame observation to embedding e_t
    - maintains deterministic belief state h_t (GRU)
    - has stochastic latent z_t with prior p(z_t|h_{t-1}) and posterior q(z_t|h_{t-1}, e_t)
    - decodes (h_t, z_t) -> predicted xyz + uncertainty
    - trains with rollout + scheduled sampling to avoid autoregressive collapse
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        A = torch.tensor(MEDIAPIPE_SKELETON.adjacency(), dtype=torch.float32)  # (33,33)

        # Per-frame pose encoder: (B,33,C) -> (B,33,H) -> pooled -> obs_dim
        self.encoder_gcn = PoseGCNEncoder(
            joint_dim=cfg.joint_dim,
            hidden_dim=cfg.hidden_dim,
            A=A,
            layers=cfg.gcn_layers,
            dropout=cfg.dropout,
        )
        self.pool = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden_dim),
        )
        self.to_obs = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.obs_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.obs_dim),
        )

        # Belief update
        self.gru = nn.GRUCell(cfg.obs_dim + cfg.latent_dim, cfg.belief_dim)

        # Prior and posterior over z_t
        self.prior = MLP(cfg.belief_dim, 2 * cfg.latent_dim, cfg.hidden_dim, layers=max(2, cfg.dyn_layers), dropout=cfg.dropout)
        self.posterior = MLP(cfg.belief_dim + cfg.obs_dim, 2 * cfg.latent_dim, cfg.hidden_dim, layers=max(2, cfg.dyn_layers), dropout=cfg.dropout)

        # Decoder: (belief + latent) -> mean xyz and log_std xyz
        dec_in = cfg.belief_dim + cfg.latent_dim
        self.dec_mu = MLP(dec_in, 33 * 3, cfg.hidden_dim, layers=3, dropout=cfg.dropout)
        self.dec_logstd = MLP(dec_in, 33 * 3, cfg.hidden_dim, layers=2, dropout=cfg.dropout)

        # Init belief state
        self.h0 = nn.Parameter(torch.zeros(cfg.belief_dim))

    def encode_frame(self, pose_frame: torch.Tensor) -> torch.Tensor:
        """
        pose_frame: (B,33,C)
        returns obs embedding e: (B,obs_dim)
        """
        h = self.encoder_gcn(pose_frame)      # (B,33,H)
        h = h.mean(dim=1)                     # (B,H)
        h = self.pool(h)                      # (B,H)
        e = self.to_obs(h)                    # (B,obs_dim)
        return e

    def _build_feedback_frame(
            self,
            mu_xyz: torch.Tensor,  # (B,33,3)
            prev_xyz: torch.Tensor,  # (B,33,3)
            C: int
    ) -> torch.Tensor:
        """
        Reconstruct the same feature layout the encoder was trained on.
        Assumes joint_dim layout: [x,y,z,vis,dx,dy,dz] for C>=7.
        If your layout differs, adjust indices here.
        """
        B = mu_xyz.shape[0]
        nxt = torch.zeros(B, 33, C, device=mu_xyz.device, dtype=mu_xyz.dtype)

        nxt[..., :3] = mu_xyz

        if C >= 4:
            nxt[..., 3] = 1.0  # visibility / confidence

        if C >= 7:
            dxyz = mu_xyz - prev_xyz
            nxt[..., 4:7] = dxyz

        return nxt

    def _prior_params(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.prior(h)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.cfg.min_log_std, self.cfg.max_log_std)
        return mu, log_std

    def _post_params(self, h: torch.Tensor, e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.posterior(torch.cat([h, e], dim=-1))
        mu, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.cfg.min_log_std, self.cfg.max_log_std)
        return mu, log_std

    def _decode(self, h: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
          mu_xyz: (B,33,3)
          log_std_xyz: (B,33,3)
        """
        u = torch.cat([h, z], dim=-1)
        mu = self.dec_mu(u).view(-1, 33, 3)
        log_std = self.dec_logstd(u).view(-1, 33, 3)
        log_std = torch.clamp(log_std, self.cfg.min_log_std, self.cfg.max_log_std)
        return mu, log_std

    def forward(
        self,
        x: torch.Tensor,
        pred_len: int,
        y: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
        sample_latent: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B,Tin,33,C)  context features
        y: (B,Tpred,33,C) future features (optional, for rollout training & scheduled sampling)

        Returns:
          pred_mu_xyz: (B,Tpred,33,3)
          pred_logstd_xyz: (B,Tpred,33,3)
          kl: scalar tensor (mean KL across batch and time)
        """
        B, Tin, J, C = x.shape
        device = x.device
        assert J == 33

        # Initialize belief
        h = self.h0.to(device).unsqueeze(0).expand(B, -1).contiguous()

        # Initialize latent z from prior at start (or zeros)
        z = torch.zeros(B, self.cfg.latent_dim, device=device)

        # Consume context frames using posterior (tight belief)
        kls = []
        for t in range(Tin):
            e_t = self.encode_frame(x[:, t])                # (B,obs_dim)
            p_mu, p_ls = self._prior_params(h)
            q_mu, q_ls = self._post_params(h, e_t)

            if sample_latent:
                z = _diag_normal_sample(q_mu, q_ls)
            else:
                z = q_mu

            # belief update
            h = self.gru(torch.cat([e_t, z], dim=-1), h)
            kls.append(_kl_diag_normals(q_mu, q_ls, p_mu, p_ls))

        # Rollout
        pred_mu = []
        pred_ls = []

        prev_xyz = x[:, -1, :, :3]  # last context xyz as rollout "previous"

        for t in range(pred_len):
            p_mu, p_ls = self._prior_params(h)
            z = _diag_normal_sample(p_mu, p_ls) if sample_latent else p_mu

            mu_xyz, logstd_xyz = self._decode(h, z)
            pred_mu.append(mu_xyz)
            pred_ls.append(logstd_xyz)

            # Scheduled sampling / feedback
            if y is not None and t < y.shape[1]:
                use_gt = (torch.rand(1, device=device).item() < teacher_forcing_ratio)
                if use_gt:
                    next_frame = y[:, t]  # (B,33,C)
                    prev_xyz = next_frame[..., :3]
                else:
                    next_frame = self._build_feedback_frame(mu_xyz, prev_xyz, C)
                    prev_xyz = mu_xyz
            else:
                next_frame = self._build_feedback_frame(mu_xyz, prev_xyz, C)
                prev_xyz = mu_xyz

            e_next = self.encode_frame(next_frame)

            q_mu, q_ls = self._post_params(h, e_next)
            z_post = _diag_normal_sample(q_mu, q_ls) if sample_latent else q_mu
            h = self.gru(torch.cat([e_next, z_post], dim=-1), h)

            kls.append(_kl_diag_normals(q_mu, q_ls, p_mu, p_ls))

        pred_mu_xyz = torch.stack(pred_mu, dim=1)     # (B,Tpred,33,3)

        temporal_std = pred_mu_xyz[0].std(dim=0).mean().item()  # variation across time
        frame_to_frame = (pred_mu_xyz[:, 1:] - pred_mu_xyz[:, :-1]).abs().mean().item()

        print("temporal_std:", temporal_std)
        print("mean |Δ|:", frame_to_frame)

        pred_logstd_xyz = torch.stack(pred_ls, dim=1) # (B,Tpred,33,3)

        kl = torch.stack(kls, dim=0).mean()  # scalar
        return pred_mu_xyz, pred_logstd_xyz, kl

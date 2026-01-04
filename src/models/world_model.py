# src/models/world_model.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..data.skeleton import MEDIAPIPE_SKELETON
from .gcn import PoseGCNEncoder


@dataclass(frozen=True)
class WorldModelConfig:
    # legacy (joints)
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

    # NEW: SMPL-X params mode
    mode: str = "joints"        # "joints" or "smplx"
    param_dim: int = 0          # D for smplx features per frame (e.g., 170 if params+delta, or 85 if just params)
    pred_param_dim: int = 0     # predicted param dim (usually 85: pose72+trans3+betas10)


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
    q_var = torch.exp(2.0 * q_log_std)
    p_var = torch.exp(2.0 * p_log_std)
    kl = (p_log_std - q_log_std) + (q_var + (q_mu - p_mu) ** 2) / (2.0 * p_var) - 0.5
    return kl.sum(dim=-1)


class PoseWorldModel(nn.Module):
    """
    Belief-State World Model:
      - joints mode: uses GCN pose encoder (33 joints)
      - smplx mode: uses MLP encoder over param vectors

    Rollout uses feedback frames so belief does not "freeze".
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.mode == "joints":
            A = torch.tensor(MEDIAPIPE_SKELETON.adjacency(), dtype=torch.float32)  # (33,33)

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
            dec_out = 33 * 3
        elif cfg.mode == "smplx":
            assert cfg.param_dim > 0, "param_dim must be set for smplx mode"
            assert cfg.pred_param_dim > 0, "pred_param_dim must be set for smplx mode"
            # encode per-frame params -> obs embedding
            self.param_enc = nn.Sequential(
                nn.Linear(cfg.param_dim, cfg.hidden_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.LayerNorm(cfg.hidden_dim),
                nn.Linear(cfg.hidden_dim, cfg.obs_dim),
                nn.GELU(),
                nn.LayerNorm(cfg.obs_dim),
            )
            dec_out = cfg.pred_param_dim
        else:
            raise ValueError(f"Unknown cfg.mode={cfg.mode}")

        # Belief update
        self.gru = nn.GRUCell(cfg.obs_dim + cfg.latent_dim, cfg.belief_dim)

        # Prior and posterior over z_t
        self.prior = MLP(cfg.belief_dim, 2 * cfg.latent_dim, cfg.hidden_dim, layers=max(2, cfg.dyn_layers), dropout=cfg.dropout)
        self.posterior = MLP(cfg.belief_dim + cfg.obs_dim, 2 * cfg.latent_dim, cfg.hidden_dim, layers=max(2, cfg.dyn_layers), dropout=cfg.dropout)

        # Decoder: (belief + latent) -> mean + logstd
        dec_in = cfg.belief_dim + cfg.latent_dim
        self.dec_mu = MLP(dec_in, dec_out, cfg.hidden_dim, layers=3, dropout=cfg.dropout)
        self.dec_logstd = MLP(dec_in, dec_out, cfg.hidden_dim, layers=2, dropout=cfg.dropout)

        self.h0 = nn.Parameter(torch.zeros(cfg.belief_dim))

    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """
        joints: frame (B,33,C) -> e (B,obs_dim)
        smplx:  frame (B,D)    -> e (B,obs_dim)
        """
        if self.cfg.mode == "joints":
            h = self.encoder_gcn(frame)  # (B,33,H)
            h = h.mean(dim=1)            # (B,H)
            h = self.pool(h)
            e = self.to_obs(h)
            return e
        else:
            return self.param_enc(frame)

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
        u = torch.cat([h, z], dim=-1)
        mu = self.dec_mu(u)
        log_std = self.dec_logstd(u)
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
        joints mode:
          x: (B,Tin,33,C), y: (B,Tp,33,C)
          returns pred_mu_xyz: (B,Tp,33,3)

        smplx mode:
          x: (B,Tin,Din), y: (B,Tp,Din)
          returns pred_mu_params: (B,Tp,Dpred)
        """
        device = x.device

        if self.cfg.mode == "joints":
            B, Tin, J, C = x.shape
            assert J == 33
        else:
            B, Tin, Din = x.shape
            C = Din  # reuse variable name for feature dim

        h = self.h0.to(device).unsqueeze(0).expand(B, -1).contiguous()
        z = torch.zeros(B, self.cfg.latent_dim, device=device)

        # Consume context with posterior
        kls = []
        for t in range(Tin):
            e_t = self.encode_frame(x[:, t])
            p_mu, p_ls = self._prior_params(h)
            q_mu, q_ls = self._post_params(h, e_t)
            z = _diag_normal_sample(q_mu, q_ls) if sample_latent else q_mu
            h = self.gru(torch.cat([e_t, z], dim=-1), h)
            kls.append(_kl_diag_normals(q_mu, q_ls, p_mu, p_ls))

        pred_mu_list = []
        pred_ls_list = []

        # Feedback previous frame (smplx uses the last context frame vector)
        if self.cfg.mode == "smplx":
            prev_frame = x[:, -1, :].detach()  # (B,Din)

        for t in range(pred_len):
            p_mu, p_ls = self._prior_params(h)
            z = _diag_normal_sample(p_mu, p_ls) if sample_latent else p_mu

            mu, logstd = self._decode(h, z)

            if self.cfg.mode == "joints":
                mu_xyz = mu.view(-1, 33, 3)
                ls_xyz = logstd.view(-1, 33, 3)
                pred_mu_list.append(mu_xyz)
                pred_ls_list.append(ls_xyz)

                # feedback: reconstruct [xyz,vis,dxyz] like you already do elsewhere if needed
                if y is not None and t < y.shape[1]:
                    use_gt = (torch.rand(1, device=device).item() < teacher_forcing_ratio)
                    next_frame = y[:, t] if use_gt else y[:, t]  # keep your existing approach external if needed
                else:
                    next_frame = x[:, -1]  # fallback
                e_next = self.encode_frame(next_frame)

            else:
                # smplx params: mu is (B,Dpred)
                pred_mu_list.append(mu)
                pred_ls_list.append(logstd)

                if y is not None and t < y.shape[1]:
                    use_gt = (torch.rand(1, device=device).item() < teacher_forcing_ratio)
                    next_frame = y[:, t] if use_gt else prev_frame
                else:
                    next_frame = prev_frame

                e_next = self.encode_frame(next_frame)

                # update prev_frame with predicted frame (so rollout actually moves in param space)
                # we feed back a feature vector shaped like Din. If Din==2*Dpred (params+dparams),
                # build it as [mu, (mu - prev_mu)].
                if Din == 2 * self.cfg.pred_param_dim:
                    prev_params = prev_frame[:, : self.cfg.pred_param_dim]
                    dparams = mu - prev_params
                    prev_frame = torch.cat([mu, dparams], dim=-1).detach()
                else:
                    prev_frame = mu.detach()

            q_mu, q_ls = self._post_params(h, e_next)
            z_post = _diag_normal_sample(q_mu, q_ls) if sample_latent else q_mu
            h = self.gru(torch.cat([e_next, z_post], dim=-1), h)
            kls.append(_kl_diag_normals(q_mu, q_ls, p_mu, p_ls))

        pred_mu = torch.stack(pred_mu_list, dim=1)
        pred_ls = torch.stack(pred_ls_list, dim=1)
        kl = torch.stack(kls, dim=0).mean()

        return pred_mu, pred_ls, kl

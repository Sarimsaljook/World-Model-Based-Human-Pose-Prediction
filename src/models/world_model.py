from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn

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


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        mods = []
        d = in_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(d, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        mods += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PoseWorldModel(nn.Module):
    """
    Single-person pose world model:
      - Encodes per-frame pose into latent state z_t
      - Learns transition z_{t+1} = f(z_t)
      - Decodes z_t -> joints (xyz)
      - Rolls out K steps by iterating transition
    """
    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        A = torch.tensor(MEDIAPIPE_SKELETON.adjacency(), dtype=torch.float32)  # (33,33)

        # We only feed xyz + vis + dxyz (7 dims) by default from dataset,
        # but allow cfg.joint_dim flexibility.
        self.encoder_gcn = PoseGCNEncoder(
            joint_dim=cfg.joint_dim,
            hidden_dim=cfg.hidden_dim,
            A=A,
            layers=cfg.gcn_layers,
            dropout=cfg.dropout,
        )

        # Pool joints -> person embedding
        self.pool = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        # Factorized latent: global + articulation (still one tensor, but split helps structure)
        self.to_latent = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

        # Transition model (shared across rollout steps)
        self.dynamics = MLP(
            in_dim=cfg.latent_dim,
            out_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            layers=cfg.dyn_layers,
            dropout=cfg.dropout,
        )
        self.latent_norm = nn.LayerNorm(cfg.latent_dim)

        # Decoder maps latent -> per-joint xyz (33*3)
        self.decoder = MLP(
            in_dim=cfg.latent_dim,
            out_dim=33 * 3,
            hidden_dim=cfg.hidden_dim,
            layers=3,
            dropout=cfg.dropout,
        )

    def encode_frame(self, pose_frame: torch.Tensor) -> torch.Tensor:
        """
        pose_frame: (B, 33, joint_dim)
        returns z: (B, latent_dim)
        """
        h = self.encoder_gcn(pose_frame)     # (B,33,H)
        h = h.mean(dim=1)                    # (B,H)
        h = self.pool(h)
        z = self.to_latent(h)
        return z

    def transition(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (B, latent_dim)
        """
        dz = self.dynamics(z)
        z_next = self.latent_norm(z + dz)
        return z_next

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (B, latent_dim)
        returns xyz: (B,33,3) in canonical space
        """
        out = self.decoder(z).view(-1, 33, 3)
        return out

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, steps: int) -> torch.Tensor:
        """
        z0: (B, latent_dim)
        returns preds: (B, steps, 33, 3)
        """
        preds = []
        z = z0
        for _ in range(steps):
            z = self.transition(z)
            preds.append(self.decode(z))
        return torch.stack(preds, dim=1)

    def forward(self, x: torch.Tensor, pred_len: int) -> torch.Tensor:
        """
        x: (B, T_in, 33, joint_dim)
        returns predicted xyz: (B, pred_len, 33, 3)
        """
        # Use last frame as state seed (simple & stable baseline world-model seed)
        last = x[:, -1]              # (B,33,C)
        z0 = self.encode_frame(last) # (B,latent)
        preds = []
        z = z0
        for _ in range(pred_len):
            z = self.transition(z)
            preds.append(self.decode(z))
        return torch.stack(preds, dim=1)

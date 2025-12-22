from __future__ import annotations
import torch
import torch.nn as nn


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, A: torch.Tensor, dropout: float) -> None:
        super().__init__()
        self.register_buffer("A", A)  # (J,J)
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, J, C)
        """
        # message passing: A @ x
        x = torch.matmul(self.A, x)  # (B,J,C)
        x = self.lin(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class PoseGCNEncoder(nn.Module):
    def __init__(self, joint_dim: int, hidden_dim: int, A: torch.Tensor, layers: int, dropout: float) -> None:
        super().__init__()
        self.in_proj = nn.Linear(joint_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            GraphConv(hidden_dim, hidden_dim, A=A, dropout=dropout) for _ in range(layers)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, J, joint_dim)
        returns: (B, J, hidden_dim)
        """
        h = self.in_proj(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_norm(h)

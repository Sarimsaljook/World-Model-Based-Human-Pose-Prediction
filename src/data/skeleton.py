from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# MediaPipe Pose (33 landmarks) connections (undirected edges).
# Based on MediaPipe documentation connections.
MP_EDGES: List[Tuple[int, int]] = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 12),
    (23, 24),
    (11, 23), (12, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (0, 9), (0, 10),
]


@dataclass(frozen=True)
class Skeleton:
    num_joints: int
    edges: List[Tuple[int, int]]

    def adjacency(self) -> np.ndarray:
        A = np.zeros((self.num_joints, self.num_joints), dtype=np.float32)
        for a, b in self.edges:
            A[a, b] = 1.0
            A[b, a] = 1.0
        # add self-loops
        np.fill_diagonal(A, 1.0)
        # normalize: D^-0.5 A D^-0.5
        D = np.sum(A, axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-8))
        return D_inv_sqrt @ A @ D_inv_sqrt

    def bone_pairs(self) -> List[Tuple[int, int]]:
        # Use edges as bones for constraints
        return list(self.edges)


MEDIAPIPE_SKELETON = Skeleton(num_joints=33, edges=MP_EDGES)

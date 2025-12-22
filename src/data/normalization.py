from __future__ import annotations
import numpy as np
from typing import Tuple


L_HIP, R_HIP = 23, 24
L_SH, R_SH = 11, 12


def pelvis_center_and_scale(pose_xyz: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    pose_xyz: (J,3) in normalized coords
    Returns: (J,3) centered+scaled, scale
    """
    pelvis = (pose_xyz[L_HIP] + pose_xyz[R_HIP]) * 0.5
    centered = pose_xyz - pelvis

    shoulder_mid = (centered[L_SH] + centered[R_SH]) * 0.5
    torso = float(np.linalg.norm(shoulder_mid))
    scale = torso if torso > 1e-6 else 1.0
    return centered / scale, scale


def finite_difference(x: np.ndarray) -> np.ndarray:
    """
    x: (T, J, C)
    returns dx: (T, J, C) with dx[0]=0
    """
    dx = np.zeros_like(x)
    dx[1:] = x[1:] - x[:-1]
    return dx

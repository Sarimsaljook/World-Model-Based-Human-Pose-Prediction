import os
from typing import Any

import numpy as np
import torch

# ---- Force an interactive backend BEFORE pyplot import ----
import matplotlib
# Try TkAgg first (most reliable on Windows), fallback to QtAgg.
try:
    matplotlib.use("TkAgg")
except Exception:
    matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import smplx

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NPZ = r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\smplx_dataset\sequences\downtown_walkDownhill_00_p0.npz"
SMPLX_DIR = r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data"

FPS = 30          # change to 10 if slow
STRIDE = 1        # set to 2/3 to skip frames if slow
POINTS = 8000     # render fewer points for speed (still full mesh detail)
ELEV = 15
AZIM = 90
BOUNDS = None

# -----------------------------
# Load data
# -----------------------------
data = np.load(NPZ, allow_pickle=True)

# prefer pose72/trans if present
if "pose72" in data and "trans" in data:
    pose72 = data["pose72"].astype(np.float32)   # (T,72)
    trans = data["trans"].astype(np.float32)     # (T,3)
else:
    # fallback to params layout [pose72, transl3, betas10]
    params = data["params"].astype(np.float32)
    pose72 = params[:, :72]
    trans = params[:, 72:75]

T = pose72.shape[0]
print(f"Loaded {T} frames from: {NPZ}")

# make transl relative and slightly scaled so motion is visible
trans = trans - trans[0]
trans = trans * 1.5

# -----------------------------
# Load SMPL-X
# -----------------------------
model = smplx.create(
    SMPLX_DIR,
    model_type="smplx",
    gender="neutral",
    num_betas=10,
    use_pca=False,
).to(DEVICE)
model.eval()

# betas: use file betas if present, else zeros
if "betas" in data:
    betas_np = data["betas"].astype(np.float32).reshape(-1)
else:
    betas_np = np.zeros((10,), dtype=np.float32)

# clamp/pad/truncate to model.num_betas safely
num_betas = int(model.num_betas)
if betas_np.shape[0] < num_betas:
    betas_np = np.pad(betas_np, (0, num_betas - betas_np.shape[0]))
elif betas_np.shape[0] > num_betas:
    betas_np = betas_np[:num_betas]

betas = torch.tensor(betas_np, device=DEVICE).unsqueeze(0)

# -----------------------------
# Setup figure
# -----------------------------
fig = plt.figure(figsize=(6, 8))
ax = fig.add_subplot(111, projection="3d")
ax.view_init(elev=ELEV, azim=AZIM)
ax.set_title("SMPL-X animation")
ax.axis("off")

# Create a placeholder scatter (we will update it)
scat = ax.scatter([0], [0], [0], s=1)

# Fixed bounds so camera doesn't jump
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_zlim(0.0, 2.2)

# For speed: sample a subset of vertices consistently
# (Still “full SMPL-X mesh” — just not drawing every point.)
verts_idx = None

@torch.no_grad()
def get_verts(frame_idx: int) -> tuple[Any, Any]:
    pose = torch.tensor(pose72[frame_idx], device=DEVICE).unsqueeze(0)
    transl = torch.tensor(trans[frame_idx], device=DEVICE).unsqueeze(0)

    out = model(
        betas=betas,
        global_orient=pose[:, :3],
        body_pose=pose[:, 3:66],   # 21*3 = 63
        transl=transl,
    )
    v = out.vertices[0].detach().cpu().numpy()
    j = out.joints[0].detach().cpu().numpy()  # (J,3)
    return v, j


def init():
    return (scat,)

def update(i):
    global verts_idx
    frame = (i * STRIDE) % T

    v, j = get_verts(frame)
    pelvis = j[0]  # joint 0 is usually pelvis/root in SMPL-X
    v = v - pelvis  # keep pelvis at origin


    global BOUNDS
    if BOUNDS is None:
        mins = v.min(axis=0)
        maxs = v.max(axis=0)
        center = (mins + maxs) / 2.0
        radius = np.max(maxs - mins) * 0.6  # padding

        BOUNDS = (center, radius)

    center, radius = BOUNDS
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

    # pick vertex subset once
    if verts_idx is None:
        if POINTS >= v.shape[0]:
            verts_idx = np.arange(v.shape[0])
        else:
            rng = np.random.default_rng(123)
            verts_idx = rng.choice(v.shape[0], size=POINTS, replace=False)

    v = v[verts_idx]

    # Update scatter points
    scat._offsets3d = (v[:, 0], v[:, 1], v[:, 2])
    ax.set_title(f"Frame {frame}/{T}")

    return (scat,)

# IMPORTANT: This is what keeps the window alive + animating
ani = FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=(T // STRIDE),
    interval=int(1000 / FPS),
    blit=False,   # 3D + blit is unreliable; keep False
)

plt.show()  # blocking GUI loop

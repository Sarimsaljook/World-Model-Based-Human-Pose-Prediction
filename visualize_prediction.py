import matplotlib
import numpy as np
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.data.skeleton import MEDIAPIPE_SKELETON

# -----------------------------
# Config
# -----------------------------
NPZ_PATH = "runs/latest/predictions/prediction.npz"
FPS = 6               # slow, smooth animation
FIG_SIZE = (6, 6)
LINE_WIDTH = 2.5
JOINT_SIZE = 30

# -----------------------------
# Load data
# -----------------------------
data = np.load(NPZ_PATH)

if "pred_xyz" in data:
    poses = data["pred_xyz"]
elif "pred" in data:
    poses = data["pred"]
else:
    raise KeyError(f"Unknown keys in npz: {data.files}")

edges = MEDIAPIPE_SKELETON.edges
T, J, _ = poses.shape

# -----------------------------
# Setup figure
# -----------------------------
fig, ax = plt.subplots(figsize=FIG_SIZE)
fig.canvas.manager.set_window_title("World Model Pose Prediction")

ax.set_facecolor("white")
ax.axis("off")
ax.set_aspect("equal")

# Compute fixed bounds to avoid jitter
xmin = poses[:, :, 0].min()
xmax = poses[:, :, 0].max()
ymin = poses[:, :, 1].min()
ymax = poses[:, :, 1].max()

pad = 0.1 * max(xmax - xmin, ymax - ymin)
ax.set_xlim(xmin - pad, xmax + pad)
ax.set_ylim(ymax + pad, ymin - pad)  # inverted Y for image coords

# -----------------------------
# Artists
# -----------------------------
lines = []
for _ in edges:
    line, = ax.plot([], [], "b-", lw=LINE_WIDTH, alpha=0.9)
    lines.append(line)

joints = ax.scatter([], [], c="red", s=JOINT_SIZE, zorder=3)

title = ax.text(
    0.5, 0.95, "",
    transform=ax.transAxes,
    ha="center", va="top",
    fontsize=12
)

# -----------------------------
# Animation functions
# -----------------------------
def init():
    for line in lines:
        line.set_data([], [])
    joints.set_offsets(np.empty((0, 2)))
    title.set_text("")
    return lines + [joints, title]


def update(frame_idx):
    pose = poses[frame_idx]

    for line, (i, j) in zip(lines, edges):
        line.set_data(
            [pose[i, 0], pose[j, 0]],
            [pose[i, 1], pose[j, 1]]
        )

    joints.set_offsets(pose[:, :2])
    title.set_text(f"Predicted Future Pose — frame {frame_idx + 1}/{T}")

    return lines + [joints, title]


# -----------------------------
# Run animation
# -----------------------------
ani = FuncAnimation(
    fig,
    update,
    frames=T,
    init_func=init,
    interval=1000 // FPS,
    blit=True
)

plt.show()

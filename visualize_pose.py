import matplotlib
import numpy as np
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.data.skeleton import MEDIAPIPE_SKELETON

data = np.load("src/data/pose_dataset/sequences/downtown_downstairs_00.npz", allow_pickle=True)
poses = data["pose"]        # (T, 33, 3)
edges = MEDIAPIPE_SKELETON.edges

fig, ax = plt.subplots(figsize=(6, 6))
ax.set_aspect("equal")
ax.axis("off")

# ----- Safe bounds -----
xy = poses[..., :2]
valid = np.isfinite(xy).all(axis=-1)
xs = xy[..., 0][valid]
ys = xy[..., 1][valid]

xmin, xmax = xs.min(), xs.max()
ymin, ymax = ys.min(), ys.max()
pad = 0.1 * max(xmax - xmin, ymax - ymin)

ax.set_xlim(xmin - pad, xmax + pad)
ax.set_ylim(ymax + pad, ymin - pad)

lines = [ax.plot([], [], "b-", lw=2)[0] for _ in edges]
joints = ax.scatter([], [], c="red", s=20)

def update(t):
    pose = poses[t]

    for line, (i, j) in zip(lines, edges):
        if not (np.isfinite(pose[i, :2]).all() and np.isfinite(pose[j, :2]).all()):
            line.set_data([], [])
        else:
            line.set_data([pose[i, 0], pose[j, 0]],
                          [pose[i, 1], pose[j, 1]])

    joints.set_offsets(pose[:, :2])
    return lines + [joints]

ani = FuncAnimation(fig, update, frames=len(poses), interval=100)
plt.show()

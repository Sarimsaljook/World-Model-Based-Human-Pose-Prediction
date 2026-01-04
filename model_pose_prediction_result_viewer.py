from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# MediaPipe 33 skeleton edges
EDGES = [
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),

    # Arms
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (16, 18),
    (17, 19), (18, 20),

    # Legs
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),

    # Feet links
    (27, 31), (28, 32),
]

# MediaPipe landmark indices used for orientation
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24


# NPZ loading helpers
def _find_pose_array(npz: np.lib.npyio.NpzFile) -> np.ndarray:
    keys = list(npz.files)

    candidates = [
        "pred_xyz", "pred", "y_pred", "future_xyz", "yhat_xyz",
        "xyz", "pose", "poses", "preds", "prediction", "predictions",
    ]

    arr = None
    for k in candidates:
        if k in keys:
            arr = npz[k]
            break
    if arr is None:
        for k in keys:
            a = npz[k]
            if isinstance(a, np.ndarray) and a.ndim >= 3 and a.shape[-1] == 3:
                arr = a
                break

    if arr is None:
        raise KeyError(f"Could not find pose array in npz. Keys: {keys}")

    arr = np.asarray(arr, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]

    return arr


def load_npz_pose(path: str) -> np.ndarray:
    data = np.load(path, allow_pickle=True)
    arr = _find_pose_array(data)

    if arr.ndim == 3:
        if arr.shape[1:] != (33, 3):
            raise ValueError(f"Expected (T,33,3), got {arr.shape}")
        return arr
    elif arr.ndim == 4:
        if arr.shape[-2:] != (33, 3):
            raise ValueError(f"Expected (K,T,33,3), got {arr.shape}")
        return arr
    else:
        raise ValueError(f"Unsupported pose array shape: {arr.shape}")


# upright canonicalization
def safe_norm(v: np.ndarray, eps: float = 1e-8) -> float:
    n = float(np.linalg.norm(v))
    return n if np.isfinite(n) and n > eps else eps


def canonicalize_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Make the 3D pose upright and consistently oriented.

    Steps:
    1) Translate so pelvis-center is at origin.
    2) Rotate so "up" is aligned with +Z (using torso vector hip->shoulder).
    3) Rotate around Z so shoulders face consistent direction (reduce yaw flip).
    4) If still upside-down, flip Z.

    seq: (T,33,3)
    returns: (T,33,3)
    """
    if seq.shape[0] < 1:
        return seq

    seq = seq.copy()

    # Use a stable reference frame median over time
    ref = np.nanmedian(seq, axis=0)  # (33,3)

    # pelvis center
    hip_c = 0.5 * (ref[L_HIP] + ref[R_HIP])
    # shoulder center
    sh_c = 0.5 * (ref[L_SHOULDER] + ref[R_SHOULDER])

    # Translate pelvis center to origin
    seq -= hip_c[None, None, :]

    # Recompute ref after translation
    ref = np.nanmedian(seq, axis=0)
    sh_c = 0.5 * (ref[L_SHOULDER] + ref[R_SHOULDER])
    hip_c = 0.5 * (ref[L_HIP] + ref[R_HIP])

    # up direction in current coordinates is hip to shoulder
    up = sh_c - hip_c
    up_n = safe_norm(up)
    up = up / up_n

    # Rotate so up aligns with +Z
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    v = np.cross(up, target)
    s = safe_norm(v)
    c = float(np.dot(up, target))

    # Rodrigues rotation formula
    if s < 1e-6:
        R_up = np.eye(3, dtype=np.float32)
        if c < 0:  # opposite direction -> 180 deg flip
            R_up = np.array([[1, 0, 0],
                             [0,-1, 0],
                             [0, 0,-1]], dtype=np.float32)
    else:
        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ], dtype=np.float32)
        R_up = np.eye(3, dtype=np.float32) + vx + (vx @ vx) * ((1 - c) / (s * s))

    seq = seq @ R_up.T

    # Yaw normalization using shoulder line
    ref = np.nanmedian(seq, axis=0)
    shoulder_vec = ref[R_SHOULDER] - ref[L_SHOULDER]  # left to right
    # Project to XY plane and align to +X
    shoulder_xy = shoulder_vec.copy()
    shoulder_xy[2] = 0.0
    if safe_norm(shoulder_xy) > 1e-6:
        shoulder_xy = shoulder_xy / safe_norm(shoulder_xy)
        # angle to rotate around Z so shoulder_xy aligns with +X
        ang = np.arctan2(shoulder_xy[1], shoulder_xy[0])
        c, s = np.cos(-ang), np.sin(-ang)
        Rz = np.array([[c, -s, 0],
                       [s,  c, 0],
                       [0,  0, 1]], dtype=np.float32)
        seq = seq @ Rz.T

    # ensure shoulders are above hips in Z upright
    ref = np.nanmedian(seq, axis=0)
    hip_z = float(0.5 * (ref[L_HIP, 2] + ref[R_HIP, 2]))
    sh_z = float(0.5 * (ref[L_SHOULDER, 2] + ref[R_SHOULDER, 2]))
    if sh_z < hip_z:
        seq[..., 2] *= -1.0

    return seq


def compute_bounds(seq: np.ndarray, pad_ratio: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    xyz = seq.reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if xyz.shape[0] == 0:
        return np.array([-1, -1, -1], dtype=np.float32), np.array([1, 1, 1], dtype=np.float32)

    mn = xyz.min(axis=0)
    mx = xyz.max(axis=0)
    center = (mn + mx) / 2.0
    span = (mx - mn).max()
    span = max(float(span), 1e-3)
    pad = span * pad_ratio
    mn = center - (span / 2.0 + pad)
    mx = center + (span / 2.0 + pad)
    return mn, mx


# Viewer App
class Pose3DViewer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("3D Pose Motion Viewer (.npz)")
        self.root.geometry("1100x820")

        # Data
        self.seq: np.ndarray | None = None  # (T,33,3)
        self.T: int = 0
        self.frame: int = 0
        self.sample_k: int = 0  # if loaded (K,T,33,3)
        self.K_total: int = 1

        # Playback state
        self.playing = False
        self._job = None

        # Settings
        self.fps = tk.IntVar(value=10)
        self.exag = tk.DoubleVar(value=1.0)
        self.trail = tk.IntVar(value=10)  # number of previous frames to show

        # Build UI
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=12)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Load .npz", command=self.on_load).pack(side=tk.LEFT)

        self.info_var = tk.StringVar(value="No file loaded.")
        ttk.Label(top, textvariable=self.info_var, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(12, 0))

        # Matplotlib figure
        fig = Figure(figsize=(8.6, 6.6), dpi=100)
        self.ax = fig.add_subplot(111, projection="3d")
        self.ax.set_axis_off()

        self.canvas = FigureCanvasTkAgg(fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        # Controls panel
        controls = ttk.Frame(self.root, padding=(12, 8, 12, 12))
        controls.pack(side=tk.BOTTOM, fill=tk.X)

        # Play/Pause/Step
        self.play_btn = ttk.Button(controls, text="▶ Play", command=self.on_play, state=tk.DISABLED)
        self.pause_btn = ttk.Button(controls, text="⏸ Pause", command=self.on_pause, state=tk.DISABLED)
        self.step_btn = ttk.Button(controls, text="Step ▶", command=self.on_step, state=tk.DISABLED)
        self.back_btn = ttk.Button(controls, text="◀ Step", command=self.on_back, state=tk.DISABLED)

        self.play_btn.grid(row=0, column=0, padx=6, pady=4)
        self.pause_btn.grid(row=0, column=1, padx=6, pady=4)
        self.back_btn.grid(row=0, column=2, padx=6, pady=4)
        self.step_btn.grid(row=0, column=3, padx=6, pady=4)

        # FPS
        ttk.Label(controls, text="FPS").grid(row=0, column=4, padx=(18, 6))
        fps_spin = ttk.Spinbox(controls, from_=1, to=60, textvariable=self.fps, width=6)
        fps_spin.grid(row=0, column=5, padx=6)

        # Motion exaggeration
        ttk.Label(controls, text="Motion exaggeration").grid(row=0, column=6, padx=(18, 6))
        exag_scale = ttk.Scale(controls, from_=0.5, to=8.0, variable=self.exag, orient=tk.HORIZONTAL, length=240, command=lambda *_: self.render())
        exag_scale.grid(row=0, column=7, padx=6)

        # Trail
        ttk.Label(controls, text="Trail").grid(row=0, column=8, padx=(18, 6))
        trail_spin = ttk.Spinbox(controls, from_=0, to=60, textvariable=self.trail, width=6, command=self.render)
        trail_spin.grid(row=0, column=9, padx=6)

        # Frame scrub + counter
        self.scrub = ttk.Scale(controls, from_=0, to=1, orient=tk.HORIZONTAL, length=780, command=self.on_scrub)
        self.scrub.grid(row=1, column=0, columnspan=8, sticky="we", padx=(0, 10), pady=(10, 0))

        self.frame_var = tk.StringVar(value="Frame: - / -")
        ttk.Label(controls, textvariable=self.frame_var, font=("Consolas", 11)).grid(row=1, column=8, columnspan=2, sticky="e", pady=(10, 0))

        controls.grid_columnconfigure(7, weight=1)
        controls.grid_columnconfigure(0, weight=0)

        note = ttk.Label(self.root, text="Mouse: drag to rotate • scroll to zoom • right-drag to pan",
                         font=("Segoe UI", 9))
        note.pack(side=tk.BOTTOM, pady=(0, 6))

    # Actions
    def on_load(self):
        path = filedialog.askopenfilename(
            title="Select prediction .npz",
            filetypes=[("NPZ files", "*.npz"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            raw = load_npz_pose(path)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            return

        if raw.ndim == 4:
            self.K_total = raw.shape[0]
            self.sample_k = 0
            seq = raw[self.sample_k]
        else:
            self.K_total = 1
            self.sample_k = 0
            seq = raw

        # Canonicalize
        seq = canonicalize_sequence(seq)

        # Store
        self.seq = seq
        self.T = int(seq.shape[0])
        self.frame = 0

        # Enable UI
        for b in (self.play_btn, self.pause_btn, self.step_btn, self.back_btn):
            b["state"] = tk.NORMAL

        self.scrub.configure(from_=0.0, to=1.0)
        self.scrub.set(0.0)

        self.info_var.set(f"Loaded: {path}   |   Frames: {self.T}   |   Joints: 33   |   Samples: {self.K_total}")
        self.render()

    def on_play(self):
        if self.seq is None:
            return
        self.playing = True
        self._tick()

    def on_pause(self):
        self.playing = False
        if self._job is not None:
            try:
                self.root.after_cancel(self._job)
            except Exception:
                pass
            self._job = None

    def on_step(self):
        if self.seq is None:
            return
        self.playing = False
        self.frame = min(self.T - 1, self.frame + 1)
        self._sync_scrub()
        self.render()

    def on_back(self):
        if self.seq is None:
            return
        self.playing = False
        self.frame = max(0, self.frame - 1)
        self._sync_scrub()
        self.render()

    def on_scrub(self, value):
        if self.seq is None:
            return
        t = int(float(value) * max(1, (self.T - 1)))
        self.frame = max(0, min(self.T - 1, t))
        self.render()

    # Playback tick
    def _tick(self):
        if not self.playing or self.seq is None:
            return

        self.frame += 1
        if self.frame >= self.T:
            self.frame = self.T - 1
            self.playing = False
            return

        self._sync_scrub()
        self.render()

        fps = max(1, int(self.fps.get()))
        delay_ms = int(1000 / fps)
        self._job = self.root.after(delay_ms, self._tick)

    def _sync_scrub(self):
        if self.T <= 1:
            self.scrub.set(0.0)
        else:
            self.scrub.set(self.frame / (self.T - 1))

    # Render
    def render(self):
        if self.seq is None:
            return

        seq = self.seq
        t = self.frame
        T = self.T
        exag = float(self.exag.get())
        trail = int(self.trail.get())

        # makes subtle motion obvious
        p = seq[t].copy()
        if T > 1:
            prev = seq[max(0, t - 1)]
            p = prev + (p - prev) * exag

        # bounds from entire sequence
        mn, mx = compute_bounds(seq, pad_ratio=0.25)

        zoom = 0.45
        center = (mn + mx) / 2
        mn, mx = center + (mn - center) * zoom, center + (mx - center) * zoom

        self.ax.cla()
        self.ax.set_axis_off()

        # Keep consistent upright view
        self.ax.set_xlim(mn[0], mx[0])
        self.ax.set_ylim(mn[1], mx[1])
        self.ax.set_zlim(mn[2], mx[2])

        # Set default camera angle
        if t == 0:
            self.ax.view_init(elev=18, azim=-70)

        # ghost frames
        if trail > 0:
            start = max(0, t - trail)
            for tt in range(start, t):
                alpha = (tt - start + 1) / max(1, (t - start + 1))
                alpha *= 0.25  # faint
                pt = seq[tt]
                self._draw_pose(pt, lw=1.6, alpha=alpha)

        # current pose
        self._draw_pose(p, lw=3.2, alpha=0.95, joints=True)

        # Frame text
        self.frame_var.set(f"Frame: {t+1:04d} / {T:04d}")

        self.canvas.draw_idle()

    def _draw_pose(self, pose: np.ndarray, lw: float, alpha: float, joints: bool = False):
        # lines
        for i, j in EDGES:
            a = pose[i]
            b = pose[j]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            self.ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], linewidth=lw, alpha=alpha)

        if joints:
            self.ax.scatter(pose[:, 0], pose[:, 1], pose[:, 2], s=18, alpha=alpha)

if __name__ == "__main__":
    root = tk.Tk()
    try:
        style = ttk.Style()
        style.theme_use("clam")
    except Exception:
        pass
    Pose3DViewer(root)
    root.mainloop()

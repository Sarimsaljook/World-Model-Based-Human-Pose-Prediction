# eval_pose_prediction_ui.py
# Research-grade evaluation UI for 3DPW pose forecasting (context=30, pred=15 by default)
#
# Features
# - Split screen playback:
#     LEFT : GT context (gray) -> GT future (blue)
#     RIGHT: GT context (gray) -> Predicted future (orange) + stochastic rollouts (faint orange)
# - Quantitative dashboard (live):
#     MPJPE (per-frame + summary), Vel error, Acc error, Bone-length drift, Final summarized "LOSS"
# - Stochastic rollouts:
#     Runs the prediction pipeline K times with different seeds and overlays all samples
#     (also reports mean/median/best/worst)
# - Paper-ready exports:
#     Saves (A) side-by-side skeleton figure and (B) error-vs-horizon plot at high DPI (PNG/PDF)
#
# Assumptions (matches your current project):
# - GT poses stored in: src/data/pose_dataset/sequences/<video_stem>.npz with key "pose" of shape (T,33,4)
# - Prediction pipeline invoked by: python -m scripts.predict_video --config ... --checkpoint ... --video ... --out_dir ...
# - Prediction output is: <out_dir>/prediction.npz containing pred pose sequence (Tp,33,3) under keys like pred_xyz/pred/y_pred/etc.
#
# Notes:
# - This script does NOT overlay on real video. It evaluates in pose-space for research accuracy.
# - Evaluation modes:
#     * "Root-relative" (recommended) removes global drift: subtract ROOT_JOINT each frame.
#     * "Absolute" compares raw coords directly (useful if your model predicts absolute camera coords).
#
# Run:
#   python eval_pose_prediction_ui.py
#
from __future__ import annotations

import os
import sys
import math
import time
import threading
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# Your skeleton abstraction
from src.data.skeleton import MEDIAPIPE_SKELETON

POSE_DATASET_DIR = Path("src/data/pose_dataset/sequences")
ROOT_JOINT = 23  # mediapipe left hip-ish; in your project you used 23 as "mid-hip"
L_HIP, R_HIP = 23, 24
L_SHOULDER, R_SHOULDER = 11, 12


# -----------------------------
# Utility: loading & prediction
# -----------------------------
def list_videos(videos_dir: Path) -> List[Path]:
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    vids = [p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    vids.sort(key=lambda p: p.name.lower())
    return vids


def load_gt_full_xyz(video_path: Path) -> np.ndarray:
    """Loads GT xyz from 3DPW .npz: (T,33,3)."""
    gt_npz = POSE_DATASET_DIR / f"{video_path.stem}.npz"
    if not gt_npz.exists():
        raise FileNotFoundError(f"GT pose file not found: {gt_npz}")

    data = np.load(gt_npz, allow_pickle=True)
    if "pose" not in data:
        raise KeyError(f"'pose' not found in {gt_npz}. Keys: {data.files}")

    pose = np.asarray(data["pose"], dtype=np.float32)  # (T,33,4)
    if pose.ndim != 3 or pose.shape[1:] != (33, 4):
        raise ValueError(f"Invalid GT pose shape in {gt_npz}: {pose.shape} (expected (T,33,4))")

    xyz = pose[..., :3].astype(np.float32)  # (T,33,3)
    return xyz


def load_prediction_npz(npz_path: Path) -> np.ndarray:
    """
    Returns pred_xyz shaped (Tp,33,3).
    Tries several common key names.
    """
    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.files)

    pred_keys = ["pred_xyz", "pred", "y_pred", "future_xyz", "yhat_xyz"]
    pred = None
    for k in pred_keys:
        if k in keys:
            pred = data[k]
            break
    if pred is None:
        raise KeyError(f"Could not find prediction in {npz_path}. Found keys: {data.files}")

    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim != 3 or pred.shape[1:] != (33, 3):
        raise ValueError(f"Invalid pred shape in {npz_path}: {pred.shape} (expected (Tp,33,3))")

    return pred

def normalize_by_torso(seq: np.ndarray) -> np.ndarray:
    """
    seq: (T,33,3)
    returns torso-normalized sequence
    """
    out = seq.copy()
    for t in range(seq.shape[0]):
        scale = compute_torso_scale(seq[t])
        out[t] /= scale
    return out

def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    pred, gt: (33,3)
    returns aligned pred
    """
    mu_pred = pred.mean(axis=0)
    mu_gt   = gt.mean(axis=0)

    X = pred - mu_pred
    Y = gt   - mu_gt

    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    X_aligned = X @ R
    return X_aligned + mu_gt

def run_predict_video(
    python_exe: str,
    project_root: Path,
    config_path: Path,
    checkpoint_path: Path,
    video_path: Path,
    out_dir: Path,
    seed: Optional[int] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    """
    Calls your pipeline entrypoint.
    If your scripts.predict_video supports --seed, you can add it in this wrapper easily.
    If not, we still set env seeds for best-effort stochastic runs.
    """
    cmd = [
        python_exe,
        "-m",
        "scripts.predict_video",
        "--config", str(config_path),
        "--checkpoint", str(checkpoint_path),
        "--video", str(video_path),
        "--out_dir", str(out_dir),
    ]

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    # Best-effort determinism/stochastic control
    if seed is not None:
        env["PYTHONHASHSEED"] = str(seed)
        env["EVAL_SEED"] = str(seed)
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        # If your predict script reads an env seed, it will pick it up.
        # If it supports a CLI seed, uncomment the next two lines and implement in predict_video:
        # cmd += ["--seed", str(seed)]

    proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            "Prediction pipeline failed.\n\n"
            f"Command:\n{' '.join(cmd)}\n\n"
            f"STDOUT:\n{proc.stdout}\n\n"
            f"STDERR:\n{proc.stderr}"
        )


# -----------------------------
# Evaluation math (research-grade)
# -----------------------------
def compute_torso_scale(xyz: np.ndarray) -> float:
    """Torso length from shoulders to hips (2D/3D both ok)."""
    shoulder = 0.5 * (xyz[L_SHOULDER] + xyz[R_SHOULDER])
    hip = 0.5 * (xyz[L_HIP] + xyz[R_HIP])
    s = float(np.linalg.norm(shoulder - hip))
    return s if (math.isfinite(s) and s > 1e-8) else 1.0


def to_root_relative(seq: np.ndarray, root_joint: int = ROOT_JOINT) -> np.ndarray:
    """Subtracts root joint per-frame: (T,33,3) -> root-relative."""
    root = seq[:, root_joint:root_joint+1, :]
    return seq - root


def mpjpe_per_frame(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Returns (T,) MPJPE over joints for each frame."""
    # pred/gt: (T,33,3)
    err = np.linalg.norm(pred - gt, axis=-1)  # (T,33)
    return err.mean(axis=1)  # (T,)


def mean_velocity_error(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape[0] < 2:
        return 0.0
    v_pred = np.diff(pred, axis=0)
    v_gt = np.diff(gt, axis=0)
    return float(np.linalg.norm(v_pred - v_gt, axis=-1).mean())


def mean_acceleration_error(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape[0] < 3:
        return 0.0
    a_pred = np.diff(pred, n=2, axis=0)
    a_gt = np.diff(gt, n=2, axis=0)
    return float(np.linalg.norm(a_pred - a_gt, axis=-1).mean())


def bone_lengths(seq: np.ndarray, edges: List[Tuple[int, int]]) -> np.ndarray:
    """Returns (T, E) bone lengths."""
    T = seq.shape[0]
    E = len(edges)
    out = np.empty((T, E), dtype=np.float32)
    for e, (i, j) in enumerate(edges):
        out[:, e] = np.linalg.norm(seq[:, i] - seq[:, j], axis=-1)
    return out


def bone_drift_ratio(pred: np.ndarray, edges: List[Tuple[int, int]]) -> float:
    """
    Bone drift: std/mean of bone lengths across time + edges.
    Lower is better.
    """
    bl = bone_lengths(pred, edges)  # (T,E)
    mu = float(bl.mean())
    sd = float(bl.std())
    return float(sd / (mu + 1e-6))


def horizon_summary(mpjpe_pf: np.ndarray) -> Dict[str, float]:
    """Convenient horizon report."""
    out = {}
    T = mpjpe_pf.shape[0]
    for k in [1, 5, 10, 15]:
        if k <= T:
            out[f"MPJPE@{k}"] = float(mpjpe_pf[k-1])
    out["MPJPE_mean"] = float(mpjpe_pf.mean()) if T > 0 else 0.0
    out["MPJPE_final"] = float(mpjpe_pf[-1]) if T > 0 else 0.0
    # "LOSS" = mean MPJPE over horizon (main headline)
    out["LOSS"] = out["MPJPE_mean"]
    return out


# -----------------------------
# Data containers
# -----------------------------
@dataclass
class EvalWindow:
    video_path: Path
    context_xyz: np.ndarray   # (Tc,33,3)
    future_gt_xyz: np.ndarray # (Tp,33,3)
    pred_samples: np.ndarray  # (K,Tp,33,3)  K>=1
    # derived / cached
    edges: List[Tuple[int, int]]


@dataclass
class MetricsPack:
    mpjpe_per_frame: np.ndarray       # (Tp,)
    mpjpe_summary: Dict[str, float]
    vel_err: float
    acc_err: float
    bone_drift: float


# -----------------------------
# Plot panels
# -----------------------------
class PosePanel:
    """
    A skeleton playback panel that can show:
      - context pose (faint gray)
      - either GT future (blue) or predicted future (orange)
      - optionally, stochastic samples overlay (faint orange)
    """
    def __init__(self, parent, title: str, edges: List[Tuple[int, int]]):
        self.edges = edges

        self.fig = plt.Figure(figsize=(5.3, 5.3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_aspect("equal")
        self.ax.set_axis_off()

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill=tk.BOTH, expand=True)

        self.title = self.ax.text(
            0.02, 0.98, title, transform=self.ax.transAxes,
            ha="left", va="top", fontsize=12, fontweight="semibold"
        )

        # Artists:
        # context skeleton
        self.ctx_lines = [self.ax.plot([], [], lw=2.0, alpha=0.35)[0] for _ in self.edges]
        self.ctx_joints = self.ax.scatter([], [], s=18, alpha=0.35)

        # main skeleton (GT future or pred)
        self.main_lines = [self.ax.plot([], [], lw=2.8, alpha=0.95)[0] for _ in self.edges]
        self.main_joints = self.ax.scatter([], [], s=26, alpha=0.95)

        # stochastic overlays (many skeletons with low alpha)
        self.sample_lines: List[List] = []  # list of list of Line2D per sample

        self._bounds_set = False

    def set_bounds_from_sequence(self, seq: np.ndarray):
        """
        seq: (T,33,3) or (K,T,33,3); uses x/y
        """
        if seq.ndim == 4:
            xy = seq[..., :2].reshape(-1, 2)
        else:
            xy = seq[..., :2].reshape(-1, 2)

        finite = np.isfinite(xy).all(axis=1)
        if not finite.any():
            return

        xy = xy[finite]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        # pad for nice framing
        dx = xmax - xmin
        dy = ymax - ymin
        pad = 0.15 * max(dx, dy, 1e-3)

        self.ax.set_xlim(xmin - pad, xmax + pad)
        self.ax.set_ylim(ymax + pad, ymin - pad)  # invert Y for typical image-ish coords
        self._bounds_set = True

    def _draw_skeleton(self, lines, joints_scatter, pose_xy: np.ndarray, line_color: str, joint_color: str, alpha: float):
        valid = np.isfinite(pose_xy).all(axis=-1)
        for ln, (i, j) in zip(lines, self.edges):
            if not (valid[i] and valid[j]):
                ln.set_data([], [])
                continue
            ln.set_data([pose_xy[i, 0], pose_xy[j, 0]], [pose_xy[i, 1], pose_xy[j, 1]])
            ln.set_color(line_color)
            ln.set_alpha(alpha)

        pts = pose_xy[valid]
        if pts.size == 0:
            joints_scatter.set_offsets(np.empty((0, 2)))
        else:
            joints_scatter.set_offsets(pts)
        joints_scatter.set_color(joint_color)
        joints_scatter.set_alpha(alpha)

    def clear_samples(self):
        # remove any existing sample artists
        for sample in self.sample_lines:
            for ln in sample:
                ln.remove()
        self.sample_lines = []

    def set_num_samples(self, K: int):
        self.clear_samples()
        # Create K overlays (each with E edges)
        for _ in range(K):
            sample = [self.ax.plot([], [], lw=2.0, alpha=0.18)[0] for _ in self.edges]
            self.sample_lines.append(sample)

    def render(
        self,
        ctx_pose: np.ndarray,            # (33,3)
        main_pose: np.ndarray,           # (33,3)
        main_color_lines: str,
        main_color_joints: str,
        ctx_color_lines: str = "#888888",
        ctx_color_joints: str = "#888888",
        samples_pose: Optional[np.ndarray] = None,  # (K,33,3)
    ):
        if not self._bounds_set:
            # caller should set bounds from a whole sequence; if not, set from current frame
            self.set_bounds_from_sequence(np.stack([ctx_pose, main_pose], axis=0))

        self._draw_skeleton(self.ctx_lines, self.ctx_joints, ctx_pose[:, :2], ctx_color_lines, ctx_color_joints, alpha=0.35)
        self._draw_skeleton(self.main_lines, self.main_joints, main_pose[:, :2], main_color_lines, main_color_joints, alpha=0.95)

        if samples_pose is not None:
            K = samples_pose.shape[0]
            if len(self.sample_lines) != K:
                self.set_num_samples(K)
            for k in range(K):
                pose_xy = samples_pose[k, :, :2]
                valid = np.isfinite(pose_xy).all(axis=-1)
                for ln, (i, j) in zip(self.sample_lines[k], self.edges):
                    if not (valid[i] and valid[j]):
                        ln.set_data([], [])
                        continue
                    ln.set_data([pose_xy[i, 0], pose_xy[j, 0]], [pose_xy[i, 1], pose_xy[j, 1]])
                    ln.set_color("#FF7043")  # faint orange
                    ln.set_alpha(0.18)

        self.canvas.draw_idle()


class ErrorPlotPanel:
    """Paper-ready error vs horizon plot."""
    def __init__(self, parent):
        self.fig = plt.Figure(figsize=(10.6, 2.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill=tk.BOTH, expand=True)

        self.ax.set_xlabel("Horizon (frames)")
        self.ax.set_ylabel("MPJPE")
        self.ax.grid(True, alpha=0.25)

        self.line_gt = None
        self.line_mean = None
        self.band = None

    def render(self, mpjpe_samples: np.ndarray):
        """
        mpjpe_samples: (K,T)
        Shows mean and [10%,90%] band.
        """
        self.ax.clear()
        self.ax.set_xlabel("Horizon (frames)")
        self.ax.set_ylabel("MPJPE")
        self.ax.grid(True, alpha=0.25)

        K, T = mpjpe_samples.shape
        x = np.arange(1, T + 1)

        mean = mpjpe_samples.mean(axis=0)
        p10 = np.percentile(mpjpe_samples, 10, axis=0)
        p90 = np.percentile(mpjpe_samples, 90, axis=0)

        self.ax.plot(x, mean, lw=2.2)
        self.ax.fill_between(x, p10, p90, alpha=0.22)

        self.ax.set_title("Prediction error vs horizon (mean with 10–90% band)")
        self.canvas.draw_idle()

    def save(self, path: Path, dpi: int = 300):
        self.fig.savefig(str(path), dpi=dpi, bbox_inches="tight")


# -----------------------------
# Main UI app
# -----------------------------
class EvaluationApp:
    def __init__(
        self,
        root: tk.Tk,
        project_root: Path,
        videos_dir: Path,
        config_path: Path,
        checkpoint_path: Path,
        out_dir: Path,
        context_len: int = 30,
        pred_len: int = 15,
    ):
        self.root = root
        self.project_root = project_root
        self.videos_dir = videos_dir
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.out_dir = out_dir

        self.context_len = int(context_len)
        self.pred_len = int(pred_len)
        self.edges = MEDIAPIPE_SKELETON.edges

        # State
        self.eval_window: Optional[EvalWindow] = None
        self.metrics_samples: Optional[List[MetricsPack]] = None
        self.mpjpe_samples_matrix: Optional[np.ndarray] = None  # (K,Tp)
        self.playing = False
        self.frame_idx = 0  # 0..(Tc+Tp-1)
        self._job = None
        self._updating_scrub = False

        self._build_ui()
        self._refresh_video_list()

    # ---------- UI ----------
    def _build_ui(self):
        self.root.title("Pose Forecast Evaluation — 3DPW Research UI")
        self.root.geometry("1320x860")

        top = ttk.Frame(self.root, padding=12)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Video:", font=("Segoe UI", 11)).pack(side=tk.LEFT)
        self.video_var = tk.StringVar(value="")
        self.video_combo = ttk.Combobox(top, textvariable=self.video_var, state="readonly", width=55)
        self.video_combo.pack(side=tk.LEFT, padx=(8, 12))

        ttk.Label(top, text="Context:", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.ctx_var = tk.IntVar(value=self.context_len)
        ttk.Spinbox(top, from_=5, to=200, textvariable=self.ctx_var, width=6).pack(side=tk.LEFT, padx=(6, 10))

        ttk.Label(top, text="Pred:", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.pred_var = tk.IntVar(value=self.pred_len)
        ttk.Spinbox(top, from_=1, to=120, textvariable=self.pred_var, width=6).pack(side=tk.LEFT, padx=(6, 16))

        ttk.Label(top, text="Stochastic K:", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.k_var = tk.IntVar(value=5)
        ttk.Spinbox(top, from_=1, to=30, textvariable=self.k_var, width=6).pack(side=tk.LEFT, padx=(6, 16))

        self.eval_mode = tk.StringVar(value="root")
        ttk.Radiobutton(top, text="Root-relative eval", variable=self.eval_mode, value="root").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(top, text="Absolute eval", variable=self.eval_mode, value="abs").pack(side=tk.LEFT, padx=(0, 18))

        self.run_btn = ttk.Button(top, text="Run Evaluation", command=self.on_run_eval)
        self.run_btn.pack(side=tk.LEFT)

        self.export_btn = ttk.Button(top, text="Export Paper Figures", command=self.on_export, state=tk.DISABLED)
        self.export_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(top, textvariable=self.status_var, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(14, 0))

        # Controls
        controls = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        controls.pack(side=tk.TOP, fill=tk.X)

        self.play_btn = ttk.Button(controls, text="▶ Play", command=self.on_play, state=tk.DISABLED)
        self.pause_btn = ttk.Button(controls, text="⏸ Pause", command=self.on_pause, state=tk.DISABLED)
        self.restart_btn = ttk.Button(controls, text="↺ Restart", command=self.on_restart, state=tk.DISABLED)

        self.play_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.pause_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.restart_btn.pack(side=tk.LEFT, padx=(0, 18))

        ttk.Label(controls, text="FPS:", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.fps_var = tk.IntVar(value=8)
        ttk.Spinbox(controls, from_=1, to=60, textvariable=self.fps_var, width=6).pack(side=tk.LEFT, padx=(6, 18))

        ttk.Label(controls, text="Scrub:", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.scrub = ttk.Scale(controls, from_=0, to=1, orient=tk.HORIZONTAL, length=520, command=self.on_scrub)
        self.scrub.pack(side=tk.LEFT, padx=(8, 0))

        # Split panels
        mid = ttk.Frame(self.root, padding=(12, 6, 12, 6))
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(mid)
        right = ttk.Frame(mid)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.left_panel = PosePanel(left, "LEFT: GT context → GT future", self.edges)
        self.right_panel = PosePanel(right, "RIGHT: GT context → Pred future (+ stochastic)", self.edges)

        # Metrics dashboard + error plot
        bottom = ttk.Frame(self.root, padding=(12, 6, 12, 12))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        dash = ttk.Frame(bottom)
        dash.pack(side=tk.TOP, fill=tk.X)

        self.metrics_text = tk.Text(dash, height=8, width=120, font=("Consolas", 11))
        self.metrics_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        plotbox = ttk.Frame(bottom)
        plotbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        self.err_plot = ErrorPlotPanel(plotbox)

    def _refresh_video_list(self):
        vids = list_videos(self.videos_dir)
        if not vids:
            self.video_combo["values"] = ["(no videos found)"]
            self.video_combo.current(0)
            self.run_btn["state"] = tk.DISABLED
            self.status_var.set(f"No videos found in: {self.videos_dir}")
            return
        self.video_paths = vids
        self.video_combo["values"] = [p.name for p in vids]
        self.video_combo.current(0)
        self.video_var.set(vids[0].name)

    # ---------- Actions ----------
    def on_run_eval(self):
        if not hasattr(self, "video_paths") or not self.video_paths:
            return

        sel = self.video_var.get()
        video_path = next((p for p in self.video_paths if p.name == sel), None)
        if video_path is None:
            messagebox.showerror("Error", "Selected video not found.")
            return

        self.context_len = int(self.ctx_var.get())
        self.pred_len = int(self.pred_var.get())
        K = int(self.k_var.get())
        K = max(1, min(30, K))

        self.set_loading(f"Running evaluation… (K={K} rollouts)")
        self.export_btn["state"] = tk.DISABLED

        th = threading.Thread(target=self._eval_thread, args=(video_path, K), daemon=True)
        th.start()

    def on_play(self):
        if self.eval_window is None:
            return
        self.playing = True
        self._schedule_tick()

    def on_pause(self):
        self.playing = False
        if self._job is not None:
            try:
                self.root.after_cancel(self._job)
            except Exception:
                pass
            self._job = None

    def on_restart(self):
        if self.eval_window is None:
            return
        self.frame_idx = 0
        self._render_frame(0)

    def on_scrub(self, value):
        if self._updating_scrub or self.eval_window is None:
            return

        Tc = self.eval_window.context_xyz.shape[0]
        Tp = self.eval_window.future_gt_xyz.shape[0]
        total = Tc + Tp

        idx = int(float(value) * (total - 1))
        idx = max(0, min(total - 1, idx))

        self.frame_idx = idx
        self._render_frame(idx)

    def on_export(self):
        if self.eval_window is None or self.mpjpe_samples_matrix is None:
            return

        # Choose directory
        out_dir = filedialog.askdirectory(title="Choose folder to save paper figures")
        if not out_dir:
            return
        out_dir = Path(out_dir)

        # Save: side-by-side frame at current idx, plus MPJPE curve plot
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = f"{self.eval_window.video_path.stem}_ctx{self.context_len}_pred{self.pred_len}_K{self.mpjpe_samples_matrix.shape[0]}_{ts}"

        # 1) Save the two panel figures as a single paper figure (combined)
        fig = plt.Figure(figsize=(10.8, 5.2), dpi=140)
        ax1 = fig.add_subplot(121); ax2 = fig.add_subplot(122)
        for ax in (ax1, ax2):
            ax.set_aspect("equal"); ax.set_axis_off()

        Tc = self.eval_window.context_xyz.shape[0]
        Tp = self.eval_window.future_gt_xyz.shape[0]
        total = Tc + Tp
        idx = max(0, min(total - 1, self.frame_idx))

        ctx_pose, left_pose, right_pose, samples = self._poses_for_idx(idx)

        # bounds from whole window
        all_for_bounds = np.concatenate([
            self.eval_window.context_xyz[:, :, :2],
            self.eval_window.future_gt_xyz[:, :, :2],
            self.eval_window.pred_samples.reshape(-1, 33, 3)[:, :, :2]
        ], axis=0)
        xmin, ymin = np.nanmin(all_for_bounds[..., 0]), np.nanmin(all_for_bounds[..., 1])
        xmax, ymax = np.nanmax(all_for_bounds[..., 0]), np.nanmax(all_for_bounds[..., 1])
        pad = 0.15 * max(xmax - xmin, ymax - ymin, 1e-3)
        for ax in (ax1, ax2):
            ax.set_xlim(xmin - pad, xmax + pad)
            ax.set_ylim(ymax + pad, ymin - pad)

        def draw(ax, ctx, main, main_color, sample_poses=None):
            # context
            for (i, j) in self.edges:
                ax.plot([ctx[i,0], ctx[j,0]], [ctx[i,1], ctx[j,1]], alpha=0.25, lw=2.0, color="#888888")
            ax.scatter(ctx[:,0], ctx[:,1], s=10, alpha=0.25, color="#888888")

            if sample_poses is not None:
                for sp in sample_poses:
                    for (i, j) in self.edges:
                        ax.plot([sp[i,0], sp[j,0]], [sp[i,1], sp[j,1]], alpha=0.12, lw=1.6, color="#FF7043")

            for (i, j) in self.edges:
                ax.plot([main[i,0], main[j,0]], [main[i,1], main[j,1]], alpha=0.95, lw=2.8, color=main_color)
            ax.scatter(main[:,0], main[:,1], s=14, alpha=0.95, color=main_color)

        draw(ax1, ctx_pose[:, :2], left_pose[:, :2], main_color="#4FC3F7", sample_poses=None)
        draw(ax2, ctx_pose[:, :2], right_pose[:, :2], main_color="#FF7043", sample_poses=samples[:, :, :2] if samples is not None else None)

        ax1.set_title("GT future", fontsize=12, fontweight="semibold")
        ax2.set_title("Pred future (stochastic)", fontsize=12, fontweight="semibold")

        fig_path_png = out_dir / f"{base}_skeleton.png"
        fig_path_pdf = out_dir / f"{base}_skeleton.pdf"
        fig.savefig(str(fig_path_png), dpi=300, bbox_inches="tight")
        fig.savefig(str(fig_path_pdf), dpi=300, bbox_inches="tight")

        # 2) Save MPJPE curve plot
        plot_path_png = out_dir / f"{base}_mpjpe.png"
        plot_path_pdf = out_dir / f"{base}_mpjpe.pdf"
        self.err_plot.save(plot_path_png, dpi=300)
        self.err_plot.save(plot_path_pdf, dpi=300)

        messagebox.showinfo(
            "Export complete",
            f"Saved:\n{fig_path_png}\n{fig_path_pdf}\n{plot_path_png}\n{plot_path_pdf}"
        )

    # ---------- Thread work ----------
    def _eval_thread(self, video_path: Path, K: int):
        try:
            # Load GT full sequence
            gt_full = load_gt_full_xyz(video_path)  # (T,33,3)
            T = gt_full.shape[0]
            Tc = self.context_len
            Tp = self.pred_len
            if T < Tc + Tp + 1:
                raise ValueError(f"Sequence too short (T={T}) for context={Tc} and pred={Tp}.")

            # Choose a window near the end (stable), but not the last frames
            # You can change to random or UI-selectable later.
            t0 = T - (Tc + Tp)  # start idx of context
            context = gt_full[t0 : t0 + Tc]
            future_gt = gt_full[t0 + Tc : t0 + Tc + Tp]

            # Stochastic samples: run pipeline K times into subfolders
            python_exe = sys.executable
            samples = []
            seeds = [1000 + i for i in range(K)]
            for i, seed in enumerate(seeds):
                sub = self.out_dir / "eval_samples" / f"{video_path.stem}" / f"seed_{seed}"
                sub.mkdir(parents=True, exist_ok=True)

                self._set_status_threadsafe(f"Running rollout {i+1}/{K} (seed={seed})…")
                run_predict_video(
                    python_exe=python_exe,
                    project_root=self.project_root,
                    config_path=self.config_path,
                    checkpoint_path=self.checkpoint_path,
                    video_path=video_path,
                    out_dir=sub,
                    seed=seed,
                )
                pred_npz = sub / "prediction.npz"
                if not pred_npz.exists():
                    raise FileNotFoundError(f"Expected prediction not found: {pred_npz}")
                pred = load_prediction_npz(pred_npz)[:Tp]  # (Tp,33,3)
                print(f"Prediction shape: {pred.shape}")
                if pred.shape[0] < Tp:
                    raise ValueError(f"Pred too short: got {pred.shape[0]} frames, expected {Tp}.")
                samples.append(pred)

            print("Pred frame std:", pred.std(axis=0).mean())
            print("Temporal std:", pred.std(axis=1).mean())

            pred_samples = np.stack(samples, axis=0)  # (K,Tp,33,3)

            # Build EvalWindow
            ew = EvalWindow(
                video_path=video_path,
                context_xyz=context,
                future_gt_xyz=future_gt,
                pred_samples=pred_samples,
                edges=self.edges,
            )

            # Compute metrics per sample
            mode = self.eval_mode.get().strip().lower()
            packs = []
            mpjpe_mat = []
            for k in range(K):
                pred_k = ew.pred_samples[k]
                gt = ew.future_gt_xyz

                # Evaluate either root-relative or absolute
                if mode == "root":
                    pred_eval = to_root_relative(pred_k, ROOT_JOINT)
                    gt_eval = to_root_relative(gt, ROOT_JOINT)
                else:
                    pred_eval = pred_k
                    gt_eval = gt

                pred_eval = normalize_by_torso(pred_eval)
                gt_eval = normalize_by_torso(gt_eval)

                MM_SCALE = 1000.0

                pred_eval *= MM_SCALE
                gt_eval *= MM_SCALE

                pred_pa = np.zeros_like(pred_eval)

                for t in range(pred_eval.shape[0]):
                    pred_pa[t] = procrustes_align(
                        pred_eval[t],  # (33,3)
                        gt_eval[t],  # (33,3)
                    )

                mp_pf = mpjpe_per_frame(pred_eval, gt_eval)
                summ = horizon_summary(mp_pf)
                vel = mean_velocity_error(pred_eval, gt_eval)
                acc = mean_acceleration_error(pred_eval, gt_eval)
                bd = bone_drift_ratio(pred_eval, ew.edges)

                packs.append(MetricsPack(
                    mpjpe_per_frame=mp_pf,
                    mpjpe_summary=summ,
                    vel_err=vel,
                    acc_err=acc,
                    bone_drift=bd
                ))
                mpjpe_mat.append(mp_pf)

            mpjpe_mat = np.stack(mpjpe_mat, axis=0)  # (K,Tp)

            # Hand to UI
            self.root.after(0, lambda ew=ew, packs=packs, mpjpe_mat=mpjpe_mat: self._on_eval_ready(ew, packs, mpjpe_mat))

        except Exception as ex:
            err = str(ex)
            self.root.after(0, lambda err=err: self._on_eval_error(err))

    def _set_status_threadsafe(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _on_eval_error(self, err: str):
        self.set_ready("Ready.")
        messagebox.showerror("Evaluation failed", err)
        self.status_var.set("Error. See dialog.")

    def _on_eval_ready(self, ew: EvalWindow, packs: List[MetricsPack], mpjpe_mat: np.ndarray):
        self.eval_window = ew
        self.metrics_samples = packs
        self.mpjpe_samples_matrix = mpjpe_mat

        # Use GT future ONLY to define visualization scale
        gt_for_bounds = np.concatenate(
            [ew.context_xyz, ew.future_gt_xyz],
            axis=0
        )

        self.left_panel.set_bounds_from_sequence(gt_for_bounds)
        self.right_panel.set_bounds_from_sequence(gt_for_bounds)

        # Error plot (mean + band)
        self.err_plot.render(mpjpe_mat)

        # Enable controls
        self.play_btn["state"] = tk.NORMAL
        self.pause_btn["state"] = tk.NORMAL
        self.restart_btn["state"] = tk.NORMAL
        self.export_btn["state"] = tk.NORMAL

        self.frame_idx = 0
        Tc = ew.context_xyz.shape[0]
        Tp = ew.future_gt_xyz.shape[0]
        total = Tc + Tp
        self.scrub.configure(from_=0.0, to=1.0)
        self.scrub.set(0.0)

        # Render initial frame and metrics
        self._render_frame(0)
        self._render_metrics()

        self.set_ready(f"Loaded eval: {ew.video_path.name} (context={Tc}, pred={Tp}, K={ew.pred_samples.shape[0]})")

    # ---------- Rendering ----------
    def _schedule_tick(self):
        if not self.playing or self.eval_window is None:
            return
        fps = max(1, int(self.fps_var.get()))
        interval_ms = int(1000 / fps)
        self._job = self.root.after(interval_ms, self._tick)

    def _tick(self):
        if not self.playing or self.eval_window is None:
            return
        ew = self.eval_window
        Tc = ew.context_xyz.shape[0]
        Tp = ew.future_gt_xyz.shape[0]
        total = Tc + Tp

        self.frame_idx += 1
        if self.frame_idx >= total:
            self.frame_idx = total - 1
            self.playing = False
            self.status_var.set("Finished. (Press Restart to replay)")
            return

        self._render_frame(self.frame_idx)
        self._schedule_tick()

    def _poses_for_idx(self, idx: int):
        """
        Both panels start with the SAME 30 GT context frames.
        Then:
          LEFT continues into GT future for next 15
          RIGHT switches into predicted future for next 15 (plus stochastic)
        """
        ew = self.eval_window
        assert ew is not None
        Tc = ew.context_xyz.shape[0]
        Tp = ew.future_gt_xyz.shape[0]

        if idx < Tc:
            ctx_pose = ew.context_xyz[idx]
            left_pose = ew.context_xyz[idx]
            right_pose = ew.context_xyz[idx]
            samples = None
        else:
            j = idx - Tc  # future index
            ctx_pose = ew.context_xyz[-1]  # show last context frame as "reference" in future phase
            left_pose = ew.future_gt_xyz[j]
            # show mean as main + overlays as stochastic
            samples = ew.pred_samples[:, j]  # (K,33,3)
            right_pose = samples.mean(axis=0)  # main (mean) for stability

        return ctx_pose, left_pose, right_pose, samples

    def _render_frame(self, idx: int):
        ew = self.eval_window
        if ew is None:
            return
        Tc = ew.context_xyz.shape[0]
        Tp = ew.future_gt_xyz.shape[0]
        total = Tc + Tp
        idx = max(0, min(total - 1, idx))

        # Update scrub
        if total > 1:
            self._updating_scrub = True
            try:
                if total > 1:
                    self.scrub.set(idx / (total - 1))
            finally:
                self._updating_scrub = False

        ctx_pose, left_pose, right_pose, samples = self._poses_for_idx(idx)

        if idx < Tc:
            # context phase
            self.left_panel.render(
                ctx_pose=ctx_pose, main_pose=left_pose,
                main_color_lines="#4FC3F7", main_color_joints="#4FC3F7",
                samples_pose=None
            )
            self.right_panel.render(
                ctx_pose=ctx_pose, main_pose=right_pose,
                main_color_lines="#4FC3F7", main_color_joints="#4FC3F7",
                samples_pose=None
            )
        else:
            # future phase
            self.left_panel.render(
                ctx_pose=ctx_pose, main_pose=left_pose,
                main_color_lines="#4FC3F7", main_color_joints="#4FC3F7",
                samples_pose=None
            )
            self.right_panel.render(
                ctx_pose=ctx_pose, main_pose=right_pose,
                main_color_lines="#FF7043", main_color_joints="#FF7043",
                samples_pose=samples
            )

        # Update metrics live when in future range
        self._render_metrics(active_future_idx=(idx - Tc) if idx >= Tc else None)

    def _render_metrics(self, active_future_idx: Optional[int] = None):
        ew = self.eval_window
        packs = self.metrics_samples
        mpjpe_mat = self.mpjpe_samples_matrix
        if ew is None or packs is None or mpjpe_mat is None:
            return

        K, Tp = mpjpe_mat.shape
        mean_curve = mpjpe_mat.mean(axis=0)
        med_curve = np.median(mpjpe_mat, axis=0)

        # headline LOSS stats
        loss_mean = float(mean_curve.mean())
        loss_med = float(med_curve.mean())
        loss_best = float(mpjpe_mat.mean(axis=1).min())
        loss_worst = float(mpjpe_mat.mean(axis=1).max())

        # Additional metrics aggregated
        vel_mean = float(np.mean([p.vel_err for p in packs]))
        acc_mean = float(np.mean([p.acc_err for p in packs]))
        bone_mean = float(np.mean([p.bone_drift for p in packs]))

        # Per-horizon snapshots
        def at(h):
            if 1 <= h <= Tp:
                return float(mean_curve[h-1])
            return float("nan")

        lines = []
        lines.append(f"VIDEO: {ew.video_path.name}")
        lines.append(f"EVAL MODE: {'Root-relative (recommended)' if self.eval_mode.get()=='root' else 'Absolute'}")
        lines.append(f"WINDOW: context={ew.context_xyz.shape[0]} frames, future={ew.future_gt_xyz.shape[0]} frames, rollouts K={K}")
        lines.append("")
        lines.append("FINAL SUMMARIZED LOSS (headline):")
        lines.append(f"  LOSS = mean(MPJPE over horizon)   : {loss_mean:.6f}")
        lines.append(f"  Median LOSS over rollouts         : {loss_med:.6f}")
        lines.append(f"  Best rollout LOSS                 : {loss_best:.6f}")
        lines.append(f"  Worst rollout LOSS                : {loss_worst:.6f}")
        lines.append("")
        lines.append("HORIZON ERROR (mean across rollouts):")
        lines.append(f"  MPJPE@1  : {at(1):.6f}")
        lines.append(f"  MPJPE@5  : {at(5):.6f}")
        lines.append(f"  MPJPE@10 : {at(10):.6f}")
        lines.append(f"  MPJPE@15 : {at(15):.6f}")
        lines.append("")
        lines.append("DYNAMICS / PHYSICS-STYLE METRICS (mean across rollouts):")
        lines.append(f"  Velocity error (mean)             : {vel_mean:.6f}")
        lines.append(f"  Acceleration error (mean)         : {acc_mean:.6f}")
        lines.append(f"  Bone-length drift ratio           : {bone_mean:.6f}")
        if active_future_idx is not None and 0 <= active_future_idx < Tp:
            lines.append("")
            lines.append(f"CURRENT FUTURE FRAME (j={active_future_idx+1}/{Tp}):")
            lines.append(f"  MPJPE mean at this frame          : {mean_curve[active_future_idx]:.6f}")
            lines.append(f"  MPJPE median at this frame        : {med_curve[active_future_idx]:.6f}")
            lines.append(f"  MPJPE 10–90% band                 : [{np.percentile(mpjpe_mat[:,active_future_idx],10):.6f}, {np.percentile(mpjpe_mat[:,active_future_idx],90):.6f}]")

        txt = "\n".join(lines)

        self.metrics_text.configure(state=tk.NORMAL)
        self.metrics_text.delete("1.0", tk.END)
        self.metrics_text.insert("1.0", txt)
        self.metrics_text.configure(state=tk.DISABLED)

    # ---------- Status helpers ----------
    def set_loading(self, msg: str):
        self.status_var.set(msg)
        self.run_btn["state"] = tk.DISABLED
        self.play_btn["state"] = tk.DISABLED
        self.pause_btn["state"] = tk.DISABLED
        self.restart_btn["state"] = tk.DISABLED
        self.export_btn["state"] = tk.DISABLED

    def set_ready(self, msg: str):
        self.status_var.set(msg)
        self.run_btn["state"] = tk.NORMAL


def main():
    project_root = Path(__file__).resolve().parent

    videos_dir = project_root / "src" / "data" / "raw_videos"
    config_path = project_root / "configs" / "default.yaml"
    checkpoint_path = project_root / "runs" / "latest" / "best.pt"
    out_dir = project_root / "runs" / "latest" / "predictions"

    root = tk.Tk()
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    app = EvaluationApp(
        root=root,
        project_root=project_root,
        videos_dir=videos_dir,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        out_dir=out_dir,
        context_len=30,
        pred_len=15,
    )

    root.mainloop()


if __name__ == "__main__":
    main()

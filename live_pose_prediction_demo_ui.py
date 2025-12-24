# live_pose_prediction_demo_ui.py
# A polished interactive TkAgg UI demo:
# - Select a video
# - Run pipeline (predict_video)
# - Show 20 GT/context frames on real video
# - Then show ~10 predicted frames with color change
# - Play/Pause/Restart controls

from __future__ import annotations

import sys
import threading
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import cv2

import matplotlib
matplotlib.use("TkAgg")  # per your request

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import tkinter as tk
from tkinter import ttk, messagebox

# Your skeleton abstraction
from src.data.skeleton import MEDIAPIPE_SKELETON

POSE_DATASET_DIR = Path("src/data/pose_dataset/sequences")
ROOT_JOINT = 23  # mid-hip (or average of left/right hip)

# -----------------------------
# Helpers
# -----------------------------
def list_videos(videos_dir: Path) -> List[Path]:
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    vids = [p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    vids.sort(key=lambda p: p.name.lower())
    return vids

def ema_smooth(x: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    for t in range(1, x.shape[0]):
        x[t] = alpha * x[t - 1] + (1.0 - alpha) * x[t]
    return x

def integrate_root_motion(*, context_xyz: np.ndarray, pred_xyz: np.ndarray, lh: int = 23, rh: int = 24) -> np.ndarray:
    ctx = np.asarray(context_xyz, np.float32); pred = np.asarray(pred_xyz, np.float32)
    def root(x): return 0.5 * (x[:, lh] + x[:, rh])  # (T,3) hip-center, not single hip
    gt_root = root(ctx)
    pr_root = root(pred)
    gt_last = gt_root[-1]
    rel = pr_root - pr_root[0:1]          # keep model's root deltas
    new_root = gt_last[None, :] + rel     # anchor at last GT root
    pred_centered = pred - pr_root[:, None, :]
    pred_fixed = pred_centered + new_root[:, None, :]
    # optional: torso-scale match (helps if pred scale differs)
    s_gt = _safe_scale(ctx[-1]); s_pr = _safe_scale(pred_fixed[0])
    if s_gt > 1e-6 and s_pr > 1e-6:
        scale = s_gt / s_pr
        pred_fixed = (pred_fixed - gt_last) * scale + gt_last
    return pred_fixed

def _safe_scale(pose_xyz: np.ndarray) -> float:
    # MediaPipe: 11/12 shoulders, 23/24 hips
    ls, rs, lh, rh = 11, 12, 23, 24
    if pose_xyz.shape != (33, 3):
        return 1.0
    if not np.isfinite(pose_xyz[[ls, rs, lh, rh]]).all():
        return 1.0
    shoulder = 0.5 * (pose_xyz[ls] + pose_xyz[rs])
    hip = 0.5 * (pose_xyz[lh] + pose_xyz[rh])
    s = float(np.linalg.norm(shoulder[:2] - hip[:2]))
    return s if (math.isfinite(s) and s > 1e-6) else 1.0


def compute_torso_length(xyz: np.ndarray) -> float:
    """
    Robust torso scale: avg distance shoulders ↔ hips
    """
    # Mediapipe indices
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    shoulder = 0.5 * (xyz[L_SHOULDER] + xyz[R_SHOULDER])
    hip = 0.5 * (xyz[L_HIP] + xyz[R_HIP])
    return float(np.linalg.norm(shoulder - hip))


def align_and_scale_predictions(
    context_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    root_joint: int = ROOT_JOINT,
) -> np.ndarray:
    """
    Anchors predicted sequence to last GT frame and matches scale.
    """
    # --- Anchor (translation) ---
    gt_root = context_xyz[-1, root_joint]        # (3,)
    pred_root0 = pred_xyz[0, root_joint]         # (3,)
    offset = gt_root - pred_root0
    pred_xyz = pred_xyz + offset[None, None, :]

    # --- Scale (bone-length match) ---
    gt_scale = compute_torso_length(context_xyz[-1])
    pred_scale = compute_torso_length(pred_xyz[0])

    if gt_scale > 1e-6 and pred_scale > 1e-6:
        scale = gt_scale / pred_scale
        pred_xyz = (pred_xyz - gt_root) * scale + gt_root

    return pred_xyz

def anchor_pred_to_gt(pred_pose_xyz: np.ndarray, gt_last_xyz: np.ndarray) -> np.ndarray:
    """
    Align predicted pose frame into the GT camera/image frame:
      - root-center prediction
      - match scale to GT
      - translate onto GT root
    """
    pred = np.asarray(pred_pose_xyz, dtype=np.float32)
    gt = np.asarray(gt_last_xyz, dtype=np.float32)

    pred_root = pred[ROOT_JOINT]
    gt_root = gt[ROOT_JOINT]

    pred_rel = pred - pred_root

    s_gt = _safe_scale(gt)
    s_pr = _safe_scale(pred)
    pred_rel *= (s_gt / (s_pr + 1e-6))

    return pred_rel + gt_root

def read_video_frame_range(video_path, start_frame, end_frame):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for _ in range(end_frame - start_frame):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames, fps

def compute_motion_energy(xyz: np.ndarray) -> np.ndarray:
    """
    xyz: (T, 33, 3)
    returns: (T,) mean joint velocity magnitude per frame
    """
    if xyz.shape[0] < 2:
        return np.zeros(xyz.shape[0], dtype=np.float32)

    vel = np.diff(xyz, axis=0)              # (T-1, 33, 3)
    energy = np.linalg.norm(vel, axis=-1)   # (T-1, 33)
    energy = energy.mean(axis=-1)            # (T-1,)
    return np.concatenate([[0.0], energy])


def select_motion_context(
    xyz: np.ndarray,
    context_len: int,
    min_energy: float = 1e-3,
    fallback_window: int = 60,
):
    """
    Returns:
      context_xyz : (Tc, 33, 3)
      start_idx   : index in original sequence
      end_idx     : exclusive
    """
    T = xyz.shape[0]
    energy = compute_motion_energy(xyz)

    active = np.where(energy > min_energy)[0]

    if len(active) == 0:
        # Fallback: take a window before the tail
        end = T
        start = max(0, T - fallback_window)
    else:
        last_active = active[-1]
        end = last_active + 1
        start = max(0, end - context_len)

    context_xyz = xyz[start:end]
    return context_xyz, start, end

def load_gt_context_poses(video_path: Path, context_len: int) -> np.ndarray:
    gt_npz = POSE_DATASET_DIR / f"{video_path.stem}.npz"
    if not gt_npz.exists():
        raise FileNotFoundError(f"GT pose file not found: {gt_npz}")

    data = np.load(gt_npz, allow_pickle=True)
    if "pose" not in data:
        raise KeyError(f"'pose' not found in {gt_npz}. Keys: {data.files}")

    pose = np.asarray(data["pose"], dtype=np.float32)  # (T, 33, 4)
    if pose.ndim != 3 or pose.shape[1:] != (33, 4):
        raise ValueError(f"Invalid GT pose shape in {gt_npz}: {pose.shape} (expected (T,33,4))")

    xyz = pose[..., :3]  # (T, 33, 3)
    T = xyz.shape[0]
    use_len = min(context_len, T)
    return xyz[T - use_len: T]

def run_predict_video(
    python_exe: str,
    project_root: Path,
    config_path: Path,
    checkpoint_path: Path,
    video_path: Path,
    out_dir: Path,
) -> None:
    """
    Calls your existing pipeline entrypoint:
      python -m scripts.predict_video --config ... --checkpoint ... --video ... --out_dir ...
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
    proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Prediction pipeline failed.\n\n"
            f"Command:\n{' '.join(cmd)}\n\n"
            f"STDOUT:\n{proc.stdout}\n\n"
            f"STDERR:\n{proc.stderr}"
        )


def load_prediction_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (context_xyz, pred_xyz), each shaped (T, 33, 3).
    Tries several common key names.
    """
    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.files)

    # Common variants
    context_keys = ["context_xyz", "context", "x_context", "ctx_xyz", "ctx"]
    pred_keys = ["pred_xyz", "pred", "y_pred", "future_xyz", "yhat_xyz"]

    context = None
    pred = None

    for k in context_keys:
        if k in keys:
            context = data[k]
            if context.ndim == 4 or context.shape[-1] > 3:
                context = context[..., :3]
            break
    for k in pred_keys:
        if k in keys:
            pred = data[k]
            break

    if pred is None:
        raise KeyError(
            f"Could not find prediction in {npz_path}. "
            f"Found keys: {data.files}"
        )

    # Ensure float
    context = np.asarray(context, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)

    # Some pipelines store shapes like (T, J, 3) already; if extra dims exist, error clearly.
    if pred.ndim != 3 or pred.shape[1:] != (33, 3):
        raise ValueError(f"Invalid pred shape: {pred.shape}")

    return context, pred


def read_last_n_frames(video_path: Path, n: int) -> Tuple[List[np.ndarray], float]:
    """
    Reads the last n frames of a video using OpenCV.
    Returns (frames_bgr_list, fps).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and fps > 0 else 30.0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, frame_count - n)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    # If video shorter than n, that's fine
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from: {video_path}")

    # Keep last n frames
    frames = frames[-n:]
    return frames, fps


def coords_to_pixels(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Converts (J,2) XY from either normalized coords [0..1-ish] or pixel coords
    into pixel coords.
    """
    xy = np.asarray(xy, dtype=np.float32)
    maxv = np.nanmax(xy) if np.isfinite(xy).any() else 0.0

    # Heuristic: if values mostly in [0, 2], treat as normalized image coords
    if maxv <= 2.0:
        out = xy.copy()
        out[:, 0] *= float(width)
        out[:, 1] *= float(height)
        return out

    # Already pixel-ish
    return xy


def finite_mask_pose(pose_xyz: np.ndarray) -> np.ndarray:
    """
    Returns mask (J,) True where xyz is finite.
    """
    return np.isfinite(pose_xyz).all(axis=-1)


# -----------------------------
# Demo State
# -----------------------------
@dataclass
class DemoSequence:
    video_path: Path
    context_xyz: np.ndarray  # (Tc,33,3)
    pred_xyz: np.ndarray     # (Tp,33,3)
    context_frames_bgr: List[np.ndarray]  # list of BGR frames length Tc (or less)
    fps: float
    last_frame_bgr: np.ndarray            # BGR frame used as static background for preds


# -----------------------------
# UI App
# -----------------------------
class LiveDemoApp:
    def __init__(
        self,
        root: tk.Tk,
        project_root: Path,
        videos_dir: Path,
        config_path: Path,
        checkpoint_path: Path,
        out_dir: Path,
        context_len: int = 20,
        pred_len: int = 10,
        playback_fps: int = 6,  # slow & smooth
    ):
        self.root = root
        self.project_root = project_root
        self.videos_dir = videos_dir
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.out_dir = out_dir
        self.context_len = int(context_len)
        self.pred_len = int(pred_len)
        self.playback_fps = int(playback_fps)

        self.edges = MEDIAPIPE_SKELETON.edges

        # Playback state
        self.demo: Optional[DemoSequence] = None
        self.is_playing = False
        self.frame_idx = 0  # combined timeline: 0..(Tc+Tp-1)
        self._job: Optional[str] = None

        # UI layout
        self._build_ui()
        self._refresh_video_list()

    def _build_ui(self) -> None:
        self.root.title("World Model Pose Prediction Live Demo")
        self.root.geometry("1100x720")

        # Top bar
        top = ttk.Frame(self.root, padding=12)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Select video:", font=("Segoe UI", 11)).pack(side=tk.LEFT)

        self.video_var = tk.StringVar(value="")
        self.video_combo = ttk.Combobox(top, textvariable=self.video_var, state="readonly", width=55)
        self.video_combo.pack(side=tk.LEFT, padx=(10, 10))

        self.run_btn = ttk.Button(top, text="Run Prediction", command=self.on_run_prediction)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(top, textvariable=self.status_var, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(10, 0))

        # Controls bar
        controls = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        controls.pack(side=tk.TOP, fill=tk.X)

        self.play_btn = ttk.Button(controls, text="▶ Play", command=self.on_play, state=tk.DISABLED)
        self.pause_btn = ttk.Button(controls, text="⏸ Pause", command=self.on_pause, state=tk.DISABLED)
        self.restart_btn = ttk.Button(controls, text="↺ Restart", command=self.on_restart, state=tk.DISABLED)

        self.play_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.pause_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.restart_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(controls, text="Playback FPS:", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(18, 6))
        self.fps_var = tk.IntVar(value=self.playback_fps)
        fps_spin = ttk.Spinbox(controls, from_=1, to=30, textvariable=self.fps_var, width=5, command=self.on_fps_change)
        fps_spin.pack(side=tk.LEFT)

        # Plot area
        plot_frame = ttk.Frame(self.root, padding=12)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(10, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.ax.set_aspect("equal")

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        # Artists (initialized empty)
        self.bg_im = None
        self.lines = []
        for _ in self.edges:
            ln, = self.ax.plot([], [], lw=2.5, alpha=0.95)
            self.lines.append(ln)
        self.joints = self.ax.scatter([], [], s=28)

        self.title_text = self.ax.text(
            0.5, 0.97, "", transform=self.ax.transAxes, ha="center", va="top",
            fontsize=12, fontweight="semibold"
        )

        self.legend_text = self.ax.text(
            0.02, 0.97, "", transform=self.ax.transAxes, ha="left", va="top",
            fontsize=10
        )

        # Style: subtle background
        self.fig.patch.set_facecolor("white")
        self.ax.set_facecolor("white")

    def _refresh_video_list(self) -> None:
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

    def on_fps_change(self) -> None:
        try:
            v = int(self.fps_var.get())
            self.playback_fps = max(1, min(30, v))
        except Exception:
            pass

    def set_loading(self, msg: str) -> None:
        self.status_var.set(msg)
        self.run_btn["state"] = tk.DISABLED
        self.play_btn["state"] = tk.DISABLED
        self.pause_btn["state"] = tk.DISABLED
        self.restart_btn["state"] = tk.DISABLED

    def set_ready(self, msg: str) -> None:
        self.status_var.set(msg)
        self.run_btn["state"] = tk.NORMAL

    def enable_controls(self) -> None:
        self.play_btn["state"] = tk.NORMAL
        self.pause_btn["state"] = tk.NORMAL
        self.restart_btn["state"] = tk.NORMAL

    def on_run_prediction(self) -> None:
        if not hasattr(self, "video_paths") or not self.video_paths:
            return

        sel_name = self.video_var.get()
        video_path = next((p for p in self.video_paths if p.name == sel_name), None)
        if video_path is None:
            messagebox.showerror("Error", "Selected video not found.")
            return

        self.set_loading("Running model… (this may take ~seconds)")
        self._show_loading_screen()

        thread = threading.Thread(target=self._run_pipeline_thread, args=(video_path,), daemon=True)
        thread.start()

    def _show_loading_screen(self) -> None:
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.set_facecolor("white")
        self.ax.text(0.5, 0.5, "Loading…\nRunning prediction pipeline",
                     ha="center", va="center", fontsize=16, fontweight="semibold",
                     transform=self.ax.transAxes)
        self.canvas.draw_idle()

    def _run_pipeline_thread(self, video_path: Path) -> None:
        try:
            # Ensure output dir exists
            self.out_dir.mkdir(parents=True, exist_ok=True)

            # Call pipeline
            python_exe = sys.executable
            run_predict_video(
                python_exe=python_exe,
                project_root=self.project_root,
                config_path=self.config_path,
                checkpoint_path=self.checkpoint_path,
                video_path=video_path,
                out_dir=self.out_dir,
            )

            # Expected output: prediction.npz inside out_dir
            pred_npz = self.out_dir / "prediction.npz"
            if not pred_npz.exists():
                raise FileNotFoundError(f"Expected output not found: {pred_npz}")

            # Load predicted poses
            _, pred_xyz = load_prediction_npz(pred_npz)

            # Load GT context poses from dataset (authoritative source)
            context_xyz = load_gt_context_poses(video_path, self.context_len)
            assert context_xyz.ndim == 3 and context_xyz.shape[1:] == (33, 3), context_xyz.shape

            # Trim prediction length if needed
            pred_xyz = pred_xyz[:self.pred_len]

            # Anchor and scale predicted motion to GT
            pred_xyz = integrate_root_motion(context_xyz=context_xyz, pred_xyz=pred_xyz)
            pred_xyz = ema_smooth(pred_xyz, alpha=0.75)

            # Select context window based on motion energy
            context_xyz, ctx_start, ctx_end = select_motion_context(
                context_xyz,  # full GT pose sequence (T, 33, 3)
                context_len=self.context_len,
                min_energy=1e-3
            )

            Tc = context_xyz.shape[0]
            Tp = min(self.pred_len, pred_xyz.shape[0])
            pred_xyz = pred_xyz[:Tp]

            # Load matching background video frames for the SAME context window
            frames_bgr, fps = read_video_frame_range(
                video_path,
                start_frame=ctx_start,
                end_frame=ctx_end
            )

            # Safety: match lengths if decoding returned fewer frames
            if len(frames_bgr) < Tc:
                Tc2 = len(frames_bgr)
                context_xyz = context_xyz[-Tc2:]
                Tc = Tc2

            last_frame = frames_bgr[-1]

            print("CTX:", context_xyz.shape, "PRED:", pred_xyz.shape)

            demo = DemoSequence(
                video_path=video_path,
                context_xyz=context_xyz,
                pred_xyz=pred_xyz,
                context_frames_bgr=frames_bgr[-Tc:],
                fps=fps,
                last_frame_bgr=last_frame,
            )

            # Hand back to UI thread
            self.root.after(0, lambda: self._on_pipeline_ready(demo))

        except Exception as e:
            print(e)
            self.root.after(0, lambda: self._on_pipeline_error(str(e)))

    def _on_pipeline_error(self, err: str) -> None:
        self.set_ready("Ready.")
        messagebox.showerror("Prediction failed", str(err))
        print(err)
        self._show_loading_screen()
        self.status_var.set("Error. See dialog.")

    def _on_pipeline_ready(self, demo: DemoSequence) -> None:
        self.demo = demo
        self.frame_idx = 0
        self.is_playing = False

        self._init_plot_artists()
        self._render_frame(0)

        self.enable_controls()
        self.set_ready(f"Loaded: {demo.video_path.name} (context={demo.context_xyz.shape[0]}, pred={demo.pred_xyz.shape[0]})")

    def _init_plot_artists(self) -> None:
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.set_aspect("equal")
        self.ax.set_facecolor("black")  # looks nicer behind the video

        # Create background image artist
        # We'll display BGR frames converted to RGB
        demo = self.demo
        assert demo is not None
        h, w = demo.context_frames_bgr[0].shape[:2]

        # Display placeholder background
        rgb = cv2.cvtColor(demo.context_frames_bgr[0], cv2.COLOR_BGR2RGB)
        self.bg_im = self.ax.imshow(rgb)

        # Setup fixed bounds in pixel space
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)  # invert Y to match image coords

        # Recreate artists on this axes
        self.lines = []
        for _ in self.edges:
            ln, = self.ax.plot([], [], lw=3.0, alpha=0.95)
            self.lines.append(ln)
        self.joints = self.ax.scatter([], [], s=36)

        self.title_text = self.ax.text(
            0.5, 0.97, "", transform=self.ax.transAxes, ha="center", va="top",
            fontsize=13, fontweight="semibold", color="white"
        )
        self.legend_text = self.ax.text(
            0.02, 0.97, "", transform=self.ax.transAxes, ha="left", va="top",
            fontsize=10, color="white"
        )

        self.canvas.draw_idle()

    def on_play(self) -> None:
        if self.demo is None:
            return
        self.is_playing = True
        self._schedule_tick()

    def on_pause(self) -> None:
        self.is_playing = False
        if self._job is not None:
            try:
                self.root.after_cancel(self._job)
            except Exception:
                pass
            self._job = None

    def on_restart(self) -> None:
        if self.demo is None:
            return
        self.frame_idx = 0
        self._render_frame(self.frame_idx)

    def _schedule_tick(self) -> None:
        if not self.is_playing or self.demo is None:
            return

        interval_ms = int(1000 / max(1, self.playback_fps))
        self._job = self.root.after(interval_ms, self._tick)

    def _tick(self) -> None:
        if self.demo is None:
            return
        if not self.is_playing:
            return

        total = self.demo.context_xyz.shape[0] + self.demo.pred_xyz.shape[0]
        self.frame_idx += 1
        if self.frame_idx >= total:
            self.frame_idx = total - 1
            self.is_playing = False
            self.status_var.set("Finished. (Press Restart to replay)")
            return

        self._render_frame(self.frame_idx)
        self._schedule_tick()

    def _render_frame(self, idx: int) -> None:
        demo = self.demo
        if demo is None:
            return

        Tc = demo.context_xyz.shape[0]
        Tp = demo.pred_xyz.shape[0]
        total = Tc + Tp
        idx = max(0, min(total - 1, idx))

        # Determine whether context or predicted
        if idx < Tc:
            phase = "GT (context)"
            pose_xyz = demo.context_xyz[idx]
            bg_bgr = demo.context_frames_bgr[idx] if idx < len(demo.context_frames_bgr) else demo.context_frames_bgr[-1]
            color_lines = "#4FC3F7"  # light blue
            color_joints = "#FFEE58" # soft yellow
            legend = "GT/context"
        else:
            phase = "PREDICTED"
            gt_last = demo.context_xyz[-1]
            pose_xyz = demo.pred_xyz[idx - Tc]
            # Freeze last real frame as background during predictions
            bg_bgr = demo.last_frame_bgr
            color_lines = "#FF7043"  # orange
            color_joints = "#EF5350" # red-ish
            legend = "Predicted"

        # Update background image
        rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
        if self.bg_im is None:
            self.bg_im = self.ax.imshow(rgb)
        else:
            self.bg_im.set_data(rgb)

        h, w = bg_bgr.shape[:2]

        # Convert pose coords to pixels (handle normalized)
        xy = coords_to_pixels(pose_xyz[:, :2], w, h)
        valid = np.isfinite(xy).all(axis=-1)

        # Update skeleton edges (skip invalid)
        for ln, (i, j) in zip(self.lines, self.edges):
            if i >= xy.shape[0] or j >= xy.shape[0] or not (valid[i] and valid[j]):
                ln.set_data([], [])
                continue
            ln.set_data([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]])
            ln.set_color(color_lines)

        # Update joints (only finite points)
        pts = xy[valid]
        if pts.size == 0:
            self.joints.set_offsets(np.empty((0, 2)))
        else:
            self.joints.set_offsets(pts)
        self.joints.set_color(color_joints)

        # Titles
        self.title_text.set_text(
            f"{demo.video_path.name}  •  {phase}  •  frame {idx+1}/{total}"
        )
        self.legend_text.set_text(legend)

        self.canvas.draw_idle()


def main():
    # ---- Defaults (safe) ----
    project_root = Path(__file__).resolve().parent
    # If script lives at project root, good; if not, adjust:
    # project_root = Path("C:/Users/sarim/PycharmProjects/world_model_based_human_pose_prediction")

    videos_dir = project_root / "src" / "data" / "raw_videos"
    config_path = project_root / "configs" / "default.yaml"
    checkpoint_path = project_root / "runs" / "latest" / "best.pt"
    out_dir = project_root / "runs" / "latest" / "predictions"

    # If you stored videos elsewhere, set videos_dir accordingly.

    root = tk.Tk()

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    app = LiveDemoApp(
        root=root,
        project_root=project_root,
        videos_dir=videos_dir,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        out_dir=out_dir,
        context_len=30,
        pred_len=15,
        playback_fps=6,
    )

    root.mainloop()


if __name__ == "__main__":
    main()

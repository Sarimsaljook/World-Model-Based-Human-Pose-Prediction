from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import cv2
import torch

from src.utils.config import load_yaml
from src.data.mediapipe_pose_extractor import MediaPipeSinglePoseExtractor
from src.data.dataset import _preprocess_sequence
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.utils.checkpointing import load_checkpoint


def draw_pose(frame, joints_xy, color=(0, 255, 0)):
    # Simple visual: draw joints as circles
    h, w = frame.shape[:2]
    for x, y in joints_xy:
        if np.isnan(x) or np.isnan(y):
            continue
        cx, cy = int(x * w), int(y * h)
        cv2.circle(frame, (cx, cy), 2, color, -1)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    ap.add_argument("--checkpoint", type=str, default="runs/latest/best.pt")
    ap.add_argument("--video", type=str, default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\raw_videos\downtown_walking_00.mp4")
    ap.add_argument("--out_dir", type=str, default="runs/latest/predictions")
    args = ap.parse_args()

    seed = int(os.environ.get("EVAL_SEED", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg = load_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    TARGET_PRED_LEN = int(cfg["data"]["pred_len"])  # e.g. 45 (what you want now)
    STEP = int(cfg["data"]["pred_len"])  # model was trained for ~10

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    model = PoseWorldModel(WorldModelConfig(
        joint_dim=7,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        belief_dim=int(cfg["model"]["belief_dim"]),
        obs_dim=int(cfg["model"]["obs_dim"]),
    )).to(device)
    load_checkpoint(args.checkpoint, model, optimizer=None)
    model.eval()

    extractor = MediaPipeSinglePoseExtractor(model_complexity=1)
    seq = extractor.extract(args.video, max_frames=0)
    if seq is None:
        raise RuntimeError("No pose extracted from video.")

    feats = _preprocess_sequence(seq.pose)  # (T,33,7)
    T = feats.shape[0]
    in_len = int(cfg["data"]["input_len"])
    pr_len = int(cfg["data"]["pred_len"])
    if T < in_len:
        raise RuntimeError(f"Video too short. Need >= {in_len} frames, got {T}")

    # ---------------------------------
    # Belief-state world model prediction
    # ---------------------------------

    x = feats[T - in_len:T]  # (Tin,33,7)
    x_t = torch.from_numpy(x).float().unsqueeze(0).to(device)

    with torch.no_grad():
        pred_mu, pred_logstd, kl = model(
            x_t,
            pred_len=pr_len,
            y=None,
            teacher_forcing_ratio=0.0,
            sample_latent=True,  # deterministic for UI
        )
        pred_xyz = pred_mu[0].cpu().numpy()  # (pr_len,33,3)

    # Save predictions
    np.savez_compressed(out_dir / "prediction.npz", pred_xyz=pred_xyz)

    # Optional overlay render: draw original last frame joints + predicted joints (rough)
    cap = cv2.VideoCapture(args.video)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    last_frame = frames[-1].copy()
    # draw original MP joints (x,y from raw pose)
    last_raw = seq.pose[-1, :, :2]
    draw_pose(last_frame, last_raw, color=(0, 255, 0))

    # Pred xyz are canonical space; we can’t directly map to image without inversion.
    # For demo, we just save the npz; visualization of canonical space is done in eval plots later.

    cv2.imwrite(str(out_dir / "last_frame_with_detected_joints.jpg"), last_frame)
    print(f"Saved: {out_dir/'prediction.npz'}")
    print(f"Saved: {out_dir/'last_frame_with_detected_joints.jpg'}")


if __name__ == "__main__":
    main()

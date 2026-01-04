from __future__ import annotations
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from src.utils.config import load_yaml
from src.data.smplx_dataset import SMPLXWindowDataset, WindowSpec
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.models.losses import SMPLXWorldModelLoss, SMPLXLossConfig
from src.data.skeleton import MEDIAPIPE_SKELETON


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\configs\default.yaml")
    ap.add_argument("--ckpt", type=str, default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\runs\latest\smplx_best.pt")
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Dataset (VAL split)
    # -----------------------------
    spec = WindowSpec(
        input_len=cfg["data"]["input_len"],
        pred_len=cfg["data"]["pred_len"],
        stride=cfg["data"]["stride"],
    )

    ds = SMPLXWindowDataset(
        cfg["data"]["dataset_dir"],
        split="val",
        spec=spec,
        add_deltas=cfg["data"].get("add_deltas", True),
    )

    sample = ds[args.index]
    x = sample["x"][None].to(device)  # (1,30,D)
    y = sample["y"][None].to(device)  # (1,15,D)

    gt_params = y[..., :cfg["model"]["pred_param_dim"]]

    # -----------------------------
    # Model
    # -----------------------------
    param_dim = cfg["model"]["pred_param_dim"]
    if cfg["data"].get("add_deltas", True):
        param_dim *= 2

    model = PoseWorldModel(WorldModelConfig(
        hidden_dim=cfg["model"]["hidden_dim"],
        latent_dim=cfg["model"]["latent_dim"],
        belief_dim=cfg["model"]["belief_dim"],
        obs_dim=cfg["model"]["obs_dim"],
        gcn_layers=cfg["model"]["gcn_layers"],
        dyn_layers=cfg["model"]["dyn_layers"],
        dropout=cfg["model"]["dropout"],
        mode="smplx",
        param_dim=param_dim,
        pred_param_dim=cfg["model"]["pred_param_dim"],
        joint_dim=7,  # unused in SMPL-X mode
    )).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loss_fn = SMPLXWorldModelLoss(
        SMPLXLossConfig(
            mpjpe_weight=1.0,
            velocity_weight=0.0,
            accel_weight=0.0,
            nll_weight=0.0,
            kl_weight=0.0,
            anti_freeze_weight=0.0,
        ),
        smplx_model_dir=cfg["smplx"]["model_dir"],
        device=device,
    )

    # -----------------------------
    # Rollout
    # -----------------------------
    with torch.no_grad():
        pred_mu, _, _ = model(
            x,
            pred_len=spec.pred_len,
            y=None,
            teacher_forcing_ratio=0.0,
            sample_latent=False,
        )

        gt_joints = loss_fn.decoder(gt_params)[0].cpu().numpy()
        pred_joints = loss_fn.decoder(pred_mu)[0].cpu().numpy()

    bones = MEDIAPIPE_SKELETON.bone_pairs()

    # -----------------------------
    # Visualization
    # -----------------------------
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    def draw_skeleton(j, color):
        for a, b in bones:
            ax.plot(
                [j[a, 0], j[b, 0]],
                [j[a, 1], j[b, 1]],
                [j[a, 2], j[b, 2]],
                color=color,
                linewidth=2,
            )

    def update(t):
        ax.cla()
        ax.set_title(f"Future frame {t+1}")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.view_init(elev=20, azim=60)

        draw_skeleton(gt_joints[t], "blue")
        draw_skeleton(pred_joints[t], "red")

    ani = FuncAnimation(fig, update, frames=spec.pred_len, interval=500)
    plt.show()


if __name__ == "__main__":
    main()

# scripts/train.py
from __future__ import annotations
import argparse
from pathlib import Path
import time
import math

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src.utils.config import load_yaml, ensure_dir
from src.utils.seed import seed_everything
from src.utils.logging import JsonlLogger
from src.utils.checkpointing import save_checkpoint

from src.data.dataset import PoseWindowDataset, WindowSpec
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.models.losses import WorldModelLoss, LossConfig


def linear_ramp(step: int, start: int, end: int, v0: float, v1: float) -> float:
    if step <= start:
        return v0
    if step >= end:
        return v1
    a = (step - start) / max(1, (end - start))
    return v0 + a * (v1 - v0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\configs\default.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg["seed"]))

    save_dir = ensure_dir(cfg["train"]["save_dir"])
    logger = JsonlLogger(save_dir / "train_log.jsonl")

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    spec = WindowSpec(
        input_len=int(cfg["data"]["input_len"]),
        pred_len=int(cfg["data"]["pred_len"]),
        stride=int(cfg["data"]["stride"]),
    )

    train_ds = PoseWindowDataset(cfg["data"]["dataset_dir"], "train", spec)
    val_ds = PoseWindowDataset(cfg["data"]["dataset_dir"], "val", spec)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
        drop_last=False,
    )

    model = PoseWorldModel(WorldModelConfig(
        joint_dim=7,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        belief_dim=int(cfg["model"].get("belief_dim", 256)),
        obs_dim=int(cfg["model"].get("obs_dim", 256)),
    )).to(device)

    loss_fn = WorldModelLoss(LossConfig(
        mpjpe_weight=float(cfg["loss"]["mpjpe_weight"]),
        velocity_weight=float(cfg["loss"]["velocity_weight"]),
        bone_weight=float(cfg["loss"]["bone_weight"]),
        smooth_weight=float(cfg["loss"]["smooth_weight"]),
        nll_weight=float(cfg["loss"].get("nll_weight", 1.0)),
        kl_weight=float(cfg["loss"].get("kl_weight", 1e-3)),
        free_bits=float(cfg["loss"].get("free_bits", 0.0)),
    ))

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    best_val = float("inf")
    step = 0

    # Schedules
    ss_start = int(cfg["train"].get("ss_start_step", 500))
    ss_end = int(cfg["train"].get("ss_end_step", 8000))
    ss_final = float(cfg["train"].get("ss_final_ratio", 0.25))  # use GT 25% during rollout

    kl_start = int(cfg["train"].get("kl_start_step", 0))
    kl_end = int(cfg["train"].get("kl_end_step", 6000))
    kl_max = float(cfg["loss"].get("kl_weight", 1e-3))

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        t0 = time.time()

        for batch in train_loader:
            step += 1
            x = batch["x"].to(device)  # (B,Tin,33,7)
            y = batch["y"].to(device)  # (B,Tp,33,7)
            gt_xyz = y[..., :3]

            # scheduled sampling ratio (how often we use GT during rollout updates)
            teacher_forcing_ratio = linear_ramp(step, ss_start, ss_end, v0=1.0, v1=ss_final)

            # KL warmup
            cur_kl_weight = linear_ramp(step, kl_start, kl_end, v0=0.0, v1=kl_max)
            loss_fn.cfg = LossConfig(
                mpjpe_weight=loss_fn.cfg.mpjpe_weight,
                velocity_weight=loss_fn.cfg.velocity_weight,
                bone_weight=loss_fn.cfg.bone_weight,
                smooth_weight=loss_fn.cfg.smooth_weight,
                nll_weight=loss_fn.cfg.nll_weight,
                kl_weight=cur_kl_weight,
                free_bits=loss_fn.cfg.free_bits,
            )

            optim.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                pred_mu, pred_logstd, kl = model(
                    x, pred_len=spec.pred_len, y=y,
                    teacher_forcing_ratio=teacher_forcing_ratio,
                    sample_latent=True,
                )
                loss = loss_fn(pred_mu, pred_logstd, gt_xyz, kl)

            scaler.scale(loss).backward()

            grad_clip = float(cfg["train"]["grad_clip"])
            if grad_clip > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optim)
            scaler.update()

            if step % int(cfg["train"]["log_every"]) == 0:
                logger.log({
                    "split": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": float(loss.detach().cpu().item()),
                    "teacher_forcing_ratio": float(teacher_forcing_ratio),
                    "kl_weight": float(cur_kl_weight),
                    "kl": float(kl.detach().cpu().item()),
                })

        # Validation (deterministic: no sampling)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                gt_xyz = y[..., :3]
                pred_mu, pred_logstd, kl = model(
                    x, pred_len=spec.pred_len, y=None,
                    teacher_forcing_ratio=0.0,
                    sample_latent=False,
                )
                vloss = loss_fn(pred_mu, pred_logstd, gt_xyz, kl)
                val_losses.append(float(vloss.detach().cpu().item()))

        mean_val = sum(val_losses) / max(1, len(val_losses))
        logger.log({
            "split": "val",
            "epoch": epoch,
            "loss": mean_val,
            "epoch_time_sec": time.time() - t0,
        })
        print(f"[epoch {epoch}] val_loss={mean_val:.6f} best={best_val:.6f}")

        save_checkpoint(save_dir / "last.pt", model, optim, epoch, best_val)
        if mean_val < best_val:
            best_val = mean_val
            save_checkpoint(save_dir / "best.pt", model, optim, epoch, best_val)

    print(f"Done. Best val loss: {best_val:.6f}")
    print(f"Checkpoints in: {save_dir}")


if __name__ == "__main__":
    main()

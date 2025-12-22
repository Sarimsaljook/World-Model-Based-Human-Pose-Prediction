from __future__ import annotations
import argparse
from pathlib import Path
import time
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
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
        joint_dim=7,  # dataset outputs 7 features per joint
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
    )).to(device)

    loss_fn = WorldModelLoss(LossConfig(
        mpjpe_weight=float(cfg["loss"]["mpjpe_weight"]),
        velocity_weight=float(cfg["loss"]["velocity_weight"]),
        bone_weight=float(cfg["loss"]["bone_weight"]),
        smooth_weight=float(cfg["loss"]["smooth_weight"]),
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

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        t0 = time.time()
        for batch in train_loader:
            step += 1
            x = batch["x"].to(device)  # (B,20,33,7)
            y = batch["y"].to(device)  # (B,10,33,7)
            gt_xyz = y[..., :3]        # (B,10,33,3)

            optim.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                pred_xyz = model(x, pred_len=spec.pred_len)
                loss = loss_fn(pred_xyz, gt_xyz)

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
                })

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                gt_xyz = y[..., :3]
                pred_xyz = model(x, pred_len=spec.pred_len)
                vloss = loss_fn(pred_xyz, gt_xyz)
                val_losses.append(float(vloss.detach().cpu().item()))

        mean_val = sum(val_losses) / max(1, len(val_losses))
        logger.log({
            "split": "val",
            "epoch": epoch,
            "loss": mean_val,
            "epoch_time_sec": time.time() - t0,
        })
        print(f"[epoch {epoch}] val_loss={mean_val:.6f} best={best_val:.6f}")

        # Save checkpoints
        save_checkpoint(save_dir / "last.pt", model, optim, epoch, best_val)
        if mean_val < best_val:
            best_val = mean_val
            save_checkpoint(save_dir / "best.pt", model, optim, epoch, best_val)

    print(f"Done. Best val loss: {best_val:.6f}")
    print(f"Checkpoints in: {save_dir}")


if __name__ == "__main__":
    main()

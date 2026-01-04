# scripts/train.py
from __future__ import annotations
import argparse
import time
import os

from datetime import datetime
from torch.utils.tensorboard import SummaryWriter


import torch
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from src.utils.config import load_yaml, ensure_dir
from src.utils.seed import seed_everything
from src.utils.logging import JsonlLogger
from src.utils.checkpointing import save_checkpoint

from src.data.smplx_dataset import SMPLXWindowDataset, WindowSpec
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.models.losses import SMPLXWorldModelLoss, SMPLXLossConfig

from src.utils.tb_viz import plot_skeleton_pair
from src.data.skeleton import MEDIAPIPE_SKELETON


def linear_ramp(step: int, start: int, end: int, v0: float, v1: float) -> float:
    if step <= start:
        return v0
    if step >= end:
        return v1
    a = (step - start) / max(1, (end - start))
    return v0 + a * (v1 - v0)

def grad_global_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        total += float(g.pow(2).sum().item())
    return (total ** 0.5)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\configs\default.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg["seed"]))

    save_dir = ensure_dir(cfg["train"]["save_dir"])
    logger = JsonlLogger(save_dir / "smplx_train_log.jsonl")

    viz_every = int(cfg["train"].get("viz_every", 1000))

    # TensorBoard
    runs_root = cfg["train"].get("tb_dir",
                                 r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\runs")
    run_name = cfg["train"].get("run_name", datetime.now().strftime("%Y%m%d_%H%M%S"))
    tb_dir = os.path.join(runs_root, run_name)
    writer = SummaryWriter(log_dir=tb_dir)
    print(f"[tensorboard] logdir: {tb_dir}")

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    spec = WindowSpec(
        input_len=int(cfg["data"]["input_len"]),
        pred_len=int(cfg["data"]["pred_len"]),
        stride=int(cfg["data"]["stride"]),
    )

    train_ds = SMPLXWindowDataset(cfg["data"]["dataset_dir"], "train", spec, add_deltas=bool(cfg["data"].get("add_deltas", True)))
    val_ds   = SMPLXWindowDataset(cfg["data"]["dataset_dir"], "val",   spec, add_deltas=bool(cfg["data"].get("add_deltas", True)))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=False,
        drop_last=False,
    )

    pred_param_dim = int(cfg["model"].get("pred_param_dim", 179))
    add_deltas = bool(cfg["data"].get("add_deltas", True))
    param_dim = pred_param_dim * (2 if add_deltas else 1)

    model = PoseWorldModel(WorldModelConfig(
        joint_dim=7,  # unused in smplx mode, but kept for compatibility
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        belief_dim=int(cfg["model"].get("belief_dim", 256)),
        obs_dim=int(cfg["model"].get("obs_dim", 256)),
        mode="smplx",
        param_dim=param_dim,
        pred_param_dim=pred_param_dim,
    )).to(device)

    smplx_model_dir = str(cfg["smplx"]["model_dir"])
    loss_cfg = SMPLXLossConfig(
        mpjpe_weight=float(cfg["loss"]["mpjpe_weight"]),
        velocity_weight=float(cfg["loss"]["velocity_weight"]),
        accel_weight=float(cfg["loss"].get("accel_weight", 0.2)),
        nll_weight=float(cfg["loss"].get("nll_weight", 1.0)),
        anti_freeze_weight=float(cfg["loss"].get("anti_freeze_weight", 0.1)),
        kl_weight=float(cfg["loss"].get("kl_weight", 1e-3)),
        free_bits=float(cfg["loss"].get("free_bits", 0.0)),
    )
    loss_fn = SMPLXWorldModelLoss(loss_cfg, smplx_model_dir=smplx_model_dir, device=device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = GradScaler('cuda', enabled=use_amp)

    best_val = float("inf")
    step = 0

    ss_start = int(cfg["train"].get("ss_start_step", 500))
    ss_end   = int(cfg["train"].get("ss_end_step", 12000))
    ss_final = float(cfg["train"].get("ss_final_ratio", 0.25))

    kl_start = int(cfg["train"].get("kl_start_step", 0))
    kl_end   = int(cfg["train"].get("kl_end_step", 8000))
    kl_max   = float(cfg["loss"].get("kl_weight", 1e-3))

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        t0 = time.time()

        for batch in train_loader:
            step += 1
            x = batch["x"].to(device)  # (B,Tin,Din)
            y = batch["y"].to(device)  # (B,Tp,Din)

            # Targets are future params only (first 85 dims)
            gt_params = y[..., :pred_param_dim]

            teacher_forcing_ratio = linear_ramp(step, ss_start, ss_end, v0=1.0, v1=ss_final)
            cur_kl_weight = linear_ramp(step, kl_start, kl_end, v0=0.0, v1=kl_max)

            # update KL weight dynamically
            loss_fn.cfg = SMPLXLossConfig(
                mpjpe_weight=loss_fn.cfg.mpjpe_weight,
                velocity_weight=loss_fn.cfg.velocity_weight,
                accel_weight=loss_fn.cfg.accel_weight,
                nll_weight=loss_fn.cfg.nll_weight,
                anti_freeze_weight=loss_fn.cfg.anti_freeze_weight,
                kl_weight=cur_kl_weight,
                free_bits=loss_fn.cfg.free_bits,
            )

            optim.zero_grad(set_to_none=True)

            with autocast('cuda', enabled=use_amp):
                pred_mu, pred_logstd, kl = model(
                    x, pred_len=spec.pred_len, y=y,
                    teacher_forcing_ratio=teacher_forcing_ratio,
                    sample_latent=True,
                )
                # pred_mu is (B,Tp,85) in smplx mode
                loss, metrics = loss_fn(pred_mu, pred_logstd, gt_params, kl)

            if step % viz_every == 0:
                with torch.no_grad():
                    # first batch element, first timestep
                    with torch.amp.autocast('cuda', enabled=False):
                        gt_j = loss_fn.decoder(gt_params[:1].float()).detach()[0, 0]
                        pred_j = loss_fn.decoder(pred_mu[:1].float()).detach()[0, 0]

                    fig = plot_skeleton_pair(
                        gt_j.cpu(),
                        pred_j.cpu(),
                        MEDIAPIPE_SKELETON.bone_pairs(),
                        title=f"GT (blue) vs Pred (red) — step {step}",
                    )

                    writer.add_figure("skeleton/gt_vs_pred", fig, step)
                    import matplotlib.pyplot as plt
                    plt.close(fig)

            scaler.scale(loss).backward()

            grad_clip = float(cfg["train"]["grad_clip"])
            if grad_clip > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optim)
            scaler.update()

            hist_every = int(cfg["train"].get("tb_hist_every", 1000))
            if step % hist_every == 0:
                # weights
                for name, p in model.named_parameters():
                    w = p.detach()
                    if w.numel() > 0:
                        writer.add_histogram(f"weights/{name}", w.cpu(), step)

                    if p.grad is not None:
                        g = p.grad.detach()
                        if g.numel() > 0 and torch.isfinite(g).any():
                            writer.add_histogram(f"grads/{name}", g.cpu(), step)

            if step % int(cfg["train"]["log_every"]) == 0:
                train_loss = float(loss.detach().cpu().item())
                kl_val = float(kl.detach().cpu().item())

                # JSONL
                logger.log({
                    "split": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": train_loss,
                    "teacher_forcing_ratio": float(teacher_forcing_ratio),
                    "kl_weight": float(cur_kl_weight),
                    "kl": kl_val,
                })

                # TensorBoard scalars
                writer.add_scalar("train/loss", train_loss, step)
                writer.add_scalar("train/kl", kl_val, step)
                writer.add_scalar("train/teacher_forcing_ratio", float(teacher_forcing_ratio), step)
                writer.add_scalar("train/kl_weight", float(cur_kl_weight), step)

                for k, v in metrics.items():
                    writer.add_scalar(f"train/{k}", float(v.item()), step)

                writer.add_scalar("train/pred_mu_mean", float(pred_mu.detach().mean().cpu().item()), step)
                writer.add_scalar("train/pred_mu_std", float(pred_mu.detach().std().cpu().item()), step)
                writer.add_scalar("train/pred_logstd_mean", float(pred_logstd.detach().mean().cpu().item()), step)

                for i, param_group in enumerate(optim.param_groups):
                    writer.add_scalar(f"train/lr/group_{i}", param_group["lr"], step)

                gn = grad_global_norm(model)
                writer.add_scalar("train/grad_norm", gn, step)

        # Validation (deterministic)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                gt_params = y[..., :pred_param_dim]
                pred_mu, pred_logstd, kl = model(
                    x, pred_len=spec.pred_len, y=None,
                    teacher_forcing_ratio=0.0,
                    sample_latent=False,
                )
                vloss, _ = loss_fn(pred_mu, pred_logstd, gt_params, kl)
                val_losses.append(float(vloss.detach().cpu().item()))

        mean_val = sum(val_losses) / max(1, len(val_losses))
        writer.add_scalar("val/loss", mean_val, step)  # step-based so it aligns with training
        writer.add_scalar("val/epoch", epoch, step)
        logger.log({
            "split": "val",
            "epoch": epoch,
            "loss": mean_val,
            "epoch_time_sec": time.time() - t0,
        })
        print(f"[epoch {epoch}] val_loss={mean_val:.6f} best={best_val:.6f}")

        save_checkpoint(save_dir / "smplx_last.pt", model, optim, epoch, best_val)
        if mean_val < best_val:
            best_val = mean_val
            save_checkpoint(save_dir / "smplx_best.pt", model, optim, epoch, best_val)

    writer.flush()
    writer.close()

    print(f"Done. Best val loss: {best_val:.6f}")
    print(f"Checkpoints in: {save_dir}")


if __name__ == "__main__":
    main()

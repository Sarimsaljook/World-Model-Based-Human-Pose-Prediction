from __future__ import annotations
import argparse
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_yaml
from src.data.dataset import PoseWindowDataset, WindowSpec
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.models.losses import mpjpe, velocity_loss, bone_length_loss, smooth_accel_loss
from src.utils.checkpointing import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    spec = WindowSpec(
        input_len=int(cfg["data"]["input_len"]),
        pred_len=int(cfg["data"]["pred_len"]),
        stride=int(cfg["data"]["stride"]),
    )

    val_ds = PoseWindowDataset(cfg["data"]["dataset_dir"], "val", spec)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    model = PoseWorldModel(WorldModelConfig(
        joint_dim=7,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
    )).to(device)

    load_checkpoint(args.checkpoint, model, optimizer=None)
    model.eval()

    mp, vel, bone, acc = [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            gt = y[..., :3]
            pred = model(x, pred_len=spec.pred_len)
            mp.append(float(mpjpe(pred, gt).cpu().item()))
            vel.append(float(velocity_loss(pred, gt).cpu().item()))
            bone.append(float(bone_length_loss(pred).cpu().item()))
            acc.append(float(smooth_accel_loss(pred).cpu().item()))

    def mean(xs): return sum(xs) / max(1, len(xs))

    print("Evaluation (val):")
    print(f"  MPJPE:      {mean(mp):.6f}")
    print(f"  Vel error:  {mean(vel):.6f}")
    print(f"  Bone var:   {mean(bone):.6f}")
    print(f"  Accel:      {mean(acc):.6f}")


if __name__ == "__main__":
    main()

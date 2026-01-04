from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import smplx
from sympy import false

from src.utils.config import load_yaml
from src.models.world_model import PoseWorldModel, WorldModelConfig
from src.utils.checkpointing import load_checkpoint

def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues: aa shape (3,), returns (3,3)."""
    theta = float(np.linalg.norm(aa))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    k = (aa / theta).astype(np.float32)
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]], dtype=np.float32)
    R = np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
    return R

def parse_global_orient_and_trans(params179: np.ndarray):
    """
    Adjust indices if your 179 layout differs.
    Common: [global_orient(3), body_pose(63), hands/face..., transl(3) at the end]
    """
    aa = params179[:3].astype(np.float32)          # global_orient
    trans = params179[-3:].astype(np.float32)      # transl
    return aa, trans



def _infer_pred_dim_from_ckpt(ckpt_path: Path) -> int:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    w = state.get("dec_mu.net.6.weight", None)
    if w is None:
        raise RuntimeError("Could not find dec_mu.net.6.weight in checkpoint to infer pred dim.")
    return int(w.shape[0])


def _load_any_npz(seq_dir: Path, npz_path: Path | None = None) -> tuple[Path, dict]:
    if npz_path is None:
        files = sorted(seq_dir.glob("*.npz"))
        if not files:
            raise RuntimeError(f"No .npz files found in: {seq_dir}")
        npz_path = files[0]
    data = dict(np.load(str(npz_path), allow_pickle=True))
    return npz_path, data


def _split_params(vec: np.ndarray):
    """
    Supports a few layouts.

    Common for SMPL-X:
      D=179 -> pose165 + transl3 + betas10 + (optional extra 1)
      D=178 -> pose165 + transl3 + betas10
      D=168 -> pose165 + transl3
      D=165 -> pose165
      D=85  -> pose72 + transl3 + betas10 (SMPL pose mapped into SMPL-X body)
    """
    D = int(vec.shape[-1])

    out = {
        "global_orient": None,
        "body_pose": None,
        "jaw_pose": None,
        "leye_pose": None,
        "reye_pose": None,
        "left_hand_pose": None,
        "right_hand_pose": None,
        "transl": None,
        "betas": None,
        "D": D,
    }

    if D in (179, 178):
        pose165 = vec[..., :165]
        transl = vec[..., 165:168]
        betas = vec[..., 168:178]  # always 10
        # ignore vec[..., 178:] if present (D==179)

        out["global_orient"] = pose165[..., 0:3]
        out["body_pose"] = pose165[..., 3:66]      # 63
        out["jaw_pose"] = pose165[..., 66:69]      # 3
        out["leye_pose"] = pose165[..., 69:72]     # 3
        out["reye_pose"] = pose165[..., 72:75]     # 3
        out["left_hand_pose"] = pose165[..., 75:120]   # 45
        out["right_hand_pose"] = pose165[..., 120:165] # 45
        out["transl"] = transl
        out["betas"] = betas
        return out

    if D == 168:
        pose165 = vec[..., :165]
        transl = vec[..., 165:168]
        out["global_orient"] = pose165[..., 0:3]
        out["body_pose"] = pose165[..., 3:66]
        out["jaw_pose"] = pose165[..., 66:69]
        out["leye_pose"] = pose165[..., 69:72]
        out["reye_pose"] = pose165[..., 72:75]
        out["left_hand_pose"] = pose165[..., 75:120]
        out["right_hand_pose"] = pose165[..., 120:165]
        out["transl"] = transl
        return out

    if D == 165:
        pose165 = vec[..., :165]
        out["global_orient"] = pose165[..., 0:3]
        out["body_pose"] = pose165[..., 3:66]
        out["jaw_pose"] = pose165[..., 66:69]
        out["leye_pose"] = pose165[..., 69:72]
        out["reye_pose"] = pose165[..., 72:75]
        out["left_hand_pose"] = pose165[..., 75:120]
        out["right_hand_pose"] = pose165[..., 120:165]
        return out

    if D == 85:
        pose72 = vec[..., :72]
        transl = vec[..., 72:75]
        betas = vec[..., 75:85]

        # SMPL pose72 -> SMPL-X inputs (minimal): use only global + body(63)
        out["global_orient"] = pose72[..., 0:3]
        out["body_pose"] = pose72[..., 3:66]  # IMPORTANT: 63, not 69
        out["jaw_pose"] = np.zeros((*pose72.shape[:-1], 3), dtype=np.float32)
        out["leye_pose"] = np.zeros((*pose72.shape[:-1], 3), dtype=np.float32)
        out["reye_pose"] = np.zeros((*pose72.shape[:-1], 3), dtype=np.float32)
        out["left_hand_pose"] = np.zeros((*pose72.shape[:-1], 45), dtype=np.float32)
        out["right_hand_pose"] = np.zeros((*pose72.shape[:-1], 45), dtype=np.float32)
        out["transl"] = transl
        out["betas"] = betas
        return out

    raise RuntimeError(f"Unsupported param dim D={D}. Add a splitter for your layout.")


@torch.no_grad()
def _verts_from_params(
    smplx_model,
    params_frame: np.ndarray,
    betas_fallback: np.ndarray | None,
    device: torch.device,
):
    parts = _split_params(params_frame.astype(np.float32))

    # betas: prefer from params if present, else fallback
    betas = parts["betas"]
    if betas is None:
        if betas_fallback is None:
            betas = np.zeros((10,), dtype=np.float32)
        else:
            betas = betas_fallback.astype(np.float32).reshape(-1)
    else:
        betas = betas.astype(np.float32).reshape(-1)

    betas_t = torch.from_numpy(betas).to(device).unsqueeze(0)

    def t(x, shape_last):
        if x is None:
            return None
        x = x.astype(np.float32).reshape(1, shape_last)
        return torch.from_numpy(x).to(device)

    out = smplx_model(
        betas=betas_t,
        global_orient=t(parts["global_orient"], 3),
        body_pose=t(parts["body_pose"], 63),
        jaw_pose=t(parts["jaw_pose"], 3) if parts["jaw_pose"] is not None else None,
        leye_pose=t(parts["leye_pose"], 3) if parts["leye_pose"] is not None else None,
        reye_pose=t(parts["reye_pose"], 3) if parts["reye_pose"] is not None else None,
        left_hand_pose=t(parts["left_hand_pose"], 45) if parts["left_hand_pose"] is not None else None,
        right_hand_pose=t(parts["right_hand_pose"], 45) if parts["right_hand_pose"] is not None else None,
        transl=t(parts["transl"], 3) if parts["transl"] is not None else None,
    )
    verts = out.vertices[0].detach().cpu().numpy()  # (V,3)
    return verts


def _compute_fixed_limits(verts_list: list[np.ndarray], margin: float = 0.10):
    allv = np.concatenate(verts_list, axis=0)
    mn = allv.min(axis=0)
    mx = allv.max(axis=0)
    span = mx - mn
    mn = mn - margin * span
    mx = mx + margin * span
    return mn, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    ap.add_argument("--checkpoint", type=str, default="runs/latest/smplx_best.pt")
    ap.add_argument("--seq", type=str, default="src/data/smplx_dataset/sequences/downtown_stairs_00_p0.npz", help="Path to a specific .npz")
    ap.add_argument("--seq_dir", type=str, default="src/data/smplx_dataset/sequences")
    ap.add_argument("--input_len", type=int, default=30)
    ap.add_argument("--pred_len", type=int, default=15)
    ap.add_argument("--start", type=int, default=0, help="Start frame index for the context window")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--subsample_verts", type=int, default=10, help="Render every Nth vertex for speed")
    ap.add_argument("--center_root", type=bool, default=True, help="Center each frame by subtracting its mean (keeps subject centered)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ckpt_path = Path(args.checkpoint)
    pred_dim = _infer_pred_dim_from_ckpt(ckpt_path)  # should be 179
    assert pred_dim == 179, f"Expected checkpoint pred_dim=179, got {pred_dim}"

    # Load sequence
    seq_dir = Path(args.seq_dir)
    npz_path = Path(args.seq) if args.seq else None
    chosen_path, data = _load_any_npz(seq_dir, npz_path)
    print("Loaded:", chosen_path)

    # Prefer "params" (T,D). If you stored something else, adjust here.
    params = data.get("params", None)
    if params is None:
        raise RuntimeError("NPZ missing 'params' array.")
    params = np.asarray(params).astype(np.float32)
    T, Din = params.shape
    print(f"Frames: {T}  Din: {Din}")

    # betas fallback
    betas_fallback = data.get("betas", None)
    if betas_fallback is not None:
        betas_fallback = np.asarray(betas_fallback).astype(np.float32).reshape(-1)

    # Context + GT future
    Tin = args.input_len
    Tp = args.pred_len
    s = int(args.start)
    if s + Tin + Tp > T:
        s = max(0, T - (Tin + Tp))
    x_ctx = params[s: s + Tin]  # (Tin, Din)
    y_gt = params[s + Tin: s + Tin + Tp]  # (Tp, Din)

    # ---- IMPORTANT: checkpoint expects 179-dim input frames ----
    x_ctx = x_ctx[:, :pred_dim].astype(np.float32)  # (Tin, 179)
    # For GT rendering we can also slice to 179 if sequence has extra channels
    y_gt = y_gt[:, :pred_dim].astype(np.float32)  # (Tp, 179)

    Din = x_ctx.shape[1]
    print("Sliced Din used for world model:", Din)

    # ---- Build and load the *correct* model: smplx mode ----
    # param_dim must match Din (input feature dim)
    # pred_param_dim must match checkpoint output (=179)
    wm_cfg = WorldModelConfig(
        mode="smplx",
        param_dim=pred_dim,
        pred_param_dim=pred_dim,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        belief_dim=int(cfg["model"]["belief_dim"]),
        obs_dim=int(cfg["model"]["obs_dim"]),
        gcn_layers=int(cfg["model"]["gcn_layers"]),
        dyn_layers=int(cfg["model"]["dyn_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        joint_dim=0
    )
    model = PoseWorldModel(wm_cfg).to(device)
    load_checkpoint(str(ckpt_path), model, optimizer=None)
    model.eval()

    # Run rollout
    x_t = torch.from_numpy(x_ctx).unsqueeze(0).to(device)  # (1,Tin,Din)
    with torch.no_grad():
        pred_mu, pred_logstd, _ = model(
            x_t,
            pred_len=Tp,
            y=None,
            teacher_forcing_ratio=0.0,
            sample_latent=False,  # deterministic demo
        )
    pred = pred_mu[0].detach().cpu().numpy()  # (Tp, pred_dim)

    y_gt_render = y_gt  # already (Tp, 179)

    # ---- SMPL-X model ----
    smplx_dir = Path(cfg["smplx"]["model_dir"])
    smplx_model = smplx.create(
        model_path=str(smplx_dir),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        batch_size=1,
    ).to(device)

    # Precompute vertices for GT and Pred
    gt_verts = []
    pr_verts = []

    pred_abs = []
    cur = x_ctx[-1, :pred_dim].copy()  # start from last context frame (absolute)
    for t in range(Tp):
        cur = cur + pred[t]  # integrate delta
        pred_abs.append(cur.copy())
    pred_abs = np.stack(pred_abs, axis=0)  # (Tp, pred_dim)

    for t in range(Tp):
        gv = _verts_from_params(smplx_model, y_gt_render[t], betas_fallback, device)
        POSE_IDXS = slice(3, 159)  # global+body+hands (NO betas)
        BETAS_IDXS = slice(159, 169)

        def wrap_axis_angle(a):
            # keep angles sane (prevents blowups)
            return (a + np.pi) % (2 * np.pi) - np.pi

        ctx_base = x_ctx[-1, :pred_dim].copy()  # (179,)

        # If your model predicts DELTAS (very likely, based on your pred range)
        pred_params = ctx_base.copy()
        pred_params[POSE_IDXS] = wrap_axis_angle(ctx_base[POSE_IDXS] + pred[t][POSE_IDXS])

        # keep shape fixed
        if betas_fallback is not None and betas_fallback.shape[0] == 10:
            pred_params[BETAS_IDXS] = betas_fallback

        pv = _verts_from_params(smplx_model, pred_params, betas_fallback, device)

        gt_pose = y_gt_render[:, POSE_IDXS]
        ctx_pose = x_ctx[-1, :pred_dim][POSE_IDXS][None, :]

        print("GT future delta magnitude:", np.mean(np.abs(gt_pose - ctx_pose)))
        print("Pred delta magnitude:", np.mean(np.abs(pred[:, POSE_IDXS])))

        # --- Align to first GT frame (stabilizes orientation + keeps subject centered) ---
        if t == 0:
            aa0, tr0 = parse_global_orient_and_trans(y_gt_render[0])
            R0 = axis_angle_to_matrix(aa0)  # world rotation of first GT frame
            R_align = R0.T  # inverse -> bring into canonical view space

            # anchor using GT verts at frame 0 (more robust than transl indices)
            anchor = gv.mean(axis=0, keepdims=True)

        gv = (gv - anchor) @ R_align.T
        pv = (pv - anchor) @ R_align.T

        gv = gv[:, [0, 2, 1]]
        pv = pv[:, [0, 2, 1]]

        # after alignment / centering
        pv[:, 0] += 0.8  # move pred to the +X side
        # (or do gv[:,0] -= args.split to move GT left too)

        gt_verts.append(gv)
        pr_verts.append(pv)

    print("GT betas (from npz):", betas_fallback[:10] if betas_fallback is not None else None)
    print("GT[0] betas slice:", y_gt_render[0, 159:169])
    print("Pred[0] betas slice:", pred[0, 159:169])

    # Fixed axis limits (from GT + Pred combined)
    mn, mx = _compute_fixed_limits(gt_verts + pr_verts, margin=0.15)

    # Matplotlib animation (fast + stable, avoids pyrender viewer crashes)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("SMPL-X Rollout: GT (blue) vs Pred (red)")

    step = max(1, int(args.subsample_verts))

    gt_sc = ax.scatter([], [], [], s=1)
    pr_sc = ax.scatter([], [], [], s=1)

    ax.set_xlim(mn[0], mx[0])
    ax.set_ylim(mn[1], mx[1])
    ax.set_zlim(mn[2], mx[2])
    ax.set_box_aspect((mx - mn))
    ax.view_init(elev=15, azim=-70)  # clean fixed camera

    text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes)

    def update(i):
        ax.cla()
        ax.set_xlim(mn[0], mx[0])
        ax.set_ylim(mn[1], mx[1])
        ax.set_zlim(mn[2], mx[2])
        ax.set_box_aspect((mx - mn))
        ax.view_init(elev=15, azim=-70)

        gv = gt_verts[i][::step]
        pv = pr_verts[i][::step]

        ax.scatter(gv[:, 0], gv[:, 1], gv[:, 2], s=1, c="blue")
        ax.scatter(pv[:, 0], pv[:, 1], pv[:, 2], s=1, c="red")

        ax.set_title("SMPL-X Rollout: GT (blue) vs Pred (red)")
        ax.text2D(0.05, 0.95, f"Future frame {i+1}/{Tp}  (ctx={Tin})", transform=ax.transAxes)

        return []

    ani = FuncAnimation(fig, update, frames=Tp, interval=int(1000 / args.fps), blit=False, repeat=True)
    plt.show()


if __name__ == "__main__":
    main()

# scripts/extract_smplx_sequences.py
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from tqdm import tqdm

from src.data.splits import write_split_files


def _load_pkl(path: Path) -> Dict[str, Any]:
    # 3DPW PKLs are often pickled with py2/latin1 compatibility
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def _as_np(x) -> np.ndarray:
    return np.asarray(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sequence_dir",
        type=str,
        default=r"C:\Users\sarim\Downloads\sequenceFiles\sequenceFiles\pkl_to_mp4",
        help="Path to 3DPW sequenceFiles directory containing .pkl files",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\smplx_dataset",
    )
    ap.add_argument("--min_frames", type=int, default=60)
    ap.add_argument("--max_seqs", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    seq_in = Path(args.sequence_dir)
    out_dir = Path(args.out_dir)
    seq_out = out_dir / "sequences"
    split_out = out_dir / "splits"
    seq_out.mkdir(parents=True, exist_ok=True)
    split_out.mkdir(parents=True, exist_ok=True)

    pkls = sorted(seq_in.rglob("*.pkl"))
    if args.max_seqs > 0:
        pkls = pkls[: args.max_seqs]
    if len(pkls) == 0:
        raise RuntimeError(f"No .pkl files found in {seq_in}")

    saved: List[Path] = []
    skipped = 0

    for pkl_path in tqdm(pkls, desc="Extracting 3DPW SMPL->SMPLX params"):
        data = _load_pkl(pkl_path)

        # Per 3DPW docs, these fields exist (lists per actor)
        # poses: list of (N,72), trans: list of (N,3), betas: list of (10,)
        poses_list = data.get("poses", None)
        trans_list = data.get("trans", None)
        betas_list = data.get("betas", None)
        gender_list = data.get("gender", None)

        if poses_list is None or trans_list is None or betas_list is None:
            skipped += 1
            continue

        # Some sequences have 1 or 2 tracked people
        num_people = len(poses_list)

        for pid in range(num_people):
            poses = _as_np(poses_list[pid]).astype(np.float32)  # (T,72)
            trans = _as_np(trans_list[pid]).astype(np.float32)  # (T,3)
            betas = _as_np(betas_list[pid]).astype(np.float32).reshape(-1)  # (10,)
            gender = None
            if gender_list is not None and pid < len(gender_list):
                gender = gender_list[pid]

            T = poses.shape[0]
            if T < args.min_frames:
                continue

            # Build SMPL-X-compatible parameter vector per frame:
            # We keep SMPL pose(72) as-is, and store transl(3). Betas are per-person constant but we store them too.
            # final per-frame param vector: [pose72, transl3, betas10] => D=85
            betas_rep = np.broadcast_to(betas[None, :], (T, betas.shape[0])).astype(np.float32)
            params = np.concatenate([poses, trans, betas_rep], axis=-1).astype(np.float32)  # (T,85)

            seq_name = f"{pkl_path.stem}_p{pid}"
            out_path = seq_out / f"{seq_name}.npz"
            np.savez_compressed(
                out_path,
                params=params,  # (T,85)
                pose72=poses,   # (T,72)
                trans=trans,    # (T,3)
                betas=betas,    # (10,)
                gender=np.array(gender if gender is not None else "n", dtype=object),
                sequence=np.array(data.get("sequence", pkl_path.stem), dtype=object),
                source_pkl=np.array(str(pkl_path), dtype=object),
            )
            saved.append(out_path)

    if len(saved) == 0:
        raise RuntimeError("No valid sequences saved. Check your 3DPW sequenceFiles path and --min_frames.")

    write_split_files(saved, split_out, val_ratio=args.val_ratio, seed=args.seed)

    meta = {
        "input_sequence_dir": str(seq_in),
        "output_dir": str(out_dir),
        "num_pkls_found": len(pkls),
        "num_sequences_saved": len(saved),
        "num_skipped_pkls": skipped,
        "min_frames": args.min_frames,
        "param_dim": 85,
        "layout": "params = [pose72, transl3, betas10] (SMPL pose mapped into SMPL-X body later)",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

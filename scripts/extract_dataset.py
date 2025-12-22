from __future__ import annotations
import argparse
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np

from src.data.mediapipe_pose_extractor import MediaPipeSinglePoseExtractor
from src.data.splits import write_split_files


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_frames", type=int, default=60)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--max_videos", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    in_dir = Path(r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\raw_videos")
    out_dir = Path(r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\pose_dataset")
    seq_dir = out_dir / "sequences"
    split_dir = out_dir / "splits"
    seq_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    videos = [p for p in sorted(in_dir.rglob("*")) if p.suffix.lower() in VIDEO_EXTS]
    if args.max_videos > 0:
        videos = videos[:args.max_videos]
    if len(videos) == 0:
        raise RuntimeError(f"No videos found in {in_dir}")

    extractor = MediaPipeSinglePoseExtractor(model_complexity=1)

    saved = []
    skipped = 0
    for vp in tqdm(videos, desc="Extracting poses"):
        seq = extractor.extract(vp, max_frames=args.max_frames)
        if seq is None or seq.pose.shape[0] < args.min_frames:
            skipped += 1
            continue

        out_path = seq_dir / f"{seq.video_name}.npz"
        np.savez_compressed(
            out_path,
            pose=seq.pose,
            fps=np.array(seq.fps, dtype=np.float32),
            frame_count=np.array(seq.frame_count, dtype=np.int32),
            video_name=np.array(seq.video_name),
        )
        saved.append(out_path)

    if len(saved) == 0:
        raise RuntimeError("No valid sequences extracted (try lowering --min_frames).")

    write_split_files(saved, split_dir, val_ratio=args.val_ratio, seed=args.seed)

    meta = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "num_videos_found": len(videos),
        "num_sequences_saved": len(saved),
        "num_skipped": skipped,
        "min_frames": args.min_frames,
        "max_frames": args.max_frames,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

import pickle
from pathlib import Path
import imageio
import numpy as np
from tqdm import tqdm
from PIL import Image

PKL_DIR = Path(r"C:\Users\sarim\Downloads\sequenceFiles\sequenceFiles\pkl_to_mp4")
IMAGE_ROOT = Path(r"C:\Users\sarim\Downloads\imageFiles\pkl_to_mp4_images")
OUT_DIR = Path(r"C:\Users\sarim\PycharmProjects\world_model_based_human_pose_prediction\src\data\raw_videos")

FPS = 30
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_pkl(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_frame(img_path: Path):
    img = Image.open(img_path).convert("RGB")
    return np.array(img)


for pkl_path in tqdm(sorted(PKL_DIR.glob("*.pkl")), desc="Converting 3DPW"):
    data = load_pkl(pkl_path)
    seq_name = pkl_path.stem

    # -------- CASE 1: embedded frames (rare) --------
    if "img_frames" in data:
        frames = data["img_frames"]
        frames = np.asarray(frames, dtype=np.uint8)

    # -------- CASE 2: image file references (most common) --------
    elif "image_names" in data or "img_frame_ids" in data:
        img_dir = IMAGE_ROOT / seq_name
        if not img_dir.exists():
            raise FileNotFoundError(
                f"Expected image folder not found: {img_dir}"
            )

        image_files = sorted(img_dir.glob("*.jpg"))
        if len(image_files) == 0:
            raise FileNotFoundError(f"No images found in {img_dir}")

        frames = [load_frame(p) for p in image_files]

    else:
        raise KeyError(
            f"Unsupported 3DPW format in {pkl_path.name}. "
            f"Available keys: {list(data.keys())}"
        )

    # -------- Write MP4 --------
    out_path = OUT_DIR / f"{seq_name}.mp4"
    writer = imageio.get_writer(
        out_path,
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p"
    )

    for frame in frames:
        writer.append_data(frame)

    writer.close()

print("Conversion complete. Videos saved to:", OUT_DIR)

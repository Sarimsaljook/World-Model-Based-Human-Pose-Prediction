from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import random


def write_split_files(
    sequence_files: List[Path],
    out_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 1337,
) -> Tuple[Path, Path]:
    """
    Create train/val split text files from extracted sequence .npz files.

    Args:
        sequence_files: List of Paths to .npz files in dataset_dir/sequences/.
        out_dir: Directory to write train.txt and val.txt into (typically dataset_dir/splits/).
        val_ratio: Fraction of sequences to allocate to validation.
        seed: RNG seed to make the split deterministic.

    Returns:
        (train_path, val_path)
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [Path(p) for p in sequence_files]
    if len(files) == 0:
        raise ValueError("sequence_files is empty; cannot create splits.")

    rng = random.Random(seed)
    rng.shuffle(files)

    # Ensure at least 1 val file if there are 2+ sequences and val_ratio > 0
    if len(files) >= 2 and val_ratio > 0:
        n_val = max(1, int(round(len(files) * val_ratio)))
    else:
        n_val = 0

    val_files = files[:n_val]
    train_files = files[n_val:]

    # Write only filenames (not full paths) so dataset folder can move around.
    train_path = out_dir / "train.txt"
    val_path = out_dir / "val.txt"

    train_path.write_text("\n".join([p.name for p in train_files]) + ("\n" if train_files else ""), encoding="utf-8")
    val_path.write_text("\n".join([p.name for p in val_files]) + ("\n" if val_files else ""), encoding="utf-8")

    return train_path, val_path

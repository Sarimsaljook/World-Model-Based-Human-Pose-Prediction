import numpy as np
from pathlib import Path

def load_gt_context_poses(gt_npz, context_len):
    data = np.load(gt_npz, allow_pickle=True)
    xyz = data["pose"][..., :3]
    T = xyz.shape[0]
    use_len = min(context_len, T)
    return xyz[T - use_len : T]

p = Path("src/data/pose_dataset/sequences/downtown_downstairs_00.npz")
ctx = load_gt_context_poses(p, 20)
print(ctx.shape)
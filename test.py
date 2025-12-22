import numpy as np
d = np.load("runs/latest/predictions/prediction.npz")
print(d["pred_xyz"].shape)

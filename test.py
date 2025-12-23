import smplx
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

smpl = smplx.create(
    model_path="src/data/",
    model_type="smplx",
    gender="neutral",
    num_betas=10,
    use_pca=False,
    batch_size=1,
).to(device)

print(smpl)
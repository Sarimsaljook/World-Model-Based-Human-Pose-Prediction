import torch
ckpt = torch.load("runs/latest/smplx_best.pt", map_location="cpu")
sd = ckpt["model"]
print("has param_enc?", any(k.startswith("param_enc.") for k in sd))
print("has encoder_gcn?", any(k.startswith("encoder_gcn.") for k in sd))
print("dec_mu out dim:", sd["dec_mu.net.6.weight"].shape[0])

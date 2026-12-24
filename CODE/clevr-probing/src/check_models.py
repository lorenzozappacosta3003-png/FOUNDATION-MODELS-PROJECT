import torch
from src.models import build_encoder
from src.common import load_config

cfg = load_config("config.yaml")
x = torch.randn(1, 3, 224, 224)

for name in ["clip", "siglip", "dinov2", "dinov2reg", "randvit"]:
    if name not in cfg["models"]:
        print(f"{name}: non in config, salto")
        continue
    try:
        enc = build_encoder(name, cfg["models"][name], "cpu")
        hs, pooled, embed = enc(x)
        n_hs = None if hs is None else len(hs)
        pshape = tuple(pooled.shape) if pooled is not None else None
        print(f"{name}: hs={n_hs} pooled={pshape}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__}: {e}")
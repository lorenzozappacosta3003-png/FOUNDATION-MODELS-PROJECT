import numpy as np
from pathlib import Path

for model in ["clip", "siglip", "dinov2", "dinov2reg"]:
    for res in ["low", "high"]:
        for key in ["patchmean_L24", "cls_L24", "pooled"]:
            p4 = Path(f"work/features_smoke_v4/{model}/{res}/{key}.npy")
            p5 = Path(f"work/features_smoke_v5/{model}/{res}/{key}.npy")
            if not (p4.exists() and p5.exists()):
                continue
            a, b = np.load(p4), np.load(p5)
            if a.shape != b.shape:
                print(f"{model}/{res}/{key}: SHAPE MISMATCH {a.shape} vs {b.shape}")
                continue
            diff = np.abs(a - b)
            print(f"{model}/{res}/{key}: max={diff.max():.2e} mean={diff.mean():.2e}")
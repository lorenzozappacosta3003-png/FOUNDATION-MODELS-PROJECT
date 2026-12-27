"""Dati sintetici per collaudare la pipeline CPU senza CLEVR e senza GPU."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.common import COLORS, SHAPES, TASKS

RGB = {"gray": (128, 128, 128), "red": (200, 30, 30), "blue": (30, 30, 200), "green": (30, 160, 30),
       "brown": (120, 70, 20), "purple": (130, 30, 160), "cyan": (30, 190, 190), "yellow": (220, 210, 30)}


def make_clevr(root: Path, n=400, seed=0):
    rng = np.random.default_rng(seed)
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "scenes").mkdir(parents=True, exist_ok=True)
    scenes = []
    for i in range(n):
        name = f"CLEVR_val_{i:06d}.png"
        objs = []
        for _ in range(int(rng.integers(3, 11))):
            objs.append({"color": str(rng.choice(COLORS)), "shape": str(rng.choice(SHAPES)),
                         "size": str(rng.choice(["small", "large"])), "material": str(rng.choice(["rubber", "metal"])),
                         "pixel_coords": [float(rng.uniform(40, 440)), float(rng.uniform(100, 300)), 10.0]})
        img = Image.new("RGB", (480, 320), (90, 90, 90))
        d = ImageDraw.Draw(img)
        for o in objs:
            x, y = o["pixel_coords"][:2]
            d.ellipse([x - 15, y - 15, x + 15, y + 15], fill=RGB[o["color"]])
        img.save(root / "images" / "val" / name)
        scenes.append({"image_filename": name, "objects": objs})
    (root / "scenes" / "CLEVR_val_scenes.json").write_text(json.dumps({"scenes": scenes}))


def make_features(cfg, df, y, strengths, D=48, seed=1):
    """strengths[model][task] = intensita' del segnale; scrive features finte in work/features."""
    from src.common import feat_dir, work
    rng = np.random.default_rng(seed)
    emb = {t: rng.normal(size=(len(c), D)) for t, c in TASKS.items()}
    N = len(df)
    n_layers, layers = 12, [3, 6, 9, 12]
    for model, st in strengths.items():
        res = ["low"] if model == "pixels" else ["low", "high"]
        for resname in res:
            X = rng.normal(size=(N, D))
            for t, a in st.items():
                ok = y[t] >= 0
                X[ok] += a * emb[t][y[t][ok]]
            out = feat_dir(cfg, model, resname)
            out.mkdir(parents=True, exist_ok=True)
            keys = []
            if model == "pixels":
                np.save(out / "pixels.npy", X.astype(np.float32)); keys = ["pixels"]
                meta = dict(kind="pixels", n_layers=0, layers=[], res=32, grid=0, has_cls=False)
            else:
                for l in layers:
                    scale = 0.5 + 0.5 * l / n_layers if resname == "low" else 0.4 + 0.4 * l / n_layers
                    Xl = X * scale + rng.normal(size=X.shape) * (1 - scale)
                    np.save(out / f"patchmean_L{l}.npy", Xl.astype(np.float16)); keys.append(f"patchmean_L{l}")
                    if model != "siglip":
                        np.save(out / f"cls_L{l}.npy", Xl.astype(np.float16)); keys.append(f"cls_L{l}")
                if resname == "low":      # bande verticali: 3D (vecchie estrazioni) per clip, 2D (nuove) per gli altri
                    S = np.stack([X + rng.normal(size=X.shape) for _ in range(4)], axis=1).astype(np.float32)
                    np.save(out / f"spatial4_L{n_layers}.npy", S if model == "clip" else S.reshape(N, -1))
                    keys.append(f"spatial4_L{n_layers}")
                np.save(out / "pooled.npy", X.astype(np.float16)); keys.append("pooled")
                if model in ("clip", "siglip"):
                    np.save(out / "embed.npy", X.astype(np.float16)); keys.append("embed")
                meta = dict(kind=model, n_layers=n_layers, layers=layers, res=224, grid=16, has_cls=model != "siglip")
            meta["keys"] = keys
            (out / "images.txt").write_text("\n".join(df["image"]))
            (out / "meta.json").write_text(json.dumps(meta))
        if model in ("clip", "siglip"):
            te = {t: emb[t] / np.linalg.norm(emb[t], axis=1, keepdims=True) for t in TASKS}
            np.savez(feat_dir(cfg, model, "low").parent / "text_embeds.npz", **te)

"""Estrazione delle feature: UNA volta sola, tutta la GPU sta qui.

Esempi:
    python -m src.extract --smoke                          # 50 immagini, tutti i modelli, entrambe le risoluzioni
    python -m src.extract --models clip siglip dinov2 randvit pixels --res low
    python -m src.extract --models clip siglip dinov2 --res high    # per l'ablazione di risoluzione

Per ogni (modello, risoluzione) salva in work/features/<modello>/<res>/ :
    patchmean_L<l>.npy   media dei token-patch dell'immagine reale (non del padding), layer l
    cls_L<l>.npy         token CLS al layer l (solo modelli con CLS)
    pooled.npy           output del pooler (per SigLIP e' anche l'embedding dello zero-shot)
    embed.npy            embedding allineato al testo (solo CLIP; per SigLIP coincide con pooled e non si salva)
    tokennorms_L<l>.npy  norme dei token-patch dell'immagine reale, prime N immagini, layer centrale e finale
    tokennorm_ratio.npy  max/mediana della norma dei token-patch all'ultimo layer, per immagine
    meta.json, images.txt ; e text_embeds.npz (CLIP/SigLIP)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import TASKS, feat_dir, load_config, work
from .preprocess import STATS, pad_square_resize, real_patch_mask, to_array


def pick_device(arg):
    if arg != "auto":
        return arg
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def layer_ids(n_layers, fracs, penultimate=False):
    ids = {max(1, int(round(f * n_layers))) for f in fracs}
    if penultimate:
        ids.add(n_layers - 1)
    return sorted(ids)


def text_embeds(enc) -> dict:
    """Embedding di testo dello zero-shot: media normalizzata dei prompt di ogni classe, per task."""
    from .prompts import class_prompts
    te = {}
    for task in TASKS:
        embs = []
        for plist in class_prompts(task).values():
            e = enc.encode_text(plist).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append((e / e.norm()).cpu().numpy())
        te[task] = np.stack(embs)
    return te



def spatial_readout(patch_tokens, grid, valid_mask, n_bands=4):
    """
    Calcola uno spatial readout tramite bande verticali.

    Args:
        patch_tokens: [B, grid*grid, D]
        grid: numero di patch per lato
        valid_mask: [grid*grid], True per patch reali
        n_bands: numero di bande verticali

    Returns:
        [B, n_bands, D]
    """
    import torch
    batch, _, dim = patch_tokens.shape
    patches = patch_tokens.reshape(batch, grid, grid, dim)
    valid = valid_mask.reshape(grid, grid)
    band_features = []
    boundaries = [
        round(i * grid / n_bands)
        for i in range(n_bands + 1)
    ]
    for i in range(n_bands):
        start = boundaries[i]
        end = boundaries[i + 1]
        band_mask = valid[:, start:end]
        band_tokens = patches[:, :, start:end, :]
        band_mask = band_mask[None, :, :, None].to(
            device=patch_tokens.device,
            dtype=patch_tokens.dtype
        )
        numerator = (band_tokens * band_mask).sum(dim=(1, 2))
        denominator = band_mask.sum(dim=(1, 2)).clamp_min(1)
        band_features.append(numerator / denominator)
    return torch.stack(band_features, dim=1)


class ImageDS:
    """Dataset a livello di modulo: deve essere serializzabile per i worker del DataLoader
    (Windows usa 'spawn', Python 3.14 su Linux usa 'forkserver')."""

    def __init__(self, images, img_dir, res, mean, std):
        self.images, self.img_dir, self.res, self.mean, self.std = images, Path(img_dir), res, mean, std

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch
        img = Image.open(self.img_dir / self.images[i]).convert("RGB")
        return torch.from_numpy(to_array(pad_square_resize(img, self.res), self.mean, self.std))



def save_feats(out: Path, feats: dict, meta: dict, images, save_dtype="float32"):
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    bad = []
    for k, v in feats.items():
        a = np.concatenate(v)

        if not np.isfinite(a).all():
            bad.append(k)

        arrays[k] = a
    if bad:
        raise RuntimeError(f"NaN o Inf in {out}: {bad}")
    for k, a in arrays.items():
        dtype = (
            save_dtype
            if k.startswith(("patchmean", "cls", "pooled", "embed", "pixels"))
            else np.float32
        )
        np.save(out / f"{k}.npy", a.astype(dtype))
    (out / "images.txt").write_text("\n".join(images))
    meta["keys"] = sorted(
        k for k in arrays if not k.startswith("tokennorm")
    )
    temp_meta = out / "meta.json.tmp"
    temp_meta.write_text(json.dumps(meta, indent=2))
    temp_meta.replace(out / "meta.json")



def extract_pixels(cfg, images, img_dir, out, smoke):
    mean, std = STATS["pixels"]
    res = cfg["models"]["pixels"]["res"]["low"]
    rows = []
    for name in images:
        img = pad_square_resize(Image.open(img_dir / name).convert("RGB"), res)
        rows.append(to_array(img, mean, std).reshape(1, -1))
    save_feats(out, {"pixels": [np.concatenate(rows)]}, {"kind": "pixels", "n_layers": 0, "layers": [],
                                                           "res": res, "grid": 0, "has_cls": False}, images,
               cfg["extract"].get("save_dtype", "float32"))


def extract_model(cfg, name, resname, images, img_dir, device, smoke, force):
    import torch
    import transformers
    from .models import build_encoder

    out = feat_dir(cfg, name, resname, smoke)
    if (out / "meta.json").exists() and not force:
        print(f"[skip] {name}/{resname} gia' estratto")
        return
    spec = cfg["models"][name]
    if spec["kind"] == "pixels":
        if resname == "low":
            extract_pixels(cfg, images, img_dir, out, smoke)
        return
    if resname not in spec["res"]:
        print(f"[skip] {name} non ha risoluzione {resname}")
        return

    ex = cfg["extract"]
    res = spec["res"][resname]
    enc = build_encoder(name, spec, device, cfg["seed"], ex.get("dtype", "float32"))
    dtype = next(enc.model.parameters()).dtype
    mean, std = STATS[spec["kind"]]
    grid = res // enc.patch
    assert grid * enc.patch == res, f"{name}: res {res} non multiplo della patch {enc.patch}"
    layers = layer_ids(enc.n_layers, ex["layers_frac"], ex.get("penultimate", False))
    norm_layers = layer_ids(enc.n_layers, [0.5, 1.0])          # controllo artefatti: layer centrale e finale
    n_norm = min(ex.get("tokennorm_n", 1000), len(images))
    mask_np = real_patch_mask(grid)
    mask = torch.from_numpy(mask_np).to(device).float()
    real = torch.from_numpy(np.flatnonzero(mask_np)).to(device)

    dl = torch.utils.data.DataLoader(ImageDS(images, img_dir, res, mean, std), batch_size=spec["batch"][resname],
                                     shuffle=False,
                                     num_workers=0 if smoke else ex["num_workers"])
    feats = {}
    add = lambda k, v: feats.setdefault(k, []).append(v.float().cpu().numpy())
    seen = 0
    t0 = time.time()
    for xb in dl:
        hs, pooled, embed = enc(xb.to(device=device, dtype=dtype))
        for l in layers:
            t = hs[l].float()
            n_extra = t.shape[1] - grid * grid
            assert n_extra >= 0, f"token inattesi: {t.shape[1]} per griglia {grid}x{grid}"
            p = t[:, n_extra:]
            add(f"patchmean_L{l}", (p * mask[None, :, None]).sum(1) / mask.sum())
            spatial_cfg = ex.get("spatial_readout", {})
            if spatial_cfg.get("enabled", False) and l == layers[-1]:
                spatial = spatial_readout(
                    p,
                    grid,
                    mask,
                    n_bands=spatial_cfg.get("n_bands", 4)
                )
                spatial = spatial.flatten(start_dim=1)
                add(
                    f"spatial{spatial_cfg.get('n_bands', 4)}_L{l}",
                    spatial
                )
            if enc.has_cls:
                add(f"cls_L{l}", t[:, 0])
        add("pooled", pooled)
        if embed is not None and spec["kind"] != "siglip":      # per SigLIP embed == pooled: nessun secondo file
            add("embed", embed)
        # controllo artefatti: norme dei token-patch dell'immagine reale (prime n_norm immagini)
        take = max(0, min(len(xb), n_norm - seen))
        for l in norm_layers:
            nrm = hs[l].float()[:, -grid * grid:].norm(dim=-1)[:, real]
            if take:
                add(f"tokennorms_L{l}", nrm[:take])
            if l == norm_layers[-1]:
                add("tokennorm_ratio", nrm.max(1).values / nrm.median(1).values)
        seen += len(xb)
    dt = time.time() - t0

    meta = {"kind": spec["kind"], "ckpt": spec.get("ckpt"), "n_layers": enc.n_layers, "layers": layers,
            "norm_layers": norm_layers, "res": res, "grid": grid, "has_cls": enc.has_cls, "n_images": len(images),
            "dtype": str(dtype).replace("torch.", ""), "seconds": round(dt, 1),
            "transformers": transformers.__version__}
    save_feats(out, feats, meta, images, ex.get("save_dtype", "float32"))

    r = np.concatenate(feats["tokennorm_ratio"])
    print(f"[ok] {name}/{resname}: {len(images)} img in {dt:.0f}s ({len(images)/dt:.1f} img/s) | "
          f"token-norm max/mediana: mediana {np.median(r):.1f} (istogrammi: python -m src.check_token_norms)")

    if enc.has_text and resname == "low":
        np.savez(feat_dir(cfg, name, "low", smoke).parent / "text_embeds.npz", **text_embeds(enc))
    del enc
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--res", nargs="+", default=["low", "high"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="50 immagini, output in work/features_smoke")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config, a.preset)
    df = pd.read_csv(work(cfg, "labels.csv"), dtype=str)
    images = df["image"].tolist()
    if a.smoke:
        images = images[: cfg["extract"]["smoke_n"]]
    img_dir = Path(cfg["paths"]["data_dir"]) / "images" / "val"
    device = pick_device(a.device)
    print(f"device: {device} | immagini: {len(images)} | preset: {a.preset or cfg.get('preset')}")

    # di default: modelli principali; dinov2reg solo se richiesto (regola degli artefatti, vedi check_token_norms)
    models = a.models or cfg["eval"]["main_models"]
    for m in models:
        for r in a.res:
            extract_model(cfg, m, r, images, img_dir, device, a.smoke, a.force)


if __name__ == "__main__":
    main()

"""Aggiorna feature GIA' estratte senza rifare l'estrazione completa.

    python -m src.update_feats --text --models siglip      # ricalcola solo text_embeds.npz (nessuna immagine)
    python -m src.update_feats --penultimate               # aggiunge il penultimo layer (clip siglip dinov2 randvit)

--text        salva la versione precedente in text_embeds_old.npz e stampa quanto cambiano gli embedding.
--penultimate scrive patchmean_L<n-1>.npy e, se il modello ha il CLS, cls_L<n-1>.npy in work/features/<modello>/low,
              poi aggiorna meta.json. I file esistenti non si toccano. Nello stesso passaggio ricalcola l'ultimo
              layer e lo confronta con quello gia' salvato: se non coincidono (altra versione di transformers, altri
              pesi, altro ordine delle immagini) si ferma senza scrivere nulla.
Non e' un probe: nessun risultato, solo feature.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .common import feat_dir, load_config, work
from .extract import ImageDS, pick_device, text_embeds
from .preprocess import STATS, real_patch_mask

TOL = 1e-2          # differenza media ammessa sull'ultimo layer, in unita' della sua deviazione standard


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def update_text(cfg, name, enc):
    p = feat_dir(cfg, name, "low").parent / "text_embeds.npz"
    new = text_embeds(enc)
    if p.exists():
        old = dict(np.load(p))
        backup = p.with_name("text_embeds_old.npz")
        if not backup.exists():                 # la prima versione non si sovrascrive mai
            shutil.copy(p, backup)
        for task, e in new.items():
            if task in old and old[task].shape == e.shape:
                print(f"[text] {name} {task}: coseno medio vecchio/nuovo {(old[task] * e).sum(1).mean():.3f}")
    np.savez(p, **new)
    print(f"[ok] {p}")


def update_penultimate(cfg, name, enc, device, resname="low"):
    import torch
    import transformers

    out = feat_dir(cfg, name, resname)
    meta = json.loads((out / "meta.json").read_text())
    last, pen = enc.n_layers, enc.n_layers - 1
    if f"patchmean_L{pen}" in meta["keys"]:
        print(f"[skip] {name}/{resname}: layer {pen} gia' presente")
        return
    images = (out / "images.txt").read_text().splitlines()
    if images != pd.read_csv(work(cfg, "labels.csv"), dtype=str)["image"].tolist():
        raise SystemExit(f"{name}: images.txt non coincide con labels.csv")

    spec, res, grid = cfg["models"][name], meta["res"], meta["grid"]
    mean, std = STATS[spec["kind"]]
    mask = torch.from_numpy(real_patch_mask(grid)).to(device).float()
    dtype = next(enc.model.parameters()).dtype
    img_dir = Path(cfg["paths"]["data_dir"]) / "images" / "val"
    dl = torch.utils.data.DataLoader(ImageDS(images, img_dir, res, mean, std), batch_size=spec["batch"][resname],
                                     shuffle=False, num_workers=cfg["extract"]["num_workers"])
    ref = np.load(out / f"patchmean_L{last}.npy", mmap_mode="r")
    scale = float(np.asarray(ref[:1000]).std())
    feats, start = {f"patchmean_L{pen}": []}, 0
    if enc.has_cls:
        feats[f"cls_L{pen}"] = []
    for xb in dl:
        hs, _, _ = enc(xb.to(device=device, dtype=dtype))

        def patchmean(l):
            t = hs[l].float()
            return ((t[:, -grid * grid:] * mask[None, :, None]).sum(1) / mask.sum()).cpu().numpy()

        diff = float(np.abs(patchmean(last) - ref[start:start + len(xb)]).mean()) / scale
        if not diff <= TOL:
            raise SystemExit(f"{name}: l'ultimo layer ricalcolato non coincide con quello salvato (differenza {diff:.3f} "
                             f"deviazioni standard, immagini {start}-{start + len(xb) - 1}). Versione di transformers o "
                             "pesi diversi? Non ho scritto nulla: serve riestrarre il modello con src.extract --force.")
        feats[f"patchmean_L{pen}"].append(patchmean(pen))
        if enc.has_cls:
            feats[f"cls_L{pen}"].append(hs[pen][:, 0].float().cpu().numpy())
        start += len(xb)

    arrays = {k: np.concatenate(v) for k, v in feats.items()}
    bad = [k for k, a in arrays.items() if not np.isfinite(a).all()]
    if bad:
        raise SystemExit(f"NaN o Inf in {name}: {bad}")
    for k, a in arrays.items():
        np.save(out / f"{k}.npy", a.astype(cfg["extract"].get("save_dtype", "float32")))
    meta["layers"] = sorted(set(meta["layers"]) | {pen})
    meta["keys"] = sorted(set(meta["keys"]) | set(arrays))
    meta["transformers_penultimate"] = transformers.__version__
    write_json(out / "meta.json", meta)               # per ultimo: se qualcosa si interrompe, meta resta coerente
    print(f"[ok] {name}/{resname}: aggiunto layer {pen}, ultimo layer verificato su {start} immagini")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--penultimate", action="store_true")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if not (a.text or a.penultimate):
        ap.error("indicare --text, --penultimate o entrambi")

    import transformers
    from .models import build_encoder
    cfg = load_config(a.config, a.preset)
    device = pick_device(a.device)
    print(f"device: {device} | transformers {transformers.__version__}")
    for name in a.models or ["clip", "siglip", "dinov2", "randvit"]:
        if not (feat_dir(cfg, name, "low") / "meta.json").exists():
            print(f"[skip] {name}: feature low assenti, usare src.extract")
            continue
        enc = build_encoder(name, cfg["models"][name], device, cfg["seed"], cfg["extract"].get("dtype", "float32"))
        if a.text and enc.has_text:
            update_text(cfg, name, enc)
        if a.penultimate:
            update_penultimate(cfg, name, enc, device)
        del enc


if __name__ == "__main__":
    main()

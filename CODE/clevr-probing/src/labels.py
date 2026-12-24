"""Etichette per i task (opzioni A e B del WORKFLOW) e fold fissi, dalle annotazioni di scena di CLEVR.

Uso:
    python -m src.labels --config config.yaml
Produce in work/:
    labels.csv           una riga per immagine, una colonna per task (vuota = immagine non valida per il task)
    folds.npz            fold stratificati per task, identici per tutti i modelli (-1 = non valida)
    objects.json         coordinate e attributi di ogni oggetto
    object_patches.csv   patch (riga, colonna) del centro di ogni oggetto, griglie 16x16 e 32x32
    filters.log          quante immagini sopravvivono ai filtri, per numero di oggetti
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .common import TASKS, load_config, work
from .preprocess import H, W, object_patch, real_patch_mask


def scene_record(scene: dict, lab: dict) -> dict:
    objs = scene["objects"]
    xs = np.array([o["pixel_coords"][0] for o in objs], dtype=float)
    order = np.argsort(xs)
    left = objs[int(order[0])]
    left_gap = float(xs[order[1]] - xs[order[0]]) if len(objs) > 1 else float("inf")
    left_ok = left_gap >= lab["min_gap_px"]

    reds = [i for i, o in enumerate(objs) if o["color"] == "red"]
    blues = [i for i, o in enumerate(objs) if o["color"] == "blue"]
    red_idx = reds[0] if len(reds) == 1 else -1
    blue_idx = blues[0] if len(blues) == 1 else -1

    # WORKFLOW: rosso rispetto al blu, solo con esattamente 1 rosso e 1 blu, distanza in x >= soglia
    red_blue_lr, rb_gap = None, float("nan")
    if red_idx >= 0 and blue_idx >= 0:
        dx = xs[red_idx] - xs[blue_idx]
        rb_gap = float(abs(dx))
        if rb_gap >= lab["pair_min_gap_px"]:
            red_blue_lr = "left" if dx < 0 else "right"

    # extra: rosso rispetto al centro dell'immagine
    red_center_lr = None
    if red_idx >= 0:
        dc = xs[red_idx] - W / 2
        if abs(dc) > lab["center_margin_px"]:
            red_center_lr = "right" if dc > 0 else "left"

    return {
        "image": scene["image_filename"],
        "n_objects": len(objs),
        "count": str(len(objs)),
        "has_red": "yes" if reds else "no",
        "left_color": left["color"] if left_ok else None,
        "left_shape": left["shape"] if left_ok else None,
        "left_size": left["size"] if left_ok else None,
        "left_material": left["material"] if left_ok else None,
        "red_blue_lr": red_blue_lr,
        "has_cyl": "yes" if any(o["shape"] == "cylinder" for o in objs) else "no",
        "red_center_lr": red_center_lr,
        "left_idx": int(order[0]),
        "red_idx": int(red_idx),
        "blue_idx": int(blue_idx),
        "left_gap_px": left_gap,
        "red_blue_gap_px": rb_gap,
    }


def filter_log(df: pd.DataFrame, lab: dict) -> str:
    """Sopravvivenza ai filtri per numero di oggetti, alla soglia scelta e alle soglie di confronto."""
    ths = sorted(set(lab.get("log_thresholds_px", [])) | {lab["min_gap_px"], lab["pair_min_gap_px"]})
    rows = []
    for n, g in df.groupby("n_objects"):
        r = {"n_objects": int(n), "images": len(g)}
        for t in ths:
            r[f"leftmost_ok@{t}px"] = round(float((g.left_gap_px >= t).mean()), 3)
        pair = g.red_blue_gap_px.notna()
        r["one_red_one_blue"] = int(pair.sum())
        for t in ths:
            r[f"red_blue_ok@{t}px"] = round(float((g.red_blue_gap_px[pair] >= t).mean()), 3) if pair.any() else float("nan")
        rows.append(r)
    t = pd.DataFrame(rows)
    used = (f"soglie usate: oggetto piu' a sinistra {lab['min_gap_px']} px, rosso/blu {lab['pair_min_gap_px']} px\n"
            f"immagini valide per task: " + ", ".join(f"{c}={int(df[c].notna().sum())}" for c in TASKS) + "\n\n")
    return used + t.to_string(index=False)


def object_patches(scenes: list) -> tuple:
    """Tabella delle patch di ogni oggetto e numero di oggetti che cadono fuori dall'immagine reale."""
    masks = {g: real_patch_mask(g).reshape(g, g) for g in (16, 32)}
    rows, outside = [], []
    for s in scenes:
        for j, o in enumerate(s["objects"]):
            x, y = o["pixel_coords"][:2]
            r = {"image": s["image_filename"], "obj": j, "x": x, "y": y, "color": o["color"], "shape": o["shape"],
                 "size": o["size"], "material": o["material"]}
            ok = 0 <= x < W and 0 <= y < H
            for g, m in masks.items():
                row, col = object_patch(x, y, g)
                r[f"row{g}"], r[f"col{g}"] = row, col
                inside = 0 <= row < g and 0 <= col < g
                ok = ok and inside and bool(m[row, col])
            if not ok:
                outside.append(f"{s['image_filename']}#{j}")
            rows.append(r)
    return pd.DataFrame(rows), outside


def build(cfg: dict) -> pd.DataFrame:
    lab = cfg["labels"]
    scenes_path = f"{cfg['paths']['data_dir']}/scenes/CLEVR_val_scenes.json"
    with open(scenes_path) as f:
        scenes = json.load(f)["scenes"]
    scenes = sorted(scenes, key=lambda s: s["image_filename"])

    if lab.get("subset"):
        rng = np.random.default_rng(cfg["seed"])
        keep = np.sort(rng.choice(len(scenes), size=min(lab["subset"], len(scenes)), replace=False))
        scenes = [scenes[i] for i in keep]

    df = pd.DataFrame([scene_record(s, lab) for s in scenes])

    # fold fissi, stratificati per task, identici per tutti i modelli
    folds = {}
    for task, classes in TASKS.items():
        valid = df[task].notna().to_numpy()
        y = df.loc[valid, task].map({c: i for i, c in enumerate(classes)}).to_numpy()
        fold = np.full(len(df), -1, dtype=np.int64)
        if valid.sum() >= lab["n_folds"]:
            skf = StratifiedKFold(lab["n_folds"], shuffle=True, random_state=cfg["seed"])
            idx = np.flatnonzero(valid)
            for f, (_, te) in enumerate(skf.split(idx, y)):
                fold[idx[te]] = f
        folds[task] = fold

    out = work(cfg)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "labels.csv", index=False)
    np.savez(out / "folds.npz", **folds)
    objects = {
        s["image_filename"]: [
            {"x": o["pixel_coords"][0], "y": o["pixel_coords"][1], "color": o["color"],
             "shape": o["shape"], "size": o["size"], "material": o["material"]}
            for o in s["objects"]
        ]
        for s in scenes
    }
    with open(out / "objects.json", "w") as f:
        json.dump(objects, f)

    patches, outside = object_patches(scenes)
    patches.to_csv(out / "object_patches.csv", index=False)
    log = filter_log(df, lab)
    log += f"\n\nsanity check pixel_coords: {len(outside)} oggetti fuori dall'immagine reale"
    if outside:
        log += " -> " + ", ".join(outside[:20]) + (" ..." if len(outside) > 20 else "")
    (out / "filters.log").write_text(log)
    if outside:
        print(f"ATTENZIONE: {len(outside)} oggetti fuori dall'immagine reale, vedi {out / 'filters.log'}")
    return df


def load_labels(cfg: dict):
    """Ritorna (df, y, folds): y[task] = array int (-1 se non valido), folds[task] = array int (-1 se non valido)."""
    df = pd.read_csv(work(cfg, "labels.csv"), dtype=str)
    fz = np.load(work(cfg, "folds.npz"))
    y, folds = {}, {}
    for task, classes in TASKS.items():
        m = {c: i for i, c in enumerate(classes)}
        y[task] = df[task].map(m).fillna(-1).astype(int).to_numpy()
        folds[task] = fz[task]
    return df, y, folds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    df = build(cfg)
    print(f"{len(df)} immagini\n")
    print((work(cfg) / "filters.log").read_text())
    for t in TASKS:
        vc = df[t].value_counts(dropna=True)
        print(f"\n[{t}] valide: {int(df[t].notna().sum())}")
        print(vc.to_string())

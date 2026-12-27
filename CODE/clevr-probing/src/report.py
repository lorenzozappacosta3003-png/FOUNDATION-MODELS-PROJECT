"""Heatmap principale, tabelle delle ablazioni (Markdown e LaTeX), gap zero-shot, casi di errore.

    python -m src.report                 # heatmap + tabelle + conteggi dei casi di errore
    python -m src.report --failures count clip dinov2   # 6 casi: task, modello_sbagliato, modello_giusto
Regola fissa per i casi di errore (dichiararla nel report): tra le immagini in cui il primo modello sbaglia e
il secondo no (probe, config principale), le PRIME 6 in ordine alfabetico di nome file. I conteggi
"A sbaglia, B no" e viceversa, per ogni task, sono in failure_counts.csv e vanno riportati nel report.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .common import TASKS, load_config, option_tasks, work
from .labels import load_labels
from .preprocess import pad_square


def report_tasks(cfg):
    """Task dell'opzione scelta, poi gli eventuali task extra."""
    main = option_tasks(cfg)
    return main, main + [t for t in cfg["eval"].get("extra_tasks", []) if t not in main]


def md_table(df: pd.DataFrame, floatfmt="{:.2f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, r in df.iterrows():
        cells = [str(idx)] + ["" if pd.isna(v) else (floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heatmap(cfg):
    out = work(cfg, "results")
    d = pd.read_csv(out / "metrics_main.csv")
    main_tasks, tasks = report_tasks(cfg)
    models = [m for m in cfg["eval"]["main_models"]]
    fig, axes = plt.subplots(1, 2, figsize=(2 + 1.5 * len(tasks) * 2, 1.0 + 0.7 * len(models)), constrained_layout=True)
    for ax, method in zip(axes, ["probe", "knn"]):
        sub = d[(d.method == method) & (d.key != "embed")]
        M = np.full((len(models), len(tasks)), np.nan)
        txt = [[""] * len(tasks) for _ in models]
        for i, m in enumerate(models):
            for j, t in enumerate(tasks):
                r = sub[(sub.model == m) & (sub.task == t)]
                if len(r):
                    r = r.iloc[0]
                    M[i, j] = r.nba
                    txt[i][j] = f"{r.nba:.2f}\n[{r.ci_lo:.2f},{r.ci_hi:.2f}]"
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(len(models)):
            for j in range(len(tasks)):
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=7,
                        color="white" if (M[i, j] < 0.6) else "black")
        ax.set_xticks(range(len(tasks)), tasks, rotation=30, ha="right")
        ax.set_yticks(range(len(models)), models)
        if len(tasks) > len(main_tasks):
            ax.axvline(len(main_tasks) - 0.5, color="white", lw=2)
        ax.set_title(f"{method}  (nBA, 0 = caso, 1 = perfetto)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(out / "heatmap_main.png", dpi=200)
    fig.savefig(out / "heatmap_main.pdf")
    plt.close(fig)

    # Table 1: nBA [CI 95%] per probe e k-NN, piu' i test appaiati dopo Holm
    sub = d[d.method.isin(["probe", "knn"]) & (d.key != "embed") & d.task.isin(tasks)].copy()
    sub["cell"] = sub.apply(lambda r: f"{r.nba:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]", axis=1)
    t1 = sub.pivot_table(index=["method", "model"], columns="task", values="cell", aggfunc="first")
    t1 = t1[[t for t in tasks if t in t1.columns]]
    t1.to_latex(out / "table_main.tex", escape=True)
    if (out / "paired_main.csv").exists():
        pr = pd.read_csv(out / "paired_main.csv")
        pr.to_latex(out / "table_tests.tex", index=False, float_format="%.4f", escape=True)



def gate_report(cfg):
    out = work(cfg, "results")
    path = out / "gate.csv"
    if not path.exists():
        print("Gate results non disponibili.")
        return
    df = pd.read_csv(path)
    cols = [
        "task",
        "best_encoder",
        "best_encoder_nba",
        "best_encoder_ci_lo",
        "best_encoder_ci_hi",
        "best_baseline",
        "best_baseline_nba",
        "encoder_minus_baseline_gap",
        "decisione"
    ]
    available = [c for c in cols if c in df.columns]
    result = df[available]
    result.to_csv(
        out / "gate_summary.csv",
        index=False
    )
    result.to_latex(
        out / "table_gate.tex",
        index=False,
        float_format="%.3f",
        escape=True
    )
    print("Generati gate_summary.csv, "
          "gate_summary.md e table_gate.tex.")


def ablation_tables(cfg):
    out = work(cfg, "results")
    p = out / "metrics_ablation.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[d.method == "probe"]
    main = cfg["eval"]["main"]
    md = []
    main_tasks, _ = report_tasks(cfg)
    pivot = d.pivot_table(index=["model", "res", "key"], columns="task", values="nba")
    pivot = pivot[[t for t in main_tasks if t in pivot.columns]]
    pivot.to_csv(out / "ablation_all.csv")
    pivot.to_latex(out / "table_ablation.tex", float_format="%.2f", escape=True)
    md.append("## Tutte le configurazioni (nBA, linear probe)\n")
    flat = pivot.reset_index()
    flat.index = [f"{r.model} | {r.res} | {r.key}" for r in flat.itertuples()]
    flat.index.name = "config"
    md.append(md_table(flat.drop(columns=["model", "res", "key"])))
    # layer sweep
    lay = d[(d.res == main["res"]) & d.key.str.startswith("patchmean")]
    if len(lay):
        lp = lay.pivot_table(index=["model", "key"], columns="task", values="nba")
        md.append("\n## Layer (media delle patch, risoluzione principale)\n")
        lp.index = [f"{a} | {b}" for a, b in lp.index]
        lp.index.name = "config"
        md.append(md_table(lp[[t for t in main_tasks if t in lp.columns]]))
    (out / "ablation_tables.md").write_text("\n".join(md))


def zeroshot_gap(cfg):
    out = work(cfg, "results")
    d = pd.read_csv(out / "metrics_main.csv")
    d = d[d.model.isin(["clip", "siglip"]) & (d.key == "embed")]
    if d.empty:
        return
    t = d.pivot_table(index=["model", "task"], columns="method", values="nba")
    t["gap_probe_minus_zeroshot"] = t["probe"] - t["zeroshot"]
    t.index = [f"{a} | {b}" for a, b in t.index]
    t.index.name = "modello / task"
    t.to_csv(out / "zeroshot_gap.csv")
    (out / "zeroshot_gap.md").write_text(md_table(t))


def failure_cases(cfg, task, wrong, right, n=6):
    df, y, folds = load_labels(cfg)
    out = work(cfg, "results")
    oof = np.load(out / "oof_main.npz")
    pw, pr = oof[f"{wrong}__{task}__probe"], oof[f"{right}__{task}__probe"]
    yy = y[task]
    cand = np.flatnonzero((folds[task] >= 0) & (pw != yy) & (pr == yy))
    cand = sorted(cand, key=lambda i: df.image[i])[:n]          # regola fissa: primi n in ordine alfabetico
    objs = json.load(open(work(cfg, "objects.json")))
    classes = TASKS[task]
    meta = json.loads((work(cfg, "features", wrong, cfg["eval"]["main"]["res"]) / "meta.json").read_text())
    grid = meta["grid"] or 16
    img_dir = Path(cfg["paths"]["data_dir"]) / "images" / "val"

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), constrained_layout=True)
    for ax, i in zip(axes.ravel(), cand):
        name = df.image[i]
        img = Image.open(img_dir / name).convert("RGB")
        w, h = img.size
        canvas = pad_square(img)                         # stesso padding dell'estrazione
        s = canvas.size[0]
        dr = ImageDraw.Draw(canvas)
        step = s / grid
        for k in range(1, grid):
            dr.line([(k * step, 0), (k * step, s)], fill=(255, 255, 255), width=1)
            dr.line([(0, k * step), (s, k * step)], fill=(255, 255, 255), width=1)
        ol = objs[name]
        y0 = (s - h) // 2
        if task.startswith("left_"):
            targets = {int(df.left_idx[i])}
        elif task == "red_blue_lr":
            targets = {int(df.red_idx[i]), int(df.blue_idx[i])}
        elif task == "red_center_lr":
            targets = {int(df.red_idx[i])}
        else:
            targets = set()
        for j, o in enumerate(ol):
            cx, cy = o["x"], o["y"] + y0
            col = (255, 0, 0) if j in targets else (255, 255, 0)
            if j in targets or not targets:
                gx, gy = int(cx // step), int(cy // step)
                dr.rectangle([gx * step, gy * step, (gx + 1) * step, (gy + 1) * step], outline=col, width=3)
            dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=col)
        ax.imshow(canvas)
        ax.set_title(f"{name}\nvero: {classes[yy[i]]} | {wrong}: {classes[pw[i]]} | {right}: {classes[pr[i]]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Task {task}: {wrong} sbaglia, {right} no (primi {n} in ordine alfabetico; riquadro = patch dell'oggetto target)")
    fig.savefig(out / f"failures_{task}_{wrong}_vs_{right}.png", dpi=160)
    plt.close(fig)


def failure_counts(cfg, pairs=(("clip", "dinov2"), ("siglip", "dinov2"))):
    """Per ogni task e coppia: quante immagini A sbaglia e B no, e viceversa (probe, config principale)."""
    df, y, folds = load_labels(cfg)
    out = work(cfg, "results")
    oof = np.load(out / "oof_main.npz")
    main_tasks, _ = report_tasks(cfg)
    rows = []
    for task in main_tasks:
        ok = folds[task] >= 0
        for a, b in pairs:
            pa, pb = oof[f"{a}__{task}__probe"], oof[f"{b}__{task}__probe"]
            rows.append({"task": task, "a": a, "b": b,
                         "a_wrong_b_right": int((ok & (pa != y[task]) & (pb == y[task])).sum()),
                         "b_wrong_a_right": int((ok & (pb != y[task]) & (pa == y[task])).sum()),
                         "n": int(ok.sum())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "failure_counts.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--failures", nargs=3, metavar=("TASK", "WRONG", "RIGHT"))
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    if a.failures:
        failure_cases(cfg, *a.failures)
    else:
        heatmap(cfg)
        ablation_tables(cfg)
        zeroshot_gap(cfg)
        gate_report(cfg)
        print(failure_counts(cfg).to_string(index=False))
        print("scritti: heatmap_main.png/.pdf, table_main.tex, table_tests.tex, table_ablation.tex, "
              "ablation_tables.md, zeroshot_gap.md, failure_counts.csv in", work(cfg, "results"))


if __name__ == "__main__":
    main()

"""Distribuzione delle proprieta' prima e dopo i filtri, per la sezione "Dataset and tasks".

Si lancia dalla cartella clevr-probing, dopo python -m src.labels:
    python scripts/distribution_table.py

Legge work/labels.csv e work/objects.json (non usa immagini, feature o modelli) e scrive in work/results/:
    distribution.csv      conteggi e percentuali di ogni colonna
    distribution.md       tabella delle percentuali, con gli scostamenti
    distribution.tex      la stessa tabella in LaTeX (richiede \\usepackage{booktabs})

Colonne:
    all objects           tutti gli oggetti di tutte le immagini val
    leftmost, before      l'oggetto piu' a sinistra di ogni immagine, prima del filtro sui 30 px
    leftmost, after       lo stesso, solo nelle immagini valide per i task left_*
    red_blue_lr, after    tutti gli oggetti delle immagini valide per red_blue_lr
Per il numero di oggetti le percentuali sono sulle immagini, quindi "before" e' tutto val.
L'effetto del filtro left_* e' la differenza tra "leftmost, after" e "leftmost, before"; quello di red_blue_lr e'
la differenza tra "red_blue_lr, after" e "all objects".
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import COLORS, MATERIALS, SHAPES, SIZES, load_config, work  # noqa: E402

PROPS = {"color": COLORS, "shape": SHAPES, "size": SIZES, "material": MATERIALS}
COLS = ["all objects", "leftmost, before", "leftmost, after", "red_blue_lr, after"]


def pp(x):
    """Differenza in punti percentuali, con il segno e senza "-0.0"."""
    return f"{round(x, 1) + 0:+.1f}"


def build(df, objects):
    """Una riga per (proprieta', valore), con conteggio e percentuale per ogni colonna."""
    rows = [dict(o, image=img, idx=i) for img, objs in objects.items() for i, o in enumerate(objs)]
    obj = pd.DataFrame(rows).merge(df[["image", "left_idx", "left_color", "red_blue_lr"]], on="image", validate="m:1")
    left = obj[obj.idx == obj.left_idx]
    pops = dict(zip(COLS, [obj, left, left[left.left_color.notna()], obj[obj.red_blue_lr.notna()]]))
    imgs = dict(zip(COLS, [df, df, df[df.left_color.notna()], df[df.red_blue_lr.notna()]]))

    out = []
    for prop, values in PROPS.items():
        for v in values:
            r = {"property": prop, "value": v}
            for c in COLS:
                k = int((pops[c][prop] == v).sum())
                r[f"n | {c}"], r[f"% | {c}"] = k, 100 * k / len(pops[c])
            out.append(r)
    for n in sorted(df.n_objects.unique()):
        r = {"property": "count", "value": str(n)}
        for c in COLS:
            k = int((imgs[c].n_objects == n).sum())
            r[f"n | {c}"], r[f"% | {c}"] = k, 100 * k / len(imgs[c])
        out.append(r)
    t = pd.DataFrame(out)
    t["delta left_*"] = t["% | leftmost, after"] - t["% | leftmost, before"]
    t["delta red_blue_lr"] = t["% | red_blue_lr, after"] - t["% | all objects"]
    return t, {c: len(imgs[c]) for c in COLS}


def to_md(t, n_img):
    head = ["property", "value"] + COLS + ["Δ left_*", "Δ red_blue_lr"]
    lines = ["| " + " | ".join(head) + " |", "|---|---|" + "---:|" * (len(head) - 2),
             "| images | | " + " | ".join(f"{n_img[c]:,}" for c in COLS) + " | | |"]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([r["property"], r["value"]] + [f"{r[f'% | {c}']:.1f}" for c in COLS]
                                       + [f"{pp(r['delta left_*'])}", f"{pp(r['delta red_blue_lr'])}"]) + " |")
    return "\n".join(lines) + "\n\nPercentages; Δ = after minus before, in percentage points.\n"


def to_tex(t, n_img):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & All & \multicolumn{2}{c}{Leftmost object} & \texttt{red\_blue\_lr} & "
             r"\multicolumn{2}{c}{$\Delta$ (pp)} \\",
             r"Property & Value & objects & before & after & after & left & red/blue \\", r"\midrule",
             "Images & & " + " & ".join(f"{n_img[c]:,}" for c in COLS) + r" & & \\"]
    prev = None
    for _, r in t.iterrows():
        if r["property"] != prev:
            lines.append(r"\midrule")
        name = r["property"].capitalize() if r["property"] != prev else ""
        prev = r["property"]
        d = [f"${pp(r[k])}$" for k in ("delta left_*", "delta red_blue_lr")]
        lines.append(" & ".join([name, r["value"]] + [f"{r[f'% | {c}']:.1f}" for c in COLS] + d) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if not work(cfg, "labels.csv").exists():
        sys.exit("Manca work/labels.csv: dalla cartella clevr-probing lanciare prima python -m src.labels")
    df = pd.read_csv(work(cfg, "labels.csv"))
    objects = json.loads(work(cfg, "objects.json").read_text())
    t, n_img = build(df, objects)

    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(out / "distribution.csv", index=False)
    md = to_md(t, n_img)
    (out / "distribution.md").write_text(md, encoding="utf-8")
    (out / "distribution.tex").write_text(to_tex(t, n_img), encoding="utf-8")
    print(md)
    for k in ("delta left_*", "delta red_blue_lr"):
        print(f"Scostamento massimo, {k[6:]}:")
        for prop, g in t.groupby("property", sort=False):
            r = g.loc[g[k].abs().idxmax()]
            print(f"  {prop:9s} {r[k]:+.1f} punti ({r['value']})")
    print(f"\nScritti distribution.csv, .md e .tex in {out}")


if __name__ == "__main__":
    main()

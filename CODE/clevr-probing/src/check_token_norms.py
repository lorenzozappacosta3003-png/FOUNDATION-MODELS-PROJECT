"""Controllo degli artefatti (step 2): istogrammi delle norme dei token-patch e regola scritta in anticipo.

    python -m src.check_token_norms
La regola sta in config.yaml (extract.artifact_rule) e va scritta PRIMA di guardare gli istogrammi:
la regola scatta se piu' del x_pct% dei token dell'immagine reale ha norma > k volte la mediana.
Se scatta: estrarre anche dinov2reg (python -m src.extract --models dinov2reg) prima di lasciare lo step 2;
l'ablazione "± registers" diventa obbligatoria.
Non e' un probe: si puo' eseguire prima del pitch.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config, work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--res", default="low")
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    rule = cfg["extract"].get("artifact_rule") or {}
    k, x_pct = rule.get("k"), rule.get("x_pct")

    base = work(cfg, "features")
    found = []
    for mdir in sorted(p for p in base.iterdir() if (p / a.res / "meta.json").exists()):
        meta = json.loads((mdir / a.res / "meta.json").read_text())
        for l in meta.get("norm_layers", []):
            f = mdir / a.res / f"tokennorms_L{l}.npy"
            if f.exists():
                found.append((mdir.name, l, np.load(f).ravel()))
    if not found:
        raise SystemExit(f"nessun file tokennorms_L*.npy in {base}/*/{a.res}: eseguire prima src.extract")

    rows = []
    fig, axes = plt.subplots(len(found), 1, figsize=(7, 1.8 * len(found)), constrained_layout=True, squeeze=False)
    for ax, (model, l, v) in zip(axes[:, 0], found):
        med = float(np.median(v))
        r = {"model": model, "layer": l, "median": med, "p99": float(np.quantile(v, 0.99)), "max": float(v.max()),
             "max_over_median": float(v.max() / med)}
        if k is not None and x_pct is not None:
            share = float((v > k * med).mean() * 100)
            r[f"pct_above_{k}x_median"] = share
            r["rule_fires"] = share > x_pct
        rows.append(r)
        ax.hist(v, bins=100, log=True)
        if k is not None:
            ax.axvline(k * med, color="red", lw=1)
        ax.set_title(f"{model} layer {l}  (mediana {med:.1f})", fontsize=9)
    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "token_norms.png", dpi=150)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(out / "token_norms.csv", index=False)
    print(t.to_string(index=False))
    if k is None or x_pct is None:
        print("\nextract.artifact_rule non impostata: scriverla in config.yaml PRIMA di guardare token_norms.png.")
    elif t.rule_fires.any():
        print("\nLa regola scatta: estrarre anche dinov2reg prima di lasciare lo step 2; ablazione registers obbligatoria.")
    else:
        print("\nLa regola non scatta: ablazione registers facoltativa.")


if __name__ == "__main__":
    main()

"""Gate (step 3): linear probe alla configurazione principale su TUTTI i task di A e B, confronto con le soglie
scritte in anticipo in config.yaml. Si esegue PRIMA della valutazione principale.

    python -m src.gate
Tre esiti per task:
    tenere              -> task usabile come risultato principale
    non_principale      -> una baseline (ViT casuale o pixel) supera gate.trivial_baseline_nba: si riporta, ma
                           non e' una conclusione principale
    cambiare            -> tutti gli encoder addestrati sono sotto gate.too_hard_max_nba: troppo difficile
Se un task va cambiato: si rivedono le ETICHETTE (src/labels.py), le feature NON si ri-estraggono.
Annotare decisioni e numeri in notes/gate.md.
"""
import argparse
import sys

import pandas as pd

from .common import gate_tasks, load_config, work
from .evaluate import load_key, main_key, probe_oof
from .labels import load_labels
from .stats import nba

BASELINES = ("randvit", "pixels")


def run_gate(cfg) -> pd.DataFrame:
    g = cfg["gate"]
    _, y, folds = load_labels(cfg)
    models = cfg["eval"]["main_models"]
    tasks = gate_tasks()
    res = {t: {} for t in tasks}
    for model in models:
        key, resname = main_key(cfg, model)
        X = load_key(cfg, model, resname, key)
        print(f"[gate] {model}: {key} @ {resname}")
        for task in tasks:
            valid = folds[task] >= 0
            pred = probe_oof(X, y[task], folds[task], cfg["eval"]["probe"], cfg["seed"])
            res[task][model] = nba(y[task][valid], pred[valid])[0]

    rows = []
    for task in tasks:
        d = pd.Series(res[task])
        enc = d.drop(list(BASELINES), errors="ignore")
        base = d.reindex([m for m in BASELINES if m in d.index])
        if enc.max() <= g["too_hard_max_nba"]:
            dec = "cambiare"
            why = f"miglior encoder {enc.idxmax()} = {enc.max():.2f} <= {g['too_hard_max_nba']}"
        elif len(base) and base.max() >= g["trivial_baseline_nba"]:
            dec = "non_principale"
            why = f"baseline {base.idxmax()} = {base.max():.2f} >= {g['trivial_baseline_nba']}"
        else:
            dec, why = "tenere", ""
        rows.append({"task": task, **{m: round(v, 3) for m, v in d.items()}, "decisione": dec, "motivo": why})
    t = pd.DataFrame(rows)
    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "gate.csv", index=False)
    print(t.to_string(index=False))
    print(f"\nScritto {out / 'gate.csv'}. Annotare decisioni e motivi in notes/gate.md.")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--force", action="store_true", help="ignora pitch_done (solo per test)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    if not cfg.get("pitch_done") and not a.force:
        sys.exit("pitch_done: false -> il gate e' un probe: si esegue solo dopo il pitch e dopo aver committato "
                 "config.yaml con le soglie.")
    run_gate(cfg)


if __name__ == "__main__":
    main()

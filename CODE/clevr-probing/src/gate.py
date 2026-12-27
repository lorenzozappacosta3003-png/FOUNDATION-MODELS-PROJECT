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
from .stats import nba, bootstrap_ci

BASELINES = ("randvit", "pixels")



def run_gate(cfg) -> pd.DataFrame:
    g = cfg["gate"]
    _, y, folds = load_labels(cfg)
    models = cfg["eval"]["main_models"]
    tasks = gate_tasks()
    res = {t: {} for t in tasks}
    predictions = {t: {} for t in tasks}
    for model in models:
        key, resname = main_key(cfg, model)
        X = load_key(cfg, model, resname, key)
        print(f"[gate] {model}: {key} @ {resname}")
        for task_idx, task in enumerate(tasks):
            valid = folds[task] >= 0
            pred = probe_oof(
                X, y[task], folds[task],
                cfg["eval"]["probe"], cfg["seed"]
            )
            predictions[task][model] = pred
            nba_value, bacc = nba(
                y[task][valid],
                pred[valid]
            )
            ci_lo, ci_hi = bootstrap_ci(
                y[task][valid],
                pred[valid],
                B=cfg["eval"]["bootstrap"],
                seed=cfg["seed"] + task_idx
            )
            res[task][model] = {
                "nba": nba_value,
                "bacc": bacc,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi
            }
    rows = []
    for task in tasks:
        d = res[task]
        encoders = {
            m: d[m] for m in d
            if m not in BASELINES
        }
        baselines = {
            m: d[m] for m in d
            if m in BASELINES
        }
        best_encoder = max(
            encoders,
            key=lambda m: encoders[m]["nba"]
        )
        best_baseline = max(
            baselines,
            key=lambda m: baselines[m]["nba"]
        )
        encoder_nba = encoders[best_encoder]["nba"]
        encoder_ci = encoders[best_encoder]["ci_hi"]
        baseline_nba = baselines[best_baseline]["nba"]
        gap = encoder_nba - baseline_nba
        all_encoders_too_hard = all(
            encoders[m]["ci_hi"] <= g["too_hard_max_ci_upper"]
            for m in encoders
        )
        if all_encoders_too_hard:
            decision = "cambiare"
            reason = "Upper CI di tutti gli encoder sotto la soglia"
        elif baseline_nba >= g["trivial_baseline_nba"]:
            decision = "non_principale"
            reason = "Baseline troppo elevata"
        else:
            decision = "tenere"
            reason = ""
        if any(
            d[m]["nba"] >= g["saturation_warning_nba"]
            for m in d
        ):
            print(
                f"[WARNING] {task}: risultato superiore a "
                f"{g['saturation_warning_nba']}"
            )
        row_data = {
            "task": task,
            "best_encoder": best_encoder,
            "best_encoder_nba": encoder_nba,
            "best_encoder_ci_lo": encoders[best_encoder]["ci_lo"],
            "best_encoder_ci_hi": encoder_ci,
            "best_baseline": best_baseline,
            "best_baseline_nba": baseline_nba,
            "encoder_minus_baseline_gap": gap,
            "decisione": decision,
            "motivo": reason
        }
        for model in d:
            row_data[model] = d[model]["nba"]
            row_data[f"{model}_ci_lo"] = d[model]["ci_lo"]
            row_data[f"{model}_ci_hi"] = d[model]["ci_hi"]
        rows.append(row_data)
    result = pd.DataFrame(rows)
    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "gate.csv", index=False)
    print(result.to_string(index=False))
    print(f"\nScritto {out / 'gate.csv'}.")
    return result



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

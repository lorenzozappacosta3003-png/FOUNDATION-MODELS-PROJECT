"""Resumable version of `python -m src.evaluate --stage ablation`.

Same configurations, same functions and same output file (work/results/metrics_ablation.csv) as run_ablation in
src/evaluate.py. The only difference: every (configuration, task) is saved as soon as it is done, so models can run
as separate jobs and a job killed by the time limit continues from where it stopped.

    python scripts/ablation_parts.py --models clip     # run (or continue) one model
    python scripts/ablation_parts.py --status          # how much is done
    python scripts/ablation_parts.py --merge           # write metrics_ablation.csv once everything is done

Run from CODE/clevr-probing with PYTHONPATH=. ; if config.yaml changes, delete work/results/ablation_parts first.
"""
import argparse
import os
import sys
import time

import pandas as pd

from src.common import feat_dir, load_config, option_tasks, work
from src.evaluate import ablation_configs, eval_features, load_key, load_meta, resolve_key
from src.labels import load_labels


def model_configs(cfg, model):
    """(res, key) of one model, in the same order as run_ablation."""
    ev, out = cfg["eval"], []
    for token, frac, res in ablation_configs(cfg):
        key = resolve_key(load_meta(cfg, model, res), token, frac)
        if key is not None and (res, key) not in out:
            out.append((res, key))
    if ev["ablation"].get("include_spatial", False):
        res = ev["main"]["res"]
        for key in load_meta(cfg, model, res)["keys"]:
            if key.startswith("spatial") and (res, key) not in out:
                out.append((res, key))
    return out


def part_path(cfg, model, res, key, task):
    return work(cfg, "results", "ablation_parts", f"{model}__{res}__{key}__{task}.csv")


def run_model(cfg, model):
    df, y, folds = load_labels(cfg)
    images = df["image"].tolist()
    for res, key in model_configs(cfg, model):
        todo = [t for t in option_tasks(cfg) if not part_path(cfg, model, res, key, t).exists()]
        if not todo:
            print(f"[skip] {model} {key} @ {res}: already done")
            continue
        if (feat_dir(cfg, model, res) / "images.txt").read_text().splitlines() != images:
            sys.exit(f"image order of {model}/{res} does not match labels.csv")
        X = load_key(cfg, model, res, key)
        for task in todo:
            t0 = time.time()
            rows = eval_features(cfg, model, res, key, X, y, folds, [task], ["probe"])
            p = part_path(cfg, model, res, key, task)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, p)
            print(f"[done] {model} {key} @ {res} {task}: {time.time() - t0:.0f} s")


def all_parts(cfg):
    return [part_path(cfg, m, res, key, t) for m in cfg["eval"]["ablation_models"]
            for res, key in model_configs(cfg, m) for t in option_tasks(cfg)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if not cfg.get("pitch_done"):
        sys.exit("pitch_done is false in config.yaml")
    for m in a.models:
        run_model(cfg, m)
    if a.status or a.merge:
        parts = all_parts(cfg)
        missing = [p for p in parts if not p.exists()]
        for m in cfg["eval"]["ablation_models"]:
            mine = [p for p in parts if p.name.startswith(m + "__")]
            print(f"{m}: {sum(p.exists() for p in mine)}/{len(mine)}")
        if a.merge:
            if missing:
                sys.exit(f"{len(missing)} parts still missing, nothing written")
            d = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in parts], ignore_index=True)
            out = work(cfg, "results", "metrics_ablation.csv")
            d.to_csv(out, index=False)
            print(f"written {out} ({len(d)} rows)")


if __name__ == "__main__":
    main()

"""Valutazione (step 4 e 5): linear probe, k-NN, zero-shot, nBA, CI bootstrap, test appaiati con Holm.

    python -m src.evaluate --stage main        # step 4: heatmap principale + gap zero-shot
    python -m src.evaluate --stage ablation    # step 5: token / layer / risoluzione / registers
Si esegue DOPO il gate (python -m src.gate). Usa i task dell'opzione scelta (eval.task_option, A o B).
RIFIUTA di partire se config.yaml ha pitch_done: false (regola del WORKFLOW), salvo --force (solo per test).
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

from .common import feat_dir, load_config, option_tasks, work
from .labels import load_labels
from .stats import bootstrap_ci, holm, nba, paired_bootstrap


# ---------------------------------------------------------------- feature
def load_meta(cfg, model, resname):
    return json.loads((feat_dir(cfg, model, resname) / "meta.json").read_text())


def load_key(cfg, model, resname, key):
    X = np.load(feat_dir(cfg, model, resname) / f"{key}.npy").astype(np.float32)
    # bande verticali estratte prima della correzione in extract.py: [N, bande, D] -> [N, bande * D]
    return X.reshape(len(X), -1) if X.ndim > 2 else X


def load_embed(cfg, model):
    """Embedding usato dallo zero-shot: CLIP -> embed.npy; SigLIP -> pooled.npy (per SigLIP coincidono)."""
    meta = load_meta(cfg, model, "low")
    return load_key(cfg, model, "low", "embed" if "embed" in meta["keys"] else "pooled")


def resolve_key(meta, token, frac):
    """token in {patchmean, cls} + frazione di profondita' -> nome file; pooled/embed/pixels restano invariati.

    frac = "penultimate" chiede esattamente il layer n_layers-1: se non e' stato estratto ritorna None
    (la configurazione si salta), senza ripiegare sul layer piu' vicino.
    """
    if token in ("pooled", "embed", "pixels"):
        return token if token in meta["keys"] else None
    if not meta["layers"]:
        return None
    if frac == "penultimate":
        layer = meta["n_layers"] - 1
    else:
        layer = min(meta["layers"], key=lambda l: abs(l - frac * meta["n_layers"]))
    key = f"{token}_L{layer}"
    return key if key in meta["keys"] else None


def main_key(cfg, model):
    """Chiave e risoluzione della configurazione principale per un modello."""
    m = cfg["eval"]["main"]
    resname = m["res"]
    meta = load_meta(cfg, model, resname)
    if meta["kind"] == "pixels":
        return "pixels", resname
    return resolve_key(meta, m["token"], m["layer_frac"]), resname


# ---------------------------------------------------------------- metodi
def probe_oof(X, y, fold, pc, seed=0):
    pred = np.full(len(y), -1)
    for f in np.unique(fold[fold >= 0]):
        tr, te = (fold >= 0) & (fold != f), fold == f
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegressionCV(
            Cs=pc["C_grid"], cv=StratifiedKFold(pc["inner_cv"], shuffle=True, random_state=seed),
            scoring="balanced_accuracy", max_iter=pc["max_iter"], class_weight="balanced", n_jobs=pc["n_jobs"])
        clf.fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    return pred


def knn_oof(X, y, fold, k):
    pred = np.full(len(y), -1)
    for f in np.unique(fold[fold >= 0]):
        tr, te = (fold >= 0) & (fold != f), fold == f
        sc = StandardScaler().fit(X[tr])           # stessa scalatura del probe
        A, B = normalize(sc.transform(X[tr])), normalize(sc.transform(X[te]))
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", algorithm="brute")
        pred[te] = knn.fit(A, y[tr]).predict(B)
    return pred


def zeroshot_pred(embed, text):
    e = embed / np.linalg.norm(embed, axis=1, keepdims=True)
    return np.argmax(e @ text.T, axis=1)


# ---------------------------------------------------------------- riga di risultati
def row(model, resname, key, task, method, y, pred, valid, B, seed):
    yv, pv = y[valid], pred[valid]
    n, bacc = nba(yv, pv)
    lo, hi = bootstrap_ci(yv, pv, B=B, seed=seed)
    return dict(model=model, res=resname, key=key, task=task, method=method, nba=n, ci_lo=lo, ci_hi=hi,
                bacc=bacc, n=int(valid.sum()), K=int(len(np.unique(yv))))


def eval_features(cfg, model, resname, key, X, y, folds, tasks, methods, oof_store=None, key_label=None):
    ev, rows = cfg["eval"], []
    for task in tasks:
        valid = folds[task] >= 0
        for method in methods:
            if method == "probe":
                pred = probe_oof(X, y[task], folds[task], ev["probe"], cfg["seed"])
            elif method == "knn":
                pred = knn_oof(X, y[task], folds[task], ev["knn_k"])
            else:
                continue
            rows.append(row(model, resname, key_label or key, task, method, y[task], pred, valid, ev["bootstrap"],
                            cfg["seed"]))
            if oof_store is not None:
                oof_store[f"{model}__{task}__{method}"] = pred
    return rows


# ---------------------------------------------------------------- stage: main
def run_main(cfg):
    df, y, folds = load_labels(cfg)
    ev = cfg["eval"]
    tasks = option_tasks(cfg)
    for model in ev["main_models"]:
        key, resname = main_key(cfg, model)
        X = load_key(cfg, model, resname, key)
        feature_images = (
            feat_dir(cfg, model, resname) / "images.txt"
        ).read_text().splitlines()
        label_images = df["image"].tolist()
        if feature_images != label_images:
            raise ValueError(
                f"Ordine delle immagini non coerente per {model}"
            )
        if len(X) != len(y[tasks[0]]):
            raise ValueError(
                f"Numero di feature non coerente per {model}"
            )
    extra = [t for t in ev.get("extra_tasks", []) if t not in tasks]
    rows, oof = [], {}
    for model in ev["main_models"]:
        key, resname = main_key(cfg, model)
        X = load_key(cfg, model, resname, key)
        print(f"[main] {model}: {key} @ {resname} {X.shape}")
        rows += eval_features(cfg, model, resname, key, X, y, folds, tasks + extra, ["probe", "knn"], oof)

        meta = load_meta(cfg, model, resname)
        if meta["kind"] in ("clip", "siglip"):
            # (a) probe sullo STESSO embedding usato dallo zero-shot
            E = load_embed(cfg, model)
            rows += eval_features(cfg, model, "low", "embed", E, y, folds, tasks + extra, ["probe"], key_label="embed")
            # (b) zero-shot con prompt ensembling (non addestra niente: tutte le immagini valide)
            te = np.load(work(cfg, "features", model, "text_embeds.npz"))
            for task in tasks + extra:
                valid = folds[task] >= 0
                pred = zeroshot_pred(E, te[task])
                rows.append(row(model, "low", "embed", task, "zeroshot", y[task], pred, valid,
                                ev["bootstrap"], cfg["seed"]))
    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "metrics_main.csv", index=False)
    np.savez(out / "oof_main.npz", **oof)

    # confronti appaiati: solo le coppie di eval.holm_pairs x i task dell'opzione scelta, Holm su questa famiglia
    comps = []
    for task in tasks:
        valid = folds[task] >= 0
        for a, b in ev["holm_pairs"]:
            d, p = paired_bootstrap(y[task][valid], oof[f"{a}__{task}__probe"][valid],
                                    oof[f"{b}__{task}__probe"][valid], B=ev["bootstrap"], seed=cfg["seed"])
            comps.append(dict(task=task, model_a=a, model_b=b, diff_nba=d, p=p))
    cdf = pd.DataFrame(comps)
    cdf["p_holm"] = holm(cdf["p"].to_numpy())
    cdf["n_tests"] = len(cdf)
    cdf.to_csv(out / "paired_main.csv", index=False)
    min_p = 2 / (ev["bootstrap"] + 1)
    if min_p * len(cdf) > 0.05:
        print(f"ATTENZIONE: con {ev['bootstrap']} ricampionamenti e {len(cdf)} test, nessun test puo' superare Holm "
              f"(p minimo {min_p:.4f} > 0.05/{len(cdf)}). Aumentare eval.bootstrap.")
    print(f"[main] scritto {out}/metrics_main.csv, paired_main.csv, oof_main.npz")


# ---------------------------------------------------------------- stage: ablation
def ablation_configs(cfg):
    """Ablazioni a un fattore alla volta, partendo dalla configurazione principale (+ CLS a ogni layer)."""
    ab, m = cfg["eval"]["ablation"], cfg["eval"]["main"]
    cfgs = {(m["token"], m["layer_frac"], m["res"])}
    cfgs |= {(t, m["layer_frac"], m["res"]) for t in ab["tokens"]}
    cfgs |= {(m["token"], f, m["res"]) for f in ab["layer_fracs"]}
    cfgs |= {("cls", f, m["res"]) for f in ab["layer_fracs"]}
    cfgs |= {(m["token"], m["layer_frac"], r) for r in ab["res"]}
    return sorted(cfgs, key=str)          # str: layer_frac puo' essere un numero o "penultimate"


def run_ablation(cfg):
    df, y, folds = load_labels(cfg)
    ev = cfg["eval"]
    tasks = option_tasks(cfg)
    rows, seen = [], set()
    for model in ev["ablation_models"]:
        for token, frac, resname in ablation_configs(cfg):
            try:
                meta = load_meta(cfg, model, resname)
            except FileNotFoundError:
                continue
            key = resolve_key(meta, token, frac)
            if key is None or (model, resname, key) in seen:
                continue
            seen.add((model, resname, key))
            X = load_key(cfg, model, resname, key)
            print(f"[ablation] {model}: {key} @ {resname}")
            rows += eval_features(cfg, model, resname, key, X, y, folds, tasks, ["probe"])
        if ev["ablation"].get("include_spatial", False):
            try:
                meta = load_meta(cfg, model, ev["main"]["res"])
            except FileNotFoundError:      # modello non estratto (es. dinov2reg): si salta, come sopra
                print(f"[ablation] {model}: feature assenti, saltato")
                continue
            spatial_keys = [
                k for k in meta["keys"]
                if k.startswith("spatial")
            ]
            for key in spatial_keys:
                if (model, ev["main"]["res"], key) in seen:
                    continue
                seen.add((model, ev["main"]["res"], key))
                X = load_key(
                    cfg, model, ev["main"]["res"], key
                )
                print(f"[ablation] {model}: {key}")
                rows += eval_features(
                    cfg,
                    model,
                    ev["main"]["res"],
                    key,
                    X,
                    y,
                    folds,
                    tasks,
                    ["probe"]
                )
    out = work(cfg, "results")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "metrics_ablation.csv", index=False)
    print(f"[ablation] scritto {out}/metrics_ablation.csv (solo CI, nessun test)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--stage", choices=["main", "ablation", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="ignora pitch_done (solo per test)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    if not cfg.get("pitch_done") and not a.force:
        sys.exit("pitch_done: false -> nessun probe prima del pitch. Dopo il pitch committa la config e metti pitch_done: true.")
    if a.stage in ("main", "all"):
        run_main(cfg)
    if a.stage in ("ablation", "all"):
        run_ablation(cfg)


if __name__ == "__main__":
    main()

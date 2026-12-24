"""nBA, bootstrap, bootstrap appaiato, correzione di Holm.

Il bootstrap ricampiona le immagini con reinserimento. Per la balanced accuracy contano solo i conteggi per
(classe, corretto/sbagliato), che dopo il ricampionamento seguono esattamente una multinomiale: si estraggono
quindi i conteggi in blocco, B ricampionamenti alla volta (identico al ricampionamento degli indici, molto piu'
veloce: 10.000 ricampionamenti costano pochi millisecondi).
"""
import numpy as np


def _compact(y):
    """Rimappa le classi presenti in 0..K-1."""
    cls = np.unique(y)
    m = {c: i for i, c in enumerate(cls)}
    return np.array([m[c] for c in y]), cls


def _encode(p, cls):
    pc = np.searchsorted(cls, p, side="left")
    return np.where(np.isin(p, cls), pc, -1)


def nba(y, p):
    """Balanced accuracy normalizzata: 0 = caso, 1 = perfetto. y, p: interi sulle stesse classi."""
    cls = np.unique(y)
    rec = [(p[y == c] == c).mean() for c in cls]
    bacc = float(np.mean(rec))
    ch = 1.0 / len(cls)
    return (bacc - ch) / (1 - ch), bacc


def _nba_counts(tot, hit):
    """nBA per riga da conteggi [B, K]; le classi assenti nel ricampionamento non contano."""
    ok = tot > 0
    k = ok.sum(1)
    rec = np.where(ok, hit / np.maximum(tot, 1), 0.0)
    bacc = rec.sum(1) / np.maximum(k, 1)
    ch = 1.0 / np.maximum(k, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 1, (bacc - ch) / (1 - ch), np.nan)


def _resample(cells, ncell, B, seed):
    n = len(cells)
    p = np.bincount(cells, minlength=ncell) / n
    return np.random.default_rng(seed).multinomial(n, p, size=B)


def bootstrap_ci(y, p, B=10000, seed=0, alpha=0.05):
    yc, cls = _compact(y)
    K = len(cls)
    correct = (_encode(p, cls) == yc).astype(int)
    c = _resample(yc * 2 + correct, 2 * K, B, seed).reshape(B, K, 2)
    bs = _nba_counts(c.sum(2), c[:, :, 1])
    return float(np.nanquantile(bs, alpha / 2)), float(np.nanquantile(bs, 1 - alpha / 2))


def paired_bootstrap(y, p_a, p_b, B=10000, seed=0):
    """Stessi ricampionamenti per A e B. Ritorna (differenza nBA A-B, p-value a due code).

    p = 2 * min(quota di differenze <= 0, quota >= 0), con (conteggio + 1) / (B + 1).
    Con B ricampionamenti il p minimo e' circa 2 / (B + 1): B deve essere abbastanza grande per la famiglia di Holm.
    """
    yc, cls = _compact(y)
    K = len(cls)
    ca = (_encode(p_a, cls) == yc).astype(int)
    cb = (_encode(p_b, cls) == yc).astype(int)
    c = _resample(yc * 4 + 2 * ca + cb, 4 * K, B, seed).reshape(B, K, 4)
    tot = c.sum(2)
    d = _nba_counts(tot, c[:, :, 2] + c[:, :, 3]) - _nba_counts(tot, c[:, :, 1] + c[:, :, 3])
    d = d[~np.isnan(d)]
    n = len(d)
    p = 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1))
    return float(nba(y, p_a)[0] - nba(y, p_b)[0]), float(min(1.0, p))


def holm(pvals):
    """Correzione di Holm-Bonferroni; ritorna p aggiustati nello stesso ordine."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

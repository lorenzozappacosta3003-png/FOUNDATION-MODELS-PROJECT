"""Costanti, task e utilita' comuni."""
import copy
from pathlib import Path

import yaml

COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
SIZES = ["small", "large"]
MATERIALS = ["rubber", "metal"]

# task -> lista ordinata delle classi (l'indice nella lista e' l'etichetta intera)
TASKS = {
    "count": [str(i) for i in range(3, 11)],
    "has_red": ["no", "yes"],
    "left_color": COLORS,
    "left_shape": SHAPES,
    "left_size": SIZES,
    "left_material": MATERIALS,
    "red_blue_lr": ["left", "right"],      # l'unico rosso e' a sinistra o a destra dell'unico blu
    # task extra, fuori dal WORKFLOW (facoltativi, mai nella famiglia di Holm)
    "has_cyl": ["no", "yes"],
    "red_center_lr": ["left", "right"],    # l'unico rosso rispetto al centro dell'immagine
}

# Opzioni di task del WORKFLOW (sezione 6.3 del piano): il gruppo ne sceglie UNA prima del pitch.
TASK_SETS = {
    "A": ["count", "has_red", "left_shape", "red_blue_lr"],
    "B": ["left_color", "left_shape", "left_size", "left_material", "count", "red_blue_lr"],
}
EXTRA_TASKS = ["has_cyl", "red_center_lr"]


def gate_tasks() -> list:
    """Tutti i task di A e di B, senza doppioni: il gate li controlla entrambi."""
    return list(dict.fromkeys(TASK_SETS["A"] + TASK_SETS["B"]))


def option_tasks(cfg: dict) -> list:
    """Task dell'opzione scelta in config.yaml (eval.task_option)."""
    opt = cfg["eval"].get("task_option")
    if opt not in TASK_SETS:
        raise SystemExit("eval.task_option deve essere 'A' o 'B': sceglierla PRIMA del pitch e committare config.yaml.")
    return TASK_SETS[opt]


def deep_update(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def load_config(path="config.yaml", preset=None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    p = preset or cfg.get("preset")
    if p:
        deep_update(cfg, cfg.get("presets", {}).get(p, {}))
    return cfg


def work(cfg: dict, *parts) -> Path:
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    return p


def feat_dir(cfg: dict, model: str, resname: str, smoke: bool = False) -> Path:
    return work(cfg, "features_smoke" if smoke else "features", model, resname)

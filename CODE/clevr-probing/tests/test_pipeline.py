import copy
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from src import evaluate, gate, labels, report
from src.common import TASK_SETS, TASKS, gate_tasks, load_config
from src.preprocess import object_patch, pad_color, real_patch_mask
from src.stats import bootstrap_ci, holm, nba, paired_bootstrap
from tests import synth

LAB = {"min_gap_px": 30, "pair_min_gap_px": 30, "center_margin_px": 20}


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    cfg = load_config("config.yaml", "base")
    cfg["paths"] = {"data_dir": str(root / "data"), "work_dir": str(root / "work")}
    cfg["eval"]["task_option"] = "B"
    cfg["eval"]["extra_tasks"] = ["has_red", "has_cyl"]
    cfg["eval"]["bootstrap"] = 150
    cfg["eval"]["probe"].update(C_grid=[0.01, 0.1, 1.0], inner_cv=3, max_iter=200, n_jobs=1)
    synth.make_clevr(root / "data", n=400)
    df = labels.build(cfg)
    _, y, _ = labels.load_labels(cfg)
    weak = 0.05
    strengths = {
        "clip":   {"has_red": 0.5, "has_cyl": 0.5, "left_shape": 0.35, "count": weak, "left_color": weak,
                   "left_size": weak, "left_material": weak, "red_blue_lr": weak},
        "siglip": {"has_red": 0.5, "has_cyl": 0.5, "left_shape": 0.30, "count": weak, "left_color": weak,
                   "left_size": weak, "left_material": weak, "red_blue_lr": weak},
        "dinov2": {"has_red": 0.5, "has_cyl": 0.5, "left_shape": 0.6, "count": 0.5, "left_color": 0.6,
                   "left_size": 0.6, "left_material": 0.6, "red_blue_lr": 0.6},
        "randvit": {}, "pixels": {},
    }
    strengths["dinov2reg"] = dict(strengths["dinov2"])
    synth.make_features(cfg, df, y, strengths)
    evaluate.run_main(cfg)
    evaluate.run_ablation(cfg)
    return cfg


def test_patch_mask_and_object_patch():
    assert real_patch_mask(16).sum() == 192 and real_patch_mask(16).shape == (256,)   # righe 2-13
    assert real_patch_mask(32).sum() == 704                                           # righe 5-26
    assert object_patch(0, 0, 16) == (2, 0)              # angolo in alto a sinistra dell'immagine reale
    assert object_patch(479, 319, 16) == (13, 15)        # angolo in basso a destra


def test_pad_color_is_corner_median():
    from PIL import Image
    img = Image.new("RGB", (480, 320), (90, 91, 92))
    assert pad_color(img) == (90, 91, 92)


def test_scene_record_rules():
    def obj(x, color="gray", shape="cube"):
        return {"pixel_coords": [x, 150, 10], "color": color, "shape": shape, "size": "large", "material": "metal"}
    # oggetto piu' a sinistra troppo vicino al secondo -> non valido; rosso a sinistra del blu
    r = labels.scene_record({"image_filename": "a.png",
                             "objects": [obj(100, "red"), obj(110), obj(300, "blue")]}, LAB)
    assert r["left_color"] is None and r["red_blue_lr"] == "left"
    # distacco sufficiente -> valido; rosso e blu troppo vicini -> scartato
    r = labels.scene_record({"image_filename": "b.png",
                             "objects": [obj(50, shape="sphere"), obj(200, "red"), obj(215, "blue")]}, LAB)
    assert r["left_shape"] == "sphere" and r["left_size"] == "large" and r["red_blue_lr"] is None
    # due rossi -> red_blue_lr non definito
    r = labels.scene_record({"image_filename": "c.png",
                             "objects": [obj(50, "red"), obj(200, "red"), obj(300, "blue")]}, LAB)
    assert r["red_blue_lr"] is None and r["has_red"] == "yes"


def test_labels_outputs(cfg):
    df, y, folds = labels.load_labels(cfg)
    wd = cfg["paths"]["work_dir"]
    assert (y["count"] >= 0).all()
    assert set(df["red_blue_lr"].dropna()) <= {"left", "right"}
    for t in TASKS:
        assert (folds[t] >= 0).sum() == (y[t] >= 0).sum()
        assert set(np.unique(folds[t][folds[t] >= 0])) == set(range(5))
    assert os.path.getsize(f"{wd}/filters.log") > 0
    op = pd.read_csv(f"{wd}/object_patches.csv")
    assert {"row16", "col16", "row32", "col32"} <= set(op.columns)
    assert set(gate_tasks()) == set(TASK_SETS["A"]) | set(TASK_SETS["B"])


def test_stats():
    y = np.repeat(np.arange(4), 50)
    assert nba(y, y)[0] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(nba(y, rng.integers(0, 4, len(y)))[0]) < 0.2
    d, p = paired_bootstrap(y, y, rng.integers(0, 4, len(y)), B=10000)
    assert d > 0.6 and p < 0.05 / 30                      # con 10.000 ricampionamenti si supera Holm anche a 30 test
    lo, hi = bootstrap_ci(y, y, B=200)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and (adj >= np.array([0.01, 0.04, 0.03])).all()


def test_main_results(cfg):
    m = pd.read_csv(f"{cfg['paths']['work_dir']}/results/metrics_main.csv")
    g = lambda model, task, method="probe", key=None: m[(m.model == model) & (m.task == task) & (m.method == method)
                                                        & ((m.key == key) if key else (m.key != "embed"))].nba.iloc[0]
    assert g("dinov2", "count") > g("randvit", "count") + 0.2
    assert g("dinov2", "left_color") > g("clip", "left_color") + 0.2
    assert g("clip", "has_red") > 0.3                      # task extra, valutato
    assert abs(g("randvit", "left_color")) < 0.15
    assert g("clip", "has_red", "zeroshot", "embed") > 0.2
    assert g("siglip", "left_shape", "probe", "embed") > 0.1
    assert g("clip", "has_red", "knn") > -0.1
    pr = pd.read_csv(f"{cfg['paths']['work_dir']}/results/paired_main.csv")
    assert len(pr) == len(cfg["eval"]["holm_pairs"]) * len(TASK_SETS["B"])   # famiglia di Holm
    assert set(pr.task) == set(TASK_SETS["B"])


def test_load_key_flattens_3d_spatial(cfg):
    raw = np.load(f"{cfg['paths']['work_dir']}/features/clip/low/spatial4_L12.npy")
    X = evaluate.load_key(cfg, "clip", "low", "spatial4_L12")
    assert raw.ndim == 3 and X.shape == (raw.shape[0], raw.shape[1] * raw.shape[2])
    assert np.array_equal(X[0], raw[0].reshape(-1))


def test_ablation_includes_spatial(cfg):
    a = pd.read_csv(f"{cfg['paths']['work_dir']}/results/metrics_ablation.csv")
    assert set(a[a.key == "spatial4_L12"].model) == set(cfg["eval"]["ablation_models"])


def test_ablation_skips_missing_model(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["paths"]["work_dir"] = str(tmp_path / "work")
    shutil.copytree(cfg["paths"]["work_dir"], c["paths"]["work_dir"])
    shutil.rmtree(tmp_path / "work" / "features" / "dinov2reg")
    c["eval"]["ablation_models"] = ["dinov2reg", "randvit"]
    evaluate.run_ablation(c)
    a = pd.read_csv(tmp_path / "work" / "results" / "metrics_ablation.csv")
    assert set(a.model) == {"randvit"}


def test_main_rejects_wrong_image_order(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["paths"]["work_dir"] = str(tmp_path / "work")
    shutil.copytree(cfg["paths"]["work_dir"], c["paths"]["work_dir"])
    p = tmp_path / "work" / "features" / "clip" / "low" / "images.txt"
    p.write_text("\n".join(reversed(p.read_text().splitlines())))
    with pytest.raises(ValueError, match="Ordine delle immagini"):
        evaluate.run_main(c)


def test_ablation_has_layers_and_res(cfg):
    a = pd.read_csv(f"{cfg['paths']['work_dir']}/results/metrics_ablation.csv")
    assert {"patchmean_L3", "patchmean_L12"} <= set(a.key)
    assert {"low", "high"} <= set(a.res)
    assert not a[(a.model == "siglip") & a.key.str.startswith("cls")].shape[0]   # SigLIP non ha CLS
    assert set(a.task) == set(TASK_SETS["B"])


def test_gate_and_report(cfg):
    t = gate.run_gate(cfg)
    assert set(t.task) == set(gate_tasks())
    assert set(t.decisione) <= {"tenere", "non_principale", "cambiare"}
    assert "encoder_minus_baseline_gap" in t.columns
    assert "best_encoder_ci_hi" in t.columns
    assert "best_encoder_ci_lo" in t.columns
    assert t["encoder_minus_baseline_gap"].notna().all()
    report.heatmap(cfg); report.gate_report(cfg); report.ablation_tables(cfg); report.zeroshot_gap(cfg)
    fc = report.failure_counts(cfg)
    assert set(fc.task) == set(TASK_SETS["B"])
    wd = cfg["paths"]["work_dir"]
    for f in ["heatmap_main.png", "table_main.tex", "table_tests.tex", "table_ablation.tex", "ablation_tables.md",
              "zeroshot_gap.md", "gate.csv", "failure_counts.csv", "gate_summary.csv", "table_gate.tex"]:
        assert os.path.getsize(f"{wd}/results/{f}") > 0
    report.failure_cases(cfg, "left_color", "clip", "dinov2")
    assert os.path.exists(f"{wd}/results/failures_left_color_clip_vs_dinov2.png")



def test_spatial_readout():
    import torch
    from src.extract import spatial_readout
    grid = 8
    dim = 16
    x = torch.zeros(2, grid * grid, dim)
    patches = x.reshape(2, grid, grid, dim)
    for col in range(grid):
        patches[:, :, col, :] = float(col)
    x = patches.reshape(2, grid * grid, dim)
    valid_mask = torch.ones(grid * grid, dtype=torch.bool)
    result = spatial_readout(
        x, grid, valid_mask, n_bands=4
    )
    assert result.shape == (2, 4, dim)
    flattened = result.flatten(start_dim=1)
    assert flattened.shape == (2, 4 * dim)
    expected = torch.tensor([0.5, 2.5, 4.5, 6.5])
    assert torch.allclose(
        result[0, :, 0], expected
    )

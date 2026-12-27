# Changes: original code vs. workflow-aligned code

**Date:** 21 November 2026
**Scope:** every file in `clevr-probing/` except `.venv/` and `work/`
**Original code:** backed up unchanged in `../clevr-probing_backup_2026-11-21/`
**Reference:** project workflow (plan, version 4, and the workflow diagram)

> These changes were made with AI assistance (Claude). Declare them in the AI Use appendix of the report.

---

## 1. Summary

The original code already followed most of the workflow: features extracted once, the same folds for every model,
nested CV, probes on the zero-shot embedding, and a `pitch_done` guard. The update brings the rest in line with the
workflow and fixes one bug that would have stopped the first real extraction run.

The most important changes:

1. **Statistics could never reach significance.** The original ran 60 paired tests (all 10 model pairs × 6 tasks)
   with 1,000 bootstrap resamples. The smallest possible p-value was 2/1001 ≈ 0.002, above Holm's first threshold of
   0.05/60 ≈ 0.0008, so no comparison could ever be significant. Now: 10,000 resamples and a Holm family of
   5 pairs × the tasks of the chosen option.
2. **Task sets now follow options A and B.** The original used its own task set, and its left/right task compared the
   red object with the image centre rather than with the blue object.
3. **The gate now runs before the main evaluation**, on every task of A and B, with three outcomes instead of
   pass/fail, and it is blocked before the pitch.
4. **Preprocessing is now identical for every model.** The original padded each model's images with that model's own
   mean colour.
5. **Bug fix:** the DataLoader's dataset class was defined inside a function and could not be pickled for worker
   processes (Windows, and Linux with Python 3.14). Any extraction with `num_workers > 0` would have crashed.

Size of the change: about 1,140 lines of Python before, about 1,550 after; 3 new files.

---

## 2. Changes by workflow step

| Step | Original | Updated |
|---|---|---|
| 1 · Tasks | `count`, `left_color`, `left_shape`, `red_lr` (single red object vs. image centre), controls `has_red`, `has_cyl` | Options **A** (`count`, `has_red`, `left_shape`, `red_blue_lr`) and **B** (`left_color`, `left_shape`, `left_size`, `left_material`, `count`, `red_blue_lr`). Labels for both are always built. `has_cyl` and `red_center_lr` (the old `red_lr`) are kept as optional extras outside the Holm family |
| 1 · Leftmost filter | Second object at least 10 px away | 30 px (one patch) |
| 1 · Left/right task | Single red object, left or right of the image centre (20 px margin) | `red_blue_lr`: exactly one red and one blue object, at least 30 px apart in x, labelled from image x (not CLEVR's 3D `relationships` field) |
| 1 · Filter log | Label counts only | `filters.log`: images surviving each filter per object count, at 15 and 30 px |
| 1 · Sanity check | None | `object_patches.csv` (patch of every object on the 16×16 and 32×32 grids) and a check for objects outside the real image |
| 1 · Padding | Colour = each model's normalisation mean (differs across models) | Colour = median of the image's four 10×10 px corners, identical for every model |
| 1 · Real-image mask | Patch kept if its centre is in the image: 160 patches at 16×16 | Patch kept if it overlaps the image: 192 at 16×16, 704 at 32×32 |
| 2 · Precision | float16 on GPU, features saved as float16 | float32 compute and storage (float16 only if `extract.dtype` asks for it) |
| 2 · Pixel baseline | 24×24 RGB | 32×32 RGB (3,072 dimensions) |
| 2 · Artifact check | max/median token-norm ratio at the last layer, saved per image and summarised in the log; no rule set in advance | Real-image token norms saved at the middle and last layer for the first 1,000 images; new `src/check_token_norms.py` plots histograms and applies a rule written in advance (`extract.artifact_rule`) |
| 2 · DINOv2 + registers | Always extracted | Extracted only if the artifact rule fires |
| 2 · SigLIP embedding | Saved twice (`embed.npy` equals `pooled.npy`) | Not saved again; the evaluation uses `pooled.npy` |
| 3 · Gate | Ran **after** the main evaluation, read its results, PASS/FAIL, no `pitch_done` guard | Runs **before** the main evaluation, trains its own probes on every task of A and B, three outcomes (`tenere` / `non_principale` / `cambiare`), blocked while `pitch_done: false`, writes `results/gate.csv` |
| 4 · Bootstrap | 1,000 resamples | 10,000 resamples, vectorised (see section 4) |
| 4 · Holm family | All 10 model pairs × 6 tasks = 60 tests | `eval.holm_pairs` (5 pairs) × tasks of the chosen option; a warning is printed if the resample count is too small for the family |
| 4 · Probe grid | C in 5 values from 1e-4 to 1, `max_iter` 300 | 7 values from 1e-4 to 1e2, `max_iter` 1000 |
| 5 · Ablations | Over the old main tasks | Over the chosen option's tasks; CIs only, no tests |
| 6 · Report | Markdown tables, PNG heatmap | Adds LaTeX tables (`table_main.tex`, `table_tests.tex`, `table_ablation.tex`), a PDF heatmap and `failure_counts.csv` (A wrong / B right and the reverse, per task) |
| Repo | No cluster scripts | `scripts/extract.sbatch` (one GPU job per model) and `scripts/probes.sbatch` (CPU jobs) |

---

## 3. Run order

**Original**

```
labels → extract (all models, incl. dinov2reg) → evaluate main → gate → evaluate ablation → report
```

**Updated**

```
before the pitch:  labels → extract --smoke → extract low → extract high → check_token_norms
                   (+ extract dinov2reg if the artifact rule fires)
after the pitch:   gate → evaluate main → evaluate ablation → report
```

Steps before the pitch produce no task results. The gate and the evaluation refuse to run while `pitch_done: false`.

---

## 4. File-by-file changes

| File | Lines (+/−) | What changed |
|---|---|---|
| `src/common.py` | +28 / −2 | New `SIZES`, `MATERIALS`, task sets `TASK_SETS` (A, B), `EXTRA_TASKS`, `gate_tasks()`, `option_tasks()` |
| `src/preprocess.py` | +38 / −11 | `pad_color()` (corner median), `pad_square()`, overlap-based `real_patch_mask()`, new `object_patch()` |
| `src/labels.py` | +98 / −21 | Rules for all A and B tasks, `red_blue_lr`, new columns (`n_objects`, `blue_idx`, gap sizes), `filters.log`, `object_patches.csv`, outside-frame check |
| `src/models.py` | +3 / −2 | Precision taken from config (float32 by default) |
| `src/extract.py` | +63 / −30 | Module-level `ImageDS` (bug fix), float32, token norms per layer, NaN/Inf check, SigLIP embedding not duplicated, `dinov2reg` no longer extracted by default |
| `src/check_token_norms.py` | new, 74 lines | Token-norm histograms and the pre-registered artifact rule |
| `src/stats.py` | +50 / −33 | Vectorised bootstrap: resampling images with replacement makes the (class, correct) counts multinomial, so all resamples are drawn at once. Same results as resampling indices, much faster; the p-value formula is unchanged |
| `src/evaluate.py` | +36 / −23 | Chosen option's tasks, extra tasks without tests, Holm family from `eval.holm_pairs`, SigLIP embedding = pooled, warning when resamples are too few |
| `src/gate.py` | +59 / −23 | Rewritten: runs its own probes on A ∪ B, three outcomes, `pitch_done` guard, `gate.csv` |
| `src/prompts.py` | +33 / −25 | Prompts for `left_size`, `left_material`, `red_blue_lr`; `red_lr` renamed `red_center_lr` |
| `src/report.py` | +65 / −15 | Option-aware tasks, same padding in failure images, target objects for the new tasks, `failure_counts`, LaTeX tables, PDF heatmap |
| `config.yaml` | +37 / −19 | See section 5 |
| `requirements.txt` | +2 / −1 | `scikit-learn>=1.4,<1.10` (avoids upcoming API changes) and `jinja2` (LaTeX export) |
| `run_all.sh` | +10 / −7 | New run order (section 3) |
| `README.md` | +68 / −47 | Rewritten for the new tasks, run order and statistics (still in Italian) |
| `scripts/*.sbatch` | new | SLURM templates; partition still `CHANGE_ME` |
| `tests/test_pipeline.py` | +72 / −26 | 6 → 8 tests: mask counts, padding colour, labelling rules, Holm family size, gate outcomes, new report files |
| `tests/synth.py` | +2 / −2 | Pixel features in float32 at 32×32 |

---

## 5. Configuration changes (`config.yaml`)

| Key | Original | Updated |
|---|---|---|
| `labels.min_gap_px` | 10 | 30 |
| `labels.pair_min_gap_px` | — | 30 |
| `labels.log_thresholds_px` | — | [15, 30] |
| `labels.center_margin_px` | 20 (main task) | 20 (extra task `red_center_lr` only) |
| `extract.dtype`, `extract.save_dtype` | — (float16 on GPU) | float32 |
| `extract.tokennorm_n` | — | 1000 |
| `extract.artifact_rule` | — | `{k: null, x_pct: null}`, to be set by the group |
| `models.pixels.res.low` | 24 | 32 |
| `eval.main_tasks`, `eval.control_tasks` | fixed lists | removed |
| `eval.task_option` | — | `null`, to be set to A or B by the group |
| `eval.extra_tasks` | — | `[]` |
| `eval.probe.C_grid` | 1e-4 … 1 (5 values) | 1e-4 … 1e2 (7 values) |
| `eval.probe.max_iter` | 300 | 1000 |
| `eval.bootstrap` | 1000 | 10000 |
| `eval.holm_pairs` | — (all pairs) | 5 pairs |
| `gate` | `floor_best_nba_min` 0.10, `ceiling_baseline_nba_max` 0.70, `saturation_all_nba_min` 0.95 | `too_hard_max_nba` 0.10, `trivial_baseline_nba` 0.90 (example values from the plan) |

---

## 6. New and changed outputs

| Output | Status |
|---|---|
| `work/object_patches.csv`, `work/filters.log` | new |
| `work/labels.csv` | new columns: `n_objects`, `left_size`, `left_material`, `red_blue_lr`, `red_center_lr`, `blue_idx`, `left_gap_px`, `red_blue_gap_px`; `red_lr` removed |
| `features/<model>/<res>/tokennorms_L<l>.npy` | new |
| `features/siglip/low/embed.npy` | no longer written |
| `meta.json` | new fields: `norm_layers`, `dtype` |
| `results/gate.csv`, `results/token_norms.png`, `results/token_norms.csv` | new |
| `results/heatmap_main.pdf`, `table_main.tex`, `table_tests.tex`, `table_ablation.tex`, `failure_counts.csv` | new |
| `results/paired_main.csv` | new column `n_tests`; only the Holm family |

Features extracted with the original code cannot be reused: the padding colour and precision changed.

---

## 7. Verification

| Check | Result |
|---|---|
| `pytest tests` (synthetic CLEVR and synthetic features, no GPU) | 8 passed, about 3 minutes |
| Extraction on 64 synthetic CLEVR images on the GPU (random ViT at 224 and 448, pixels), with 2 DataLoader workers | Works: float32 files for 4 layers + CLS + pooled; token norms over 192 patches at 224 and 704 at 448; pixel features of 3,072 dimensions; `check_token_norms` applies the rule |
| Real CLEVR data and pretrained CLIP, SigLIP, DINOv2 checkpoints | **Not tested yet** (not downloaded). Run `python -m src.extract --smoke` first |

---

## 8. Decisions left to the group

Fill these in `config.yaml`, commit, then set `pitch_done: true`:

1. `eval.task_option`: A or B (the evaluation refuses to run while it is `null`).
2. `extract.artifact_rule`: `k` and `x_pct`, written before looking at the token-norm histograms.
3. `gate` thresholds and `eval.main` (main configuration): currently example values from the plan.

---

## 9. Reverting

The original code is unchanged in `../clevr-probing_backup_2026-11-21/` (README, config, requirements, run script,
`src/`, `tests/`). The folder is not a git repository, so that backup is the only copy of the old version.

---

## 10. Changes of 26-27 December 2026

> Also made with AI assistance (Claude). Declare them in the AI Use appendix.

| File | What changed |
|---|---|
| `src/models.py` | SigLIP text: no `attention_mask` (the original model is trained without it). `text_embeds.npz` of SigLIP must be recomputed; image features are not affected |
| `src/extract.py`, `config.yaml` | Penultimate layer (`extract.penultimate`), transformers version saved in `meta.json`, text embeddings moved to `text_embeds()` |
| `src/update_feats.py` | New: recomputes text embeddings only, or adds the penultimate layer to existing features after checking the last layer |
| `src/evaluate.py` | `run_main` crash fixed; ablation skips models not extracted, reads old 3D vertical bands, adds the penultimate layer (skipped if missing) |
| `scripts/extract.sh`, `scripts/download_checkpoints.py` | New steps `text` and `penultimate`; dinov2reg checkpoint |
| `config.yaml` | `task_option: B` |
| `work/folds.npz` | Added (copied from `r1_data_labels/work`) |
| `tests/` | `test_encoders.py` (tiny random models), updated synthetic data and new pipeline tests |

The penultimate layer is an addition to the pitch slides, which only mention "layer".

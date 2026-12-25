# Changelog

The project was developed without git, so this list is based on file dates and on what each version contains. Git
history starts with the first commit.

## 2026-12-25
- First git version, with documentation.
- Corrected the wording in `probe_kit.py` and notebook v10: three Cotton values are leaderboard-based estimates, not
  proven exact values. No calculation changed.

## 2026-07-14
- Added `pipeline_sub300.py` and `pipeline_sub300_kaggle.ipynb`.
- Added notebook v10: ResNet-18 features, a Sentinel-2 branch and a combined result.
- Added `probe_kit.py`, and more scored files in `score_predictor.py`.

## 2026-07-10 to 2026-07-11
- Added `score_predictor.py`.
- Added the separate experiments: stage 1 Sentinel-2, AgriFieldNet, dense Sentinel-2, LLP and Capella RTC.

## 2026-07-06
- Added notebook v8 (reference fallback) and v9 (Random Forest trained on the reference).

## 2026-07-05
- Added notebook v5 (no pixel classifier), v6 (reference calibration) and v7 (built-in reference and figures).
- Added `make_blend.py`, `probe_tools.py` and `notebook_final_ensemble.ipynb`.

## 2026-07-04
- Added notebook v3 (Sentinel-2 NDVI) and v4 (Sentinel-1).

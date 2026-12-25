# Data guide

No data is included in this repository. All values below are made up.

## 1. Competition data

Download it from the Kaggle competition page and keep this structure:

```
anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge/
|-- Sample_submission_file.csv
|-- villages_clean/
|   |-- villages_clean.shp   (with .shx, .dbf, .prj and .cpg)
|-- CAPELLA_C14_SM_SLC_HH_<start>_<end>/      (four folders, one per date)
    |-- CAPELLA_C14_SM_SLC_HH_<start>_<end>.tif             radar image
    |-- CAPELLA_C14_SM_SLC_HH_<start>_<end>.json            date, angle, location
    |-- CAPELLA_C14_SM_SLC_HH_<start>_<end>_extended.json   calibration values
    |-- CAPELLA_C14_SM_GEO_HH_..._preview.tif               preview used for map position
```

- **Village file:** has the columns `ID` and `VILLAGE`. The code numbers villages 1 to 29 **by row order**, so do not
  sort the file.
- **From the `.json` file:** `datetime`, `view:incidence_angle` and `bbox`, plus pixel spacing if present.
- **From the `_extended.json` file:** values under `collect.image`, including `scale_factor`, `pixel_spacing_row` and
  `pixel_spacing_column`.

## 2. Submission and reference CSVs

All result, reference and scored files use the same format, with 29 rows and areas in hectares:

```
ID,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha
1,10.0,25.5,5.0,2.0,12.5
2,8.0,30.0,4.5,0.0,20.0
```

## 3. Files needed by the scripts

These are earlier submissions with known scores and are not included. The scripts stop with an error if a file they
need is missing.

| Program | CSV files it reads |
|---|---|
| `pipeline_sub300.py` | At least one of `V473_patched3.csv`, `V2_01_T_hat_NEW_NN.csv`, `final_submission.csv` |
| `score_predictor.py` | `1322.714 submission csv/1322.714submission.csv`, `errorfixed.csv`, `FINAL_sub500_inverse_zero_anchor.csv`, `cropv4.csv`, `blend_leader.csv`, `final_submission.csv`, `submission (25).csv`, `submission(1).csv`, `V2_01_T_hat_NEW_NN.csv`, `V473_patched3.csv` |
| `make_blend.py` | `1322.714 submission csv/1322.714submission.csv`, `errorfixed.csv`, `FINAL_sub500_inverse_zero_anchor.csv`, `cropv4.csv`, `cropv3.csv` |
| `probe_tools.py` | `blend_optimal.csv` (written by `make_blend.py`) |
| `probe_kit.py` | The CSV you name in the command |
| `notebook_final_ensemble.ipynb` | `1322.714submission.csv`, `errorfixed.csv`, `FINAL_sub500_inverse_zero_anchor.csv`, `cropv4.csv` |
| `notebook_v6_calibrated.ipynb` | Optional: `reference*.csv` or `blend_leader.csv` |

To use your own scored files, edit the `SCORED` or `CANDIDATES` list in the program.

## 4. Files that are written

| Program | Output |
|---|---|
| `pipeline_sub300_kaggle.ipynb` | `submission.csv`, `submission_deep_calibrated.csv`, `submission_vit_refined.csv`, `pipeline_results.png` |
| `pipeline_sub300.py` | `FINAL_sub300.csv` (also in `WORKSPACE`), `submission_deep_pipeline.csv`, `submission_vit_refined.csv`, `pipeline_results.png`; with two or more reference CSVs also `submission_ensemble_sub300.csv` |
| Other notebooks | `submission.csv`; v7 to v10 also save figures |
| `make_blend.py` | `blend_optimal.csv`, `cropv3_scaled.csv` |
| `probe_tools.py` | `probes/` folder; its `reconstruct()` function writes `reconstructed_submission.csv` |
| `probe_kit.py` | `probeK*.csv`, or the output file you name |

## 5. Data downloaded while running

Sentinel-1, Sentinel-2, ESA WorldCover, AgriFieldNet, elevation data and model weights are downloaded only by the
programs that need them.

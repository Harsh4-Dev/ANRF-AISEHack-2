# SAR Crop Mapping: village-level crop areas

Code for the Kaggle competition "ANRF AISEHack 2026 Round 1: SAR Crop Mapping Challenge". It estimates how many
hectares of Rice, Cotton, Maize, Bajra and Groundnut were grown in each of 29 villages in Gujarat, India, during the
2025 Kharif season.

The main input is four Capella X-band radar (SAR) scenes. Most notebooks also download free Sentinel-2 optical images,
and some use Sentinel-1 radar and the ESA WorldCover land-cover map.

Every pipeline writes a CSV with one row per village and one column per crop.

## Read this first: how the results are produced

The competition gives no ground-truth crop areas. Several files therefore use **reference tables built from public
leaderboard scores**, not only satellite data:

- `pipeline_sub300.py`, `pipeline_sub300_kaggle.ipynb` and notebooks v6 to v10 scale, train on or fall back to a
  reference table.
- `notebook_v10_dual_ensemble.ipynb` also overwrites three Cotton values with leaderboard-based estimates.
- `probe_tools.py` and `probe_kit.py` make test submissions that reveal single values from their scores.

A good leaderboard score from these files does not show how accurate the satellite method is by itself. "Sub-300" in
the file names is a target, not a recorded score.

## Main files

| File | What it does |
|---|---|
| `pipeline_sub300_kaggle.ipynb` | Main pipeline for Kaggle. Reference tables are inside the notebook. |
| `pipeline_sub300.py` | Similar pipeline for a local computer. Reads reference tables from CSV files. |
| `notebook_v3_ndvi.ipynb` | Capella radar + Sentinel-2 vegetation index (NDVI). |
| `notebook_v4_s1.ipynb` | v3 plus Sentinel-1 radar. |
| `notebook_v5_robust.ipynb` | Village totals split by a typical crop mix, with no per-pixel crop classifier. |
| `notebook_v6_calibrated.ipynb` | v5 plus calibration to a reference CSV. |
| `notebook_v7_final.ipynb` | v6 with the reference table inside the notebook, plus figures. |
| `notebook_v8_pipeline_fallback.ipynb` | Clustering pipeline that uses reference rows for villages that differ too much. |
| `notebook_v9_supervised.ipynb` | Random Forest trained on labels made from the reference table. |
| `notebook_v10_dual_ensemble.ipynb` | v9 plus ResNet-18 features and a Sentinel-2 branch. |
| `notebook_stage1_sentinel2.ipynb` | Sentinel-2 only, around the four radar dates. |
| `notebook_dense_s2.ipynb` | Sentinel-2 only, monthly images from June to December. |
| `notebook_llp.ipynb` | Learns from approximate district crop shares (learning from label proportions). |
| `notebook_agrifieldnet_model.ipynb` | Trains on the public AgriFieldNet dataset. |
| `notebook_capella_rtc.ipynb` | Experimental terrain correction of the Capella scenes with ISCE3. |
| `notebook_final_ensemble.ipynb` | Best weighted mix of four scored submissions. |
| `score_predictor.py` | Estimates the score of a new CSV from CSVs already scored. |
| `make_blend.py` | Writes the best weighted mix of scored CSVs. |
| `probe_tools.py`, `probe_kit.py` | Make single-value test submissions and read the results. |

## How to start

1. Follow [INSTALL.md](INSTALL.md).
2. Get the input files described in [DATA-GUIDE.md](DATA-GUIDE.md). No data is included here.
3. Check the folder paths in [CONFIGURATION.md](CONFIGURATION.md).

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the parts work together.

## Known limits

- **Main pipeline on Kaggle:** `pipeline_sub300*` look for the data in `/kaggle/input/<competition>`. The other
  notebooks use `/kaggle/input/competitions/<competition>`. If the folder is not found, change `BASE_DIR`.
- **Local pipeline needs a scored CSV:** `pipeline_sub300.py` stops with an error if none of its three reference CSVs
  is found. It never loads them on Kaggle, so use the `.ipynb` version there.
- **Village areas in the main pipeline:** `pipeline_sub300*` count pixels in each village's bounding rectangle, not
  its real outline, so neighbouring villages can share pixels.
- **Approximate map position:** most pipelines stretch each radar scene onto the bounds of its preview image instead
  of doing full terrain correction.
- **No automated tests.** The notebooks are stored without outputs.

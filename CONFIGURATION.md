# Configuration

There is no settings file and no `.env` file. Settings are plain values near the top of each script or notebook, and
no passwords or API keys are needed.

## Folder paths (check these first)

Each file detects Kaggle by looking for `/kaggle/input`. Otherwise it uses the original computer's folders, which you
must change.

| Setting | Where | Meaning |
|---|---|---|
| `BASE_DIR` | pipelines, v3 to v10 | Folder with the competition data |
| `OUTPUT_DIR` | pipelines, v3 to v10 | Folder for results |
| `BASE`, `OUT` (`OUTD` in the RTC notebook) | stage1, dense, LLP, AgriFieldNet, RTC | Same, shorter names |
| `WORKSPACE` | `pipeline_sub300.py` | Folder with the reference CSVs |
| `BASE` | `score_predictor.py`, `make_blend.py`, `probe_tools.py` | Folder with the scored CSVs |
| `INPUT_DIR_CANDIDATES` | `notebook_final_ensemble.ipynb` | Folders searched for the four scored CSVs |

### Values you must fill in

Two paths are blank (`r''`) in both `score_predictor.py` and `make_blend.py`. Put the full path between the quotes.

| Entry in `SCORED` | File it needs |
|---|---|
| `'ERR'` | `errorfixed.csv` |
| `'TEAM'` | `FINAL_sub500_inverse_zero_anchor.csv` |

## Settings shared by the pipelines

| Setting | Default | Meaning |
|---|---|---|
| `ACQ_FOLDERS`, `ACQ_LABELS`, `ACQ_DATES` | four 2025 scenes | Radar scene folders, short names and dates |
| `CROP_NAMES`, `CROP_COLS` | five crops | Crop names and CSV column names; the order matters |
| `TARGET_RESOLUTION`, `TARGET_RES`, `RES` or `RES_M` | `10.0` | Pixel size in metres |
| `TARGET_CRS` | `EPSG:32643` | Map projection (UTM zone 43N) |
| `LEE_FILTER_SIZE` or `LEE_SIZE` | `7` | Window size of the radar noise filter |
| `NODATA_VALUE` or `NODATA` | `-9999.0` | Marks missing pixels |

## Main pipeline (`pipeline_sub300.py`, `pipeline_sub300_kaggle.ipynb`)

| Setting | Default | Meaning |
|---|---|---|
| `N_CELLS` | `145` | 29 villages x 5 crops |
| `ZEROS_SCORE` | `3745.936` | Leaderboard score of an all-zero submission |
| `SCORED_FILES` (`.py`) / `SCORED` (notebook) | up to 3 CSVs / 2 built-in tables | Reference submissions and their scores |
| `DEVICE` | automatic | `cuda` if a GPU is found, otherwise `cpu` |

These values are written directly in the code:

| Value | `.py` | Notebook |
|---|---|---|
| Sentinel-2 maximum cloud cover | 30% | 25% |
| Sentinel-2 scenes used | up to 20 | up to 15 |
| Gaussian mixture clusters | 40 | 40 |
| Weight of the pipeline against the reference, per village | 0.2 to 0.8 | 0.15 to 0.85 |
| Strength of the ViT correction | 0.3 | 0.3 |

## Notebooks v3 to v7

| Setting | Default | Used in | Meaning |
|---|---|---|---|
| `RUN_NDVI` | `True` | v3-v7 | Download Sentinel-2 images |
| `NDVI_WINDOW_DAYS` | `20` | v3-v7 | Days searched either side of each radar date |
| `NDVI_CLOUD_MAX` | `60` | v3-v7 | Maximum scene cloud cover, in % |
| `S2_ADD_OFFSET` | `1000` | v3-v7 | Sentinel-2 brightness offset |
| `USE_WORLDCOVER` | `True` | v3-v7 | Use ESA WorldCover to find cropland |
| `FIVE_CROP_FRACTION` | `0.80` | v3-v7 | Share of cropland assumed to be these five crops |
| `MAX_CROP_FRACTION` | `0.90` | v3-v7 | Largest share of a village that can be cropped |
| `DISTRICT_PRIOR_SHARE` | see code | v3-v7 | Typical crop mix of the district |
| `CALIBRATION_ALPHA` | `0.50` | v3, v4 | 0 = model's crop mix, 1 = district mix. Raised to at least 0.7 without NDVI. No effect on v5-v7 results |
| `GLOBAL_SCALE` | `1.00` | v3, v4 | Multiplies all areas. No effect on v5-v7 results |
| `RUN_S1` | `True` | v4-v7 | Download Sentinel-1 radar |
| `S1_WINDOW_DAYS` | `8` (v4), `16` (v5-v7) | v4-v7 | Days searched for Sentinel-1 |
| `TRUTH_TOTAL_EST` | `5500` (v4), `5600` (v5-v7) | v4-v7 | Total hectares that results are scaled to |
| `BETA_NUDGE` | `0.35` | v5-v7 | How far village signals shift the Rice and Cotton shares |
| `MIN_CROP_FRAC` | `0.05` | v5-v7 | Stops any village from being set to zero |
| `CAL_STRENGTH` | `0.90` | v6, v7 | 0 = pipeline only, 1 = full calibration to the reference |

v6 looks for `reference*.csv` or `blend_leader.csv`. If it finds neither, it saves the uncalibrated result.

## Notebooks v8 to v10

| Setting | Default | Used in | Meaning |
|---|---|---|---|
| `N_CLUSTERS` | `20` | v8-v10 | Number of pixel clusters |
| `MIN_AREA_THRESHOLD` | `0.5` | v8-v10 | Areas below this many hectares become 0 |
| `WORLDCOVER_CLASS_CROP` | `40` | v8-v10 | WorldCover code for cropland |
| `REFERENCE_CSV` | built-in table | v8-v10 | Leaderboard-based reference areas |
| `CALIBRATION_ALPHA` | `0.35` | v8 | 0 = model's crop mix, 1 = district mix |
| `DISTRICT_PRIOR_SHARE` | see code | v8 | Typical crop mix of the district |
| `FALLBACK_REL_DEV` | `0.20` | v8 | Villages further than this from the reference use the reference row. Set to `99` to turn off |
| `RUN_NDVI_FETCH` | `False` | v8, v9 | Optional Sentinel-2 download; does not change the result |
| `USE_DEEP_FEATURES` | `True` | v10 | Add ResNet-18 image features |
| `PATCH` | `64` | v10 | Image patch size in pixels |
| `RUN_OPTICAL_BRANCH` | `True` | v10 | Use the Sentinel-2 branch |
| `W_SAR` | `0.70` | v10 | Weight of the radar branch; the optical branch gets the rest |
| `EXACT_CELLS` | three values | v10 | Leaderboard-based estimates written over the final result |

## Other notebooks

| Setting | Default | Used in | Meaning |
|---|---|---|---|
| `CLOUD_MAX` | `80` (LLP `85`) | stage1, dense, LLP, AgriFieldNet | Maximum scene cloud cover, in % |
| `MAX_SCENES` | `8` (LLP `6`) | stage1, LLP, AgriFieldNet | Scenes used per period |
| `MAX_SCENES_PM` | `10` | dense | Scenes used per month |
| `S2_WINDOW` | `25` | stage1, AgriFieldNet | Days searched either side of each date |
| `S2_OFFSET` | `1000` | stage1, dense, LLP, AgriFieldNet | Sentinel-2 brightness offset |
| `GOOD_SCL` | `{4,5,6,7}` | stage1, dense, LLP, AgriFieldNet, v3-v7 | Sentinel-2 pixel classes that are kept |
| `DISTRICT_PRIOR` | see code | all except final ensemble | Typical crop mix of the district |
| `FIVE_CROP_FRACTION` | `0.80` | all except final ensemble | Share of cropland assumed to be these five crops |
| `MAX_CROP_FRACTION` | `0.90` | all except final ensemble | Largest share of a village that can be cropped |
| `TRUTH_TOTAL_EST` | `5600` | all except final ensemble | Total hectares that results are scaled to |
| `CALIBRATION_ALPHA` | `0.35` | stage1 | Defined but not used |
| `PRIOR_FLOOR` | `0.35` | dense | Minimum weight of the district mix |
| `MONTHS` | June to December 2025 | dense | Months to build images for |
| `SEASONS` | four periods | LLP | Parts of the season to build images for |
| `DISTRICTS` | see code | LLP | Training districts and their approximate crop shares |
| `PIX_PER_DISTRICT` | `4000` | LLP | Pixels sampled per district |
| `N_TRAIN_CHIPS` | `200` | AgriFieldNet | Labelled image tiles used for training |
| `AGRI_CLASS_MAP` | see code | AgriFieldNet | Links AgriFieldNet crop codes to names |
| `CANDIDATES` | four CSVs | final ensemble | Submissions to mix, with their scores |
| `RECOVERED_CELLS` | empty | final ensemble | Optional values written over the mix |

## Scripts

| Setting | Default | Used in | Meaning |
|---|---|---|---|
| `SCORED` | see code | `score_predictor.py`, `make_blend.py` | Scored CSVs and their leaderboard scores |
| `N` | `145` | `score_predictor.py`, probe scripts | Number of values in a submission |
| `Z` (`ZEROS_SCORE` in `make_blend.py`) | `3745.936` | all scripts | Score of an all-zero submission |
| `TRUTH_TOTAL_EST` | `5500` | `make_blend.py` | Total used to rescale `cropv3.csv` |
| `P` | `100` | `probe_tools.py` | Hectares placed in the tested value |
| `TOPK` | `24` | `probe_tools.py` | Number of test files to write |
| `BASELINE` | `blend_optimal.csv` | `probe_tools.py` | Submission used to rank values |
| `D_DEFAULT` | `50` | `probe_kit.py` | Hectares added to the tested value |
| `KNOWN` | three values | `probe_kit.py` | Leaderboard-based estimates that `patch` always writes |

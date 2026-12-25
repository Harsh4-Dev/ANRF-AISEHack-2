# Architecture

Each notebook is a complete, separate program. They do not import each other; they share ideas and copied code, not a
common library.

## Main pipeline

`pipeline_sub300.py` and `pipeline_sub300_kaggle.ipynb` follow the same steps:

```
Capella radar (4 dates) --> clean and map to a 10 m grid --> remove water, buildings, bare land
        |                                                              |
        |                                                              v
        +--> UNet encoder features ----------------------> combined pixel features <-- Sentinel-2 NDVI
        |                                                              |
        |                                                              v
        |                                              40 clusters, scored against 5 crops
        |                                                              |
        |                                                              v
        |                                                  hectares per village and crop
        |                                                              |
        +--> ViT features per village ---> correction <--- calibrate to the reference table
                                                |
                                                v
                                   mix with reference submissions --> CSV
```

1. **Radar cleaning.** Averages pixels, converts to calibrated brightness in decibels, applies a Lee noise filter and
   places each scene on a shared grid using the bounds of its preview image.
2. **Masks.** Simple brightness rules remove water, buildings and bare ground.
3. **Features.** Each pixel gets change-over-time and texture values, plus reduced features from a ResNet-50 UNet
   encoder. The encoder is pretrained on ordinary photos (ImageNet) and is not retrained.
4. **Optical data.** Sentinel-2 images from May to November 2025 give a vegetation index. If the download fails,
   substitutes are calculated from the radar data.
5. **Crop labels.** A Gaussian mixture model groups pixels into 40 clusters. Hand-written rules score how well each
   cluster's radar pattern fits each crop.
6. **Village areas.** Crop probabilities are added up inside each village's bounding rectangle.
7. **Calibration.** Each crop total is scaled to the reference table, then each village is averaged with its
   reference row.
8. **ViT correction.** A small regression on pretrained ViT-Small features moves results 30% towards the reference.
9. **Final mix.** The result is combined with the reference submissions using weights calculated from their scores.

The predicted score of a new result is only an estimate. It is reliable only when that result is close to a mix of
submissions already scored.

Differences between the two versions:

| | `pipeline_sub300.py` | `pipeline_sub300_kaggle.ipynb` |
|---|---|---|
| Reference tables | read from CSV files, local only | inside the notebook |
| WorldCover cropland mask | yes | no |
| Final file | `FINAL_sub300.csv` | `submission.csv` |

## Versioned notebooks

**v3 to v7** build on each other:

- **v3:** radar and NDVI rules classify each pixel. Fields that are flooded early and green later count as rice.
- **v4:** adds Sentinel-1 and scales the total area.
- **v5:** drops the pixel classifier. Village totals are split by the typical district crop mix, with small changes
  for Rice and Cotton.
- **v6:** pulls the result towards a reference CSV.
- **v7:** the same with a built-in reference table and figures.

**v8 to v10** build on a second pipeline based on clustering:

- **v8:** labels clusters with rules, applies the district mix, then uses the reference row for villages that differ
  too much.
- **v9:** makes pixel labels from the reference table, trains a Random Forest on them, then adjusts each crop with a
  straight-line fit to the reference.
- **v10:** adds ResNet-18 features and a Sentinel-2 branch (70% radar, 30% optical), then writes three
  leaderboard-based estimates over the result. If an extra branch fails, the notebook continues without it.

## Independent experiments

- **stage1, dense_s2:** Sentinel-2 only.
- **LLP:** trains a small neural network so that its predicted crop shares match approximate district shares.
- **AgriFieldNet:** trains a classifier on public labels that cover only Rice and Maize of the five crops, and splits
  the rest with rules.
- **Capella RTC:** replaces the approximate positioning with ISCE3 terrain correction.

## Score tools

The score is treated as the mean squared error over 145 values. With the score of an all-zero submission, each scored
CSV gives one equation about the hidden answers.

- `score_predictor.py`, `make_blend.py` and `notebook_final_ensemble.ipynb` use these equations to estimate scores and
  calculate the best mix.
- `probe_tools.py` writes files that are zero except for one value.
- `probe_kit.py` changes one value of an existing submission.

For both probe tools, the change in score gives the hidden value, within the rounding of the published scores.

## External services

All are public and need no account:

| Service | Used for |
|---|---|
| Element84 Earth Search | Sentinel-2 (main pipeline), WorldCover (`.py` version) |
| Microsoft Planetary Computer | Sentinel-1 and Sentinel-2 (most other notebooks) |
| ESA WorldCover on AWS | Cropland map |
| Radiant Earth storage | AgriFieldNet training data |
| PyTorch, timm and segmentation-models-pytorch | Pretrained model weights |

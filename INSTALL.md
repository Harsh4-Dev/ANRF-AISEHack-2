# Installation

Choose Kaggle (easiest) or your own computer.

## Option A: Kaggle

1. Sign in to Kaggle and join the competition, so that you can use its data.
2. Create a new notebook, then choose **File > Import Notebook** and upload one of the `.ipynb` files.
3. In the right-hand panel, choose **Add Input** and add the competition data.
4. In the notebook settings, turn **Internet** on. The notebooks download packages, satellite images and model weights.
5. For `pipeline_sub300_kaggle.ipynb`, `notebook_v10_dual_ensemble.ipynb` and `notebook_llp.ipynb`, turn on a **GPU**
   if you can. They also run without one, but more slowly.
6. For v3 to v7, add a cell at the top with this line and run it first. Without it, the Sentinel steps are skipped.

   ```
   !pip install -q pystac-client planetary-computer
   ```

7. Check that the data folder in `BASE_DIR` (or `BASE`) matches the path Kaggle shows for the input.
   `pipeline_sub300_kaggle.ipynb` may need this changed; see [CONFIGURATION.md](CONFIGURATION.md).
8. Choose **Run All**. The result is saved as `submission.csv` in `/kaggle/working`.

## Option B: your own computer

You need Python 3.11 or 3.12, several GB of free disk space, and an internet connection. The radar scenes are large,
so 16 GB of memory or more is advisable.

1. Download this project and open a terminal in its folder.
2. Create a separate Python environment:

   ```
   python -m venv .venv
   ```

3. Turn it on. On Windows PowerShell:

   ```
   .venv\Scripts\Activate.ps1
   ```

   On Linux or macOS:

   ```
   source .venv/bin/activate
   ```

4. Install the packages:

   ```
   pip install numpy pandas scipy scikit-learn scikit-image matplotlib rasterio geopandas shapely torch torchvision timm segmentation-models-pytorch pystac-client planetary-computer rioxarray xarray stackstac lightgbm jupyter
   ```

5. Download the competition data and unzip it. See [DATA-GUIDE.md](DATA-GUIDE.md) for the expected folders.
6. Change the folder paths in the file you want to run. See "Folder paths" in [CONFIGURATION.md](CONFIGURATION.md).
7. Run a notebook with `jupyter notebook`, or run the script:

   ```
   python pipeline_sub300.py
   ```

   The script needs at least one reference CSV in its `WORKSPACE` folder.

## Extra requirements

- **`notebook_llp.ipynb`** also needs `capella-reader` (`pip install capella-reader`).
- **`notebook_capella_rtc.ipynb`** needs `isce3` and `gdal` from conda-forge, plus `capella-reader` and `sardem` from
  pip. It cannot be set up with pip alone.
- **WorldCover map:** most notebooks download it with `wget`. If `wget` is missing, download the ESA WorldCover 2021
  tile `N21E072` yourself and put the `.tif` in the folder you run from.

## The small scripts

`score_predictor.py`, `make_blend.py`, `probe_tools.py` and `probe_kit.py` need only `numpy`. All of them read scored
submission CSVs that are not included here; [DATA-GUIDE.md](DATA-GUIDE.md) lists them.

```
python score_predictor.py my_submission.csv
python score_predictor.py --blend
python make_blend.py
python probe_tools.py
python probe_kit.py make base.csv 500.0 6
python probe_kit.py invert 500.0 512.5 50
python probe_kit.py invert_old 3700.0
python probe_kit.py patch base.csv out.csv 9,Cotton_ha=100.0
```

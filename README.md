# TeamCancancanAFM
This is a project repo for Problem 1.24 of the AI Microscopy Hackathon '26, used to prototype a machine learning framework for the automated identification and tracking of defects in imagery from Conductive Atomic Force Microscopy in MoS2. 

<img src="figs/logo.jpeg" alt="screenshot" align="right" width="300">

It was developed as research code by "TeamCancancan" at Imperial College London. That team consisted of the following group members:
### **Department of Materials**
- Julia V Svae (Undergraduate)
- Joel A Harock (MSc Student)
- Maryam A Sarwar (MSc Student)
- Michael Dunn (MSc Student)
### **Department of Chemistry**
- Jon Hiew (MSci Student)
- Fei Hong (MSci Student)
## Quick start (`afm.py`)

Everything runs through one Python script in the repo root; all output goes to `out/`. It works the
same on Windows, macOS and Linux (no bash needed; on Windows use `py afm.py ...` or `python afm.py ...`).
`run`, `map` and `clean` never need PyTorch; only `train` and `run --torch` do.

```bash
python afm.py run "Dataset 1"     # U-Net spots for the folder datasets/training/Dataset 1 (or: run 1); numpy only
python afm.py run 1 --gaussian    # also the full Gaussian fits (about 30 s more per dataset)
python afm.py run 1 --torch       # predict with PyTorch instead of numpy (same results; GPU / Metal)
python afm.py train               # synthetic training data (once) + U-Net training (needs PyTorch)
python afm.py train --target halo # the halo model (regions out to 10 % of each spot's peak)
python afm.py clean "Dataset 1"   # delete out/Dataset_1; `clean` = all datasets, `clean --all` = also out/train
python afm.py help                # all options and settings
```

`out/` is split by dataset (the folder name in `datasets/` or `datasets/training/`, spaces as underscores):

```
out/
  Dataset_1/
    images/   U-Net overlay per bias (with the half-max comparison contours), overview_D1.png;
              gaussian_*.png with --gaussian
    quant/    spots.csv, background.csv, tracks.csv (U-Net); gaussian_fits.csv with --gaussian
  ...
  train/      synthetic training data and trained U-Net runs (weights.pt and weights.npz)
```

Use your own trained weights with `python afm.py run "Dataset 2" --weights out/train/<run>/weights.npz`.
Extra flags after the dataset go to `unet/predict.py`.
To analyse a new dataset, put its folder of `.ibw` files in `datasets/` and run it by name.

### Datasets (`datasets/`)

```
datasets/
  training/      the datasets `python afm.py train` learns from (now Dataset 1 and Dataset 3)
    Dataset 1/
    Dataset 3/
  Dataset 2/     held out: `train` validates on these (Dataset 4 has no usable spots or backgrounds)
  Dataset 4/
```

`run`, `map` and `clean` find a dataset in either place by name or number. `train` cuts spot
templates and backgrounds only from the folders in `datasets/training/` and builds its validation
set from the other folders in `datasets/`; move a folder in or out of `training/` and the next
`train` rebuilds the synthetic data to match (it records the datasets used in `sources.txt`).

## U-Net spot segmentation (`unet/`)

A U-Net that takes each image with the frames at the neighbouring biases (bias ± 0.1 V) as extra
input channels, with an optional false-spot penalty in the loss. It is trained with PyTorch (CUDA,
Apple Metal or CPU); predictions run in plain numpy by default (`unet/numpy_unet.py`, same output
as PyTorch), so running needs no PyTorch. Trained weights are bundled in both formats. `spots.csv` gives every spot its mean current with a total
uncertainty and a `track_id` that follows the same defect through the sweep (`unet/tracking.py`).
A second "halo" U-Net marks the wider region where each spot's current is still at least 10 % of
its peak contrast: spots without a halo are dropped as false, and halos are left out of the
background current (`--no-halo` turns it off). See [unet/README.md](unet/README.md).

```bash
python unet/predict.py 2       # same as the U-Net part of python afm.py run 2
```

## Gaussian blob fitting (`gaussian/`)

`gaussian/gaussian_fit.py` fits the impurity "current blobs" in the Current channels with 2D
Gaussians and plots them for one dataset.

```bash
pip install -r requirements.txt
python gaussian/gaussian_fit.py 1                 # datasets/training/Dataset 1 (or a folder of .ibw files)
python gaussian/gaussian_fit.py 3 --frame 0491    # detailed data/model/residual figure for MoS2_0491
python gaussian/gaussian_fit.py 2 --channel trace --ring-model never --show
python gaussian/gaussian_fit.py --help            # all options
```

Per frame: line flattening with the blobs masked, blob detection with the sign set by the bias
(dark at V > 0, bright at V < 0), tracking across the sweep, and a rotated 2D Gaussian + offset
fit (`scipy.optimize.curve_fit`) for every tracked blob, plus a core + ring model at about -2 V.
Frames where a blob is not detected are still fitted at the tracked position, so weak biases get
an amplitude with an error bar. Results go to `out/<dataset>/`:

- `quant/gaussian_fits.csv`: amplitude (nA), centre and FWHM (nm) with 1-sigma errors, per frame, channel and blob
- `images/gaussian_overview.png`: flattened frames with fitted FWHM ellipses
- `images/gaussian_fit_<frame>.png`: data, model, residual and radial profile for one frame
- `images/gaussian_vs_bias.png`: amplitude, relative contrast, FWHM and centre versus bias

Defaults marked `GUESS` in the script were picked by eye and should be checked. Fit errors come
from the covariance matrix and are optimistic, because the scan-line noise is correlated.

## Synthetic training data (`synthetic/`)

`synthetic/sort_spots.py` sorts the detected current spots into good (well-defined half-max
border) and bad, and builds a library of spot cut-outs and spot-free backgrounds.
`synthetic/make_synthetic.py` pastes real and parametric spots onto those backgrounds to make
labelled training images for a segmentation model. See [synthetic/README.md](synthetic/README.md).

```bash
python synthetic/sort_spots.py 1 2 3 4          # -> out/train/synthetic/library
python synthetic/make_synthetic.py --n 2000     # -> out/train/synthetic/train

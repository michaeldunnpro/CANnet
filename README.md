# TeamCancancanAFM
Project repo for Problem 1.24 of the AI Microscopy Hackathon '26

## Blob fitting (`blob_fit.py`)

Fits the impurity "current blobs" in the Current channels and plots them for one dataset.

```bash
pip install -r requirements.txt
python blob_fit.py 1                 # dataset 1 (any of 1-4, or a folder of .ibw files)
python blob_fit.py 3 --frame 0491    # detailed data/model/residual figure for MoS2_0491
python blob_fit.py 2 --channel trace --ring-model never --show
python blob_fit.py --help            # all options
```

Per frame: line flattening with the blobs masked, blob detection with the sign set by the bias
(dark at V > 0, bright at V < 0), tracking across the sweep, and a rotated 2D Gaussian + offset
fit (`scipy.optimize.curve_fit`) for every tracked blob, plus a core + ring model at about -2 V.
Frames where a blob is not detected are still fitted at the tracked position, so weak biases get
an amplitude with an error bar. Results go to `blob_fit_output/dataset_N/`:

- `datasetN_fits.csv`: amplitude (nA), centre and FWHM (nm) with 1-sigma errors, per frame, channel and blob
- `datasetN_overview.png`: flattened frames with fitted FWHM ellipses
- `datasetN_fit_<frame>.png`: data, model, residual and radial profile for one frame
- `datasetN_vs_bias.png`: amplitude, relative contrast, FWHM and centre versus bias

Defaults marked `GUESS` in the script were picked by eye and should be checked. Fit errors come
from the covariance matrix and are optimistic, because the scan-line noise is correlated.

## Synthetic training data (`synthetic/`)

`synthetic/sort_spots.py` sorts the detected current spots into good (well-defined half-max
border) and bad, and builds a library of spot cut-outs and spot-free backgrounds.
`synthetic/make_synthetic.py` pastes real and parametric spots onto those backgrounds to make
labelled training images for a segmentation model. See [synthetic/README.md](synthetic/README.md).

```bash
python synthetic/sort_spots.py 1 2 3 4
python synthetic/make_synthetic.py --n 2000
```

## Numpy U-Net (`unet/`)

A small U-Net written in plain numpy, trained on the synthetic data, with a prediction script that
overlays the spots it finds on real images. Includes a survey of U-Net architectures with
references. See [unet/README.md](unet/README.md).

```bash
python unet/train.py --epochs 8
python unet/predict.py 1 --bias 1.0
```

## PyTorch U-Net (`unet_torch/`)

A PyTorch port of the numpy U-Net that runs on CUDA, Apple Metal or CPU. The device and all other
settings are in `unet_torch/config.py`. It adds options for picking up faint spots and bundles
two sets of trained weights, plain and sensitivity-tuned. See
[unet_torch/README.md](unet_torch/README.md).

```bash
python unet_torch/train.py                # or --sensitive
python unet_torch/predict.py 1 --bias 1.0 # or --sensitive
```

## Neighbouring-bias U-Net (`unet_sweep/`)

A U-Net that takes each image with the frames at the neighbouring biases (bias ± 0.1 V) as extra
input channels, with an optional false-spot penalty in the loss. `train_sweep.sh` makes the data
and trains it. See [unet_sweep/README.md](unet_sweep/README.md).

```bash
./train_sweep.sh                      # FP_WEIGHT=10 SEED=1 ./train_sweep.sh for variants
python unet_sweep/predict.py 2
```

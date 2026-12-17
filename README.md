# CANnet
This is a project repo for Problem 1.24 of the AI Microscopy Hackathon '26, used to prototype a machine learning framework for the automated identification and tracking of defects in imagery from Conductive Atomic Force Microscopy in MoS2.  CANnet stands for "Conductive Atomic Neural" net.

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

This is a rapid prototype, so most of the code here is LLM-written or tuned, along with documentation. It's primarily meant to serve as a proof-of-concept for how CAFM conductive spots could be identified going forward.
## Quick start (`afm.py`)

Everything runs through one Python script in the repo root; all output goes to `out/`. It works the
same on Windows, macOS and Linux (no bash needed; on Windows use `py afm.py ...` or `python afm.py ...`).
`run`, `map` and `clean` never need PyTorch; only `train` and `run --torch` do.

```bash
python afm.py run "Dataset 1"     # U-Net spots for the folder training/Dataset 1 (or: run 1); numpy only
python afm.py run 1 --gaussian    # also the full Gaussian fits (about 30 s more per dataset)
python afm.py run 1 --torch       # predict with PyTorch instead of numpy (same results; GPU / Metal)
python afm.py train               # synthetic training data (once) + U-Net training (needs PyTorch)
python afm.py train --target halo # the halo model (regions out to 10 % of each spot's peak)
python afm.py clean "Dataset 1"   # delete out/Dataset_1; `clean` = all datasets, `clean --all` = also out/train
python afm.py help                # all options and settings
```

`out/` is split by dataset (the folder name in `datasets/` or `training/`, spaces as underscores):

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
To analyse a new dataset, put its folder of `.ibw` files in `datasets/` (or `training/` to train on it) and run it by name.

### Datasets (`training/` and `datasets/`)

```
training/        the datasets `python afm.py train` learns from (now Dataset 1 and Dataset 3)
  Dataset 1/
  Dataset 3/
datasets/        held out: `train` validates on these (Dataset 4 has no usable spots or backgrounds)
  Dataset 2/
  Dataset 4/
```

`run`, `map` and `clean` find a dataset in either folder by name or number. `train` cuts spot
templates and backgrounds only from the folders in `training/` and builds its validation set
from the folders in `datasets/`; move a folder between the two and the next `train` rebuilds the
synthetic data to match (it records the datasets used in `sources.txt`).

## Architecture

Two U-Nets with identical architecture run on every image. The **core** model segments each spot's
half-max region, and the **halo** model segments the wider region where the spot's profile is still
at least 10 % of its peak. Both are trained only on synthetic images built from real spots and
backgrounds, and both run in numpy at prediction time.

### Network (`unet/model.py`, mirrored in `unet/numpy_unet.py`)

```mermaid
flowchart LR
    X["input 3×128×128<br/>frames at V−0.1, V, V+0.1"] --> E0
    subgraph enc [encoder: conv block, then 2×2 max-pool]
        direction TB
        E0["8×128×128"] --> E1["16×64×64"] --> E2["32×32×32"] --> E3["64×16×16"]
    end
    E3 --> B["bottleneck<br/>128×8×8"] --> D3
    subgraph dec [decoder: 2×2 up-conv, concat skip, conv block]
        direction BT
        D3["64×16×16"] --> D2["32×32×32"] --> D1["16×64×64"] --> D0["8×128×128"]
    end
    D0 --> H["1×1 conv<br/>logits 1×128×128"]
    E0 -. skip .-> D0
    E1 -. skip .-> D1
    E2 -. skip .-> D2
    E3 -. skip .-> D3
```

- Each box is two blocks of 3×3 conv (no bias) → GroupNorm(8) → LeakyReLU(0.01). Downsampling is
  2×2 max-pool and upsampling is a 2×2 stride-2 transposed conv. The model has 486,553 parameters.
- A 256 px scan is 2×2-binned to 128 px before the network (`BIN` in `unet/config.py`). Each frame
  has its median subtracted and is divided by its pixel noise.
- The core and halo weights (`unet/weights/unet_{spots,halo}_sweep.npz`) share this architecture.
  They differ only in their training labels and in how their output is used.

### Prediction (`python afm.py run N` → `unet/predict.py`)

```mermaid
flowchart TD
    A[".ibw files"] --> B["average Trace, Retrace and both frames per bias; line-flatten"]
    B --> C["stack with neighbouring biases; bin, normalise, 4 flips"]
    C --> CORE["core U-Net"] --> HC["hysteresis 0.5 / 0.3, ≥ 20 px → spots"]
    C --> HALO["halo U-Net"] --> HH["hysteresis → halo mask"]
    HC --> F["keep spots ≥ 90 % inside a halo"]
    HH --> F
    HH --> BG
    F --> S["per spot: size, position, mean current ± unc."]
    F --> BG["background current outside spots and halos"]
    S --> T["tracking across biases → track_id"]
    T --> O1[("spots.csv, tracks.csv")]
    BG --> O2[("background.csv")]
```

Probabilities are the mean over the 4 flips and are upsampled ×2 back to the scan's resolution.
Uncertainties combine noise (taken from ½(Trace − Retrace)) and frame-to-frame repeatability.
Tracking (`unet/tracking.py`) takes the most mutually consistent images as a baseline that fixes
the defects. `python afm.py map` runs the same two nets on every single frame of a session. It then
fits one drift path, tracks each defect onto its detections, and stacks the regions into a "true"
area per defect (see [defect_map/README.md](defect_map/README.md)).

### Training (`python afm.py train`)

```mermaid
flowchart TD
    TR["training/ (D1, D3)"] --> SS["sort_spots.py: good spot cut-outs + spot-free backgrounds"]
    HO["datasets/ (held out)"] --> SS
    SS --> MT["make_synthetic.py --sweep 3: 2000 stacks from training/"]
    SS --> MV["make_synthetic.py --sweep 3: 200 stacks from datasets/"]
    MT --> L["load: bin, normalise; labels = cores, or halos with --target halo"]
    MV --> L
    L --> TL["train.py: 20 epochs, batch 16, BCE + Dice, AdamW, one-cycle lr 6e-3"]
    TL --> W[("weights.pt: best val Dice with ≤ 0.5 false regions/img → weights.npz")]
```

Each synthetic example is built as follows:

- **Background:** a real spot-free background and its neighbouring-bias backgrounds, cropped and
  flipped alike, with extra line and white noise.
- **Spots:** 1–4 real or parametric spots with a random size (about 9–115 px), depth and polarity.
- **Neighbouring frames:** each spot's depth varies in these frames and sometimes vanishes.
- **Labels:** the half-max core and the 10 % halo, both taken from each spot's noise-free profile.

The core and halo runs use the same data. `--target` only chooses which labels the loss sees.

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
python gaussian/gaussian_fit.py 1                 # training/Dataset 1 (or a folder of .ibw files)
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

"""Settings for the neighbouring-bias ("sweep") U-Net. Edit here; the scripts' command-line flags
override the most common ones.

DEVICE picks where to run:
  "auto"  CUDA if available, else Apple Metal (MPS), else CPU
  "cuda"  NVIDIA GPU (also "cuda:1" etc.)
  "mps"   Apple Silicon GPU via Metal
  "cpu"
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------
DEVICE = "auto"
NUM_WORKERS = 0  # DataLoader workers; the dataset is in memory, so 0 is usually fastest
AMP = True  # mixed precision on CUDA only (ignored on MPS and CPU)
CPU_THREADS = None  # e.g. 4; None leaves PyTorch's default

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
# made by make_synthetic.py --sweep SWEEP_K (see `python afm.py train` in the repo root)
TRAIN_DIRS = [REPO / "out" / "train" / "synthetic" / "train_sweep"]
VAL_DIRS = [REPO / "out" / "train" / "synthetic" / "val_sweep"]  # [] -> last 10 % of the training images
TARGET = "core"  # "core": half-max regions (spot model); "halo": regions out to 10 % of the peak (halo model)
SWEEP_K = 3  # frames per input: bias - 0.1 V, bias, bias + 0.1 V (odd; must match the data)
BIN = 2  # block-average inputs 2x2 (256 -> 128 px), as in the numpy version

# --------------------------------------------------------------------------
# Model (nnU-Net-style blocks, GroupNorm, LeakyReLU)
# --------------------------------------------------------------------------
BASE_CHANNELS = 8  # channels 8-16-32-64-128 (half width; 16 until 2026-12-17: same accuracy, 2.5x slower to train)
DEPTH = 4
GROUPS = 8

# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
OUT_DIR = REPO / "out" / "train" / "unet_run"
EPOCHS = 20
BATCH_SIZE = 16
LR = 6e-3  # peak learning rate
LR_SCHEDULE = "onecycle"  # "onecycle": 30 % linear warm-up, cosine down to 1/1000; "cosine": WARMUP_EPOCHS, cosine to 1 %
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 1.0  # cosine schedule only
GRAD_CLIP = 12.0
SEED = 0
SELECT_BY = "dice"  # checkpoint metric: "dice" or "faint_recall" (recall of spots < FAINT_DEPTH)
MAX_FALSE_REGIONS = 0.5  # ... among epochs with at most this many false regions per validation image

# --------------------------------------------------------------------------
# Loss and faint-spot sensitivity
#
# Defaults train the "plain" model (best borders). `train.py --sensitive` swaps
# in the SENSITIVE values below, which raise the recall of faint spots and
# make the regions somewhat larger (see README, Results).
# --------------------------------------------------------------------------
LOSS = "bce_dice"  # "bce_dice" or "bce_tversky" (penalises misses more)
TVERSKY_ALPHA = 0.3  # Tversky weight of false positives
TVERSKY_BETA = 0.7  # Tversky weight of false negatives (beta > alpha favours recall)
POS_WEIGHT = 2.0  # BCE weight of spot pixels (1 = unweighted)

# False-spot penalty (losses.false_spot_penalty): the image is cut into FP_WINDOW-px
# tiles, pixels within a few px of a true spot are masked, and the highest probability
# left in each tile is penalised. A small false blob costs as much as a big one.
# 0 = off (as the bundled weights were trained). The penalty is ~0.02 on a trained
# model against ~0.3 for BCE + Dice, so useful weights are roughly 1-20.
FP_WEIGHT = 0.0
FP_WINDOW = 16  # tile size in binned input px (128 px images -> 8 x 8 tiles)
FAINT_DEPTH = 4.0  # spots shallower than this (x pixel noise) count as faint
FAINT_OVERSAMPLE = 1.0  # images with a faint spot are drawn this many times more often
NOISE_AUG_PROB = 0.0  # chance of adding extra noise to a training image ...
NOISE_AUG_MAX = 0.7  # ... with std up to this (in units of the image's pixel noise)

SENSITIVE = dict(LOSS="bce_tversky", FAINT_OVERSAMPLE=3.0, NOISE_AUG_PROB=0.3,
                 SELECT_BY="faint_recall")

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
WEIGHTS = OUT_DIR / "weights.pt"  # falls back to the bundled weights if missing
BUNDLED_WEIGHTS = REPO / "unet" / "weights" / "unet_spots_sweep.pt"  # 3-frame model, base 8, one-cycle, no penalty
BUNDLED_WEIGHTS_NPZ = BUNDLED_WEIGHTS.with_suffix(".npz")  # the same weights for numpy prediction
BACKEND = "numpy"  # prediction: "numpy" (no PyTorch needed) or "torch" (GPU / Metal)
BUNDLED_HALO_NPZ = REPO / "unet" / "weights" / "unet_halo_sweep.npz"  # halo model (train.py --target halo)
# Zoom pair for close-up scans (frames under 22.5 nm, synthetic/common.py is_zoom, e.g. the 10 nm Datasets 3-4):
# the two models above fine-tuned on zoom-style synthetic images (python afm.py train --zoom), used for those
# frames instead of the pair above unless --no-zoom-model (or own --weights without --zoom-weights).
BUNDLED_ZOOM_NPZ = REPO / "unet" / "weights" / "unet_spots_zoom.npz"
BUNDLED_HALO_ZOOM_NPZ = REPO / "unet" / "weights" / "unet_halo_zoom.npz"
BUNDLED_SENSITIVE = BUNDLED_WEIGHTS  # no sensitive variant for the sweep model
THRESHOLD = 0.5  # a spot must reach this probability somewhere (seed) ...
THRESHOLD_LOW = 0.3  # ... and extends over the connected pixels above this (hysteresis)
TTA_FLIPS = True  # average the four flips at prediction time
MIN_AREA_PX = 20
HALO_THRESHOLD = 0.5  # halo model: a halo region must reach this probability somewhere
HALO_SUPPORT = 0.9  # a spot is kept only if this fraction of its pixels is inside a halo region (0.5 until 2026-12-17)


def get_device(name=None):
    import torch
    name = (name or DEVICE).lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("DEVICE is 'cuda' but CUDA is not available")
    if name == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("DEVICE is 'mps' but Metal (MPS) is not available")
    return torch.device(name)


def setup_threads():
    if CPU_THREADS:
        import torch
        torch.set_num_threads(CPU_THREADS)

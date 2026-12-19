"""Shared helpers for the colloid experiment: loading the trackpy `bulk_water` video and
moving between its native pixels and the U-Net's input grid.

The colloids are ~3 px across (FWHM) at native resolution, far smaller than the AFM spots the
U-Net was designed for. So every frame is upsampled 2x (linear) to the "net grid", which is
what the U-Net sees. Synthetic shards store images at 4x native (the net grid, 2x2 repeated)
because unet/data.py bins stored images 2x2 before training.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "beyond_afm" / "data" / "bulk_water"   # fetched by fetch_data.py, git-ignored
OUT = REPO / "out" / "beyond_afm" / "colloids"
UP = 2            # native px -> net grid
UM_PER_PX = 1 / 2.85   # from the dataset README: 1 micron = 2.85 pixels
FPS = 24.0


def load_frames(path=DATA):
    """-> (T, H, W) float32 grey frames, particles DARK on a light background (as recorded)."""
    from PIL import Image
    files = sorted(Path(path).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no frames in {path}; run python beyond_afm/colloids/fetch_data.py")
    return np.stack([np.asarray(Image.open(f))[..., :3].mean(-1) for f in files]).astype(np.float32)


def to_net(img):
    """Native frame (particles bright) -> net grid (linear 2x upsampling)."""
    return ndimage.zoom(np.asarray(img, np.float32), UP, order=1)


def to_stored(net_img):
    """Net grid -> stored shard resolution (unet/data.py bins this back 2x2)."""
    return np.kron(net_img, np.ones((2, 2), net_img.dtype))

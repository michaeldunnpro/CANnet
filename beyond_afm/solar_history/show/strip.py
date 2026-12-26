"""The strip under the page's days: butterfly.py's upper panel without axes, 1948 to 1966.6, 50 south to 50 north; places without pictures clear

    python beyond_afm/solar_history/show/strip.py MAPS OUT.png"""
import sys

import matplotlib
import numpy as np
from butterfly import grid
from PIL import Image
from scipy import ndimage

A = grid(sys.argv[1])
ok = np.isfinite(A).any(0)
v = np.clip(ndimage.gaussian_filter(np.nan_to_num(A), (1, 0))[10:110] / 14, 0, 1)
im = (matplotlib.colormaps["inferno"](v) * 255).astype(np.uint8)
im[:, ~ok, 3] = 0
e, w = (1948 + np.arange(A.shape[1] + 1) * 27.2753 / 365.2422), 1860
c = np.clip(np.searchsorted(e, 1948 + (np.arange(w) + .5) / w * 18.6, "right") - 1, 0, A.shape[1] - 1)
Image.fromarray(im[::-1][:, c]).resize((w, 300), Image.BILINEAR).save(sys.argv[2])

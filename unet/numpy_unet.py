"""Pure-numpy inference for the U-Net (no PyTorch needed to run predictions).

Training stays in PyTorch (model.py / train.py). For prediction, the trained
weights are exported to a .npz file (export_numpy.py; the bundled
weights/unet_spots_sweep.npz is the export of weights/unet_spots_sweep.pt) and
this module runs the same forward pass with numpy:

    (3x3 conv -> GroupNorm -> LeakyReLU 0.01) x 2 per block, 2x2 max-pool down,
    2x2 stride-2 transposed conv up, skip concatenation, 1x1 conv head.

The .npz holds the PyTorch state_dict arrays under their own names plus
"__config__" and "__meta__" (JSON), so the export is a straight copy. Outputs
match PyTorch to float32 rounding (see export_numpy.py --check).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-5  # torch.nn.GroupNorm default
SLOPE = 0.01  # LeakyReLU


def conv3x3(x, w):
    """x (N, C, H, W), w (O, C, 3, 3), padding 1, no bias -> (N, O, H, W)."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))  # (N, C, H, W, 3, 3), a view
    return np.einsum("nchwij,ocij->nohw", win, w, optimize=True)


def conv1x1(x, w, b):
    return np.einsum("nchw,oc->nohw", x, w[:, :, 0, 0], optimize=True) + b[None, :, None, None]


def group_norm(x, groups, gamma, beta):
    n, c, h, w = x.shape
    g = x.reshape(n, groups, c // groups, h, w)
    mean = g.mean(axis=(2, 3, 4), keepdims=True)
    var = g.var(axis=(2, 3, 4), keepdims=True)
    g = (g - mean) / np.sqrt(var + EPS)
    return g.reshape(n, c, h, w) * gamma[None, :, None, None] + beta[None, :, None, None]


def leaky_relu(x):
    return np.where(x > 0, x, SLOPE * x)


def max_pool2(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def up_conv2x2(x, w, b):
    """ConvTranspose2d(kernel 2, stride 2): x (N, C, H, W), w (C, O, 2, 2) -> (N, O, 2H, 2W)."""
    n, _, h, wd = x.shape
    y = np.einsum("nchw,coab->nohawb", x, w, optimize=True)
    return y.reshape(n, w.shape[1], 2 * h, 2 * wd) + b[None, :, None, None]


class NumpyUNet:
    """Same interface as needed by predict.py: .config and __call__(x) -> logits."""

    def __init__(self, params, config, meta=None):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}
        self.config = dict(config)
        self.meta = meta or {}

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        config = json.loads(str(d["__config__"]))
        meta = json.loads(str(d["__meta__"]))
        params = {k: d[k] for k in d.files if not k.startswith("__")}
        return cls(params, config, meta)

    def _block(self, x, name):
        p, c_out = self.p, self.p[f"{name}.0.weight"].shape[0]
        g = min(self.config["groups"], c_out)
        x = leaky_relu(group_norm(conv3x3(x, p[f"{name}.0.weight"]), g, p[f"{name}.1.weight"], p[f"{name}.1.bias"]))
        x = leaky_relu(group_norm(conv3x3(x, p[f"{name}.3.weight"]), g, p[f"{name}.4.weight"], p[f"{name}.4.bias"]))
        return x

    def __call__(self, x):
        """x (N, in_ch, H, W) with H, W divisible by 2**depth -> logits (N, out_ch, H, W)."""
        depth = self.config["depth"]
        x = np.asarray(x, np.float32)
        if x.shape[-2] % 2 ** depth or x.shape[-1] % 2 ** depth:
            raise ValueError(f"image size {x.shape[-2:]} must be divisible by {2 ** depth}")
        skips = []
        for d in range(depth):
            x = self._block(x, f"enc.{d}")
            skips.append(x)
            x = max_pool2(x)
        x = self._block(x, "bottleneck")
        for d in reversed(range(depth)):
            x = up_conv2x2(x, self.p[f"up.{d}.weight"], self.p[f"up.{d}.bias"])
            x = self._block(np.concatenate([x, skips[d]], 1), f"dec.{d}")
        return conv1x1(x, self.p["head.weight"], self.p["head.bias"])


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-safe


def save_npz(path, state_dict, config, meta):
    """Write a .npz that NumpyUNet.load reads (state_dict: name -> numpy array)."""
    if config.get("arch", "unet") != "unet":
        raise ValueError(f"numpy inference supports the plain U-Net only, not {config['arch']!r}")
    arrays = {k: np.asarray(v, np.float32) for k, v in state_dict.items()}
    np.savez(Path(path), __config__=json.dumps(config), __meta__=json.dumps(meta, default=str), **arrays)

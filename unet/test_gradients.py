#!/usr/bin/env python3
"""Finite-difference gradient checks for every layer, the losses and a whole U-Net.

Runs in float64. Prints the worst relative error per check; anything above
~1e-5 means a backward pass is wrong.

    python unet/test_gradients.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layers import Conv2d, ConvTranspose2x2, GroupNorm, LeakyReLU, MaxPool2  # noqa: E402
from losses import bce_dice  # noqa: E402
from model import UNet  # noqa: E402

RNG = np.random.default_rng(0)
TOL = 1e-5


def rel_err(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def to64(obj):
    layers = obj.layers() if hasattr(obj, "layers") and callable(obj.layers) else [("", obj)]
    for _, l in layers:
        for k in l.params:
            l.params[k] = l.params[k].astype(np.float64)


def numeric_grad(f, arr, n=12, h=1e-6):
    """Central differences at n random entries of arr (modified in place)."""
    idx = [tuple(RNG.integers(s) for s in arr.shape) for _ in range(n)]
    out = []
    for i in idx:
        old = arr[i]
        arr[i] = old + h
        fp = f()
        arr[i] = old - h
        fm = f()
        arr[i] = old
        out.append((fp - fm) / (2 * h))
    return idx, np.array(out)


def check(name, fwd_bwd, x, params):
    """fwd_bwd(x) -> (scalar loss, dx); also fills .grads of params' layers."""
    _, dx = fwd_bwd(x)
    analytic_dx = dx.copy()
    grads = {f"{n}.{k}": l.grads[k].copy() for n, l, k in params}
    worst = []
    idx, num = numeric_grad(lambda: fwd_bwd(x)[0], x)
    worst.append(rel_err(np.array([analytic_dx[i] for i in idx]), num))
    for n, l, k in params:
        idx, num = numeric_grad(lambda: fwd_bwd(x)[0], l.params[k], n=6)
        worst.append(rel_err(np.array([grads[f"{n}.{k}"][i] for i in idx]), num))
    w = max(worst)
    print(f"  {name:28s} max rel err {w:.2e}  {'ok' if w < TOL else 'FAIL'}")
    return w < TOL


def layer_case(layer, shape):
    to64(layer)
    proj = RNG.standard_normal(layer.forward(RNG.standard_normal(shape)).shape)

    def fb(x):
        y = layer.forward(x)
        return float((y * proj).sum()), layer.backward(proj)
    return fb


def main():
    ok = True
    print("Layers:")
    cases = [
        ("Conv2d 3x3", Conv2d(3, 4, 3, RNG), (2, 3, 6, 6)),
        ("Conv2d 1x1", Conv2d(3, 2, 1, RNG), (2, 3, 4, 4)),
        ("ConvTranspose2x2", ConvTranspose2x2(4, 3, RNG), (2, 4, 3, 3)),
        ("GroupNorm (2 groups)", GroupNorm(4, 2), (2, 4, 5, 5)),
        ("GroupNorm (instance)", GroupNorm(4, 4), (2, 4, 5, 5)),
        ("LeakyReLU", LeakyReLU(0.1), (2, 3, 4, 4)),
        ("MaxPool2", MaxPool2(), (2, 3, 6, 6)),
    ]
    for name, layer, shape in cases:
        params = [("", layer, k) for k in layer.params]
        ok &= check(name, layer_case(layer, shape), RNG.standard_normal(shape), params)

    print("Loss:")
    y = (RNG.random((2, 1, 8, 8)) > 0.7).astype(float)
    ok &= check("BCE + Dice", lambda z: bce_dice(z, y), RNG.standard_normal((2, 1, 8, 8)), [])

    print("Model:")
    net = UNet(base=4, depth=2, groups=2, seed=1)
    to64(net)
    y = (RNG.random((2, 1, 8, 8)) > 0.7).astype(float)

    def fb(x):
        z = net.forward(x)
        loss, dz = bce_dice(z, y)
        return loss, net.backward(dz)
    params = list(net.parameters())
    sub = [params[i] for i in RNG.choice(len(params), 8, replace=False)]
    ok &= check("UNet (depth 2, 8 params)", fb, RNG.standard_normal((2, 1, 8, 8)), sub)

    print("all ok" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

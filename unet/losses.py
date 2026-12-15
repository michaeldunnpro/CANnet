"""Segmentation losses on logits, each returning (loss, dL/dlogits).

The default is BCE + soft Dice, the nnU-Net choice: BCE gives well-behaved
per-pixel gradients early on, Dice (Milletari et al. 2016) counters the
imbalance between the few spot pixels and the many background pixels.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce_with_logits(z, y):
    """Mean binary cross-entropy, numerically stable form."""
    loss = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(loss.mean()), (sigmoid(z) - y) / z.size


def soft_dice(z, y, smooth=1.0):
    """1 - soft Dice over the whole batch ("batch Dice")."""
    p = sigmoid(z)
    inter = (p * y).sum()
    den = p.sum() + y.sum() + smooth
    dice = (2 * inter + smooth) / den
    ddice_dp = (2 * y * den - (2 * inter + smooth)) / den ** 2
    return float(1 - dice), -ddice_dp * p * (1 - p)


def bce_dice(z, y, w_dice=1.0):
    lb, gb = bce_with_logits(z, y)
    ld, gd = soft_dice(z, y)
    return lb + w_dice * ld, gb + w_dice * gd


def dice_score(p, y, thr=0.5):
    """Hard Dice of thresholded probabilities (1 when both are empty)."""
    a = p > thr
    b = y > 0.5
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)

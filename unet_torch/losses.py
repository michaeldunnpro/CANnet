"""Losses on logits. bce_dice matches the numpy version; bce_tversky trades
precision for recall (Tversky loss, Salehi et al. 2017, arXiv:1706.05721):

    TI = TP / (TP + alpha FP + beta FN),   loss = 1 - TI

With beta > alpha a missed spot pixel costs more than a false one, so faint
spots are pushed over the threshold.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bce(z, y, pos_weight=1.0):
    pw = torch.tensor(pos_weight, device=z.device, dtype=z.dtype)
    return F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)


def soft_dice(z, y, smooth=1.0):
    p = torch.sigmoid(z)
    inter = (p * y).sum()
    return 1 - (2 * inter + smooth) / (p.sum() + y.sum() + smooth)


def tversky(z, y, alpha=0.3, beta=0.7, smooth=1.0):
    p = torch.sigmoid(z)
    tp = (p * y).sum()
    fp = (p * (1 - y)).sum()
    fn = ((1 - p) * y).sum()
    return 1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


def make_loss(name="bce_dice", alpha=0.3, beta=0.7, pos_weight=1.0):
    if name == "bce_dice":
        return lambda z, y: bce(z, y, pos_weight) + soft_dice(z, y)
    if name == "bce_tversky":
        return lambda z, y: bce(z, y, pos_weight) + tversky(z, y, alpha, beta)
    raise ValueError(f"unknown loss {name!r}")

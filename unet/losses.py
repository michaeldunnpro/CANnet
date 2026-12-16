"""Losses on logits. bce_dice matches the numpy version; bce_tversky trades
precision for recall (Tversky loss, Salehi et al. 2017, arXiv:1706.05721):

    TI = TP / (TP + alpha FP + beta FN),   loss = 1 - TI

With beta > alpha a missed spot pixel costs more than a false one, so faint
spots are pushed over the threshold.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bce(z, y, pos_weight=1.0, w=None):
    pw = torch.tensor(pos_weight, device=z.device, dtype=z.dtype)
    if w is None:
        return F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
    l = F.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction="none")
    return (l * w).sum() / w.sum().clamp_min(1)


def soft_dice(z, y, smooth=1.0, w=None):
    p = torch.sigmoid(z)
    if w is not None:
        p, y = p * w, y * w
    inter = (p * y).sum()
    return 1 - (2 * inter + smooth) / (p.sum() + y.sum() + smooth)


def tversky(z, y, alpha=0.3, beta=0.7, smooth=1.0, w=None):
    p = torch.sigmoid(z)
    if w is not None:
        p, y = p * w, y * w
    tp = (p * y).sum()
    fp = (p * (1 - y)).sum()
    fn = ((1 - p) * y).sum()
    return 1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


def focal(z, y, gamma=2.0, alpha=0.75):
    """Focal loss (Lin et al. 2017, arXiv:1708.02002): down-weights easy pixels,
    so the rare, hard (faint) spot pixels dominate the gradient."""
    p = torch.sigmoid(z)
    ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    a = alpha * y + (1 - alpha) * (1 - y)
    return (a * (1 - pt) ** gamma * ce).mean() * 10  # x10 keeps it on the scale of BCE


def focal_tversky(z, y, alpha=0.3, beta=0.7, gamma=0.75, smooth=1.0):
    """Focal Tversky (Abraham & Khan 2019, arXiv:1810.07842): (1 - TI)^gamma."""
    return tversky(z, y, alpha, beta, smooth).clamp_min(0) ** gamma


def per_image_dice(z, y, smooth=1.0):
    """Soft Dice averaged over images rather than over the batch, so an image
    whose only spot is faint counts as much as one with a large, deep spot."""
    p = torch.sigmoid(z).flatten(1)
    y = y.flatten(1)
    inter = (p * y).sum(1)
    return (1 - (2 * inter + smooth) / (p.sum(1) + y.sum(1) + smooth)).mean()


def false_spot_penalty(z, y, w=None, window=16, margin=3):
    """Penalty for false spots: the image is cut into window x window tiles, the
    pixels within `margin` px of a true spot are masked out, and the highest
    probability left in each tile is averaged. Pixel-wise BCE barely notices a
    small, faint false blob (few pixels); this term charges it as much as a large
    one, because it only looks at each tile's peak."""
    p = torch.sigmoid(z.float())
    near = F.max_pool2d(y.float(), 2 * margin + 1, stride=1, padding=margin)
    keep = 1 - near
    if w is not None:
        keep = keep * w
    peak = F.max_pool2d(p * keep, window, stride=window, ceil_mode=True)
    return peak.mean()


def make_loss(name="bce_dice", alpha=0.3, beta=0.7, pos_weight=1.0, fp_weight=0.0, fp_window=16):
    base = _make_base(name, alpha, beta, pos_weight)
    if not fp_weight:
        return base

    def loss(z, y, w=None):
        l = base(z, y, w) if w is not None else base(z, y)
        return l + fp_weight * false_spot_penalty(z, y, w, fp_window)
    return loss


def _make_base(name, alpha, beta, pos_weight):
    if name == "focal_dice":
        return lambda z, y: focal(z, y) + soft_dice(z, y)
    if name == "bce_focal_tversky":
        return lambda z, y: bce(z, y, pos_weight) + focal_tversky(z, y, alpha, beta)
    if name == "bce_dice_img":
        return lambda z, y: bce(z, y, pos_weight) + per_image_dice(z, y)
    if name == "bce_dice":  # w: optional pixel weights, 0 = ignore (pseudo-labelled real images)
        return lambda z, y, w=None: bce(z, y, pos_weight, w) + soft_dice(z, y, w=w)
    if name == "bce_tversky":
        return lambda z, y, w=None: bce(z, y, pos_weight, w) + tversky(z, y, alpha, beta, w=w)
    raise ValueError(f"unknown loss {name!r}")


LOSSES = ["bce_dice", "bce_tversky", "focal_dice", "bce_focal_tversky", "bce_dice_img"]

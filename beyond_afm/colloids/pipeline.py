"""Detection with the project's pipeline (core U-Net -> hysteresis regions -> small accept/reject
CNN) and with trackpy (Crocker-Grier), both returning particle centres in native px."""
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

from common import REPO, UP

sys.path[:0] = [str(REPO / "unet"), str(REPO / "reject")]
import config as C  # noqa: E402
from cascade import CROP, load_clf, load_net, low, score  # noqa: E402
from data import prepare  # noqa: E402
from halo_eval import predict  # noqa: E402

MIN_AREA = max(1, C.MIN_AREA_PX // 4)  # as reject/cascade.py, on the net grid


def stack_inputs(net_frames):
    """(T, h, w) net-grid frames (particles bright) -> (T, 3, h, w) U-Net inputs: frames t-1, t, t+1
    (the AFM pipeline's neighbouring biases), each normalised on its own. Ends repeat."""
    prep = np.stack([prepare(f, 1) for f in net_frames])
    idx = np.arange(len(prep))
    return np.stack([prep[np.clip(idx - 1, 0, len(idx) - 1)], prep, prep[np.clip(idx + 1, 0, len(idx) - 1)]], 1)


def to_native(r, c):
    """Net-grid coordinates -> native px (to_net is ndimage.zoom(order=1) by UP)."""
    return r / UP, c / UP


def regions_to_points(X, P, cand, keep=None):
    """Candidate regions -> DataFrame of centres (prob-weighted centroid), native px."""
    rows = []
    for j, (i, k) in enumerate(zip(cand["image"], cand["region"])):
        if keep is not None and not keep[j]:
            continue
        rows.append((int(i), int(k), j))
    by_img = {}
    for i, k, j in rows:
        by_img.setdefault(i, []).append((k, j))
    out = []
    for i, ks in by_img.items():
        lab = cand["_labs"][i]
        ids = [k for k, _ in ks]
        com = ndimage.center_of_mass(P[i] * (lab > 0), lab, ids)
        peak = ndimage.maximum(P[i], lab, ids)
        for (k, j), (r, c), pk in zip(ks, com, peak):
            y, x = to_native(r, c)
            out.append(dict(frame=i, y=y, x=x, p_unet=float(pk),
                            p_clf=float(cand["p_clf"][j]) if "p_clf" in cand else np.nan))
    return pd.DataFrame(out, columns=["frame", "y", "x", "p_unet", "p_clf"])


def fast_candidates(X, P, seed_thr, min_area):
    """reject/cascade.py's candidates() without the hand features (the CNN does not use them),
    which loop over whole frames per region and are far too slow on ~650 regions per frame.
    Same crops: the input frames, the U-Net probability and the region's own mask, 32 x 32."""
    from predict import hysteresis
    h = CROP // 2
    crops, img_idx, regs, labs = [], [], [], []
    for i, (x, p) in enumerate(zip(X, P)):
        lab = hysteresis(p, seed_thr, low(seed_thr), min_area)
        labs.append(lab)
        n = lab.max()
        if not n:
            continue
        xp = np.pad(x, ((0, 0), (h, h), (h, h)), mode="reflect")
        pp, lp = np.pad(p, h), np.pad(lab, h)
        for k, (r, c) in enumerate(ndimage.center_of_mass(np.ones_like(p), lab, np.arange(1, n + 1)), 1):
            r, c = int(round(r)) + h, int(round(c)) + h
            sl = (slice(r - h, r + h), slice(c - h, c + h))
            crops.append(np.concatenate([xp[(slice(None),) + sl], pp[sl][None],
                                         (lp[sl] == k)[None].astype(np.float32)]).astype(np.float32))
            img_idx.append(i)
            regs.append(k)
    return dict(crops=np.stack(crops) if crops else np.zeros((0, X.shape[1] + 2, CROP, CROP), np.float32),
                image=np.array(img_idx, int), region=np.array(regs, int), _labs=labs)


def predict_fast(net, X, batch=4, flips=True):
    """halo_eval.predict, optionally without the flip averaging (4x faster on whole frames)."""
    import torch
    if flips:
        return predict(net, X, batch=batch)
    from data import pad_to_multiple
    Xp, (h, w) = pad_to_multiple(X, 2 ** net.config["depth"])
    out = []
    with torch.no_grad():
        for i in range(0, len(Xp), batch):
            out.append(net(torch.from_numpy(np.ascontiguousarray(Xp[i:i + batch]))).sigmoid()[:, 0, :h, :w].numpy())
    return np.concatenate(out)


def unet_detect(X, core_path, clf_path=None, seed_thr=0.3, batch=4, flips=True):
    """Run the core U-Net on inputs X (N, 3, h, w), cut regions with hysteresis at `seed_thr`,
    and score each with the classifier. Returns (points DataFrame with p_clf, probability maps).
    Keep rows with p_clf >= a cut for the cascade, or use seed_thr alone for the U-Net alone."""
    import torch
    net, _ = load_net(core_path, 0)
    with torch.no_grad():
        P = predict_fast(net, X, batch=batch, flips=flips)
    cand = fast_candidates(X, P, seed_thr, MIN_AREA)
    if clf_path:
        clf, kind = load_clf(clf_path)
        if kind != "cnn":
            raise ValueError("only the CNN classifier (cascade.py train --kind cnn) is supported here")
        cand["p_clf"] = score(clf, cand["crops"])
    return regions_to_points(X, P, cand), P


def trackpy_detect(native_frames, diameter=11, minmass=20, invert=True, **kw):
    """trackpy.batch on native frames; defaults are the trackpy walkthrough's settings for this
    video (dark particles, so invert=True)."""
    import trackpy as tp
    tp.quiet()
    f = tp.batch(np.asarray(native_frames), diameter, invert=invert, minmass=minmass,
                 processes=1, **kw)
    return f.reset_index(drop=True)

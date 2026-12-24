#!/usr/bin/env python3
"""Run the neighbouring-bias U-Net on real .ibw sweeps and show the spots it finds.

    python unet/predict.py 2                                  # bundled weights
    python unet/predict.py "datasets/Dataset 2"               # same, by folder
    python unet/predict.py 2 --weights out/train/unet_run/weights.pt
    python unet/predict.py 2 --per-frame --bias -0.8 -1.5
    python unet/predict.py 1 --threshold 0.6                  # fewer stray regions

(python afm.py run "Dataset 2" runs this; outputs are described in out/README.md.)

Two models run on every image when the halo model is available (bundled
unet/weights/unet_halo_sweep.npz, or --halo-weights; --no-halo turns it off):
  core model  the half-max region of each spot (the spot itself, as before)
  halo model  the wider region around each spot where its current is still at
              least 10 % of its peak contrast (train.py --target halo)
and they are combined in two ways:
  1. false-spot rejection: a core region is kept only if at least
     --halo-support (default 0.9) of its pixels lie inside a halo region; the
     rejected ones are drawn orange in the overlays and counted in
     background.csv (n_rejected)
  2. background current: every halo region is left out of the background as
     well as each spot grown by --bg-margin-px, so the spots' tails do not leak
     into it

--joint (off by default) looks at the whole sweep once more after that: a faint
mark that the U-Net let go becomes a spot if marks at the same place at the
neighbouring biases back it up (unet/joint.py). It only adds spots, and spots.csv
gets a column `joint` that is 1 for them.

For every image the frames at the neighbouring biases of the same dataset are
found automatically (the ends of a sweep repeat the end frame), so pass the
whole dataset even if --bias picks a few images. Flip averaging, hysteresis
thresholds (a spot needs one pixel above --threshold and covers the connected
pixels above --threshold-low) and overlays. Outputs go to out/<dataset>/ (for
several datasets at once: out/predictions/), figures in images/ and CSV files in
quant/:

  spots.csv       one row per spot: image, source, bias, track_id (same defect
                  across biases, see tracking.py; 0 = not on a defect; a defect
                  that comes out split has several rows in one image), x_nm, y_nm, area_nm2,
                  eq_diam_nm (diameter of a circle of that area), halo_eq_diam_nm
                  (the same for the halo region around the spot, when the halo
                  model runs; spots sharing one halo share its size), mean_current_nA,
                  unc_total_nA, background_nA, unc_total_background_nA
                  (unc_total = pixel/line noise and frame-to-frame repeatability
                  added in quadrature; see the comment above repeat_unc)
  background.csv  one row per image (also images without spots): mean current
                  outside all detected spots (--bg-margin-px around each left out)
                  and all halo regions, its total uncertainty, the fraction of the
                  image it covers, and n_rejected (core regions without halo support)
  tracks.csv      one row per track: source, track_id, how many images it was
                  detected in, its bias range, median position and size
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "synthetic"))
import config as C  # noqa: E402
from data import flip, pad_to_multiple, prepare, prepare_pair, prepare_stack  # noqa: E402
import numpy_unet  # noqa: E402

import common as cm  # noqa: E402
import joint as joint_sweep  # noqa: E402
import sort_spots as ss  # noqa: E402
import tracking  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers (1-4), folders of .ibw files, or .ibw files")
    p.add_argument("--weights", default=None,
                   help="a .pt from train.py or a numpy-format .npz (default: config.WEIGHTS, "
                        "else the bundled weights)")
    p.add_argument("--sensitive", action="store_true",
                   help="use the bundled sensitivity-tuned weights (finds more faint spots, larger regions)")
    p.add_argument("--backend", choices=["numpy", "torch"], default=C.BACKEND,
                   help="numpy (default, no PyTorch needed; uses .npz weights) or torch "
                        "(.pt weights, can use a GPU / Apple Metal via --device)")
    p.add_argument("--device", default=None, help=f"torch backend only: cuda / mps / cpu / auto (config: {C.DEVICE})")
    p.add_argument("--bias", type=float, nargs="*", default=None, help="only these biases (V)")
    p.add_argument("--per-frame", action="store_true", help="one image per frame instead of per bias")
    p.add_argument("--bin", type=int, default=None, help="input binning (default: as trained)")
    p.add_argument("--threshold", type=float, default=C.THRESHOLD)
    p.add_argument("--threshold-low", type=float, default=C.THRESHOLD_LOW)
    p.add_argument("--no-tta", action="store_true", help="skip the flip averaging")
    p.add_argument("--min-area-px", type=int, default=C.MIN_AREA_PX)
    p.add_argument("--no-compare", action="store_true", help="skip the classical half-max comparison")
    p.add_argument("--bg-margin-px", type=int, default=3,
                   help="pixels around each detected spot left out of the background current")
    g = p.add_argument_group("halo model")
    g.add_argument("--halo-weights", default=None,
                   help="weights of the halo model (train.py --target halo); default: the bundled "
                        "unet/weights/unet_halo_sweep.npz if it exists")
    g.add_argument("--no-halo", action="store_true", help="run the core (spot) model alone, as before")
    g.add_argument("--halo-threshold", type=float, default=C.HALO_THRESHOLD,
                   help="a halo region must reach this halo probability somewhere (hysteresis down "
                        "to --threshold-low, like the spots)")
    g.add_argument("--halo-support", type=float, default=C.HALO_SUPPORT,
                   help="keep a spot only if at least this fraction of its pixels is inside a halo "
                        "region (0 = no rejection; the halo still shapes the background)")
    g = p.add_argument_group("deciding the sweep together")
    g.add_argument("--joint", action="store_true",
                   help="also keep faint spots that the images at neighbouring biases back up (unet/joint.py); "
                        "only adds spots, marked 1 in the joint column of spots.csv")
    g.add_argument("--joint-settings", default=str(joint_sweep.SETTINGS), help=argparse.SUPPRESS)
    p.add_argument("--track-gate-scale", type=float, default=tracking.GATE_SCALE,
                   help="tracking: link spots at neighbouring biases if their centres are within "
                        "scale x (sum of their radii); see tracking.py")
    p.add_argument("--track-mode", default=tracking.MODE, choices=["baseline", "sequential"],
                   help="tracking: baseline = defects from the most consistent images, split pieces merged, "
                        "short-lived extras get track_id 0 (default); sequential = the tracker before 2026-12-17")
    p.add_argument("--track-max-gap", type=int, default=tracking.MAX_GAP,
                   help="tracking: images a track may skip without a detection (default: no limit)")
    p.add_argument("--max-figures", type=int, default=12)
    p.add_argument("--out", default=None,
                   help="output folder; figures go to images/, CSV files to quant/ "
                        "(default: out/<dataset>, or out/predictions for several datasets)")
    p.add_argument("--show", action="store_true")
    return p.parse_args(argv)


def load_model(path, device, sensitive=False, backend="numpy"):
    """Load weights for one of the two prediction backends.

    numpy: a .npz from export_numpy.py (default: the bundled unet_spots_sweep.npz). A .pt
           is converted on the fly if PyTorch is installed.
    torch: a .pt checkpoint (default: config WEIGHTS if trained, else the bundled .pt).
    """
    if path is None and sensitive:
        path = C.BUNDLED_SENSITIVE
    if backend == "numpy":
        if path is None:
            path = C.BUNDLED_WEIGHTS_NPZ
        path = Path(path)
        if path.suffix == ".pt":
            npz = path.with_suffix(".npz")
            if not npz.exists() or npz.stat().st_mtime < path.stat().st_mtime:
                try:
                    from export_numpy import export
                except ImportError:  # pragma: no cover
                    raise SystemExit(f"{path} is a PyTorch file; export it with unet/export_numpy.py "
                                     f"(needs PyTorch) or use the .npz") from None
                export(path, npz)
                print(f"Exported {path} -> {npz}")
            path = npz
        net = numpy_unet.NumpyUNet.load(path)
        return net, net.meta, str(path)
    if path is None:
        path = C.WEIGHTS if Path(C.WEIGHTS).exists() else C.BUNDLED_WEIGHTS
    path = str(path)
    net, meta = load_torch(path)
    return net.to(device).eval(), meta, path


def load_torch(path):
    """A PyTorch model from a .pt checkpoint, an .npz from export_numpy.py (e.g. the
    bundled halo model) or an .npz of the earlier numpy U-Net. Returns (net, meta)."""
    path = str(path)
    if not path.endswith(".npz"):
        from model import load_model as load_arch
        return load_arch(path)
    import json
    with np.load(path, allow_pickle=False) as d:
        if "__config__" not in d.files:  # earlier numpy U-Net format
            from model import load_numpy_weights
            return load_numpy_weights(path)
        import torch
        from model import ARCHS
        cfg = json.loads(str(d["__config__"]))
        meta = json.loads(str(d["__meta__"]))
        arch = cfg.pop("arch", "unet")
        net = ARCHS[arch](**cfg)
        net.config["arch"] = arch
        net.load_state_dict({k: torch.from_numpy(d[k]) for k in d.files if not k.startswith("__")})
    return net, meta


def _forward(net, x, device):
    """Logits of a (N, C, H, W) float32 batch with either backend, as numpy."""
    if isinstance(net, numpy_unet.NumpyUNet):
        return net(x)
    import torch
    with torch.no_grad():
        return net(torch.from_numpy(np.ascontiguousarray(x)).to(device)).float().cpu().numpy()


def run_model(net, flat, b, device, tta=True, diff=None, stack=None, all_channels=False):
    """diff: half the Trace - Retrace difference, for two-channel models.
    stack: flattened frames at neighbouring biases (centre in the middle), for sweep models.
    Returns the probability map of output channel 0, or (all_channels) a list with one map
    per output channel (joint core + halo model: [core, halo])."""
    if stack is not None:
        x = prepare_stack(stack, b)
    else:
        x = prepare_pair(flat, diff, b) if net.config["in_ch"] == 2 else prepare(flat, b)[None]
    xp, (h, w) = pad_to_multiple(x[None], 2 ** net.config["depth"])
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    # the flipped copies go through the network as one batch, then are flipped back and averaged
    z = _forward(net, np.concatenate([np.ascontiguousarray(flip(xp, f)) for f in flips]).astype(np.float32), device)
    prob = np.mean([numpy_unet.sigmoid(np.flip(z[i:i + 1], f) if f else z[i:i + 1])
                    for i, f in enumerate(flips)], axis=0)
    if all_channels:
        return [_to_full(prob[0, c, :h, :w].astype(np.float32), flat, b) for c in range(prob.shape[1])]
    return _to_full(prob[0, 0, :h, :w].astype(np.float32), flat, b)


def _to_full(prob, flat, b):
    """Binned probability map -> the full resolution of flat (edge rows/columns repeated)."""
    if b > 1:
        prob = ndimage.zoom(prob, b, order=1)
    full = np.zeros(flat.shape, np.float32)
    hh, ww = min(prob.shape[0], flat.shape[0]), min(prob.shape[1], flat.shape[1])
    full[:hh, :ww] = prob[:hh, :ww]
    if hh < flat.shape[0]:
        full[hh:] = full[hh - 1]
    if ww < flat.shape[1]:
        full[:, ww:] = full[:, ww - 1:ww]
    return full


def hysteresis(prob, high, low, min_area):
    """Connected regions above `low` that reach `high` somewhere and are big enough."""
    lab, n = ndimage.label(prob > min(low, high))
    if n == 0:
        return lab
    idx = np.arange(1, n + 1)
    peak = np.asarray(ndimage.maximum(prob, lab, idx))
    size = np.asarray(ndimage.sum(np.ones_like(prob), lab, idx))
    keep = np.zeros(n + 1, bool)
    keep[1:] = (peak >= high) & (size >= min_area)
    out, _ = ndimage.label(keep[lab])
    return out


def halo_filter(lab, halo, support=C.HALO_SUPPORT):
    """Keep the core regions with at least `support` of their pixels inside the halo
    mask. Returns (relabelled kept regions, bool map of the rejected ones, n rejected)."""
    n = int(lab.max())
    if n == 0:
        return lab, np.zeros(lab.shape, bool), 0
    idx = np.arange(1, n + 1)
    frac = np.asarray(ndimage.mean(halo.astype(float), lab, idx))
    keep = np.zeros(n + 1, bool)
    keep[1:] = frac >= support
    rejected = (lab > 0) & ~keep[lab]
    out, _ = ndimage.label(keep[lab])
    return out, rejected, int(n - keep[1:].sum())


def own_halo(halo_lab, reg):
    """The halo region(s) that overlap one spot region, together with the spot."""
    ks = np.unique(halo_lab[reg])
    ks = ks[ks > 0]
    return np.isin(halo_lab, ks) | reg


def classical(img, flat, dets, fwhm, sargs):
    out = []
    for det in dets:
        m, hm, reg = ss.measure(img, flat, det, dets, fwhm, sargs)
        if reg is not None:
            out.append((m, reg))
    return out


def draw_overlay(ax, img, flat, lab, refs, title, halo=None, rejected=None):
    """Cyan: spots (core model); white dashed: halo regions; orange: core regions
    rejected for lack of halo support; lime dashed / red dotted: classical half-max."""
    ext = [0, flat.shape[1] * img.dx, flat.shape[0] * img.dy, 0]
    lo, hi = np.percentile(flat, [1, 99])
    ax.imshow(flat, cmap="magma", vmin=lo, vmax=hi, extent=ext)
    X = (np.arange(flat.shape[1]) + 0.5) * img.dx
    Y = (np.arange(flat.shape[0]) + 0.5) * img.dy
    for m, reg in refs:
        ax.contour(X, Y, reg, [0.5], colors="lime" if m["good"] else "r",
                   linestyles="--" if m["good"] else ":", linewidths=1.0)
    if halo is not None and halo.any():
        ax.contour(X, Y, halo > 0, [0.5], colors="w", linestyles="--", linewidths=0.9)
    if rejected is not None and rejected.any():
        ax.contour(X, Y, rejected, [0.5], colors="orange", linewidths=1.0)
    for k in range(1, lab.max() + 1):
        ax.contour(X, Y, lab == k, [0.5], colors="c", linewidths=1.2)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def figure(img, flat, prob, lab, refs, path, show, halo=None, rejected=None):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    ext = [0, flat.shape[1] * img.dx, flat.shape[0] * img.dy, 0]
    lo, hi = np.percentile(flat, [1, 99])
    im0 = axs[0].imshow(flat, cmap="magma", vmin=lo, vmax=hi, extent=ext)
    axs[0].set_title(f"{img.name}: flattened current (nA)")
    axs[0].set_xlabel("x (nm)")
    axs[0].set_ylabel("y (nm)")
    fig.colorbar(im0, ax=axs[0], fraction=0.046)
    im1 = axs[1].imshow(prob, cmap="viridis", vmin=0, vmax=1, extent=ext)
    axs[1].set_title("U-Net spot probability" + ("\n(white dashed: halo regions)" if halo is not None else ""))
    axs[1].set_xlabel("x (nm)")
    if halo is not None and halo.any():
        X = (np.arange(flat.shape[1]) + 0.5) * img.dx
        Y = (np.arange(flat.shape[0]) + 0.5) * img.dy
        axs[1].contour(X, Y, halo > 0, [0.5], colors="w", linestyles="--", linewidths=0.9)
    fig.colorbar(im1, ax=axs[1], fraction=0.046)
    title = "U-Net (cyan) vs half-max\n(green dashed: good, red dotted: bad)"
    if halo is not None:
        title = "U-Net spots (cyan), halos (white dashed),\nno halo support (orange); half-max green/red"
    draw_overlay(axs[2], img, flat, lab, refs, title, halo, rejected)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if not show:
        plt.close(fig)


def sweep_neighbours(images, k):
    """For sweep models: map each image to the k images of the same source at the
    neighbouring biases (0.1 V steps; the same frame of the pair in per-frame mode),
    centre in the middle. At the ends of the sweep the end image is repeated."""
    out, half = {}, k // 2
    by_src = {}
    for im in images:
        by_src.setdefault(im.source, []).append(im)
    for ims in by_src.values():
        ims = sorted(ims, key=lambda im: (round(im.bias, 2), im.name))
        biases = sorted({round(im.bias, 2) for im in ims})
        g = max(1, round(len(ims) / len(biases)))  # images per bias
        for i, im in enumerate(ims):
            out[id(im)] = [ims[min(max(i + d * g, i % g), len(ims) - g + i % g)]
                           for d in range(-half, half + 1)]
    return out


# --------------------------------------------------------------------------
# Uncertainties of a mean current (all in nA)
#
# Two independent components are estimated for every mean current, and only
# their sum in quadrature is written to the CSV files:
#
#   noise   pixel noise and scan-line streaks inside one image, measured on the
#           half Trace - Retrace map (the spots cancel there, the noise does not)
#   repeat  frame-to-frame repeatability: each bias has two frames (two runs);
#           the same mean is taken in every frame and the standard error of
#           those per-frame means is used, std(ddof=1) / sqrt(n_frames). For the
#           usual two frames this is half their difference. It holds tip-state
#           changes and drift between the runs, which the noise term cannot see,
#           and is usually the larger of the two at forward bias. With
#           --per-frame (one frame per image) it is 0.
#
#   total = sqrt(noise**2 + repeat**2)
# --------------------------------------------------------------------------

def repeat_unc(img, mask):
    """Frame-to-frame (repeat) uncertainty of the mean over mask: standard error of
    the per-frame means. 0 when the image holds a single frame."""
    maps = getattr(img, "frame_maps", None) or []
    if len(maps) < 2:
        return 0.0
    m = np.array([np.asarray(f, float)[mask].mean() for f in maps])
    return float(m.std(ddof=1) / np.sqrt(len(m)))


def region_current(img, reg):
    """Mean current over one predicted region and its total uncertainty (both nA).

    mean_current_nA  mean of the averaged current map (Trace and Retrace, all frames at
                     this bias) over the region
    unc_total_nA     sqrt(noise**2 + repeat**2), see the block above:
                       noise  - the region is moved to 64 random places on the half
                                Trace - Retrace map and the robust spread of those
                                means is taken (noise of a mean over this region's shape)
                       repeat - standard error of the region's mean over the frames
                     Each spot is treated as an independent measurement.
    """
    mean = float(img.raw[reg].mean())
    noise = 0.0
    if img.trace is not None and img.retrace is not None:
        d = 0.5 * (np.asarray(img.trace, float) - np.asarray(img.retrace, float))
        shifts = np.random.default_rng(0).integers(0, d.shape, size=(64, 2))
        noise = cm.robust_std([d[np.roll(reg, tuple(v), (0, 1))].mean() for v in shifts])
    repeat = repeat_unc(img, reg)
    return dict(mean_current_nA=mean, unc_total_nA=float(np.hypot(noise, repeat)))


def background_current(img, lab, margin_px=3, halo=None):
    """Mean current of one image outside every detected spot and its total uncertainty (nA).

    background_nA            mean of the averaged current map over all pixels that are
                             more than margin_px from any detected spot and outside every
                             halo region (halo: bool map from the halo model, or None), so
                             the spot tails are left out
    unc_total_background_nA  sqrt(noise**2 + repeat**2), see the block above:
                               noise  - from the half Trace - Retrace map, but the
                                        background covers almost the whole image, so it
                                        cannot be moved around as for the spots; instead
                                        each scan line is one independent sample: the
                                        spread of the per-line noise means over the
                                        background / sqrt(lines)
                               repeat - standard error of the background mean over the
                                        frames (same pixels in every frame)
    """
    spots = lab > 0
    if margin_px > 0 and spots.any():
        spots = ndimage.binary_dilation(spots, iterations=margin_px)
    if halo is not None:
        spots = spots | halo
    bg = ~spots
    if not bg.any():
        return dict(background_nA=float("nan"), unc_total_background_nA=float("nan"), background_frac=0.0)
    mean = float(img.raw[bg].mean())
    noise = 0.0
    if img.trace is not None and img.retrace is not None:
        d = 0.5 * (np.asarray(img.trace, float) - np.asarray(img.retrace, float))
        n = bg.sum(axis=1)
        lines = n >= 8
        if lines.sum() >= 3:
            line_means = (d * bg).sum(axis=1)[lines] / n[lines]
            noise = float(line_means.std(ddof=1) / np.sqrt(lines.sum()))
    repeat = repeat_unc(img, bg)
    return dict(background_nA=mean, unc_total_background_nA=float(np.hypot(noise, repeat)),
                background_frac=float(bg.mean()))


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.backend == "torch":
        C.setup_threads()
        device = C.get_device(args.device)
    else:
        device = "cpu (numpy)"
    net, meta, wpath = load_model(args.weights, device, args.sensitive, args.backend)
    b = args.bin or meta.get("bin", C.BIN)
    print(f"Loaded {wpath} on {device} (epoch {meta.get('epoch')}), input bin {b}, "
          f"thresholds {args.threshold}/{args.threshold_low}, flip TTA {'off' if args.no_tta else 'on'}")
    halo_net = None
    joint = net.config.get("out_ch", 1) == 2  # one net with core (channel 0) and halo (channel 1) outputs
    if joint and args.no_halo:
        print(f"{wpath} is a joint core + halo model; --no-halo: its halo output is ignored")
    elif joint:
        halo_net = net
        if args.halo_weights:
            print(f"Note: {wpath} is a joint core + halo model, so --halo-weights is ignored")
        print(f"Joint core + halo model: spots need {args.halo_support:g} of their area inside a halo; "
              f"halos are left out of the background")
    if not args.no_halo and not joint:
        hpath = args.halo_weights or (C.BUNDLED_HALO_NPZ if C.BUNDLED_HALO_NPZ.exists() else None)
        if hpath is None:
            print("No halo model (unet/weights/unet_halo_sweep.npz or --halo-weights): spots only")
        else:
            halo_net, hmeta, hpath = load_model(hpath, device, False, args.backend)
            if hmeta.get("target") != "halo":
                print(f"Warning: {hpath} was not trained with --target halo")
            if hmeta.get("bin", b) != b or halo_net.config["in_ch"] != net.config["in_ch"]:
                sys.exit(f"{hpath} does not take the same input as {wpath}")
            print(f"Halo model {hpath} (epoch {hmeta.get('epoch')}): spots need {args.halo_support:g} of "
                  f"their area inside a halo; halos are left out of the background")
    sargs = ss.parse_args(["x"])
    out = Path(args.out) if args.out else (cm.out_dir(args.sources[0]) if len(args.sources) == 1
                                           else REPO / "out" / "predictions")
    images_dir, quant = out / "images", out / "quant"  # figures | CSV files
    images_dir.mkdir(parents=True, exist_ok=True)
    quant.mkdir(parents=True, exist_ok=True)

    images = cm.load_images(args.sources, average=not args.per_frame)
    sweep = bool(meta.get("sweep"))
    if not sweep:
        print(f"Note: {wpath} is a single-frame model, not a neighbouring-bias one")
    neighbours = sweep_neighbours(images, net.config["in_ch"]) if sweep else {}
    flat_cache = {}

    def flat_of(im):
        if id(im) not in flat_cache:
            flat_cache[id(im)] = cm.flatten_and_detect(im, cm.default_fwhm_nm(im))
        return flat_cache[id(im)]

    maps, backed = {}, {}  # --joint: maps of every image, marks decided over the whole sweep
    if args.joint:
        q = joint_sweep.load(args.joint_settings)
        for src in dict.fromkeys(im.source for im in images):
            ims = [im for im in images if im.source == src]
            why = joint_sweep.usable(ims, q) if sweep and b == 2 else "needs a neighbouring-bias model with input bin 2"
            if why:
                print(f"--joint left out for {src}: {why}")
                continue
            for im in ims:
                maps[id(im)] = run_model(net, flat_of(im)[0], b, device, not args.no_tta, None,
                                         [flat_of(j)[0] for j in neighbours[id(im)]], all_channels=joint)
            core = {k: v[0] if joint else v for k, v in maps.items()}
            marks = joint_sweep.decide([(im.bias, prepare(flat_of(im)[0], b), core[id(im)][::b, ::b]) for im in ims], q)
            backed.update({id(im): m for im, m in zip(ims, marks)})

    if args.bias:
        images = [im for im in images if any(abs(im.bias - v) < 0.051 for v in args.bias)]
    if not images:
        sys.exit("No images match")
    rows, per_src, ious, bg_rows = [], {}, [], []
    for n_img, img in enumerate(images):
        fwhm = cm.default_fwhm_nm(img)
        flat, dets, _ = flat_of(img)
        diff = ss.trace_retrace_diff(img) if net.config["in_ch"] == 2 and not sweep else None
        stack = [flat_of(im)[0] for im in neighbours[id(img)]] if sweep else None
        if id(img) in maps:
            prob, prob_h = maps[id(img)] if joint else (maps[id(img)], None)
        elif joint:
            prob, prob_h = run_model(net, flat, b, device, not args.no_tta, diff, stack, all_channels=True)
        else:
            prob = run_model(net, flat, b, device, not args.no_tta, diff, stack)
        lab = hysteresis(prob, args.threshold, args.threshold_low, args.min_area_px)
        halo, rejected, n_rej = None, None, 0
        if halo_net is not None:
            if not joint:
                prob_h = run_model(halo_net, flat, b, device, not args.no_tta, diff, stack)
            halo = hysteresis(prob_h, args.halo_threshold, min(args.threshold_low, args.halo_threshold),
                              args.min_area_px) > 0
            lab, rejected, n_rej = halo_filter(lab, halo, args.halo_support)
        n_own = int(lab.max())
        if id(img) in backed:
            lab, _ = joint_sweep.add_spots(lab, prob, backed[id(img)], b, args.min_area_px)
        if not sweep:
            flat_cache.pop(id(img), None)
        refs = [] if args.no_compare else classical(img, flat, dets, fwhm, sargs)
        med = np.median(flat)
        start = len(rows)
        bgc = background_current(img, lab, args.bg_margin_px, halo)
        bg_rows.append(dict(image=img.name, source=img.source, bias=img.bias, n_spots=int(lab.max()),
                            n_rejected=n_rej, **bgc))
        halo_lab = ndimage.label(halo)[0] if halo is not None else None
        for k in range(1, lab.max() + 1):
            reg = lab == k
            yy, xx = np.nonzero(reg)
            row = dict(image=img.name, source=img.source, bias=img.bias, spot=k,
                       area_nm2=reg.sum() * img.dx * img.dy,
                       eq_diam_nm=2 * np.sqrt(reg.sum() * img.dx * img.dy / np.pi),
                       halo_eq_diam_nm=("" if halo_lab is None else
                                        2 * np.sqrt(own_halo(halo_lab, reg).sum() * img.dx * img.dy / np.pi)),
                       x_nm=(xx.mean() + 0.5) * img.dx, y_nm=(yy.mean() + 0.5) * img.dy,
                       polarity="bright" if flat[reg].mean() > med else "dark",
                       max_prob=float(prob[reg].max()), mean_prob=float(prob[reg].mean()),
                       touches_edge=bool(reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any()),
                       halfmax_good="", iou_halfmax="")
            row["joint"] = int(k > n_own)
            row.update(region_current(img, reg))
            row.update(background_nA=bgc["background_nA"], unc_total_background_nA=bgc["unc_total_background_nA"])
            best = max(refs, key=lambda mr: cm.iou(reg, mr[1]), default=None)
            if best is not None and cm.iou(reg, best[1]) > 0:
                row["halfmax_good"] = best[0]["good"]
                row["iou_halfmax"] = round(cm.iou(reg, best[1]), 3)
            rows.append(row)
        for m, reg in refs:
            if m["good"]:
                ks = np.unique(lab[reg])
                ks = ks[ks > 0]
                ious.append(max([cm.iou(lab == k, reg) for k in ks], default=0.0))
        sizes = ", ".join(f"{r['eq_diam_nm']:.1f}" for r in rows[start:])
        currents = ", ".join(f"{r['mean_current_nA']:.3g} ± {r['unc_total_nA']:.2g}" for r in rows[start:])
        print(f"  {img.name}: {lab.max()} spot(s)"
              + (f" ({n_rej} without halo support dropped)" if n_rej else "")
              + (f" ({lab.max() - n_own} added by --joint)" if lab.max() > n_own else "")
              + (f", sizes {sizes} nm, mean current {currents} nA" if sizes else "")
              + f"; background {bgc['background_nA']:.3g} ± {bgc['unc_total_background_nA']:.2g} nA")
        if n_img < args.max_figures:
            figure(img, flat, prob, lab, refs, images_dir / f"{img.name}.png", args.show, halo, rejected)
        per_src.setdefault(img.source, []).append((img, flat, lab, refs, halo, rejected))

    if len(images) > 1:
        for src, items in per_src.items():
            ncol = min(9, len(items))
            nrow = int(np.ceil(len(items) / ncol))
            fig, axs = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.1 * nrow + 0.4), squeeze=False)
            for ax in axs.flat:
                ax.axis("off")
            for ax, (img, flat, lab, refs, halo, rejected) in zip(axs.flat, items):
                draw_overlay(ax, img, flat, lab, refs, img.name, halo, rejected)
            fig.suptitle(f"{src}: U-Net (cyan) vs half-max (green dashed good, red dotted bad)"
                         + ("; halos white dashed, no halo support orange" if halo_net is not None else ""))
            fig.tight_layout()
            fig.savefig(images_dir / f"overview_{src}.png", dpi=90)
            plt.close(fig)

    # same defect across biases: track_id per spot (tracking.py), one row per track in tracks.csv
    track_summary = tracking.assign_tracks(rows, args.track_gate_scale, tracking.MIN_GATE_NM, args.track_max_gap,
                                           [(r["source"], r["bias"], r["image"]) for r in bg_rows],
                                           mode=args.track_mode, log=print)
    tracking.write_tracks(track_summary, quant / "tracks.csv")
    with open(quant / "spots.csv", "w", newline="") as fh:
        keys = ["image", "source", "bias", "track_id", "x_nm", "y_nm", "area_nm2", "eq_diam_nm",
                *(["halo_eq_diam_nm"] if halo_net is not None else []),
                "mean_current_nA", "unc_total_nA", "background_nA", "unc_total_background_nA",
                *(["joint"] if args.joint else [])]
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(quant / "background.csv", "w", newline="") as fh:  # one row per image, also without spots
        keys = ["image", "source", "bias", "n_spots", *(["n_rejected"] if halo_net is not None else []),
                "background_nA", "unc_total_background_nA", "background_frac"]
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for r in bg_rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    n_unmatched = sum(1 for r in rows if r["iou_halfmax"] == "")
    print(f"{len(rows)} predicted spots in {len(images)} image(s), {n_unmatched} without a classical match"
          + (f"; {sum(r['n_rejected'] for r in bg_rows)} more dropped without halo support"
             if halo_net is not None else "")
          + (f"; {sum(r['joint'] for r in rows)} added by --joint" if args.joint else ""))
    for t in sorted(track_summary, key=lambda t: -t["n_spots"])[:8]:
        print(f"  {t['source']} track {t['track_id']}: {t['n_spots']}/{t['n_images']} images, "
              f"{t['bias_min']:+.2f}..{t['bias_max']:+.2f} V at ({t['x_nm']:.1f}, {t['y_nm']:.1f}) nm")
    if ious:
        print(f"IoU with the half-max region of {len(ious)} good classical spots: "
              f"median {np.median(ious):.3f}, mean {np.mean(ious):.3f}, missed {sum(i == 0 for i in ious)}")
    print(f"Wrote {out}")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())

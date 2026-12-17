"""Frames of one scan window ("session"), their timing, and per-frame U-Net maps.

A session is every dataset recorded on the same scan window (same XOffset,
YOffset and ScanSize in the .ibw notes). Dataset 1 and Dataset 2 are one session:
the same 86 nm window, swept +2 -> -2 V and then -2 -> +2 V straight afterwards.
Because the defects never move on the sample, every frame of a session is a view
of the same defect pattern, displaced only by drift.

Coordinates used everywhere in defect_map/:
    frame coordinates   nm from the image corner, x = fast axis (columns),
                        y = slow axis (rows), as in unet/predict.py spots.csv
    sample coordinates  frame coordinates of the session's first frame (drift 0)
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for sub in ("unet", "synthetic", "gaussian"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

import common as cm  # noqa: E402  (synthetic/common.py: loading, flattening)
import config as C  # noqa: E402  (unet/config.py: thresholds)
import predict as P  # noqa: E402  (unet/predict.py: model, run_model, hysteresis)


@dataclass
class FrameInfo:
    dataset: str  # e.g. "Dataset_1"
    name: str  # file stem, e.g. "MoS2_0025"
    bias: float  # V
    time: datetime
    down: int  # 1 = scanned top to bottom (ScanDown), 0 = bottom to top
    window: tuple  # (XOffset nm, YOffset nm, ScanSize nm): identifies the scan window
    t_min: float = 0.0  # minutes since the first frame of the session


def _note(path):
    from igor2 import binarywave
    wave = binarywave.load(str(path))["wave"]
    note = wave["note"]
    return (note.decode("latin1") if isinstance(note, bytes) else note).replace("\r", "\n")


def _value(note, key):
    m = re.search(rf"^{key}:(.*)$", note, re.M)
    return m.group(1).strip() if m else None


def dataset_dir(src) -> Path:
    d = Path(str(src))
    for cand in (d, REPO / "Datasets" / str(src), REPO / "Datasets" / f"Dataset {src}"):
        if cand.is_dir():
            return cand
    raise SystemExit(f"No dataset folder for {src!r} (looked in Datasets/)")


def read_frames(sources) -> list[FrameInfo]:
    """Timing, bias, scan direction and scan window of every .ibw file, in time order."""
    out = []
    for src in sources:
        d = dataset_dir(src)
        tag = d.name.replace(" ", "_")
        for p in sorted(d.glob("*.ibw")):
            note = _note(p)
            t = datetime.strptime(f"{_value(note, 'Date')} {_value(note, 'Time')}", "%Y-%m-%d %I:%M:%S %p")
            bias = float(_value(note, "SurfaceVoltage") or 0.0)
            win = tuple(round(float(_value(note, k)) * 1e9, 1) for k in ("XOffset", "YOffset", "ScanSize"))
            out.append(FrameInfo(tag, p.stem, 0.0 if abs(bias) < 1e-9 else round(bias, 3), t,
                                 int(float(_value(note, "ScanDown") or 0)), win))
    out.sort(key=lambda f: (f.time, f.name))
    t0 = out[0].time
    for f in out:
        f.t_min = (f.time - t0).total_seconds() / 60.0
    return out


def check_one_window(frames: list[FrameInfo]):
    """All datasets of a session must share the scan window, else the drift model is meaningless."""
    wins = sorted({f.window for f in frames})
    if len(wins) > 1:
        by = {}
        for f in frames:
            by.setdefault(f.window, set()).add(f.dataset)
        msg = "; ".join(f"{sorted(v)} at offset ({w[0]}, {w[1]}) nm, size {w[2]} nm" for w, v in by.items())
        raise SystemExit("These datasets were not recorded on the same scan window, so they cannot share "
                         f"one drift model: {msg}. Map them separately.")
    return wins[0]


# The U-Net was trained on spots 9-115 px across (half-max equivalent diameter at full
# resolution, synthetic/make_synthetic.py defaults on the real 86 nm spots). Detections far
# outside that range mean the scan is too fine or too coarse for the net.
TRAIN_DIAM_PX = (9.0, 115.0)


def unet_maps(sources, frames: list[FrameInfo], weights=None, halo_weights=None, halo=True, log=print,
              zoom_weights=None, zoom_halo_weights=None, zoom_model=True):
    """Run the bundled neighbouring-bias U-Net (numpy backend) on every frame, and the
    halo model too unless halo=False (as `python afm.py run --per-frame`). Close-up scans
    (frames under 22.5 nm) get the zoom pair instead (as predict.py: bundled, or
    zoom_weights / zoom_halo_weights; none with zoom_model=False, or with own weights
    and no zoom_weights).

    Returns (maps, halos): maps[name] = (prob, flat, raw, dx) with prob the spot
    probability, flat the line-flattened current (nA) the model saw, raw the
    Trace/Retrace average (nA); halos[name] = bool halo-region map (empty dict
    without the halo model).
    """
    net, meta, wpath = P.load_model(weights, "cpu", backend="numpy")
    b = meta.get("bin", C.BIN)
    log(f"U-Net: {wpath} (input bin {b})")
    halo_net = None
    if halo:
        hpath = halo_weights or (C.BUNDLED_HALO_NPZ if C.BUNDLED_HALO_NPZ.exists() else None)
        if hpath is None:
            log("No halo model (unet/weights/unet_halo_sweep.npz or --halo-weights): spots only")
        else:
            halo_net, hmeta, hpath = P.load_model(hpath, "cpu", backend="numpy")
            if hmeta.get("bin", b) != b or halo_net.config["in_ch"] != net.config["in_ch"]:
                raise SystemExit(f"{hpath} does not take the same input as {wpath}")
            log(f"Halo model: {hpath} (spots need {C.HALO_SUPPORT:g} of their area inside a halo)")
    maps, halos = {}, {}
    zoom_pair = None
    for src in sources:
        images = cm.load_images([str(dataset_dir(src))], average=False)
        neigh = P.sweep_neighbours(images, net.config["in_ch"]) if meta.get("sweep") else {}
        net_s, halo_s = net, halo_net
        if images and P.is_zoom_image(images[0]) and zoom_model:
            if weights is not None and zoom_weights is None:
                log("Close-up scans use the --weights model too (give --zoom-weights for a zoom model)")
            else:
                if zoom_pair is None:
                    zoom_pair = P.load_zoom_models(zoom_weights, zoom_halo_weights, "cpu", "numpy", b,
                                                   net.config["in_ch"], halo_net is not None, log)
                net_s = zoom_pair[0] or net
                halo_s = zoom_pair[1] or halo_net
        flats = {}

        def flat_of(im):
            if id(im) not in flats:
                flats[id(im)] = cm.flatten_and_detect(im, cm.default_fwhm_nm(im))[0]
            return flats[id(im)]

        for im in images:
            stack = [flat_of(n) for n in neigh[id(im)]] if neigh else None
            prob = P.run_model(net_s, flat_of(im), b, "cpu", True, None, stack)
            name = im.frames[0]
            maps[name] = (prob.astype(np.float32), flat_of(im).astype(np.float32), im.raw.astype(np.float32), im.dx)
            if halo_s is not None:
                ph = P.run_model(halo_s, flat_of(im), b, "cpu", True, None, stack)
                halos[name] = P.hysteresis(ph, C.HALO_THRESHOLD, min(C.THRESHOLD_LOW, C.HALO_THRESHOLD),
                                           C.MIN_AREA_PX) > 0
        log(f"  {dataset_dir(src).name}: {len(images)} frames")
    missing = [f.name for f in frames if f.name not in maps]
    if missing:
        raise SystemExit(f"U-Net maps missing for {missing[:5]}")
    return maps, halos


def detect_spots(frames: list[FrameInfo], maps, halos=None, high=None, low=None, min_area=None,
                 support=None, log=print):
    """Spots of every frame: probability-weighted centroid (frame nm), area, polarity.

    With halo maps, core regions with less than `support` (default C.HALO_SUPPORT) of
    their area inside a halo are dropped, as in unet/predict.py. Returns (rows, labs):
    labs[name] is the frame's label image and rows[i]["label"] the spot's label in it.
    """
    high = C.THRESHOLD if high is None else high
    low = C.THRESHOLD_LOW if low is None else low
    min_area = C.MIN_AREA_PX if min_area is None else min_area
    support = C.HALO_SUPPORT if support is None else support
    rows, labs, n_rej = [], {}, 0
    for fi, f in enumerate(frames):
        prob, flat, raw, dx = maps[f.name]
        lab = P.hysteresis(prob, high, low, min_area)
        if halos:
            lab, _, n = P.halo_filter(lab, halos[f.name], support)
            n_rej += n
        labs[f.name] = lab
        med = np.median(flat)
        for k in range(1, lab.max() + 1):
            reg = lab == k
            yy, xx = np.nonzero(reg)
            w = prob[reg]
            rows.append(dict(fi=fi, dataset=f.dataset, name=f.name, bias=f.bias, t_min=f.t_min, down=f.down,
                             label=k, x=(np.sum(w * xx) / w.sum() + 0.5) * dx, y=(np.sum(w * yy) / w.sum() + 0.5) * dx,
                             area_nm2=reg.sum() * dx * dx, eq_diam_nm=2 * np.sqrt(reg.sum() * dx * dx / np.pi),
                             polarity="bright" if flat[reg].mean() > med else "dark", max_prob=float(prob[reg].max())))
    if halos:
        log(f"{n_rej} spot region(s) without halo support dropped")
    return rows, labs


def scale_length(spots, dx, log=print):
    """The session's length scale L (nm): median half-max equivalent diameter of the
    confident U-Net detections (peak probability >= 0.9; all detections if fewer than 5).

    Every length of the defect map (cluster gate, window, shift search, ...) is a
    multiple of L, so the map works the same at any zoom: L is 8.5 nm on the 86 nm
    scans (Dataset 1 + 2) and 4.0 nm on the 10 nm zooms (Dataset 3 + 4).
    """
    conf = spots[spots.max_prob >= 0.9]
    d = conf.eq_diam_nm if len(conf) >= 5 else spots.eq_diam_nm
    L = float(np.median(d))
    px = L / dx
    log(f"length scale L = {L:.2f} nm ({px:.0f} px): median diameter of {len(d)} U-Net detections")
    if not TRAIN_DIAM_PX[0] <= px <= TRAIN_DIAM_PX[1]:
        log(f"Warning: the U-Net was trained on spots {TRAIN_DIAM_PX[0]:g}-{TRAIN_DIAM_PX[1]:g} px across, "
            f"but these detections are {px:.0f} px: the map may be unreliable at this pixel size")
    return L

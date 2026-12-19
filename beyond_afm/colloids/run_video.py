"""Detect and track the colloids in the real trackpy `bulk_water` video with the project's
pipeline and with trackpy, then compare what each finds and the diffusion constant each implies.

    python beyond_afm/colloids/run_video.py --core <weights.pt> --clf <clf.pt> [--frames 300]

There is no ground truth for the real video, so the checks are physical: 1 um latex spheres in
water should diffuse with the Stokes-Einstein constant D = kT / (6 pi eta r) ~ 0.43-0.49 um^2/s
at 20-25 C, and a detector that misses fewer particles gives longer, unbroken tracks.

Operating points: trackpy as in its own walkthrough for this video (diameter 11, minmass 20),
and every method at the cut that gives 0.25 false detections per 64 x 64 synthetic tile (about 25 per
real frame of ~500 particles) in
synth_eval.csv (run synth_eval.py first).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import FPS, OUT, UM_PER_PX, load_frames, to_net
from pipeline import stack_inputs, trackpy_detect, unet_detect

K_B = 1.380649e-23
R_UM = 0.5


def stokes_einstein(t_c, eta):
    return K_B * (273.15 + t_c) / (6 * np.pi * eta * R_UM * 1e-6) * 1e12  # um^2/s


D_EXPECTED = (stokes_einstein(20, 1.002e-3), stokes_einstein(25, 0.890e-3))


def cut_at(synth, method, fp=0.25):
    g = synth[(synth.method == method) & (synth.false_per_img <= fp)]
    return float(g.sort_values("recall").iloc[-1].cut)


def track(f, name):
    import trackpy as tp
    tp.quiet()
    t = tp.link(f[["frame", "y", "x"]].copy(), search_range=5, memory=3)
    t1 = tp.filter_stubs(t, 25)
    drift = tp.compute_drift(t1, smoothing=15)
    tm = tp.subtract_drift(t1.copy(), drift).reset_index(drop=True)
    em = tp.emsd(tm, UM_PER_PX, FPS, max_lagtime=24)
    lag = em.index.values
    A = np.vstack([4 * lag, np.ones_like(lag)]).T
    (D, c), *_ = np.linalg.lstsq(A, em.values, rcond=None)  # MSD = 4 D t + localisation offset
    lengths = t.groupby("particle").size()
    return dict(method=name, detections_per_frame=len(f) / f.frame.nunique(),
                tracks_all=int(t.particle.nunique()), mean_track_len=float(lengths.mean()),
                tracks_ge25=int(t1.particle.nunique()), frac_dets_in_long_tracks=len(t1) / len(t),
                D_um2_s=float(D), msd_offset_um2=float(c)), em, lengths


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", required=True)
    p.add_argument("--clf", required=True)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--synth", default=str(OUT / "synth_eval.csv"))
    p.add_argument("--out", default=str(OUT / "video"))
    p.add_argument("--chunk", type=int, default=20)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = load_frames()[:a.frames]
    synth = pd.read_csv(a.synth)

    # project pipeline: U-Net on (t-1, t, t+1), regions at seed 0.3, classifier score
    net = np.stack([to_net(255 - f) for f in frames])
    dets = []
    for s in range(0, len(net), a.chunk):
        lo, hi = max(0, s - 1), min(len(net), s + a.chunk + 1)
        X = stack_inputs(net[lo:hi])[s - lo:s - lo + min(a.chunk, len(net) - s)]
        d, _ = unet_detect(X, a.core, a.clf, seed_thr=0.3)
        d["frame"] += s
        dets.append(d)
        print(f"  U-Net frames {s}-{s + len(X) - 1}: {len(d)} regions", flush=True)
    U = pd.concat(dets, ignore_index=True)
    U.to_csv(out / "unet_regions.csv", index=False)

    sets = {}
    c_clf = cut_at(synth, "U-Net + classifier")
    c_unet = cut_at(synth, "U-Net alone")
    sets[f"U-Net + classifier (p >= {c_clf:.2f})"] = U[U.p_clf >= c_clf]
    sets[f"U-Net alone (peak >= {c_unet:.2f})"] = U[U.p_unet >= c_unet]
    sets["trackpy walkthrough (d=11, minmass 20)"] = trackpy_detect(frames, 11, 20)
    for dia in (5, 7):
        m = cut_at(synth, f"trackpy d={dia}")
        sets[f"trackpy d={dia} (minmass {m:.0f})"] = trackpy_detect(frames, dia, m)

    rows, msd, lens = [], {}, {}
    for name, f in sets.items():
        r, em, ln = track(f, name)
        rows.append(r)
        msd[name], lens[name] = em, ln
        f.to_csv(out / ("dets_" + name.split(" (")[0].replace(" ", "_").replace("+", "plus").replace("=", "") + ".csv"),
                 index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"Stokes-Einstein D for 1 um spheres in water, 20-25 C: {D_EXPECTED[0]:.2f}-{D_EXPECTED[1]:.2f} um^2/s")
    pd.to_pickle(dict(msd=msd, lens=lens, sets=sets), out / "results.pkl")
    return 0


if __name__ == "__main__":
    sys.exit(main())

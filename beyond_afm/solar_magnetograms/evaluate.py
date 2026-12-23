"""Score predicted |V| maps on regions no model saw in training.

    python beyond_afm/solar_magnetograms/evaluate.py bright            # the brightness-only baseline maps
    python beyond_afm/solar_magnetograms/evaluate.py score             # -> out/.../scores.csv and summary.csv

Every score is taken per frame outside sunspots, averaged per hour, then per region; the intervals resample
regions (a bootstrap over the independent groups). Rows besides the predictors:

  repeat   the magnetogram of another frame of the same hour, as if it were a prediction: what a second
           measurement a few minutes later would score. Not a strict ceiling (the field moves), but a scale.
  turned   the last arm's map (the U-Net by default) turned by 180 degrees: what the right texture in the wrong place scores.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

BLURS = (3.0, 6.5, 9.0, 13.0, 18.0, 25.0)


def bright(g):
    """Bright-point-scale brightness of the middle frame on the map grid (as magnetograms.small_scale)."""
    b = np.clip(ndimage.gaussian_filter(g, 1.5) - ndimage.gaussian_filter(g, 6.0), 0, None)
    h, w = b.shape
    return b.reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def _bright_hour(h):
    d = C.load(h)
    B = np.stack([bright(g[1]) for g in d["g"]])
    M = d["ok"] & ~d["spot"]
    rng = np.random.default_rng(0)
    i = rng.choice(np.flatnonzero(M), 20000)
    y = C.to_y(np.abs(d["v"])).ravel()[i]
    return h, B, {s: np.stack([ndimage.gaussian_filter(b, s) for b in B]).ravel()[i] for s in BLURS}, y


def cmd_bright(a):
    """Isotonic fit of asinh|V| on the blurred small-scale brightness, blur chosen on the training folds."""
    from sklearn.isotonic import IsotonicRegression
    with Pool(a.jobs) as p:
        R = {r[0]: r[1:] for r in p.map(_bright_hour, C.hours(), chunksize=1)}
    F = C.folds()
    (C.OUT / "bright").mkdir(parents=True, exist_ok=True)
    for o, held in enumerate(F):
        tr = [h for j, f in enumerate(F) if j != o for h in f]
        s = max(BLURS, key=lambda s: np.mean([C.corr(R[h][1][s], R[h][2]) for h in tr]))
        m = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate([R[h][1][s] for h in tr]),
                                                         np.concatenate([R[h][2] for h in tr]))
        for h in held:
            p = np.stack([m.predict(ndimage.gaussian_filter(b, s).ravel()).reshape(b.shape) for b in R[h][0]])
            np.savez(C.OUT / "bright" / f"{h}.npz", p=C.from_y(p).astype(np.float16))
        print(f"fold {o}: blur {s}", flush=True)


def maps(arm, h, o):
    """The |V| map (and polarity) of one arm for a held-out hour; None if it has not been made."""
    if arm == "spots":
        f = C.OUT / "spots" / f"outer{o}" / f"{h}.npy"
        return (np.load(f).astype(np.float32), None) if f.exists() else None
    if arm.endswith("_mean"):  # seeds averaged; "a&b_mean": the seeds of both
        P = [maps(f.name, h, o) for k in arm[:-5].split("&") for f in sorted(C.OUT.glob(k + "_s[0-9]"))]
        P = [q for q in P if q]
        return (C.from_y(np.mean([C.to_y(q[0]) for q in P], 0)), P[0][1]) if len(P) > 1 else None
    if arm.endswith("+gain"):  # one multiplier, learned on the other regions (cmd_gain)
        M = maps(arm[:-5], h, o)
        return M and (M[0] * json.loads((C.OUT / f"{arm[:-5]}_gain.json").read_text())[C.meta(h)["group"]], M[1])
    arm, _, key = arm.partition(":")  # "unet_cal_s0:mean" is the net's expected |V| instead of its typical |V|
    f = C.OUT / arm / f"{h}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return z[key or "p"].astype(np.float32), (z["pol"].astype(np.float32) if "pol" in z.files else None)


def polarity(p, pol, v, m):
    """Field-weighted share of strong-field pixels with the right sign, given the best single sign flip per
    frame: the net's polarity map, and calling the whole frame one polarity."""
    k = m & (np.abs(v) >= C.STRONG)
    if k.sum() < 200:
        return {}
    w, s = np.abs(v[k]), np.sign(v[k])
    share = lambda q: 0.5 + 0.5 * abs(float((w * s * np.sign(q)).sum() / w.sum()))  # noqa: E731
    q = pol[k]
    signed = p * pol
    e = np.sign((v[m] * signed[m]).sum())
    return dict(pol_net=share(q), pol_one=share(np.ones_like(q)), r_signed=C.corr(e * C.to_y(signed[m]), C.to_y(v[m])))


def one(args):
    h, o, arms, raw = args
    d = C.load(h, cal=not raw)
    rows = []
    n = len(d["v"])
    for i in range(n):
        ok, spot, v = d["ok"][i], d["spot"], d["v"][i]
        base = dict(hour=h, group=d["meta"]["group"], fold=o, frame=int(d["frames"][i]), mu=d["meta"]["mu"], nad=d["meta"]["nad"])
        if n > 1:
            j = i + 1 if i + 1 < n else i - 1
            both = ok & d["ok"][j]
            if (both & ~spot).any():  # parts of one map need not overlap
                rows.append(dict(base, arm="repeat", **C.score_frame(np.abs(d["v"][j]), v, both, spot)))
        for arm in arms:
            M = maps(arm, h, o)
            if M is None:
                continue
            r = C.score_frame(M[0][i], v, ok, spot)
            if M[1] is not None:
                r.update(polarity(M[0][i], M[1][i], v, ok & ~spot))
            rows.append(dict(base, arm=arm, **r))
            if arm == arms[-1]:
                rows.append(dict(base, arm="turned", **C.score_frame(M[0][i][::-1, ::-1].copy(), v, ok, spot)))
    return rows


def ci(x, n=4000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def cmd_score(a):
    if a.blue:
        from region_net import blue_tests
    jobs = blue_tests() if a.blue else C.sp_tests() if a.sp else C.extra_tests() if a.extra else [(h, o) for o, f in enumerate(C.folds()) for h in f]
    with Pool(a.jobs) as p:
        R = p.map(one, [(h, o, a.arms, a.raw) for h, o in jobs], chunksize=1)
    T = pd.DataFrame([r for q in R for r in q])
    T.to_csv(C.OUT / f"scores{a.tag}.csv", index=False)
    num = [c for c in T.columns if c not in ("hour", "group", "fold", "frame", "arm")]
    H = T.groupby(["arm", "group", "hour"])[num].mean().reset_index()
    H.to_csv(C.OUT / f"scores_hour{a.tag}.csv", index=False)
    G = H.groupby(["arm", "group"])[num].mean().reset_index()
    show = ["r_px", "r_05", "r_1", "r_3", "ap", "dice", "top", "flux_ratio", "strong_ratio", "mae", "false_strong", "strong", "r_px_all", "pol_net", "pol_one", "r_signed"]
    S = pd.DataFrame([dict(arm=arm, groups=len(g), **{c: "%.3f [%.3f, %.3f]" % ci(g[c]) for c in show if c in g and g[c].notna().any()})
                      for arm, g in G.groupby("arm")]).set_index("arm").reindex([*a.arms, "turned", "repeat"])
    S.to_csv(C.OUT / f"summary{a.tag}.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(S.T.to_string())
    print("\nr_1 (1 arcsec) per hour")
    print(H.pivot_table(index=["group", "hour"], columns="arm", values="r_1").round(2).to_string())
    print("\nstrength: predicted / measured per HOUR (averaging a region's hours would let a high and a low one cancel), geometric mean, typical factor off (exp of the rms log), and hours within a factor 1.5")
    for c in ("flux_ratio", "strong_ratio"):
        for arm, g in H.groupby("arm"):
            q = np.log(g[c].dropna())
            print(f"  {c:13s} {arm:22s} mean {np.exp(q.mean()):.2f}  off by {np.exp(np.sqrt((q ** 2).mean())):.2f}x  range {np.exp(q.min()):.2f}-{np.exp(q.max()):.2f}  within 1.5x {(abs(q) < np.log(1.5)).sum()} of {len(q)}",
                  f" with that mean taken out: off by {np.exp(q.std(ddof=0)):.2f}x, within 1.5x {(abs(q - q.mean()) < np.log(1.5)).sum()}")
    print(H.pivot_table(index=["group", "hour"], columns="arm", values="strong_ratio").round(2).to_string())
    P = G.pivot(index="group", columns="arm")
    for x, y in (("unet_s0", "bright"), ("unet_s0", "spots"), ("hybrid_s0", "unet_s0"), ("unet_cal_s0", "unet_s0"),
                 ("unet_cal_s0:mean", "unet_s0"), ("unet_cal_s0:mean", "unet_cal_s0"),
                 ("unet_more_s0", "unet_cal_s0"), ("unet_more_s0:mean", "unet_more_s0"),
                 ("unet_scale_s0", "unet_more_s0"), ("unet_scale_s0:mean", "unet_scale_s0"), ("unet_scale_s0+gain", "unet_scale_s0"),
                 ("unet_scale_s0+gain", "unet_more_s0+gain"), ("unet_scale_s1", "unet_more_s1"),
                 *((f"{x}_s{k}", f"{y}_s{k}") for k in (0, 1) for x, y in (("unet_scale_tiled", "unet_scale"), ("region", "unet_scale_tiled"), ("calcium", "unet_scale_tiled"), ("calcium", "region"))),
                 ("unet_scale_tiled_mean", "unet_scale_mean"), ("region_mean", "unet_scale_tiled_mean"), ("calcium_mean", "unet_scale_tiled_mean"), ("calcium_mean", "region_mean"), ("calmean_s0", "calcium_s0"), ("calmean_s1", "calcium_s1"), ("calmean_mean", "calcium_mean"),
                 *((f"calcium_ar_{k}", f"calcium_{k}") for k in ("s0", "s1", "s2", "mean")),
                 ("calcium&calcium_ar_mean", "calcium_mean"), ("calcium&calcium_ar_mean", "calcium_ar_mean"),
                 ("calcium_ar4k_s0", "calcium_ar_s0"), ("calcium_ar4k_s1", "calcium_ar_s1"), ("calcium_ar4k_mean", "calcium_ar_mean"),
                 ("calcium_var_s0", "calcium_ar_s0"), ("calcium_var_s1", "calcium_ar_s1"), ("calcium_var_mean", "calcium_ar&calcium_ar4k_mean"), ("calcium_ar&calcium_ar4k&calcium_var_mean", "calcium_ar&calcium_ar4k_mean"),
                 ("blue_b_s0", "calcium_b_s0"), ("blue_b_s1", "calcium_b_s1"), ("blue_b_mean", "calcium_b_mean"),
                 ("calcium_ar4k_mean", "calcium&calcium_ar_mean"), ("calcium&calcium_ar&calcium_ar4k_mean", "calcium&calcium_ar_mean")):
        for c in ("r_px", "r_1", "ap", "top", "dice", "mae"):
            if (c, x) in P and (c, y) in P:
                print(f"{x} - {y}, {c}: %.3f [%.3f, %.3f]" % ci(P[c][x] - P[c][y]))
        E = np.log(H.pivot(index=["group", "hour"], columns="arm", values="strong_ratio")) ** 2
        if x in E and y in E:  # negative: x is nearer the measured strength; regions resampled
            print(f"{x} - {y}, squared log strength error: %.3f [%.3f, %.3f]" % ci((E[x] - E[y]).groupby("group").mean()))
            L = np.log(H.pivot(index=["group", "hour"], columns="arm", values="strong_ratio"))  # nets taught on another unit differ by one factor
            print(f"  the same with each net's own mean factor taken out: %.3f [%.3f, %.3f]" % ci(((L[x] - L[x].mean()) ** 2 - (L[y] - L[y].mean()) ** 2).groupby("group").mean()))


def cmd_gain(a):
    """The nets aim at the TYPICAL |V|, so they are low where the field is strong. One multiplier per net mends the mean of
    that: 1 / geometric mean of predicted / measured (strongest 5 %) over held-out hours, for each region from the others."""
    H = pd.read_csv(C.OUT / f"scores_hour{a.tag}.csv")
    for arm in a.arms:
        q = np.log(H[H.arm == arm].set_index("hour").strong_ratio)
        g = q.groupby([C.meta(h)["group"] for h in q.index]).mean()
        gain = {k: float(np.exp(-g.drop(k).mean())) for k in g.index}
        gain["new region"] = float(np.exp(-g.mean()))
        (C.OUT / f"{arm}_gain.json").write_text(json.dumps(gain, indent=1))
        print(arm, {k: round(v, 3) for k, v in gain.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["bright", "score", "gain"])
    p.add_argument("--arms", nargs="+", default=["bright", "spots", "hybrid_s0", "unet_s0"])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--raw", action="store_true", help="score against V as read from the files, before calibrate.py (the first pass)")
    p.add_argument("--extra", action="store_true", help="score on the extra hours of held-out regions instead (nets.py --predict-extra)")
    p.add_argument("--sp", action="store_true", help="score on the hours tested against SP maps instead (region_net.py sp-test)")
    p.add_argument("--blue", action="store_true", help="score on the hours with a blue continuum, each region held out (region_net.py train --hold-blue)")
    p.add_argument("--tag", default="", help="added to the names of the score files")
    a = p.parse_args()
    {"bright": cmd_bright, "score": cmd_score, "gain": cmd_gain}[a.cmd](a)


if __name__ == "__main__":
    main()

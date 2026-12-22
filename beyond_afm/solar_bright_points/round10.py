"""Round 10 (2026-12-21): the default model, hours away from disc centre, limb-aware labels, and the checks
on the CNN feature (a second seed, and a nested version that no net trained on the held-out region).

  labels   limb-aware magnetogram labels for every hour. The round-3 label is the largest |V| (in noise
           sigma) within 2 G-band px of the candidate, >= 10 (Fe I) or 6 (Na D) magnetic, < 5 or 3 not.
           Variants: `mu` scales both thresholds by mu (the line-of-sight part of a vertical field shrinks as
           mu; floors 5 and 3 sigma), `ell` stretches the 2-px search disc into an ellipse along the
           direction to the limb (semi-axis 2 + 4 sin(theta) px: near the limb a flux tube and its bright
           wall are seen side-on, so the two separate along that line), `both` does both. At disc centre all
           variants equal the old label.
  offsets  the BFI-NFI offset from |V| against the one from limb-corrected Stokes I (magnetograms.py
           register --check-i): their difference, along the direction to the limb, is where the magnetic
           signal sits relative to the G-band brightness, against sin(theta).
  trees    leave one group out, as round9.py trees, but with training labels from a variant and every day
           scored with the OLD labels (and off-centre days also with the variant's), optionally leaving out
           hours by prefix (--exclude r10_) so the 22-hour comparisons stay paired.
  nested   assemble the nested CNN feature from trunk_heads.py --inner (see there).
  default  fit the default model (trees on the hand + neighbour features + header [+ CNN score]) on every
           hour and save it; `score --hour NAME` ranks one hour's candidates with it.

    python beyond_afm/solar_bright_points/round10.py labels
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round10.py trees --labels both --tag lab_both --jobs 3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experts as EX  # noqa: E402
import magnetic_rescore as MR  # noqa: E402
import round9 as R9  # noqa: E402

OUT = EX.OUT / "r10"
LAB = OUT / "labels"
VARIANTS = ("base", "mu", "ell", "both")


def radial(nm):
    """mu and the unit vector (row, col) on the G-band grid pointing from disc centre to the limb."""
    m = json.loads(R9.META.read_text())[nm]
    r = np.hypot(m["x"], m["y"])
    u = np.array([m["y"], m["x"]]) / max(r, 1e-6)
    return m["mu"], u


def footprint(mu, u, a_t=2.0, k=4.0):
    """Ellipse with semi-axis a_t across and a_t + k sin(theta) along the direction to the limb."""
    a_r = a_t + k * np.sqrt(max(0.0, 1 - mu * mu))
    n = int(np.ceil(a_r))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(float)
    along = yy * u[0] + xx * u[1]
    across = -yy * u[1] + xx * u[0]
    return (along / a_r) ** 2 + (across / a_t) ** 2 <= 1.0 + 1e-9


def thresholds(nm, mu, scale):
    from magnetic_sets import THRESH
    pos, neg = THRESH[MR.SETS[nm][0]]
    if scale:
        pos, neg = max(pos * mu, 5.0), max(neg * mu, 3.0)
    return pos, neg


def labels_one(nm):
    from real_backgrounds import DATA
    role = MR.SETS[nm][0]
    z = np.load(MR.OUT / f"{nm}.npz")
    pts, fr = z["pts"], z["frame"]
    keep = np.zeros(len(fr), bool)
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        keep[i[np.argsort(-pts[i, 2])[:EX.TOP]]] = True
    pts, fr = pts[keep], fr[keep]
    V = np.abs(np.load(DATA / role / "v_on_g.npz")["v"].astype(np.float32))
    mu, u = radial(nm)
    fps = {"disc": np.hypot(*np.mgrid[-2:3, -2:3]) <= 2, "ell": footprint(mu, u)}
    vm = {k: np.zeros(len(fr), np.float32) for k in fps}
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        yi, xi = pts[i, 0].astype(int), pts[i, 1].astype(int)
        for k, fp in fps.items():
            vm[k][i] = ndimage.grey_dilation(np.nan_to_num(V[t]), footprint=fp)[yi, xi]
    LAB.mkdir(parents=True, exist_ok=True)
    out = {}
    for var in VARIANTS:
        v = vm["ell" if var in ("ell", "both") else "disc"]
        pos, neg = thresholds(nm, mu, var in ("mu", "both"))
        y = np.where(v >= pos, 1, np.where(v < neg, 0, -1)).astype(np.int8)
        np.save(LAB / f"{var}_{nm}.npy", y)
        out[var] = y
    F = EX.load_cached(nm)
    same = np.mean(out["base"] == F.y.values)
    ch = {var: np.mean(out[var] != out["base"]) for var in VARIANTS[1:]}
    print(f"{nm}: mu {mu:.2f}, base label = cached label on {same:.3f}; changed vs base: "
          + ", ".join(f"{k} {v:.3f}" for k, v in ch.items())
          + "; magnetic share base/both " + f"{np.mean(out['base'] == 1):.2f}/{np.mean(out['both'] == 1):.2f}", flush=True)
    return nm, same


def labels_nobg(nm, kind="nobg"):
    """kind "sp": the base label from the NFI map processed as an SP map (round 12 label-resolution check).
    Round 11 check: the base label from V with ONE zero level per map (magnetograms._v_sigma with
    subtract_large=False) instead of minus the local large-scale level, which can eat one-signed plage field."""
    from astropy.io import fits
    from real_backgrounds import DATA, load_set
    import magnetograms as MG
    role = MR.SETS[nm][0]
    z = np.load(MR.OUT / f"{nm}.npz")
    pts, fr = z["pts"], z["frame"]
    keep = np.zeros(len(fr), bool)
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        keep[i[np.argsort(-pts[i, 2])[:EX.TOP]]] = True
    pts, fr = pts[keep], fr[keep]
    vz = np.load(DATA / role / "v_on_g.npz")
    off = tuple(vz["off_arcsec"])
    G, CA, qm, times, shifts = load_set(role, with_shifts=True)
    gs = sorted((DATA / role / "g").glob("*.fits"))
    vs = sorted((DATA / role / "v").glob("*.fits"))
    disc = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2
    vm = np.zeros(len(fr), np.float32)
    for t in np.unique(fr):
        v = min(vs, key=lambda v: abs(MG.tsec(v.name) - MG.tsec(gs[t].name)))
        V = np.abs(MG.v_on_g(gs[t], v, G[0].shape, shifts[t], off, subtract_large=kind != "nobg", sp_like=kind == "sp"))
        i = np.nonzero(fr == t)[0]
        vm[i] = ndimage.grey_dilation(np.nan_to_num(V), footprint=disc)[pts[i, 0].astype(int), pts[i, 1].astype(int)]
    pos, neg = thresholds(nm, 1.0, False)
    y = np.where(vm >= pos, 1, np.where(vm < neg, 0, -1)).astype(np.int8)
    LAB.mkdir(parents=True, exist_ok=True)
    np.save(LAB / f"{kind}_{nm}.npy", y)
    base = np.load(LAB / f"base_{nm}.npy")
    print(f"{nm}: magnetic share base {np.mean(base == 1):.2f} -> {kind} {np.mean(y == 1):.2f}; "
          f"base 'not' turned magnetic {np.mean(y[base == 0] == 1):.3f}, base magnetic turned not {np.mean(y[base == 1] == 0):.3f}", flush=True)


def cmd_labels(a):
    if a.alt == "agree":  # round 12: keep a label only where the base and one-zero-level labels agree
        for nm in [s for s in R9.sets_all() if not s.startswith("sp_")]:
            b, n = np.load(LAB / f"base_{nm}.npy"), np.load(LAB / f"nobg_{nm}.npy")
            np.save(LAB / f"agree_{nm}.npy", np.where(b == n, b, -1).astype(np.int8))
        return
    if a.nobg:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            p.starmap(labels_nobg, [(s, a.alt) for s in R9.sets_all() if not s.startswith("sp_")])
        return
    sets = R9.sets_all()
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        p.map(labels_one, sets)


def cmd_offsets(a):
    """Parse magnetograms.py register --check-i output into a table with mu and the radial component."""
    import re
    rows = []
    for line in Path(a.log).read_text().splitlines():
        m = re.match(r"(\S+): offset from \|V\| \[\s*(-?[\d.]+)\s+(-?[\d.]+)\] \(z ([\d.]+)\); from limb-corrected I "
                     r"\[\s*(-?[\d.]+)\s+(-?[\d.]+)\] \(z ([\d.]+), sign ([+-]\d)\)", line)
        if not m:
            continue
        nm = m.group(1)
        vy, vx, zv, iy, ix, zi, sg = map(float, m.groups()[1:])
        try:
            mu, u = radial(nm)
        except KeyError:
            mu, u = np.nan, np.array([np.nan, np.nan])
        d = np.array([vy - iy, vx - ix])
        rows.append(dict(set=nm, mu=mu, sin=np.sqrt(max(0, 1 - mu * mu)) if np.isfinite(mu) else np.nan, z_v=zv, z_i=zi,
                         dy=d[0], dx=d[1], radial=float(d @ u), across=float(-d[0] * u[1] + d[1] * u[0])))
    T = pd.DataFrame(rows).sort_values("mu")
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "offsets.csv", index=False)
    print(T.round(2).to_string(index=False))
    ok = T[(T.z_v >= 6) & (T.z_i >= 5)]
    if len(ok) >= 3:
        b = np.polyfit(ok.sin, ok.radial, 1)
        print(f"\nradial offset (V minus I, G px) = {b[1]:.2f} + {b[0]:.2f} sin(theta) on {len(ok)} hours with both peaks clear")


FOLDS_JSON = EX.OUT / "r9" / "folds_big.json"
NEST = OUT / "nest"


def nest_dir(seed):
    return NEST if seed == 0 else OUT / f"nest_s{seed}"


NESTED = {"nest": (0,), "nest_s1": (1,), "nest01": (0, 1)}  # nested CNN features: seeds averaged


def cmd_nested(a):
    """Nested CNN feature: for outer fold o, candidates of o get the outer net's score (trained without o);
    candidates of every other fold get the score of the inner net that held out o AND that fold's pair."""
    import glob
    folds = json.loads(FOLDS_JSON.read_text())
    dst = nest_dir(a.seed)
    dst.mkdir(parents=True, exist_ok=True)
    nets = EX.OUT / "r9" / "nets"
    for o in range(len(folds)):
        acc = {}
        parts = [(nets / f"{a.src}_fold{o}_seed{a.seed}.pkl", set(folds[o]))]
        for f in sorted(glob.glob(str(nets / f"{a.inner}_in{o}_fold*_seed{a.seed}.pkl"))):
            parts.append((Path(f), None))
        for f, only in parts:
            S = pd.read_pickle(f)
            idx = S["index"]
            for nm in np.unique(idx[:, 0]):
                F = EX.load_cached(nm)
                day = F.day.iloc[0]
                if only is not None and day not in only:
                    continue
                if only is None and day in folds[o]:
                    continue  # inner nets also score the outer fold; the outer net's score is the one to use
                j = idx[:, 0] == nm
                assert nm not in acc, (o, nm)
                assert (idx[j, 1].astype(int) == F.frame.values).all()
                acc[nm] = S["S"]["U"][j].astype(np.float32)
        for nm, v in acc.items():
            np.save(dst / f"o{o}_{nm}.npy", v)
        print(f"outer fold {o}: nested scores for {len(acc)} hours", flush=True)


def outer_fold(g, A):
    folds = json.loads(FOLDS_JSON.read_text())
    days = set(A[A.group == g].day)
    hit = [o for o, f in enumerate(folds) if days & set(f)]
    assert len(hit) == 1, (g, hit)
    return hit[0]


def load_all(extra=(), labels="base", exclude=()):
    A = R9.load_all([t for t in extra if t not in NESTED])
    A = A[~A.set.map(lambda s: any(s.startswith(p) for p in exclude))].reset_index(drop=True)
    A["y_old"] = A.y.values
    if labels != "base":
        y = np.empty(len(A), np.int8)
        for nm, i in A.groupby("set").indices.items():
            y[i] = np.load(LAB / f"{labels}_{nm}.npy")
        A["y_new"] = y
    else:
        A["y_new"] = A.y.values
    return A


def tree_one(args):
    g, extra, labels, exclude, tag = args
    A = load_all(extra, labels, exclude)
    for t in [t for t in extra if t in NESTED]:
        o = outer_fold(g, A)
        A[t] = np.nan
        for nm, i in A.groupby("set").indices.items():
            fs = [nest_dir(sd) / f"o{o}_{nm}.npy" for sd in NESTED[t]]
            if all(f.exists() for f in fs):
                A.loc[A.index[i], t] = np.mean([np.load(f) for f in fs], 0)
    base = EX.feats("hand+ctx", A)
    D, Tr = A[A.group == g].copy(), A[A.group != g].copy()
    Tr["y"] = Tr.y_new.values
    cols = {"single": base, "+meta": base + ["mu", "vpix"]}
    for t in extra:
        if np.isfinite(A[t]).all():
            cols[f"+{t}+meta"] = base + [t, "mu", "vpix"]
    rows, S = [], {}
    for st, c in cols.items():
        s = S[st] = R9.fit_pred(Tr, D, c)
        for nm in D.set.unique():
            j = (D.set == nm).values
            for lab in ("old", "new"):
                Dj = D[j].copy()
                Dj["y"] = Dj[f"y_{lab}"].values
                rows.append(dict(group=g, day=D.day.values[j][0], set=nm, sun=D.sun.values[j][0], mu=D.mu.values[j][0],
                                 strategy=st, scored=lab, train_labels=labels, **EX.metrics(Dj, s[j])))
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    pd.to_pickle(dict(S=S, index=D[["set", "frame"]].values), OUT / "scores" / f"{tag}_{g}.pkl")
    print(f"{g}: " + ", ".join(f"{r['strategy']} {r['p30']:.3f}" for r in rows if r["scored"] == "old" and r["set"] == D.set.iloc[0]), flush=True)
    return rows


def cmd_trees(a):
    A = load_all((), a.labels, tuple(a.exclude))
    groups = sorted(A.group.unique())
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        rows = sum(p.map(tree_one, [(g, tuple(a.extra), a.labels, tuple(a.exclude), a.tag) for g in groups]), [])
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / f"trees_{a.tag}.csv", index=False)
    summarise(R)


def summarise(R, ref=None):
    for lab in ("old", "new"):
        X = R[R.scored == lab]
        if lab == "new" and (X.train_labels == "base").all():
            continue
        print(f"\nscored with the {lab} labels")
        R9.summarise(X.drop(columns=["scored"]))


def default_cols(A, cnn):
    return EX.feats("hand+ctx", A) + ["mu", "vpix"] + ([cnn] if cnn else [])


def cmd_default(a):
    """The default model: boosted trees on the hand + neighbour features and the header (mu, V pixel size),
    plus the region-by-region CNN score if --cnn names one; trained on every hour, labels from --labels."""
    A = load_all((a.cnn,) if a.cnn else (), a.labels, tuple(a.exclude))
    if a.cnn:
        A = A[np.isfinite(A[a.cnn])]
    A["y"] = A.y_new.values
    cols = default_cols(A, a.cnn)
    models = EX.gb_fit(A[cols].values, A.y.values, 2, EX.day_weights(A.day.values))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(dict(models=models, cols=cols, labels=a.labels, cnn=a.cnn, hours=sorted(A.set.unique())),
                 OUT / f"default_{a.tag}.pkl")
    print(f"default model ({len(cols)} features, labels {a.labels}, CNN {a.cnn or 'none'}) on {A.set.nunique()} hours, "
          f"{A.day.nunique()} days -> {OUT / f'default_{a.tag}.pkl'}")


def cmd_score(a):
    """Rank one hour's candidates with a saved default model (run round9.py meta first for a new hour)."""
    M = pd.read_pickle(OUT / f"default_{a.tag}.pkl")
    F = EX.load_cached(a.hour)
    m = json.loads(R9.META.read_text())[a.hour]
    F["mu"], F["vpix"] = m["mu"], m["vpix"]
    if M["cnn"]:
        if a.hour in M["hours"] and a.hour not in M.get("full_scored", ()):  # a training hour: its out-of-fold score
            F[M["cnn"]] = np.load(EX.OUT / "r9" / f"{M['cnn']}_{a.hour}.npy")
        else:  # a new hour: the all-hours CNN (trunk_heads.py run --full), mean over its seeds
            fs = sorted((EX.OUT / "r9").glob(f"{a.full}_s*_{a.hour}.npy"))
            assert fs, f"no {a.full} score for {a.hour}: run trunk_heads.py run --full first"
            F[M["cnn"]] = np.mean([np.load(f) for f in fs], 0)
    s = EX.gb_pred(M["models"], F[M["cols"]].values)
    np.save(OUT / f"default_{a.tag}_{a.hour}.npy", s.astype(np.float32))
    seen = " (an hour the model was trained on)" if a.hour in M["hours"] else ""
    print(f"{a.hour}{seen}: " + ", ".join(f"{k} {v:.3f}" for k, v in EX.metrics(F, s).items()))


def cmd_figdata(a):
    """Panels for the visual comparison: for each chosen hour, one frame's G band and |V| around the place
    where the models disagree most, and each model's 30 top-ranked candidates in that frame with labels."""
    from real_backgrounds import DATA, load_set
    A = load_all(tuple(t for t in [a.cnn] if t), "base", tuple(a.exclude))
    models = {"LoG": None, "CNN": a.cnn, "Trees": "single", "Trees + header": "+meta", "Trees + header + CNN": f"+{a.cnn}+meta"}
    out = {}
    for nm in a.hours:
        F = A[A.set == nm]
        g = F.group.iloc[0]
        P = pd.read_pickle(OUT / "scores" / f"{a.tag}_{g}.pkl")
        j = P["index"][:, 0] == nm
        assert (P["index"][j, 1].astype(int) == F.frame.values).all()
        S = {m: (F.log_score.values if k is None else F[k].values if k == a.cnn else P["S"][k][j]) for m, k in models.items()}
        z = np.load(MR.OUT / f"{nm}.npz")
        keep = np.zeros(len(z["frame"]), bool)
        for t in np.unique(z["frame"]):
            i = np.nonzero(z["frame"] == t)[0]
            keep[i[np.argsort(-z["pts"][i, 2])[:EX.TOP]]] = True
        pts = z["pts"][keep][:, :2]
        frames = np.unique(F.frame.values)
        t = int(frames[len(frames) // 2])
        i = np.nonzero(F.frame.values == t)[0]
        y = F.y.values[i]
        top = {m: i[np.argsort(-s[i])[:30]] for m, s in S.items()}
        role = MR.SETS[nm][0]
        G, _, qm, _ = load_set(role)
        V = np.abs(np.load(DATA / role / "v_on_g.npz")["v"][t].astype(np.float32))
        n = a.crop
        best, arg = -1, (0, 0)
        for y0 in range(0, G[t].shape[0] - n + 1, 32):
            for x0 in range(0, G[t].shape[1] - n + 1, 32):
                def inside(r):
                    p = pts[r]
                    return (p[:, 0] >= y0) & (p[:, 0] < y0 + n) & (p[:, 1] >= x0) & (p[:, 1] < x0 + n)
                sc = sum(inside(r).sum() for r in top.values()) + 3 * (inside(top["LoG"]) & (F.y.values[top["LoG"]] == 0)).sum() \
                    + 3 * (inside(top["Trees + header + CNN"]) & (F.y.values[top["Trees + header + CNN"]] == 1)).sum()
                if sc > best:
                    best, arg = sc, (y0, x0)
        y0, x0 = arg
        rec = dict(g=G[t][y0:y0 + n, x0:x0 + n].astype(np.float32), v=V[y0:y0 + n, x0:x0 + n], mu=F.mu.iloc[0], day=F.day.iloc[0],
                   thr=np.array(__import__("magnetic_sets").THRESH[role]), origin=np.array([y0, x0]))
        for m, r in top.items():
            rec[f"pts_{m}"] = pts[r] - np.array([y0, x0])
            rec[f"lab_{m}"] = F.y.values[r]
            rec[f"p30_{m}"] = np.mean(F.y.values[r] == 1)
        out[nm] = rec
        print(f"{nm} ({F.day.iloc[0]}, mu {F.mu.iloc[0]:.2f}) frame {t}, crop at {arg}: "
              + ", ".join(f"{m} {rec[f'p30_{m}']:.2f}" for m in models), flush=True)
    (OUT / "fig").mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, OUT / "fig" / f"panels_{a.tag}.pkl")


def cmd_daytable(a):
    """Per-hour p30 for every model of the visual comparison: LoG and the CNN score ranked alone, plus the tree
    strategies of trees_{tag}.csv (scored with the cached labels). Writes days_{tag}.csv."""
    A = load_all(tuple(t for t in [a.cnn] if t), "base", tuple(a.exclude))
    rows = []
    for nm, D in A.groupby("set"):
        info = dict(group=D.group.iloc[0], day=D.day.iloc[0], set=nm, sun=D.sun.iloc[0], mu=D.mu.iloc[0])
        rows.append(dict(info, strategy="LoG", **EX.metrics(D, D.log_score.values)))
        if a.cnn and np.isfinite(D[a.cnn]).all():
            rows.append(dict(info, strategy="CNN", **EX.metrics(D, D[a.cnn].values)))
    T = pd.read_csv(OUT / f"trees_{a.tag}.csv")
    T = T[T.scored == "old"].drop(columns=["scored", "train_labels"])
    R = pd.concat([pd.DataFrame(rows), T], ignore_index=True)
    R.to_csv(OUT / f"days_{a.tag}.csv", index=False)
    d = R.groupby(["strategy", "day"]).p30.mean().unstack(0)
    print(d.round(3).to_string())
    print(d.mean().round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["labels", "offsets", "trees", "summary", "nested", "default", "score", "figdata", "daytable"])
    p.add_argument("--hours", nargs="*", default=["test2", "quiet2", "r9_dec06"])
    p.add_argument("--crop", type=int, default=320)
    p.add_argument("--src", default="r9big")
    p.add_argument("--inner", default="r9nest")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cnn", default="")
    p.add_argument("--hour")
    p.add_argument("--full", default="cnnfull", help="score: tag of the all-hours CNN for hours the trees did not see")
    p.add_argument("--labels", default="base", choices=VARIANTS + ("nobg", "sp", "agree"))
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--tag", default="r10")
    p.add_argument("--log", default="/tmp/checki2.log")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--nobg", action="store_true", help="labels: an alternative label (round 11/12 checks)")
    p.add_argument("--alt", default="nobg", choices=["nobg", "sp", "agree"], help="with --nobg: one zero level, or SP-like map; agree: base where it equals nobg")
    a = p.parse_args(argv)
    {"labels": cmd_labels, "offsets": cmd_offsets, "trees": cmd_trees, "nested": cmd_nested,
     "default": cmd_default, "score": cmd_score, "figdata": cmd_figdata, "daytable": cmd_daytable,
     "summary": lambda a: summarise(pd.read_csv(OUT / f"trees_{a.tag}.csv"))}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

"""Round 9 (2026-12-21): the four next steps of round 8, and their cross-pollination.

  meta     per-hour metadata from the FITS headers: mu = cos(heliocentric angle) of the field centre,
           the magnetogram line (Na D or Fe I) and the V pixel size (labels from binned V are coarser).
  cnnr     the CNN score region by region: every candidate is scored by expert_nets.py's single net of
           the fold that held its region out (mean over seeds), so no CNN ever scores a region it saw.
  trees    leave one group out (a group = one sunspot region, or one quiet day), boosted trees with the
           hand + neighbour features and optionally the region-by-region CNN score (cnnr), the metadata
           (meta), or the multi-head trunk's score (heads); plus experts by distance from disc centre or
           by magnetogram line, chosen from the header. (Round 10 retired these hard pickers and line
           experts: the header as two more features does better; see round10.py default.)
  gcurve   learning curve in the number of training GROUPS (regions or quiet days): for each held-out group,
           trees trained on k other groups drawn at random (k = 1, 3, 7, all), with and without the header.

    python beyond_afm/solar_bright_points/round9.py meta
    python beyond_afm/solar_bright_points/round9.py cnnr
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round9.py trees --jobs 4
"""
import argparse
import datetime as dt
import glob
import json
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experts as EX  # noqa: E402
import decide_more as DM  # noqa: E402
import magnetic_rescore as MR  # noqa: E402

OUT = EX.OUT / "r9"
META = OUT / "meta.json"
MU_SPLIT = 0.9  # "disc centre" vs "off centre"


def sets_all():
    return [nm for nm in EX.HOURS if (DM.OUT / f"{nm}.pkl").exists() and (MR.OUT / f"{nm}.npz").exists()]


def group(day):
    """A sunspot region's days go together; every other day is its own group."""
    return EX.REGION.get(day, day)


def rsun_arcsec(date):
    doy = date.timetuple().tm_yday
    return 959.63 / (1 - 0.01671 * np.cos(2 * np.pi * (doy - 3) / 365.256))


def cmd_meta(a):
    from astropy.io import fits
    import real_backgrounds as RB
    out = {}
    for nm in sets_all():
        g = sorted(glob.glob(str(RB.DATA / nm / "g" / "*.fits")))[0]
        v = sorted(glob.glob(str(RB.DATA / nm / "v" / "*.fits")))[0]
        h, hv = fits.getheader(g), fits.getheader(v)
        x = h["CRVAL1"] + (h["NAXIS1"] / 2 + 0.5 - h["CRPIX1"]) * h["CDELT1"]
        y = h["CRVAL2"] + (h["NAXIS2"] / 2 + 0.5 - h["CRPIX2"]) * h["CDELT2"]
        r = np.hypot(x, y) / rsun_arcsec(dt.date.fromisoformat(h["DATE_OBS"][:10]))
        out[nm] = dict(x=round(float(x), 1), y=round(float(y), 1), mu=round(float(np.sqrt(max(0.0, 1 - r * r))), 3),
                       nad=int("5896" in str(hv.get("WAVE"))), vpix=round(float(hv["CDELT1"]), 3),
                       day=EX.HOURS[nm][0], sun=EX.HOURS[nm][1])
        print(nm, out[nm], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(out, indent=1))


def cmd_cnnr(a):
    """Region-by-region CNN score from expert_nets.py's fold pickles (strategy U = single net)."""
    import expert_nets as EN
    acc = {}
    pats = [f"{a.src}_fold*_seed{s}.pkl" for s in a.seed_list] if a.seed_list else [f"{a.src}_fold*_seed*.pkl"]
    for f in sorted(sum((glob.glob(str(Path(a.dir or EN.OUT) / q)) for q in pats), [])):
        S = pd.read_pickle(f)
        idx = S["index"]
        for nm in np.unique(idx[:, 0]):
            j = idx[:, 0] == nm
            acc.setdefault(nm, []).append((idx[j, 1].astype(int), S["S"][a.strategy][j]))
    OUT.mkdir(parents=True, exist_ok=True)
    for nm, parts in acc.items():
        F = EX.load_cached(nm)
        for fr, _ in parts:
            assert (fr == F.frame.values).all(), nm
        np.save(OUT / f"{a.tag}_{nm}.npy", np.mean([s for _, s in parts], 0).astype(np.float32))
        print(f"{nm}: {a.tag} from {len(parts)} runs", flush=True)


def load_all(extra=()):
    meta = json.loads(META.read_text())
    parts = []
    for nm in sets_all():
        F = EX.load_cached(nm)
        for k in ("mu", "nad", "vpix"):
            F[k] = meta[nm][k]
        for t in extra:
            f = OUT / f"{t}_{nm}.npy"
            F[t] = np.load(f) if f.exists() else np.nan
        parts.append(F)
    A = pd.concat(parts, ignore_index=True)
    A["group"] = A.day.map(group)
    return A


def fit_pred(Tr, D, cols, seeds=2):
    return EX.gb_pred(EX.gb_fit(Tr[cols].values, Tr.y.values, seeds, EX.day_weights(Tr.day.values)), D[cols].values)


def tree_one(args):
    g, extra = args
    A = load_all(extra)
    base = EX.feats("hand+ctx", A)
    D, Tr = A[A.group == g], A[A.group != g]
    S = {"single": fit_pred(Tr, D, base)}
    for t in extra:
        if np.isfinite(A[t]).all():
            S[f"+{t}"] = fit_pred(Tr, D, base + [t])
            S[f"+{t}+meta"] = fit_pred(Tr, D, base + [t, "mu", "vpix"])
    S["+meta"] = fit_pred(Tr, D, base + ["mu", "vpix"])
    # experts by distance from disc centre, chosen from the header (per hour)
    for band, sel in (("centre", Tr.mu >= MU_SPLIT), ("off", Tr.mu < MU_SPLIT)):
        if Tr[sel].day.nunique() >= 2:
            S[f"_mu_{band}"] = fit_pred(Tr[sel], D, base)
    if "_mu_centre" in S and "_mu_off" in S:
        S["mu_pick"] = np.where(D.mu.values >= MU_SPLIT, S["_mu_centre"], S["_mu_off"])
    # experts by magnetogram line, chosen from the header (needs the line in at least one training group)
    for ln, sel in (("fe", Tr.nad == 0), ("nad", Tr.nad == 1)):
        if Tr[sel].group.nunique() >= 1:
            S[f"_line_{ln}"] = fit_pred(Tr[sel], D, base)
    if "_line_fe" in S and "_line_nad" in S:
        S["line_pick"] = np.where(D.nad.values == 1, S["_line_nad"], S["_line_fe"])
    rows = []
    for st, s in S.items():
        for nm in D.set.unique():
            j = (D.set == nm).values
            rows.append(dict(group=g, day=D.day.values[j][0], set=nm, sun=D.sun.values[j][0], mu=D.mu.values[j][0],
                             nad=D.nad.values[j][0], strategy=st, **EX.metrics(D[j], s[j])))
    pd.to_pickle(dict(S=S, index=D[["set", "frame"]].values), OUT / f"trees_{g}.pkl")
    print(f"{g}: " + ", ".join(f"{r['strategy']} {r['p30']:.3f}" for r in rows if r["set"] == D.set.iloc[0]), flush=True)
    return rows


def summarise(R, ref="single"):
    d = R.groupby(["strategy", "day", "sun"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    w = d.pivot_table(index="day", columns="strategy", values="p30")
    rng = np.random.default_rng(0)
    rows = {}
    for st in w.columns:
        x = d[d.strategy == st]
        diff = (w[st] - w[ref]).dropna().values
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)] if len(diff) else [np.nan]
        rows[st] = dict(n_days=x.day.nunique(), p30_quiet=x[x.sun == "quiet"].p30.mean(), p30_active=x[x.sun == "active"].p30.mean(),
                        p30=x.p30.mean(), p150=x.p150.mean(), auc=x.auc.mean(), diff=diff.mean() if len(diff) else np.nan,
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\np30 per day\n" + w.round(3).to_string())


def gcurve_one(args):
    g, ks, reps = args
    A = load_all()
    base = EX.feats("hand+ctx", A)
    D, T = A[A.group == g], A[A.group != g]
    others = sorted(T.group.unique())
    rng = np.random.default_rng(zlib.crc32(g.encode()))
    rows = []
    for k in list(ks) + [len(others)]:
        draws = [others] if k >= len(others) else [list(rng.choice(others, k, replace=False)) for _ in range(reps)]
        for r, gs in enumerate(draws):
            Tr = T[T.group.isin(gs)]
            for st, cols in (("single", base), ("+meta", base + ["mu", "vpix"])):
                s = EX.gb_pred(EX.gb_fit(Tr[cols].values, Tr.y.values, 1, EX.day_weights(Tr.day.values)), D[cols].values)
                for nm in D.set.unique():
                    j = (D.set == nm).values
                    rows.append(dict(group=g, day=D.day.values[j][0], set=nm, sun=D.sun.values[j][0], k=min(k, len(others)),
                                     rep=r, n_days=Tr.day.nunique(), limb=int((Tr.mu < 0.6).any()), strategy=st,
                                     **EX.metrics(D[j], s[j])))
    print(g, flush=True)
    return rows


def summarise_gcurve(R):
    d = R.groupby(["strategy", "k", "rep", "day", "sun"], as_index=False).p30.mean()
    d = d.groupby(["strategy", "k", "day", "sun"], as_index=False).p30.mean()
    t = d.pivot_table(index="k", columns=["strategy", "sun"], values="p30", aggfunc="mean")
    t[("single", "all")] = d[d.strategy == "single"].groupby("k").p30.mean()
    t[("+meta", "all")] = d[d.strategy == "+meta"].groupby("k").p30.mean()
    print(t.sort_index(axis=1).round(3).to_string())


def cmd_gcurve(a):
    groups = sorted(load_all().group.unique())
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        rows = sum(p.map(gcurve_one, [(g, (1, 3, 7), 4) for g in groups]), [])
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"gcurve_{a.tag}.csv", index=False)
    summarise_gcurve(R)


def cmd_trees(a):
    A = load_all()
    groups = sorted(A.group.unique())
    jobs = [(g, tuple(a.extra)) for g in groups]
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        rows = sum(p.map(tree_one, jobs), [])
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"trees_{a.tag}.csv", index=False)
    summarise(R)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["meta", "cnnr", "trees", "summary", "gcurve", "gcurve-summary"])
    p.add_argument("--src", default="scores")
    p.add_argument("--dir")
    p.add_argument("--strategy", default="U")
    p.add_argument("--tag", default="cnnr")
    p.add_argument("--extra", nargs="*", default=["cnnr"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed-list", type=int, nargs="*", help="cnnr: only these seeds (default all)")
    a = p.parse_args(argv)
    {"meta": cmd_meta, "cnnr": cmd_cnnr, "trees": cmd_trees, "gcurve": cmd_gcurve,
     "gcurve-summary": lambda a: summarise_gcurve(pd.read_csv(OUT / f"gcurve_{a.tag}.csv")),
     "summary": lambda a: summarise(pd.read_csv(OUT / f"trees_{a.tag}.csv"))}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

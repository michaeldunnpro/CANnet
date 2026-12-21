"""Training sets labelled by the MAGNETOGRAM instead of by hand-made Gaussians.

    python beyond_afm/solar_bright_points/magnetic_sets.py stats
    python beyond_afm/solar_bright_points/magnetic_sets.py build --kind real|paste
    python beyond_afm/solar_bright_points/magnetic_sets.py train --variant real|paste|real_plage
    python beyond_afm/solar_bright_points/magnetic_sets.py clf --variant real|paste|real_plage   # (not used in the write-up)

A magnetic bright point is a compact G-band brightening on strong flux. On the training hours
(2007-09-10, 12 and 13 UT) the Na I D1 Stokes V map (magnetograms.py) says which compact
brightenings are magnetic, so the G-band frames can be labelled directly:

- candidate: white top-hat (disk r 3 px) > 40 (quiet Sun = 1000), a connected group of pixels
- bright point (label): top-hat peak >= 60, <= 80 px, |V| >= V_POS (noise units, within 2 px)
- not a bright point (stays in the image, no label): |V| < V_NEG; granule fragments, bright granule
  rims and faint dots are the hard negatives the Gaussian-paste sets never had
- uncertain (ignored by the loss): V_NEG <= |V| < V_POS, or bigger / fainter magnetic groups

The net still sees only G band (frames t - 1 min, t, t + 1 min). Two kinds of tiles:

- real: 64 x 64 px crops of the real frames with those labels, in the 8 flips / rotations;
- paste: the same frames with their magnetic bright points cut out (replaced by the local lane
  level, as real_backgrounds.py does with the Ca II H ones), then real bright points cut from
  other frames and places pasted into the lanes. Real shapes and contrasts, controlled count.

Splits (no frame or place shared): U-Net train = 12 UT hour; U-Net val = 13 UT, left half of
the field; classifier candidates = 13 UT, right half. Test = 1 March, a different day, region
and magnetogram line (real_benchmark.py).

real_plage adds 2007-02-27 13 UT (train_plage): the test hour's sunspot region two days earlier,
same observing program and line (Fe I 6302, labels at |V| >= 10 / < 5). Every granule and bright
point is new, but the kind of region is the test's, so it is reported separately.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE)]
from proto import to_grid  # noqa: E402
from real_backgrounds import DATA, DT_TARGET, MAX_AREA, load_set, noise_of  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "solar_real"
TILE, UP = 64, 2
TH_CAND, TH_BP = 40.0, 60.0
V_POS, V_NEG = 6.0, 3.0  # Na I D1 (2007-09-10 hours)
# per magnetogram line: (V_POS, V_NEG). Fe I 6302 (g 2.5) is the more sensitive line: 10 is also
# the benchmark's default T
THRESH = {"train": (6.0, 3.0), "clf": (6.0, 3.0), "plage": (10.0, 5.0), "test": (10.0, 5.0),
          "test2": (10.0, 5.0), "nov16": (10.0, 5.0), "train11": (6.0, 3.0), "quiet2": (10.0, 5.0),
          "quiet3": (10.0, 5.0)}
from more_hours import registry as _more  # noqa: E402  (Fe I 6302 hours: 10 / 5 sigma, Na D: 6 / 3)
THRESH.update({r: ((6.0, 3.0) if "5896" in c["line"] else (10.0, 5.0)) for r, c in _more().items()})
DISK = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
FP2 = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2
# (role, x-range as a share of the frame width): no place or frame in two sets
PLAN = {"train": ("train", (0.0, 1.0)), "val": ("clf", (0.0, 0.5)),
        "clf_train": ("clf", (0.5, 1.0)), "clf_val": ("clf", (0.5, 1.0)),
        "train_plage": ("plage", (0.0, 1.0))}
SIZES = {"train": 2000, "val": 200, "clf_train": 3000, "clf_val": 300, "train_plage": 2000}


def label_frame(g, v, v_pos=V_POS, v_neg=V_NEG):
    """-> labels (int, one id per bright point), ignore mask, cleaned frame (bright points
    replaced by the lane level), [(id, y, x, top-hat peak)]."""
    opened = ndimage.grey_opening(g, footprint=DISK)
    th = g - opened
    vm = ndimage.grey_dilation(np.nan_to_num(v, nan=0.0), footprint=FP2)
    comp, n = ndimage.label(th > TH_CAND)
    ids = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(th), comp, ids)
    pk = ndimage.maximum(th, comp, ids)
    vv = ndimage.maximum(vm, comp, ids)
    nan = ndimage.maximum(~np.isfinite(v), comp, ids).astype(bool)
    bp = (pk >= TH_BP) & (area <= MAX_AREA) & (vv >= v_pos) & ~nan
    unsure = ~bp & ((vv >= v_neg) | nan)
    lut_bp = np.r_[0, np.where(bp, np.cumsum(bp), 0)]
    lab = lut_bp[comp]
    lab = np.where(th >= 0.5 * np.r_[0, pk][comp], lab, 0)  # half-max of the top-hat, as the Gaussian labels
    ign = ndimage.binary_dilation(np.r_[False, unsure][comp], iterations=2) | ~np.isfinite(v)
    m_bp = ndimage.binary_dilation(np.r_[False, bp][comp], iterations=2)
    cleaned = np.where(m_bp, np.minimum(g, ndimage.gaussian_filter(opened, 0.7)), g).astype(np.float32)
    com = ndimage.center_of_mass(th, comp, ids[bp])
    spots = [(int(i), float(y), float(x), float(p)) for i, (y, x), p in zip(range(1, bp.sum() + 1), com, pk[bp])]
    return lab.astype(np.int32), ign, cleaned, spots


def prepare_role(role):
    G, _, qm, times, _ = load_set(role, with_shifts=True)
    V = np.load(DATA / role / "v_on_g.npz")["v"].astype(np.float32)
    k = max(1, int(round(DT_TARGET / np.median(np.diff(times)))))
    L = [label_frame(g, v, *THRESH[role]) for g, v in zip(G, V)]
    noise = float(np.median([noise_of(g) for g in G]))
    return G, V, qm, k, L, noise


def cmd_stats(a):
    for role in a.roles:
        G, V, qm, k, L, noise = prepare_role(role)
        n_bp = [len(sp) for _, _, _, sp in L]
        ign = [i[qm].mean() for _, i, _, _ in L]
        pk = np.concatenate([[s[3] for s in sp] for *_, sp in L])
        print(f"{role}: {len(G)} frames {G[0].shape}, stride {k}, noise {noise:.1f}; bright points per frame "
              f"{np.mean(n_bp):.0f} (top-hat peak median {np.median(pk):.0f}), ignored area {np.mean(ign):.3f}", flush=True)


def _tile_origins(qm, x_range, cov):
    H, W = qm.shape
    ok = ndimage.minimum_filter((qm & cov).astype(np.uint8), size=TILE + 2) > 0
    cy, cx = np.nonzero(ok[TILE // 2:H - TILE // 2, TILE // 2:W - TILE // 2])
    x0, x1 = x_range[0] * W, x_range[1] * W
    keep = (cx >= x0) & (cx + TILE <= x1)
    return cy[keep], cx[keep]


def _dihedral(a, q):
    a = np.rot90(a, q % 4, axes=(-2, -1))
    return a[..., ::-1] if q >= 4 else a


def templates(G, L, k, frames):
    """Real bright points as 3-frame cut-outs of what label_frame removed (frame minus cleaned frame)."""
    h = 8
    out = []
    for t in frames:
        lab, _, _, spots = L[t]
        for i, y, x, p in spots:
            yi, xi = int(round(y)), int(round(x))
            if not (h <= yi < lab.shape[0] - h and h <= xi < lab.shape[1] - h):
                continue
            sl = (slice(yi - h, yi + h + 1), slice(xi - h, xi + h + 1))
            ex = np.stack([np.clip(G[q][sl] - L[q][2][sl], 0, None) for q in (t - k, t, t + k)])
            own = ndimage.binary_dilation(lab[sl] == i, iterations=2)
            if not own.any():
                continue
            ex[1] *= own  # frame t: only this bright point; t +- 1 min: whatever was removed nearby
            near = ndimage.binary_dilation(own, iterations=4)
            ex[0] *= near
            ex[2] *= near
            out.append(ex.astype(np.float32))
    return out


def build(kind, name, seed):
    role, x_range = PLAN[name]
    n = SIZES[name]
    rng = np.random.default_rng(seed)
    G, V, qm, k, L, noise = prepare_role(role)
    frames = list(range(k, len(G) - k))
    cov = np.all(np.isfinite(V), axis=0)
    cy, cx = _tile_origins(qm, x_range, cov)
    tpl = templates(G, L, k, frames) if kind == "paste" else None
    lanes = [ndimage.gaussian_filter(c[2], 1.0) < ndimage.gaussian_filter(c[2], 6.0) - 30 for c in L]
    out = OUT / f"mag_{kind}" / "synthetic" / name
    out.mkdir(parents=True, exist_ok=True)
    rep = np.ones((2 * UP, 2 * UP), np.int16)
    meta_f = open(out / "meta.jsonl", "w")
    shard = 250
    n_spots = []
    for s0 in range(0, n, shard):
        imgs, labs, stacks, raws, igns = [], [], [], [], []
        for _ in range(s0, min(n, s0 + shard)):
            t = frames[rng.integers(len(frames))]
            j = rng.integers(len(cy))
            sl = (slice(cy[j], cy[j] + TILE), slice(cx[j], cx[j] + TILE))
            ign = L[t][1][sl].copy()
            if kind == "real":
                fr = np.stack([G[q][sl] for q in (t - k, t, t + k)])
                lab = L[t][0][sl].copy()
                ids = [i for i in np.unique(lab) if i]
                spots = [s for s in L[t][3] if s[0] in ids]
                spots = [dict(label=i, y=y - cy[j], x=x - cx[j], depth=p / noise) for i, y, x, p in spots]
            else:  # cleaned frames + pasted real bright points
                fr = np.stack([L[q][2][sl] for q in (t - k, t, t + k)])
                lab = np.zeros((TILE, TILE), np.int32)
                ly, lx = np.nonzero(lanes[t][sl] & ~ign)
                spots = []
                for _ in range(rng.poisson(rng.uniform(1, 6)) if len(ly) else 0):
                    ex = _dihedral(tpl[rng.integers(len(tpl))], rng.integers(8)) * rng.uniform(0.7, 1.3)
                    q = rng.integers(len(ly))
                    y0, x0 = ly[q] - 8, lx[q] - 8
                    ys, xs = slice(max(0, y0), min(TILE, y0 + 17)), slice(max(0, x0), min(TILE, x0 + 17))
                    es = ex[:, ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
                    fr[:, ys, xs] = np.maximum(fr[:, ys, xs], fr[:, ys, xs] + es)
                    reg = np.zeros((TILE, TILE), bool)
                    reg[ys, xs] = es[1] >= 0.5 * ex[1].max()
                    if not reg.any() or ex[1].max() <= 0:
                        continue
                    lid = len(spots) + 1
                    lab[reg] = lid
                    spots.append(dict(label=lid, y=float(ly[q]), x=float(lx[q]), depth=float(ex[1].max() / noise)))
                present = set(np.unique(lab).tolist())
                spots = [s for s in spots if s["label"] in present]
            qd = rng.integers(8)
            fr, lab, ign = _dihedral(fr, qd).copy(), _dihedral(lab, qd).copy(), _dihedral(ign, qd).copy()
            fr = fr + rng.normal(0, 0.3 * noise, fr.shape).astype(np.float32)
            n_spots.append(len(spots))
            st = np.stack([np.kron(to_grid(f, UP), np.ones((2, 2), np.float32)) for f in fr]).astype(np.float32)
            stacks.append(st)
            imgs.append(st[1])
            labs.append(np.kron(lab.astype(np.int16), rep))
            igns.append(np.kron(ign, np.ones((2 * UP, 2 * UP), bool)))
            raws.append(fr[1])
            meta_f.write(json.dumps(dict(noise=noise, spots=spots)) + "\n")
        np.savez_compressed(out / f"shard_{s0 // shard:03d}.npz", images=np.stack(imgs), labels=np.stack(labs),
                            stacks=np.stack(stacks), ignore=np.stack(igns), base_raw=np.stack(raws))
    meta_f.close()
    print(f"{kind}/{name}: {n} tiles from {role} x {x_range}, {np.mean(n_spots):.1f} bright points per tile"
          + (f", {len(tpl)} templates" if tpl is not None else ""), flush=True)


def cmd_build(a):
    for i, name in enumerate(a.only or PLAN):
        build(a.kind, name, 700 + 10 * i + (0 if a.kind == "real" else 5))


def sh(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=REPO)


def cmd_train(a):
    """U-Net (unet/train.py, unchanged). Every variant validates on the REAL val tiles (13 UT, left
    half). Score last.pt: the checkpoint rule (<= 0.5 false regions per image) can keep a blank
    first epoch, since real frames hold unlabelled bright features."""
    dirs = {"real": [OUT / "mag_real" / "synthetic"], "paste": [OUT / "mag_paste" / "synthetic"],
            "real_plage": [OUT / "mag_real" / "synthetic"]}[a.variant]
    o = OUT / f"mag_{a.variant}" / (f"unet_s{a.seed}" if a.seed else "unet")
    tr = [d / "train" for d in dirs] + ([OUT / "mag_real" / "synthetic" / "train_plage"] if a.variant == "real_plage" else [])
    sh(REPO / "unet" / "train.py", "--train", *tr, "--val", OUT / "mag_real" / "synthetic" / "val",
       "--out", o, "--device", "cpu", "--epochs", a.epochs, "--seed", a.seed)


def build_candidates(core, shards, seed_thr, out):
    """cascade.py build, except that regions lying mostly in the ignore mask (uncertain |V|) are
    dropped instead of being counted as false."""
    sys.path[:0] = [str(REPO / "reject"), str(REPO / "unet")]
    import cascade as CS
    import data as D
    net, _ = CS.load_net(core, 0)
    X, _, inst, _ = D.load_shards([shards], CS.C.BIN, sweep=True, target="core")
    Wt = D.LAST_WEIGHTS
    P = CS.predict(net, X)
    ma = max(1, CS.C.MIN_AREA_PX // 4)
    cand = CS.candidates(X, P, seed_thr, CS.low(seed_thr), ma, inst)
    keep = np.ones(len(cand["label"]), bool)
    if Wt is not None:
        labs = {}
        for j, (i, k) in enumerate(zip(cand["image"], cand["region"])):
            if i not in labs:
                labs[i] = CS.hysteresis(P[i], seed_thr, CS.low(seed_thr), ma)
            keep[j] = cand["label"][j] or Wt[i, 0][labs[i] == k].mean() >= 0.5
    cand = {key: v[keep] for key, v in cand.items()}
    np.savez_compressed(out, **cand)
    print(f"{out.name}: {keep.sum()} candidates ({cand['label'].sum()} true), {(~keep).sum()} uncertain dropped", flush=True)


def cmd_clf(a):
    o = OUT / f"mag_{a.variant}"
    core = o / (f"unet_s{a.seed}" if a.seed else "unet") / "last.pt"  # see cmd_train
    cd = o / (f"clf_s{a.seed}" if a.seed else "clf")
    cd.mkdir(parents=True, exist_ok=True)
    S = OUT / "mag_real" / "synthetic"  # candidates always from the REAL 13 UT right-half tiles
    for name, thr, tag in (("clf_train", 0.3, "03"), ("clf_train", 0.2, "02"), ("clf_val", 0.3, "val")):
        build_candidates(core, S / name, thr, cd / f"cand_{tag}.npz")
    sh(REPO / "reject" / "cascade.py", "train", "--train", cd / "cand_03.npz", cd / "cand_02.npz",
       "--val", cd / "cand_val.npz", "--out", cd / "clf_cnn8.pt")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("stats").add_argument("--roles", nargs="*", default=["train", "clf", "plage"])
    b = sp.add_parser("build")
    b.add_argument("--kind", choices=["real", "paste"], required=True)
    b.add_argument("--only", nargs="*")
    t = sp.add_parser("train")
    t.add_argument("--variant", choices=["real", "paste", "real_plage"], required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("clf")
    c.add_argument("--variant", choices=["real", "paste", "real_plage"], required=True)
    c.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    return {"stats": cmd_stats, "build": cmd_build, "train": cmd_train, "clf": cmd_clf}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

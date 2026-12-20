"""Backport of "LoG marks, CNN decides" to the conductive-AFM spots, against the bundled core U-Net.

    python beyond_afm/archstudy/cafm_backport.py cands          # multi-scale |LoG| marks on AFM shards
    python beyond_afm/archstudy/cafm_backport.py clf --name cnn8 [--width 8]
    python beyond_afm/archstudy/cafm_backport.py unetclf        # the U-Net's own accept/reject CNN (reject/cascade.py)
    python beyond_afm/archstudy/cafm_backport.py eval

Data (synthetic/make_synthetic.py, the repo's own generator and spot library):
  clf_sweep  3000 images from the training folders' spots (D1, D3), seed 2: the CNNs learn here
  val_sweep   200 images from the held-out datasets' spots (D2), seed 1: every synthetic number
Real: the 82 single Dataset 2 frames, two known defects (unet/halo_eval.py's caches).

Marks: maxima of the scale-normalised |LoG| (spots are bright or dark) over sigma 2.5-10 binned px,
on the centre frame of the U-Net's input. Labels: a mark inside a spot's half-max region (1 px
tolerance) is true, the strongest mark of each spot only (further marks on it are left out).
Crops: the U-Net's three input frames, 33 x 33 binned px, plus the mark's |LoG| scale as a constant
channel (the CNN sees how big the proposed blob is).

Scoring is by points for every method, so the U-Net is turned into points the same way (region
centroid, score = region peak probability, or its classifier's score): a point is a hit if it lies in
an unclaimed spot's region (1 px tolerance), else false. Faint = depth < 4 x pixel noise.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "unet"), str(REPO / "reject"), str(REPO / "synthetic")]
import config as C  # noqa: E402
from common import crops_at, subpixel  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "archstudy" / "cafm"
SYN = REPO / "out" / "train" / "synthetic"
SIGMAS = (2.5, 3.5, 5.0, 7.0, 10.0)
HALF = 16
TOP = 40
CORE = REPO / "unet" / "weights" / "unet_spots_sweep.pt"


def load(split):
    from data import load_shards
    X, _, inst, dep = load_shards([SYN / split], C.BIN, sweep=True, target="core")
    return X, inst, dep


def log_marks(img, top=TOP):
    """Multi-scale |LoG| maxima -> (N, 4) y, x (sub-pixel), score, sigma."""
    R = np.stack([np.abs(ndimage.gaussian_laplace(img.astype(np.float32), s)) * s ** 2 for s in SIGMAS])
    best = R.max(0)
    arg = R.argmax(0)
    pk = (best == ndimage.maximum_filter(best, 5)) & (best > 0)
    y, x = np.nonzero(pk)
    sc = best[y, x]
    o = np.argsort(-sc)
    y, x, sc = y[o], x[o], sc[o]
    sg = np.array(SIGMAS)[arg[y, x]]
    keep = []  # drop a mark within 1.5 sigma of a stronger one
    for i in range(len(y)):
        if all((y[i] - y[j]) ** 2 + (x[i] - x[j]) ** 2 > (1.5 * min(sg[i], sg[j])) ** 2 for j in keep):
            keep.append(i)
            if len(keep) >= top:
                break
    keep = np.array(keep, int)
    yy, xx = subpixel(best, y[keep], x[keep])
    return np.c_[yy, xx, sc[keep], sg[keep]]


def label_marks(q, inst, dep):
    """1 = strongest mark on a spot, -1 = further marks on it, 0 = no spot (1 px tolerance)."""
    lab_d = ndimage.grey_dilation(inst, size=3)
    yi = np.clip(np.round(q[:, 0]).astype(int), 0, inst.shape[0] - 1)
    xi = np.clip(np.round(q[:, 1]).astype(int), 0, inst.shape[1] - 1)
    k = lab_d[yi, xi]
    k = np.where(np.isin(k, list(dep)), k, 0)
    lab = np.zeros(len(q), np.int8)
    seen = set()
    for i in range(len(q)):  # marks are sorted strongest first
        if k[i] > 0:
            lab[i] = 1 if k[i] not in seen else -1
            seen.add(k[i])
    return lab, k


def mark_crops(x, q):
    """3 frames + the mark's scale + the two tile-context channels of archstudy.py (mark's |LoG|
    relative to the image's strong marks, log of that level)."""
    from archstudy import context_channels
    c = crops_at(x, q, HALF, odd=True)
    sc = np.broadcast_to((q[:, 3] / 5.0)[:, None, None, None], (len(q), 1) + c.shape[2:])
    return np.clip(np.concatenate([c, sc, context_channels(q, c.shape[-1])], 1), -6e4, 6e4).astype(np.float16)


def cmd_cands(a):
    OUT.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        X, inst, dep = load(split)
        Cs, L, F, Q = [], [], [], []
        n_spots = n_hit = 0
        for i, x in enumerate(X):
            q = log_marks(x[1])
            lab, _ = label_marks(q, inst[i], dep[i])
            Cs.append(mark_crops(x, q))
            L.append(lab)
            F.append(np.full(len(q), i))
            Q.append(q)
            n_spots += len(dep[i])
            n_hit += int((lab == 1).sum())
        np.savez(OUT / f"cands_{split}.npz", crops=np.concatenate(Cs), label=np.concatenate(L),
                 frame=np.concatenate(F), pts=np.concatenate(Q).astype(np.float32))
        lab = np.concatenate(L)
        print(f"{split}: {len(lab)} marks ({len(lab) / len(X):.0f}/image), {n_hit}/{n_spots} spots marked "
              f"({n_hit / max(1, n_spots):.3f}), {np.mean(lab == 1):.3f} true", flush=True)


def cmd_probcrops(a):
    """The bundled core U-Net's probability map, cropped at every |LoG| mark (same order as
    cands_<split>.npz) -> probcrops_<split>.npy: an extra channel for the LoG decider (the U-Net's
    own classifier sees this map; the LoG + CNN decider so far did not)."""
    from cascade import load_net
    from halo_eval import predict
    core, _ = load_net(CORE, 0)
    for split in a.splits:
        t0 = time.time()
        X, _, _ = load(split)
        c = np.load(OUT / f"cands_{split}.npz")
        out = np.zeros((len(c["frame"]), 1, 2 * HALF + 1, 2 * HALF + 1), np.float16)
        for i0 in range(0, len(X), 100):
            P = predict(core, X[i0:i0 + 100])
            for j, p in enumerate(P):
                k = np.nonzero(c["frame"] == i0 + j)[0]
                if len(k):
                    out[k] = crops_at(p[None], c["pts"][k], HALF, odd=True)
        np.save(OUT / f"probcrops_{split}.npy", out)
        print(f"{split}: {len(X)} images, {len(out)} marks ({time.time() - t0:.0f} s)", flush=True)


def with_prob(crops, split_or_prob, nch):
    """crops[:, :nch] + the U-Net probability crop as the last channel."""
    pc = np.load(OUT / f"probcrops_{split_or_prob}.npy", mmap_mode="r") if isinstance(split_or_prob, str) else split_or_prob
    return np.concatenate([crops[:, :nch], pc], 1)


def real_labels(marks, defects, radius):
    """Marks on real frames (binned px) with two known defects (full-res px): the strongest mark within
    radius of each defect -> 1, other marks within it -> -1 (left out), the rest -> 0."""
    labs = []
    for q in marks:
        p = (q[:, :2] + 0.5) * 2 - 0.5
        lab = np.zeros(len(q), np.int8)
        for df in defects:
            near = np.nonzero(np.hypot(*(p - np.array(df)).T) < radius)[0]
            if len(near):
                lab[near] = np.where(lab[near] == 1, 1, -1)
                lab[near[0]] = 1  # marks are sorted strongest first
        labs.append(lab)
    return labs


def cmd_finetune(a):
    """A few real labelled frames: fine-tune a trained LoG decider on Dataset 1's 41 bias images (two
    known defects; the training folders' own data) and test on Dataset 2's 82 frames as before. Each
    batch mixes the real marks (positives weighted to balance) with synthetic marks, so the decider
    keeps what it learned from the synthetic set."""
    import torch
    from torch import nn
    from cascade import SpotClassifier, load_clf, real_sets, save_clf
    from halo_eval import DEFECT_RADIUS_PX
    from archstudy import dihedral
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    base, _ = load_clf(OUT / f"clf_{a.base}.pt")
    nin = base.config["in_ch"]
    prob = is_prob(OUT / f"clf_{a.base}.pt")
    sets = {t: (Xr, d) for t, Xr, _, d in real_sets(REPO / "out" / "train" / "real_cache.pkl", 3)}
    Xr, defects = sets["D1"]
    marks = [log_marks(x[1]) for x in Xr]
    labs = real_labels(marks, defects, DEFECT_RADIUS_PX)
    crops = np.concatenate([mark_crops(x, q) for x, q in zip(Xr, marks)])
    if prob:  # the base decider also sees the U-Net probability map: crop it on the real frames too
        from cascade import load_net
        from halo_eval import predict
        Pr = predict(load_net(CORE, 0)[0], Xr)
        pc = np.concatenate([crops_at(p[None], q, HALF, odd=True) for p, q in zip(Pr, marks)]).astype(np.float16)
        crops = with_prob(crops, pc, nin - 1)
    crops = crops[:, :nin]
    lab = np.concatenate(labs)
    k = lab >= 0
    xr, yr = torch.from_numpy(crops[k]), torch.from_numpy(lab[k].astype(np.float32))
    print(f"D1 real: {len(Xr)} images, {int(yr.sum())} positive marks of {len(yr)}", flush=True)
    tr = np.load(OUT / "cands_clf_sweep.npz")
    ks = np.nonzero(tr["label"] >= 0)[0]
    rng = np.random.default_rng(a.seed)
    ks = np.sort(rng.choice(ks, min(len(ks), 40 * len(yr)), replace=False))
    xs = torch.from_numpy(with_prob(tr["crops"][ks], np.load(OUT / "probcrops_clf_sweep.npy", mmap_mode="r")[ks], nin - 1)
                          if prob else tr["crops"][ks][:, :nin])
    ys = torch.from_numpy(tr["label"][ks].astype(np.float32))
    net = SpotClassifier(nin, base.config["width"])
    net.load_state_dict(base.state_dict())
    pos_r = float(yr.mean())
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(xs), generator=g)
        for i in range(0, len(xs) - 192 + 1, 192):
            ir = torch.randint(0, len(xr), (64,), generator=g)
            xb = torch.cat([xs[perm[i:i + 192]].float(), xr[ir].float()])
            yb = torch.cat([ys[perm[i:i + 192]], yr[ir]])
            # real positives weighted to balance the real negatives; synthetic as in cmd_clf
            w = torch.cat([torch.where(ys[perm[i:i + 192]] > 0, 10.0, 1.0),
                           a.real_w * torch.where(yr[ir] > 0, (1 - pos_r) / pos_r, 1.0)])
            kk = int(torch.randint(0, 8, (1,), generator=g))
            loss = (lossf(net(dihedral(xb, kk)), yb) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"  epoch {ep + 1}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    save_clf(net, "cnn", OUT / f"clf_{a.name}.pt", half=HALF, finetuned_from=a.base, real="D1", prob=prob)


def cmd_clf(a):
    import torch
    from torch import nn
    from cascade import SpotClassifier, roc_auc, save_clf
    from archstudy import dihedral, predict_crops
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    tr, va = np.load(OUT / "cands_clf_sweep.npz"), np.load(OUT / "cands_val_sweep.npz")
    k, kv = tr["label"] >= 0, va["label"] >= 0
    nch = None if a.ctx else 4
    if a.prob:
        x = torch.from_numpy(with_prob(tr["crops"][k], np.load(OUT / "probcrops_clf_sweep.npy")[k], nch or 6))
        xv_all = with_prob(va["crops"][kv], np.load(OUT / "probcrops_val_sweep.npy")[kv], nch or 6)
    else:
        x = torch.from_numpy(tr["crops"][k][:, :nch])  # float16 in memory, float32 per batch
        xv_all = va["crops"][kv][:, :nch]
    y = torch.from_numpy(tr["label"][k].astype(np.float32))
    net = SpotClassifier(x.shape[1], a.width)
    pos = float(y.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train ({pos:.1%} true)", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            kk = int(torch.randint(0, 8, (1,), generator=g))
            loss = lossf(net(dihedral(x[idx].float(), kk)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        p, _ = predict_crops(net, xv_all, False)
        print(f"  epoch {ep + 1}: val AUC {roc_auc(p, va['label'][kv] == 1):.4f}  [{(time.time() - t0) / 60:.1f} min]",
              flush=True)
    save_clf(net, "cnn", OUT / f"clf_{a.name}.pt", half=HALF, prob=bool(a.prob))


def cmd_unetclf(a):
    """The bundled core U-Net's own accept/reject CNN, built and trained as in reject/README.md."""
    import subprocess
    cas = REPO / "reject" / "cascade.py"
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("clf_sweep", 0.3, "u03"), ("clf_sweep", 0.2, "u02"), ("val_sweep", 0.3, "uval")]
    procs = [subprocess.Popen([sys.executable, str(cas), "build", "--core", str(CORE), "--shards", str(SYN / s),
                               "--seed-thr", str(t), "--out", str(OUT / f"cand_{n}.npz")], cwd=REPO)
             for s, t, n in jobs if not (OUT / f"cand_{n}.npz").exists()]
    if any(p.wait() for p in procs):
        raise SystemExit("build failed")
    subprocess.run([sys.executable, str(cas), "train", "--train", str(OUT / "cand_u03.npz"), str(OUT / "cand_u02.npz"),
                    "--val", str(OUT / "cand_uval.npz"), "--out", str(OUT / "unet_clf_cnn8.pt")], cwd=REPO, check=True)


# ---------------------------------------------------------------- scoring

def match(dets, inst, dep, faint=4.0):
    """dets: list per image of (N, 3) y, x, score. -> rows (score, hit), spots (depth, best score)."""
    rows, gts = [], []
    for i, d in enumerate(dets):
        lab_d = ndimage.grey_dilation(inst[i], size=3)
        d = d[np.argsort(-d[:, 2])] if len(d) else d
        claimed = {}
        for y, x, s in d[:, :3]:
            k = lab_d[min(max(int(round(y)), 0), inst.shape[1] - 1), min(max(int(round(x)), 0), inst.shape[2] - 1)]
            if k in dep[i] and k not in claimed:
                claimed[k] = s
                rows.append((s, 1))
            else:
                rows.append((s, 0))
        for k, dpt in dep[i].items():
            if (inst[i] == k).sum() >= 2:
                gts.append((dpt, claimed.get(k, -np.inf)))
    return np.array(rows, float).reshape(-1, 2), np.array(gts, float).reshape(-1, 2)


def curve(rows, gts, n_img, faint=4.0):
    cuts = np.unique(rows[:, 0]) if len(rows) else [0]  # every distinct score: exact curve
    out = []
    for t in cuts:
        keep = rows[:, 0] >= t
        f = gts[:, 0] < faint
        out.append(dict(cut=t, false_per_img=float((keep & (rows[:, 1] == 0)).sum() / n_img),
                        recall=float((gts[:, 1] >= t).mean()), recall_faint=float((gts[f, 1] >= t).mean())))
    return pd.DataFrame(out)


def at_fp(cv, fp, col):
    ok = cv[cv.false_per_img <= fp]
    return float(ok[col].max()) if len(ok) else float("nan")


def unet_dets(P, seed=0.2, clf=None, X=None):
    from cascade import candidates, low, score
    from predict import hysteresis
    min_area = max(1, C.MIN_AREA_PX // 4)
    out = []
    if clf is not None:
        cand = candidates(X, P, 0.3, low(0.3), min_area)
        s = score(clf, cand["crops"])
    for i, p in enumerate(P):
        lab = hysteresis(p, seed if clf is None else 0.3, low(seed if clf is None else 0.3), min_area)
        n = lab.max()
        if not n:
            out.append(np.zeros((0, 3)))
            continue
        ids = np.arange(1, n + 1)
        com = np.array(ndimage.center_of_mass(np.ones_like(p), lab, ids))
        sc = ndimage.maximum(p, lab, ids) if clf is None else s[cand["image"] == i][np.argsort(cand["region"][cand["image"] == i])]
        out.append(np.c_[com, sc])
    return out


def is_prob(f):
    import torch
    return bool(torch.load(f, map_location="cpu", weights_only=False).get("meta", {}).get("prob"))


def cmd_eval(a):
    import torch
    from cascade import load_clf, load_net
    from halo_eval import predict
    from archstudy import predict_crops
    torch.set_num_threads(a.threads)
    X, inst, dep = load("val_sweep")
    core, _ = load_net(CORE, 0)
    P = predict(core, X)
    methods = {}
    methods["U-Net core alone (bundled)"] = unet_dets(P)
    if (OUT / "unet_clf_cnn8.pt").exists():
        methods["U-Net core + its CNN"] = unet_dets(P, clf=load_clf(OUT / "unet_clf_cnn8.pt")[0], X=X)
    va = np.load(OUT / "cands_val_sweep.npz")
    marks = [va["pts"][va["frame"] == i] for i in range(len(X))]
    methods["multi-scale |LoG| alone"] = [m[:, :3] for m in marks]
    for f in sorted(OUT.glob("clf_*.pt")):
        net, _ = load_clf(f)
        n = net.config["in_ch"]
        xin = with_prob(va["crops"], "val_sweep", n - 1) if is_prob(f) else va["crops"][:, :n]
        p, _ = predict_crops(net, xin, False)
        methods[f"|LoG| + CNN {f.stem[4:]}"] = [np.c_[va["pts"][va["frame"] == i][:, :2], p[va["frame"] == i]]
                                                 for i in range(len(X))]
    res, curves = [], []
    for name, dets in methods.items():
        rows, gts = match(dets, inst, dep)
        cv = curve(rows, gts, len(X))
        curves.append(cv.assign(method=name))
        r = dict(method=name, **{f"recall@{fp}": at_fp(cv, fp, "recall") for fp in (1.0, 0.25, 0.1, 0.05)},
                 **{f"faint@{fp}": at_fp(cv, fp, "recall_faint") for fp in (1.0, 0.25, 0.1, 0.05)},
                 max_recall=cv.recall.max())
        res.append(r)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else str(v) for k, v in r.items()), flush=True)
    pd.DataFrame(res).to_csv(OUT / "eval_synthetic.csv", index=False)
    pd.concat(curves).to_csv(OUT / "curves_synthetic.csv", index=False)
    if not a.no_real:
        real(a, core, methods)


def real(a, core, synth_methods):
    """The 82 Dataset 2 frames: per operating point, frames x defects with a detection within 20 px
    (full resolution) and detections away from both defects."""
    import torch  # noqa: F401
    from cascade import load_clf, real_sets
    from halo_eval import DEFECT_RADIUS_PX, predict
    from archstudy import predict_crops
    cache = REPO / "out" / "train" / "real_cache.pkl"
    sets = real_sets(cache, 3)
    rows = []
    for tag, Xr, flats, defects in sets:
        if tag != "D2f":
            continue
        Pr = predict(core, Xr)
        dets = {"U-Net core alone (bundled)": (unet_dets(Pr), [0.5, 0.8, 0.9])}
        if (OUT / "unet_clf_cnn8.pt").exists():
            dets["U-Net core + its CNN"] = (unet_dets(Pr, clf=load_clf(OUT / "unet_clf_cnn8.pt")[0], X=Xr), [0.5, 0.9])
        marks = [log_marks(x[1]) for x in Xr]
        crops = np.concatenate([mark_crops(x, q) for x, q in zip(Xr, marks)])
        pcrops = np.concatenate([crops_at(p[None], q, HALF, odd=True) for p, q in zip(Pr, marks)]).astype(np.float16)
        fr = np.concatenate([np.full(len(q), i) for i, q in enumerate(marks)])
        for f in sorted(OUT.glob("clf_*.pt")):
            net, _ = load_clf(f)
            n = net.config["in_ch"]
            p, _ = predict_crops(net, with_prob(crops, pcrops, n - 1) if is_prob(f) else crops[:, :n], False)
            dets[f"|LoG| + CNN {f.stem[4:]}"] = ([np.c_[q[:, :2], p[fr == i]] for i, q in enumerate(marks)], [0.5, 0.9, 0.97])
        for name, (dd, cuts) in dets.items():
            for cut in cuts:
                hits = off = 0
                for d in dd:
                    d = d[d[:, 2] >= cut]
                    pts = (d[:, :2] + 0.5) * 2 - 0.5  # binned -> full resolution
                    near = [[np.hypot(*(p - np.array(df))) < DEFECT_RADIUS_PX for df in defects] for p in pts]
                    hits += sum(any(n[j] for n in near) for j in range(len(defects)))
                    off += sum(not any(n) for n in near)
                rows.append(dict(data=tag, method=name, cut=cut, hits=hits, of=2 * len(dd), off_defect=off))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "eval_real_D2frames.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["cands", "probcrops", "clf", "finetune", "unetclf", "eval"])
    p.add_argument("--prob", action="store_true", help="clf: add the U-Net probability crop (run probcrops first)")
    p.add_argument("--base", default="cnn8ctx", help="finetune: the decider to start from")
    p.add_argument("--real-w", type=float, default=1.0, help="finetune: weight of the real marks")
    p.add_argument("--splits", nargs="+", default=["clf_sweep", "val_sweep"])
    p.add_argument("--name", default="cnn8")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-real", action="store_true")
    p.add_argument("--ctx", action="store_true", help="also feed the two tile-context channels")
    a = p.parse_args(argv)
    {"cands": cmd_cands, "probcrops": cmd_probcrops, "clf": cmd_clf, "finetune": cmd_finetune, "unetclf": cmd_unetclf,
     "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())

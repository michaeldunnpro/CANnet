"""Synthetic-trained dusty plasma detectors (beyond_afm/archstudy) on the real stereo images, scored by
stereo confirmation (stereo.py): of each detector's top k marks per image in camera 1, the share that
the other three cameras confirm at one depth (eps 1 px), and the recall of the confirmed reference
particles (camera-1 candidates that all four views confirm).

The detectors see exactly what they were trained on: 64 x 64 px tiles (frames t-1, t, t+1, upsampled
2x, each tile in units of its own pixel noise), here at stride 48 px; a tile keeps the marks in its
central 48 x 48 px so every image point is scored once.

    python beyond_afm/dusty_real/real_eval.py dets  --set may2023 --frames 10 25 40   # all detectors
    python beyond_afm/dusty_real/real_eval.py score --set may2023                      # stereo scores
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "archstudy")]
import common  # noqa: E402,F401  (archstudy: puts prototype/, unet/ and reject/ on sys.path)
from stereo import CAMS, OUT, ROWS, calib_corrected, candidates, frame_ids, load, project, rays, support  # noqa: E402

DOMAIN = "dusty_plasma"
REPO_OUT = HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / DOMAIN
TILE, STRIDE, MARGIN, UP = 64, 48, 8, 2
DEPTH = (321.0, 325.5)  # may2023 camera-1 z range of the cloud (mm); stereo.py selfcal saves each flight's
EPS = 1.0


def tile_stack(s, cam, f):
    """-> X (n, 3, 128, 128) net-grid tiles, origins (n, 2) native px (row, col) of each tile."""
    from data import prepare
    from proto import to_grid
    ids = frame_ids(s)
    i = ids.index(f)
    fr = [load(s, cam, ids[j]) for j in (i - 1, i, i + 1)]
    H, W = fr[1].shape
    ys = np.arange(ROWS[s][0], ROWS[s][1] - TILE + 1, STRIDE)
    xs = np.arange(0, W - TILE + 1, STRIDE)
    X, org = [], []
    rep = np.ones((2, 2), np.float32)
    for y0 in ys:
        for x0 in xs:
            X.append(np.stack([prepare(np.kron(to_grid(q[y0:y0 + TILE, x0:x0 + TILE], UP), rep), 2) for q in fr]))
            org.append((y0, x0))
    return np.stack(X).astype(np.float32), np.array(org)


def to_image(d, org, first_last):
    """Tile-local native points (DataFrame frame, y, x, score) -> image points, central region only
    (the outer tiles keep their outer margins too)."""
    y0, x0 = org[d.frame.astype(int)].T
    lo_y = np.where(y0 == first_last[0][0], 0, MARGIN)
    hi_y = np.where(y0 == first_last[0][1], TILE, TILE - MARGIN)
    lo_x = np.where(x0 == first_last[1][0], 0, MARGIN)
    hi_x = np.where(x0 == first_last[1][1], TILE, TILE - MARGIN)
    yy, xx = d.y.values, d.x.values
    keep = (yy >= lo_y - 0.5) & (yy < hi_y - 0.5) & (xx >= lo_x - 0.5) & (xx < hi_x - 0.5)
    return np.c_[(yy + y0)[keep], (xx + x0)[keep], d.score.values[keep]]


def detectors(X, heat_only=False):
    """{name: DataFrame frame, y, x, score} of every detector of the architecture study on tiles X
    (heat_only: only the deciders on heatmap marks)."""
    import torch
    from archstudy import TOP, clf_points, context_channels, heat_cands, heat_points, log_points, merge_points, unet_points_for
    from common import DOMAINS, REPO, crops_at, native_pts, propose
    from model import load_model
    O = REPO / "out" / "beyond_afm" / "archstudy" / DOMAIN
    out = {}
    for sc in (() if heat_only else (0.8, 1.0, 1.3)):
        out[f"LoG (sigma x{sc})"] = log_points(DOMAIN, X, sc)
    # LoG + CNN: the training proposals (propose, w=3, top 60 per tile), 33 x 33 crops + tile context
    C, F, P = [], [], []
    for i, x in enumerate(X):
        q = propose(DOMAIN, x, top=TOP[DOMAIN], w=3)
        c = crops_at(x, q, 16, odd=True)
        C.append(np.concatenate([c, context_channels(q, c.shape[-1])], 1).astype(np.float16))
        F.append(np.full(len(q), i))
        P.append(np.c_[q, native_pts(DOMAIN, q)])
    cands = dict(crops=np.concatenate(C), frame=np.concatenate(F), pts=np.concatenate(P).astype(np.float32))
    r = 2 * DOMAINS[DOMAIN]["r_match"]
    hcands = {}
    for f in sorted(O.glob("clf_*.pt")):
        pre = torch.load(f, map_location="cpu", weights_only=False).get("meta", {}).get("cands") or ""
        if pre.startswith("heat"):  # heat-marked decider: the heatmap U-Net's top 45 maxima per tile
            hn = pre[4:].rstrip("_")
            if hn not in hcands:
                hcands[hn] = heat_cands(DOMAIN, load_model(O / f"heat_{hn}.pt")[0], X, 45)
            d, d2 = clf_points(DOMAIN, f, hcands[hn])
            label = f"heatmap marks + CNN {f.stem[4:]}"
        elif heat_only:
            continue
        else:
            d, d2 = clf_points(DOMAIN, f, cands)
            label = f"LoG + CNN {f.stem[4:]}"
        out[label] = d
        if d2 is not None:
            out[f"{label} (offset, merged {r:g} px)"] = merge_points(d2.reset_index(drop=True), r)
    if heat_only:
        return out
    for f in sorted(O.glob("heat_*.pt")):
        net, _ = load_model(f)
        out[f"heatmap U-Net {f.stem[5:]}"] = heat_points(DOMAIN, net, X)
    base = REPO / "out" / "beyond_afm" / DOMAIN
    w = base / "unet" / "weights.pt"
    if w.exists():
        du, _ = unet_points_for(DOMAIN, w, X)
        out["U-Net (prototype)"] = du.rename(columns={"p_unet": "score"})[["frame", "y", "x", "score"]]
        dc, _ = unet_points_for(DOMAIN, w, X, base / "clf" / "clf_cnn8.pt")
        out["U-Net + classifier (prototype)"] = dc.rename(columns={"p_clf": "score"})[["frame", "y", "x", "score"]]
    return out


def trackpy_points(img, rows):
    """trackpy.locate (Crocker-Grier), diameter 5 px, ranked by integrated brightness (mass)."""
    import trackpy as tp
    sub = img[rows[0]:rows[1]]
    f = tp.locate(sub, 5, minmass=0, separation=3, preprocess=True)
    return np.c_[f.y.values + rows[0], f.x.values, f.mass.values]


def cmd_dets(a):
    import torch
    torch.set_num_threads(a.threads)
    od = OUT / "dets" / a.set
    od.mkdir(parents=True, exist_ok=True)
    for f in a.frames:
        fid = frame_ids(a.set)[f]
        X, org = tile_stack(a.set, 1, fid)
        fl = ((org[:, 0].min(), org[:, 0].max()), (org[:, 1].min(), org[:, 1].max()))
        res = {k: to_image(v.reset_index(drop=True), org, fl) for k, v in detectors(X, a.heat_only).items()}
        if a.heat_only:  # add to the frame's saved detections
            res = {**dict(np.load(od / f"frame{fid}.npz")), **res}
        else:
            res["trackpy (d=5, by mass)"] = trackpy_points(load(a.set, 1, fid), ROWS[a.set])
        np.savez(od / f"frame{fid}.npz", **{k: v.astype(np.float32) for k, v in res.items()})
        print(f"frame {fid}: {len(X)} tiles; " + ", ".join(f"{k} {len(v)}" for k, v in res.items()), flush=True)


def in_view(cal, pts, rows, margin=5):
    """Marks whose line of sight (cloud mid-depth) lands inside every other camera's image data."""
    C, d = rays(cal[1], pts[:, 1], pts[:, 0])
    dep = cal.get("depth", DEPTH)
    X = C + ((dep[0] + dep[1]) / 2 / (d @ cal[1]["R"][2]))[:, None] * d
    ok = np.ones(len(pts), bool)
    for c in CAMS[1:]:
        u, v = project(cal[c], X)
        ok &= (u > margin) & (u < 2056 - margin) & (v > rows[0] + margin) & (v < rows[1] - margin)
    return ok


def cmd_score(a):
    cal = calib_corrected(a.set)
    R0, R1 = ROWS[a.set]
    rows = []
    for fz in sorted((OUT / "dets" / a.set).glob("frame*.npz")):
        fid = int(fz.stem[5:])
        dets = dict(np.load(fz))
        ev = {c: candidates(load(a.set, c, fid)) for c in CAMS}
        trees = {c: cKDTree(ev[c][:, :2]) for c in CAMS[1:]}
        # the reference: camera-1 candidates that all four views confirm
        c0 = HALF_COL + 4 if a.cols == "right" else -1
        ref = ev[1][in_view(cal, ev[1], (R0, R1)) & (ev[1][:, 0] >= R0 + MARGIN) & (ev[1][:, 0] < R1 - MARGIN)
                    & (ev[1][:, 1] >= c0)]
        b, _ = support(cal, 1, ref, trees, cal.get("depth", DEPTH), EPS, step=0.02)
        ref = ref[b == 3]
        rtree = cKDTree(ref[:, :2])
        print(f"frame {fid}: {len(ev[1])} camera-1 candidates, {len(ref)} stereo-confirmed reference particles", flush=True)
        for name, d in dets.items():
            d = d[in_view(cal, d, (R0, R1)) & (d[:, 0] >= R0 + MARGIN) & (d[:, 0] < R1 - MARGIN) & (d[:, 1] >= c0)]
            d = d[np.argsort(-d[:, 2])]
            b, _ = support(cal, 1, d, trees, cal.get("depth", DEPTH), EPS, step=0.02)
            sh = d.copy()
            sh[:, 0] = np.where(sh[:, 0] + 17 < R1 - MARGIN, sh[:, 0] + 17, sh[:, 0] - 17)
            sh[:, 1] = np.where(sh[:, 1] + 23 < 2056, sh[:, 1] + 23, sh[:, 1] - 23)  # stays right of the split
            bs, _ = support(cal, 1, sh, trees, cal.get("depth", DEPTH), EPS, step=0.02)
            hit_ref = rtree.query(d[:, :2], distance_upper_bound=1.5)[1]
            for k in a.ks:
                if k > len(d):
                    break
                found = np.unique(hit_ref[:k][hit_ref[:k] < len(ref)])
                rows.append(dict(set=a.set, frame=fid, method=name, k=k, n_dets=len(d), confirmed=np.mean(b[:k] == 3),
                                 confirmed_2of3=np.mean(b[:k] >= 2), chance=np.mean(bs[:k] == 3),
                                 ref_recall=len(found) / max(1, len(ref)), n_ref=len(ref), cut=float(d[k - 1, 2])))
            print(f"   {name:45s} {len(d):6d} marks; confirmed share at k = " +
                  " ".join(f"{r['k']}:{r['confirmed']:.3f}" for r in rows if r["method"] == name and r["frame"] == fid), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"stereo_scores_{a.set}{'_right' if a.cols == 'right' else ''}.csv", index=False)
    g = df.groupby(["method", "k"])[["confirmed", "confirmed_2of3", "chance", "ref_recall"]].mean().reset_index()
    pd.set_option("display.width", 250)
    print(g.pivot(index="method", columns="k", values="confirmed").round(3).to_string())
    print("reference recall")
    print(g.pivot(index="method", columns="k", values="ref_recall").round(3).to_string())
    print("chance")
    print(g.pivot(index="method", columns="k", values="chance").round(3).to_string())


# ---------------------------------------------------------------- a stereo-taught decider

HALF_COL = 1028  # spatial split of camera 1: the decider learns on columns < 1028, is scored on the rest


def mark_cands(s, f, cal=None, trees=None):
    """The LoG + CNN proposals (archstudy propose, top 60 per tile, w=3) of camera 1, frame f, in image
    coordinates, with their 5-channel crops; with cal and trees also the stereo label of each mark:
    1 = all three other cameras confirm it (eps 1 px), 0 = at most one does (the dense evidence lets
    one view agree by chance), -1 = two (left out), or the mark's line of sight leaves another camera."""
    from archstudy import TOP, context_channels
    from common import crops_at, native_pts, propose
    X, org = tile_stack(s, 1, f)
    fl = ((org[:, 0].min(), org[:, 0].max()), (org[:, 1].min(), org[:, 1].max()))
    C, D = [], []
    for i, x in enumerate(X):
        q = propose(DOMAIN, x, top=TOP[DOMAIN], w=3)
        pn = native_pts(DOMAIN, q)
        d = pd.DataFrame(dict(frame=i, y=pn[:, 0], x=pn[:, 1], score=q[:, 2]))
        keep = to_image_mask(d, org, fl)
        c = crops_at(x, q, 16, odd=True)
        C.append(np.concatenate([c, context_channels(q, c.shape[-1])], 1)[keep].astype(np.float16))
        D.append(np.c_[pn[keep, 0] + org[i, 0], pn[keep, 1] + org[i, 1], q[keep, 2]])
    crops, pts = np.concatenate(C), np.concatenate(D)
    lab = None
    if cal is not None:
        R0, R1 = ROWS[s]
        ok = in_view(cal, pts, (R0, R1)) & (pts[:, 0] >= R0 + MARGIN) & (pts[:, 0] < R1 - MARGIN)
        b, _ = support(cal, 1, pts, trees, cal.get("depth", DEPTH), EPS, step=0.02)
        lab = np.where(b == 3, 1, np.where(b <= 1, 0, -1)).astype(np.int8)
        lab[~ok] = -1
        return crops, pts, lab, np.where(ok, b, -1).astype(np.int8)
    return crops, pts, lab, None


def to_image_mask(d, org, first_last):
    y0, x0 = org[d.frame.astype(int)].T
    lo_y = np.where(y0 == first_last[0][0], 0, MARGIN)
    hi_y = np.where(y0 == first_last[0][1], TILE, TILE - MARGIN)
    lo_x = np.where(x0 == first_last[1][0], 0, MARGIN)
    hi_x = np.where(x0 == first_last[1][1], TILE, TILE - MARGIN)
    yy, xx = d.y.values, d.x.values
    return (yy >= lo_y - 0.5) & (yy < hi_y - 0.5) & (xx >= lo_x - 0.5) & (xx < hi_x - 0.5)


def cmd_stereo_cands(a):
    cal = calib_corrected(a.set)
    od = OUT / "stereo_cands" / a.set
    od.mkdir(parents=True, exist_ok=True)
    for f in a.frames:
        fid = frame_ids(a.set)[f]
        if (od / f"frame{fid}.npz").exists():
            continue
        ev = {c: candidates(load(a.set, c, fid)) for c in CAMS[1:]}
        trees = {c: cKDTree(ev[c][:, :2]) for c in CAMS[1:]}
        crops, pts, lab, sup = mark_cands(a.set, fid, cal, trees)
        np.savez(od / f"frame{fid}.npz", crops=crops, pts=pts.astype(np.float32), label=lab, support=sup)
        print(f"frame {fid}: {len(lab)} marks; views agreeing 0/1/2/3 (out of view -1): "
              f"{np.bincount(sup + 1, minlength=5).tolist()}", flush=True)


def cmd_stereo_train(a):
    """The LoG + CNN decider of the architecture study (SpotClassifier w8, 5 channels), trained on the
    stereo labels of camera 1's left half (columns < 1028) only; --init starts it from the synthetic one."""
    import torch
    from torch import nn
    from archstudy import dihedral, load_spotnet, predict_crops
    from cascade import SpotClassifier, roc_auc, save_clf
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    xs, ys, xv, yv = [], [], [], []
    for f in sorted((OUT / "stereo_cands" / a.set).glob("frame*.npz")):
        z = np.load(f)
        if int(f.stem[5:]) in a.test_frames:
            continue
        left = z["pts"][:, 1] < HALF_COL - 4
        right = z["pts"][:, 1] >= HALF_COL + 4
        k = (z["label"] >= 0)
        xs.append(z["crops"][k & left])
        ys.append(z["label"][k & left])
        xv.append(z["crops"][k & right][::5])
        yv.append(z["label"][k & right][::5])
    x, y = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys).astype(np.float32))
    xv, yv = np.concatenate(xv), np.concatenate(yv)
    net = SpotClassifier(5, a.width)
    if a.init:
        src, _, _ = load_spotnet(REPO_OUT / f"clf_{a.init}.pt")
        sd = {k: v for k, v in src.state_dict().items() if not k.startswith("head")}
        net.load_state_dict(sd, strict=False)
        net.head.weight.data[:] = src.head.weight.data[:1]
        net.head.bias.data[:] = src.head.bias.data[:1]
    pos = float(y.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.name}: {len(x)} left-half marks ({pos:.1%} confirmed), {len(xv)} right-half marks for the AUC "
          f"(frames other than {a.test_frames})", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            k = int(torch.randint(0, 8, (1,), generator=g))
            loss = lossf(net(dihedral(x[idx].float(), k)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        p, _ = predict_crops(net, xv, False)
        print(f"  epoch {ep + 1}: AUC (other frames, right half) {roc_auc(p, yv == 1):.4f}  [{(time.time() - t0) / 60:.1f} min]",
              flush=True)
    save_clf(net, "cnn", OUT / f"stereo_clf_{a.name}.pt", half=16, set=a.set, init=a.init or "")


def cmd_stereo_eval(a):
    """Add the stereo-taught deciders' scores on the test frames' proposals to the saved detections."""
    import torch
    from archstudy import predict_crops
    from cascade import load_clf
    torch.set_num_threads(a.threads)
    for f in a.test_frames:
        fz = OUT / "dets" / a.set / f"frame{f}.npz"
        dets = dict(np.load(fz))
        crops, pts, _, _ = mark_cands(a.set, f)
        for w in sorted(OUT.glob("stereo_clf_*.pt")):
            net, _ = load_clf(w)
            p, _ = predict_crops(net, crops, False)
            dets[f"LoG + CNN stereo-taught {w.stem[11:]}"] = np.c_[pts[:, :2], p].astype(np.float32)
        np.savez(fz, **dets)
        print(f"frame {f}: {len(pts)} marks scored by {len(list(OUT.glob('stereo_clf_*.pt')))} stereo-taught deciders", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["dets", "score", "stereo_cands", "stereo_train", "stereo_eval"])
    p.add_argument("--test-frames", type=int, nargs="+", default=[4910, 4925, 4940], help="frame ids kept out of training")
    p.add_argument("--name", default="cnn8")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--init", default="", help="stereo_train: start from out/.../archstudy/dusty_plasma/clf_<INIT>.pt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cols", default="all", choices=["all", "right"], help="score: only marks right of the split")
    p.add_argument("--set", default="may2023")
    p.add_argument("--frames", type=int, nargs="+", default=[10, 25, 40])
    p.add_argument("--ks", type=int, nargs="+", default=[1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--heat-only", action="store_true", help="dets: only add the deciders on heatmap marks to saved frames")
    a = p.parse_args(argv)
    {"dets": cmd_dets, "score": cmd_score, "stereo_cands": cmd_stereo_cands, "stereo_train": cmd_stereo_train,
     "stereo_eval": cmd_stereo_eval}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())

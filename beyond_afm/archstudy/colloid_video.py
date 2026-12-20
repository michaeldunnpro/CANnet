"""LoG + CNN (with the offset head) on the real trackpy bulk_water video, tracked and scored exactly as
colloids/run_video.py scores the U-Net and trackpy (track counts, Stokes-Einstein diffusion).

    python beyond_afm/archstudy/colloid_video.py --clf out/beyond_afm/archstudy/colloids/clf_reg8ctx.pt

Operating point: the CNN cut giving 0.25 false detections per synthetic 64 x 64 tile (eval.csv),
as run_video.py does for the U-Net. The U-Net and trackpy rows come from run_video.py's own summary.

Track hysteresis (rows marked "hysteresis"): link every detection above a loose cut (--low), keep only
tracks that reach the strict cut at least once, as Canny keeps weak edges joined to strong ones. Also
applied to the U-Net's saved regions (start at its classifier cut 0.16, continue with any region).
--retrack skips detection and re-scores the saved detections.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "beyond_afm" / "colloids"), str(REPO / "unet")]
from archstudy import context_channels, load_spotnet, native_pts, predict_crops  # noqa: E402
from common import crops_at, propose  # noqa: E402

VID = REPO / "out" / "beyond_afm" / "colloids" / "video"


def nms(f, r, score="p"):
    """Per frame, drop a detection within r native px of a higher-scoring one. The CNN never learned to
    reject a second mark on the same particle (those marks are left out of training), and defocused
    particles (bright rings) give several LoG maxima."""
    from scipy.spatial import cKDTree
    keep = []
    for _, g in f.groupby("frame"):
        g = g.sort_values(score, ascending=False)
        yx = g[["y", "x"]].values
        tree, taken, ok = cKDTree(yx), np.zeros(len(g), bool), np.zeros(len(g), bool)
        for i in range(len(g)):
            if taken[i]:
                continue
            ok[i] = True
            taken[tree.query_ball_point(yx[i], r)] = True
        keep.append(g[ok])
    return pd.concat(keep).sort_values(["frame"]).reset_index(drop=True)


def hysteresis(f, start, score="p"):
    """Link all detections (as run_video.track links), keep tracks whose best score reaches `start`."""
    import trackpy as tp
    tp.quiet()
    t = tp.link(f[["frame", "y", "x", score]].copy(), search_range=5, memory=3)
    keep = t.groupby("particle")[score].transform("max") >= start
    return t[keep].drop(columns="particle").reset_index(drop=True)


def main(argv=None):
    import importlib.util
    from data import prepare
    col = sys.modules["common"]  # this folder's common.py; colloids/common.py is loaded by path below
    p = argparse.ArgumentParser()
    p.add_argument("--clf", required=True)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--fp", type=float, default=0.25)
    p.add_argument("--low", type=float, default=0.5, help="loose cut for track hysteresis")
    p.add_argument("--retrack", action="store_true")
    p.add_argument("--nms", type=float, default=0, help="merge accepted detections closer than this (native px)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--setnms", default="", help="re-score each frame's marks with this setnms.py model "
                                               "(offset head positions; cut at its 0.25 false/tile point)")
    a = p.parse_args(argv)
    spec = importlib.util.spec_from_file_location("colloid_common", REPO / "beyond_afm" / "colloids" / "common.py")
    colc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(colc)
    spec = importlib.util.spec_from_file_location("run_video", REPO / "beyond_afm" / "colloids" / "run_video.py")
    sys.modules["common"] = colc
    rv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rv)
    sys.modules["common"] = col
    frames = colc.load_frames()[:a.frames]
    net_frames = np.stack([colc.to_net(255 - f) for f in frames])
    clf, reg, half = load_spotnet(a.clf)
    import torch
    torch.set_num_threads(a.threads)
    pre = torch.load(a.clf, map_location="cpu", weights_only=False).get("meta", {}).get("cands") or ""
    heatnet = None
    if pre.startswith("heat"):  # decider trained on heatmap U-Net marks: mark the frames with that U-Net
        from model import load_model
        from archstudy import heat_cands
        heatnet = load_model(HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / "colloids" / f"heat_{pre[4:].rstrip('_')}.pt")[0]
    O = HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / "colloids"
    ev = pd.concat([pd.read_csv(f) for f in (O / "eval_clf.csv", O / "eval.csv") if f.exists()])  # eval --only-clf first
    name = Path(a.clf).stem[4:]
    rows = {}
    setck = None
    if a.setnms:
        from setnms import rescore
        setck = torch.load(a.setnms, map_location="cpu", weights_only=False)
        name = f"{name}+{Path(a.setnms).stem}"
    for variant, tag in ((f"LoG + CNN {name}", "centre"), (f"LoG + CNN {name} (offset head)", "offset")):
        g = ev[(ev.method == variant) & (ev.false_per_img <= a.fp)].sort_values("recall")
        if not len(g):
            continue
        rows[tag] = float(g.iloc[-1].cut)
    if setck is not None:
        rows = {"offset": setck["cut25"]}
    dets = {k: [] for k in rows}
    T = len(net_frames) if not a.retrack else 0
    for t in range(T):
        st = [prepare(np.kron(net_frames[min(max(t + d, 0), T - 1)], np.ones((2, 2), np.float32)), 2) for d in (-1, 0, 1)]
        x = np.stack(st).astype(np.float32)
        # as in training: the strongest 80 marks per 64 x 64 native px (128 x 128 net px) of frame
        if heatnet is not None:  # as in its training: the top 30 heat maxima per 128 x 128 net px
            hc = heat_cands("colloids", heatnet, x[None], int(30 * x.shape[1] * x.shape[2] / 128 ** 2), half)
            q, c = hc["pts"][:, :3], hc["crops"][:, :clf.n_in]
        else:
            q = propose("colloids", x, top=int(80 * x.shape[1] * x.shape[2] / 128 ** 2), w=3)
            c = crops_at(x, q, half, odd=True)
            c = np.concatenate([c, context_channels(q, c.shape[-1])], 1)
            c = np.clip(c, -6e4, 6e4)[:, :clf.n_in]
        pr, off = predict_crops(clf, c, reg, ks=(0, 6))  # 2 of the 8 dihedral views (speed); see README
        pn = native_pts("colloids", q)
        if setck is not None:
            pn_off = native_pts("colloids", np.c_[np.round(q[:, 0]) + np.clip(off[:, 0], -3, 3),
                                                  np.round(q[:, 1]) + np.clip(off[:, 1], -3, 3)])
            pr = rescore(setck, t, pr, off, q[:, 2], pn_off)
        for tag, cut in rows.items():
            k = pr >= min(cut, a.low)
            if tag == "offset" and reg:
                pn2 = native_pts("colloids", np.c_[np.round(q[:, 0]) + np.clip(off[:, 0], -3, 3),
                                                  np.round(q[:, 1]) + np.clip(off[:, 1], -3, 3)])
                yx = pn2[k]
            else:
                yx = pn[k]
            dets[tag].append(pd.DataFrame(dict(frame=t, y=yx[:, 0], x=yx[:, 1], p=pr[k])))
        if t % 50 == 0:
            print(f"  frame {t}: {len(q)} marks, {int((pr >= list(rows.values())[0]).sum())} kept", flush=True)
    out = []
    for tag, cut in rows.items():
        fa = VID / f"dets_LoG_CNN_{name}_{tag}_all.csv"
        if a.retrack:
            f = pd.read_csv(fa)
        else:
            f = pd.concat(dets[tag], ignore_index=True)
            f.to_csv(fa, index=False)
            f[f.p >= cut].to_csv(VID / f"dets_LoG_CNN_{name}_{tag}.csv", index=False)
        sfx = f", NMS {a.nms:g} px" if a.nms else ""
        if a.nms:
            f = nms(f, a.nms)
        r, em, ln = rv.track(f[f.p >= cut], f"LoG + CNN {name} ({tag}, p >= {cut:.2f}{sfx})")
        out.append(r)
        r, em, ln = rv.track(hysteresis(f, cut), f"LoG + CNN {name} ({tag}, hysteresis: start p >= {cut:.2f}, "
                                                 f"continue p >= {f.p.min():.2f}{sfx})")
        out.append(r)
    reg = VID / "unet_regions.csv"  # every U-Net region at seed 0.3 with its classifier score (run_video.py)
    if not reg.exists():
        core = REPO / "out" / "beyond_afm" / "colloids" / "unet_s0" / "weights.pt"
        cc = REPO / "out" / "beyond_afm" / "colloids" / "clf" / "clf_cnn8.pt"
        U = []
        for s in range(0, len(net_frames), 20):
            lo, hi = max(0, s - 1), min(len(net_frames), s + 21)
            X = rv.stack_inputs(net_frames[lo:hi])[s - lo:s - lo + min(20, len(net_frames) - s)]
            d, _ = rv.unet_detect(X, core, cc, seed_thr=0.3)
            d["frame"] += s
            U.append(d)
        pd.concat(U, ignore_index=True).to_csv(reg, index=False)
    u = pd.read_csv(reg)
    r, em, ln = rv.track(u[u.p_clf >= 0.16], "U-Net + classifier (p >= 0.16, rerun)")
    out.append(r)
    r, em, ln = rv.track(hysteresis(u, 0.16, "p_clf"), "U-Net + classifier (hysteresis: start p >= 0.16, any region)")
    out.append(r)
    prev = pd.read_csv(VID / "summary.csv")
    res = pd.concat([prev, pd.DataFrame(out)], ignore_index=True)
    res.to_csv(HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / "colloids" /
               f"video_summary{'_nms' + format(a.nms, 'g') if a.nms else ''}{'_setnms' if setck is not None else ''}.csv",
               index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())

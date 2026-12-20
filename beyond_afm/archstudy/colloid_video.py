"""LoG + CNN (with the offset head) on the real trackpy bulk_water video, tracked and scored exactly as
colloids/run_video.py scores the U-Net and trackpy (track counts, Stokes-Einstein diffusion).

    python beyond_afm/archstudy/colloid_video.py --clf out/beyond_afm/archstudy/colloids/clf_reg8ctx.pt

Operating point: the CNN cut giving 0.25 false detections per synthetic 64 x 64 tile (eval.csv),
as run_video.py does for the U-Net. The U-Net and trackpy rows come from run_video.py's own summary.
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


def main(argv=None):
    import importlib.util
    from data import prepare
    col = sys.modules["common"]  # this folder's common.py; colloids/common.py is loaded by path below
    p = argparse.ArgumentParser()
    p.add_argument("--clf", required=True)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--fp", type=float, default=0.25)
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
    ev = pd.read_csv(HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / "colloids" / "eval.csv")
    name = Path(a.clf).stem[4:]
    rows = {}
    for variant, tag in ((f"LoG + CNN {name}", "centre"), (f"LoG + CNN {name} (offset head)", "offset")):
        g = ev[(ev.method == variant) & (ev.false_per_img <= a.fp)].sort_values("recall")
        if not len(g):
            continue
        rows[tag] = float(g.iloc[-1].cut)
    dets = {k: [] for k in rows}
    T = len(net_frames)
    for t in range(T):
        st = [prepare(np.kron(net_frames[min(max(t + d, 0), T - 1)], np.ones((2, 2), np.float32)), 2) for d in (-1, 0, 1)]
        x = np.stack(st).astype(np.float32)
        # as in training: the strongest 80 marks per 64 x 64 native px (128 x 128 net px) of frame
        q = propose("colloids", x, top=int(80 * x.shape[1] * x.shape[2] / 128 ** 2), w=3)
        c = crops_at(x, q, half, odd=True)
        c = np.concatenate([c, context_channels(q, c.shape[-1])], 1)
        c = np.clip(c, -6e4, 6e4)[:, :clf.n_in]
        pr, off = predict_crops(clf, c, reg, ks=(0, 6))  # 2 of the 8 dihedral views (speed); see README
        pn = native_pts("colloids", q)
        for tag, cut in rows.items():
            k = pr >= cut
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
        f = pd.concat(dets[tag], ignore_index=True)
        f.to_csv(VID / f"dets_LoG_CNN_{name}_{tag}.csv", index=False)
        r, em, ln = rv.track(f, f"LoG + CNN {name} ({tag}, p >= {cut:.2f})")
        out.append(r)
    prev = pd.read_csv(VID / "summary.csv")
    res = pd.concat([prev, pd.DataFrame(out)], ignore_index=True)
    res.to_csv(HERE.parents[1] / "out" / "beyond_afm" / "archstudy" / "colloids" / "video_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())

"""A stricter check beside Dotti et al.'s metric: the same IoMin >= 0.5 rule, but one-to-one.

Their scorer lets one predicted event match every labelled event it covers (IoMin = overlap over the
SMALLER of the two, so a labelled spark lying inside a huge predicted puff has IoMin 1). A method can
then gain by merging: one giant puff region "finds" every puff in the cell with a single correct
prediction. Here each prediction and each labelled event is used at most once (maximum matching
within each class, same IoMin >= 0.5), so merging no longer pays; splitting one event into many
predictions does not pay either (the extra pieces count as false). Also reported: the share of predictions that cover 2 or
more labelled events, and the median volume of predicted vs labelled events.

    python strict_metric.py <masks dir> [<masks dir> ...]      # 9 test movies; writes <dir>/strict.log per movie
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT, TEST, load  # noqa: E402

CL = ("sparks", "waves", "puffs")


def exclusive(pi):
    """As dotti_metric.exclusive_ids: earlier classes keep contested voxels, ids unique across classes."""
    taken = np.zeros(next(iter(pi.values())).shape, bool)
    out, off = {}, 0
    for e in CL:
        m = np.where(taken, 0, pi[e])
        ids = np.unique(m[m > 0])
        lut = np.zeros(int(pi[e].max()) + 1, np.int64)
        lut[ids] = np.arange(1, len(ids) + 1) + off
        out[e] = lut[m]
        off += len(ids)
        taken |= m > 0
    return out


def one_to_one(p, g, k):
    """Largest set of (prediction, labelled event) pairs of one class with IoMin >= 0.5 in which each is
    used at most once (maximum bipartite matching)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    p, g = p[k], g[k]
    if not len(p):
        return 0
    up, ip = np.unique(p, return_inverse=True)
    ug, ig = np.unique(g, return_inverse=True)
    M = csr_matrix((np.ones(len(ip)), (ip, ig)), shape=(len(up), len(ug)))
    return int((maximum_bipartite_matching(M, perm_type="column") >= 0).sum())


def movie(d, sid):
    _, cls, ev = load(sid)
    z = np.load(Path(d) / f"{sid}.npz")
    P = exclusive({e: (z[e] if e in z.files else np.zeros_like(z["sparks"])) for e in CL})
    A = sum(P.values())
    pc = np.zeros(int(A.max()) + 1, np.int8)
    for i, e in enumerate(CL, 1):
        pc[np.unique(P[e][P[e] > 0])] = i
    G = np.where((cls >= 1) & (cls <= 3), ev, 0).astype(np.int64)
    gc = np.zeros(int(G.max()) + 1, np.int8)
    for c in (1, 2, 3):
        gc[np.unique(G[cls == c])] = c
    gc[0] = 0
    ps = np.bincount(A.ravel(), minlength=len(pc))
    gs = np.bincount(G.ravel(), minlength=len(gc))
    ign = np.bincount(A[cls == 4], minlength=len(pc))
    m = (A > 0) & (G > 0)
    key = A[m] * len(gc) + G[m]
    u, n = np.unique(key, return_counts=True)
    p, g = u // len(gc), u % len(gc)
    io = n / np.minimum(ps[p], gs[g])
    k = io >= 0.5
    p, g, io = p[k], g[k], io[k]
    res = {}
    matched_any = np.zeros(len(pc), bool)
    matched_any[p] = True
    ncover = np.bincount(p, minlength=len(pc))
    for c in (1, 2, 3):
        preds = np.nonzero(pc == c)[0]
        ignored = preds[(~matched_any[preds]) & (ign[preds] >= 0.5 * np.maximum(ps[preds], 1))]
        gts = np.nonzero(gc == c)[0]
        tp_p_many = len(np.unique(p[(pc[p] == c) & (gc[g] == c)]))
        tp_g_many = len(np.unique(g[(pc[p] == c) & (gc[g] == c)]))
        tp_one = one_to_one(p, g, (pc[p] == c) & (gc[g] == c))
        res[c] = dict(n_pred=len(preds), ignored=len(ignored), n_gt=len(gts), tp_p_many=tp_p_many,
                      tp_g_many=tp_g_many, tp_one=tp_one, multi=int((ncover[preds] >= 2).sum()),
                      vol_pred=list(ps[preds]), vol_gt=list(gs[gts]))
    return res


def report(d):
    acc = {c: dict(n_pred=0, ignored=0, n_gt=0, tp_p_many=0, tp_g_many=0, tp_one=0, multi=0, vol_pred=[], vol_gt=[])
           for c in (1, 2, 3)}
    lines = []
    for sid in TEST:
        r = movie(d, sid)
        lines.append(f"{sid}  " + "  ".join(f"{CL[c - 1]} {r[c]['tp_one']}/{r[c]['n_gt']} found, "
                                         f"{r[c]['tp_one']}/{r[c]['n_pred'] - r[c]['ignored']} correct" for c in (1, 2, 3)))
        for c in (1, 2, 3):
            for k, v in r[c].items():
                acc[c][k] += v
    out = {}
    for c, v in acc.items():
        den = max(v["n_pred"] - v["ignored"], 1)
        pm, rm = v["tp_p_many"] / den, v["tp_g_many"] / max(v["n_gt"], 1)
        po, ro = v["tp_one"] / den, v["tp_one"] / max(v["n_gt"], 1)
        out[CL[c - 1]] = dict(f1_paper=2 * pm * rm / max(pm + rm, 1e-9), f1_one=2 * po * ro / max(po + ro, 1e-9),
                              n_pred=v["n_pred"], multi=v["multi"],
                              med_vol_pred=float(np.median(v["vol_pred"])) if v["vol_pred"] else 0.0,
                              med_vol_gt=float(np.median(v["vol_gt"])) if v["vol_gt"] else 0.0)
    (Path(d) / "strict.log").write_text("\n".join(lines) + "\n")  # per-movie one-to-one counts (bootstrap_test.py format)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        d = Path(d) if Path(d).exists() else OUT / "masks" / d
        r = report(d)
        avg_p = np.mean([v["f1_paper"] for v in r.values()])
        avg_o = np.mean([v["f1_one"] for v in r.values()])
        print(f"{d.name}: paper rule avg {avg_p:.3f}, one-to-one avg {avg_o:.3f}")
        for e, v in r.items():
            print(f"  {e:6s} F1 paper {v['f1_paper']:.3f}  one-to-one {v['f1_one']:.3f}  predictions {v['n_pred']:4d}, "
                  f"covering 2+ events {v['multi']:3d}; median volume predicted {v['med_vol_pred']:.0f} vs labelled {v['med_vol_gt']:.0f}",
                  flush=True)

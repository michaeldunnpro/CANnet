"""How much the prediction depends on the time between images: the same scene and middle image, with the two neighbours
taken k images away (k = 0: the middle image three times). Prints one JSON line per net and k.

    python beyond_afm/solar_magnetograms/image_spacing.py sp_t10988a1
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import region_net  # noqa: E402

ARMS = ("calcium_s0", "calcium_s1", "calcium_ar_s0", "calcium_ar_s1")


def spaced(d, k):
    """The hour with neighbours k images away, and the frames for which both exist."""
    at = {int(f): j for j, f in enumerate(d["frames"])}
    g, ok = d["g"].copy(), []
    for j, f in enumerate(d["frames"]):
        a, b = at.get(int(f) - k), at.get(int(f) + k)
        if k == 1:  # as measured
            ok.append(j)
        elif a is not None and b is not None:
            g[j, 0], g[j, 2] = d["g"][a, 1], d["g"][b, 1]
            ok.append(j)
    return dict(d, g=g), ok


def main(h):
    torch.set_num_threads(1)
    fold = {q: o for o, f in enumerate(C.folds()) for q in f} | dict(C.sp_tests())
    o, d, frames = fold[h], C.load(h), region_net.frames
    V = {k: v for k in (0, 1, 2, 3) if (v := spaced(d, k))[1]}
    if len(V) > 3 and not set.intersection(*(set(v[1]) for v in V.values())):
        V.pop(3)
    use = sorted(set.intersection(*(set(v[1]) for v in V.values())))[:2]  # the same frames for every k
    for arm in ARMS:
        ck = torch.load(C.OUT / arm / f"fold{o}.pt", weights_only=False)
        net = region_net.RegionNet(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        for k, (dk, _) in V.items():
            C.load = lambda *a, dk=dk, **kw: dict(dk)
            region_net.frames = lambda *a: (frames(*a)[0][use], None)
            with tempfile.TemporaryDirectory() as t:
                region_net.predict(net, h, o, Path(t), "calcium")
                with np.load(Path(t) / f"{h}.npz") as z:
                    p = z["p"].astype(np.float32)
            s = [C.score_frame(q, d["v"][j], d["ok"][j], d["spot"]) for q, j in zip(p, use)]
            mean = {c: round(float(np.mean([x[c] for x in s])), 4) for c in ("strong_ratio", "flux_ratio", "r_1")}
            print(json.dumps(dict(hour=h, net=arm, k=k, **mean)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

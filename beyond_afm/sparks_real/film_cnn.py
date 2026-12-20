"""The movie summary as an input to the CNN decider (round 7, 2026-12-20).

Movie context helped the boosted event decider on puffs; here the same idea goes into the mark-level
CNN (pipeline.py's three-class wide decider). A movie summary that does not use the CNN itself (the
medians and upper quartiles of eight F0 and footprint measures over the movie's 50 strongest
candidates, and how many candidates it has) modulates the CNN's pooled features by feature-wise
linear modulation, FiLM (Perez et al. 2018): h = pooled * (1 + gamma(m)) + beta(m), with gamma and beta
starting at zero, so the net starts as the plain decider.

A controlled pair: the plain decider and the FiLM decider, same seed, data, order and recipe, trained on
the training movies outside fold 0 (as cnn16mw_f0) with the 'nothing' marks thinned to 15000, scored
on the fold-0 movies and the 4 validation movies (marks it never saw).

    python beyond_afm/sparks_real/film_cnn.py --epochs 8 --threads 3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
import pipeline as pl  # noqa: E402
from common import OUT, TRAIN, VAL  # noqa: E402

MOVKEYS = ["b_fdhm", "b_fd20", "b_integral", "b_log_amp", "site_200"]
FOOTKEYS = ["log_peak", "fdhm", "dur"]


def summary_nocnn(sid):
    """18 numbers per movie, no CNN: log candidate count, log mark count, and the median and 75th
    percentile of 8 measures over the 50 strongest candidates (by peak)."""
    e = ev.load_ev(sid, raw=True)
    site = np.load(ev.EV / f"{sid}_site.npy")
    si = {k: i for i, k in enumerate(ev.SITE)}
    fi = {k: i for i, k in enumerate(ev.FOOT)}
    V = np.concatenate([site[:, [si[k] for k in MOVKEYS]], e["foot"][:, [fi[k] for k in FOOTKEYS]]], 1)
    top = np.argsort(-e["foot"][:, fi["log_peak"]])[:50]
    nm = len(np.load(OUT / "allmarks" / f"{sid}.npz")["pts"])
    return np.r_[np.log1p(len(V)), np.log1p(nm), np.median(V[top], 0), np.percentile(V[top], 75, 0)].astype(np.float32)


def load(ids, neg_total, seed=0):
    """Crops (narrow + wide view), classes and movie index of every event mark and a share of the
    'nothing' marks (neg_total over all movies, in proportion)."""
    ks = {s: np.load(OUT / "cands_cls" / f"{s}.npz")["cls"] for s in ids}
    nneg = sum(int((k == 0).sum()) for k in ks.values())
    rng = np.random.default_rng(seed)
    X, Y, M = [], [], []
    for j, s in enumerate(ids):
        k = ks[s]
        keep = k > 0
        neg = np.flatnonzero(k == 0)
        take = rng.permutation(neg)[:int(round(len(neg) * min(1.0, neg_total / max(nneg, 1))))]
        keep[take] = True
        z = np.load(OUT / "cands" / f"{s}.npz")
        n = 2 * pl.HT + 1
        x = np.empty((int(keep.sum()), 2 * n, 2 * pl.HS + 1, 2 * pl.HS + 1), np.float16)
        x[:, :n] = z["crops"][keep]
        x[:, n:] = pl.crops_wide(pl.Zof(s), z["pts"][keep])
        X.append(x)
        Y.append(k[keep].astype(np.int64))
        M.append(np.full(int(keep.sum()), j))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(M)


def make(in_ch, mdim, width=16, film=True):
    import torch
    from torch import nn
    base = pl.make_multi(in_ch, width)

    class Film(nn.Module):
        def __init__(self):
            super().__init__()
            self.body, self.head = base.body, base.head
            c = self.head.in_features
            self.g = nn.Linear(mdim, c)
            self.b = nn.Linear(mdim, c)
            for l in (self.g, self.b):
                nn.init.zeros_(l.weight)
                nn.init.zeros_(l.bias)
            self.film = film

        def forward(self, x, m):
            z = self.body(x)
            h = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
            if self.film:
                h = h * (1 + self.g(m)) + self.b(m)
            return self.head(h)
    return Film()


def scores(net, X, Mv, batch=1024):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[i:i + batch], np.float32))
            mb = Mv[i:i + batch]
            z = (net(xb, mb) + net(xb.flip(-1), mb) + net(xb.flip(-2), mb) + net(xb.flip(-1, -2), mb)) / 4
            out.append(torch.softmax(z, 1).numpy())
    return np.concatenate(out)


def main(argv=None):
    import torch
    from torch import nn
    from sklearn.metrics import roc_auc_score
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--neg", type=int, default=15000)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mnoise", type=float, default=0.0,
                   help="FiLM only: Gaussian noise (in summary sd) added to the movie summary while training")
    p.add_argument("--film-only", action="store_true", help="skip the plain net (it does not depend on --mnoise)")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    tr = [s for i, s in enumerate(TRAIN) if i % 3 != a.fold]
    te = [s for i, s in enumerate(TRAIN) if i % 3 == a.fold] + list(VAL)
    summ = {s: summary_nocnn(s) for s in tr + te}
    A = np.stack([summ[s] for s in tr])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    t0 = time.time()
    X, Y, M = load(tr, a.neg)
    Xt, Yt, Mt = load(te, a.neg // 2, seed=1)
    Ms = torch.from_numpy(np.stack([(summ[s] - mu) / sd for s in tr]).astype(np.float32))
    Mts = torch.from_numpy(np.stack([(summ[s] - mu) / sd for s in te]).astype(np.float32))
    print(f"loaded {len(X)} train marks {np.bincount(Y, minlength=4).tolist()}, {len(Xt)} held-out {np.bincount(Yt, minlength=4).tolist()} "
          f"({time.time() - t0:.0f} s)", flush=True)
    x, y = torch.from_numpy(X), torch.from_numpy(Y)
    cnt = torch.bincount(y, minlength=4).float()
    w = len(y) / (4 * cnt.clamp(min=1))
    res = {}
    for film in ((True,) if a.film_only else (False, True)):
        torch.manual_seed(a.seed)
        g = torch.Generator().manual_seed(a.seed)
        net = make(x.shape[1], Ms.shape[1], film=film)
        lossf = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        batch = 128
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * (len(x) // batch))
        for ep in range(a.epochs):
            net.train()
            perm = torch.randperm(len(x), generator=g)
            for i in range(0, len(x) - batch + 1, batch):
                idx = perm[i:i + batch]
                m = Ms[M[idx.numpy()]]
                if film and a.mnoise > 0:
                    m = m + a.mnoise * torch.randn(m.shape, generator=g)
                loss = lossf(net(pl.augment(x[idx].float(), g), m), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            print(f"  {'film' if film else 'plain'} epoch {ep + 1} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        P = scores(net, Xt, Mts[Mt])
        ps = (Yt == 1) | (Yt == 3)
        r = {f"auc_{c}": float(roc_auc_score(Yt == c, P[:, c])) for c in (1, 2, 3)}
        r["auc_puff_vs_spark"] = float(roc_auc_score(Yt[ps] == 3, P[ps, 3] / (P[ps, 1] + P[ps, 3] + 1e-9)))
        name = ("film" if film else "plain") + (f"_n{a.mnoise:g}" if film and a.mnoise else "")
        res[name] = r
        print(("film " if film else "plain ") + json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
        torch.save(dict(state_dict=net.state_dict(), film=film, mu=mu, sd=sd),
                   OUT / "models" / f"filmcnn_{name}_f{a.fold}_s{a.seed}.pt")
    f = OUT / "film_cnn.json"
    allres = json.load(open(f)) if f.exists() else {}
    allres.update({f"{k}_f{a.fold}_s{a.seed}": v for k, v in res.items()})
    json.dump(allres, open(f, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())

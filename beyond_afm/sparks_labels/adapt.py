"""Adapting to an unseen movie without labels (README, third part).

    python adapt.py back  [--jobs 4]                    # this movie forwards against backwards -> events/<movie>_back.npy
    python adapt.py trees --method a_base a_self ...    # -> cv43/<method>/fold<k>.npz
    python adapt.py nets  --seed 0                      # all n_* versions of one seed -> cv43/<method>[@seed]/
    python adapt.py strictness                          # can a movie's strictness be seen without labels?
Then labels.py score and labels.py table --ref lb_et. All take --final.
"""
import argparse
import copy
import multiprocessing as mp
import sys
import time

import numpy as np

import labels as lb
from labels import cv43, ev

TREES = ("a_base", "a_self", "a_selfarrow", "a_near", "a_back", "a_rank")
NETS = ("n_base", "n_ttt", "n_self", "n_tent", "n_read")
OWN = 5  # how often an own candidate counts


def forest(n=150, seed=0):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n, min_samples_leaf=3, max_features=0.1, class_weight="balanced_subsample", random_state=seed, n_jobs=1)


def back_one(s):
    """Per candidate: probability of 'forwards', forwards and backwards version, by forests taught on the other
    time blocks of the same movie. No labels."""
    e = E[s]
    z = np.load(ev.EV / f"{s}_flip.npz")
    F, B = np.nan_to_num(ev.features(e, "foot+prop+sim")), np.nan_to_num(np.concatenate([z["foot"], z["prop"], z["sim"]], 1))
    bright = np.exp(F[:, 0])
    t = e["peaks"][:, 0]
    block = (5 * t // (t.max() + 1)).astype(int)
    out = np.full((len(t), 3), 0.5, np.float32)
    for b in range(5):
        tr, te = block != b, block == b
        if tr.sum() < 20 or not te.any():
            continue
        m = forest(200).fit(np.r_[F[tr], B[tr]], np.r_[np.ones(tr.sum()), np.zeros(tr.sum())].astype(int), sample_weight=np.tile(bright[tr], 2))
        out[te, 0], out[te, 1] = m.predict_proba(F[te])[:, 1], m.predict_proba(B[te])[:, 1]
    out[:, 2] = out[:, 0] - out[:, 1]
    np.save(ev.EV / f"{s}_back.npy", out)
    return s


def ranked(X):
    """Each feature as its rank within the movie, 0 to 1."""
    n = len(X)
    return np.stack([np.searchsorted(np.sort(c), c, side="right") for c in X.T], 1).astype(np.float32) / n


def looks(X, s):
    """What a movie looks like, no labels: summary of its likely events, and quartiles of every feature."""
    return np.r_[ev.movie_summary(E[s]), np.percentile(X[s], [25, 50, 75], axis=0).ravel()]


def likeness(X, train, s):
    """Weights of the training movies: by distance in 10 principal components of looks."""
    A = np.stack([looks(X, q) for q in train])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    U, S, V = np.linalg.svd((A - mu) / sd, full_matrices=False)
    P, q = U[:, :10], ((looks(X, s) - mu) / sd) @ V[:10].T / S[:10]
    d = np.linalg.norm(P - q, axis=1)
    w = np.exp(-0.5 * (d / np.median(d)) ** 2 * 4)
    return dict(zip(train, np.clip(w / w.mean(), 0.1, 10)))


def sure(P, s=None):
    """Guessed classes the base is sure of; -1 elsewhere. With a movie: sparks must win forwards."""
    y = np.where(P[:, 0] >= 0.8, 0, -1)
    c = P[:, 1:].argmax(1) + 1
    y = np.where(P[:, 1:].max(1) >= 0.6, c, y)
    if s is not None:
        y = np.where((y == 1) & (np.load(ev.EV / f"{s}_back.npy")[:, 2] <= 0), 0, y)
    return y


def tree_part(job):
    """Scores of a few movies by forests fitted on the given training movies."""
    name, k, tag, train, targets = job
    X = {s: np.nan_to_num(ev.features(E[s], lb.FULL), posinf=0, neginf=0) for s in {*train, *targets}}
    if name == "a_back":
        X = {s: np.c_[X[s], np.load(ev.EV / f"{s}_back.npy")] for s in X}
    if name == "a_rank":
        X = {s: np.c_[X[s], ranked(X[s])] for s in X}
    Y = {s: ev.train_labels(E[s], "plain") for s in train}
    A, y = np.concatenate([X[s] for s in train]), np.concatenate([Y[s] for s in train])
    ok = y >= 0
    base = forest().fit(A[ok], y[ok])
    out = {}
    for s in targets:
        P = base.predict_proba(X[s])
        if name.startswith("a_self"):
            g = sure(P, s if name == "a_selfarrow" else None)
            u = g >= 0
            m = forest(seed=1).fit(np.concatenate([A[ok]] + [X[s][u]] * OWN), np.concatenate([y[ok]] + [g[u]] * OWN))
            P = m.predict_proba(X[s])
        if name == "a_near":
            w = likeness(X, train, s)
            m = forest(seed=1).fit(A[ok], y[ok], sample_weight=np.concatenate([np.full(len(Y[q]), w[q]) for q in train])[ok])
            P = m.predict_proba(X[s])
        out[f"{tag}_{s}"] = P.astype(np.float32)
    return name, k, out


def parts(k):
    """(T or H, training movies, target movies) of outer fold k: the held-out movies, and 3 inner folds."""
    T, H = cv43.split(k)
    sp = cv43.inner_split(T)
    return [("H", T, H)] + [("T", [s for s in T if sp[s] != j], [s for s in T if sp[s] == j]) for j in range(3)]


# ---------------------------------------------------------------- neural nets

def gauss(A):
    """Feature -> normal score by the training quantiles."""
    from scipy.stats import norm
    q = np.percentile(A, np.linspace(0, 100, 201), axis=0)
    g = norm.ppf(np.clip(np.linspace(0, 1, 201), 0.002, 0.998))
    return lambda X: np.stack([np.interp(X[:, i], q[:, i] + 1e-9 * np.arange(201), g) for i in range(X.shape[1])], 1).astype(np.float32)


def nets_part(job):
    k, tag, train, targets, seed = job
    import torch
    import torch.nn.functional as F
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    X = {s: np.nan_to_num(ev.features(E[s], lb.FULL), posinf=0, neginf=0) for s in {*train, *targets}}
    z = gauss(np.concatenate([X[s] for s in train]))
    X = {s: torch.from_numpy(z(X[s])) for s in X}
    Y = {s: torch.from_numpy(ev.train_labels(E[s], "plain")).long() for s in train}
    d = next(iter(X.values())).shape[1]
    y = torch.cat([Y[s] for s in train])
    ok = y >= 0
    A, y = torch.cat([X[s] for s in train])[ok], y[ok]
    cw = (len(y) / torch.bincount(y, minlength=4).float()) ** 0.5
    cw = cw / cw[0]

    class Net(nn.Module):
        """Trunk with normalisation layers, a class head and a head that fills in hidden features. read: a summary
        of the whole movie sets a scale and a shift of the trunk's second layer."""
        def __init__(self, read=False, h=96):
            super().__init__()
            self.i, self.n1, self.m, self.n2 = nn.Linear(2 * d, h), nn.LayerNorm(h), nn.Linear(h, h), nn.LayerNorm(h)
            self.out, self.fill, self.read = nn.Linear(h, 4), nn.Linear(h, d), read
            if read:
                self.key, self.val = nn.Linear(h, 4), nn.Linear(h, 24)
                self.film = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, 2 * h))
                nn.init.zeros_(self.film[1].weight)
                nn.init.zeros_(self.film[1].bias)

        def forward(self, x, hide=0.0, drop=0.0):
            m = (torch.rand_like(x) >= hide).float() if hide else torch.ones_like(x)
            h = F.dropout(F.gelu(self.n1(self.i(torch.cat([x * m, 1 - m], 1)))), drop, self.training)
            g = self.n2(self.m(h))
            if self.read:  # four learned questions, each answered by a weighted mean over the movie's candidates
                q = torch.softmax(self.key(h), 0).T @ torch.tanh(self.val(h))
                a, b = self.film(q.reshape(1, -1)).chunk(2, 1)
                g = g * (1 + a) + b
            h = F.dropout(F.gelu(g), drop, self.training)
            return self.out(h), self.fill(h), m

    def missing(rec, x, m):
        return (((rec - x) ** 2) * (1 - m)).sum() / (1 - m).sum().clamp(min=1)

    def train_net(joint=False, read=False, epochs=12):
        net = Net(read)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
        n = len(train) if read else len(A) // 256
        ep = 40 if read else epochs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3 if not read else 3e-3, total_steps=n * ep)
        for _ in range(ep):
            o = torch.randperm(len(train) if read else len(A))
            for i in range(n):
                if read:  # one movie per step, a random 60 to 100 % of its candidates
                    s = train[o[i]]
                    u = torch.rand(len(X[s])) < 0.6 + 0.4 * torch.rand(1)
                    x, t = X[s][u], Y[s][u]
                    if (t >= 0).sum() < 5:
                        continue
                    lg, _, _ = net(x, 0.1, 0.3)
                    loss = F.cross_entropy(lg, t, weight=cw, ignore_index=-1, reduction="sum") / 300
                else:
                    x, t = A[o[i * 256:(i + 1) * 256]], y[o[i * 256:(i + 1) * 256]]
                    lg, rec, m = net(x, 0.3 if joint else 0.1, 0.3)
                    loss = F.cross_entropy(lg, t, weight=cw)
                    if joint:
                        loss = loss + 0.5 * missing(rec, x, m)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()
        return net.eval()

    def answer(net, x):
        with torch.no_grad():
            return torch.softmax(net(x)[0], 1).numpy()

    def tune(net, x, how, steps=40):
        """Fine-tune a copy on the new movie alone."""
        m2 = copy.deepcopy(net).train()
        ps = [p for n, p in m2.named_parameters() if (n.startswith(("n1", "n2")) if how == "tent" else not n.startswith("out") if how == "ttt" else True)]
        start = [p.detach().clone() for p in ps]
        opt = torch.optim.Adam(ps, 3e-3 if how == "tent" else 5e-4)
        if how == "self":
            g = torch.from_numpy(sure(answer(net, x))).long()
            if (g >= 0).sum() < 5:
                return net
        for _ in range(steps):
            u = torch.randperm(len(x))[:256]
            if how == "ttt":
                _, rec, m = m2(x[u], 0.3, 0.0)
                loss = missing(rec, x[u], m)
            elif how == "self":
                if (g[u] >= 0).sum() == 0:
                    continue
                loss = F.cross_entropy(m2(x[u] + 0.2 * torch.randn_like(x[u]), 0.2, 0.3)[0], g[u], weight=cw, ignore_index=-1)
            else:
                p = torch.softmax(m2(x[u])[0], 1)
                loss = -(p * torch.log(p + 1e-6)).sum(1).mean()
            loss = loss + 0.5 * sum(((p - q) ** 2).sum() for p, q in zip(ps, start))
            opt.zero_grad()
            loss.backward()
            opt.step()
        return m2.eval()

    plain, joint, read = train_net(), train_net(joint=True), train_net(read=True)
    out = {n: {} for n in (*NETS, "n_joint")}
    for s in targets:
        x = X[s]
        for n, net in (("n_base", plain), ("n_joint", joint), ("n_ttt", tune(joint, x, "ttt")), ("n_self", tune(plain, x, "self")),
                       ("n_tent", tune(plain, x, "tent")), ("n_read", read)):
            out[n][f"{tag}_{s}"] = answer(net, x).astype(np.float32)
    return k, out


def strictness(final=False, name="lb_et"):
    """Added after the first results. Can a movie's strictness be seen without labels, and what would knowing the
    number of its labelled sparks be worth? Held-out scores of lb_et, or of --method."""
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cv43.BY = "prob"
    info = pd.read_csv(lb.OUT / "labels_info.csv", dtype={"fold": str})
    P, cut, fold = {}, {}, {}
    for k in ["final"] if final else range(cv43.K):
        _, RH = cv43.load_fold(name, k)
        c = info[(info.method == name) & (info.fold == str(k))].iloc[0]
        for s in RH:
            P[s], cut[s], fold[s] = RH[s], (c.c1, c.c2, c.c3), k
    ids = sorted(P)
    n = np.array([(E[s]["gcls"] == 1).sum() for s in ids])
    exp = np.array([P[s][:, 1].sum() for s in ids])
    y = np.log((exp + 1) / (n + 1))
    X = {s: np.nan_to_num(ev.features(E[s], lb.FULL), posinf=0, neginf=0) for s in ids}
    A = {"summary of likely events": np.stack([ev.movie_summary(E[s]) for s in ids]), "all": np.stack([looks(X, s) for s in ids])}
    f = np.array([fold[s] for s in ids])
    for nm, Z in ({} if final else A).items():
        for mn, mk in (("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11)))),
                       ("trees", lambda: ExtraTreesRegressor(500, min_samples_leaf=3, random_state=0))):
            q = np.zeros(len(ids))
            for k in range(cv43.K):
                q[f == k] = mk().fit(Z[f != k], y[f != k]).predict(Z[f == k])
            r = spearmanr(q, y)
            print(f"strictness from {nm}, {mn}: rank correlation {r[0]:+.2f} (p {r[1]:.2f}), R2 {1 - ((q - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():+.2f}")

    grid = np.arange(0.02, 0.99, 0.01)
    M = {}
    for s in ids:
        M[s] = np.array([[ev.score_movie(E[s], ev.assign(P[s], [g, *cut[s][1:]]), (1,))[1][q] for q in cv43.KEYS] for g in [cut[s][0], *grid]], float)
    made = {s: M[s][:, 0] - M[s][:, 2] for s in ids}
    print("common cut", round(float(lb.f1(sum(M[s][0] for s in ids))), 3))
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000).astype(float)
    R = np.stack([M[s][0] for s in ids])
    rng = np.random.default_rng(1)
    for err in (1.0, 1.5, 2.0):
        S = []
        for _ in range(1 if err == 1 else 50):
            told = n * np.exp(rng.uniform(-np.log(err), np.log(err), len(n)))
            S.append([M[s][1 + int(np.argmin(np.abs(made[s][1:] - t)))] for s, t in zip(ids, told)])
        S = np.array(S)
        d = np.mean([lb.f1(W @ Q) for Q in S], 0) - lb.f1(W @ R)
        print(f"told the number of sparks, right within a factor {err}: {np.mean([lb.f1(Q.sum(0)) for Q in S]):.3f}, "
              f"difference [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
        if (n == 0).any():
            u = n > 0
            print(f"   only the {u.sum()} movies with a labelled spark: {lb.f1(R[u].sum(0)):.3f} -> {np.mean([lb.f1(Q[u].sum(0)) for Q in S]):.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["back", "trees", "nets", "strictness"])
    p.add_argument("--method", nargs="*", default=list(TREES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    global E
    E = cv43.load_all()
    lb.E = E
    if a.cmd == "strictness":
        return strictness(a.final, a.method[0] if len(a.method) == 1 else "lb_et")
    t0 = time.time()
    folds = ["final"] if a.final else list(range(cv43.K))
    got = {}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        if a.cmd == "back":
            print(len(pool.map(back_one, list(E), chunksize=1)), "movies")
        elif a.cmd == "trees":
            jobs = [(n, k, tag, tr, te[i::3]) for n in a.method for k in folds for tag, tr, te in parts(k) for i in range(3)]
            need = len(jobs) // (len(a.method) * len(folds))
            for n, k, out in pool.imap_unordered(tree_part, jobs):
                g = got.setdefault((n, k), [0, {}])
                g[0] += 1
                g[1].update(out)
                if g[0] == need:
                    lb.save(n, k, g[1])
                    print(n, k, f"{time.time() - t0:.0f} s", flush=True)
        else:
            for k, out in pool.imap_unordered(nets_part, [(k, *q, a.seed) for k in folds for q in parts(k)]):
                g = got.setdefault(k, [0, {n: {} for n in out}])
                g[0] += 1
                for n in out:
                    g[1][n].update(out[n])
                if g[0] == 4:
                    for n in out:
                        lb.save(n + (f"@{a.seed}" if a.seed else ""), k, g[1][n])
                    print("nets", k, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())

"""One CNN trunk with several heads, and a net that sees the header metadata (round 9, 2026-12-21).

After Zhou et al. 2021 (domain adaptive ensemble learning): one shared trunk (the SpotClassifier body,
~72k parameters) and one linear head per training domain. Each head is trained on its own domain
(expert loss), and for every candidate the MEAN of the other domains' heads is also trained on that
candidate's label (non-expert loss), so each domain in turn plays the unseen one. At test time the
heads are averaged. Domains are sunspot regions and quiet days (`heads`), or just quiet vs sunspot
(`heads2`). `umeta` is the single net with mu (distance from disc centre) and the V pixel size fed to
its head: a cheap form of conditioning on the header. `U` (the single net) is re-used from
expert_nets.py when the same fold and seed exist there, so the comparison is paired.

Folds hold out whole regions (expert_nets.FOLDS, or --folds-json for the enlarged set). --nets picks which
nets to train. --inner (round 10) trains the single net for NESTED scores: for every outer fold, the other
folds are split into pairs and each pair is scored by a net trained on the rest, so a training candidate's
score never comes from a net that saw the outer fold (round9.py cnnr --nested assembles them).

    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --jobs 4 [--seed-list 0]
    python beyond_afm/solar_bright_points/trunk_heads.py summary
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_nets as EN  # noqa: E402
import experts as EX  # noqa: E402
import magnetic_rescore as MR  # noqa: E402
import round9 as R9  # noqa: E402

OUT = EX.OUT / "r9" / "nets"


def make_net(k, n_meta=0, width=16):
    import torch
    from torch import nn
    from cascade import SpotClassifier

    class Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = SpotClassifier(3, width).body
            self.head = nn.Linear(8 * width + n_meta, k)

        def forward(self, x, m=None):
            z = self.body(x)
            f = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
            return self.head(f if m is None else torch.cat([f, m], 1))

    return Heads()


def fit_heads(x, y, w, dom, k, seed, meta=None, epochs=10, lam=1.0):
    import torch
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = make_net(k, 0 if meta is None else meta.shape[1])
    x, y = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    w, dom = torch.from_numpy(w.astype(np.float32)), torch.from_numpy(dom.astype(np.int64))
    m = None if meta is None else torch.from_numpy(meta.astype(np.float32))
    pos = float((w * y).sum() / w.sum())
    cw = torch.where(y > 0, torch.tensor((1 - pos) / pos), torch.tensor(1.0)) * w
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    batch = 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(x) // batch))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            L = net(MR._augment(x[idx], g, False), None if m is None else m[idx])
            yb, wb, db = y[idx], cw[idx], dom[idx]
            own = L.gather(1, db[:, None])[:, 0]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(own, yb, reduction="none") * wb).sum() / wb.sum()
            if k > 1:  # the other domains' heads, averaged, must also get this candidate right
                P = torch.sigmoid(L)
                p_other = ((P.sum(1) - P.gather(1, db[:, None])[:, 0]) / (k - 1)).clamp(1e-5, 1 - 1e-5)
                bce = -(yb * torch.log(p_other) + (1 - yb) * torch.log(1 - p_other))
                loss = loss + lam * (bce * wb).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def score_heads(net, C, meta=None, batch=4096):
    """Per-head probabilities (n, k), averaged over the four flips, as cascade.score does."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(C), batch):
            xb = torch.from_numpy(C[i:i + batch].astype(np.float32))
            mb = None if meta is None else torch.from_numpy(meta[i:i + batch].astype(np.float32))
            z = sum(net(v, mb) for v in (xb, xb.flip(-1), xb.flip(-2), xb.flip(-1).flip(-2))) / 4
            out.append(torch.sigmoid(z).numpy())
    return np.concatenate(out)


def run_fold(args):
    import torch
    k, held, seed, tag, nets = args[:5]
    score_days = args[5] if len(args) > 5 else None  # inner jobs: score only the inner pair, not the outer fold
    exclude = args[6] if len(args) > 6 else ()  # hour-name prefixes left out of training and scoring
    torch.set_num_threads(1)
    meta = json.loads(R9.META.read_text())
    TR, CTR, TE, CTE = [], [], [], []
    for nm in EN.sets_all():
        if any(nm.startswith(p) for p in exclude):
            continue
        F, C = EN.load_set(nm)
        F["mu"], F["vpix"] = meta[nm]["mu"], meta[nm]["vpix"]
        if F.day.iloc[0] in held:
            if score_days is None or F.day.iloc[0] in score_days:
                TE.append(F)
                CTE.append(C)
        else:
            r = EN.train_rows(F)
            TR.append(F[r])
            CTR.append(C[r].astype(np.float32))
    Tr, D = pd.concat(TR, ignore_index=True), pd.concat(TE, ignore_index=True)
    Ctr, Cte = np.concatenate(CTR), np.concatenate(CTE)
    del CTR, CTE
    w, y = EX.day_weights(Tr.day.values), Tr.y.values
    S = {}
    prev = EN.OUT / f"scores_fold{k}_seed{seed}.pkl"
    if tag == "r9cur" and prev.exists() and sorted(EN.FOLDS[k]) == sorted(held):  # same data as round 8: re-use its single net
        P = pd.read_pickle(prev)
        assert (P["index"] == D[["set", "frame"]].values).all()
        S["U"] = P["S"]["U"]
    elif "U" in nets:
        S["U"] = EN.score16(EN.fit_net(Ctr, y, w, seed), Cte)
    groups = sorted(Tr.day.map(R9.group).unique())
    H = None
    if "heads" in nets:
        dom = Tr.day.map(R9.group).map({gname: i for i, gname in enumerate(groups)}).values
        H = score_heads(fit_heads(Ctr, y, w, dom, len(groups), seed), Cte)
        S["heads"] = H.mean(1)
    if "heads2" in nets:
        kind = (Tr.sun == "active").values.astype(int)
        H2 = score_heads(fit_heads(Ctr, y, w, kind, 2, seed), Cte)
        S["heads2"] = H2.mean(1)
        S["heads2_right"] = np.where((D.sun == "active").values, H2[:, 1], H2[:, 0])
    if "umeta" not in nets:
        return _finish(k, seed, tag, D, S, H, groups)
    mu_sd = np.array([[Tr.mu.mean(), Tr.vpix.mean()], [Tr.mu.std() + 1e-6, Tr.vpix.std() + 1e-6]])
    mtr = (Tr[["mu", "vpix"]].values - mu_sd[0]) / mu_sd[1]
    mte = (D[["mu", "vpix"]].values - mu_sd[0]) / mu_sd[1]
    S["umeta"] = score_heads(fit_heads(Ctr, y, w, np.zeros(len(y)), 1, seed, meta=mtr), Cte, mte)[:, 0]
    return _finish(k, seed, tag, D, S, H, groups)


def _finish(k, seed, tag, D, S, H, groups):
    rows = []
    for st, s in S.items():
        for nm in D.set.unique():
            j = (D.set == nm).values
            rows.append(dict(fold=k, seed=seed, day=D.day.values[j][0], set=nm, sun=D.sun.values[j][0], strategy=st,
                             **EX.metrics(D[j], s[j])))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(dict(S=S, index=D[["set", "frame"]].values, heads=H, groups=groups), OUT / f"{tag}_fold{k}_seed{seed}.pkl")
    print(f"fold {k} seed {seed}: " + "; ".join(f"{nm} " + " ".join(f"{x['strategy']} {x['p30']:.2f}" for x in rows if x["set"] == nm)
                                                for nm in D.set.unique()), flush=True)
    return rows


def summarise(R):
    d = R.groupby(["strategy", "day", "sun"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    w = d.pivot_table(index="day", columns="strategy", values="p30")
    rng = np.random.default_rng(0)
    rows = {}
    for st in w.columns:
        x = d[d.strategy == st]
        diff = (w[st] - w["U"]).values
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        rows[st] = dict(p30_quiet=x[x.sun == "quiet"].p30.mean(), p30_active=x[x.sun == "active"].p30.mean(), p30=x.p30.mean(),
                        p150=x.p150.mean(), auc=x.auc.mean(), diff=diff.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\np30 per day\n" + w.round(3).to_string())


def inner_jobs(folds, seed, tag):
    """For each outer fold: the other folds in pairs; each job holds out the outer fold AND one pair."""
    jobs = []
    for o in range(len(folds)):
        rest = [i for i in range(len(folds)) if i != o]
        for j in range(0, len(rest), 2):
            pair = rest[j:j + 2]
            inner = sum((folds[i] for i in pair), [])
            if not (OUT / f"{tag}_in{o}_fold{j // 2}_seed{seed}.pkl").exists():  # resume
                jobs.append((j // 2, folds[o] + inner, seed, f"{tag}_in{o}", ("U",), inner))
    return jobs


def run_full(args):
    """Round 11: ONE single net trained on every hour (minus --exclude prefixes), weights kept, then every hour
    scored with it. For deployment: the trees train on the out-of-fold scores; a new hour gets this net's score."""
    import torch
    seed, exclude, tag = args
    torch.set_num_threads(1)
    TR, CTR, used = [], [], []
    for nm in EN.sets_all():
        if any(nm.startswith(p) for p in exclude):
            continue
        F, C = EN.load_set(nm)
        r = EN.train_rows(F)
        TR.append(F[r])
        CTR.append(C[r].astype(np.float32))
        used.append(nm)
    Tr, Ctr = pd.concat(TR, ignore_index=True), np.concatenate(CTR)
    del CTR
    net = EN.fit_net(Ctr, Tr.y.values, EX.day_weights(Tr.day.values), seed)
    del Ctr
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), hours=used, seed=seed, width=16), OUT / f"full_{tag}_seed{seed}.pt")
    for nm in EN.sets_all():
        F, C = EN.load_set(nm)
        np.save(EX.OUT / "r9" / f"{tag}_s{seed}_{nm}.npy", EN.score16(net, C).astype(np.float32))
    print(f"full net seed {seed}: trained on {len(used)} hours, scored {len(EN.sets_all())}", flush=True)
    return seed


def load_full(tag, seed):
    """The saved all-hours net, ready for EN.score16."""
    import torch
    from cascade import SpotClassifier
    d = torch.load(OUT / f"full_{tag}_seed{seed}.pt")
    net = SpotClassifier(3, d["width"])
    net.load_state_dict(d["state"])
    return net.eval()


def score_full(tag, seeds):
    """Score every hour that has no score yet with the saved all-hours nets (new hours after training)."""
    for seed in seeds:
        net, n = load_full(tag, seed), 0
        for nm in EN.sets_all():
            f = EX.OUT / "r9" / f"{tag}_s{seed}_{nm}.npy"
            if not f.exists():
                np.save(f, EN.score16(net, EN.load_set(nm)[1]).astype(np.float32))
                n += 1
        print(f"full net {tag} seed {seed}: scored {n} new hours", flush=True)


def cmd_run(a):
    if a.full and a.score_only:
        return score_full(a.tag, a.seed_list)
    if a.full:
        from multiprocessing import get_context
        with get_context("spawn").Pool(len(a.seed_list)) as p:
            p.map(run_full, [(s, tuple(a.exclude), a.tag) for s in a.seed_list])
        return
    folds = json.loads(Path(a.folds_json).read_text()) if a.folds_json else EN.FOLDS
    if a.inner:
        jobs = sum((inner_jobs(folds, s, a.tag) for s in a.seed_list), [])
    else:
        jobs = [(k, folds[k], s, a.tag, tuple(a.nets)) for s in a.seed_list for k in (a.folds or range(len(folds)))]
    jobs = [tuple(j[:5]) + ((j[5] if len(j) > 5 else None), tuple(a.exclude)) for j in jobs]
    if a.jobs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.jobs) as p:
            rows = sum(p.map(run_fold, jobs), [])
    else:
        rows = sum(map(run_fold, jobs), [])
    R = pd.DataFrame(rows)
    f = OUT / f"lofo_{a.tag}.csv"
    if f.exists():
        old = pd.read_csv(f)
        old = old[~old.set_index(["fold", "seed"]).index.isin(R.set_index(["fold", "seed"]).index)]
        R = pd.concat([old, R], ignore_index=True)
    R.to_csv(f, index=False)
    summarise(R)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summary"])
    p.add_argument("--folds", type=int, nargs="*")
    p.add_argument("--folds-json")
    p.add_argument("--seed-list", type=int, nargs="*", default=[0])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="r9")
    p.add_argument("--nets", nargs="*", default=["U", "heads", "heads2", "umeta"])
    p.add_argument("--inner", action="store_true")
    p.add_argument("--full", action="store_true", help="one net on every hour, weights saved (round 11)")
    p.add_argument("--exclude", nargs="*", default=["r10_", "sp_"],
                   help="hour-name prefixes kept out of every net (round-10 hours and SP limb hours are test hours)")
    p.add_argument("--score-only", action="store_true", help="with --full: only score hours not yet scored")
    a = p.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        summarise(pd.read_csv(OUT / f"lofo_{a.tag}.csv"))


if __name__ == "__main__":
    sys.exit(main())

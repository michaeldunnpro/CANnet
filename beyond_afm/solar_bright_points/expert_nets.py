"""Quiet-Sun and sunspot CNN experts, a learned mixture of experts, and choosers (round 8, 2026-12-21).

The same small CNN as before (cascade.SpotClassifier, width 16, ~72k parameters, 3 G-band frames t-1, t,
t+1 as channels) is trained as

  U        one undifferentiated net on all training days
  Q, A     a quiet-Sun expert (quiet days only) and a sunspot expert (active-region days only)
  avg      the plain mean of Q and A (no chooser at all)
  oracle   the expert of the held-out day's true kind (an upper bound for any chooser)
  pick     a frame-level gate (logistic regression on per-frame summaries of the candidates, trained on
           the quiet / active tag of the training frames) picks one expert for the whole hour
  soft     the same gate's P(active) weights the two experts frame by frame
  moe      a mixture of experts trained end to end (Jacobs et al. 1991): both experts start from Q and A
           and a linear gate on the frame summaries and the candidate's neighbourhood features starts at
           zero; all three are then trained together on the mixture likelihood
           -log[g p_A + (1 - g) p_Q] (for y = 1), so the gate learns which expert is RIGHT for a frame,
           not which tag a human gave it
  moe_hard the MoE's experts, choosing the one its gate prefers (g > 0.5)

Held-out days are grouped by solar region (leave one region out), so a sunspot region seen on several
days is never in both training and test: four folds, each holding out one or more active-region days
and one quiet day. Every training day weighs the same in the loss. Scores are written for every
candidate of the held-out hours (top 1,000 LoG per frame), and label precision at 30 / 75 / 150 per
frame plus AUC are computed as in experts.py.

    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/expert_nets.py run --jobs 4
    python beyond_afm/solar_bright_points/expert_nets.py summary
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experts as EX  # noqa: E402
import decide_more as DM  # noqa: E402  (puts reject/ on sys.path)
import magnetic_rescore as MR  # noqa: E402

OUT = EX.OUT / "nets"
FOLDS = [["2007-02-27", "2007-03-01", "2007-03-02", "2007-01-01"],  # NOAA 10944 + one quiet day
         ["2006-11-10", "2006-11-16", "2007-01-04"],  # NOAA 10923 + one quiet day
         ["2007-02-01", "2007-01-02"],
         ["2007-02-24", "2007-09-10"]]
TRAIN_TOP, TRAIN_FRAMES = 200, 12  # per training hour: the 200 strongest candidates of at most 12 frames
GATE_IN = EX.GATE + EX.CTX


def sets_all():
    return [nm for nm in EX.HOURS if (DM.OUT / f"{nm}.pkl").exists() and (MR.OUT / f"{nm}.npz").exists()]


def load_set(nm):
    """experts.load's candidate table plus the matching crops (same top-1,000 cut, same order)."""
    import os
    f = OUT / "cache" / f"{nm}.pkl"
    if f.exists():
        F = pd.read_pickle(f)
    else:
        F = EX.load(nm)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        F.to_pickle(tmp)
        os.replace(tmp, f)
    z = np.load(MR.OUT / f"{nm}.npz")
    pts, fr = z["pts"], z["frame"]
    keep = np.zeros(len(fr), bool)
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        keep[i[np.argsort(-pts[i, 2])[:EX.TOP]]] = True
    C = z["crops"][keep]
    assert len(C) == len(F)
    return F, C


def train_rows(F):
    """Rows used for training: labelled, top TRAIN_TOP per frame, at most TRAIN_FRAMES evenly spaced frames."""
    keep = np.zeros(len(F), bool)
    for nm, g in F.groupby("set").indices.items():
        frs = np.unique(F.frame.values[g])
        frs = frs[np.unique(np.linspace(0, len(frs) - 1, min(TRAIN_FRAMES, len(frs))).round().astype(int))]
        for t in frs:
            i = g[F.frame.values[g] == t]
            keep[i[np.argsort(-F.log_score.values[i])[:TRAIN_TOP]]] = True
    return keep & (F.y.values >= 0)


def fit_net(x, y, w, seed, epochs=10, init=None):
    import torch
    from torch import nn
    from cascade import SpotClassifier
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = SpotClassifier(x.shape[1], 16)
    if init is not None:
        net.load_state_dict(init.state_dict())
    x, y, w = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(w.astype(np.float32))
    pos = float((w * y).sum() / w.sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos), reduction="none")
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    batch = 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(x) // batch))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            loss = (lossf(net(MR._augment(x[idx], g, False)), y[idx]) * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def fit_moe(x, gx, y, w, q, a, seed, epochs=5):
    """End-to-end mixture of two experts (initialised from Q and A) with a linear gate on gx."""
    import copy
    import torch
    from torch import nn
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    eq, ea = copy.deepcopy(q).train(), copy.deepcopy(a).train()
    gate = nn.Linear(gx.shape[1], 1)
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    x, gx = torch.from_numpy(x), torch.from_numpy(gx.astype(np.float32))
    y, w = torch.from_numpy(y.astype(np.float32)), torch.from_numpy(w.astype(np.float32))
    pos = float((w * y).sum() / w.sum())
    cw = torch.where(y > 0, torch.tensor((1 - pos) / pos), torch.tensor(1.0)) * w  # same class balance as BCE
    params = [{"params": list(eq.parameters()) + list(ea.parameters()), "lr": 1e-3},
              {"params": gate.parameters(), "lr": 1e-2}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    batch = 256
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            xb = MR._augment(x[idx], g, False)
            gt = torch.sigmoid(gate(gx[idx])[:, 0])
            pa, pq = torch.sigmoid(ea(xb)), torch.sigmoid(eq(xb))
            p = (gt * pa + (1 - gt) * pq).clamp(1e-5, 1 - 1e-5)
            yb = y[idx]
            loss = -((yb * torch.log(p) + (1 - yb) * torch.log(1 - p)) * cw[idx]).sum() / cw[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return eq.eval(), ea.eval(), gate.eval()


def score16(net, C, batch=4096):
    from cascade import score
    return np.concatenate([score(net, C[i:i + batch].astype(np.float32)) for i in range(0, len(C), batch)]) if len(C) else np.zeros(0)


def run_fold(args):
    import torch
    k, held, seed = args
    torch.set_num_threads(1)
    TR, CTR, TE, CTE = [], [], [], []
    for nm in sets_all():  # set by set, so only the rows in use stay in memory
        F, C = load_set(nm)
        if F.day.iloc[0] in held:
            TE.append(F)
            CTE.append(C)
        else:
            r = train_rows(F)
            TR.append(F[r])
            CTR.append(C[r].astype(np.float32))
    Tr, D = pd.concat(TR, ignore_index=True), pd.concat(TE, ignore_index=True)
    Ctr, Cte = np.concatenate(CTR), np.concatenate(CTE)
    del CTR, CTE
    r = np.ones(len(Tr), bool)
    w = EX.day_weights(Tr.day.values)
    y = Tr.y.values
    nets = {"U": fit_net(Ctr[r], y, w, seed)}
    for s, nm in (("quiet", "Q"), ("active", "A")):
        j = r & (Tr.sun == s).values
        nets[nm] = fit_net(Ctr[j], Tr.y.values[j], EX.day_weights(Tr.day.values[j]), seed)
    mu, sd = Tr.loc[r, GATE_IN].mean(), Tr.loc[r, GATE_IN].std() + 1e-6
    eq, ea, gate = fit_moe(Ctr[r], ((Tr.loc[r, GATE_IN] - mu) / sd).fillna(0).values, y, w, nets["Q"], nets["A"], seed)
    S = {nm: score16(n, Cte) for nm, n in nets.items()}
    S["avg"] = (S["Q"] + S["A"]) / 2
    S["oracle"] = np.where((D.sun == "active").values, S["A"], S["Q"])
    gm = EX.gate_fit(EX.frame_table(Tr), EX.GATE)
    gp = EX.frame_pred(gm, D)
    hour_p = D.assign(g=gp).groupby("set").g.transform("mean").values
    S["pick"] = np.where(hour_p > 0.5, S["A"], S["Q"])
    S["soft"] = gp * S["A"] + (1 - gp) * S["Q"]
    with torch.no_grad():
        gt = torch.sigmoid(gate(torch.from_numpy(((D[GATE_IN] - mu) / sd).fillna(0).values.astype(np.float32)))[:, 0]).numpy()
    mq, ma = score16(eq, Cte), score16(ea, Cte)
    S["moe"] = gt * ma + (1 - gt) * mq
    S["moe_hard"] = np.where(gt > 0.5, ma, mq)
    rows = []
    for st, s in S.items():
        for nm in D.set.unique():
            j = (D.set == nm).values
            rows.append(dict(fold=k, seed=seed, day=D.day.values[j][0], set=nm, sun=D.sun.values[j][0], strategy=st,
                             gate_tag=float(gp[j].mean()), gate_moe=float(gt[j].mean()), **EX.metrics(D[j], s[j])))
    pd.to_pickle(dict(S=S, index=D[["set", "frame"]].values, gate_moe=gt, gate_tag=gp,
                      gate_w=gate.weight.detach().numpy()[0], gate_cols=GATE_IN),
                 OUT / f"scores_fold{k}_seed{seed}.pkl")
    print(f"fold {k} seed {seed} ({', '.join(held)}): " + "; ".join(
        f"{nm} " + " ".join(f"{x['strategy']} {x['p30']:.2f}" for x in rows if x["set"] == nm) for nm in D.set.unique()), flush=True)
    return rows


def summarise(R):
    d = R.groupby(["strategy", "day", "sun"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    for sun in ("quiet", "active", None):
        x = d if sun is None else d[d.sun == sun]
        t = x.groupby("strategy")[["p30", "p75", "p150", "auc"]].mean()
        print(f"\n{'all' if sun is None else sun} days (n = {x.day.nunique()}): mean label precision and AUC\n" + t.round(3).to_string())
    print("\ntop-30 label precision per held-out day\n" + d.pivot_table(index=["day", "sun"], columns="strategy", values="p30").round(3).to_string())
    g = R[R.strategy == "moe"].groupby(["day", "sun"])[["gate_tag", "gate_moe"]].mean()
    print("\nmean gate per day: P(active) from the tag gate, and the learned MoE gate's weight on the sunspot expert\n" + g.round(2).to_string())


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(k, FOLDS[k], s) for s in (a.seed_list or range(a.seeds)) for k in (a.folds or range(len(FOLDS)))]
    if a.jobs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.jobs) as p:
            rows = sum(p.map(run_fold, jobs), [])
    else:
        rows = sum(map(run_fold, jobs), [])
    R = pd.DataFrame(rows)
    f = OUT / "lofo_nets.csv"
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
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--seed-list", type=int, nargs="*")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        summarise(pd.read_csv(OUT / "lofo_nets.csv"))


if __name__ == "__main__":
    sys.exit(main())

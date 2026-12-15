"""AdamW (Loshchilov & Hutter 2019), a warm-up + cosine learning-rate schedule,
and global gradient-norm clipping."""
from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4):
        """params: list of (name, layer, key) from UNet.parameters()."""
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.t = 0
        self.m = {n: np.zeros_like(l.params[k]) for n, l, k in self.params}
        self.v = {n: np.zeros_like(l.params[k]) for n, l, k in self.params}

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for n, l, k in self.params:
            g = l.grads[k].astype(np.float32, copy=False)
            m, v = self.m[n], self.v[n]
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p = l.params[k]
            # Decoupled weight decay, only on conv weights (not norms or biases).
            if self.wd and k == "W":
                p *= 1 - lr * self.wd
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def state(self):
        return dict(t=self.t, m=self.m, v=self.v)


def clip_grad_norm(params, max_norm):
    """Scale all gradients so their global L2 norm is at most max_norm."""
    total = np.sqrt(sum(float((l.grads[k].astype(np.float64) ** 2).sum()) for _, l, k in params))
    if max_norm and total > max_norm:
        s = max_norm / (total + 1e-12)
        for _, l, k in params:
            l.grads[k] = l.grads[k] * s
    return total


def lr_at(step, total, base_lr, warmup):
    """Linear warm-up for `warmup` steps, then cosine decay to 1 % of base_lr."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1.0, t))))

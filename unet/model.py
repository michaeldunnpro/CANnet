"""A small 2D U-Net in numpy (Ronneberger et al. 2015, with nnU-Net-style blocks).

    input (1 x H x W)
      enc0: [conv3x3-GN-LReLU] x2, base ch ─────────────────── skip0 ─┐
      pool                                                              │
      enc1: ... 2*base ch ─────────────────────────────── skip1 ─┐      │
      ...                                                         │      │
      bottleneck: 2^depth * base ch                               │      │
      up (2x2 transposed conv) + concat skip + [conv-GN-LReLU] x2 ┘ ... ┘
      head: 1x1 conv -> 1 logit per pixel (spot vs background)

H and W must be divisible by 2**depth.
"""
from __future__ import annotations

import json

import numpy as np

from layers import Conv2d, ConvTranspose2x2, MaxPool2, conv_block


class UNet:
    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0):
        self.config = dict(in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, groups=groups, seed=seed)
        rng = np.random.default_rng(seed)
        ch = [base * 2 ** d for d in range(depth + 1)]
        self.enc, self.pool, self.up, self.dec = [], [], [], []
        c = in_ch
        for d in range(depth):
            self.enc.append(conv_block(c, ch[d], groups, rng))
            self.pool.append(MaxPool2())
            c = ch[d]
        self.bottleneck = conv_block(c, ch[depth], groups, rng)
        for d in range(depth):
            self.up.append(ConvTranspose2x2(ch[d + 1], ch[d], rng))
            self.dec.append(conv_block(2 * ch[d], ch[d], groups, rng))
        self.head = Conv2d(ch[0], out_ch, 1, rng, bias=True)

    # ------------------------------------------------------------------
    def forward(self, x, train=True):
        depth = self.config["depth"]
        if x.shape[2] % 2 ** depth or x.shape[3] % 2 ** depth:
            raise ValueError(f"image size {x.shape[2:]} must be divisible by {2 ** depth}")
        self._skip_ch = []
        skips = []
        for d in range(depth):
            x = self.enc[d].forward(x, train)
            skips.append(x)
            x = self.pool[d].forward(x, train)
        x = self.bottleneck.forward(x, train)
        for d in reversed(range(depth)):
            x = self.up[d].forward(x, train)
            self._skip_ch.append(x.shape[1])
            x = np.concatenate([x, skips[d]], axis=1)
            x = self.dec[d].forward(x, train)
        return self.head.forward(x, train)

    def backward(self, dlogits):
        depth = self.config["depth"]
        dx = self.head.backward(dlogits)
        dskips = [None] * depth
        for i, d in enumerate(range(depth)):
            dx = self.dec[d].backward(dx)
            c_up = self._skip_ch[depth - 1 - i]
            dskips[d] = dx[:, c_up:]
            dx = self.up[d].backward(dx[:, :c_up])
        dx = self.bottleneck.backward(dx)
        for d in reversed(range(depth)):
            dx = self.pool[d].backward(dx) + dskips[d]
            dx = self.enc[d].backward(dx)
        return dx

    def predict_proba(self, x, batch=4):
        """Sigmoid probabilities for an (N, 1, H, W) array, in eval mode."""
        out = []
        for i in range(0, len(x), batch):
            z = self.forward(x[i:i + batch].astype(np.float32), train=False)
            out.append(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))
        return np.concatenate(out)

    # ------------------------------------------------------------------
    def layers(self):
        """(name, layer) for every layer that has parameters."""
        groups = [("enc", self.enc), ("up", self.up), ("dec", self.dec)]
        for gname, blocks in groups:
            for i, blk in enumerate(blocks):
                if hasattr(blk, "layers"):
                    for j, l in enumerate(blk.layers):
                        if l.params:
                            yield f"{gname}{i}.{j}", l
                else:
                    yield f"{gname}{i}", blk
        for j, l in enumerate(self.bottleneck.layers):
            if l.params:
                yield f"bottleneck.{j}", l
        yield "head", self.head

    def parameters(self):
        """(name, layer, key) for every parameter array."""
        for name, l in self.layers():
            for k in l.params:
                yield f"{name}.{k}", l, k

    def n_params(self):
        return sum(l.params[k].size for _, l, k in self.parameters())

    def save(self, path, **extra):
        arrays = {name: l.params[k] for name, l, k in self.parameters()}
        meta = dict(config=self.config, **extra)
        np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        meta = json.loads(str(d["__meta__"]))
        net = cls(**meta["config"])
        for name, l, k in net.parameters():
            l.params[k] = d[name].astype(np.float32)
        return net, meta

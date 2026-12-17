"""PyTorch U-Net (nnU-Net-style blocks, GroupNorm, LeakyReLU). load_numpy_weights
reads the .npz format of the earlier numpy model, kept for old weight files."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """(3x3 conv -> GroupNorm -> LeakyReLU 0.01) x 2, the nnU-Net building block."""

    def __init__(self, c_in, c_out, groups):
        g = min(groups, c_out)
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(g, c_out), nn.LeakyReLU(0.01),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(g, c_out), nn.LeakyReLU(0.01),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0):
        super().__init__()
        self.config = dict(in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, groups=groups, seed=seed)
        ch = [base * 2 ** d for d in range(depth + 1)]
        self.enc = nn.ModuleList()
        c = in_ch
        for d in range(depth):
            self.enc.append(ConvBlock(c, ch[d], groups))
            c = ch[d]
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c, ch[depth], groups)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[d + 1], ch[d], 2, stride=2) for d in range(depth)])
        self.dec = nn.ModuleList([ConvBlock(2 * ch[d], ch[d], groups) for d in range(depth)])
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        self._init(seed)

    def _init(self, seed):
        g = torch.Generator().manual_seed(seed)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                fan_in = m.weight[0].numel() if isinstance(m, nn.Conv2d) else m.weight.shape[0]
                with torch.no_grad():
                    m.weight.normal_(0, (2.0 / fan_in) ** 0.5, generator=g)
                    if m.bias is not None:
                        m.bias.zero_()

    def forward(self, x):
        depth = self.config["depth"]
        if x.shape[-2] % 2 ** depth or x.shape[-1] % 2 ** depth:
            raise ValueError(f"image size {tuple(x.shape[-2:])} must be divisible by {2 ** depth}")
        skips = []
        for d in range(depth):
            x = self.enc[d](x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for d in reversed(range(depth)):
            x = self.up[d](x)
            x = self.dec[d](torch.cat([x, skips[d]], 1))
        return self.head(x)

    # ------------------------------------------------------------------
    def save(self, path, **meta):
        torch.save(dict(config=self.config, state_dict=self.state_dict(), meta=meta), path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        net = cls(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        return net, ck.get("meta", {})


def _numpy_name_map(depth):
    """numpy parameter name -> torch state_dict key."""
    m = {}
    blocks = [(f"enc{i}", f"enc.{i}") for i in range(depth)] + \
             [(f"dec{i}", f"dec.{i}") for i in range(depth)] + [("bottleneck", "bottleneck")]
    for npn, tn in blocks:
        m[f"{npn}.0.W"] = f"{tn}.0.weight"
        m[f"{npn}.1.gamma"] = f"{tn}.1.weight"
        m[f"{npn}.1.beta"] = f"{tn}.1.bias"
        m[f"{npn}.3.W"] = f"{tn}.3.weight"
        m[f"{npn}.4.gamma"] = f"{tn}.4.weight"
        m[f"{npn}.4.beta"] = f"{tn}.4.bias"
    for i in range(depth):
        m[f"up{i}.W"] = f"up.{i}.weight"
        m[f"up{i}.b"] = f"up.{i}.bias"
    m["head.W"] = "head.weight"
    m["head.b"] = "head.bias"
    return m


def load_numpy_weights(npz_path):
    """Build a torch UNet from a numpy-format .npz weight file (earlier numpy model)."""
    d = np.load(npz_path)
    meta = json.loads(str(d["__meta__"]))
    net = UNet(**meta["config"])
    sd = net.state_dict()
    names = _numpy_name_map(meta["config"]["depth"])
    for npn, tn in names.items():
        sd[tn] = torch.from_numpy(d[npn].astype(np.float32)).reshape(sd[tn].shape)
    net.load_state_dict(sd)
    return net, meta


# ----------------------------------------------------------------------
# build / save / load (checkpoints store config incl. "arch" and meta)
# ----------------------------------------------------------------------
ARCHS = {"unet": UNet}


def build(arch="unet", **kw):
    net = ARCHS[arch](**kw)
    net.config.setdefault("arch", arch)
    return net


def save_model(net, path, **meta):
    torch.save(dict(config=net.config, state_dict=net.state_dict(), meta=meta), path)


def load_model(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(ck["config"])
    arch = cfg.pop("arch", "unet")
    if arch not in ARCHS:
        raise ValueError(f"{path} uses architecture {arch!r}; only the plain U-Net is kept in this repository")
    net = ARCHS[arch](**cfg)
    net.config["arch"] = arch
    net.load_state_dict(ck["state_dict"])
    return net, ck.get("meta", {})

"""Configurable compact U-Net for the neighbouring-bias spot model.

The baseline (unet/model.py) is an nnU-Net-style U-Net: two 3x3 conv + GroupNorm
+ LeakyReLU per level, channels doubling with depth (16-32-64-128-256), transposed
convolutions up and concatenated skips. Every knob below can reproduce it, so the
comparison changes one thing at a time:

  widths      channels per level, e.g. "16,32,64,128,256" (baseline) or "16,16,16,16,16"
              (constant width, as in Half-UNet; Lu et al. 2022)
  conv        "dense"  plain 3x3 convolution
              "ds"     depthwise 3x3 + pointwise 1x1 (MobileNet; SD-UNet, Gadosey et al. 2020)
              "ghost"  half the outputs from a 3x3 conv, half from a cheap depthwise 3x3 on
                       those (GhostNet, Han et al. 2020; used in Half-UNet)
  n_conv      convolutions per block (baseline 2)
  norm        "group", "batch" or "none"
  decoder     "concat" upsample, concatenate the skip, block (baseline)
              "add"    upsample, add the skip, block (half the decoder input channels)
              "half"   no decoder blocks: every encoder level is upsampled bilinearly to full
                       resolution and summed, then one block (Half-UNet's full-scale fusion)
  up          "transpose" 2x2 transposed conv (baseline) or "bilinear" (+ 1x1 conv when the
              channel count changes)

The first convolution of the network is always dense (the input has only a few
channels, where a depthwise layer would be nearly useless), as in SD-UNet.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def make_norm(kind, c, groups=8):
    if kind == "group":
        return nn.GroupNorm(min(groups, c), c)
    if kind == "batch":
        return nn.BatchNorm2d(c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


class ConvNormAct(nn.Sequential):
    def __init__(self, c_in, c_out, conv="dense", norm="group", groups=8):
        bias = norm == "none"
        if conv == "dense":
            layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=bias)]
        elif conv == "ds":
            layers = [nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
                      nn.Conv2d(c_in, c_out, 1, bias=bias)]
        else:
            raise ValueError(conv)
        super().__init__(*layers, make_norm(norm, c_out, groups), nn.LeakyReLU(0.01))


class Ghost(nn.Module):
    """GhostNet module, ratio 2: a primary 3x3 conv makes half the maps, a depthwise
    3x3 on those makes the other half (Han et al. 2020)."""

    def __init__(self, c_in, c_out, norm="group", groups=8):
        super().__init__()
        c1 = (c_out + 1) // 2
        c2 = c_out - c1
        bias = norm == "none"
        self.primary = nn.Sequential(nn.Conv2d(c_in, c1, 3, padding=1, bias=bias),
                                     make_norm(norm, c1, groups), nn.LeakyReLU(0.01))
        self.cheap = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1, groups=c2 if c1 == c2 else 1, bias=bias),
                                   make_norm(norm, c2, groups), nn.LeakyReLU(0.01))

    def forward(self, x):
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], 1)


def block(c_in, c_out, conv, n_conv, norm, groups, first=False):
    layers = []
    for i in range(n_conv):
        ci = c_in if i == 0 else c_out
        kind = "dense" if (first and i == 0) else conv
        if kind == "ghost":
            layers.append(Ghost(ci, c_out, norm, groups))
        else:
            layers.append(ConvNormAct(ci, c_out, kind, norm, groups))
    return nn.Sequential(*layers)


class Up(nn.Module):
    def __init__(self, c_in, c_out, mode):
        super().__init__()
        self.mode = mode
        if mode == "transpose":
            self.op = nn.ConvTranspose2d(c_in, c_out, 2, stride=2)
        elif mode == "bilinear":
            self.op = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode == "transpose":
            return self.op(x)
        return self.op(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


def parse_widths(widths, depth=None):
    if isinstance(widths, str):
        widths = [int(w) for w in widths.split(",")]
    widths = list(widths)
    if depth is not None and len(widths) != depth + 1:
        raise ValueError(f"need {depth + 1} widths for depth {depth}, got {widths}")
    return widths


class LiteUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, widths="16,32,64,128,256", conv="dense", n_conv=2, norm="group",
                 decoder="concat", up="transpose", groups=8, seed=0):
        super().__init__()
        widths = parse_widths(widths)
        depth = len(widths) - 1
        self.config = dict(arch="lite", in_ch=in_ch, out_ch=out_ch, widths=",".join(map(str, widths)), conv=conv,
                           n_conv=n_conv, norm=norm, decoder=decoder, up=up, groups=groups, seed=seed, depth=depth)
        self.depth = depth
        self.decoder = decoder
        self.enc = nn.ModuleList()
        c = in_ch
        for d in range(depth):
            self.enc.append(block(c, widths[d], conv, n_conv, norm, groups, first=d == 0))
            c = widths[d]
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(c, widths[depth], conv, n_conv, norm, groups)
        if decoder in ("concat", "add"):
            self.up = nn.ModuleList([Up(widths[d + 1], widths[d], up) for d in range(depth)])
            k = 2 if decoder == "concat" else 1
            self.dec = nn.ModuleList([block(k * widths[d], widths[d], conv, n_conv, norm, groups)
                                      for d in range(depth)])
        elif decoder == "half":
            c0 = widths[0]
            self.proj = nn.ModuleList([nn.Identity() if widths[d] == c0 else nn.Conv2d(widths[d], c0, 1)
                                       for d in range(depth + 1)])
            self.fuse = block(c0, c0, conv, n_conv, norm, groups)
        else:
            raise ValueError(f"unknown decoder {decoder!r}")
        self.head = nn.Conv2d(widths[0], out_ch, 1)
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
        if x.shape[-2] % 2 ** self.depth or x.shape[-1] % 2 ** self.depth:
            raise ValueError(f"image size {tuple(x.shape[-2:])} must be divisible by {2 ** self.depth}")
        skips = []
        for d in range(self.depth):
            x = self.enc[d](x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        if self.decoder == "half":
            size = skips[0].shape[-2:]
            feats = skips + [x]
            y = 0
            for d, f in enumerate(feats):
                f = self.proj[d](f)
                if d:
                    f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                y = y + f
            return self.head(self.fuse(y))
        for d in reversed(range(self.depth)):
            x = self.up[d](x)
            x = torch.cat([x, skips[d]], 1) if self.decoder == "concat" else x + skips[d]
            x = self.dec[d](x)
        return self.head(x)


def build(**config):
    config = {k: v for k, v in config.items() if k not in ("arch", "depth")}
    return LiteUNet(**config)


def save_model(net, path, **meta):
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}  # loadable anywhere
    torch.save(dict(config=net.config, state_dict=sd, meta=meta), path)


def from_baseline(config, state_dict):
    """The plain U-Net of unet/model.py as an equivalent LiteUNet (same weights)."""
    if config.get("arch", "unet") != "unet":
        raise ValueError(f"only the plain baseline U-Net converts, not {config.get('arch')!r}")
    depth, base = config["depth"], config["base"]
    net = LiteUNet(in_ch=config["in_ch"], out_ch=config["out_ch"],
                   widths=",".join(str(base * 2 ** d) for d in range(depth + 1)), groups=config["groups"],
                   seed=config.get("seed", 0))
    pos = {"0": "0.0", "1": "0.1", "3": "1.0", "4": "1.1"}  # Sequential(conv, GN, act, conv, GN, act)
    sd = {}
    for k, v in state_dict.items():
        parts = k.split(".")
        if parts[0] in ("enc", "dec"):
            k = ".".join(parts[:2] + [pos[parts[2]]] + parts[3:])
        elif parts[0] == "bottleneck":
            k = ".".join(parts[:1] + [pos[parts[1]]] + parts[2:])
        elif parts[0] == "up":
            k = ".".join(parts[:2] + ["op"] + parts[2:])
        sd[k] = v
    net.load_state_dict(sd)
    return net


def load_model(path, map_location="cpu"):
    """A unet_lite checkpoint, or a plain baseline checkpoint from unet/ (converted)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if ck["config"].get("arch") == "lite":
        net = build(**ck["config"])
        net.load_state_dict(ck["state_dict"])
    else:
        net = from_baseline(ck["config"], ck["state_dict"])
    return net, ck.get("meta", {})


def count_params(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def count_macs(net, shape=(1, 3, 128, 128)):
    """Multiply-accumulates of the convolutions for one input of `shape`."""
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            k = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
            total[0] += out.numel() * k
        elif isinstance(m, nn.ConvTranspose2d):
            total[0] += inp[0].numel() * m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]

    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    was = net.training
    net.eval()
    net(torch.zeros(shape))
    net.train(was)
    for h in hs:
        h.remove()
    return total[0]

"""Alternative segmentation architectures for the architecture comparison
(see experiments/README.md). Every model maps (N, in_ch, H, W) -> (N, 1, H, W)
logits, keeps a `config` dict, and saves / loads through `save_model` and
`load_model`, so train.py, predict.py and benchmark.py treat them alike.

    unet       the baseline (model.UNet: nnU-Net-style blocks, GroupNorm, LeakyReLU)
    attn       Attention U-Net: additive attention gates on the skips (Oktay et al. 2018)
    unetpp     UNet++: nested, dense skip pathways (Zhou et al. 2018)
    resse      residual blocks with squeeze-and-excitation (ResUNet, He et al. 2016; Hu et al. 2018)
    aspp       baseline with an atrous spatial pyramid pooling bottleneck (DeepLabv3, Chen et al. 2017)
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from model import ConvBlock, UNet


def _init(module, seed):
    g = torch.Generator().manual_seed(seed)
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            fan_in = m.weight[0].numel() if isinstance(m, nn.Conv2d) else m.weight.shape[0]
            with torch.no_grad():
                m.weight.normal_(0, (2.0 / fan_in) ** 0.5, generator=g)
                if m.bias is not None:
                    m.bias.zero_()


def _check(x, depth):
    if x.shape[-2] % 2 ** depth or x.shape[-1] % 2 ** depth:
        raise ValueError(f"image size {tuple(x.shape[-2:])} must be divisible by {2 ** depth}")


# --------------------------------------------------------------------------
# Attention U-Net
# --------------------------------------------------------------------------

class AttentionGate(nn.Module):
    """alpha = sigmoid(psi(relu(Wx x + Wg g))); returns x * alpha (Oktay et al. 2018)."""

    def __init__(self, c_x, c_g, c_int):
        super().__init__()
        self.wx = nn.Conv2d(c_x, c_int, 1, bias=False)
        self.wg = nn.Conv2d(c_g, c_int, 1, bias=True)
        self.psi = nn.Conv2d(c_int, 1, 1, bias=True)

    def forward(self, x, g):
        a = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g))))
        return x * a


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0):
        super().__init__()
        self.config = dict(arch="attn", in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, groups=groups, seed=seed)
        ch = [base * 2 ** d for d in range(depth + 1)]
        self.enc = nn.ModuleList()
        c = in_ch
        for d in range(depth):
            self.enc.append(ConvBlock(c, ch[d], groups))
            c = ch[d]
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c, ch[depth], groups)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[d + 1], ch[d], 2, stride=2) for d in range(depth)])
        self.gate = nn.ModuleList([AttentionGate(ch[d], ch[d], max(4, ch[d] // 2)) for d in range(depth)])
        self.dec = nn.ModuleList([ConvBlock(2 * ch[d], ch[d], groups) for d in range(depth)])
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        _init(self, seed)

    def forward(self, x):
        depth = self.config["depth"]
        _check(x, depth)
        skips = []
        for d in range(depth):
            x = self.enc[d](x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for d in reversed(range(depth)):
            x = self.up[d](x)
            s = self.gate[d](skips[d], x)
            x = self.dec[d](torch.cat([x, s], 1))
        return self.head(x)


# --------------------------------------------------------------------------
# UNet++
# --------------------------------------------------------------------------

class UNetPP(nn.Module):
    """Nested U-Net. Node X[i][j] (level i, column j) gets the concatenation of
    X[i][0..j-1] and the upsampled X[i+1][j-1]. With deep supervision the
    training loss averages the heads on X[0][1..depth] (handled in forward by
    returning their mean logit, which keeps the interface of the other models)."""

    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0, deep_supervision=True):
        super().__init__()
        self.config = dict(arch="unetpp", in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, groups=groups,
                           seed=seed, deep_supervision=deep_supervision)
        ch = [base * 2 ** d for d in range(depth + 1)]
        self.pool = nn.MaxPool2d(2)
        self.nodes = nn.ModuleDict()
        self.ups = nn.ModuleDict()
        for i in range(depth + 1):
            self.nodes[f"{i}_0"] = ConvBlock(in_ch if i == 0 else ch[i - 1], ch[i], groups)
        for j in range(1, depth + 1):
            for i in range(depth + 1 - j):
                self.ups[f"{i}_{j}"] = nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                self.nodes[f"{i}_{j}"] = ConvBlock(ch[i] * (j + 1), ch[i], groups)
        n_heads = depth if deep_supervision else 1
        self.heads = nn.ModuleList([nn.Conv2d(ch[0], out_ch, 1) for _ in range(n_heads)])
        _init(self, seed)

    def forward(self, x):
        depth = self.config["depth"]
        _check(x, depth)
        X = {}
        for i in range(depth + 1):
            X[(i, 0)] = self.nodes[f"{i}_0"](x if i == 0 else self.pool(X[(i - 1, 0)]))
        for j in range(1, depth + 1):
            for i in range(depth + 1 - j):
                up = self.ups[f"{i}_{j}"](X[(i + 1, j - 1)])
                X[(i, j)] = self.nodes[f"{i}_{j}"](torch.cat([X[(i, k)] for k in range(j)] + [up], 1))
        if self.config["deep_supervision"]:
            return torch.stack([h(X[(0, j + 1)]) for j, h in enumerate(self.heads)]).mean(0)
        return self.heads[0](X[(0, depth)])


# --------------------------------------------------------------------------
# Residual + squeeze-and-excitation U-Net
# --------------------------------------------------------------------------

class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(c, max(4, c // r), 1)
        self.fc2 = nn.Conv2d(max(4, c // r), c, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(s))))


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, groups):
        super().__init__()
        g = min(groups, c_out)
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(g, c_out), nn.LeakyReLU(0.01),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(g, c_out), SE(c_out))
        self.skip = nn.Identity() if c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False), nn.GroupNorm(g, c_out))
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ResSEUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0, blocks=2):
        super().__init__()
        self.config = dict(arch="resse", in_ch=in_ch, out_ch=out_ch, base=base, depth=depth, groups=groups,
                           seed=seed, blocks=blocks)
        ch = [base * 2 ** d for d in range(depth + 1)]

        def stage(ci, co):
            return nn.Sequential(ResBlock(ci, co, groups), *[ResBlock(co, co, groups) for _ in range(blocks - 1)])

        self.enc = nn.ModuleList()
        c = in_ch
        for d in range(depth):
            self.enc.append(stage(c, ch[d]))
            c = ch[d]
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = stage(c, ch[depth])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[d + 1], ch[d], 2, stride=2) for d in range(depth)])
        self.dec = nn.ModuleList([ResBlock(2 * ch[d], ch[d], groups) for d in range(depth)])
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        _init(self, seed)

    def forward(self, x):
        depth = self.config["depth"]
        _check(x, depth)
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


# --------------------------------------------------------------------------
# U-Net with an ASPP bottleneck (more context for faint, large spots)
# --------------------------------------------------------------------------

class ASPP(nn.Module):
    def __init__(self, c_in, c_out, groups, rates=(1, 2, 4, 6)):
        super().__init__()
        g = min(groups, c_out)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c_in, c_out, 1 if r == 1 else 3, padding=0 if r == 1 else r, dilation=r,
                                    bias=False), nn.GroupNorm(g, c_out), nn.LeakyReLU(0.01)) for r in rates])
        self.pool = nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.LeakyReLU(0.01))
        self.project = nn.Sequential(nn.Conv2d(c_out * (len(rates) + 1), c_out, 1, bias=False),
                                     nn.GroupNorm(g, c_out), nn.LeakyReLU(0.01))

    def forward(self, x):
        p = self.pool(x.mean((2, 3), keepdim=True)).expand(-1, -1, *x.shape[-2:])
        return self.project(torch.cat([b(x) for b in self.branches] + [p], 1))


class ASPPUNet(UNet):
    def __init__(self, in_ch=1, out_ch=1, base=16, depth=4, groups=8, seed=0):
        super().__init__(in_ch, out_ch, base, depth, groups, seed)
        c = base * 2 ** (depth - 1)
        self.bottleneck = nn.Sequential(ConvBlock(c, base * 2 ** depth, groups),
                                        ASPP(base * 2 ** depth, base * 2 ** depth, groups))
        self.config["arch"] = "aspp"
        _init(self, seed)


# --------------------------------------------------------------------------

ARCHS = {"unet": UNet, "attn": AttentionUNet, "unetpp": UNetPP, "resse": ResSEUNet, "aspp": ASPPUNet}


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
    net = ARCHS[arch](**cfg)
    net.config["arch"] = arch
    net.load_state_dict(ck["state_dict"])
    return net, ck.get("meta", {})

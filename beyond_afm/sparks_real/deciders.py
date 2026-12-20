"""Transformer deciders for the detect-then-classify scheme, with the same input as the CNN deciders:
an (n, C, 33, 33) crop around each mark, C = 11 frames of the local view (+ 11 frames of the wide view).

    vit  : plain ViT. Local view cut into 4 x 4 px patches over all its frames (64 tokens), wide view
           into 8 x 8 px patches (16 tokens); learned position + view embeddings, a class token.
           Locality self-attention (Lee et al. 2021): learnable temperature, no attention to oneself.
    hvit : hybrid ViT (Xiao et al. 2021, "early convolutions"): two stride-2 3x3 convolutions turn
           the crop into a 9 x 9 grid of 81 tokens, then the same transformer encoder.
    tvit : time transformer. A small shared 2D CNN turns each frame of each view into one token
           (22 tokens); attention runs over time, which is what tells a 20 ms spark from a puff.

All three end in a class token plus the mean of the other tokens -> LayerNorm -> Linear(n_out).
Stochastic depth (DropPath) regularises; train with AdamW, weight decay 0.05, label smoothing.
"""
import torch
from torch import nn
import torch.nn.functional as F

NF = 11  # frames per view


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (torch.rand(x.shape[0], *[1] * (x.dim() - 1), device=x.device) > self.p).to(x.dtype)
        return x * keep / (1 - self.p)


class Block(nn.Module):
    """Pre-LN transformer block; lsa = locality self-attention (learned temperature, diagonal masked)."""

    def __init__(self, d, heads, drop_path=0.0, lsa=False, mlp=4):
        super().__init__()
        self.h, self.lsa = heads, lsa
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.dp = DropPath(drop_path)
        self.logt = nn.Parameter(torch.zeros(1)) if lsa else None

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.lsa:
            a = (q @ k.transpose(-1, -2)) * (D // self.h) ** -0.5 * self.logt.exp()
            a = a.masked_fill(torch.eye(N, dtype=torch.bool, device=x.device), float("-inf"))
            o = a.softmax(-1) @ v
        else:
            o = F.scaled_dot_product_attention(q, k, v)
        x = x + self.dp(self.proj(o.transpose(1, 2).reshape(B, N, D)))
        return x + self.dp(self.ffn(self.n2(x)))


class Encoder(nn.Module):
    def __init__(self, n_tok, d, depth, heads, drop_path, lsa=False):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, drop_path * i / max(depth - 1, 1), lsa) for i in range(depth)])
        self.norm = nn.LayerNorm(2 * d)

    def forward(self, t):
        x = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1))


class ViTDecider(nn.Module):
    def __init__(self, in_ch, n_out=4, d=64, depth=4, heads=4, drop_path=0.1, arch="vit"):
        super().__init__()
        self.config = dict(in_ch=in_ch, n_out=n_out, d=d, depth=depth, heads=heads, drop_path=drop_path, arch=arch)
        self.arch, self.wide = arch, in_ch > NF
        gn = lambda c: nn.GroupNorm(min(8, c), c)
        if arch == "vit":
            self.emb_l = nn.Conv2d(NF, d, 4, stride=4)  # 32x32 -> 8x8 = 64 tokens
            self.emb_w = nn.Conv2d(NF, d, 8, stride=8) if self.wide else None  # -> 4x4 = 16 tokens
            n_tok = 64 + (16 if self.wide else 0)
        elif arch == "hvit":
            self.stem = nn.Sequential(nn.Conv2d(in_ch, 32, 3, 2, 1, bias=False), gn(32), nn.GELU(),
                                      nn.Conv2d(32, d, 3, 2, 1, bias=False), gn(d), nn.GELU(),
                                      nn.Conv2d(d, d, 1))  # 33 -> 17 -> 9: 81 tokens
            n_tok = 81
        elif arch == "tvit":
            self.frame = nn.Sequential(nn.Conv2d(1, 8, 3, 2, 1, bias=False), gn(8), nn.GELU(),
                                       nn.Conv2d(8, 16, 3, 2, 1, bias=False), gn(16), nn.GELU(),
                                       nn.Conv2d(16, d, 3, 2, 1, bias=False), gn(d), nn.GELU())  # 33 -> 17 -> 9 -> 5
            self.fproj = nn.Linear(2 * d, d)  # centre pixel + mean of each frame's map
            n_tok = in_ch
        else:
            raise ValueError(arch)
        self.enc = Encoder(n_tok, d, depth, heads, drop_path, lsa=(arch == "vit"))
        self.head = nn.Linear(2 * d, n_out)

    def tokens(self, x):
        if self.arch == "vit":
            t = self.emb_l(x[:, :NF, :32, :32]).flatten(2).transpose(1, 2)
            if self.wide:
                t = torch.cat([t, self.emb_w(x[:, NF:2 * NF, :32, :32]).flatten(2).transpose(1, 2)], 1)
            return t
        if self.arch == "hvit":
            return self.stem(x).flatten(2).transpose(1, 2)
        B, C, H, W = x.shape
        z = self.frame(x.reshape(B * C, 1, H, W))  # (B*C, d, 5, 5)
        c = z[:, :, z.shape[2] // 2, z.shape[3] // 2]
        return self.fproj(torch.cat([c, z.mean((2, 3))], 1)).view(B, C, -1)

    def forward(self, x):
        return self.head(self.enc(self.tokens(x)))


def make_vit(in_ch, n_out=4, d=64, depth=4, heads=4, drop_path=0.1, arch="vit"):
    return ViTDecider(in_ch, n_out, d, depth, heads, drop_path, arch)


def is_vit(config):
    return config.get("arch") in ("vit", "hvit", "tvit")

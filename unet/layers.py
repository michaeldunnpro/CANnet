"""Neural-network layers in plain numpy, each with an explicit backward pass.

Every layer follows the same small interface:

    y = layer.forward(x, train)   # caches what backward needs
    dx = layer.backward(dy)       # fills layer.grads, returns dL/dx
    layer.params, layer.grads     # dicts of arrays with matching keys

Tensors are NCHW. Layers keep the dtype of their input, so the gradient check
(test_gradients.py) can run them in float64 while training runs in float32.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Layer:
    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x, train=True):
        raise NotImplementedError

    def backward(self, dy):
        raise NotImplementedError

    def __call__(self, x, train=True):
        return self.forward(x, train)


def _im2col(x_nhwc, k):
    """'same'-padded k x k patches of an NHWC array -> (N*H*W, k*k*C), ordered (i, j, c)."""
    N, H, W, C = x_nhwc.shape
    if k == 1:
        return x_nhwc.reshape(N * H * W, C)
    p = k // 2
    xp = np.pad(x_nhwc, ((0, 0), (p, p), (p, p), (0, 0)))
    cols = np.empty((N, H, W, k * k, C), x_nhwc.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, :, i * k + j, :] = xp[:, i:i + H, j:j + W, :]
    return cols.reshape(N * H * W, k * k * C)


class Conv2d(Layer):
    """k x k convolution, stride 1, 'same' zero padding, via im2col + one matmul.

    The backward pass for the input is itself a 'same' convolution of the output
    gradient with the flipped, transposed kernel, so it reuses im2col.
    He (Kaiming) normal initialisation, suited to (leaky) ReLU networks.
    """

    def __init__(self, c_in, c_out, k=3, rng=None, bias=True):
        super().__init__()
        rng = rng or np.random.default_rng()
        self.k = k
        std = np.sqrt(2.0 / (c_in * k * k))
        self.params["W"] = (rng.standard_normal((c_out, c_in, k, k)) * std).astype(np.float32)
        if bias:
            self.params["b"] = np.zeros(c_out, np.float32)

    def forward(self, x, train=True):
        N, C, H, W = x.shape
        Wt = self.params["W"].astype(x.dtype, copy=False)
        cols = _im2col(np.ascontiguousarray(x.transpose(0, 2, 3, 1)), self.k)
        wmat = Wt.transpose(0, 2, 3, 1).reshape(Wt.shape[0], -1)  # O, (i, j, c)
        out = cols @ wmat.T
        if "b" in self.params:
            out += self.params["b"].astype(x.dtype, copy=False)
        self.cache = (x.shape, cols if train else None)
        return out.reshape(N, H, W, -1).transpose(0, 3, 1, 2)

    def backward(self, dy):
        (N, C, H, W), cols = self.cache
        k = self.k
        O = dy.shape[1]
        Wt = self.params["W"].astype(dy.dtype, copy=False)
        dy_nhwc = np.ascontiguousarray(dy.transpose(0, 2, 3, 1))
        dyf = dy_nhwc.reshape(-1, O)
        self.grads["W"] = (dyf.T @ cols).reshape(O, k, k, C).transpose(0, 3, 1, 2)
        if "b" in self.params:
            self.grads["b"] = dyf.sum(0)
        wflip = Wt[:, :, ::-1, ::-1].transpose(1, 2, 3, 0).reshape(C, -1)  # C, (i, j, o)
        dx = _im2col(dy_nhwc, k) @ wflip.T
        return dx.reshape(N, H, W, C).transpose(0, 3, 1, 2)


class ConvTranspose2x2(Layer):
    """2 x 2 transposed convolution with stride 2 (the U-Net 'up-convolution').

    With kernel = stride every output pixel comes from exactly one input pixel,
    so it is a per-pixel linear map C -> O x 2 x 2. Kernel = stride also avoids
    the checkerboard artefacts of overlapping transposed convolutions.
    """

    def __init__(self, c_in, c_out, rng=None):
        super().__init__()
        rng = rng or np.random.default_rng()
        std = np.sqrt(2.0 / c_in)
        self.params["W"] = (rng.standard_normal((c_in, c_out, 2, 2)) * std).astype(np.float32)
        self.params["b"] = np.zeros(c_out, np.float32)

    def forward(self, x, train=True):
        N, C, H, W = x.shape
        Wt = self.params["W"].astype(x.dtype, copy=False)
        O = Wt.shape[1]
        xf = x.transpose(0, 2, 3, 1).reshape(-1, C)
        self.cache = (x.shape, xf)
        out = (xf @ Wt.reshape(C, -1)).reshape(N, H, W, O, 2, 2)
        out = out.transpose(0, 3, 1, 4, 2, 5).reshape(N, O, 2 * H, 2 * W)
        return out + self.params["b"].astype(x.dtype, copy=False)[None, :, None, None]

    def backward(self, dy):
        (N, C, H, W), xf = self.cache
        O = dy.shape[1]
        self.grads["b"] = dy.sum((0, 2, 3))
        d = dy.reshape(N, O, H, 2, W, 2).transpose(0, 2, 4, 1, 3, 5).reshape(N * H * W, O * 4)
        self.grads["W"] = (xf.T @ d).reshape(self.params["W"].shape)
        Wt = self.params["W"].astype(dy.dtype, copy=False)
        dx = d @ Wt.reshape(C, -1).T
        return dx.reshape(N, H, W, C).transpose(0, 3, 1, 2)


class GroupNorm(Layer):
    """Group normalisation (Wu & He 2018). groups = channels gives instance norm
    (the nnU-Net default); it does not depend on the batch size, which matters
    for the small batches a CPU can afford."""

    def __init__(self, channels, groups=8, eps=1e-5):
        super().__init__()
        self.G = min(groups, channels)
        assert channels % self.G == 0
        self.eps = eps
        self.params["gamma"] = np.ones(channels, np.float32)
        self.params["beta"] = np.zeros(channels, np.float32)

    def forward(self, x, train=True):
        N, C, H, W = x.shape
        xg = x.reshape(N, self.G, -1)
        mu = xg.mean(-1, keepdims=True)
        var = xg.var(-1, keepdims=True)
        inv = 1.0 / np.sqrt(var + self.eps)
        xhat = ((xg - mu) * inv).reshape(N, C, H, W)
        self.cache = (xhat, inv)
        g = self.params["gamma"].astype(x.dtype, copy=False)[None, :, None, None]
        b = self.params["beta"].astype(x.dtype, copy=False)[None, :, None, None]
        return xhat * g + b

    def backward(self, dy):
        xhat, inv = self.cache
        N, C, H, W = dy.shape
        self.grads["gamma"] = (dy * xhat).sum((0, 2, 3))
        self.grads["beta"] = dy.sum((0, 2, 3))
        dxhat = (dy * self.params["gamma"].astype(dy.dtype, copy=False)[None, :, None, None]).reshape(N, self.G, -1)
        xh = xhat.reshape(N, self.G, -1)
        m = xh.shape[-1]
        dx = inv / m * (m * dxhat - dxhat.sum(-1, keepdims=True) - xh * (dxhat * xh).sum(-1, keepdims=True))
        return dx.reshape(N, C, H, W)


class LeakyReLU(Layer):
    def __init__(self, slope=0.01):
        super().__init__()
        self.slope = slope

    def forward(self, x, train=True):
        self.pos = x > 0
        return np.where(self.pos, x, x * self.slope)

    def backward(self, dy):
        return np.where(self.pos, dy, dy * self.slope)


class MaxPool2(Layer):
    """2 x 2 max pooling, stride 2 (H and W must be even)."""

    def forward(self, x, train=True):
        N, C, H, W = x.shape
        win = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // 2, W // 2, 4)
        idx = win.argmax(-1)
        self.cache = (x.shape, idx)
        return np.take_along_axis(win, idx[..., None], -1)[..., 0]

    def backward(self, dy):
        (N, C, H, W), idx = self.cache
        d = np.zeros(dy.shape + (4,), dy.dtype)
        np.put_along_axis(d, idx[..., None], dy[..., None], -1)
        return d.reshape(N, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)


class Sequential(Layer):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x, train=True):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, dy):
        for l in reversed(self.layers):
            dy = l.backward(dy)
        return dy

    def named_layers(self, prefix=""):
        for i, l in enumerate(self.layers):
            yield f"{prefix}{i}", l


def conv_block(c_in, c_out, groups, rng):
    """(3x3 conv -> GroupNorm -> LeakyReLU) x 2: the nnU-Net building block."""
    return Sequential(
        Conv2d(c_in, c_out, 3, rng, bias=False), GroupNorm(c_out, groups), LeakyReLU(),
        Conv2d(c_out, c_out, 3, rng, bias=False), GroupNorm(c_out, groups), LeakyReLU(),
    )

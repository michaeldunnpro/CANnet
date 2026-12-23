"""Monte Carlo for the polarity of a predicted field map (exploratory, 2026-12-23).

The networks give |V|. Every magnetic patch gets a sign s = +1 or -1; the signs, the twist of the field and a smooth field
from sources outside the image are sampled together (Metropolis, slowly cooled, then sampled) from

    log p = concentration * N * mean over the image of cos 2 (thread direction - direction of the horizontal field)
          + sum over pairs of patches J(distance) s_i s_j

First term: threads in H-alpha run along the field. The field above the patches is the linear force-free one (constant twist
alpha; alpha = 0 is the potential field), which is linear in the signs. Second term: neighbours tend to share a sign; J is
fitted on Hinode's maps of other regions. Nothing in it can tell the overall sign: reversing every sign leaves both terms
unchanged, so all scores are after the better of the two overall signs.
"""
import numpy as np
from scipy import ndimage, optimize

G = 0.32  # arcsec per pixel
ALPHAS = np.array([-0.12, -0.08, -0.04, 0, 0.04, 0.08, 0.12])  # per arcsec
HEIGHT = 3.0  # arcsec
CELL = 4  # pixels: the grid on which directions are compared
BINS = np.array([0, 4, 6, 9, 13, 20, 30, 45.])  # arcsec


def patches(a, floor=0.4, sigma=1.5, apart=3.0, g=G):
    """Label image of the patches of an unsigned map: watershed around its peaks at least `apart` arcsec from each other."""
    b = ndimage.gaussian_filter(np.nan_to_num(a), sigma * G / g)
    k = int(apart / g) | 1
    peak = (b == ndimage.maximum_filter(b, k)) & (b > floor)
    m, n = ndimage.label(peak, np.ones((3, 3)))
    if n < 2:
        return m * 0, 0
    top = ndimage.maximum(b, m, np.arange(1, n + 1))
    q = np.uint16(np.clip((b.max() - b) / b.max() * 60000, 0, 60000))
    m = m.astype(np.int32)
    m[b < floor * 0.6] = -1
    L = ndimage.watershed_ift(q, m)
    L[(L < 0) | (b < floor * 0.6)] = 0
    del top
    return L, n


def whole_spots(L, n, spot, least=100):
    """Join the patches that lie mostly in one dark spot (of at least `least` pixels): a sunspot has one polarity (delta spots aside)."""
    m, k = ndimage.label(spot)
    L = L.copy()
    for j in range(1, k + 1):
        q = m == j
        if q.sum() < least:
            continue
        i = np.unique(L[q])
        i = [x for x in i[i > 0] if (L == x)[q].sum() > 0.5 * (L == x).sum()]
        if len(i) > 1:
            L[np.isin(L, i)] = i[0]
    u, inv = np.unique(np.append(L.ravel(), 0), return_inverse=True)
    return inv[:-1].reshape(L.shape), len(u) - 1


def table(L, n, a, v=None):
    """Per patch: centre (arcsec), unsigned flux, true sign (of the measured net flux)."""
    i = np.arange(1, n + 1)
    f = ndimage.sum(np.nan_to_num(a), L, i)
    c = np.array(ndimage.center_of_mass(np.nan_to_num(a) + 1e-6, L, i))
    s = None if v is None else np.sign(ndimage.sum(v, L, i))
    return c, f, s


def fit_coupling(T, ridge=1.0):
    """J per distance bin by pseudo-likelihood: each sign given all others. T: list of (centres in arcsec, signs), one per map; maps weigh alike."""
    X, W = [], []
    for c, s in T:
        d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, 1e9)
        x = np.stack([((d >= lo) & (d < hi)) @ s for lo, hi in zip(BINS[:-1], BINS[1:])], 1) * s[:, None]
        X.append(x), W.append(np.full(len(s), 1 / len(s)))
    X, W = np.concatenate(X), np.concatenate(W) * 20
    f = lambda j: (W * np.logaddexp(0, -2 * X @ j)).sum() + ridge * (j ** 2).sum()  # noqa: E731
    return optimize.minimize(f, np.zeros(X.shape[1])).x


def coupling(c, J):
    d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
    K = np.concatenate([J, [0]])[np.clip(np.digitize(d, BINS) - 1, 0, len(J))]
    np.fill_diagonal(K, 0)
    return K


def threads(ha, s_grad=1.5, s_win=5):
    """Direction of the threads (structure tensor) and its sharpness on the 0.32 arcsec grid; ha is twice as fine."""
    ok = ndimage.binary_erosion(np.isfinite(ha), iterations=12)
    a = np.log(np.clip(np.where(np.isfinite(ha), ha, 1), 0.2, 4))
    gy, gx = (ndimage.gaussian_filter(a, s_grad, order=o) for o in ((1, 0), (0, 1)))
    w = ndimage.gaussian_filter(ok.astype(float), s_win) + 1e-6
    xx, yy, xy = (ndimage.gaussian_filter(q * ok, s_win) / w for q in (gx * gx, gy * gy, gx * gy))
    phi = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    coh = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-9)
    return phi[::2, ::2], np.where(ok, coh, 0)[::2, ::2]


def field(b, alpha, z=HEIGHT, g=G):
    """Horizontal field (x, y) of the linear force-free field above a vertical field b, zero padded. g: arcsec per pixel."""
    H, W = (2 * n for n in b.shape)
    ky, kx = np.fft.fftfreq(H, g)[:, None] * 2 * np.pi, np.fft.rfftfreq(W, g)[None] * 2 * np.pi
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1
    q = np.sqrt(np.maximum(k2 - alpha ** 2, 0))
    F = np.fft.rfft2(b, (H, W)) * np.exp(-q * z) * (k2 > alpha ** 2) / k2
    F[0, 0] = 0
    return [np.fft.irfft2(-1j * w * F, (H, W))[:b.shape[0], :b.shape[1]] for w in (kx * q - ky * alpha, ky * q + kx * alpha)]


class Problem:
    def __init__(self, a, ha, J, inside=None, spot=None):
        """a: unsigned map (nan outside); ha: H-alpha (twice as fine); J: coupling per distance bin; spot: dark
        sunspots (bool), each of which gets one sign as a whole."""
        self.L, self.n = patches(a)
        if spot is not None:
            self.L, self.n = whole_spots(self.L, self.n, spot)
        c, self.flux, _ = table(self.L, self.n, a)
        self.K = coupling(c * G, J)
        phi, coh = threads(ha)
        s = np.s_[CELL // 2::CELL, CELL // 2::CELL]
        phi, coh = phi[:a.shape[0], :a.shape[1]][s], coh[:a.shape[0], :a.shape[1]][s]
        use = (coh > 0.3) & (True if inside is None else inside[s]) & (ndimage.distance_transform_edt(~np.isfinite(a))[s] * G < 8)
        use[a.shape[0] // CELL:], use[:, a.shape[1] // CELL:] = False, False
        self.w = coh[use]
        self.N = self.w.sum() * (CELL * G) ** 2 / 25  # threads side by side say the same: one piece of news per 5 x 5 arcsec
        self.w = self.w / self.w.sum()
        self.C, self.S = np.cos(2 * phi[use]), np.sin(2 * phi[use])
        B = np.zeros((len(ALPHAS), self.n, 2, use.sum()), np.float32)
        H, W = (n // CELL * CELL for n in a.shape)  # the field is smooth at this height: worked out on the cells themselves
        b, L = np.nan_to_num(a)[:H, :W], self.L[:H, :W]
        shape = (H // CELL, CELL, W // CELL, CELL)
        use = use[:H // CELL, :W // CELL]
        for j, al in enumerate(ALPHAS):
            for i in range(self.n):
                B[j, i] = [f[use] for f in field(np.where(L == i + 1, b, 0).reshape(shape).mean((1, 3)), al, g=G * CELL)]
        y, x = (q[s][:H // CELL, :W // CELL][use] * G for q in np.mgrid[:a.shape[0], :a.shape[1]])
        y, x = (y - y.mean()) / 40, (x - x.mean()) / 40
        self.B = B
        self.far = np.stack([[1 + 0 * x, 0 * x], [0 * x, 1 + 0 * x], [x, -y], [y, x]])  # smooth fields without sources here
        self.size = float(np.sqrt((B[len(ALPHAS) // 2].sum(0) ** 2).sum(0).mean()))

    def agree(self, h):
        x, y = h
        r = x * x + y * y + 1e-9
        return float((self.w * ((x * x - y * y) * self.C + 2 * x * y * self.S)  # noqa: W503
                      / r).sum())

    def logp(self, h, s, u, kappa, pair):
        return kappa * self.N * self.agree(h) + pair * 0.5 * s @ self.K @ s - 0.5 * (u ** 2).sum()

    def run(self, rng, kappa=1.0, pair=1.0, sweeps=400, twist=True, far=True):
        """One chain: cooled from 10 times the temperature over the first half, sampled in the second. -> best state, mean of s_i s_j."""
        n = self.n
        s, u, j = rng.choice([-1.0, 1.0], n), np.zeros(4), len(ALPHAS) // 2
        tot = lambda s, u, j: np.tensordot(s.astype(np.float32), self.B[j], 1) + np.tensordot(u * self.size, self.far, 1)  # noqa: E731
        h = tot(s, u, j)
        e = self.logp(h, s, u, kappa, pair)
        best, M, m = (-1e9,), np.zeros((n, n)), 0
        for t in range(sweeps):
            T = max(1.0, 10 * (1 - t / (sweeps / 2)))
            for _ in range(n + 6):
                r = rng.random()
                s2, u2, j2 = s, u, j
                if r < 0.75:
                    i = rng.integers(n)
                    k = np.array([i])
                    if rng.random() < 0.3:  # a patch with its neighbours of the same sign
                        q = (self.K[i] > 0) & (s == s[i]) & (rng.random(n) < 0.5)
                        k = np.append(np.flatnonzero(q), i)
                    s2 = s.copy()
                    s2[k] *= -1
                    h2 = h + 2 * np.tensordot(s2[k].astype(np.float32), self.B[j][k], 1)
                elif r < 0.9 and far:
                    u2 = u + rng.normal(0, 0.3, 4)
                    h2 = h + np.tensordot((u2 - u) * self.size, self.far, 1)
                elif twist:
                    j2 = int(np.clip(j + rng.choice([-1, 1]), 0, len(ALPHAS) - 1))
                    h2 = tot(s, u, j2)
                else:
                    continue
                e2 = self.logp(h2, s2, u2, kappa, pair)
                if np.log(rng.random()) < (e2 - e) / T:
                    s, u, j, h, e = s2, u2, j2, h2, e2
                    if e > best[0]:
                        best = (e, s.copy(), u.copy(), ALPHAS[j], self.agree(h))
            if t >= sweeps // 2:
                M += np.outer(s, s)
                m += 1
        return best, M / m


def share(flux, true, s):
    """Share of the field with the right sign, after the better overall sign; and the mean of the two polarities' shares."""
    o = []
    for g in (1, -1):
        r = g * s == true
        o.append(((flux * r).sum() / flux.sum(), np.mean([(flux * r)[true == q].sum() / flux[true == q].sum() for q in (1, -1) if (true == q).any()])))
    return max(o)[0], max(q[1] for q in o)

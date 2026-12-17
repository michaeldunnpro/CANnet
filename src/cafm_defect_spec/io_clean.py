"""Stage A: IBW discovery/loading, C-AFM metadata, high-pass row destriping and file audit.

Raw wave layout is [x_fast, y_slow, layer]; images are returned as image[y, x] (= data[..., L].T).
Only ``*.ibw`` files are ever opened; other files (e.g. ``.png``) are ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

SAT_LIMIT_DEFAULT = 2e-8      # A  (+-20 nA amplifier limit)
SAT_TOL = 0.995
DEFAULT_LAYER = {"trace": 6, "retrace": 7}
LABEL_NAME = {"trace": "CurrentTrace", "retrace": "CurrentRetrace"}


# ------------------------------------------------------------------ configuration
@dataclass
class Dataset:
    """One bias-sweep series = one folder of ``*.ibw`` files. ``id`` is 1-based, natural-sort order."""
    id: int
    name: str
    path: Path
    files: list = field(default_factory=list)
    scan_nm: float = float("nan")      # filled in by the audit / first frame


@dataclass
class RunConfig:
    out: Path
    sat_limit_A: float = SAT_LIMIT_DEFAULT
    use_cache: bool = True
    cmap: str = "inferno"

    def __post_init__(self):
        self.out = Path(self.out)

    @property
    def tracked_dir(self) -> Path:
        return self.out / "tracked"

    @property
    def iv_dir(self) -> Path:
        return self.out / "03_iv_curves"

    @property
    def cache_dir(self) -> Path:
        return self.out / "cache"

    def make_dirs(self):
        for d in (self.out, self.tracked_dir, self.iv_dir):
            d.mkdir(parents=True, exist_ok=True)
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ loading
def parse_note(note: bytes) -> dict:
    d = {}
    for line in note.decode("latin1").replace("\n", "\r").split("\r"):
        m = re.match(r"\s*([^:]+):\s*(.*)$", line)
        if m and m.group(1).strip() not in d:          # first occurrence = real parms
            d[m.group(1).strip()] = m.group(2).strip()
    return d


def fnum(d, key, default=np.nan):
    try:
        return float(d[key])
    except (KeyError, ValueError):
        return default


def load_ibw(path):
    """Returns (data[x, y, layer], wave_header, note_dict, labels)."""
    import igor2.binarywave as bw
    wave = bw.load(str(path))["wave"]
    data = np.asarray(wave["wData"])
    try:
        labs = [x.decode("latin1") for x in wave["labels"][2] if x]
    except (KeyError, IndexError, TypeError):
        labs = []
    return data, wave["wave_header"], parse_note(wave["note"]), labs


def file_index(path):
    m = re.search(r"(\d+)(?=\.ibw$)", Path(path).name, re.I)
    return int(m.group(1)) if m else None


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def find_ibw(folder):
    """Strictly *.ibw directly inside ``folder`` (non-recursive); sorted by filename index."""
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() == ".ibw"),
                  key=lambda p: (file_index(p) if file_index(p) is not None else 0, p.name))


def discover_datasets(input_path) -> list:
    """A folder holding ``*.ibw`` files directly is one dataset; otherwise every sub-folder
    (at any depth) that holds ``*.ibw`` files is a dataset. Order = natural sort of the path."""
    root = Path(input_path)
    if not root.is_dir():
        raise FileNotFoundError(f"input path is not a directory: {root}")
    direct = find_ibw(root)
    if direct:
        folders = [(root, direct)]
    else:
        folders = []
        for d in sorted((p for p in root.rglob("*") if p.is_dir()),
                        key=lambda p: natural_key(p.relative_to(root).as_posix())):
            if any(part.startswith(".") for part in d.relative_to(root).parts):
                continue
            f = find_ibw(d)
            if f:
                folders.append((d, f))
    out = []
    for i, (d, f) in enumerate(folders, 1):
        name = d.name if d != root else root.resolve().name
        out.append(Dataset(id=i, name=name, path=d, files=f))
    return out


def frame_meta(note, header, shape):
    ny, nx = shape[:2]
    size_nm = fnum(note, "ScanSize") * 1e9
    if not np.isfinite(size_nm):
        size_nm = float(header["sfA"][0]) * nx * 1e9
    bias = fnum(note, "SurfaceVoltage") - fnum(note, "TipVoltage", 0.0)
    bias = 0.0 if abs(bias) < 1e-6 else bias
    return dict(size_nm=size_nm, bias=round(bias, 3), nm_per_px=size_nm / nx)


def current_layer(which="trace", labels=None, nlayers=8):
    """Layer index of the current channel: from wave labels when present, else the default map."""
    if labels and LABEL_NAME[which] in labels:
        k = labels.index(LABEL_NAME[which])
        if k < nlayers:
            return k
    return DEFAULT_LAYER[which] if DEFAULT_LAYER[which] < nlayers else nlayers - 1


def current_image(data, which="trace", sat_limit=SAT_LIMIT_DEFAULT, labels=None):
    """image[y, x] in Amperes (raw, untouched) + saturation mask."""
    L = current_layer(which, labels, data.shape[2])
    img = data[..., L].T.astype(np.float64)
    return img, np.abs(img) >= SAT_TOL * sat_limit


# ---------------------------------------------------------------- statistics
def mad_sigma(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def nan_gauss(a, valid, sigma):
    """Normalised (masked) gaussian smoothing."""
    w = ndi.gaussian_filter(valid.astype(float), sigma)
    v = ndi.gaussian_filter(np.where(valid, a, 0.0), sigma)
    out = v / np.maximum(w, 1e-9)
    out[w < 1e-3] = np.nan
    return out


# ------------------------------------------------------------- destriping
def detect_steps(offs, half=5, k=6.0, long=25):
    """Abrupt level changes in the per-row offsets (tip changes).

    Compares the median of `half` rows after vs before each boundary; the slowly varying part of
    that statistic is removed so smooth gradients do not trigger. Returns [(boundary_index, step)].
    Step at boundary i is the jump between row i and row i+1.
    """
    n = len(offs)
    s = np.zeros(n)
    for i in range(half - 1, n - half):
        s[i] = np.median(offs[i + 1:i + 1 + half]) - np.median(offs[i - half + 1:i + 1])
    hp = s - ndi.median_filter(s, size=31, mode="nearest")
    sig = mad_sigma(hp[half - 1:n - half])
    if not np.isfinite(sig) or sig == 0:
        return []
    cand = np.abs(hp) > k * sig
    steps = []
    for i in np.flatnonzero(cand):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if np.abs(hp[i]) >= np.abs(hp[lo:hi]).max():
            # persistence check: a real tip-change step keeps its level over a longer window;
            # transients (spike + recovery) are left to the high-pass filter instead.
            a0, a1 = max(0, i - 2 - long), max(0, i - 2)
            b0, b1 = min(n, i + 4), min(n, i + 4 + long)
            if a1 - a0 < 8 or b1 - b0 < 8:
                continue
            big = np.median(offs[b0:b1]) - np.median(offs[a0:a1])
            if np.sign(big) == np.sign(s[i]) and abs(big) >= 0.6 * abs(s[i]):
                steps.append((int(i), float(big)))
    return steps


def destripe_hp(img, sat=None, n_iter=3, k=4.0, dilate=2, lp_sigma=10.0, bg_sigma=None,
                use_steps=True, baseline="hp"):
    """High-pass row destriping.

    corr[y] = row_median[y] - smooth_baseline(y): only the part of the row offsets that varies
    faster than ~lp_sigma rows (plus detected abrupt steps) is removed; slow variation along y that
    belongs to real structure survives. Defect candidates (deviation from a 2-D smooth background,
    both polarities) are masked before row medians are taken.

    Returns (corrected, corr_per_row, defect_mask, info). `img` is not modified. Saturated -> NaN.
    """
    a = np.asarray(img, np.float64).copy()
    ny, nx = a.shape
    bad = np.zeros(a.shape, bool) if sat is None else sat.copy()
    bad |= ~np.isfinite(a)
    a[bad] = np.nan
    valid = ~bad
    bg_sigma = bg_sigma or nx / 12.0
    defect = np.zeros(a.shape, bool)
    corr = np.zeros(ny)
    steps = []
    for _ in range(n_iter):
        use = valid & ~defect
        with np.errstate(all="ignore"):
            offs = np.nanmedian(np.where(use, a, np.nan), axis=1)
        ok = np.isfinite(offs) & (use.sum(1) >= 0.1 * nx)
        if ok.sum() < 8:
            corr[:] = 0
            break
        offs = np.interp(np.arange(ny), np.flatnonzero(ok), offs[ok])
        steps = detect_steps(offs) if use_steps else []
        S = np.zeros(ny)
        for i, s in steps:
            S[i + 1:] += s
        if baseline == "full":      # flatten completely (only for wide fields, defects are masked)
            smooth = np.full(ny, np.median(offs))
        else:
            smooth = ndi.gaussian_filter1d(ndi.median_filter(offs - S, size=5, mode="nearest"),
                                           lp_sigma, mode="nearest")
        corr = offs - smooth                              # = high-pass part + step part
        c = a - corr[:, None]
        bg = nan_gauss(c, valid & ~defect, bg_sigma)
        res = c - bg
        sig = mad_sigma(res[valid & ~defect])
        if not np.isfinite(sig) or sig == 0:
            break
        cand = (np.abs(res) > k * sig) & valid
        defect = ndi.binary_dilation(cand, iterations=dilate) & valid
    out = a - corr[:, None]
    return out, corr, defect, dict(steps=steps)


def destripe_full_median(img, sat=None):
    """Naive full row-median subtraction (kept only for comparison plots)."""
    a = np.asarray(img, np.float64).copy()
    if sat is not None:
        a[sat] = np.nan
    with np.errstate(all="ignore"):
        offs = np.nanmedian(a, axis=1)
    offs = np.nan_to_num(offs - np.nanmedian(offs))
    return a - offs[:, None], offs


def banding_score(img, sat=None):
    """Abrupt line-to-line row-offset spread relative to in-row noise (smooth trends ignored)."""
    a = np.asarray(img, np.float64).copy()
    if sat is not None:
        a[sat] = np.nan
    with np.errstate(all="ignore"):
        rm = np.nanmedian(a, axis=1)
    resid = a - rm[:, None]
    noise = mad_sigma(resid)
    rm = np.where(np.isfinite(rm), rm, np.nanmedian(rm))
    hp = rm - ndi.median_filter(rm, size=9, mode="nearest")
    spread = mad_sigma(hp)
    return spread / noise if noise and np.isfinite(noise) else 0.0


# ====================================================================== audit
def audit(datasets, cfg: RunConfig):
    """Per-file audit table -> ``01_file_audit.csv``; fills ``Dataset.scan_nm``. Returns DataFrame."""
    import pandas as pd
    rows = []
    for ds in datasets:
        idx = [file_index(p) for p in ds.files]
        for p in ds.files:
            data, h, note, labs = load_ibw(p)
            m = frame_meta(note, h, data.shape)
            img, sat = current_image(data, "trace", cfg.sat_limit_A, labs)
            img2, sat2 = current_image(data, "retrace", cfg.sat_limit_A, labs)
            rows.append(dict(dataset=ds.id, name=ds.name, file=p.name, index=file_index(p),
                             shape="x".join(map(str, data.shape)), bias=m["bias"], size_nm=m["size_nm"],
                             i_min_nA=float(min(np.nanmin(img), np.nanmin(img2)) * 1e9),
                             i_max_nA=float(max(np.nanmax(img), np.nanmax(img2)) * 1e9),
                             sat_px=int(sat.sum() + sat2.sum()),
                             banding=banding_score(img, sat)))
        if rows:
            sizes = [r["size_nm"] for r in rows if r["dataset"] == ds.id]
            ds.scan_nm = float(np.nanmedian(sizes)) if sizes else float("nan")
        miss = sorted(set(range(min(idx), max(idx) + 1)) - set(idx)) if idx and None not in idx else []
        ds._missing = miss
    df = pd.DataFrame(rows)
    cfg.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.out / "01_file_audit.csv", index=False)
    return df


def audit_summary(datasets, df) -> str:
    lines = [f"{'id':>3} {'name':<24} {'n_ibw':>5} {'size_nm':>8} {'bias_range_V':>16} "
             f"{'|I|max_nA':>9} {'sat_px':>6} {'missing':>8}"]
    for ds in datasets:
        d = df[df.dataset == ds.id]
        imax = max(abs(d.i_min_nA.min()), abs(d.i_max_nA.max()))
        lines.append(f"{ds.id:>3} {ds.name[:24]:<24} {len(d):>5} {ds.scan_nm:>8.1f} "
                     f"{d.bias.min():>7.2f}..{d.bias.max():<6.2f} {imax:>9.2f} {int(d.sat_px.sum()):>6} "
                     f"{len(getattr(ds, '_missing', [])):>8}")
    return "\n".join(lines)


def sweep_direction(biases) -> int:
    """+1 for an ascending sweep (first bias < last), -1 for descending, 0 if undetermined."""
    b = np.asarray(biases, float)
    b = b[np.isfinite(b)]
    if b.size < 2 or b[0] == b[-1]:
        return 0
    return 1 if b[-1] > b[0] else -1


def destripe_demo(datasets, cfg: RunConfig, df=None):
    """Blind two-panel destripe check: picks (automatically) the most strongly banded scan at high
    |bias| from the dataset with the most banding, and shows raw / destriped. Saves
    ``01_destripe_check.png``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if df is None or df.empty:
        return None
    sel = df[df.bias.abs() >= 0.75 * df.bias.abs().max()]
    sel = sel if len(sel) else df
    # one pick per (up to) two distinct datasets: the highest banding score in each
    picks = []
    for did, g in sel.groupby("dataset"):
        picks.append(g.sort_values("banding", ascending=False).iloc[0])
    picks = sorted(picks, key=lambda r: -r.banding)[:2]
    fig, axs = plt.subplots(len(picks), 3, figsize=(12, 4 * len(picks)), squeeze=False)
    ds_by_id = {d.id: d for d in datasets}
    for r, row in zip(axs, picks):
        ds = ds_by_id[int(row.dataset)]
        p = next(q for q in ds.files if q.name == row.file)
        data, h, note, labs = load_ibw(p)
        raw, sat = current_image(data, "trace", cfg.sat_limit_A, labs)
        dp, corr, _, _ = destripe_hp(raw, sat, baseline="hp")
        rawv = np.where(sat, np.nan, raw) * 1e9
        for ax, im, ttl in zip(r, (rawv, dp * 1e9, corr),
                               ("raw", "high-pass destriped", "removed row offsets")):
            if ttl.startswith("removed"):
                ax.plot(corr * 1e9, np.arange(len(corr)))
                ax.invert_yaxis()
                ax.set_xlabel("offset (nA)")
                ax.set_ylabel("row")
            else:
                lo, hi = np.nanpercentile(im, [1, 99])
                ax.imshow(im, cmap="inferno", vmin=lo, vmax=hi)
                ax.set_xticks([])
                ax.set_yticks([])
            ax.set_title(f"{ds.name} {row.file}  {row.bias:+.2f} V: {ttl}", fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.out / "01_destripe_check.png", dpi=110)
    plt.close(fig)
    return picks

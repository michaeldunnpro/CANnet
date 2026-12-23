"""Training hours of big sunspot regions: strong plage and the surroundings of spots (2026-12-22).

The large active regions of 2006 and 2007 were mostly recorded with the G band binned 2 x 2 on the camera (0.107 arcsec per
pixel instead of 0.054). That still samples what the 0.5 m telescope resolves at 430 nm (0.18 arcsec), so `unbin` brings
the frames to the usual pixels by band-limited interpolation. `check` shows that nothing is lost for the network: test
hours binned on purpose and brought back give the same scores (region_net.py's nets, not retrained).

RASTERS lists spectro-polarimeter (SP) maps taken while the G band and Ca II H ran. From each map come one or more windows
of 55 arcsec, the ones with the most strong field OUTSIDE spots in the SP map (at most a third of a window is spot), each
an hour of its own in hours_extra.json, for training only. No prediction is looked at when choosing them.

    python beyond_afm/solar_magnetograms/active_hours.py fetch [--only 10930_a ...]
    python beyond_afm/solar_magnetograms/extra_hours.py register --only <hours>
    python beyond_afm/solar_magnetograms/pairs.py build --only <hours>
    python beyond_afm/solar_magnetograms/calcium.py fetch --only <hours>     (then build)
TEST_RASTERS is the test against SP maps: regions and days no net has seen (or only the nets of other folds), the window with the
most and the window with the least strong field of each map. These hours are marked "test" and never train.

    python beyond_afm/solar_magnetograms/active_hours.py check --folds 0     # -> out/.../binned_s0/, for evaluate.py
"""
import argparse
import datetime as dt
import fcntl
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import extra_hours  # noqa: E402
import more_hours as MH  # noqa: E402

RASTERS = {**extra_hours.RASTERS, **extra_hours.SPREAD_RASTERS, **extra_hours.BLUE_RASTERS, **extra_hours.TEST_RASTERS}
SIZE = 1024       # G pixels of 0.054 arcsec
MAX_SPOT = 0.33   # share of a window
MIN_STRONG = 0.2  # percent: |V| where it is above 1 % outside spots, averaged over the window
MAX_GAP = 200.0   # s between G frames
NEAR = 8.0        # minutes from the slit's pass over the window's middle


LISTS = {}


def unbin(c):
    """2 x 2 binned frames (..., h, w) on the pixels of an unbinned frame: band-limited interpolation, the blur of the bin divided out."""
    p = 16
    q = np.pad(c, [(0, 0)] * (c.ndim - 2) + [(p, p)] * 2, mode="symmetric")
    for ax in (-2, -1):
        n = q.shape[ax]
        k, f = n // 2, np.fft.fftfreq(n) / 2
        F = np.moveaxis(np.fft.fft(q, axis=ax), ax, -1) / (np.cos(np.pi * f) * np.exp(1j * np.pi * f))
        G = np.zeros(F.shape[:-1] + (2 * n,), complex)
        G[..., :k], G[..., -k + 1:] = F[..., :k], F[..., -k + 1:]
        q = np.moveaxis(np.fft.ifft(G, axis=-1).real * 2, -1, ax)
    return q[..., 2 * p:-2 * p, 2 * p:-2 * p].astype(np.float32)


def unbin_header(h):
    h = h.copy()
    for a in "12":
        h["CRPIX" + a] = 2 * h["CRPIX" + a] - 0.5
        h["CDELT" + a] = h["CDELT" + a] / 2
        h["NAXIS" + a] = 2 * h["NAXIS" + a]
    return h


def headers(urls):
    """The FITS headers of several files, over one connection."""
    from astropy.io import fits
    cmd = ["curl", "-s", "-m", "300"]
    for u in urls:
        cmd += ["-r", "0-28799", "-w", "\n@@END@@\n", u]
    out = subprocess.run(cmd, capture_output=True).stdout.decode("latin1").split("\n@@END@@\n")
    out += [""] * (len(urls) - len(out))
    return [fits.Header.fromstring(b.split("END" + " " * 77)[0] + "END" + " " * 77) if b.startswith("SIMPLE") else MH._hdr(u) for u, b in zip(urls, out)]


def g_frames(t0, t1, first=False):
    """[(time, name, url, header)] of the G-band frames between t0 and t1 (or only the first)."""
    out = []
    h = t0.replace(minute=0, second=0)
    while h <= t1:
        url = f"{MH.BASE}/{h:%Y/%m/%d}/FG/H{h:%H}00"
        if url not in LISTS:
            LISTS[url] = sorted(set(re.findall(r"FG[0-9_.]+\.fits", MH._ls(url))))
        near = [(t, n) for n in LISTS[url] for t in [dt.datetime.strptime(n[2:17], "%Y%m%d_%H%M%S")] if t0 <= t <= t1]
        for k in range(0, len(near), 12):
            for (t, n), H in zip(near[k:k + 12], headers([f"{url}/{n}" for _, n in near[k:k + 12]])):
                if H.get("WAVE") == "G band 4305":
                    out.append((t, n, url, H))
                    if first:
                        return out
        h += dt.timedelta(hours=1)
    return out


def windows(R, hv, hg, off, n, out=(), test=False):
    """Up to n corners (row, column; G pixels of 0.054 arcsec) of windows with the most strong field outside spots,
    not overlapping each other or those in `out`, which are kept.
    test: the one with the most and the one with the least, however weak."""
    Ic, V = R
    s = float(hv["CDELT1"])
    Ic = ndimage.gaussian_filter(Ic, 0.3 / s) / np.percentile(Ic[Ic > 0], 70)
    pct = np.abs(V) / np.maximum(Ic, 0.1) / json.loads((HERE / "scale.json").read_text())["sp_units_per_percent"]
    spot = ndimage.gaussian_filter(Ic, 0.5 / s) < 0.85
    w = SIZE * hg["CDELT1"]
    H, W = hg["NAXIS2"], hg["NAXIS1"]
    cand = []
    for y0 in range(0, H - SIZE + 1, 64):
        for x0 in range(0, W - SIZE + 1, 64):
            c = (x0 + 1 - hg["CRPIX1"]) * hg["CDELT1"] + hg["CRVAL1"] + off[1]
            r = (y0 + 1 - hg["CRPIX2"]) * hg["CDELT2"] + hg["CRVAL2"] + off[0]
            j, i = (c - hv["CRVAL1"]) / s, (r - hv["CRVAL2"]) / hv["CDELT2"]
            if i < 0 or j < 0 or i + w / hv["CDELT2"] > V.shape[0] or j + w / s > V.shape[1]:
                continue
            sl = (slice(int(i), int(i + w / hv["CDELT2"])), slice(int(j), int(j + w / s)))
            sp = spot[sl].mean()
            strong = (np.clip(pct[sl], 0, 5) * (pct[sl] > 1) * ~spot[sl]).mean()
            if sp <= (0.5 if test else MAX_SPOT) and (test or strong >= MIN_STRONG):
                cand.append((float(strong), float(sp), y0, x0))
    out = list(out)
    for c in sorted(cand, reverse=True):
        if test and out:
            break
        if len(out) < n and all(max(abs(c[2] - o[2]), abs(c[3] - o[3])) >= 0.85 * SIZE for o in out):
            out.append(c)
    if test and n > 1:
        out += [c for c in sorted(cand) if max(abs(c[2] - out[0][2]), abs(c[3] - out[0][3])) >= 0.85 * SIZE][:1]
    return out


def fetch(name, frames, n_win):
    from astropy.io import fits
    import magnetograms
    import sp_hours
    get = extra_hours.patient(MH)
    raster, grp = RASTERS[name]
    test = name in extra_hours.TEST_RASTERS
    wide = test or name in extra_hours.SPREAD_RASTERS or name in extra_hours.BLUE_RASTERS
    url = f"{sp_hours.L2}/{raster[:4]}/{raster[4:6]}/{raster[6:8]}/SP3D/{raster}/{raster}.fits"
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "map.fits"
        f.write_bytes(get(url))
        R, hv, xs, ys, t0, t1, tx = sp_hours.sp_map(f)
        span = (t1 - t0).total_seconds()
        mid = g_frames(t0 + (t1 - t0) / 2, t1, first=True)
        if not mid:
            raise RuntimeError("no G frames in the second half of the map")
        whole = {}

        def frame(g):
            if g[1] not in whole:
                with fits.open(io.BytesIO(get(f"{g[2]}/{g[1]}"))) as z:
                    a, h = z[0].data.astype(np.float32), z[0].header
                if h["CDELT1"] > 0.1:
                    a, h = unbin(a), unbin_header(h)
                whole[g[1]] = a, h
            return whole[g[1]]
        a, hg = frame(mid[0])
        fv, fg = Path(tmp) / "v.fits", Path(tmp) / "g.fits"
        fits.PrimaryHDU(R, hv).writeto(fv)
        fits.PrimaryHDU(a, hg).writeto(fg, output_verify="silentfix")
        off, z, edge = magnetograms.fit_offset_wide(fg, fv)
        print(f"{name}: map offset {off.round(1)} arcsec, match {z:.1f}{' AT THE EDGE' if edge else ''}", flush=True)
        reg = json.loads(extra_hours.REG.read_text())
        old = [reg[f"sp_{name}{k}"]["window"] for k in range(1, n_win + 1) if f"sp_{name}{k}" in reg]
        found = windows(R, hv, hg, off, n_win, [(0, 0, *w) for w in old], wide)
        if not found:
            print(f"{name}: no window fits the map", flush=True)
        for k, (strong, spot, y0, x0) in enumerate(found):
            role = f"sp_{name}{k + 1}"
            if k < len(old):
                continue
            xc = (x0 + SIZE / 2 + 0.5 - hg["CRPIX1"]) * hg["CDELT1"] + hg["CRVAL1"] + off[1]
            slit = t0 + dt.timedelta(seconds=float(np.interp(xc, xs, tx)) * span)
            near = dt.timedelta(minutes=NEAR)
            gs = g_frames(max(t0, slit - near), min(t1, slit + near))
            blue = name in extra_hours.BLUE_RASTERS  # its programmes are slow; both networks compared get the same frames
            if len(gs) < (2 if blue else 3) or np.median(np.diff([g[0].timestamp() for g in gs])) > (490 if blue else 330 if wide else MAX_GAP):
                print(f"{role}: left out, {len(gs)} G frames within {NEAR:.0f} minutes of the slit", flush=True)
                continue
            keep = sorted(np.argsort([abs((g[0] - slit).total_seconds()) for g in gs])[:frames])
            d = MH.DATA / role
            for q in "gv":
                (d / q).mkdir(parents=True, exist_ok=True)
            for i in keep:
                a, h = frame(gs[i])
                c = np.clip(np.round(a[y0:y0 + SIZE, x0:x0 + SIZE]), 0, 32767).astype(np.int16)
                fits.PrimaryHDU(c, MH._crop_hdr(h, y0, x0, SIZE, SIZE)).writeto(d / "g" / gs[i][1], overwrite=True, output_verify="silentfix")
            fits.PrimaryHDU(R, hv).writeto(d / "v" / f"SP{raster}.0.fits", overwrite=True)
            np.save(d / "slit_time.npy", tx * span)
            g0 = gs[keep[0]]
            entry = dict(day=f"{g0[0]:%Y/%m/%d}", hour=g0[0].hour, kind="SP", sun="active", n=len(keep), window=[int(y0), int(x0)], xcen=round(float(xc), 1),
                         ycen=round(float((y0 + SIZE / 2 + 0.5 - hg["CRPIX2"]) * hg["CDELT2"] + hg["CRVAL2"] + off[0]), 1), line="Fe I 6302", sp_map=url,
                         group=grp, binned=bool(mid[0][3]["CDELT1"] > 0.1), map_offset=[round(float(q), 2) for q in off],
                         note=f"SP level-2 V amplitude as the label, raster {raster}; active_hours.py", **(dict(test=True) if test else {}))
            with open(tempfile.gettempdir() + "/hours_extra.lock", "w") as lock:  # two fetches may run side by side
                fcntl.flock(lock, fcntl.LOCK_EX)
                reg = json.loads(extra_hours.REG.read_text())
                reg[role] = entry
                extra_hours.REG.write_text(json.dumps(reg, indent=1))
            print(f"{role}: {len(keep)} G frames, centre ({entry['xcen']:.0f}, {entry['ycen']:.0f}), strong field {strong:.2f} % mean, spot {spot:.2f}", flush=True)


def check(o, seed):
    """Predict fold o's test hours from G frames binned 2 x 2 and brought back by `unbin`."""
    import common as C
    import region_net
    import torch
    torch.set_num_threads(1)
    ck = torch.load(C.OUT / f"calcium_s{seed}" / f"fold{o}.pt", weights_only=False)
    net = region_net.RegionNet(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    plain = C.load

    def load(h, cal=True):
        d = plain(h, cal)
        g = d["g"]
        d["g"] = unbin(g.reshape(*g.shape[:-2], g.shape[-2] // 2, 2, g.shape[-1] // 2, 2).mean((-3, -1)))
        return d
    C.load = load
    out = C.OUT / f"binned_s{seed}"
    out.mkdir(exist_ok=True)
    for h in C.folds()[o]:
        region_net.predict(net, h, o, out, "calcium")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "check"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--folds", type=int, nargs="*", default=range(6))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "check":
        for o in a.folds:
            check(o, a.seed)
        return
    have = {k for k in json.loads(extra_hours.REG.read_text())}
    for r in a.only or RASTERS:
        if f"sp_{r}{a.windows}" in have:
            continue
        try:
            fetch(r, a.frames, a.windows)
        except (Exception, SystemExit) as e:
            print(f"{r}: FAILED, {e!r}", flush=True)


if __name__ == "__main__":
    main()

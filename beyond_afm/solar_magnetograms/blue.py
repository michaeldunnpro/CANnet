"""The blue continuum (4504 A) of the same camera, lined up with the G band, for the hours that have it.

The G band and the blue continuum show the same granules, but magnetic elements brighten more in the G band, where hot gas
thins out the CH molecule. So the difference between the two marks magnetic field where brightness alone cannot tell.

    python beyond_afm/solar_magnetograms/blue.py fetch [--only hours]    # raw frames, cut to the window, data/blue/<hour>/
    python beyond_afm/solar_magnetograms/blue.py build [--only hours]    # data/blue/<hour>.npz

fetch takes, for each G frame that pairs.py kept, the nearest blue frame within 3 minutes (mostly 3 to 10 s away). build puts
them on the grid of the magnetograms, one whole-pixel offset per hour from the granulation of all its frames. No magnetogram
is used, neither for the offset nor for the unit (1 = the frame's median outside spots).
"""
import argparse
import io
import json
import re
import subprocess
import sys
import time
from datetime import timedelta
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import calcium as K  # noqa: E402
import common as C  # noqa: E402
from sp_scale import get  # noqa: E402

WAVE = "blue cont 4504"
OUT = HERE.parent / "data" / "blue"
MAX_DT = 180.0
SEARCH = 16   # G pixels
PAD = 40      # pixels kept around the window
MIN_Z = 8.0   # how far the match of the granulation must stand out


def waves(urls):
    """{url: filter}, all headers over one connection."""
    out = {}
    for k in range(6):
        todo = [u for u in urls if u not in out]
        if not todo:
            break
        time.sleep(4 * k)
        cmd = ["curl", "-s", "-m", "300"]
        for u in todo:
            cmd += ["-r", "0-11519", "-w", "\n@@END@@\n", u]
        for u, b in zip(todo, subprocess.run(cmd, capture_output=True).stdout.decode("latin1").split("\n@@END@@\n")):
            m = re.search(r"WAVE    = '([^']*)'", b)
            if m:
                out[u] = m[1].strip()
    return out


def fetch_one(h):
    from astropy.io import fits
    d = OUT / h
    d.mkdir(parents=True, exist_ok=True)
    lists, seen, pick = {}, {}, []
    for f in K.g_frames(h):
        t = K.stamp(f.name)
        cand = []
        for q in {(t + timedelta(seconds=s)).strftime("%Y/%m/%d/FG/H%H00") for s in (-MAX_DT, 0, MAX_DT)}:
            if q not in lists:
                lists[q] = sorted(set(re.findall(r"FG[0-9_.]+\.fits", get(f"{K.BASE}/{q}/").decode("latin1"))))
            cand += [(abs((K.stamp(n) - t).total_seconds()), f"{K.BASE}/{q}/{n}") for n in lists[q]]
        cand = sorted(c for c in cand if c[0] <= MAX_DT)
        got = None
        for k in range(0, len(cand), 8):
            part = [u for _, u in cand[k:k + 8]]
            seen.update(waves([u for u in part if u not in seen]))
            got = next((u for u in part if seen.get(u) == WAVE), None)
            if got:
                break
        if got is None and not pick and len(cand):  # the hour's programme has no blue: do not search every frame
            return h, 0, len(K.g_frames(h))
        if got and not (d / Path(got).name).exists():
            with fits.open(io.BytesIO(get(got))) as z:
                a, hb = z[0].data, z[0].header
                hg = fits.getheader(f)
                x = [(hg["CRVAL1"] + (c - hg["CRPIX1"]) * hg["CDELT1"] - hb["CRVAL1"]) / hb["CDELT1"] + hb["CRPIX1"] - 1 for c in (1, hg["NAXIS1"])]
                y = [(hg["CRVAL2"] + (c - hg["CRPIX2"]) * hg["CDELT2"] - hb["CRVAL2"]) / hb["CDELT2"] + hb["CRPIX2"] - 1 for c in (1, hg["NAXIS2"])]
                x0, y0 = max(0, int(x[0]) - PAD), max(0, int(y[0]) - PAD)
                c = a[y0:max(0, int(y[1]) + PAD), x0:max(0, int(x[1]) + PAD)].copy()
                hb = hb.copy()
                hb["CRPIX1"] -= x0
                hb["CRPIX2"] -= y0
                t2 = d / (Path(got).name + ".part")
                fits.PrimaryHDU(c, hb).writeto(t2, output_verify="silentfix", overwrite=True)
                t2.replace(d / Path(got).name)
        pick.append(Path(got).name if got else None)
    (d / "pick.json").write_text(json.dumps(pick))
    return h, sum(p is not None for p in pick), len(pick)


def cmd_fetch(a):
    done = lambda h: (OUT / h / "pick.json").exists() or (OUT / h / "none").exists()  # noqa: E731
    for h, k, n in ThreadPool(a.jobs).imap_unordered(fetch_one, [h for h in a.only or everything() if not done(h)]):
        if not k:
            (OUT / h / "none").touch()
        print(f"{h}: blue continuum for {k} of {n} frames", flush=True)


def everything():
    return C.hours() + C.extra_hours() + [h for h, _ in C.sp_tests()]


def align(pairs):
    """One whole-pixel shift for all (G, blue on the G grid) pairs, and how far its peak stands out."""
    F = 0
    for g, b in pairs:
        H, W = g.shape
        q = []
        for z in (g, np.where(np.isfinite(b), b, np.nanmedian(b))):
            z = ndimage.gaussian_filter(z, 1.5) - ndimage.gaussian_filter(z, 12)
            z = np.clip(z, *np.percentile(z, [2, 98]))
            q.append(np.fft.rfft2(z - z.mean()))
        x = np.fft.fftshift(np.fft.irfft2(q[0] * np.conj(q[1]), (H, W)))
        F = F + x / x.std()
    F /= len(pairs)
    s = (slice(H // 2 - SEARCH, H // 2 + SEARCH + 1), slice(W // 2 - SEARCH, W // 2 + SEARCH + 1))
    k = np.unravel_index(F[s].argmax(), F[s].shape)
    return (int(k[0]) - SEARCH, int(k[1]) - SEARCH), float(F[s].max())


def build_one(h):
    from astropy.io import fits
    d = C.load(h)
    pick = json.loads((OUT / h / "pick.json").read_text())
    n, _, H, W = d["g"].shape
    A, gap = {}, []
    for i, (f, p) in enumerate(zip(K.g_frames(h), pick)):
        if p:
            with fits.open(OUT / h / p) as z:
                A[i] = K.on_grid(z[0].data.astype(np.float32), z[0].header, fits.getheader(f), (H, W))
            gap.append(abs((K.stamp(p) - K.stamp(f.name)).total_seconds()))
    sh, z = align([(d["g"][i, 1].astype(np.float32), a) for i, a in A.items()])
    out, ok = np.ones((n, H // 2, W // 2), np.float32), np.zeros((n, H // 2, W // 2), bool)
    for i, a in A.items():
        q = ndimage.shift(a, sh, order=0, mode="constant", cval=np.nan).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        ok[i] = np.isfinite(q)
        out[i] = np.where(ok[i], q / np.median(q[ok[i] & ~d["spot"]]), 1)
    good = z >= MIN_Z and max(map(abs, sh)) < SEARCH
    np.savez(OUT / f"{h}.npz", blue=out.astype(np.float16), ok=ok & good, shift=np.array(sh), z=z)
    g = d["g"][:, 1].astype(np.float32).reshape(n, H // 2, 2, W // 2, 2).mean((2, 4))
    r = np.mean([np.corrcoef(g[i][ok[i] & ~d["spot"]], out[i][ok[i] & ~d["spot"]])[0, 1] for i in A])
    return f"{h}: {len(A)} of {n} frames, {np.median(gap):.0f} s apart, offset {sh}, match {z:.1f}, correlation with the G band {r:.3f}{'' if good else ' LEFT OUT'}"


def cmd_build(a):
    for h in a.only or everything():
        if (OUT / h / "pick.json").exists():
            print(build_one(h), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "build"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--jobs", type=int, default=2, help="the archive refuses more than two or three at once")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

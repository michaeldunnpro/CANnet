# Synthetic training data

The U-Nets never see a hand-drawn label. They learn from synthetic images built from real spots
and real spot-free backgrounds. These are labelled by the **half-max contour**: the contour at 50 %
of the spot's depth, measured from the local off-spot baseline of a lightly smoothed,
line-flattened image. The same rule sorts the real spots, so the nets learn this border and no
other.

```bash
python synthetic/sort_spots.py 1 2 3 4                                  # 1. library of spots + backgrounds
python synthetic/make_synthetic.py --n 2000 --sweep 3 --include D1,D3   # 2. training stacks
python synthetic/make_synthetic.py --n 200 --sweep 3 --include D2,D4 --seed 1 --out out/train/synthetic/val_sweep
```

`python afm.py train` runs both steps for you. It takes training stacks from the folders in
`training/` and validation stacks from the folders in `datasets/`. Everything goes to
`out/train/synthetic/` (see [out/README.md](../out/README.md)). Both scripts take `--help`.

## 1. Find and sort the real spots (`sort_spots.py`, helpers in `common.py`)

Each image is the average of Trace, Retrace and both frames at one bias (`--per-frame` keeps
the frames separate).

- **Flatten:** subtract a per-line offset (a plane only for the 10 nm zooms). Then detect, mask
  the spots and refit, 3 times over.
- **Detect:** smooth by ¼ of the expected spot FWHM (9 nm, or 40 % of a zoom frame). Keep local
  maxima of *both* signs above 5 × noise (2.5 for zooms). Drop maxima at the scan turn-around
  columns and any within 0.9 FWHM of a stronger one. At most 6 spots (1 for zooms).
- **Half-max region:** the connected area above 50 % of the depth, measured from the median of a
  ring 1.25–3 FWHM away, with holes filled.
- **Good or bad:** a spot is good only if it passes every check. The thresholds were tuned by eye
  and each has a flag.

| Check | Bad label | Default |
|---|---|---|
| Depth / noise of the smoothed image | `weak` | ≥ 8 |
| Border jitter (noise / gradient at the border) / radius | `fuzzy_border` | ≤ 0.15 |
| Region cut by the frame edge | `edge` | not allowed |
| Reach from the peak | `leaks` | ≤ 1.6 FWHM |
| Area / convex-hull area | `irregular` | ≥ 0.85 |
| IoU of the Trace and Retrace regions | `trace_retrace_disagree` | ≥ 0.6 |
| Opposite-sign ring / depth | `ring` | ≤ 0.3 |
| Distance to the nearest other spot | `crowded` | ≥ 1.5 FWHM |
| Equivalent diameter | `tiny` | ≥ 6 px |

- **Templates:** each good spot is cut out at about 2.6 core radii, sign-corrected and divided
  by its depth.
- **Backgrounds:** each image with every spot seen anywhere in its sweep masked and the rows
  in-painted (a faint spot is often missed in one image). Images more than 30 % masked are
  skipped, which rules out the 10 nm zooms.

On Datasets 1–4 the sorter finds 146 spots, 97 of them good: 41 in D1, 46 in D2, 10 in D3 and
none in D4 (its spot is always cut by the edge). Spots between about −0.6 and −1.8 V are too
faint to detect.

## 2. Paste (`make_synthetic.py --sweep 3`)

Each example is a stack of 3 frames (bias − 0.1 V, bias, bias + 0.1 V):

- **Background:** a real background and its neighbouring-bias backgrounds, cropped and flipped
  alike (never transposed: the streaks run along the fast axis), plus random line offsets,
  streak bursts and white noise.
- **Spots:** 1–4 per image, half real and half parametric.
  - **Real:** a good template, rescaled, rotated, mirrored and stretched by up to 15 %.
  - **Parametric:** an ellipse with 2-, 3- and 4-fold border ripples and a super-Gaussian profile
    2^(−r^p), which is exactly 0.5 on the border. 10 % of them get an opposite-sign ring.
- **Size and depth:** diameters are log-uniform from 0.7 × the smallest to 1.3 × the largest good
  spot (about 9–115 px). Depths run from 1 to 1.2 × the deepest good spot, in units of pixel
  noise. Polarity is random, 15 % of spots may be cut by the edge, and spots never overlap.
- **Neighbouring frames:** the same spots, with their depth jittered (× e^N(0, 0.3)), vanishing
  10 % of the time, and shifted by up to 1 px.
- **Labels:** from each spot's noise-free profile. The **core** is the half-max region. The
  **halo** (`--halo-level`, default 0.1) is the solid region where the profile is ≥ 10 % of its
  peak. Halos do not change the images or core labels.

Images are stored in units of the background pixel noise. To load them:

```python
import numpy as np
d = np.load("out/train/synthetic/train_sweep/shard_000.npz")
x, s = d["images"], d["stacks"]    # centre frame (N, H, W); 3-frame stacks (N, 3, H, W)
y, h = d["labels"], d["halos"]     # y == k: core of spot k; h == k: its halo
```

## Checks and caveats

- On spots deeper than 8 × noise, the sorter's half-max region matches the generated label
  with a median IoU of 0.95 for parametric spots and 0.86 for real templates (they keep some
  noise and a shallow shoulder).
- The real 10 % contour lies at 2.6–3.1 half-max radii, but templates are cut at about 2.6, so
  halos of real-template spots are somewhat too small.
- The four datasets hold only about three physical defects, so hold out by dataset
  (`--include`, `--exclude`), never by random image.
- Backgrounds come only from the 86 nm scans (D1, D2). Zoom spots (D3) are used as templates,
  rescaled.
- The −2 V regime (dark core, bright ring) is covered only by the parametric ring option and a
  few real −2 V spots.

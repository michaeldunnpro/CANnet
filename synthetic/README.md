# Synthetic training data for spot segmentation

Two scripts that turn a set of `.ibw` current images into a labelled synthetic training set
for segmenting the dark current spots (shape, extent and border).

The border is the **half-max contour**: the contour at 50 % of the spot depth, measured from
the local off-spot baseline of a lightly smoothed, line-flattened image. Real spots are sorted
with this definition and synthetic spots are labelled with it, so a model trained on the
synthetic set learns this border and not a different one.

```bash
pip install -r requirements.txt

# 1. Sort spots into good / bad and build the library of cut-outs and backgrounds
python synthetic/sort_spots.py 1 2 3 4            # dataset numbers, folders or .ibw files

# 2. Generate synthetic images with known half-max masks
python synthetic/make_synthetic.py --n 2000

# Hold out datasets for validation (spots and backgrounds from the rest only)
python synthetic/make_synthetic.py --n 2000 --exclude D2 --out out/train/synthetic/train_noD2
```

Everything is written to `out/train/synthetic/` (git-ignored). Both scripts take `--help`.

## 1. Sorter: `sort_spots.py`

By default each image is the average of Trace, Retrace and both frames taken at one bias,
which is the cleanest input found so far (`--per-frame` keeps every frame separate). For each
image it flattens the image (plane plus per-line offsets fitted with the spots masked), detects
spots of both polarities, and measures each spot's half-max region. A spot is **good** only if
it passes every check below. The thresholds are guesses tuned by eye on datasets 1 to 4, and
each one has an option to change it.

| Check | Bad label | Default |
|---|---|---|
| Depth / noise of the smoothed image | `weak` | at least 8 |
| Border position uncertainty (noise / gradient at the border) relative to the spot radius | `fuzzy_border` | at most 0.15 |
| Half-max region cut by the frame edge | `edge` | not allowed |
| Region reaches far from the peak (leaks into the background) | `leaks` | at most 1.6 x FWHM guess |
| Area / convex-hull area | `irregular` | at least 0.85 |
| IoU of the regions found in Trace and Retrace separately | `trace_retrace_disagree` | at least 0.6 |
| Opposite-sign ring around the spot, relative to the depth | `ring` | at most 0.3 |
| Distance to the nearest other spot | `crowded` | at least 1.5 x FWHM guess |
| Equivalent diameter | `tiny` | at least 6 px |

Outputs in `out/train/synthetic/library/`:

- `spots.csv`: one row per spot with every metric, `good` and the reasons it failed
- `spots/<id>.npz`: the cut-out, sign-corrected and divided by the depth (`patch` unsmoothed,
  `template` smoothed), its half-max `mask`, and metadata
- `backgrounds/<image>.npz`: flattened images with every spot masked and in-painted. Spots
  are masked at every position where one was found anywhere in that sweep, because a faint
  spot is often missed in a single image. Images that would be more than 30 % masked are
  skipped, which rules out the 10 nm zooms.
- `sheet_good.png`, `sheet_bad.png`, `overview_<dataset>.png`: contact sheets and per-dataset
  overviews with the half-max borders (green for good, red for bad)

On datasets 1 to 4 the sorter finds 146 spots, of which 97 are good: 41 in D1, 46 in D2, 10 in D3
and none in D4. The D4 spot is always cut by the frame edge. Bad spots are mostly the frames
near 0 V, the faint zoom frames, and frames where Trace and Retrace disagree. Spots between about
-0.6 and -1.8 V are too faint to detect at all, and the ring-shaped zoom spots at -2 V are not
detected either.

## 2. Generator: `make_synthetic.py`

Each image is built in four steps:

1. Take a real background, with a random crop and flips. It is never transposed, because the
   streaks run along the fast-scan axis.
2. Sometimes add extra per-line offsets, a few large streak bursts, and white noise.
3. Paste 1 to 4 spots, each one of these two kinds:
   - **real**: a good spot from the library, rescaled, rotated, mirrored and stretched by up to
     15 %
   - **parametric**: an ellipse with 2-, 3- and 4-fold border ripples and a super-Gaussian profile
     (2^(-r^p), which is exactly 0.5 on the border). About 10 % of these get an opposite-sign ring.
4. Set each spot's depth at random from 1 to about 30 times the background pixel noise
   (log-uniform), and its polarity at random. About 15 % of spots may be cut by the image edge.
   Spots do not overlap.

Labels are the half-max regions of the noise-free spot profiles, as an instance map
(0 = background, k = spot k). Images are stored in units of the background pixel noise.

Halo labels (`--halo-level`, default 0.1; 0 turns them off) mark the wider region around each
spot where its noise-free profile is still at least 10 % of its peak, i.e. the current is less
than 90 % of the way back to the background. Each halo is one solid region that contains the core
(holes filled, so a ring around the core is included). Placement still looks only at the cores, so
the images and core labels are the same as without halos (checked: identical arrays for the
2000 + 300 images of the unet_lite study); neighbouring halos may touch. Real-spot templates are
cut out at about 2.6 core radii and tapered to zero from 1.4 times the core's reach, so their
halos are limited by the cut-out at about 2 core radii; on the real data (azimuthal mean around
the two defects in Dataset 1 and 2, +0.6 to +2 V) the 10 % contour lies at 2.6–3.1 half-max
radii.

### Zoom-style images (`--zoom-fraction`)

In the 10 nm close-ups (Datasets 3 and 4) one defect fills most of the 256 px frame (about
250 px across at half max) and runs off its edges. The flattening for zooms
(`common.flatten_and_detect`: a plane, then per-line offsets fitted outside a 4 nm disk around
the detected spot) then takes the spot's tails for background, so the flattened spot looks about
half as wide as it is, and a model trained only on spots of 9-115 px pasted onto flat backgrounds
never sees this. With `--zoom-fraction f`, a fraction f of the images is made like a zoom
instead:

1. Real backgrounds of three neighbouring biases (same crop and flips), at their own pixel scale:
   the pixel noise of the zooms has the same texture as that of the 86 nm frames (along the fast
   axis, correlation -0.42 at 1 px and +0.24 at 3 px in both). Half of them lose part of their slow
   texture (`--zoom-highpass`), because zoom backgrounds are closer to plain pixel noise, and 60 %
   get an atomic lattice (`--zoom-lattice`; period 6.5-10 px and std 0.05-1 x pixel noise, as
   measured in the D3/D4 frames).
2. One big spot, half-max diameter 0.25-1.1 x the frame (`--zoom-diam`), centred anywhere such
   that at least 30 % of it is inside the frame and at least 10 % of the frame is outside it.
   It is a parametric spot drawn straight on the frame grid with long tails (2^(-r^p) with p
   1.0-2.5, `--zoom-tail`; the real tails reach 10 % at 2.6-3.1 half-max radii, p about 1.1-1.3),
   or (30 %, `--zoom-real-fraction`) a real template blown up, using only templates no wider than
   a quarter of the frame (the wider ones were cut from zooms and are already flattened). Depth up
   to twice the usual maximum (`--zoom-depth-scale`). Sometimes (`--zoom-extra`, 20 %) 1-2 small
   spots as well.
3. Scan-line offsets and a tilted plane (`--zoom-tilt`, up to 20 x pixel noise), then each frame
   is flattened by `flatten_and_detect` as a 10 nm zoom, exactly like a real one.
4. Labels stay the half-max regions (and halos) of the clean spots, so the model learns the spot's
   real extent rather than what is left of it. If the flattening leaves less than
   `--zoom-min-contrast` (1 x pixel noise) between the inside and the outside of the big spot, the
   spot is made deeper (up to 3 times) so that no label marks a spot that the flattening erased.

Zoom-style images draw from their own random generator, so the other images are exactly the same
as without them (checked: identical arrays and meta for `--zoom-fraction 0`). Each takes about
0.3 s to make. `python afm.py train --zoom` makes 500 of them (`--n-zoom`, `N_ZOOM`; D2 held out)
in `out/train/synthetic/train_zoom/` plus 100 from D2 in `val_zoom/`, and fine-tunes the bundled
models on them into the zoom pair that `afm.py run` and `afm.py map` use for close-up scans
(`unet/README.md`, "Zoom model", with the results). Mixing them into the normal training set
(`python afm.py train --n-zoom 500`) works too but makes the 86 nm spots too big, so it is off by
default.

Outputs in `out/train/synthetic/train/`:

- `shard_NNN.npz` containing `images` (N, H, W) float32, `labels` (N, H, W) uint8 (half-max
  cores) and `halos` (N, H, W) uint8 (the same spot numbers out to `--halo-level`)
- `meta.jsonl`: per image, the background used and, for every spot, its kind, source spot,
  diameter, depth, polarity, centre and shape parameters
- `preview.png`: examples with their label borders

Loading for training:

```python
import numpy as np
d = np.load("out/train/synthetic/train/shard_000.npz")
x, y = d["images"], d["labels"]  # y > 0 is the spot mask; y == k is spot k
h = d["halos"]                       # h == k is spot k's halo (it contains y == k)
```

### Sanity check

On a test set I ran the sorter's half-max measurement on synthetic spots deeper than 8 times the
pixel noise and compared it with the generated labels. The median IoU was 0.95 for parametric
spots and 0.86 for real-template spots. Real templates match a little less well because each
template still carries some of its original noise and a shallow shoulder around the core.

### Caveats

- All four datasets contain only about three physical defects, so hold out by dataset with
  `--include` and `--exclude`, not by random image.
- Backgrounds come only from the 86 nm scans (D1, D2), also for the zoom-style images. The zoom
  spots (D3) are still used as templates, rescaled, in the ordinary images.
- Spots at strongly negative bias (core plus ring) are only covered by the parametric ring
  option and a few -2 V real spots. Their label is the core's half-max region, with holes filled.

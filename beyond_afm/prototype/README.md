# Synthetic-only prototypes: dusty plasma, calcium sparks, solar bright points (2026-12-19)

The same pipeline as for C-AFM and the colloids (core U-Net on frames t-1, t, t+1, then the
small accept/reject CNN), with `unet/train.py` and `reject/cascade.py` unchanged. Only a data
generator is new for each field. No real data was used: none of these fields has a public
dataset reachable from the cloud session we ran in (Zenodo, MAST and the solar archives are blocked
there), so these are prototypes to show the pipeline transfers and where it helps, not results.

    python beyond_afm/prototype/run_domain.py dusty_plasma          # ~45 min on 4 CPU threads
    python beyond_afm/prototype/run_domain.py calcium_sparks        # ~20 min
    python beyond_afm/prototype/run_domain.py solar_bright_points   # ~20 min
    python beyond_afm/prototype/preview.py <domain> out.png         # look at the synthetic data

Each run writes 2,000 training, 200 validation, 3,000 classifier and 300 test tiles to
`out/beyond_afm/<domain>/synthetic/`, trains the U-Net (20 epochs) and the classifier, and scores
both on the 300 unseen test tiles (`synth_eval.csv`, `synth_eval_best.csv`, `<domain>_prototype.png`).

## The three generators (`<domain>/synth.py`)

| | Real spots | Distractors (not labelled) | Native px, U-Net grid |
|---|---|---|---|
| **Dusty plasma** | particles in the laser sheet (within one half-width of its plane), 2D crystal or liquid, spacing 6-12 px | out-of-sheet particles (dimmer), hot pixels, electrode reflection band, fast particles streaking | camera px, 2x upsampled |
| **Ca2+ sparks** | sparks that start or peak in frame t with dF/F0 >= 0.3 (rise 10 ms, decay 20-40 ms, FWHM ~2 um; 10 ms frames, 0.25 um px) | static bright mitochondria / nucleus, striations, cell edge, slow Ca2+ waves, long-lived embers, decaying old sparks; photon shot noise at 15-70 counts | 1x |
| **Solar bright points** | magnetic bright points in intergranular lanes (G-band, 0.05 arcsec px) | granules and lanes, small bright granule fragments in the lanes, PSF blur | 2x |

![examples](figs/dusty_plasma_examples.png)
![examples](figs/calcium_sparks_examples.png)
![examples](figs/solar_bright_points_examples.png)

## Scores on unseen synthetic tiles

Recall of the true spots (one-to-one, within max(1.5 px, spot sigma)) at a budget of false
detections per tile. The classical baseline is a Laplacian-of-Gaussian blob detector at 3 scales
around the spot size with 3 threshold rules (one global value, per-tile noise units, relative to
the tile's brightest spots); at every budget the best of those 9 counts, so it is an optimistic
hand-tuned classical detector. For Ca2+ sparks the LoG also runs on dF/F0 computed with the TRUE
resting fluorescence F0, which a real analysis only estimates from a long recording.

| | false / tile | U-Net + classifier | U-Net alone | best LoG |
|---|---|---|---|---|
| Dusty plasma (5,931 particles) | 1.0 / 0.5 / 0.1 | 0.94 / **0.92** / 0.61 | 0.94 / 0.91 / never | 0.84 / 0.68 / 0.25 |
| Ca2+ sparks (311 sparks) | 1.0 / 0.5 / 0.1 | 0.78 / 0.78 / **0.77** | 0.80 / **0.80** / 0.76 | raw 0.45 / 0.32 / 0.13; true-F0 dF/F0 0.62 / 0.43 / 0.15 |
| Solar bright points (605 MBPs) | 1.0 / 0.5 / 0.1 | 0.86 / 0.86 / 0.85 | **0.87** / **0.87** / 0.85 | 0.42 / 0.39 / 0.28 |

Position error of matched detections (at 0.5 false per tile): dusty plasma 0.13 px vs 0.41 for
LoG, Ca2+ sparks 0.50 vs 0.60, solar 0.27 vs 0.49.

![dusty plasma](figs/dusty_plasma_prototype.png)
![calcium sparks](figs/calcium_sparks_prototype.png)
![solar bright points](figs/solar_bright_points_prototype.png)

## What this says

- **Dusty plasma:** the hard part is telling in-sheet from out-of-sheet particles when the
  absolute brightness changes from tile to tile. The U-Net learns that from context; a LoG needs a
  per-recording threshold and still trails by 0.24 recall at 0.5 false per tile. Positions are
  sub-pixel (0.13 px), better than for the colloids, because these spots are clean Gaussians.
- **Ca2+ sparks:** the three-frame input is the point. The U-Net separates a new spark from static
  bright structures without any F0, and beats a LoG that is given the true F0. It never makes more
  than ~0.15 false marks per tile, but misses 20 % of sparks: mostly the faintest (most sparks
  here are below 8 x photon noise) and ones that started just before frame t-1.
- **Solar bright points:** granule fragments in the lanes fool the LoG at every threshold
  (recall stays near 0.4); the U-Net uses shape and lane context and holds 0.85 recall at 0.1.
- **The classifier** adds nothing in these three (trained the same way: validation AUC 0.94
  dusty plasma, 0.91 sparks, 0.97 bright points). The U-Net alone makes few false marks on these generators, except near
  the in-sheet boundary for dusty plasma, where the classifier extends the curve to low false
  rates. It helped on C-AFM because the false marks there were bright background features that
  look spot-like to the U-Net.

## Real data: solar bright points on Hinode G band

See [../solar_bright_points/README.md](../solar_bright_points/README.md): on 30 real Hinode
frames the synthetic-trained U-Net does no better than the LoG (35 % vs 36-38 % of detections
bright in the simultaneous Ca II H image, 15 % for random points). The synthetic lead did not
transfer.

## Caveats

- Synthetic only, one seed each, and the test tiles come from the same generator the U-Net learned
  from. The gap to the LoG is an upper bound on what real data would show.
- The baselines are a generic LoG, not each field's own tools (SparkMaster-style F0 estimation for
  sparks, MLT / rank-order segmentation for bright points, AIPR or the compact U-Net for dusty
  plasma, and a U-Net for sparks already exists: Dotti et al. 2024, Cell Calcium).
- The next step for each is real data: a dusty-plasma recording (e.g. the data behind
  arXiv:1911.01000), confocal spark recordings with manual annotations, or Hinode/SOT G-band
  series. These need a session that can reach Zenodo, MAST, the JSOC / Hinode archives or similar.

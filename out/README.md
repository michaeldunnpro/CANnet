# Output files

Everything the scripts write goes here, and only this README is tracked by git.
`<dataset>` is the dataset's folder name with spaces as underscores (`Dataset 2` → `Dataset_2`).
Lengths are in nm, currents in nA, biases in V, and x is the fast-scan axis. `python afm.py clean`
deletes the results (see `python afm.py` for options).

```
out/
├── <dataset>/                  python afm.py run
│   ├── quant/                  spots.csv, background.csv, tracks.csv
│   └── images/                 one figure per bias, overview_<source>.png
├── defect_map/<D1+D2>/         python afm.py map
│   ├── quant/                  frames, spots, defects, visible_regions, true_area_current (.csv), maps.npz, ...
│   └── images/                 drift, atlas, overlays (.png, .gif), true_area_current, evidence
└── train/                      python afm.py train
    ├── synthetic/              library/, train_sweep/, val_sweep/
    └── unet[_halo]_k3_fp0_s<seed>/   weights.pt, weights.npz, last.pt, log.csv, curves.png, summary.json
```

## `<dataset>/` (from `afm.py run`)

### `quant/spots.csv`

One row per U-Net spot per bias image.

| Column | Meaning |
|---|---|
| `image`, `source`, `bias` | image name (`D2_-1.70V`), dataset tag, bias |
| `track_id` | defect the spot belongs to (0 = not a defect). A defect that comes out split has several rows in one image. |
| `x_nm`, `y_nm` | centroid of the spot region |
| `area_nm2`, `eq_diam_nm` | region area, and the diameter of a circle with that area |
| `halo_eq_diam_nm` | the same for the halo around the spot (spots that share a halo share its size) |
| `mean_current_nA`, `unc_total_nA` | mean current inside the region and its 1σ uncertainty |
| `background_nA`, `unc_total_background_nA` | that image's background current (as in `background.csv`) |
| `joint` | only with `--joint`: 1 = added because the neighbouring biases back it up (its size is not reliable) |

### `quant/background.csv`

One row per bias image, including images without spots.

| Column | Meaning |
|---|---|
| `image`, `source`, `bias` | as above |
| `n_spots`, `n_rejected` | spots kept; core regions dropped for lack of halo support |
| `background_nA`, `unc_total_background_nA` | mean current outside every spot (grown by 3 px) and every halo, with its 1σ uncertainty |
| `background_frac` | fraction of the image that the background covers |

### `quant/tracks.csv`

One row per track (defect).

| Column | Meaning |
|---|---|
| `source`, `track_id` | dataset tag and track |
| `n_spots`, `n_images` | spot rows on the track, and images it appears in |
| `bias_min`, `bias_max` | bias range it was detected over |
| `x_nm`, `y_nm`, `eq_diam_nm` | median position and size |

### `images/`

- **`<image>.png`** (one per bias) shows three panels: the flattened current, the core
  probability with the halos, and the overlay. In the overlay, cyan is a kept spot, white dashed
  a halo, and orange a spot rejected for lack of halo support. Green dashed and red dotted are
  the classical half-max regions (good and bad).
- **`overview_<source>.png`** shows the overlay for every bias on one sheet.

## `defect_map/<Dataset_1+Dataset_2>/` (from `afm.py map`)

Coordinates are either per frame, or in *sample coordinates*: the frame coordinates of the
session's first frame. To place a sample position on frame *i*, add that frame's `shift_x_nm`
and `shift_y_nm`. How the map works is in [defect_map/README.md](../defect_map/README.md).

### `quant/` (CSV)

| File | One row per | Contents |
|---|---|---|
| `frames.csv` | frame | time, bias, scan direction; drift `drift_x/y_nm` with bootstrap sd; `shift_x/y_nm` (drift plus the down-scan offset); defects seen |
| `spots.csv` | U-Net spot | frame position; `defect` (empty if not a defect); `x/y_sample_nm`; `apparent_offset_x/y_nm` from the fitted centre; `used_for_drift` |
| `defects.csv` | defect | sample position; diameter, area and centroid of the core, true area and union; per-dataset diameters and their IoU between datasets |
| `visible_regions.csv` | defect × dataset × bias | whether a frame at this bias sees the defect; frame counts; polarity; peak and mean probability; region diameter, offset from the centre, fraction inside the true area |
| `true_area_current.csv` | frame × defect | current inside the true area and the core; fraction of the true area in the frame; background and amplifier offset; offset-corrected ratio; contrast with its uncertainty; whether the U-Net saw it; tracked position `x/y_track_nm` |
| `drift_cv.csv` | smoothing value `lam` | held-out-bias error of the drift fit, used to pick the smoothing |
| `settings.csv` | setting | length scale L, pixel size, lengths derived from L, drift cut-off and smoothing, tracking weight and fade |

### `quant/maps.npz`

Per defect: `<defect>_membership` (the membership map), `<defect>_offset_x_nm` and
`<defect>_offset_y_nm` (its grid, relative to the centre) and `<defect>_centre_nm` (sample
position).

### `images/`

| File | Shows |
|---|---|
| `drift.png` | the drift path and the per-frame defect displacements it was fitted to |
| `atlas_<defect>.png` | the membership map; the U-Net region at every bias, coloured by bias; size and offset vs bias |
| `overlay_<dataset>.png` | every frame: the tracked true area (white) and that frame's U-Net regions (cyan) |
| `overlay_<dataset>.gif` | the same as an animation in recording order, with a bias trace (`--gif-ms`, 0 = off) |
| `true_area_current.png` | offset-corrected defect / background current ratio per frame (open markers: U-Net saw nothing) |
| `evidence.png` | drift-corrected mean U-Net probability per dataset and bias group, to spot faint persistent features |

## `train/` (from `afm.py train`)

### `synthetic/library/` (`sort_spots.py`)

| File | Contents |
|---|---|
| `spots.csv` | every detected real spot: metrics, `good`, and the checks it failed |
| `spots/<id>.npz` | a good spot: `patch` (unsmoothed), `template` (smoothed), half-max `mask`, metadata |
| `backgrounds/<image>.npz` | a flattened image with every spot masked and in-painted |
| `sheet_good.png`, `sheet_bad.png`, `overview_<source>.png` | contact sheets and per-dataset overviews (green good, red bad) |
| `sources.txt` | datasets the library was built from (a change triggers a rebuild) |

### `synthetic/train_sweep/`, `synthetic/val_sweep/` (`make_synthetic.py`)

| File | Contents |
|---|---|
| `shard_NNN.npz` | `images` (N, H, W) and `stacks` (N, 3, H, W) float32, in pixel-noise units; `labels` and `halos` (N, H, W) uint8, where k marks spot k's core and halo |
| `meta.jsonl` | per image: background used, and each spot's kind, source, diameter, depth, polarity, centre and shape |
| `preview.png` | example images with their label borders |
| `sources.txt` | datasets the stacks were made from |

### `unet_k3_fp0_s<seed>/`, `unet_halo_k3_fp0_s<seed>/` (`train.py`)

| File | Contents |
|---|---|
| `weights.pt`, `weights.npz` | the selected epoch (PyTorch and numpy); pass to `afm.py run --weights` or `--halo-weights` |
| `last.pt` | the last epoch |
| `log.csv`, `curves.png` | per epoch: train and validation loss, validation Dice, recall (all and faint), false regions per image, minutes |
| `summary.json` | the selected epoch and its score |

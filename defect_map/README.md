# defect_map: one drift model and one "true" area per defect

The defects never move on the sample. Every frame of every dataset recorded on the
same scan window is therefore a view of the same defect pattern, displaced only by
drift, and each bias shows only part of each defect. This folder combines all of
those views:

1. **Spots.** The bundled neighbouring-bias U-Net runs on every frame (numpy, the
   same as `python afm.py run --per-frame`).
2. **Defects.** Persistent clusters of detections (≥ 10 frames) are the defects.
   Clusters of different datasets are linked after the shift that best overlays the
   two constellations.
3. **Drift** (`drift.py`). The fit is
   `observed position = p_k + d(t) + s·down`, with one fixed position `p_k` per
   defect, one drift path `d(t)` shared by all defects over the whole session, and
   an up/down-scan offset `s`.
   - `d(t)` is a smoothing spline over the frame times, so frames with no visible
     defect (the −0.7…−1.5 V plateau) are interpolated. Its stiffness is picked by
     cross-validation that holds out whole bias levels.
   - Spots below −1.45 V (`--drift-vmin`) are left out of the drift fit. In that
     regime (dark core with a bright ring) the detected region is displaced from
     the defect centre: by +3.3 nm in x for defect A in *both* sweeps.
4. **True area** (`truearea.py`).
   - Each frame is shifted into sample coordinates. Around each defect, the frames
     of each bias are averaged.
   - At every bias where the defect is visible (SNR ≥ 5), its half-max region is
     taken. This is the same half-max border as the rest of the project.
   - The membership map `m(x)` is the fraction of visible biases whose half-max
     region contains `x`. Three areas come from it:
     - core: `m ≥ 0.5`
     - **true area: `m ≥ 0.25`**
     - union: `m > 0`
5. **Overlay and read-off.** The true area is drawn onto every frame at its drifted
   position, including biases where the U-Net sees nothing. The current inside it
   is read for every frame.

## Run

```
python afm.py map 1 2                     # Dataset 1 + Dataset 2 (same 86 nm window)
python afm.py map 1 2 --drift-vmin none   # use every bias for the drift fit
python defect_map/run_map.py 1 2 --smooth 10 --boot 50
```

Datasets that were not recorded on the same scan window are refused: XOffset,
YOffset and ScanSize must match. Scans narrower than 30 nm are refused too, before
any work: each defect is measured against a background ring 11–14 nm from its
centre, and Dataset 3 and Dataset 4 are 10 nm zooms in which the defect fills the
frame (`map 3 4` used to crash in `truearea.bias_cube`). A defect near the frame
edge is fine: the part of its window past the canvas is left empty (NaN). Running
D1 + D2 takes about 2 minutes on a laptop CPU.

## Output: `out/defect_map/<Dataset_1+Dataset_2>/`

### `quant/`

| file | one row per | columns |
|---|---|---|
| `frames.csv` | frame | time, bias, scan direction; drift `drift_x/y_nm` with bootstrap sd; `shift_x/y_nm` (drift plus the down-scan offset: where the sample sits in this frame); number of defects seen |
| `spots.csv` | U-Net spot | frame position; `defect` id (empty if not a persistent defect); `x/y_sample_nm`; `apparent_offset_x/y_nm` (position minus fitted defect centre and drift); `used_for_drift` |
| `defects.csv` | defect | sample position; equivalent diameter, area and centroid of core / true / union; true and union diameters per dataset and their IoU between datasets |
| `visible_regions.csv` | defect × dataset × bias | visible (SNR ≥ 5) or not, polarity, SNR, half-max equivalent diameter, centroid offset from the defect centre, fraction inside the true area |
| `true_area_current.csv` | frame × defect | mean current inside the true area and the core; background current (median outside all defect windows); amplifier offset (background of the 0 V frames); offset-corrected ratio; contrast and its frame-to-frame repeat uncertainty; whether the U-Net saw the defect in this frame |
| `maps.npz` | — | membership map of each defect, with its x/y offsets (nm) from the defect centre |
| `drift_cv.csv` | — | the cross-validation behind the drift smoothing |

Sample coordinates are the frame coordinates (nm, x = fast axis, y = slow axis) of
the session's first frame. To place something given in sample coordinates on
frame *i*, add `shift_x_nm`, `shift_y_nm` of that frame.

### `images/`

- `drift.png`: the drift path with the per-frame defect displacements it was
  fitted to.
- `atlas_<defect>.png`: membership map; the visible region at every bias, coloured
  by bias; visible size and x offset vs bias.
- `overlay_<dataset>.png`: every frame, with the drift-tracked true area (white)
  and that frame's U-Net region (cyan).
- `true_area_current.png`: offset-corrected defect/background current ratio inside
  the true area for every frame. Open markers are frames where the U-Net saw
  nothing.
- `evidence.png`: drift-corrected mean contrast (SNR units) over the whole window,
  per bias range and dataset. Use it to look for features that persist but are
  too faint for single frames.

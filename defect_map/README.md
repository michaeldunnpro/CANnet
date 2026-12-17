# defect_map: one drift model and one "true" area per defect

The defects never move on the sample. Every frame of every dataset recorded on the
same scan window is therefore a view of the same defect pattern, displaced only by
drift, and each bias shows only part of each defect. This folder combines all of
those views. It uses only what the U-Net identifies (no thresholds on the current)
and sizes every length by the session's **length scale L**, so it works at any zoom
the net can be applied at (the 86 nm scans and the 10 nm zooms alike).

1. **Spots.** The bundled neighbouring-bias U-Net and the halo model run on every
   frame (numpy, the same as `python afm.py run --per-frame`). Spots without halo
   support are dropped (`--no-halo`: core model alone).
2. **Length scale.** L = median half-max diameter of the confident detections (peak
   probability ≥ 0.9): 8.5 nm on Dataset 1 + 2, 4.0 nm on Dataset 3 + 4. Every
   other length is a multiple of L (`truearea.py`, top), chosen so that the 86 nm
   scans get: cluster gate 0.7 L (6 nm), shift search
   ±1.75 L (15 nm), grid around each defect ±1.75 L (15 nm). `--scale-nm` overrides
   L. A warning is printed if L is outside the 9–115 px the net was trained on.
3. **Defects.** Per dataset, the baseline of `unet/tracking.py` (the frames whose spots
   agree best with each other, and the spots they agree on) gives the defects; the
   cluster of detections around each is kept. Any other cluster counts only if it is
   seen in at least a quarter of the frames with spots (and ≥ 10 frames, or a quarter
   of the frames for datasets with fewer than 40), so pieces of a defect that comes out
   split at a few biases (the ring at -2 V on a close-up) are not a defect of their own.
   Clusters of different datasets are linked after the shift that best overlays the two
   constellations.
4. **Drift** (`drift.py`). The fit is
   `observed position = p_k + d(t) + s·down`, with one fixed position `p_k` per
   defect, one drift path `d(t)` shared by all defects over the whole session, and
   an up/down-scan offset `s`.
   - `d(t)` is a smoothing spline over the frame times, so frames with no visible
     defect (the −0.7…−1.5 V plateau) are interpolated. Its stiffness is picked by
     cross-validation that holds out whole bias levels.
   - After a first fit, the defects are identified again in drift-corrected
     coordinates (defects closer than the gate merge; every frame's nearest spot
     within the gate is the defect) and the drift is fitted again. This keeps a
     defect in one piece when the drift is large compared with L.
   - Spots below −1.45 V (`--drift-vmin`) are left out of the drift fit. In that
     regime (dark core with a bright ring) the detected region is displaced from
     the defect centre: by +3.3 nm in x for defect A in *both* sweeps. This cut-off
     is specific to these MoS2 sweeps; use `--drift-vmin none` for other samples.
5. **True area** (`truearea.py`).
   - Around each defect, every frame's U-Net probability is sampled onto a grid in
     sample coordinates (drift undone). A frame *sees* the defect when one of its
     spots lies within the gate after drift correction.
   - At every bias, the probability of the frames that see the defect is averaged
     and its hysteresis region (0.5 / 0.3, as `unet/predict.py`) is the defect's
     region at that bias.
   - The membership map `m(x)` is the fraction of these regions that contain `x`,
     among the biases whose frames imaged `x` (a defect cut by the frame edge is not
     penalised for the part outside). Three areas come from it:
     - core: `m ≥ 0.5`
     - **true area: `m ≥ 0.25`**
     - union: `m > 0`
6. **Tracking** (`drift.local_tracks`). Where a defect sits in a frame leans on
   that frame's own U-Net detection; the smooth drift path is the fallback.
   - In a frame that sees the defect, the track moves onto the detection: the
     area-weighted centre of its region, with any unassigned pieces within the gate
     (a split defect counts as one). `--local-weight` sets how far it moves
     (default 1 = onto it; 0 = drift path only, the old behaviour).
   - In a frame that does not see it, the offset from the drift path is
     interpolated in time between the nearest frames that do, and fades back to the
     drift path over `--local-fade` minutes (default 1, about 3 frames).
   - A detection under half or over twice the defect's median size (a stray piece,
     an oversized blob) does not move the track.
   - The true area itself is still stacked on the drift path (sample coordinates),
     so `defects.csv` and `visible_regions.csv` keep the apparent offsets, e.g. the
     ring-regime shift.
7. **Overlay and read-off.** The true area is drawn onto every frame at its
   tracked position, including biases where the U-Net sees nothing. The current
   inside it is read for every frame. The background is the median current outside
   every U-Net region, halo and true-area union, each grown by 0.25 L.

## Run

```
python afm.py map 1 2                     # Dataset 1 + Dataset 2 (same 86 nm window)
python afm.py map 3 4                     # Dataset 3 + Dataset 4 (same 10 nm zoom)
python afm.py map 1 2 --drift-vmin none   # use every bias for the drift fit
python afm.py map 3 4 --local-weight 0.5  # track halfway between drift path and detections
python defect_map/run_map.py 1 2 --smooth 10 --boot 50
```

Datasets that were not recorded on the same scan window are refused: XOffset,
YOffset and ScanSize must match. A defect near or partly outside the frame edge is
fine: the part of its grid past the frame is left empty (NaN), and
`frac_true_area_in_frame` says how much of its true area each frame imaged.
Running D1 + D2 or D3 + D4 takes about 1–2 minutes on a laptop CPU.

## Results

On Dataset 1 + 2 (86 nm window), with `python afm.py map 1 2`:

| | defect A | defect B |
|---|---|---|
| true area (equivalent diameter) | 11.4 nm | 7.7 nm |
| core | 9.6 nm | 6.8 nm |
| D1 vs D2 IoU of the true area | 0.89 | 0.95 |

The drift residual is about 0.1–0.2 nm. On the 10 nm zooms (Dataset 3 + 4) one defect is found
in both datasets with a true area of 4.8 nm. That is smaller than on the 86 nm scans because
line-flattening a 10 nm frame, which the defect fills, removes its wide tails before the net
sees it.

## Output

`out/defect_map/<Dataset_1+Dataset_2>/quant/` (CSV tables, `maps.npz`) and `images/` (drift,
atlas, overlays and GIFs, current, evidence). Every file is described in
[out/README.md](../out/README.md).

# Project Rules

## Data
- Raw data lives in `Dataset 1`, `Dataset 2`, `Dataset 3`, and `Dataset 4` directly inside C:\hack.
- Each folder contains mixed `.ibw` and `.png` files. ALWAYS filter strictly for `*.ibw` files and NEVER analyze `.png` files.
- Load `.ibw` files with `igor2.binarywave.load`. Expected wave shape is (256, 256, 8): layers 0-1 Height (Trace/Retrace), 2-3 Deflection, 4-5 ZSensor, 6 Current (Trace) in Amperes, 7 Current (Retrace) in Amperes.
- Read physical scan size (nm) and bias voltage metadata from the wave header/note and filename. All 4 datasets should have 82 `.ibw` files (handle any missing scan indices gracefully for blind test robustness).
- Dataset 1 & 3 sweep +2.0 V to -2.0 V (-0.1 V steps); Dataset 2 & 4 sweep -2.0 V to +2.0 V (+0.1 V steps), with 2 scans per voltage. Datasets 1 & 2 scan the same region in opposite sweep directions; Datasets 3 & 4 scan another region in opposite directions.

## IBW layout & metadata (verified on all 328 files)
- Raw wave layout is `[x_fast, y_slow, layer]`. ALWAYS use `data[..., L].T` to get `image[y, x]` so that array rows are scan lines. (Using `data[..., L]` directly turns horizontal banding into vertical stripes.)
- Bias voltage = `SurfaceVoltage` in the wave note (`TipVoltage` is 0; values like 6e-16 are snapped to 0). Scan size = `ScanSize` in the note (metres; agrees with `sfA*256` within ~0.3 nm). Scan order = filename index (`MoS2_NNNN.ibw`). D1-D2 are 86 nm scans; D3-D4 are 10 nm scans.
- Shared loader/destriper code lives in `src/cafm_defect_spec/io_clean.py`.

## Mandatory C-AFM artifact handling
1. Mask pixels saturated at amplifier limits (±20 nA / ±2e-8 A).
2. Remove horizontal tip-change banding via robust row-by-row median subtraction (masking candidate defect pixels first so defects aren't flattened).
3. Cross-correlation fails on pure-noise band-gap frames—fit drift velocity (nm/frame) from high-SNR frames and interpolate coordinates across silent frames.
   - **Do NOT subtract the full row median.** On 10 nm scans (D3-D4) it erases wide defects / real slow-scan (y) variation (measured: a ~1.5 nA smooth y-gradient was lost). Use **high-pass row destriping**: subtract only the difference between each row median and a smooth low-pass baseline along `y`, plus discrete step-change detection (steps are removed, smooth gradients kept). Defect candidates are masked before row medians are taken.
   - Destriping always returns a NEW array; raw (non-destriped) currents must stay available for Stage C quantitative `I-V` extraction. Never overwrite raw values.
4. Handle contrast inversion (defects can appear brighter or darker than background depending on bias) and partial edge cropping.

## Stage B tracking conventions (src/cafm_defect_spec/drift_track.py)
- Frame is "informative" (not silent) only if it contains a blob with peak >= 10 sigma and radius >= 5 px; a plain SNR percentile does NOT separate noise-only frames (noise is non-white: SNR 4-14).
- Register on clean polarity-agnostic blob maps (not raw |contrast|), pairing each informative frame with later ones at offsets up to 32 informative frames so silent gaps are bridged by measurement, then robust global least squares + low-order polynomial drift model; silent frames = model + interpolated residual.
- Wide fields (>40 nm) are fully row-flattened for detection only; narrow fields use high-pass destriping. Clusters that are >=80% edge-touching and seen in <50% as often as the best cluster are discarded as partial-edge artefacts.
- Pair shifts are restricted to a data-driven plausible drift (adjacent-frame speed, growing with sqrt(frame gap)); an unconstrained correlation locks single-blob frames onto the WRONG defect. Never discard frames for deviating from a straight/polynomial drift: the trajectory is a GCV smoothing spline + PCHIP through ALL locked frames. Weak noise-only "informative" frames (peak < 2x threshold and no catalogued blob) are removed and the drift re-solved; strong frames are never discarded.
- Circles/masks use a stable characteristic radius per defect (median of well-resolved, non-cropped detections), clipped to the frame.
- Stage C (`src/cafm_defect_spec/spectroscopy.py`): core = disk of 0.5*R_char; I_bg = annulus 1.8-3.2 R (86 nm, other defects excluded) or farthest 20 % of pixels (10 nm). Onsets are blind: sigma_bg = max(second-difference noise, scan-to-scan repeatability, 0.5 pA floor) from the quietest sweep stretch; active = |dI-mu0| > 3 sigma_bg for >= 2 consecutive bias steps.
- Drift-free ("reference") coordinates: ref = frame_xy - drift(frame). Tracked tables/masks are in `outputs/tracked/`; destriped feature images are cached in `<out>/cache/` (validated against file list/sizes/saturation limit; `--no-cache` disables).

## Output rules
- All outputs must be automated and blind (no hardcoded defect coordinates or hardcoded onset voltages).
- NEVER print raw 256x256 arrays to terminal output. Save all plots/tables to `outputs/` and print only concise summaries.

## Package layout (cafm-defect-spec)
- Installable package `src/cafm_defect_spec/` (`io_clean`, `drift_track`, `spectroscopy`, `classify`, `cli`); run with `cafm-spec run <input_path> --out <dir> [--saturation-nA 20.0] [--no-cache]`; tests in `tests/` (synthetic data only, `pytest`).
- The package has NO hardcoded paths, folder names, dataset counts or scans-per-voltage: it auto-discovers any sub-folder containing `*.ibw` (or one folder of `*.ibw`). The Dataset 1-4 notes above describe the original project data only.
- Dataset ids `D<n>` are 1-based in natural-sort order of the discovered folders. Hysteresis is skipped without a forward/reverse pair; clustering is skipped with < 3 defects; the sweep-invariant clustering needs >= 2 sweep directions with >= 2 defects each.
- Old standalone scripts were moved to `legacy/` (reference only).

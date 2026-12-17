# cafm-defect-spec

Blind, fully automated defect tracking and I–V spectroscopy for **conductive-AFM (C-AFM) bias-sweep
series** stored as Igor Binary Waves (`.ibw`) — developed on MoS₂, but nothing in the pipeline is tied
to a specific sample, scan size, number of datasets or number of scans per voltage.

For every sweep series the tool:

1. **Audits and destripes** the current images (saturation masking at the amplifier limit, high-pass
   row destriping that removes tip-change banding but keeps real slow-scan variation).
2. **Tracks thermal/piezo drift** from the high-SNR frames and interpolates across the silent
   (band-gap) frames, then **detects and catalogues defects** in drift-free coordinates.
3. Extracts **defect-vs-pristine I–V curves**, dI/dV, and **blind onset voltages** (no hardcoded
   defect positions or voltages), including mid-gap conducting pockets and contrast inversion.
4. **Classifies** defects (Ward clustering + PCA, both raw and sweep-invariant), measures
   **forward/reverse-sweep hysteresis** and writes a Markdown report.

## Install

Requires Python ≥ 3.10.

```bash
git clone https://github.com/YOUR-USERNAME/cafm-defect-spec.git
cd cafm-defect-spec
python -m venv venv
# Windows:  .\venv\Scripts\activate        Linux/macOS:  source venv/bin/activate
pip install -e .          # add  ".[test]"  to also install pytest
```

## Usage

```bash
cafm-spec --help
cafm-spec run <input_path> --out <output_dir> [--saturation-nA 20.0] [--no-cache]
```

`<input_path>` is either

* **one folder of `*.ibw` files** (a single sweep series), or
* **a folder whose sub-folders each contain `*.ibw` files** — every such sub-folder (at any depth) is
  treated as one dataset, in natural sort order (`scan 2` before `scan 10`).

Only `*.ibw` files are ever opened; `.png` and other files are ignored. Any number of datasets, any
number of scans per bias voltage, and missing scan indices are supported. Files are expected to hold
a `(ny, nx, 8)` wave with the current in the `CurrentTrace` / `CurrentRetrace` layers (layers 6 and 7
if the wave has no labels); bias voltage (`SurfaceVoltage`) and scan size (`ScanSize`) are read from
the wave note.

| Option | Meaning |
|---|---|
| `--out DIR` | output directory (default `./cafm_outputs`) |
| `--saturation-nA NA` | amplifier saturation limit in nA; pixels at ≥ 99.5 % of it are masked (default `20.0`) |
| `--no-cache` | neither read nor write the destriped-image cache in `<out>/cache/` |

Example:

```bash
cafm-spec run /data/mos2_sweeps --out results
```

### Graceful degradation

* **One dataset**, or no pair of datasets with equal scan size and opposite sweep direction →
  forward/reverse hysteresis is skipped.
* **Fewer than 3 defects** in total → clustering is skipped (feature table and plots are still written).
* The **sweep-invariant clustering** is produced only when at least two sweep directions are present
  with ≥ 2 defects each; otherwise only the raw clustering is reported.
* Datasets in which no drift lock or no defect is found are reported and skipped; the rest continue.

### Outputs (`<out>/`)

| File | Content |
|---|---|
| `01_file_audit.csv`, `01_destripe_check.png` | per-file audit; raw vs destriped example (chosen automatically) |
| `02_tracking_D<n>.png`, `tracked/` | tracked-defect overview, drift tables, defect catalogues, masks |
| `03_iv_curves/`, `03_spectroscopy_summary.csv`, `03_frame_level.csv` | I–V / dI/dV per defect, onsets, pockets, regimes |
| `final_defect_catalog.csv` | final feature table with cluster labels and hysteresis |
| `04_cluster_and_hysteresis.png`, `04_contrast_regimes_summary.png` | classification and contrast figures |
| `RESULTS_SUMMARY.md` | data-driven written report |

`D<n>` is the 1-based position of a dataset in the discovery order.

## Method notes

* Raw wave layout is `[x_fast, y_slow, layer]`; images are taken as `data[..., L].T` (`image[y, x]`).
* Destriping is *high-pass*: only the part of the row offsets that varies faster than ~10 lines, plus
  detected persistent steps, is removed; raw currents are never overwritten.
* A frame is *informative* for drift tracking only if it contains a blob with peak ≥ 10 σ and radius
  ≥ 5 px; registration is a data-constrained FFT cross-correlation on polarity-agnostic blob maps.
* Onset detection is statistical: σ_bg is estimated from the quietest part of the sweep, and a bias
  step is active when |ΔI − μ₀| > 3 σ_bg for ≥ 2 consecutive steps.

## Development

```bash
pip install -e ".[test]"
pytest
```

The unit tests use synthetic arrays only; no `.ibw` files are required.

## License

MIT — see [LICENSE](LICENSE).

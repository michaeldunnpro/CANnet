# Task: contrast-mechanism fitting and radius-vs-bias maps for MoS2 C-AFM defects

REPO: the folder you are running in, TeamCancancanAFM (branch main).
DATA: `Datasets/Dataset 1` to `Datasets/Dataset 4` in the repo.

You are the lead agent. Build two analysis features on top of the existing code in this repo, using parallel subagents as described under "Swarm plan":

1. **Radius-vs-bias map:** for each defect, one 2D image of the radial current profile at every bias.
2. **Contrast-mechanism fit:** for each defect, explain its I-V from the surface I-V with three physical models plus a null model, and flag the biases that none of them explains.

Build the map first, because the fit reuses its radial profiles. Where this prompt disagrees with the code, trust the code and tell me.

## Background

This is challenge 1.24 of the Microscopy Hackathon 3 (UC Merced). The challenge README is at https://github.com/joshers1998/MicroscopyHackathonProblem2026_UCMerced; read it if you can reach it, but the summary below is enough to work from.

The challenge asks for a reproducible workflow that aligns scans, tracks defects, gives I-V curves for each defect and its local background, and flags biases where a defect can't be distinguished or tracked. Defect locations and characteristic voltages must not be supplied as prior knowledge. Classification and in-gap state ranges are extensions, and this task serves both.

| Dataset | Files in repo | Scan size | Content | Bias sweep |
|---|---|---|---|---|
| 1 | 0025-0105 (81 files) | 85 nm | two defects | +2 to -2 V |
| 2 | 0106-0187 | 85 nm | same two defects | -2 to +2 V |
| 3 | 0481-0562 | 10 nm | one defect | +2 to -2 V |
| 4 | 0563-0644 | 10 nm | same defect as 3 | -2 to +2 V |

Each dataset has 41 biases in 0.1 V steps with two scans per bias. Dataset 1 has 81 files, not 82: file 0024 appears to be missing, so probably the first bias (+2 V) has only one scan. Confirm which bias it is from the wave notes, and treat that bias as having no repeat (it can't pass the repeat check below; mark it rather than drop it).

Files are `.ibw`, shape (256, 256, 8), read with `igor2`. Layers 6 and 7 are Current Trace and Retrace, stored in amperes. The amplifier clips at ±20 nA. There are no reference PNGs in the repo.

## What the repo already has

Check these in Step 0 rather than rebuilding them:

- `blob_fit.py` loads frames (current converted to nA, transposed to [row = slow, col = fast]), reads bias and scan size from the wave note, flattens lines with blobs masked, detects and tracks blobs, and fits a rotated 2D Gaussian plus offset per blob and frame, with a core + ring model near -2 V. Frames where a blob is not detected are fitted at a centre **linearly interpolated in acquisition order**. It writes `blob_fit_output/dataset_N/datasetN_fits.csv` with amplitude (nA), centre and FWHM (nm) with 1-sigma errors. Its covariance errors are optimistic because line noise is correlated.
- `synthetic/` builds segmentation training data: a library of real spot cut-outs and spot-free backgrounds, plus flattening helpers in `synthetic/common.py`. It does not simulate bias sweeps or I-V physics.
- `unet*/` are spot-segmentation models. Not needed for this task.
- There is no test suite apart from `unet/test_gradients.py`.

## Read this before designing anything

These points come from looking at an older set of Dataset 1 reference PNGs (not in the repo) and from `blob_fit.py`'s notes. Treat them as hypotheses to check in the IBW data.

- **The sign of the contrast matters.** Defects look dark at positive bias, bright from about -0.1 to -0.5 V, and dark again (core with a bright ring) at -1.9 and -2.0 V. If the plots show signed current and the surface current is negative at negative bias, "bright" means a *smaller* |I|. The -0.5 to 0 V feature could then be ordinary reduced transmission, and the -2 V feature would be the enhanced conduction.
- **A rigid shift makes a testable prediction.** One positive shift lowers the current at positive bias and raises |I| near -2 V, as seen. It also predicts more negative current at -0.3 V, which is the opposite of what the PNGs suggest.
- **The surface I-V may not be monotonic.** Contrast is visible near -0.3 V but absent from about -0.6 to -1.8 V. Check for offsets, leakage or a real current peak.
- **The two defects differ.** One stays visible to -0.5 V. The other appears first at -1.9 V and shows the ring at -2 V. Analyse them separately and never average them.
- **Row streaks are strong.** Noise is correlated along scan lines, so pixels are not independent samples.
- **The 10 nm scans may contain no clean surface.** The dark regions look roughly 5-8 nm in radius in the 85 nm scans, so the defect may fill the whole frame.

## Rules for the data

- **Units:** follow the repo convention of nA for current and nm for length, and put the unit in every column name and axis label (`I_nA`, `r_nm`). Keep current signed everywhere. Use |I| only as a labelled, derived quantity.
- Read bias, scan size and channel names from the wave note and labels. Cross-check bias against file order (two files per 0.1 V step, in the sweep direction in the table) and stop if they disagree. Confirm the axis order from the data: row streaks should run along the fast axis, and the wave note's fast and slow scan sizes should match the array axes.
- Estimate the zero-current offset from the 0 V scans and the trace/retrace difference. Report it and correct for it explicitly.
- Never compute I-V values from row-flattened or contrast-normalised images. Flattening removes the surface level. Use flattened copies only for detection and alignment.
- Take the surface reference from defect-free pixels on the same scan rows as the defect where possible, so streaks affect both alike.
- Mask clipped pixels. If more than 5% of a region is clipped, exclude that bias from the fit and mark it on the plots.
- Keep datasets, repeat scans, and trace and retrace separate until after the reproducibility checks.
- Never edit raw data.

## Feature 1: radius-vs-bias map

1. Reuse the centres from `blob_fit`. First confirm its output format, coordinate order, fit-quality values, and what it returns when there is no contrast.
2. `blob_fit` already interpolates missing centres linearly in acquisition order. Replace that with a smooth drift model fitted to the good centres **in acquisition order**, not bias order, and reject fitted centres that jump away from the drift track. Mark interpolated and rejected biases.
3. For each scan, compute the radial mean of signed ΔI(r, V) = I(r, V) - I_surface(V). Start with 0.5 nm bins to 20 nm for the 85 nm scans and 0.1 nm bins to the frame edge for the 10 nm scans. Mask the other defect, and mask bins where less than half the angular range is covered.
4. Get uncertainties by bootstrapping whole scan rows, not pixels.
5. For each defect and sweep direction, plot bias on x and radius on y, in three panels:
   - ΔI, on a symmetric-log diverging scale centred at zero
   - ΔI / |I_surface|, masked where the surface current is within noise of zero
   - z = ΔI / uncertainty
6. Overlay the half-contrast radius with its uncertainty, and mark interpolated and clipped biases.
7. Test for a ring at every bias: is the extremum at r > 0 significantly stronger than the centre, and does it survive moving the centre within its uncertainty? Report ring radius and significance.

Call the result "apparent radius", because it includes tip size and contact effects.

## Feature 2: contrast-mechanism fit

Let S(V) be the surface I-V and D(V) the defect I-V. Take D as the mean current inside a **core radius fixed per defect and dataset**: the half-contrast radius at the bias with the largest |z|, from Feature 1. Report that radius, and show how the fitted parameters change at 0.5× and 1.5× of it.

Fit:

| Model | Form | Meaning | Default bounds |
|---|---|---|---|
| M0 | D = S(V) | no difference (null) | none |
| M1 | D = T · S(V) | lower or higher transmission | 0 < T ≤ 5 |
| M2 | D = S(V - ΔV) | rigid band shift | \|ΔV\| ≤ 1 V |
| M3 | D = S(α · V) | lever arm: fraction of the bias that acts on the junction | 0 < α ≤ 1.5 |

Also fit M1+M2 and M1+M3, so a bias counts as unexplained only if simple combinations fail too. Report any parameter that ends on a bound, and flag α > 1 as outside the lever-arm interpretation.

- **Noise in S counts.** Include uncertainty in both D and S. Interpolate S with a smooth curve that doesn't force it to be monotonic.
- **Correlated noise.** Build the likelihood from the row-bootstrap uncertainties, not from pixel counts. Calibrate the model-selection threshold on synthetic cases with realistic row streaks; start from ΔBIC < 6 meaning "not distinguishable" and report the threshold you end up using.
- **No extrapolation.** M2 and M3 can need S beyond ±2 V. Compare all models on the same set of biases where S is measured.
- **Some models can be indistinguishable.** If S is a power law, M1 and M3 are identical. If S is exponential, M1 and M2 are identical. Report "not distinguishable" rather than forcing a winner.
- **Check M2 at 0 V.** A rigid shift can predict current at zero bias, which is unphysical for a passive junction. Report the predicted value.
- **Fit the positive branch, the negative branch and the full range.** Parameters that disagree between branches mean one mechanism doesn't cover the whole range.
- **Fit by radius too.** Run the same fits on each radial bin to get T(r), ΔV(r) and α(r). This links the two features.

### Finding unexplained biases

1. Scan all biases blind, with windows of 0.2 to 0.6 V (3 to 7 bias points). Don't hard-code -0.5 to 0 V; report afterwards whether it was found.
2. For each window, refit with that window left out, then compare the prediction with the data inside it. Otherwise the anomaly distorts its own fit.
3. Correct for the number of windows tested. The windows overlap, so set the detection threshold from the maximum statistic over all windows on null synthetic cases (or on permutations), not with Bonferroni. State the method.
4. Call a window a candidate only if it appears with the same sign in both repeats, in trace and retrace, and in both sweep directions. List the ones that fail, with the reason.
5. State whether |I| is enhanced or reduced. An extra conduction path through a defect state should normally add current.
6. Describe survivors as "consistent with a possible in-gap state", and list the alternatives: sweep hysteresis, contact change, offset error, or a wrong surface reference.

### Classification

There are at most three distinct defects, so don't train or score a supervised classifier on them. Give each defect a fingerprint (T, ΔV, α with intervals, preferred model, candidate windows, apparent radius, ring) and a rule-based mechanism label. Unsupervised per-pixel parameter maps are out of scope for this task.

### Datasets 3 and 4

First test whether the radial profile flattens before the frame edge. If it doesn't, there is no valid surface reference: still produce the radius map relative to the frame edge, labelled as such, but don't report absolute T, ΔV or α. Don't borrow the surface from Datasets 1 and 2 without showing me evidence that the currents are comparable.

## Swarm plan

Use the subagent tool and launch each wave's agents in parallel, in one message. Give each agent its own files, the shared contract, and the full text of the sections above that it needs. Agents must not edit files they don't own.

**Step 0, you alone.** Explore the repo, run `unet/test_gradients.py` to check the environment, and follow the repo's conventions. Set up `tests/` with pytest (add it to `requirements.txt`). Write `docs/contract.md` with the data structures, units, sign convention, coordinate order, function signatures and file ownership. Give me a short summary of what `blob_fit` really provides and which bias in Dataset 1 is missing a scan.

**Wave 1**
- **Data auditor:** loader checks, offset, clipping and noise. Produces one table per dataset of bias, signed surface current, noise and clipped fraction.
- **Simulator:** synthetic bias sweeps with known T, ΔV, α, drift, row streaks, clipping, rings and an optional in-gap feature, plus null cases without one. Reuse the real backgrounds and helpers in `synthetic/` where they fit; don't change the existing scripts' behaviour.
- **Tracking:** an adapter around `blob_fit` that gives one centre per scan with uncertainty, the drift model, and a fitted/interpolated/rejected flag.

**Gate.** Read the auditor's table yourself and tell me the sign of the surface current at negative bias before Wave 2 starts. Stop and ask me if the surface current at -1 V or -2 V is not clearly negative (beyond its noise), or if the 0 V offset is larger than 10% of |I_surface| at ±1 V. Otherwise continue.

**Wave 2**
- **Radial map:** Feature 1.
- **Mechanism fit:** models, uncertainties and comparison, developed on synthetic data first.

**Wave 3**
- **Anomaly and fingerprint:** window scan, reproducibility checks, summary table.

**Wave 4, after integration, using agents that wrote none of the code**
- **Code checker:** reruns everything from raw files in a clean environment and recomputes one I-V point and one radial profile by hand.
- **Physics sceptic:** tries to explain every claimed state and ring as an artefact.

Fix what they find, then rerun the affected checks.

## Done when

- One command regenerates every figure and table from the raw `.ibw` files, with fixed random seeds.
- On at least 200 synthetic cases at the measured noise level, the 95% intervals contain the true parameters about 95% of the time. Include a confusion table of true versus selected model.
- On null synthetic cases, at most 5% of defects get a false candidate window.
- Results from Datasets 1 and 2 are compared for each defect, and disagreements are shown rather than averaged away.
- pytest tests cover sign handling, axis order, acquisition-order drift, clipping, the interpolated-centre path and the missing-repeat bias.
- You have opened every figure and checked it by eye.

## Deliver

- Code and tests in the existing repo, on a new branch. Don't push without asking me.
- For each defect: the radius-vs-bias figure, and a fit figure showing S, D, the model curves and the residuals against bias.
- `results/fingerprints.csv` and `results/candidate_windows.csv`, including rejected windows.
- `REPORT.md`, about 800 words at most: findings first, then limits, then how to reproduce. Say plainly if the -0.5 to 0 V feature turns out to be ordinary reduced transmission.

## When unsure

Ask me, with your recommended option first, when the answer changes the physics, the sign convention, the surface reference or an existing interface. Decide small coding choices yourself (including the default bounds and thresholds above, if the data argue against them) and list them in the report. Never fill a gap with invented data or placeholder results.

# Physics sceptic review, Wave 4b (contrast-mechanism fits)

Independent check of `docs/notes_mechanism.md` and `results/mechanism/`. Scripts and outputs: `results/cache/sceptic4b/`
(`s1_window.py` offset/interpolant/inversion, `s2_freeI0.py`, `s3_placebo.py` defect-free placebo discs,
`s4_convolution.py`). Primary series = rule radius, same-row surface, 4 series per defect and dataset.

## Q1. Is the window M2 result an artefact? **Survives** (M1 rejected; an onset displacement of the core is real). The size of dV carries systematics of about ±0.01 V.
- **Offset I0.** M2 (like M0 and M3) does not depend on I0 at all: D − I0 = S(V−dV) − I0. Moving I0 by ±3σ, or to the
  `smooth_fit` value, moves dV by ≤ 0.003 V and never changes a selection. M1 with I0 **free** over −45..+60 pA (errors
  held at the nominal model) still has χ² 40-420 on 7 points, against 4-34 for M2. The M1 rejection does not come from the offset.
- **Bias offset.** It is common to D and S (same scan), so it cancels exactly in dV. It can only move the window label,
  by about ≤ 0.03 V (D1 A has D − S = +0.5..+0.7 pA at 0 V, which hints at a small bias offset).
- **Time/sweep.** The annulus reference (other rows, local) gives the same dV for A (D1 −0.079..−0.096 vs
  −0.078..−0.094 V). Row timing does not drive it.
- **x-gradient.** Placebo discs with B's geometry on defect-free surface (5 positions × 2 datasets × 4 series) show the
  2-4 % gradient as a *multiplicative* contrast: monotonic in |S − I0|, M1 selected, T 0.97-0.99 (1.02 on the right).
  **M2 is never selected on a placebo**, and forced placebo |dV| is ≤ 0.012 V. The real contrast peaks at the onset (∝ dS/dV),
  where the placebo's never does. B's annulus-vs-same-row difference (D1 −0.038 vs −0.045; D2 −0.058 vs −0.065 V) puts
  the gradient's share of B's dV at about 0.007 V.
- **Tip convolution.** A finite tip only averages a shift that is really there. It cannot create one, because the same
  tip also measures S. Averaging dV(r) = dV0·g(r) over the core is indistinguishable from a rigid shift (χ² ≤ 0.09 on 7
  points for A and B). So the quoted dV is a core mean, and the centre value is 1.1-1.5× larger (−0.05..−0.12 V).
  That matches the radial centre values.
- **Model-free check.** Inverting S(V′) = D point by point gives a roughly constant shift of −0.07..−0.11 V (D1 A) and
  −0.03..−0.07 V (D1 B) from −0.5 to −0.1 V. It does not shrink ∝ V, which is why M2 beats M3.
- **REPORT:** "Within −0.5..−0.1 V the core's negative-bias onset is displaced by dV = −0.045 (B) to −0.09 V (A) (core
  mean at r_core; offset-independent; constant-T transmission excluded by Δχ² > 25 for any offset). Systematics: about
  ±0.005 V interpolation, up to 0.01 V fast-axis gradient (B), and a factor 2.5 from the core radius (0.5x→1.5x)."

## Q2. Band bending? **Undecided. Magnitude plausible, mechanism not established.**
- Established: STM/STS on TMDs shows charged defects bending the bands locally over a few nm. Sulfur vacancies in MoS2
  are negatively charged with a dark halo from band bending ([arXiv 2308.02201](https://pdf.arxiv.org/pdf/2308.02201)),
  and charged impurities in WS2 give strong upward bending ([PRB 101, 081201](https://link.aps.org/accepted/10.1103/PhysRevB.101.081201)).
  The bending is several hundred meV over about 5 nm at MoS2 mirror-twin boundaries
  ([arXiv 2007.06313](https://pdf.arxiv.org/pdf/2007.06313)). A centre value of 0.05-0.15 V spread over 2-7 nm fits that order.
- Caution: a *rigid* electrostatic potential moves both band edges the same way, which gives **same-sign** shifts on
  both branches. The data show **opposite** signs (onsets move away from 0 V on both sides). That is a local widening of
  the threshold gap: for example a higher effective tip-contact barrier or local depletion, or a smaller lever arm.
  It is not a literal rigid band shift. The defect's charge state cannot be inferred from these fits.
- **REPORT:** call M2 an "onset displacement", not a "rigid band shift". "Consistent in magnitude with defect-induced
  local band bending/barrier change reported by STM; the opposite-sign branch shifts exclude a simple local potential
  offset. Mechanism not determined."

## Q3. D2 oscillation in `bright_window.png`. **Real S structure plus scan-to-scan noise, not a spline overshoot. Selection unaffected.**
D2's surface onset is not a smooth sigmoid. It has a step at −0.7→−0.6 V (−36→−28 pA) and a shoulder at −0.4..−0.3 V
that differs between repeats (−7.6 vs −5.8 pA at −0.3 V; residuals from a sigmoid up to 10σ). With dV ≈ 0.75 of a bias
step, every model value is an interpolation across this structure. Linear, PCHIP, asinh-PCHIP and asinh-cubic
interpolation give dV within ±0.006 V and the same ordering M2 < M3 < M1 in all 16 primary series. What it does cost
is χ² (D2 M2 χ²/n up to 4.8).
**REPORT:** "D2's dV is sub-step (<0.1 V) and is inferred by interpolation across an irregular onset (±0.006 V)."

## Q4. Full-branch M1+M3 (χ²/n 6-12). **Not informative as a selection.**
When every model is rejected, ΔBIC mostly measures how big each misfit is, and the unrescaled profile intervals
(±0.01 in T) are too narrow by about √(χ²/n) ≈ 2.5-3.5. Keep one sentence: the least-bad compromise has α ≈ 0.75-0.85,
which matches the branch picture.
**REPORT:** "No model describes −2..+2 V (χ²/n 6-12)". Do not tabulate full-branch parameters or intervals. Drop the
"96/168 overlap, 72 miss" count, which is inflated by the same unrescaled intervals.

## Q5. D1 vs D2 for B. **Not meaningful as a defect difference.**
The window intervals barely separate (D1 −0.051..−0.037, D2 −0.073..−0.056 V; gap about 0.005 V), which is smaller than
the systematics in Q1/Q3. The conclusion also **flips with the parametrisation**. Window M3 α: B 0.854-0.873 (D1) vs
0.850-0.857 (D2), which agree; A 0.743-0.773 vs 0.800-0.846, which differ. Divided by the surface onset voltage
(−0.31/−0.51 V), dV/V_on is B 0.145 vs 0.127 and A 0.27 vs 0.15. So "A agrees, B differs" holds only in absolute volts,
and D2's onset changed both position and shape.
**REPORT:** "Between-dataset differences in dV/α are within systematics and depend on the parametrisation; no
defect change is claimed."

## Q6. Other overclaims
1. **"119/124 window fits"**: the variants reuse the same data, and trace/retrace are 0.8-0.97 correlated. Say "M2
   preferred in all four defect×dataset cases and both repeats, robust over radius/surface/centre variants". With
   ΔBIC rescaled by M2's χ²/dof, M1 stays ≥ 8 behind in 121/124, but M3 comes within 6 of M2 in 9/124 (mostly D1 A
   repeat 1). D1 A's M2-vs-M3 call is weak.
2. **Window chosen after seeing the maps** (from `notes_radial.md`). This is a characterisation, not a detection.
3. **(c) zero-bias check**: −1.9..−5.5 pA uses the *pure M2* positive-branch dV (0.12-0.20 V). That model is not
   selected there (D1 M1+M2, D2 M1/n.d.), and the prediction evaluates S on the negative branch. It restates (b).
   In D2, S is flat near 0 V, so the check has no power there. **REPORT:** "In D1 neither branch's shift can extend to 0 V
   (the predictions are off by 2.5-49σ); in D2 the test has no power."
4. **(d) −2 V darkening**: the ≥ 6σ residuals are real. It sits next to the D1-end/D2-start junction change and about
   +3 nm off site, so report it as a tip/junction-state-dependent feature, not a defect property. **Undecided.**
5. **Absolute dV** depends on r_core (D1 A −0.12..−0.14 → −0.05 V for 0.5x → 1.5x). Always quote it with r_core and call it a core mean.
6. The branch and window fits are not coverage-calibrated (the calibration covers the full branch only). Their dV
   intervals are not rescaled although χ²/n is 1.5-5, so treat the quoted ranges as lower bounds on the uncertainty.

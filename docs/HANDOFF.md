# Handoff: defect I-V analysis (`defect_iv/`)

Branch `feature/mechanism-fit-radius-map`. Task text: `docs/PROMPT.md`. Interfaces, units and
file ownership: `docs/contract.md`.

## Status (2026-12-16)

| Step | State |
|---|---|
| Step 0 (loader, contract, pytest) | done: `defect_iv/io.py`, `tests/test_io.py` |
| Wave 1 (auditor, simulator, tracking) | done. Tracking finished by the lead session (enhanced-|I| regime, gap error floor; `docs/notes_tracking.md`) |
| Gate | offset condition fails; offset subtracted for the mechanism fit only, maps raw (see decisions) |
| Wave 2 (radial map, mechanism fit) | done (calibration 320 cases; real-data D1/D2 fits) |
| Wave 3 (anomaly, fingerprint) | done (per-branch scan, user decision) |
| Wave 4a (code checker, physics sceptic on io/audit/tracking/radial) | done: `docs/review_code_wave4a.md`, `docs/review_physics_wave4a.md`; fixes applied |
| Wave 4b (mechanism code check + physics sceptic) | done: `docs/review_code_wave4b_mechanism.md`, `docs/review_physics_wave4b.md`; fixes applied. Anomaly/fingerprint code not independently reviewed (user: keep it lean) |
| One-command regeneration | `python -m defect_iv` (`defect_iv/__main__.py`; `--list`, `--quick`, `--only`, `--skip`) |
| REPORT.md | done; 162 tests pass; nothing committed |

## Decisions by the user

- 2026-12-16: do Wave 1 first (it was never finished), then Waves 2 and 3.
- 2026-12-16: continue past the Gate **without offset correction** (`adopted` offset = 0).
  Confirmed again ("fix it") after it emerged that the Wave 1 auditor's brief predates this
  decision; relayed to the Wave 1 session. Check `results/audit/offsets.csv` after Wave 1: the
  `adopted` row must be 0 ± 0, else change the adopted logic in `audit.py`.
- 2026-12-16: show the radius-vs-bias maps before any fitting of real data.
- 2026-12-16 (second session): **block bootstrap, 16 rows** for all Wave 2+ errors; **offset
  corrected for the mechanism fit only** (`combined` row), maps stay raw; **radial bins to 30 nm**
  with the auditor's masks for the surface; **centres at enhanced-|I| biases = the feature's own
  fit** (excluded from drift and jump test). Details: `docs/contract.md`, "Decisions for Waves 2-4".
- 2026-12-16: maps approved, go ahead with real-data fits; ring threshold stays z >= 5; core
  radius = rule + 0.5x/1.5x + the negative-bias radius; same-row surface primary with a
  local-annulus sensitivity check (contract decision 6).
- 2026-12-16: accepted the repeat-measured error terms on top of block-16 for the mechanism likelihood (contract decision 7).
- 2026-12-16 (after Wave 4a): D2 acq 0/1 (-2.0 V, anomalous junction state) excluded from the main
  mechanism fit and window scan, with-them sensitivity reported (decision 9); negative-bias core
  radius stays the max-|z| scan (decision 10).
- 2026-12-16: decision 8 (anchor A to B at D2 -2 V) and the drift-point half of decision 11 were
  adopted, then **reverted** after a follow-up check showed the -1.6..-2 V features, not the sites,
  are shifted ~+3 nm in x (likely tip). Kept: feature's own fit everywhere, the anchored centre as
  a sensitivity table, and a gap-length error floor on interpolated centres (decision 11).

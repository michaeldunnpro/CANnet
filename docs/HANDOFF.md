# Handoff: defect I-V analysis (`defect_iv/`)

Branch `feature/mechanism-fit-radius-map`. Task text: `docs/PROMPT.md`. Interfaces, units and
file ownership: `docs/contract.md`.

## Status (2026-12-16)

| Step | State |
|---|---|
| Step 0 (loader, contract, pytest) | done: `defect_iv/io.py`, `tests/test_io.py` |
| Wave 1 (auditor, simulator, tracking) | in progress: was missing when this session started |
| Gate | offset condition fails on Step 0 numbers; user chose **no offset correction** |
| Wave 2 (radial map; mechanism fit on synthetic only) | not started |
| Wave 3 (anomaly and fingerprint, synthetic calibration) | not started |
| Real-data mechanism fit, anomaly scan, fingerprints | **on hold until the user has seen the radius-vs-bias maps** |
| Wave 4 (code checker, physics sceptic) | not started |

## Decisions by the user

- 2026-12-16: do Wave 1 first (it was never finished), then Waves 2 and 3.
- 2026-12-16: continue past the Gate **without offset correction** (`adopted` offset = 0).
- 2026-12-16: show the radius-vs-bias maps before any fitting of real data.

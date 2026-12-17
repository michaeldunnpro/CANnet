"""Command-line interface: ``cafm-spec run <input_path> --out <output_dir>``.

Only argparse is imported at module level so ``cafm-spec --help`` is instant; the heavy scientific
stack is imported inside the subcommand.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cafm-spec",
        description="Blind defect tracking and I-V spectroscopy for C-AFM bias-sweep series (.ibw).")
    sub = p.add_subparsers(dest="command", metavar="{run}")
    r = sub.add_parser(
        "run", help="run the full pipeline (audit, drift tracking, spectroscopy, classification)",
        description="INPUT_PATH is either one folder of *.ibw files (one dataset) or a folder whose "
                    "sub-folders each contain *.ibw files (one dataset per sub-folder). "
                    "Only .ibw files are read.")
    r.add_argument("input_path", type=Path, help="folder with *.ibw files or with sub-folders of them")
    r.add_argument("--out", type=Path, default=Path("cafm_outputs"), metavar="OUTPUT_DIR",
                   help="output directory (default: ./cafm_outputs)")
    r.add_argument("--saturation-nA", type=float, default=20.0, metavar="NA",
                   help="amplifier saturation limit in nA (default: 20.0)")
    r.add_argument("--no-cache", action="store_true",
                   help="do not read or write the destriped-image cache")
    r.add_argument("--cmap", default="inferno", metavar="NAME",
                   help="matplotlib colormap for tracked-image panels (default: inferno; a diverging map "
                        "such as RdBu_r shows signed contrast centred on 0)")
    r.set_defaults(func=cmd_run)
    return p


def cmd_run(args) -> int:
    from .io_clean import (RunConfig, discover_datasets, audit, audit_summary, destripe_demo)
    from .drift_track import run_tracking
    from .spectroscopy import run_spectroscopy
    from .classify import run_classify

    inp = Path(args.input_path)
    if not inp.is_dir():
        print(f"error: input path is not a directory: {inp}", file=sys.stderr)
        return 2
    datasets = discover_datasets(inp)
    if not datasets:
        print(f"error: no *.ibw files found in {inp} or its sub-folders", file=sys.stderr)
        return 2
    cfg = RunConfig(out=args.out, sat_limit_A=args.saturation_nA * 1e-9, use_cache=not args.no_cache,
                    cmap=args.cmap)
    cfg.make_dirs()
    print(f"Found {len(datasets)} dataset(s): " + ", ".join(f"D{d.id}={d.name} ({len(d.files)} files)"
                                                           for d in datasets))

    print("\n[1/4] Audit and destriping check")
    df = audit(datasets, cfg)
    print(audit_summary(datasets, df))
    destripe_demo(datasets, cfg, df)

    print("\n[2/4] Drift tracking and defect detection")
    summ, tracked = run_tracking(datasets, cfg)
    if len(summ):
        cols = [c for c in ("ds", "frames", "informative", "locked", "interp", "defects", "speed",
                            "retr_diff_px") if c in summ.columns]
        print(summ[cols].to_string(index=False))
    with_def = [d for d in datasets if len(tracked.get(d.id, [])) > 0]
    if not with_def:
        print("No defects were tracked in any dataset; stopping after Stage B.")
        return 0

    print("\n[3/4] Spectroscopy")
    sm = run_spectroscopy(with_def, cfg, verbose=False)
    if sm is None or len(sm) == 0:
        print("No defect spectra could be extracted; stopping.")
        return 0
    print(f"Analysed {len(sm)} defect curve(s) in {sm.dataset.nunique()} dataset(s).")

    print("\n[4/4] Classification and report")
    run_classify(datasets, cfg, verbose=True)
    print(f"\nDone. Outputs in {cfg.out.resolve()}")
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

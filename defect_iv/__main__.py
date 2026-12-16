"""Regenerate every result from the raw .ibw files with one command.

    python -m defect_iv                 # full run, in dependency order
    python -m defect_iv --quick         # smoke run: fewer resamples, no synthetic calibration
    python -m defect_iv --only radial mechanism
    python -m defect_iv --skip anomaly fingerprint
    python -m defect_iv --list

Each step runs as its own ``python -m defect_iv.<module>`` process so a failure
stops the chain with that module's traceback and exit code.  Steps whose
module does not exist are reported and skipped.

--quick overwrites results/ with lower-precision numbers (fewer bootstrap resamples); use it
to check the chain runs, then do a full run before trusting or committing results.  It skips the
synthetic calibration (mech-synth) so the 200-case coverage/confusion tables are never replaced.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time

# (name, module, full-run args, extra args for --quick)
STEPS = [
    ("audit",       "audit",       ["--refresh"],              ["--n-boot", "200"]),
    ("simulate",    "simulate",    [],                         []),
    ("tracking",    "tracking",    ["--no-cache"],             ["--n-boot", "100"]),
    ("radial",      "radial",      [],                         ["--n-boot", "200"]),
    ("mech-synth",  "mechanism",   ["--synthetic", "--refresh"], []),
    ("mechanism",   "mechanism",   ["--refresh"],              []),
    ("anomaly",     "anomaly",     [],                         []),
    ("fingerprint", "fingerprint", [],                         []),
]
NAMES = [s[0] for s in STEPS]


def _exists(module: str) -> bool:
    return importlib.util.find_spec(f"defect_iv.{module}") is not None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m defect_iv", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=NAMES, help="run just these steps (still in order)")
    p.add_argument("--skip", nargs="+", choices=NAMES, default=[], help="steps to leave out")
    p.add_argument("--quick", action="store_true",
                   help="smoke run: fewer resamples, skips mech-synth (overwrites results/)")
    p.add_argument("--list", action="store_true", help="print the steps and exit")
    a = p.parse_args(argv)

    steps = [s for s in STEPS if (not a.only or s[0] in a.only) and s[0] not in a.skip]
    if a.quick:
        steps = [s for s in steps if s[0] != "mech-synth"]
    if a.list:
        for name, mod, args, quick in STEPS:
            flag = "" if _exists(mod) else "   (module missing)"
            print(f"{name:12s} python -m defect_iv.{mod} {' '.join(args)}{flag}")
        return 0

    t_all = time.time()
    for name, mod, args, quick in steps:
        if not _exists(mod):
            print(f"[defect_iv] {name}: defect_iv.{mod} not found, skipped", flush=True)
            continue
        cmd = [sys.executable, "-m", f"defect_iv.{mod}", *args, *(quick if a.quick else [])]
        print(f"[defect_iv] {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        print(f"[defect_iv] {name}: exit {rc} after {time.time() - t0:.0f} s", flush=True)
        if rc != 0:
            print(f"[defect_iv] stopped at {name}", flush=True)
            return rc
    print(f"[defect_iv] all done in {(time.time() - t_all) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""One entry point for the project. Works on Windows, macOS and Linux; run from anywhere:

  python afm.py run "Dataset 1"          # U-Net spots for datasets/training/Dataset 1 (numpy, no PyTorch needed)
  python afm.py run 1                    # same (a dataset number works too)
  python afm.py run 1 --gaussian         # also the full Gaussian fits (slower: ~30 s more per dataset)
  python afm.py run 1 --torch            # predict with PyTorch instead (GPU / Metal: add --device mps)
  python afm.py run "Dataset 2" --per-frame --threshold 0.6   # extra flags go to unet/predict.py
  python afm.py run 2 --weights out/train/unet_k3_fp10_s0/weights.npz       # your own weights
  python afm.py run 2 --no-halo          # spot (core) model alone, without the halo model
  python afm.py map 1 2                  # one drift model + "true" defect areas for datasets recorded
                                         # on the same scan window (Dataset 1 + 2) -> out/defect_map/
  python afm.py map 3 4                  # same for the 10 nm zooms (any zoom the U-Net works at)
  python afm.py train                    # synthetic data (once) + U-Net training on datasets/training/
  python afm.py train --fp-weight 10 --seed 1 --epochs 40 --device mps --batch 32
  python afm.py train --target halo      # the halo model (regions out to 10 % of each spot's peak)
  python afm.py clean "Dataset 1"        # delete out/Dataset_1
  python afm.py clean                    # delete every dataset's results (keeps out/train)
  python afm.py clean --all              # also delete out/train (synthetic data, trained models)

Layout of out/:
  out/<dataset>/images/   figures: U-Net overlay per bias (with the half-max comparison
                          contours), overview_*.png; gaussian_*.png with --gaussian
  out/<dataset>/quant/    numbers: spots.csv, background.csv, tracks.csv (U-Net);
                          gaussian_fits.csv with --gaussian
  out/train/              synthetic training data and trained U-Net runs
  out/defect_map/<Dataset_1+Dataset_2>/{images,quant}   from `map` (see defect_map/README.md)
<dataset> is the folder name in datasets/ with spaces as underscores ("Dataset 1" -> Dataset_1).

Datasets: every folder of .ibw files in datasets/ or datasets/training/ can be named by `run`,
`map` and `clean` (by folder name or number). `train` cuts spots and backgrounds only from the
folders in datasets/training/; the other folders in datasets/ are held out for validation.

Settings (environment variables still work; the flags are easier on Windows):
  all     PYTHON (default: the Python running this script)
  run     WEIGHTS or --weights (default: bundled unet/weights/unet_spots_sweep.npz; a .pt is
          exported to .npz automatically when PyTorch is installed), GAUSSIAN=1 (same as --gaussian);
          the halo model (bundled unet/weights/unet_halo_sweep.npz, or --halo-weights) runs too:
          spots without halo support are dropped and halos are left out of the background
          (--no-halo: spots only; --halo-support 0: keep every spot, halos still shape the background)
  train   EPOCHS / --epochs (20), SEED / --seed (0), FP_WEIGHT / --fp-weight (0 = off; 10
          recommended), DEVICE / --device (auto|mps|cuda|cpu), SWEEP_K / --sweep-k (3),
          N_TRAIN / --n-train (2000), N_VAL / --n-val (200), FORCE_DATA=1 / --force-data to
          rebuild the synthetic data, TARGET / --target (core = spots, halo = halo model);
          other flags go to unet/train.py
"""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
TRAINING = DATASETS / "training"  # the datasets `train` learns from
OUT = ROOT / "out"
PYTHON = os.environ.get("PYTHON") or sys.executable


def usage(code=0):
    stream = sys.stdout if code == 0 else sys.stderr
    print(__doc__, file=stream)
    train, held_out = dataset_folders()
    print("Datasets found (training = used by `train`):", file=stream)
    for d in sorted(train + held_out, key=lambda d: d.name):
        print(f"  {d.name}{'  (training)' if d in train else ''}", file=stream)
    sys.exit(code)


def dataset_folders():
    """-> (folders in datasets/training/, the other folders in datasets/)."""
    def folders(base):
        return sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    return folders(TRAINING), [d for d in folders(DATASETS) if d != TRAINING]


def source_tag(d):
    """Source tag the synthetic scripts give a dataset folder ("Dataset 1" -> D1)."""
    return d.name.replace("Dataset ", "D").replace(" ", "_")


def py(*args):
    """Run a project script with PYTHON from the repo root; stop on failure."""
    cmd = [PYTHON, *map(str, args)]
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def check_packages(torch=False):
    """Install any missing Python package; torch=True also needs PyTorch."""
    need = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "igor2": "igor2"}
    if torch:
        need["torch"] = "torch"
    if PYTHON == sys.executable:
        missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
    else:  # another interpreter: ask it
        code = ("import importlib.util,sys;"
                "print(' '.join(a for a in sys.argv[1:] if importlib.util.find_spec(a) is None))")
        out = subprocess.run([PYTHON, "-c", code, *need], capture_output=True, text=True, check=True)
        missing = [need[m] for m in out.stdout.split()]
    if missing:
        print("installing: " + " ".join(missing), flush=True)
        py("-m", "pip", "install", *missing)


def dataset_dir(name):
    """'Dataset 1' or 1 -> datasets/training/Dataset 1 or datasets/Dataset 1 (relative to the repo root)."""
    for base in (DATASETS, TRAINING):
        for cand in (base / name, base / f"Dataset {name}"):
            if cand.is_dir() and cand != TRAINING:
                return cand.relative_to(ROOT)
    print(f"No folder '{name}' in datasets/ or datasets/training/", file=sys.stderr)
    usage(1)


def out_name(d):
    return d.name.replace(" ", "_")


def take_option(args, flag):
    """Remove `flag VALUE` or `flag=VALUE` from args; return VALUE (last one) or None."""
    value, rest, i = None, [], 0
    while i < len(args):
        a = args[i]
        if a == flag and i + 1 < len(args):
            value = args[i + 1]
            i += 2
            continue
        if a.startswith(flag + "="):
            value = a[len(flag) + 1:]
        else:
            rest.append(a)
        i += 1
    args[:] = rest
    return value


def cmd_run(args):
    if not args:
        usage(1)
    d = dataset_dir(args[0])
    out = Path("out") / out_name(d)
    # our own flags; everything else goes to unet/predict.py
    gaussian = os.environ.get("GAUSSIAN", "0") not in ("", "0")
    backend = "numpy"
    rest = []
    it = iter(args[1:])
    for a in it:
        if a == "--gaussian":
            gaussian = True
        elif a == "--torch":
            backend = "torch"
        elif a == "--backend":
            backend = next(it, backend)
        elif a.startswith("--backend="):
            backend = a.split("=", 1)[1]
        else:
            rest.append(a)
    check_packages(torch=(backend == "torch"))
    print(f"== U-Net spots ({backend}): {d.as_posix()} -> {out.as_posix()}", flush=True)
    weights = ["--weights", os.environ["WEIGHTS"]] if os.environ.get("WEIGHTS") else []
    py("unet/predict.py", d, "--out", out, "--max-figures", "1000", "--backend", backend,
       *weights, *rest)
    if gaussian:
        print(f"== Gaussian fits: {d.as_posix()} -> {out.as_posix()}", flush=True)
        py("gaussian/gaussian_fit.py", d, "--outdir", out)
    print(f"done: figures in {(out / 'images').as_posix()}, numbers in {(out / 'quant').as_posix()}")


def cmd_map(args):
    if not args:
        usage(1)
    dirs, rest = [], []
    for i, a in enumerate(args):
        if a.startswith("--"):
            rest = args[i:]
            break
        dirs.append(dataset_dir(a))
    check_packages()
    print("== defect map: " + " ".join(d.as_posix() for d in dirs), flush=True)
    py("defect_map/run_map.py", *dirs, *rest)


def cmd_train(args):
    args = list(args)

    def setting(flag, env, default):
        v = take_option(args, flag)
        return v if v is not None else os.environ.get(env, default)

    sweep_k = setting("--sweep-k", "SWEEP_K", "3")
    epochs = setting("--epochs", "EPOCHS", "20")
    seed = setting("--seed", "SEED", "0")
    fp_weight = setting("--fp-weight", "FP_WEIGHT", "0")
    device = setting("--device", "DEVICE", "auto")
    n_train = setting("--n-train", "N_TRAIN", "2000")
    n_val = setting("--n-val", "N_VAL", "200")
    target = setting("--target", "TARGET", "core")
    if target not in ("core", "halo"):
        sys.exit(f"--target must be core or halo, not {target}")
    force = os.environ.get("FORCE_DATA", "0") == "1"
    if "--force-data" in args:
        args.remove("--force-data")
        force = True

    syn = Path("out/train/synthetic")
    suffix = "" if sweep_k == "3" else f"_k{sweep_k}"
    train_dir = syn / f"train_sweep{suffix}"
    val_dir = syn / f"val_sweep{suffix}"
    run_dir = Path("out/train") / f"unet{'_halo' if target == 'halo' else ''}_k{sweep_k}_fp{fp_weight}_s{seed}"

    print("== 1/4 Python packages", flush=True)
    check_packages(torch=True)
    train_sets, held_out = dataset_folders()
    if not train_sets:
        sys.exit(f"No dataset folders in {TRAINING.relative_to(ROOT).as_posix()}/: put the training data there")
    val_sets = held_out or train_sets  # nothing held out: validate on fresh images of the training data
    train_tags = ",".join(source_tag(d) for d in train_sets)
    val_tags = ",".join(source_tag(d) for d in val_sets)
    print(f"training data: {', '.join(d.name for d in train_sets)} ({TRAINING.relative_to(ROOT).as_posix()}/)")
    print(f"validation data: {', '.join(d.name for d in val_sets)}"
          + ("" if held_out else " (nothing else in datasets/, so the training data itself)"))
    lib = syn / "library"
    lib_key = " ".join(sorted({source_tag(d) for d in train_sets + val_sets}))
    print(f"== 2/4 spot library and backgrounds ({lib.as_posix()})", flush=True)
    if force or not (ROOT / lib / "backgrounds").is_dir() or stamp(lib) not in (None, lib_key):
        py("synthetic/sort_spots.py", *[d.relative_to(ROOT) for d in train_sets + held_out], "--out", lib)
        (ROOT / lib / "sources.txt").write_text(lib_key + "\n")
        force = True  # new library: the stacks below are stale
    else:
        print("exists, skipping (FORCE_DATA=1 or --force-data to rebuild)")
    print(f"== 3/4 synthetic {sweep_k}-frame stacks", flush=True)
    if not force and target == "halo" and not has_halos(ROOT / train_dir / "shard_000.npz"):
        print("the synthetic data has no halo labels (made before 2026-12-17): rebuilding it")
        force_data = True
    else:
        force_data = force
    if (force_data or not (ROOT / train_dir / "shard_000.npz").is_file()
            or stamp(train_dir) not in (None, train_tags)):
        py("synthetic/make_synthetic.py", "--library", lib, "--n", n_train,
           "--include", train_tags, "--sweep", sweep_k, "--out", train_dir)
        (ROOT / train_dir / "sources.txt").write_text(train_tags + "\n")
    else:
        print(f"{train_dir.as_posix()} exists, skipping")
    if (force_data or not (ROOT / val_dir / "shard_000.npz").is_file()
            or stamp(val_dir) not in (None, val_tags)):
        py("synthetic/make_synthetic.py", "--library", lib, "--n", n_val,
           "--include", val_tags, "--seed", "1", "--sweep", sweep_k, "--out", val_dir)
        (ROOT / val_dir / "sources.txt").write_text(val_tags + "\n")
    else:
        print(f"{val_dir.as_posix()} exists, skipping")
    print(f"== 4/4 training -> {run_dir.as_posix()}", flush=True)
    py("unet/train.py", "--sweep-k", sweep_k, "--epochs", epochs, "--seed", seed,
       "--fp-weight", fp_weight, "--device", device, "--train", train_dir, "--val", val_dir,
       "--target", target, "--out", run_dir, *args)
    py("unet/export_numpy.py", run_dir / "weights.pt", "--check")
    print(f"done: {(run_dir / 'weights.pt').as_posix()} (PyTorch) and "
          f"{(run_dir / 'weights.npz').as_posix()} (numpy)")
    flag = "--halo-weights" if target == "halo" else "--weights"
    print(f'use:  python afm.py run "Dataset 2" {flag} {(run_dir / "weights.npz").as_posix()}')


def stamp(folder):
    """The datasets a library or synthetic set was made from (sources.txt), or None if not recorded."""
    f = ROOT / folder / "sources.txt"
    return f.read_text().strip() if f.is_file() else None


def has_halos(shard):
    """True if a synthetic shard holds halo labels (an absent file counts as True: it gets made anyway)."""
    if not shard.is_file():
        return True
    import numpy as np
    with np.load(shard) as z:
        return "halos" in z.files


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def cmd_clean(args):
    if args and args[0] == "--all":
        print("removing out/ contents (results, synthetic data, trained models)")
        for p in OUT.iterdir():
            if p.name != ".gitkeep":
                remove(p)
        for p in list(ROOT.rglob("__pycache__")):
            if p.is_dir() and DATASETS not in p.parents:
                shutil.rmtree(p, ignore_errors=True)
    elif args:
        d = dataset_dir(args[0])
        print(f"removing out/{out_name(d)}")
        remove(OUT / out_name(d))
    else:
        print("removing every dataset's results in out/ (out/train kept; --all removes it too)")
        for p in OUT.iterdir():
            if p.name not in (".gitkeep", "train"):
                remove(p)


def main(argv):
    OUT.mkdir(exist_ok=True)
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    commands = {"run": cmd_run, "map": cmd_map, "train": cmd_train, "clean": cmd_clean}
    if cmd in commands:
        commands[cmd](args)
    elif cmd in ("-h", "--help", "help", ""):
        usage(0)
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        usage(1)


if __name__ == "__main__":
    main(sys.argv[1:])

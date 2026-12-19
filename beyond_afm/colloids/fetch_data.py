"""Fetch the trackpy `bulk_water` example video (300 PNG frames, 1 um latex spheres in water,
24 fps) from github.com/soft-matter/trackpy-examples into beyond_afm/data/bulk_water/."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import DATA


def main():
    if DATA.exists() and any(DATA.glob("*.png")):
        print(f"{DATA} already has the frames")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "tpx"
        run = lambda *a: subprocess.run(a, check=True)  # noqa: E731
        run("git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
            "https://github.com/soft-matter/trackpy-examples", str(repo))
        run("git", "-C", str(repo), "sparse-checkout", "set", "sample_data/bulk_water")
        DATA.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(repo / "sample_data" / "bulk_water", DATA)
    print(f"Copied {len(list(DATA.glob('*.png')))} frames to {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

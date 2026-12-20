"""Download Dotti et al.'s labelled Ca2+ spark movies (Zenodo record 10391727, ~2 GB) into
beyond_afm/data/sparks_dotti/ (git-ignored) and unpack them.

    python beyond_afm/sparks_real/fetch_data.py

Their published network and evaluation code are on GitHub (github.com/dottipr/sparks_project; the
trained network_100000.pth is in models/saved_models.zip.001/.002 there, and also in
github.com/r-janicek/xytCalciumSignalsDetection under DL_model/models/saved_models/).
"""
import urllib.request
import zipfile
from pathlib import Path

from common import DATA

RECORD = "https://zenodo.org/records/10391727/files/{}?download=1"
FILES = ["class_label_masks.zip", "event_label_masks.zip", "original_recordings.zip"]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        z = DATA / name
        if not z.exists():
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(RECORD.format(name), z)
        with zipfile.ZipFile(z) as f:
            f.extractall(DATA)
        z.unlink()
    print(f"{len(list(DATA.glob('*_video.tif')))} movies in {DATA}")


if __name__ == "__main__":
    main()

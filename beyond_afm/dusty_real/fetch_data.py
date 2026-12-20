"""Download the Greifswald four-camera dusty plasma images (Zenodo, CC BY 4.0) into
beyond_afm/data/dusty_real/ (git-ignored):
    d1 = record 15294730, May 2023 parabolic flight (Melzer et al., Phys. Rev. E 111, 045214 (2025)), 146 MB
    d2 = record 15672864, September 2024 parabolic flight, 168 MB

    python beyond_afm/dusty_real/fetch_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

DEST = Path(__file__).resolve().parents[2] / "beyond_afm" / "data" / "dusty_real"
RECORDS = {"d1": ("15294730", "zenodo_15294730_data_pre_111_045214.zip"),
           "d2": ("15672864", "zenodo_15672864_data.zip")}

for d, (rec, name) in RECORDS.items():
    if (DEST / d / "zenodo" / "cam1").exists():
        continue
    url = f"https://zenodo.org/records/{rec}/files/{name}?download=1"
    print("downloading", url, flush=True)
    data = urllib.request.urlopen(url).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(DEST / d)
print("images in", DEST)

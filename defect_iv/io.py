"""Raw loader for the C-AFM bias sweeps: signed current in nA, [row = slow, col = fast].

Facts this module relies on (checked in Step 0, see docs/contract.md):

* ``wData`` is (256, 256, 8) float32 with axes [fast, slow, channel]; layers 6 and 7 are
  CurrentTrace and CurrentRetrace in amperes (channel labels are read and checked).
* Images are stored in spatial orientation whatever the slow-scan direction: a down scan
  (``ScanDown: 1``) and the following up scan line up without flipping. Only the time order
  of the rows differs: row 0 is acquired first in an up scan and last in a down scan.
* Each bias step is a down scan followed by an up scan. Dataset 1 has no down scan at +2 V
  (file MoS2_0024 is absent), so its +2 V step has one scan and no repeat.

Nothing here flattens, offset-corrects or otherwise changes the current.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO / "Datasets"

CHANNEL_LAYERS = {"trace": 6, "retrace": 7}
CHANNEL_LABELS = {"trace": "CurrentTrace", "retrace": "CurrentRetrace"}
CHANNELS = ("trace", "retrace")

BIAS_STEP_V = 0.1
SWEEP_SIGN = {1: -1, 2: +1, 3: -1, 4: +1}  # sign of dV/d(acquisition order), from the task table
CLIP_NA = 20.0  # amplifier rail (|I|); the auditor confirms the real saturation value
CLIP_TOL_NA = 0.05  # |I| >= CLIP_NA - CLIP_TOL_NA counts as clipped


class BiasOrderError(RuntimeError):
    """Bias read from the wave notes disagrees with the expected file order."""


@dataclass(frozen=True)
class Scan:
    """One .ibw file. Current is raw and signed (nA), arrays are [row = slow, col = fast].

    Pixel (r, c) has centre x_nm = (c + 0.5) * dx_nm, y_nm = (r + 0.5) * dy_nm, origin at the
    lower-left corner (row 0 at the bottom, as plotted with origin="lower").
    """

    dataset: int
    file: str  # stem, e.g. "MoS2_0025"
    file_number: int  # 25
    acq_index: int  # 0-based position in the dataset, sorted by file number
    bias_V: float  # SurfaceVoltage, snapped to the 0.1 V grid
    bias_note_V: float  # SurfaceVoltage exactly as in the wave note
    step_index: int  # 0-based bias step in acquisition order
    repeat: int  # 0 = down scan (first of the pair), 1 = up scan (second)
    has_repeat: bool  # False when the bias step has a single scan
    scan_down: bool  # ScanDown from the note
    saved_at: datetime  # Date + Time from the note (written when the frame is saved)
    line_rate_Hz: float  # ScanRate: scan lines per second
    fast_size_nm: float
    slow_size_nm: float
    current_nA: dict  # channel -> float64 [row, col], signed, raw
    note: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.current_nA["trace"].shape

    @property
    def dx_nm(self) -> float:
        return self.fast_size_nm / self.shape[1]

    @property
    def dy_nm(self) -> float:
        return self.slow_size_nm / self.shape[0]

    def coords_nm(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre coordinates (X, Y) in nm, each shaped like the image."""
        ny, nx = self.shape
        return np.meshgrid((np.arange(nx) + 0.5) * self.dx_nm, (np.arange(ny) + 0.5) * self.dy_nm)

    def clipped(self, channel: str) -> np.ndarray:
        """Boolean mask of pixels at the amplifier rail."""
        return np.abs(self.current_nA[channel]) >= CLIP_NA - CLIP_TOL_NA

    def row_time_s(self, row) -> np.ndarray:
        """Seconds from the start of this scan at which a row was acquired (row centre)."""
        row = np.asarray(row, dtype=float)
        ny = self.shape[0]
        k = (ny - 1 - row) if self.scan_down else row
        return (k + 0.5) / self.line_rate_Hz

    @property
    def duration_s(self) -> float:
        return self.shape[0] / self.line_rate_Hz

    @property
    def start_time(self) -> datetime:
        """Estimated start of the scan, assuming saved_at is the end of the scan."""
        from datetime import timedelta
        return self.saved_at - timedelta(seconds=self.duration_s)


def note_value(note: str, key: str) -> str | None:
    m = re.search(rf"(?m)^{re.escape(key)}:\s*(.*?)\s*$", note)
    return m.group(1) if m else None


def _read_wave(path: Path):
    from igor2 import binarywave
    wave = binarywave.load(str(path))["wave"]
    note = wave["note"]
    note = (note.decode("latin1") if isinstance(note, bytes) else note).replace("\r", "\n")
    labels = [lab.decode("latin1") if isinstance(lab, bytes) else lab for lab in wave["labels"][2]]
    return np.asarray(wave["wData"], dtype=np.float64), note, labels


def load_scan(path: Path, dataset: int, acq_index: int) -> Scan:
    """Load one file. step_index / repeat / has_repeat are filled in by load_dataset."""
    path = Path(path)
    data, note, labels = _read_wave(path)
    if data.ndim != 3 or data.shape[2] < 8:
        raise ValueError(f"{path.name}: unexpected wData shape {data.shape}")
    # labels[0] is the dimension label; layer k has label labels[k + 1]
    for ch, layer in CHANNEL_LAYERS.items():
        if labels[layer + 1] != CHANNEL_LABELS[ch]:
            raise ValueError(f"{path.name}: layer {layer} is {labels[layer + 1]!r}, "
                             f"expected {CHANNEL_LABELS[ch]!r}")
    fast_m = float(note_value(note, "FastScanSize") or note_value(note, "ScanSize"))
    slow_m = float(note_value(note, "SlowScanSize") or note_value(note, "ScanSize"))
    points, lines = int(float(note_value(note, "ScanPoints"))), int(float(note_value(note, "ScanLines")))
    if data.shape[0] != points or data.shape[1] != lines:
        raise ValueError(f"{path.name}: wData {data.shape[:2]} does not match "
                         f"ScanPoints x ScanLines = {points} x {lines}")
    bias_note = float(note_value(note, "SurfaceVoltage"))
    bias = round(bias_note / BIAS_STEP_V) * BIAS_STEP_V
    bias = 0.0 if abs(bias) < 1e-9 else round(bias, 10)
    saved = datetime.strptime(f"{note_value(note, 'Date')} {note_value(note, 'Time')}",
                              "%Y-%m-%d %I:%M:%S %p")
    current = {ch: data[:, :, layer].T * 1e9 for ch, layer in CHANNEL_LAYERS.items()}
    return Scan(dataset=dataset, file=path.stem, file_number=int(re.findall(r"\d+", path.stem)[-1]),
                acq_index=acq_index, bias_V=bias, bias_note_V=bias_note, step_index=-1, repeat=-1,
                has_repeat=False, scan_down=bool(int(float(note_value(note, "ScanDown") or 0))),
                saved_at=saved, line_rate_Hz=float(note_value(note, "ScanRate")),
                fast_size_nm=fast_m * 1e9, slow_size_nm=slow_m * 1e9, current_nA=current, note=note)


def assign_steps(scans: list[Scan], sweep_sign: int) -> list[Scan]:
    """Group consecutive scans by bias and check the order. Raises BiasOrderError.

    Checks: the bias moves by exactly one 0.1 V step, in the sweep direction, between
    groups; each group holds two scans (down then up), except that a single scan is
    allowed at the first or last step (marked has_repeat=False).
    """
    from dataclasses import replace
    groups: list[list[Scan]] = []
    for s in scans:
        if abs(s.bias_note_V - s.bias_V) > 1e-3:
            raise BiasOrderError(f"{s.file}: bias {s.bias_note_V} V is off the 0.1 V grid")
        if groups and abs(groups[-1][0].bias_V - s.bias_V) < 1e-6:
            groups[-1].append(s)
        else:
            groups.append([s])
    for g0, g1 in zip(groups, groups[1:]):
        step = (g1[0].bias_V - g0[0].bias_V) * sweep_sign
        if abs(step - BIAS_STEP_V) > 1e-6:
            raise BiasOrderError(f"bias jumps {g0[0].bias_V:+.2f} -> {g1[0].bias_V:+.2f} V "
                                 f"between {g0[-1].file} and {g1[0].file} (sweep sign {sweep_sign:+d})")
    out = []
    for k, g in enumerate(groups):
        if len(g) > 2:
            raise BiasOrderError(f"{len(g)} scans at {g[0].bias_V:+.2f} V ({g[0].file}..)")
        if len(g) == 1 and 0 < k < len(groups) - 1:
            raise BiasOrderError(f"single scan at {g[0].bias_V:+.2f} V ({g[0].file}) inside the sweep")
        if len(g) == 2 and not (g[0].scan_down and not g[1].scan_down):
            raise BiasOrderError(f"step {g[0].bias_V:+.2f} V is not a down scan then an up scan")
        for s in g:
            rep = (0 if s.scan_down else 1)
            out.append(replace(s, step_index=k, repeat=rep, has_repeat=len(g) == 2))
    return out


def dataset_dir(dataset: int, root: Path | None = None) -> Path:
    return Path(root or DATA_ROOT) / f"Dataset {dataset}"


def load_dataset(dataset: int, root: Path | None = None) -> list[Scan]:
    """All scans of one dataset in acquisition order, with the bias order checked."""
    paths = sorted(dataset_dir(dataset, root).glob("*.ibw"),
                   key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not paths:
        raise FileNotFoundError(f"no .ibw files in {dataset_dir(dataset, root)}")
    nums = [int(re.findall(r"\d+", p.stem)[-1]) for p in paths]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        raise BiasOrderError(f"dataset {dataset}: file numbers are not contiguous")
    scans = [load_scan(p, dataset, i) for i, p in enumerate(paths)]
    return assign_steps(scans, SWEEP_SIGN[dataset])

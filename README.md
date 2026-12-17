# CANnet
This is a project repo for Problem 1.24 of the AI Microscopy Hackathon '26, used to prototype a machine learning framework for the automated identification and tracking of defects in imagery from Conductive Atomic Force Microscopy in MoS2.  CANnet stands for "Conductive Atomic Neural" net.

<img src="figs/logo.jpeg" alt="screenshot" align="right" width="300">

It was developed as research code by "TeamCancancan" at Imperial College London. That team consisted of the following group members:
### **Department of Materials**
- Julia V Svae (Undergraduate)
- Joel A Harock (MSc Student)
- Maryam A Sarwar (MSc Student)
- Michael Dunn (MSc Student)
### **Department of Chemistry**
- Jon Hiew (MSci Student)
- Fei Hong (MSci Student)

This is a rapid prototype, so most of the code here is LLM-written or tuned, along with documentation. It's primarily meant to serve as a proof-of-concept for how CAFM conductive spots could be identified going forward.
## Quick start (`afm.py`)
Start by either downloading or cloning the repository. To run the pre-trained net on a dataset of interest, run
```bash
python afm.py run "Dataset 1"
```
from the repository root,
with "Dataset 1" substituted for a dataset folder contained in `datasets`. Your own CAFM datasets can be introduced, provided they match the output format of the original data (256x256, `*.ibw`). An interpolant and estimated position of detected defects in every frame can be recovered using
```bash
python afm.py map "Dataset 1"
```
in a similar fashion. Output files are output into the `out` folder and are labelled by dataset. Training code is also included, and can be run from 
```bash
python afm.py train
```
assuming pytorch is installed. Training is performed out of the folder `training` by default. Do note that you need to manually select your weights if you train your own net.



## Example Results

The following are some example tracking, identification results (Dataset 2, excluded from training data):

<table><tr>
<td valign="top"><img src="figs/tracking_D2.gif" alt="Dataset 2 bias sweep with tracked defects" width="460"></td>
<td valign="top"><img src="figs/unet_vs_classical_D2.png" alt="U-Net probability vs classical detection, Dataset 2 at -1.7 V" width="300"></td>
</tr></table>

*Left: Dataset 2, one frame per bias from −2 V to +2 V (`python afm.py map 1 2`). Cyan: what the U-Net
finds in that frame. White: each defect's "true" area, placed at its tracked position, also where
the defect is invisible (the −1.5 to −0.7 V plateau).
Right: one bias-averaged image (−1.7 V), then the core and halo models' probabilities for it. The
classical detector (green +, dashed half-max border) finds only A; the U-Net also finds the faint
defect B, which is barely visible in that one image but is clear across the neighbouring biases it
sees. Each spot (cyan) lies inside a halo (white dashed), so both are kept, and the halos are left
out of the background current.*

![Tracked defects A and B in Dataset 2 at eight biases](figs/tracking_D2.png)

*The same two defects (A, B) at eight biases. The white contours stay on the defects as the dark
spots at +V turn into faint bright spots and the dark core with a bright ring at −2 V.*

## Repository layout

| Folder | Contents | Docs |
|---|---|---|
| `afm.py` | the one entry point: `run`, `map`, `train`, `clean` | `python afm.py` |
| `datasets/`, `training/` | `.ibw` sweeps: held out (D2, D4) and used for training (D1, D3) | |
| `synthetic/` | real-spot library and synthetic training data | [synthetic/README.md](synthetic/README.md) |
| `unet/` | the two U-Nets: architecture, training, prediction, tracking, weights | [unet/README.md](unet/README.md) |
| `defect_map/` | drift model, tracking and "true" defect areas over a whole session | [defect_map/README.md](defect_map/README.md) |
| `IV_plotting/` | I-V, dI/dV and mid-gap-state analysis of a `spots.csv` | docstring of `IV_Graphing.py` |
| `out/` | every generated file | [out/README.md](out/README.md) |

## Architecture

Two U-Nets with identical architecture run on every image. The **core** model segments each spot's
half-max region, and the **halo** model segments the wider region where the spot's profile is still
at least 10 % of its peak. Both are trained only on synthetic images built from real spots and
backgrounds ([synthetic/README.md](synthetic/README.md)), and both run in numpy at prediction time.

The network is a 4-level U-Net (widths 8-16-32-64-128, 486,553 parameters). It takes the frames at
V − 0.1, V and V + 0.1 as 3 channels, binned to 128 × 128. Its diagram and details are in
[unet/README.md](unet/README.md#architecture-modelpy-mirrored-in-numpy_unetpy).

### Prediction (`python afm.py run N` → `unet/predict.py`)

```mermaid
flowchart TD
    A[".ibw files"] --> B["average Trace, Retrace and both frames per bias; line-flatten"]
    B --> C["stack with neighbouring biases; bin, normalise, 4 flips"]
    C --> CORE["core U-Net"] --> HC["hysteresis 0.5 / 0.3, ≥ 20 px → spots"]
    C --> HALO["halo U-Net"] --> HH["hysteresis → halo mask"]
    HC --> F["keep spots ≥ 90 % inside a halo"]
    HH --> F
    HH --> BG
    F --> S["per spot: size, position, mean current ± unc."]
    F --> BG["background current outside spots and halos"]
    S --> T["tracking across biases → track_id"]
    T --> O1[("spots.csv, tracks.csv")]
    BG --> O2[("background.csv")]
```

Probabilities are the mean over the 4 flips and are upsampled ×2 back to the scan's resolution.
Uncertainties combine noise (taken from ½(Trace − Retrace)) and frame-to-frame repeatability.
Tracking takes the most mutually consistent images as a baseline that fixes the defects
([unet/README.md](unet/README.md#tracking-trackingpy)). Output files are described in
[out/README.md](out/README.md). `python afm.py map` runs the same two nets on every single frame of a session. It then
fits one drift path, tracks each defect onto its detections, and stacks the regions into a "true"
area per defect (see [defect_map/README.md](defect_map/README.md)).

### Training (`python afm.py train`)

```mermaid
flowchart TD
    TR["training/ (D1, D3)"] --> SS["sort_spots.py: good spot cut-outs + spot-free backgrounds"]
    HO["datasets/ (held out)"] --> SS
    SS --> MT["make_synthetic.py --sweep 3: 2000 stacks from training/"]
    SS --> MV["make_synthetic.py --sweep 3: 200 stacks from datasets/"]
    MT --> L["load: bin, normalise; labels = cores, or halos with --target halo"]
    MV --> L
    L --> TL["train.py: 20 epochs, batch 16, BCE + Dice, AdamW, one-cycle lr 6e-3"]
    TL --> W[("weights.pt: best val Dice with ≤ 0.5 false regions/img → weights.npz")]
```

The core and halo runs use the same data. `--target` only chooses which labels the loss sees.
Settings are in [unet/README.md](unet/README.md#train).

## License

CANnet is released under the GNU General Public License v3.0. See [LICENSE](LICENSE).

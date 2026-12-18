# Accept/reject classifier for U-Net detections (experimental)

A second stage after the core U-Net, as in two-stage detectors ("false-positive reduction"):
the U-Net proposes regions, and a small CNN looks at a 32 x 32 binned-px crop around each one
(the 3 input frames, the U-Net probability and the region's own mask) and answers "real spot?".

    python reject/cascade.py build --core <core>.pt --shards <synthetic dirs> --seed-thr 0.3 --out cand.npz
    python reject/cascade.py train --train cand_a.npz cand_b.npz --val cand_val.npz --out clf.pt [--kind features] [--width 4]
    python reject/cascade.py eval --core <core>.pt --halo <halo>.pt --clf clf.pt --out eval.csv

Train the classifier on synthetic images the U-Net never saw (here 6000 new images, seeds 2-4,
D1/D3 spots): on its own training images the U-Net makes few, unrepresentative mistakes.
`unet/train.py` also writes `false_marks.csv` (every false region on the validation set, every epoch).

Result (2026-12-18, 3 U-Net seeds, separate core/halo nets from the joint-net study, classifier
trained on candidates at seed 0.3 and 0.2, last epoch, scored on the D2/D4-style validation set):

| | params | faint recall at 0.1 / 0.05 false per image | false/img at default 0.5 | D2 frames hits / off |
|---|---|---|---|---|
| core alone | 486k | never reaches 0.1 | 0.40 | 133 / 20 |
| core + halo net | +486k | 0.77 / never | 0.24 | 130 / 9 |
| core + CNN (width 8) | +18.5k | 0.77 / 0.74 | 0.17 | 129 / 8 |
| core + CNN (width 4) | +4.8k | 0.75 / 0.70 | 0.10 | 122 / 6 |
| core + logistic on 6 features | +7 | 0.75 / 0.60 | 0.22 | 130 / 10 |

Most false marks are background features far from any spot with high U-Net probability
(median 0.75-0.86), which is why a threshold cannot remove them and a second look can.

## Joint vs separate U-Nets, with and without the classifier (2026-12-18, 3 seeds)

`eval` takes a joint core + halo U-Net too (`--core joint.pt --halo joint.pt`: channel 0 proposes,
channel 1 filters); with `--halo` it also scores halo filter + classifier together. The joint
net got its own classifier, trained the same way on its own candidates.

| | faint recall at 0.1 / 0.05 false per image | false/img at default | D2 frames hits / off |
|---|---|---|---|
| joint U-Net | 0.77 (1 of 3 seeds) / never | 0.41 | 133 / 23 |
| joint U-Net + classifier | 0.74 / 0.70 | 0.21 | 128 / 11 |
| separate pair | 0.77 / never | 0.24 | 130 / 9 |
| separate pair + classifier | 0.76 / 0.73 | 0.13 | 129 / 4 |
| core U-Net alone + classifier | 0.77 / 0.74 | 0.17 | 129 / 8 |

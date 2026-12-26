# Beyond C-AFM: the spot pipeline on other kinds of data (experimental)

Our pipeline is generic: a small U-Net trained only on synthetic images segments bright spots
from three neighbouring frames, and a tiny CNN accepts or rejects each region. Here we ask which
other fields have the same problem without a good ML tool, and we try the pipeline on one of them.

## Candidate datasets (2026-12-19)

| Field | Data | What the spots are | ML tools today | Fit for us |
|---|---|---|---|---|
| Soft matter / colloids | [trackpy examples](https://github.com/soft-matter/trackpy-examples) (bulk_water, 300 frames) | 1 um beads in brightfield | Almost all classical (trackpy, Crocker-Grier). | **Tried below.** Public, no labels, physics gives a check (Stokes-Einstein). |
| Dusty / complex plasma | [Microparticle cloud imaging and tracking](https://arxiv.org/abs/1911.01000) | laser-lit microparticles | A few papers ([compact U-Net, 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10890024/)), no common tool. | Strong: dense, faint, out-of-focus particles, like the colloids. |
| Cardiac Ca2+ sparks | line-scan / 2D confocal ([DL classification, 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8607692/)) | short, faint local flashes | Mostly SparkMaster-style thresholds; one or two DL papers, small private data. | Good: faint transient spots, 3-frame input helps. Public data scarce. |
| Quantum-gas microscopes | site-resolved atom fluorescence ([unsupervised DL, 2023](https://doi.org/10.1038/s42005-023-01287-w), [classification, 2019](https://arxiv.org/abs/1904.08074)) | single atoms on a lattice | Deconvolution; DL only in a few labs. | Good physics fit, but lattice prior matters more than detection. Data mostly private. |
| Solar photosphere | magnetic / coronal bright points ([tracking, 2009](https://ar5iv.arxiv.org/html/0905.3138), [DL flux elements, 2020](https://arxiv.org/pdf/2008.12080)) | small bright points among granules | Mostly classical segmentation; few DL. | Good: faint spots on structured background (= our halo/false-mark problem). SDO/HMI data public. |
| Asteroids in TESS images | TESS full-frame images (public on AWS, `s3://stpubdata/tess`) ([DL detection, 2026](https://arxiv.org/abs/2605.12391)) | faint moving points among static stars | Brand-new DL work; classical shift-and-stack. | Reachable from here (AWS), but needs ephemerides for ground truth; static stars would be "false spots". |
| Single-particle tracking (fluorescence) | [ISBI 2012 particle tracking challenge](https://www.doi.org/10.1038/NMETH.2808), [Spot-On data](https://zenodo.org/records/834787) | vesicles, receptors, viruses | Served: deepBlink, Spotiflow, DeepTrack, TrackMate. | Benchmark with ground truth; we would not be first. |
| smFISH spots | [Spotiflow data](https://zenodo.org/records/10629709), [deepBlink](https://pmc.ncbi.nlm.nih.gov/articles/PMC8287908) | RNA molecules | Well served (Spotiflow, deepBlink, RS-FISH). | Skip, except as a benchmark. |
| Cell tracking | Cell Tracking Challenge | whole cells | Very well served (StarDist, Cellpose, TrackMate). | Not spot-like; skip. |

The least-served, best-fitting ones are colloids, dusty plasma, Ca2+ sparks and solar bright
points. ISBI and Spotiflow data are the place to benchmark against existing ML tools.

## Tried: colloids in water ([colloids/](colloids/))

See [colloids/README.md](colloids/README.md). In short: trained only on synthetic frames made
to look like the video, the U-Net finds about 2x more particles than tuned trackpy on synthetic
tiles at the same false-detection rate, and on the real video it gives 22 % more long tracks
with the same diffusion constant (0.43 um^2/s, Stokes-Einstein 0.43-0.49).

## Prototypes, synthetic only: dusty plasma, Ca2+ sparks, solar bright points ([prototype/](prototype/))

See [prototype/README.md](prototype/README.md). One generator per field, the same training and
scoring code. On unseen synthetic tiles at 0.5 false detections per tile the U-Net finds
0.92 / 0.80 / 0.87 of the spots vs 0.68 / 0.43 / 0.39 for the best hand-tuned LoG detector
(for sparks, even with the LoG given the true resting fluorescence). The classifier adds little
on these generators. No real data yet for dusty plasma and sparks.

## Following the Sun through a week of estimated magnetograms ([solar_evolution/](solar_evolution/README.md))

A second model after the H-alpha identification network ([solar_magnetograms/](solar_magnetograms/README.md)): one estimated map per day in, the field at any moment out, by rotation, flow and what lasts and what does not.

## Looking for something new in the old film ([solar_history/](solar_history/README.md))

The film networks run over 6,387 images of 1974 to 1992. At equal field, the leading side of a region is much fainter in H-alpha than the following side in the east of the disk and not in the west;
67 archive files look misdated or turned, 8 of Kitt Peak's magnetograms have plus and minus swapped, and 1,646 days without a magnetogram there have a map from film.

## Solar bright points on real Hinode data ([solar_bright_points/](solar_bright_points/README.md))

Scored against the Stokes V magnetogram taken seconds from each G-band frame (detectors see only
G band). Synthetic-trained nets lose to a plain LoG on real frames. A LoG that proposes plus a
small CNN taught by the magnetograms that decides beats every LoG: on unseen frames of its
training day 0.85 vs 0.73 of its 150 best detections per frame on flux; with one training hour
of a sunspot region added, 0.81 and 0.84 vs 0.58 and 0.55 of its 30 best on two later days of that
region, and 0.91 vs 0.86 (0.60 vs 0.50 on strong flux) on a different sunspot.

## Architecture study: "marking is easy, deciding is hard" ([archstudy/](archstudy/README.md))

LoG marks + a small CNN that decides (`reject/cascade.py`'s `SpotClassifier`, 18-75k parameters),
a heatmap (CenterNet-style) U-Net and the U-Net + classifier, compared on the same synthetic tiles.
The CNN needs to see what the label depends on: on dusty plasma two "tile context" channels take it
from 0.69 to 0.92 recall at 0.5 false per tile (U-Net + classifier 0.92; at 0.1 false 0.77 vs 0.61).
Colloids: heatmap U-Net best (0.86); LoG + CNN with duplicates merged ties the U-Net (0.84), and on the
real video with track hysteresis it gives 2,243 tracks of 25+ frames vs 1,581 (D 0.432 um^2/s).
Backported to CAFM: better than the bundled U-Net + classifier on synthetic images (0.87 vs 0.80 at
0.05 false per image) but more cautious on real Dataset 2 frames (113 vs 129 of 164 defect
sightings, 1 vs 8 false regions).

## Real Ca2+ sparks vs a published U-Net ([sparks_real/](sparks_real/README.md))

Dotti et al. 2024's labelled confocal movies and 22.6M-parameter 3D U-Net (reproduced exactly with
their code). DoG marks + a 74k-parameter CNN beat it on their 9 test movies: spark F1 0.523 vs 0.466
under their own metric, 0.52 vs 0.48 under a point metric, with our cut fixed on held-out training
movies.
Three classes (20 Dec): the paper still wins the class average (0.547 vs 0.453); best mix = binary
spark decider (0.523) + a long-window three-class decider for puffs (0.391; alone 0.435 vs 0.447)
and waves (0.444 vs 0.727).

## Follow-ups, 20 Dec: real dusty plasma, heatmap marks, CAFM real frames

- Real dusty plasma ([dusty_real/](dusty_real/README.md)): four-camera stereo images from parabolic
  flights (Melzer et al. 2025, Zenodo, CC BY), scored by a stereo check (all three other cameras see
  the particle within 1 px). Plain LoG, trackpy and a stereo-taught decider tie (93-94 % of the top
  4,000 marks confirmed); the synthetic-trained nets trail (heatmap U-Net 80 %).
- Heatmap marks + CNN decider: best synthetic detector for dusty plasma (0.81 recall at 0.1 false per
  tile) and colloids (0.76), worst on the real dusty frames (64 %); halves near-duplicates on the
  colloid video but gives shorter tracks.
- Colloids, second marks as negatives: no change on the real video; merging stays.
- CAFM: LoG decider + U-Net probability channel + fine-tune on Dataset 1's real frames: 125 of 164
  real sightings, 7 false (U-Net + CNN 129, 8).

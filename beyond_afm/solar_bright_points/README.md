# Solar bright points: synthetic prototype, then real Hinode G-band (2026-12-19)

The synthetic prototype is described in [../prototype/README.md](../prototype/README.md). Here the
U-Net trained on it runs on real images.

    python beyond_afm/solar_bright_points/real_hinode.py fetch     # 30 G-band + Ca II H frames from JAXA DARTS
    python beyond_afm/solar_bright_points/real_hinode.py run
    cd beyond_afm/solar_bright_points && python ca_curve.py

The fetch needs `data.darts.isas.jaxa.jp` reachable (allowed in the cloud environment on 2026-12-19).

**Data:** Hinode SOT/BFI level 1, 2007-03-01 10:00-10:30 UT, G band 4305 A, 0.054 arcsec/px
(39 km), one frame per minute, with the Ca II H frame taken ~3 s after each. The field holds
sunspot NOAA 10944 near disc centre; only the quiet Sun around it (62 % of the field, sunspot
plus a 25 px margin masked) is scored.

**Checks without ground truth:**

| | per frame | Ca II H bright (> 5 % above surroundings) |
|---|---|---|
| U-Net (default threshold 0.5) | 810 | 35 % |
| LoG at its synthetic 0.25-false-per-tile cut | 642 | 38 % |
| LoG, same count as the U-Net | 810 | 36 % |
| random quiet-Sun points | | 15 % |

Ranking only the strongest detections does not separate them either: of the top 25 to 800 per
frame, 41-36 % (U-Net) vs 44-36 % (LoG) are bright in Ca II H.

- **Sizes:** half-max diameter 192 +- 58 km; Utz et al. 2009 found 166 +- 31 km on Hinode G band
  at the same sampling (with a region-growing segmentation, so not exactly the same border).
- **Motion:** 54 % of detections have one within 5 px in the next minute; their mean
  displacement is 1.6 km/s, inside the 1-2 km/s of Utz et al. 2010 (mean lifetime 2.5 min). Both
  are rough, nearest-neighbour numbers.

![real](figs/hinode_real.png)

**Verdict:** on real G-band images the synthetic-trained U-Net is no better than a LoG blob
detector. Its 2x lead on synthetic tiles came from the generator: real granulation has bright
granule edges, fragmenting granules and textured lanes that the Voronoi model lacks, and the U-Net
marks some of those (810 per frame is far denser than the published quiet-Sun bright-point
densities). The C-AFM pipeline avoided this by pasting real spots onto real backgrounds.

**Next steps if we continue:** build training images from real G-band frames (bright points
masked using Ca II H plus G-band contrast, then synthetic ones pasted back, as `synthetic/` does
for AFM), or train on radiative MHD simulations (e.g. MURaM) where the magnetic field marks the
true bright points. The Ca II H agreement here is the score to beat.

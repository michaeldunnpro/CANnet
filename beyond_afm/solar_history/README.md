# Looking for something new in the old film

The networks of [`../solar_magnetograms/`](../solar_magnetograms/README.md) turn an H-alpha image into a map of the magnetic field. Here they are run over the film of 1974 to 1992 (6,387 images from Kanzelhöhe in Austria and Mitaka in Tokyo), and
the film and its maps are held against 2,470 magnetograms of Kitt Peak, in search of things nobody has written down. Every question has its rules in the head of its file, committed before the film was looked at.

| file | question |
|---|---|
| `lead_follow.py` | does H-alpha look the same over the leading and the following side of a region, where the field is equally strong? |
| `archive_audit.py` | which files of the three archives are misdated, mirrored, turned, or have plus and minus the wrong way round? |
| `births.py` | which regions grew fastest, and did any beat the record holders of 2014 and 2017? |
| `gap_days.py` | maps for the days on which Kitt Peak has no magnetogram |

"New" here means: not found in a search of the literature on 26 December 2026. It does not mean that nobody has ever seen it.

## 1. The same field shines differently on the two sides of a region (26 December 2026)

At equal measured field, the leading side of an active region is much fainter in H-alpha than the following side while the region is in the eastern half of the disk; the difference shrinks as the region crosses the disk and is gone, or turned
round, in the west. In plage, as a share of the mean excess brightness (figure `limb_side.png`):

| | 32° east | middle | 33° west | regions |
|---|---|---|---|---|
| Kanzelhöhe's film, 1974 to 1992, against Kitt Peak (the test) | -40 % [-48, -32] | -4 % [-9, 0] | +23 % [+16, +30] | 3,380 on 1,705 days |
| Mitaka's film, the same years (second test) | -76 % [-89, -63] | -20 % [-28, -12] | +17 % [+7, +28] | 1,390 on 667 days |
| Kanzelhöhe's camera since 2010, against SDO (where it was first seen) | -40 % [-49, -31] | -22 % [-31, -12] | +3 % [-7, +14] | 724 on 528 days |
| calcium K, the same regions since 2010 | -7 % [-10, -4] | -4 % [-7, -1] | -4 % [-7, -1] | 588 |

Near sunspots it is the same and stronger.

- **Both rules are met.** The slope with longitude is above 0 in all four cases of hemisphere and leading sign, in each of the three H-alpha sets, with its whole 95 % interval. The leading side is fainter at the middle of the disk in all four
  cases in all three sets too; on Kanzelhöhe's film that rests on the northern hemisphere, and the south is close to 0.
- **Not a fault of an instrument, as far as can be told:** two observatories, two magnetographs, and an effect that does not turn over where the leading sign does (between hemispheres and cycles), as a zero error would, four sunspot cycles. Moving the
  magnetogram by two pixels (7,000 km) either way changes the slope little. It does change the value at the middle, by about .005 of .05, so that part is less safe.
- **It goes with the sign, not with the place** (`why`, done after the test). Within a region, places nearer the limb are not brighter by themselves; places of the sign that stands on the limb side are.
- **It is H-alpha's own doing.** If the field simply leaned, a magnetograph would measure one side too weak and calcium K would show the same. It shows a tenth of it in plage. Our guess, not tested: dark H-alpha threads that lean outwards from
  the region hide more of one side than of the other, depending on where we stand.
- The network does not live on this: its share of right signs is the same at the middle of the disk as 30 degrees out.
- Literature: asymmetries of leading and following sides are well known for field, area, lifetime and the slant of the field (Howard 1974; [Shrauner and Scherrer 1994](https://dx.doi.org/10.1007/BF00712496) find the two sides leaning
  towards each other by about 9 degrees), and for averaged ultraviolet images ([2025](https://arxiv.org/pdf/2506.11713)). No paper was found that compares H-alpha on both sides at equal field, or its change across the disk.

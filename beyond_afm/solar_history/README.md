# Looking for something new in the old film

The networks of [`../solar_magnetograms/`](../solar_magnetograms/README.md) turn an H-alpha image into a map of the magnetic field. Here they are run over the film of 1974 to 1992 (6,387 images from Kanzelhöhe in Austria and Mitaka in Tokyo), and
the film and its maps are held against 2,470 magnetograms of Kitt Peak, in search of things nobody has written down. Every question has its rules in the head of its file, committed before the film was looked at.

| file | question |
|---|---|
| `lead_follow.py` | does H-alpha look the same over the leading and the following side of a region, where the field is equally strong? |
| `archive_audit.py` | which files of the three archives are misdated, mirrored, turned, or have plus and minus the wrong way round? |
| `births.py` | which regions grew fastest, and did any beat the record holders of 2014 and 2017? |
| `gap_days.py` | maps for the days on which Kitt Peak has no magnetogram |
| `meudon.py`, `lean.py` | why the two sides differ: does H-alpha get brighter where the lines of force lean towards us? On sharp images of Kanzelhöhe and Meudon |
| `calcium_side.py`, `old_film.py`, `old_lean.py` | was it so between 1948 and 1966, before daily magnetograms? The two sides told apart from calcium pictures alone |
| `old_maps.py` | the identification network on that film, checked against sunspot polarities measured at the time |
| `kodaikanal.py` | the same on plates of 1920 to 1924 |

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
- **It is H-alpha's own doing.** If the field simply leaned, a magnetograph would measure one side too weak and calcium K would show the same. It shows a tenth of it in plage. The reason is tested in
  section 5: gas threads that follow the field. (The first guess here, threads leaning outwards, was wrong. They lean inwards.)
- The network does not live on this: its share of right signs is the same at the middle of the disk as 30 degrees out.
- Literature: asymmetries of leading and following sides are well known for field, area, lifetime and the slant of the field (Howard 1974; [Shrauner and Scherrer 1994](https://dx.doi.org/10.1007/BF00712496) find the two sides leaning
  towards each other by about 9 degrees), and for averaged ultraviolet images ([2025](https://arxiv.org/pdf/2506.11713)). No paper was found that compares H-alpha on both sides at equal field, or its change across the disk.

## 2. Files that are misdated, turned, or have plus and minus swapped (26 December 2026)

Each of 8,857 files of the three archives (magnetograms, and film as maps of field strength) was held against all others within three days, each carried to its time by the Sun's rotation (`archive_audit.csv`, figure `archive_errors.png`).

- **67 files fit far better in some other way than as filed**: 38 of Kanzelhöhe, 14 of Mitaka, 15 of Kitt Peak. 53 meet the rule for a confirmed case. In 34, two archives by themselves point to the same error with r of .7 or more.
- The clearest are whole days off. In days to be added to the archive's date: Kanzelhöhe 6 Sep 1974 (+1), 22 Sep 1976 (+1), 27 Sep 1977 (+1), 8 Oct 1977 (+1), 6 Jun 1978 (+1), 29 Jun 1978 (-1), 4 Apr 1980 (-1), 7 Oct 1983 (+1), 17 Jan 1984
  (-3), 29 Apr 1984 (-1), 26 Apr 1986 (-1), 24 May 1986 (-2), 3 Jan 1988 (+1), 16 Aug 1989 (-1), 26 Jul 1990 (-1), 24 Nov 1990 (+2), 10 Jun 1991 (+2), 17 Feb 1992 (+1); Mitaka 2 Jul 1974 (+2), 23 Feb 1978 (+1), 19 Dec 1979 (+1),
  18 Mar 1980 (+2), 2 Jul 1983 (+2), 24 Jan 1985 (+1). Mitaka's 1 Nov 1981 and 17 Aug 1990 lie on their side, which may be the scan.
- **Eight magnetograms of Kitt Peak have plus and minus the wrong way round**: 26 Jul 1974, 28 Apr 1975, 30 Jul 1980, 1 and 2 Jul 1983, 22 Jul 1988, 20 Dec 1988, 15 Aug 1989. The neighbouring magnetograms and the film's own signs both say so.
  Two others that `full_disk_two_films.py` counts as swapped (2 Aug 1978, 18 Aug 1986) do not pass this stricter rule.
- 30 files match nothing near their date (24 of Mitaka, 4 of Kitt Peak, 2 of Kanzelhöhe), and no convincing place elsewhere was found for them.
- **How far to trust it.** Of 400 files spoilt on purpose, 84 % (date) to 89 % (mirrored) were found.
- **The witnesses outside the maps are mixed** (looked at afterwards). Kanzelhöhe's file headers repeat the archive's date, so if a date is wrong, it was wrong when the film was scanned. Mitaka filmed a date dial beside the Sun. Of the six
  Mitaka frames that are whole days off, the dial gives the date found here in two (20 Dec 1979, 20 Mar 1980), the archive's date in two (2 Jul 1983, 24 Jan 1985), a third date in one (21 Jul for 2 Jul 1974), and cannot be read in one. In the
  two where the dial sides with the archive, the image fits the other files far better on the date found here (.94 against .15, .84 against .21): perhaps the dial was not moved on that morning, but only the observatory's log can settle it.
- Literature: [Wenzler et al. 2006](https://www2.mps.mpg.de/homes/natalie/PAPERS/aa5752-06.pdf) went through 4,620 of Kitt Peak's days and set 2,886 aside for noise, clouds and the like; reversed signs or wrong dates are not mentioned
  there, nor in [Yeo et al. 2014](https://arxiv.org/abs/1408.1229). No list for the two films was found. The observatories may know of some of these.

## 3. The fastest-growing regions: no answer (26 December 2026)

The rule asked that growth on film follow growth on Kitt Peak's magnetograms with r of .6 before any growth on film counts. It is .08 for Kanzelhöhe and .11 for Mitaka. Within a day the film ranks the regions well (r .87), but its strength scale
jumps by about half from one day to the next, and growth is the difference of two days. Kitt Peak's own list (`births.csv`) starts with two entries that grow from nothing because the magnetogram before is blank in part (17 Aug 1991, 4 Sep 1982);
those after them (3 Aug 1988, 12 Feb 1980, 30 Jun 1990) stay below what the same sum gives for region 12673 on 3 to 4 September 2017, 8.8e20 Mx an hour. No record is claimed.

## 4. Maps for days without a Kitt Peak magnetogram (26 December 2026)

1,646 days of 1974 to 1992 with film but no file of Kitt Peak now have a map (`gap_days.py maps`, 50 MB, not in the repository). 718 of them have a magnetogram within 40 hours on either side, a median of 22 hours away. Held against it, 78.5 %
[77.1, 79.9] of the field has the right sign, and the strength agrees with r .88. The Sun's own change in that day counts against the maps. These are first maps only beside Kitt Peak's: Mount Wilson and Stanford measured the field in those years too.

## 5. Why: the gas threads of H-alpha, seen from the end or from the side (26 December 2026)

H-alpha shows gas strung along the lines of force. Where these lean towards us we look along the threads, down between them to the bright plage; where they lean away we see the threads from the side, one in front of the other, and they hide it.
The field of a region arches from one side to the other, so both sides lean inwards. In the east the following side then leans towards us and the leading side away from us, in the west it is the other way round (figure `why.png`).

The lean was worked out for each region from its magnetogram (field without currents, 12 thousand km up) and held against the brightness of plage in sharp images, with the strength of the field, the angle of view and, as a guard against
slips and errors of scale, the lean of the same field without its signs in the fit. The rules were stored after exploring half of Kanzelhöhe's days and before the other half, or any image of Meudon, was looked at. Per cent of the mean brightness of plage. The sign counts
+1 on the leading and -1 on the following side, so the whole difference of the two sides, as in section 1 and in the figures, is twice the first and last lines: it grows by 37 % (Kanzelhöhe) and 33 % (Meudon) from the middle of the disk to its western edge.

| | Kanzelhöhe, days kept aside | Meudon, middle of the line | Meudon, calcium K |
|---|---|---|---|
| regions, 28-day stretches | 1,246, 86 | 838, 77 | 794, 77 |
| leading less following side, change across the disk (sign x sine of longitude) | +18.6 [+15.5, +21.4] | +16.5 [+13.8, +19.3] | +4.1 [+3.0, +5.3] |
| lean towards us | +61.6 [+54.4, +69.1] | +48.8 [+43.3, +54.7] | +11.5 [+9.1, +14.0] |
| its west-east part | +67.5 [+59.9, +75.5] | +53.5 [+48.1, +59.2] | +12.2 [+9.6, +14.8] |
| its north-south part | +40.6 [+30.8, +49.9] | +34.3 [+26.1, +42.5] | +9.4 [+5.8, +13.3] |
| first line with the lean in the fit | +9.0 [+6.0, +11.7] | +9.3 [+6.6, +12.2] | +2.4 [+1.2, +3.7] |

- **All rules are met, on both telescopes.** The north-south part matters most as evidence: it has nothing to do with leading and following, east and west or the Sun's turning. The lean also shows within 15 degrees of the middle of the disk.
- **It explains about half** (.52 at Kanzelhöhe, .44 at Meudon) of the change across the disk. The rest is open. The calculated field is a plain one, without currents, from a magnetogram taken lower down than the gas; leaving it at several
  heights in the fit instead of one explains hardly more (exploring days: 8.4 to 9.0 left instead of 10.5).
- **Leading sides are also a little fainter wherever they stand** (about -5), which the lean does not touch. No explanation.
- **Not moving gas.** Gas moving along the line of sight would make one edge of the line brighter and the other darker. Half that difference is a fifth of the effect in the middle of the line (lean -10.1, sign x sine -3.2; the rule allowed a half).
- **A side find, without a rule:** that fifth is itself clear, -10.1 [-11.2, -9.0]. Where the lines lean towards us, the line is shifted to the red, as it would be if the gas of plage drains down along them, at about 1 km/s if the Sun's own turning,
  which shows in the same pictures, is used as the scale. Downflows of that order in plage are known; that they follow the slant of the field across whole regions we have not seen written down, nor searched for thoroughly.
- **Explored, without rules.** It is there at every strength of field (the whole difference grows by 31 to 49 % of plage's brightness from middle to edge, for five bands from 40 to 300 gauss) and in small and large regions alike. The same regions seen again 2 to 9 days later change as foretold
  (440 pairs of days, +21 % [+10, +32]). In close-ups of the Dutch Open Telescope, where the threads can be told apart (21 regions, Hinode's and SOHO's fields), brightness goes with the lean too (+12 % of the quiet Sun [+6, +19]), and the bright
  grains more (+18) than the dark threads between them (+7).
- Literature: the ingredients are known. The field of regions leans inwards by about 9 degrees on average ([Shrauner and Scherrer 1994](https://doi.org/10.1007/BF00712496), not read in full), and [Rutten 2007](https://arxiv.org/abs/astro-ph/0701379)
  explains bright grains of plage by looking along the threads. No paper was found that says H-alpha plage is brighter where the field leans towards us, or that this makes the two sides of a region differ.

## 6. Was it so before daily magnetograms? The film of 1948 to 1966 (26 December 2026)

The McMath-Hulbert Observatory in Michigan photographed the Sun in H-alpha and in calcium K in the same minute; NOAA keeps scans of the prints, both lines on 3,675 days between February 1948 and June 1966. There is no magnetogram for them. So
calcium K, which follows the strength of the field and hardly shows the effect, is the ruler, and a small network that sees calcium alone says which places lead and which follow (taught on 1974 to 2026, right for 78 % of plage on days it
did not learn from, and honest about its doubts). It never sees H-alpha, so it cannot carry the answer in. Rules stored before the fit was run on any film (figure `old_film.png`). Leading less following side, change across the disk (sign x
sine of longitude), per cent of the mean brightness of plage (as in section 5, the whole difference of the two sides is twice this):

| | change across the disk | at the middle | regions |
|---|---|---|---|
| since 2010, sides from magnetograms | +16.9 [+14.8, +19.0] | -3.9 [-4.8, -3.0] | 4,076 |
| since 2010, sides from calcium alone | +17.8 [+12.5, +23.0] | +1.3 [-0.5, +3.0] | 4,211 |
| **1948 to 1966, sides from calcium alone** | **+16.4 [+13.1, +19.7]** | -4.0 [-5.5, -2.5] | 16,991 on 3,027 days |
| 1948 to 1953 | +13.8 [+7.6, +20.1] | -2.4 [-5.4, +0.5] | 4,921 |
| 1954 to 1960 | +18.4 [+13.4, +23.3] | -3.9 [-5.9, -1.9] | 7,510 |
| 1961 to 1966 | +15.1 [+8.5, +21.7] | -6.3 [-9.4, -3.5] | 4,560 |

- **The rule is met: the effect is there on the oldest film we could get, and as large as today.** With sections 1 and 5 it now stands for 1948 to 1966, 1974 to 1992 and 2010 to 2026.
- **The weak spot:** the network's sides rest partly on where a place stands within its region (west leads). On this film H-alpha is also fainter towards the limb within a region (-8 per 10 degrees), which recent images do not show, perhaps from
  the prints or from the shift between the two pictures. Both are in the fit together. Looked at after the test: with any smooth or stepped curve of place in the fit the change is +17.7 [+14.3, +21.0], with none +10.8 [+7.7, +13.9], and simply calling
  the western half leading gives +3.9 [+2.4, +5.4]. The part of the sides that rests on the shape of regions alone gives +7.1 [-1.0, +15.4]: the right way, not proven by itself (since 2010 +18.4 [+2.7, +34.3]).
- **The leaning threads show there too, without any magnetogram** (`old_lean.py`, rule stored before it was run on the film). With calcium's brightness as the strength of the field and the network's sides as its sign, H-alpha is brighter where the
  field so worked out leans towards us: +25.1 [+21.5, +28.7] on 15,380 regions of 1948 to 1966 (since 2010 by the same steps +32.4 [+26.1, +38.7]). Its north-south part alone, which the rule was about, gives +22.0 [+17.3, +26.9]. That part owes nothing
  to which end of a region is the western one, and fainter limb sides would push it the other way, so it answers most of the doubt above. A third of the change across the disk goes with the lean.
- **Days left out:** 568 of 3,595, by rules that do not look at the question: the edge not found (49), H-alpha unlike calcium (454, mostly quiet or poor prints), calcium unlike the observatory's own list of plages (65).
- **Prints that lie wrongly in NOAA's archive** (calcium, clear cases): upside down 20 Feb 1957, 29 Aug 1960, 4 Feb 1961; turned by 12 to 24 degrees 24 May 1949, 24 Nov 1952, 1 Jan 1958, 27 Sep 1960; mirrored 23 Jul 1957, 12 Jun 1958; one
  day off 5 Nov 1964, which fits the list of the 6th.

## 7. Magnetic maps for 1948 to 1966 from H-alpha film (26 December 2026)

The identification network for film (H-alpha alone, one picture at a time, taught on 1974 to 1992) was run on the same prints with nothing adjusted: 3,027 days, one file a year, signed strength and chance of plus. Both rules, stored before any of the maps
was looked at, are met.

- **Plus and minus:** 74.5 % [69.6, 80.6] of 141 sunspots whose polarity Mount Wilson measured on 7 of these days are right; the mean of leading and following spots is 74.3 % [69.8, 80.1], where "everything leads" gets 50. That is what the network reached
  on Tokyo's film of 1957 to 1973 (73 % of 541). Cutting each group in half, western half leading, gets 77 % [68, 86], but needs the spots and groups that people drew.
- **Strength:** the maps follow calcium K, which the network never sees, with r of .79 on the median day (.59 to .90 between the 10th and the 90th percentile; the rule asked for .6).
- **Sides:** where the network that sees calcium alone is at least 80 % sure, the two agree in 87 % of plage (by chance 50).
- Seven days are few, and outside active regions the signs are weaker, as on all film (section 4). Magnetic maps have been drawn from old calcium pictures before ([Pevtsov et al. 2016](https://www.aanda.org/articles/aa/abs/2016/01/aa26620-15/aa26620-15.html), not read in full, signs from sunspots); from H-alpha
  of these years, with signs from the picture itself, none was found, though the search was not exhaustive.

## 8. Looking at it (26 December 2026)

`show/` draws the film of 1948 to 1966 and its maps: `butterfly.py` (predicted field by latitude and time above Greenwich's sunspots; r .84 with the square root of spot area, cell by cell, though the network never saw them),
`synoptic.py` (whole rotations as flat maps), `pack.py`, `strip.py` and `page.html` (a page to flip through all 3,027 days), `movie.py` (the Sun turning). The sign that leads in each hemisphere and cycle is given to the network, so its changes in 1954 and 1964 are no finding.

**Corrected the same evening:** the rule for the leading sign stopped at cycle 19 (from 1954), so all maps of cycle 18's regions, 1948 to mid-1955, had plus and minus the wrong way round. A drawing of Mount Wilson of 18 May 1951 showed it. `leading()` and `cycle()` in
`../solar_magnetograms/` now know the minima back to 1901, and the maps were made again. Strengths, the check of section 7 (days of 1957 and later) and sections 5 and 6 (which ask which side leads, not which sign) do not change.

## 9. Kodaikanal, 1920 to 1924 (26 December 2026)

Michael fetched 1,000 H-alpha previews (800 pixels) of the Kodaikanal Observatory in India, 28 September 1920 to 18 September 1924. `kodaikanal.py` finds the edge, turns each plate north up by the dots the observers scratched beside the poles (or by its neighbours' dots),
and runs the same network as in section 7. 992 plates could be laid, 798 days have a good one; marks were found on 474 of them, and with three more laid with the help of Greenwich's sunspot groups that makes **477 days** whose north is trusted. Rules in the file's head, committed before any map was looked at.

- **Plus and minus (rule met):** 87.4 % [80.7, 93.3] of 95 sunspots with a polarity on Mount Wilson's drawings of 11 days (`kodaikanal_spots.txt`, read by eye before the maps were looked at) are right, the mean of leading and following spots is 87.4 % [80.7, 93.4], where "everything leads" gets 50.
  It is at least as good as on film of 1957 to 1966. Eleven days with large groups were picked, so quieter days may do worse. The leading sign itself is given to the network. The stretch of contrast changes none of the 95.
- **Place (no rule):** the strength of the maps by latitude and rotation follows the square root of Greenwich's spot area with r of .53 over 52 rotations (film of 1948 to 1966: .84); .71 until early 1922 while spots were many, .34 after that, towards the minimum, where the plates' stripes weigh as much as the Sun.
- **Corrected the same evening:** plates without marks took their neighbours' angle, and held against Greenwich's groups that is right on only 17 of 29 busy days (with marks on 37 of 38). They are now left out, but for three. One of the 11 test days, 24 October 1921, was laid 50 degrees wrong and has
  been turned by Greenwich's groups; the spots right there went from 5 to 7 of 7, and the total from 81 to 83 of 95.
- **Beside a method without a network** (`kodaikanal_classical.py`, bottom row of the figure): bright patches cut out in five classical ways, 161 settings, chosen on this very film, then Hale's law with the western half of each region leading. Finding active regions is a draw: r with Greenwich's spots up to .53
  (local threshold), .48 (Laplacian of Gaussian), the network .53. At plus and minus the network is ahead: 83 of 95 against 70 for the Laplacian of Gaussian, 14 points more [6, 24]; the five ways get 55 to 71. By the rule set beforehand the local threshold (55) would have stood for the classical side; the figure
  shows the Laplacian of Gaussian, which is fairer to it. A segmentation has no strength and no sign of its own. The network pays with weak false streaks along the plates' stripes.
- **Faults:** stripes across the disk and uneven exposure give weak false streaks (figure `kodaikanal.png`); the previews are half the size of the full scans; 1922 to 1924 is close to the minimum, with little to see.

Not reached from here: the archive's search (kso.iiap.res.in) answers 502 to this machine, and Meudon's picture server (`bass2000-gallery.obspm.fr`, H-alpha from 1909) breaks off the connection.

Film: Kodaikanal Solar Observatory is a facility of the Indian Institute of Astrophysics, Bangalore, India. This data is now available for public use at http://kso.iiap.res.in through a service developed at IUCAA under the Data Driven Initiatives project funded by the National Knowledge Network.
The H-alpha plates are described in [Chatterjee et al. (2017)](http://iopscience.iop.org/article/10.3847/1538-4357/aa8ad9/meta). The plates themselves are not in this repository, only the figure.

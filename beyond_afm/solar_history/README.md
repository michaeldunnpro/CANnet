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

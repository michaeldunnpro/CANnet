# Following the Sun: a second model after the identification network

The identification network (`../solar_magnetograms/full_disk_strength.py`) looks at one H-alpha image and says where field is, how strong, and whether it is plus or minus. It stays as it is: one
image, optical light only, no other day, no magnetogram. This folder holds what comes after it. The second model takes the network's maps of about a week, one per day, and works out the field at one
moment from all of them, using what is known about how field moves and lasts on the Sun.

```
H-alpha image of a day -> identification network -> estimated map of that day   (estimates.py, the only file that knows the network)
estimated maps of a week -> physics -> small taught network -> field at a moment (evolve.py, learn.py, follow.py)
```

| file | what it does | sees |
|---|---|---|
| `estimates.py` | draws the network's map of every day and files it | images, the network |
| `maps.py` | reads and writes those files: log odds for plus, strength | files |
| `physics.py` | rotation by latitude, flow to the poles, tilt of the axis, viewing angle, spreading | nothing |
| `evolve.py` | brings a week of maps to one moment and adds them up by the physics | maps |
| `learn.py` | a small network that starts from the physics' answer and corrects it | maps; SDO's magnetograms only while it is taught |
| `follow.py` | the command: field at any moment, also between and after images | maps |
| `history.py` | which way round: adds the network's own maps of the two rotations before, and the pairs of neighbours that go together (`../solar_magnetograms/full_disk_pairs.py`) | maps |
| `near_earth.py` | a trial of one hint that is not optical: which way the field near Earth points, from satellites or a compass station. Nothing else uses it | maps, NASA's OMNI record |
| `measure.py`, `evaluate.py`, `growth.py`, `score.py`, `truth.py` | checks against SDO's magnetograms | maps, magnetograms |

    python beyond_afm/solar_evolution/estimates.py draw 20261213 20261214 20261216 20261217 20261218 20261219
    python beyond_afm/solar_evolution/follow.py 20261219 before
    python beyond_afm/solar_evolution/history.py sun 20261201          best plus and minus: fetches and draws what is missing, a week and 68 days back

Any other network could be put in front, as long as it writes log odds for plus and a strength on the same grid.

## What it brings (25 December 2026)

Rules and choices were committed before the test (`evaluate.py`). Scored once on 82 days in 24 stretches of 28 days that neither network was taught on and whose SDO magnetograms had never been
looked at. Means over stretches, 95 % intervals from drawing stretches again. `scores.csv` has every day.

| | field with the right plus or minus | overlap of regions |
|---|---|---|
| **week around the day** (3 days before to 3 after) | | |
| one image, the identification network alone | .840 | .810 |
| simple mean of the same maps, as used before | .859 | .817 |
| physics alone | .858 | .833 |
| second model (physics and small network) | **.863** | **.833** |
| second model over one image | +.023 [+.016, +.031], better in 23 of 24 | +.023 [+.014, +.033], 22 of 24 |
| second model over the simple mean | +.004 [+.002, +.006], 19 of 24 | +.015 [+.003, +.030], 16 of 24 |
| **days before only** (6 days before to the day itself) | | |
| simple mean | .855 | .793 |
| second model | .860 | .821 |
| second model over one image | +.020 [+.014, +.028], 22 of 24 | +.011 [+.002, +.022], 16 of 24 |
| **no image on the day** (3 days before to 3 after) | | |
| nearest map turned to the day | .820 | .776 |
| second model | .849 | .808 |
| **1 day ahead** | | |
| last map turned to the day | .817 | .742 |
| second model | .824, +.007 [-.008, +.017] | .738, -.004 [-.009, +.002] |

On the 176 test days used before for other questions the picture is the same (one image .843 .799, simple mean .858 .804, second model .861 .816).

- **Growth and decay** (`growth.py`, `growth.csv`; 1,275 cases of a region on two days 1 to 3 days apart). The change of a region's flux agrees with SDO's at r .88 [.83, .92]; one image a day gives .84, the
  simple mean .77. Whether a region grows or decays is right in 98 % of the cases in which its flux changes by more than a quarter (one image 94 %). The growth of newborn regions comes out too small: where SDO
  sees eight times the flux, the model sees about four.
- **What is certain.** Called 80 % sure or more: .69 of the field, right for .961 (one image .66, .949).
- **Days without an image** are the most practical gain: the map filled in from the neighbouring days is as good as one from an image of the day itself.
- **A forecast** is no better than turning the last map. Nothing in a week of maps says what will come up tomorrow.

What each part does:

- **Signs last, strengths do not.** A region's plus stays plus, so signs are best averaged over days; regions grow and decay, so strengths are best taken from the last day or so. Giving the two different
  memories (4 days and 1 day) is where the gain in area comes from; the simple mean smeared growing regions.
- **Why plus and minus does not get much further.** The network makes the same mistakes day after day: where it is wrong today it is wrong in 62 % of the same places tomorrow and still in about 55 % after 6
  days. A mean removes only what changes from day to day. Trees that see all maps of 6 days before and after at a place find nothing beyond the mean, and the small network finds half a point.
- **The physics is right.** On pairs of SDO's own magnetograms the rotation and flow used leave less than a pixel after 6 days, and field spreads as if by 260 km2/s, the standard 250 of flux transport
  models (`measure.py`; Yeates and others 2023, Space Science Reviews 219). Turned and spread that way, a real magnetogram 3 days old has .915 of the signs right instead of .787. For the network's maps
  spreading brings nothing, as they are blurred already.
- **Honest maps to learn from.** On its own teaching days the network's maps are too good (.883 right against .831 on days kept aside). The second model was therefore taught on maps by networks that had not
  seen those days (.841): 317 days, 2,000 steps, two networks.

## Which way round? The past two months (`history.py`, 25 December 2026): 88.5 % of plus and minus right

In light alone plus and minus look the same. What is unsure is mostly weak field between active regions, and most of that is what older regions left behind, whose signs were easier to tell while they were young. So the
network's own maps of 12 to 68 days before (one every third day, H-alpha only) are carried to the day by rotation and flow, averaged by rotation, blurred, and added to the second model's log odds with five weights learnt
on 127 other days. Then the network for pairs, which knows which neighbours are alike or opposite, spreads the better guesses over groups of patches. Rules were committed before any score, the version was chosen on 127 days
(12 stretches) and went to the 258 test days (24 stretches) once. Those test days had been used before for other questions, never for this one.

| 258 test days | right | inside regions | outside | where the second model is unsure |
|---|---|---|---|---|
| second model, a week | .861 | .932 | .761 | .643 |
| with the past two months | .876, +.015 [+.009, +.022] | .927 | .808 | .692 |
| with the pairs only | .865, +.004 [+.001, +.006] | .931 | .771 | .656 |
| **with both** | **.885, +.023 [+.017, +.031]**, better in 23 of 24 | .933 | .821 | .721 |

- (Days for choosing: .823 -> .852, better in 12 of 12.) Half of the test days now have more than 90 % right, before 29 %. A typical day: `history.png`.
- Groups of unsure patches come out the right way round in 82 % of the field in groups, before 72 %. That is why the pairs, worth little by themselves, are worth .9 points here.
- Maps of the rotation AFTER the day bring nothing (+.0003): what is weak today is weaker then. Older field that was strong tells about weak field now, not the other way about.
- How strongly the averages are blurred, how the days are grouped and more terms change less than .002. One rotation back gives five sixths of what two give.
- Certainty: take `sure` from before the pairs (says .850, is .871). The solver's own odds promise too much (say .941, are .880).
- Maps of the past are drawn by networks that did not see the magnetograms of those months (`estimates.py`), else the gain would flatter itself.

Images: Kanzelhoehe Observatory, University of Graz, Austria. Magnetograms: courtesy of NASA/SDO and the HMI science team.

## The field near Earth as a hint (`near_earth.py`, 25 December 2026): real, easy to get, and hardly any use here

Light alone cannot tell plus from minus, so one bit from outside might turn the whole map the right way round. The solar wind carries the Sun's large-scale field to Earth in 4 to 5 days. Field pointing away from the Sun
near Earth means that plus wins over a wide area round the middle of the disk those days before. The hint is added last, to the log odds, with one weight; the network and the second model never see it.

**What there is for which years**

| years | record | how good |
|---|---|---|
| 1963 on | satellites, NASA's OMNI record, hourly, open | few hours before 1965, 56 to 99 % of the hours 1967 to 1982, 27 to 48 % from 1983 to 1994, all since 1995 |
| 1926 on | compass needles near the magnetic pole (Godhavn 1926, Thule 1947); Svalgaard keeps a ready daily list from 1926 on (leif.org/research) | [85 to 88 %](https://www.cambridge.org/core/journals/proceedings-of-the-international-astronomical-union/article/regularities-of-the-imf-sector-structure-in-the-last-170-years/E74B591E34801AA4563C414100A2CC33) of days; here Thule alone 91 % of 548 days since November 2024 |
| 1844 on | observatories further south (St Petersburg, Helsinki, later others), same paper | 80 to 82 % |

**Does it follow the Sun?** Yes. Share of days on which the net field of a wide patch of the map has the sign that comes by the Earth 4.75 days later:
SDO's magnetograms .81; Kitt Peak's of 1974 to 1992 .68 (only once each file's zero, off by a few gauss, is put right; .57 without); our map from one image .63, from a week .64, with the past two months .68. So it is also an
independent referee: it confirms the gain of the past two months without any magnetogram.

**Does it help?** Rules committed first, weights from the 127 days for choosing, then once on the 258 test days (24 stretches):

| | without | with | gain |
|---|---|---|---|
| best maps (past two months, pairs) | .885 | .886 | +.001 [-.001, +.002], better in 10 of 24 |
| a week of maps | .861 | .864 | +.003 [+.000, +.006], 16 of 24 |
| a week of maps, pairs | .865 | .869 | +.004 [+.001, +.007], 16 of 24 |
| film of 1974 to 1992, images within 3 days (`../solar_magnetograms/full_disk_two_films.py`), 242 days in 42 stretches kept aside | .818 | .821 | +.003 [-.001, +.007], 25 of 42 |

(On the days for choosing the gains were +.003 and +.007. They shrank, as chosen things do.)

**Why not more?** (`limits test`, figure `near_earth.png`.) It is one yes or no for a strip some 70 degrees wide, and what is wrong in our maps is small. A perfect record of the wide field, taken from SDO itself, would give +.004 on
a week of maps and +.001 on the best ones, no more than the satellites do. A compass with one day in five wrong is nearly as good. Only finer knowledge would help: the sign that wins over patches 35 degrees wide +.018 (best
maps +.006), 19 degrees wide +.035 (best maps +.015), and that is a coarse magnetogram.

**What is left for light.** With the past two months, nearly every group of patches that hang together is the right way round; turning the remaining ones would bring .4 points. What stays wrong are single small patches and
the edges between plus and minus.

Needs `pip install cdflib`. Field near Earth: NASA/GSFC Space Physics Data Facility, OMNIWeb. Greenland's magnetometers: DTU Space, through THEMIS and CDAWeb.

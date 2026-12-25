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
| `measure.py`, `evaluate.py`, `growth.py`, `score.py`, `truth.py` | checks against SDO's magnetograms | maps, magnetograms |

    python beyond_afm/solar_evolution/estimates.py draw 20261213 20261214 20261216 20261217 20261218 20261219
    python beyond_afm/solar_evolution/follow.py 20261219 before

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

Images: Kanzelhoehe Observatory, University of Graz, Austria. Magnetograms: courtesy of NASA/SDO and the HMI science team.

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

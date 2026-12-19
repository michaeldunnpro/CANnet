"""Solar bright points on REAL Hinode G-band backgrounds with pasted synthetic bright points.
The shards are built by solar_bright_points/real_backgrounds.py build (no make_one here):
run_domain.py solar_real --steps train,clf,eval --eval-set test."""
NAME, TILE, UP, SIGMA = "solar_real", 64, 2, 1.5


def make_one(rng):
    raise SystemExit("solar_real shards come from solar_bright_points/real_backgrounds.py build")

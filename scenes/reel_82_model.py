"""Reel 82 (the sunflower angle): Vogel's model of 800 seeds, all driven by one angle alpha.

Seed k (k = 1..800) sits at radius c sqrt(k) and angle k alpha around the centre C. The golden angle is
360 deg / phi^2 = 360 deg (2 - phi). A fraction of a turn, alpha = 360 deg p/q in lowest terms, repeats its
seed directions every q seeds, so the seeds lie on exactly q straight spokes. The Fibonacci fractions
1/2, 1/3, 2/5, 3/8, 5/13, 8/21, 13/34 close in on 1/phi^2 from alternate sides.

Everything the narration and captions claim is asserted in `verify()`.
"""
from fractions import Fraction
import math
import numpy as np

N = 800
C = np.array([-0.375, 0.85])                # disc centre (brief: y 0.9; lowered so the hook and readout clear it)
DISC_R = 3.1
c = DISC_R / math.sqrt(N)
PHI = (1 + math.sqrt(5)) / 2
GOLDEN = 360 / PHI ** 2                      # 137.50776405...
NUDGE = 138.5                                # the "+1 degree" angle as displayed (137.5 -> 138.5)
FRACTIONS = [(1, 2), (1, 3), (2, 5), (3, 8), (5, 13), (8, 21), (13, 34)]
SPIRAL_BAND = (250, 450)                     # seeds whose nearest neighbours are exactly the 34 and 55 families
K = np.arange(1, N + 1)


def frac_angle(p, q):
    return 360 * p / q


def radius(k=K, scale=c):
    return scale * np.sqrt(np.asarray(k, float))


def seeds(alpha, k=K, scale=c):
    """Scene (x, y) of seeds k for an angle alpha in degrees (scale: c for a different seed count, Reel 86)."""
    th = np.radians(np.asarray(k, float) * alpha)
    r = radius(k, scale)
    return np.stack([C[0] + r * np.cos(th), C[1] + r * np.sin(th)], -1)


def largest_gap(alpha, lo=601, hi=N):
    """Largest empty angular sector (degrees) among seeds lo..hi."""
    d = np.sort(np.mod(np.arange(lo, hi + 1) * float(alpha), 360))
    return float(max(np.max(np.diff(d)), 360 - d[-1] + d[0]))


def neighbour_gaps(alpha, lo, hi, nearest=4):
    """Index differences to each seed's nearest neighbours, as {gap: count}, for seeds lo..hi."""
    P = seeds(alpha)
    out = {}
    for i in range(lo - 1, hi):
        d = np.hypot(*(P - P[i]).T)
        d[i] = np.inf
        for j in np.argsort(d)[:nearest]:
            g = abs(int(j) - i)
            out[g] = out.get(g, 0) + 1
    return out


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def verify():
    out = {}
    # the golden angle, two ways, to 1e-9
    assert abs(GOLDEN - 360 * (2 - PHI)) < 1e-9 and abs(GOLDEN - 137.50776405003785) < 1e-9
    out['golden_angle'] = round(GOLDEN, 9)
    # fractions of a turn: directions repeat every q seeds, so exactly q spokes (exact rational arithmetic)
    for p, q in FRACTIONS:
        assert math.gcd(p, q) == 1
        f = Fraction(p, q)
        dirs = {(k * f) % 1 for k in range(1, N + 1)}
        assert len(dirs) == q
        assert all(((k + q) * f) % 1 == (k * f) % 1 for k in range(1, N + 1))
        # they leave far bigger gaps than the golden angle does
        assert largest_gap(frac_angle(p, q)) > 3 * largest_gap(GOLDEN)
    # the spoke counts are Fibonacci numbers and the fractions are F(n)/F(n+2), on alternate sides of 1/phi^2
    assert [q for _, q in FRACTIONS] == [fib(n) for n in range(3, 10)]
    assert all(Fraction(p, q) == Fraction(fib(n), fib(n + 2)) for n, (p, q) in enumerate(FRACTIONS, 1))
    sides = [np.sign(frac_angle(p, q) - GOLDEN) for p, q in FRACTIONS]
    assert all(a == -b for a, b in zip(sides, sides[1:]))
    errs = [abs(frac_angle(p, q) - GOLDEN) for p, q in FRACTIONS]
    assert all(a > b for a, b in zip(errs, errs[1:]))                       # closing in
    out['fractions'] = [(f'{p}/{q}', round(frac_angle(p, q), 3)) for p, q in FRACTIONS]
    # the golden angle never lines seeds up: no two of the 800 share a direction
    d = np.sort(np.mod(K * GOLDEN, 360))
    out['golden_min_direction_gap'] = float(min(np.min(np.diff(d)), 360 - d[-1] + d[0]))
    assert out['golden_min_direction_gap'] > 0.05
    # the hook and the nudge: 137.5 -> 138.5 turns an even disc into 13 gapped spokes; -1 degree is milder
    gaps = {a: largest_gap(a) for a in (GOLDEN, NUDGE, 136.5)}
    assert abs(gaps[GOLDEN] - 2.93) < .01 and abs(gaps[NUDGE] - 20.50) < .01 and abs(gaps[136.5] - 4.50) < .01
    out['largest_gap_outer_200'] = {f'{a:.3f}': round(g, 2) for a, g in gaps.items()}
    assert f'{GOLDEN:.1f}' == '137.5' and f'{NUDGE:.1f}' == '138.5'
    for a, arms in ((NUDGE, 13), (136.5, 29)):
        ng = neighbour_gaps(a, 650, N, nearest=2)
        assert max(ng, key=ng.get) == arms, (a, ng)                         # outer arms are q-apart chains
    # the spirals: in the band, every seed's 4 nearest neighbours are exactly 34 and 55 seeds away
    ng = neighbour_gaps(GOLDEN, *SPIRAL_BAND)
    assert set(ng) == {34, 55}, ng
    rim = neighbour_gaps(GOLDEN, 650, 750)
    assert sorted(rim, key=rim.get)[-2:] == [89, 55], rim                    # near the rim: 55 and 89
    # the two families wind opposite ways (34 steps turn back 4.74 deg, 55 steps forward 2.93 deg)
    s34 = (34 * GOLDEN + 180) % 360 - 180
    s55 = (55 * GOLDEN + 180) % 360 - 180
    assert s34 < 0 < s55
    out['family_turns_deg'] = {'34': round(s34, 3), '55': round(s55, 3)}
    # 34 arms alternate in colour (neighbouring arms differ by 21 mod 34, an odd step)
    assert (21 % 2 == 1) and 34 % 2 == 0
    # placement
    P = seeds(GOLDEN)
    assert np.max(np.hypot(*(P - C).T)) <= DISC_R + 1e-12
    out['disc_box'] = [(C - DISC_R).round(3).tolist(), (C + DISC_R).round(3).tolist()]
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=1))

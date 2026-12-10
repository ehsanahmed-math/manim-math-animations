"""Reel 96 model: Leonardo's tree rule on an area-preserving branching tree.

A trunk of diameter D0 = 0.42 and length 1.8 splits seven times (128 twigs). Each split shares its branch's
cross-section area between two children in fractions p and 1 - p (p from 0.35-0.65 with a fixed seed; the first split
is even, p = 1/2), so d1 = d sqrt(p), d2 = d sqrt(1 - p) and d1^2 + d2^2 = d^2 exactly. A branch keeps its diameter
from fork to fork. Children are 0.78 times as long and turn 20-35 degrees from the parent's direction, the thinner
child more; the parent's lean is first pulled three quarters of the way back to vertical (illustrative), so every
branch points upwards. A horizontal cut below the lowest twig tip therefore crosses every line of descent exactly once,
and the discs it cuts add up to the trunk's disc.

Leonardo's rule in exponent form is d^D = d1^D + d2^D with D = 2; measured trees give roughly 1.8 < D < 2.3 (as cited
by Eloy, Phys. Rev. Lett. 107, 258101, 2011). With another D the same shares give d_i = d p_i^(1/D) (illustrative).
"""
import numpy as np

D0, L0 = .42, 1.8                     # the trunk's diameter and length (screen units)
LEN = .78                             # each child is this many times as long as its parent
SPLITS = 7                            # 2^7 = 128 twigs
BASE = np.array([-.375, -3.0])        # the trunk's base
P_RANGE = (.35, .65)                  # area shares at a split
ANGLES = (20.0, 35.0)                 # degrees from the parent's direction: share 0.65 -> 20, share 0.35 -> 35
LIFT = .25                            # the parent's lean kept before the children turn (pulled back towards vertical)
SEED = 3
CUTS = {'low': -.55, 'mid': .8, 'high': 1.42}     # the three cut heights (y)
MEASURED = (1.8, 2.3)                 # measured exponents (roughly)
MIN_DISC = .12                        # the smallest disc shown at a cut (phone readability)


def turn_angle(share):
    lo, hi = P_RANGE
    return np.radians(ANGLES[0] + (ANGLES[1] - ANGLES[0]) * (hi - share) / (hi - lo))


def build():
    """The tree in breadth-first order: level, parent, share of the parent's area, lean (radians from vertical,
    positive to the right), start and end points. Children of branch i are kids[i]."""
    rng = np.random.default_rng(SEED)
    level, parent, share, lean = [0], [-1], [1.0], [0.0]
    start, end = [BASE.copy()], [BASE + [0, L0]]
    kids = [[]]
    i = 0
    while i < len(level):
        if level[i] < SPLITS:
            p = .5 if i == 0 else float(rng.uniform(*P_RANGE))
            side = np.sign(end[i][0] - BASE[0]) or (1.0 if rng.random() < .5 else -1.0)   # the thinner child bends outwards
            length = L0 * LEN ** (level[i] + 1)
            for q, s in ((min(p, 1 - p), side), (max(p, 1 - p), -side)):
                phi = LIFT * lean[i] + s * turn_angle(q)
                level.append(level[i] + 1); parent.append(i); share.append(q); lean.append(phi)
                start.append(end[i]); end.append(end[i] + length * np.array([np.sin(phi), np.cos(phi)]))
                kids[i].append(len(level) - 1); kids.append([])
        i += 1
    return {'level': np.array(level), 'parent': np.array(parent), 'share': np.array(share), 'lean': np.array(lean),
            'start': np.array(start), 'end': np.array(end), 'kids': kids}


TREE = build()
N = len(TREE['level'])


def diameters(delta=2.0):
    """Each branch's diameter when every split follows d^delta = d1^delta + d2^delta with the tree's shares."""
    d = np.empty(N)
    d[0] = D0
    for i in range(1, N):                     # parents come first (breadth-first order)
        d[i] = d[TREE['parent'][i]] * TREE['share'][i] ** (1 / delta)
    return d


def crossing(h, start=None, end=None):
    """The branches a horizontal cut at height h crosses (a fork belongs to the branch below it), in tree order
    (depth first, so siblings are neighbours), and where along the cut each one is crossed."""
    start = TREE['start'] if start is None else start
    end = TREE['end'] if end is None else end
    out = []

    def visit(i):
        if start[i][1] < h <= end[i][1]:
            u = (h - start[i][1]) / (end[i][1] - start[i][1])
            out.append((i, float(start[i][0] + u * (end[i][0] - start[i][0]))))
            return
        if h > end[i][1]:
            for k in TREE['kids'][i]:
                visit(k)
    visit(0)
    return out


def verify():
    t, d = TREE, diameters()
    out = {}
    assert N == 2 ** (SPLITS + 1) - 1 and (t['level'] == SPLITS).sum() == 128
    for i, ks in enumerate(t['kids']):
        assert len(ks) == (2 if t['level'][i] < SPLITS else 0)
        if ks:
            a, b = ks
            assert abs(d[a] ** 2 + d[b] ** 2 - d[i] ** 2) < 1e-15, i                 # area kept at every split
            assert abs(t['share'][a] + t['share'][b] - 1) < 1e-15
    for k in range(SPLITS + 1):
        assert abs((d[t['level'] == k] ** 2).sum() - D0 ** 2) < 1e-12, k             # every level shares the trunk
    assert abs(d[1] - D0 / 2 ** .5) < 1e-15 and abs(d[2] - d[1]) < 1e-15             # the first split is even
    rise = (t['end'] - t['start'])[:, 1] / np.linalg.norm(t['end'] - t['start'], axis=1)
    assert rise.min() > np.cos(np.radians(50)), np.degrees(np.arccos(rise.min()))     # every branch points upwards
    for i in range(1, N):
        turn = abs(t['lean'][i] - LIFT * t['lean'][t['parent'][i]])
        assert np.radians(20) - 1e-12 <= turn <= np.radians(35) + 1e-12
    tip = t['end'][t['level'] == SPLITS][:, 1].min()
    out['lowest_tip'] = round(float(tip), 3)
    for h in np.arange(BASE[1] + .005, tip, .005):                                    # every cut below the tips
        assert abs(sum(d[i] ** 2 for i, _ in crossing(h)) - D0 ** 2) < 1e-9, h
    out['cuts'] = {}
    for name, h in CUTS.items():
        cr = crossing(h)
        ds = np.array([d[i] for i, _ in cr])
        assert h < tip and abs((ds ** 2).sum() - D0 ** 2) < 1e-9
        assert ds.min() >= MIN_DISC, (name, ds.min())
        xs = np.array([x for _, x in cr])
        order = np.argsort(xs)
        gaps = np.diff(xs[order]) - (ds[order][1:] + ds[order][:-1]) / 2
        assert len(gaps) == 0 or gaps.min() > .08, (name, gaps.min())                 # discs apart on the cut
        fork_gap = min(min(abs(h - t['start'][i][1]), abs(h - t['end'][i][1])) for i, _ in cr)
        assert fork_gap > .05, (name, fork_gap)                                       # not at a fork
        out['cuts'][name] = {'y': h, 'discs': len(cr), 'smallest': round(float(ds.min()), 4)}
        for D in MEASURED:                                                            # the same cut, other exponents
            dd = diameters(D)
            out['cuts'][name][f'area_ratio_{D}'] = round(float(sum(dd[i] ** 2 for i, _ in cr) / D0 ** 2), 4)
    assert abs(2 ** .5 - 1.41421356) < 1e-8                                           # two equal discs -> sqrt 2
    xs = np.r_[t['start'][:, 0], t['end'][:, 0]]
    out['x_span'] = [round(float(xs.min()), 3), round(float(xs.max()), 3)]
    out['top'] = round(float(t['end'][:, 1].max()), 3)
    out['first_split'] = round(float(d[1]), 4)
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=1))

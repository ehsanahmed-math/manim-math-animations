"""Reel 83 (the Hilbert curve): levels 1-8, the copy-turn-join rule, refinement, and the nested cells of one moment.

Unit-square coordinates. Level n visits the centres of a 2^n x 2^n grid of cells in Hilbert order (the standard
d2xy conversion); cell k sits at parameter t_k = (k + 1/2) / 4^n, and the level-n path P_n(t) joins consecutive
centres with straight segments (held at its end points outside [t_0, t_last]). Level n + 1 is four copies of
level n: quarter q holds A_q(level n), where A_1, A_2 just shrink into the top quarters and A_0, A_3 also reflect
(across the diagonal / anti-diagonal) into the bottom corners; three short links join the copies.

Everything the narration and captions claim is asserted in `verify()`.
"""
from fractions import Fraction
import math
import numpy as np

LEVELS = range(1, 9)
SQ_SIDE = 6.2
SQ_ORIGIN = np.array([-3.475, -2.2])         # bottom-left corner of the square in scene units
SQ_CENTRE = SQ_ORIGIN + SQ_SIDE / 2          # (-0.375, 0.9)
T_STAR = Fraction(9, 20)                     # 0.45 = 0.1303030..._4 (the brief's 0.4 lands on the top edge)
LIMIT = (Fraction(2, 5), Fraction(7, 10))    # H(0.45), from the nested cells (asserted below)
OTHER_POINTS = [(0.18, 0.27), (0.77, 0.83), (0.66, 0.16), (0.31, 0.62)]   # "every point gets reached"
# quarter offsets and the copy maps A_q(p) = offset + (reflected p) / 2
OFFSET = np.array([[0, 0], [0, .5], [.5, .5], [.5, 0]])
LENGTH_TEXT = {1: ('=', '1.5'), 2: ('=', '3.75'), 3: (r'\approx', '7.88'), 4: (r'\approx', '15.9'),
               5: (r'\approx', '32.0'), 6: (r'\approx', '64.0'), 7: (r'\approx', '128.0')}


def to_scene(p):
    return SQ_ORIGIN + SQ_SIDE * np.asarray(p, float)


def d2xy(side, d):
    """Cell (x, y) of index d on a side x side grid (the standard Hilbert conversion, vectorised)."""
    t = np.array(d, dtype=np.int64, copy=True)
    x = np.zeros_like(t); y = np.zeros_like(t)
    s = 1
    while s < side:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        flip = (ry == 0) & (rx == 1)
        x = np.where(flip, s - 1 - x, x); y = np.where(flip, s - 1 - y, y)
        swap = ry == 0
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        x = x + s * rx; y = y + s * ry
        t = t // 4; s *= 2
    return x, y


def d2xy_int(side, d):
    """Same as d2xy for one (possibly huge) Python integer."""
    x = y = 0; s = 1; t = d
    while s < side:
        rx = 1 & (t // 2); ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x += s * rx; y += s * ry; t //= 4; s *= 2
    return x, y


_CELLS = {}


def cells(n):
    """Integer cell coordinates of level n in visiting order, shape (4^n, 2)."""
    if n not in _CELLS:
        x, y = d2xy(2 ** n, np.arange(4 ** n))
        _CELLS[n] = np.stack([x, y], -1)
    return _CELLS[n]


def centres(n):
    return (cells(n) + .5) / 2 ** n


def params(n):
    return (np.arange(4 ** n) + .5) / 4 ** n


def position(n, t):
    """P_n(t): the level-n path at parameter(s) t, held at its end points."""
    c = centres(n)
    u = np.clip(np.asarray(t, float) * 4 ** n - .5, 0, 4 ** n - 1)
    k = np.minimum(np.floor(u).astype(np.int64), 4 ** n - 2)
    f = (u - k)[..., None]
    return c[k] * (1 - f) + c[k + 1] * f


def cell_index(n, t):
    return min(int(Fraction(t) * 4 ** n), 4 ** n - 1)


def cell_box(n, k):
    x, y = cells(n)[k] if n in LEVELS else d2xy_int(2 ** n, k)
    s = 1 / 2 ** n
    return np.array([[x * s, y * s], [(x + 1) * s, (y + 1) * s]])


def refine_params(n):
    """The parameters of both levels n and n + 1, so a morph is exact at both ends (every corner sampled)."""
    return np.union1d(params(n), params(n + 1))


def refine(n, w):
    """The path part-way from level n (w = 0) to level n + 1 (w = 1): every parameter moves straight from its
    place on level n to its place on level n + 1, which stays inside its level-n cell."""
    t = refine_params(n)
    return t, position(n, t) * (1 - w) + position(n + 1, t) * w


def reflect(q, p):
    p = np.asarray(p, float)
    if q == 0:
        return p[..., ::-1]                                    # across the diagonal y = x
    if q == 3:
        return 1 - p[..., ::-1]                                # across the anti-diagonal
    return p


def copy_map(q, p):
    return OFFSET[q] + reflect(q, p) / 2


TURN = {0: -90.0, 1: 0.0, 2: 0.0, 3: 90.0}                     # the bottom copies turn (clockwise, anticlockwise)


def rotate_about(p, centre, deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (np.asarray(p, float) - centre) @ R.T + centre


def construct(n, q, ws, wt):
    """Copy q of level n during the construction of level n + 1: shrink into quarter q (ws), then turn (wt).
    Returns the copy's points in level-n order and their final parameters on level n + 1."""
    c = centres(n)
    p = c * (1 - ws / 2) + OFFSET[q] * ws
    if TURN[q] and wt > 0:
        p = rotate_about(p, OFFSET[q] + .25, TURN[q] * wt)
    k = np.arange(4 ** n)
    final_k = q * 4 ** n + (k if not TURN[q] else 4 ** n - 1 - k)   # a turned copy runs the other way
    return p, (final_k + .5) / 4 ** (n + 1)


def links(n):
    """The three links of level n + 1: from the last centre of quarter q to the first of quarter q + 1."""
    c = centres(n + 1)
    return [(c[(q + 1) * 4 ** n - 1], c[(q + 1) * 4 ** n]) for q in range(3)]


def length(n):
    return (4 ** n - 1) / 2 ** n


def limit_point(t, depth=40):
    """H(t) to within 2^-depth: the centre of the level-`depth` cell containing t (exact integers)."""
    k = min(int(Fraction(t) * 4 ** depth), 4 ** depth - 1)
    x, y = d2xy_int(2 ** depth, k)
    return (Fraction(2 * x + 1, 2 ** (depth + 1)), Fraction(2 * y + 1, 2 ** (depth + 1)))


def xy2cell(n, p):
    return int(p[0] * 2 ** n), int(p[1] * 2 ** n)


def verify():
    out = {}
    assert [tuple(c) for c in cells(1)] == [(0, 0), (0, 1), (1, 1), (1, 0)]       # the upside-down U
    for n in LEVELS:
        cl = cells(n)
        N = 4 ** n
        # every cell exactly once; each step moves to a neighbouring cell; starts bottom-left, ends bottom-right
        assert len({tuple(c) for c in cl}) == N and cl.min() == 0 and cl.max() == 2 ** n - 1
        assert np.all(np.abs(np.diff(cl, axis=0)).sum(1) == 1)
        assert tuple(cl[0]) == (0, 0) and tuple(cl[-1]) == (2 ** n - 1, 0)
        # the path's length: 4^n - 1 steps of one cell side each
        seg = np.hypot(*np.diff(centres(n), axis=0).T)
        assert np.allclose(seg, 1 / 2 ** n) and abs(seg.sum() - length(n)) < 1e-9
        # mirror symmetry (reversed path = left-right mirror): why a reflected copy is also a turned copy
        assert np.allclose(centres(n)[::-1], np.c_[1 - centres(n)[:, 0], centres(n)[:, 1]])
        if n + 1 in LEVELS:
            nxt = cells(n + 1)
            # nesting: the four children of cell k lie inside cell k
            assert np.array_equal(nxt // 2, np.repeat(cl, 4, axis=0))
            # the rule: four copies (bottom ones reflected) are exactly level n + 1 ...
            for q in range(4):
                assert np.allclose(centres(n + 1)[q * N:(q + 1) * N], copy_map(q, centres(n)))
                # ... and shrinking then turning reaches the same points (turned copies run backwards)
                p, tt = construct(n, q, 1.0, 1.0)
                order = np.argsort(tt)
                assert np.allclose(p[order], centres(n + 1)[q * N:(q + 1) * N])
                assert np.allclose(tt[order], params(n + 1)[q * N:(q + 1) * N])
            # the links are single steps between neighbouring cells
            for a, b in links(n):
                assert abs(np.hypot(*(b - a)) - 1 / 2 ** (n + 1)) < 1e-12
            # refinement: sampled at both levels' corners, the morph is exact at both ends, and every
            # parameter stays inside its level-n cell (the cell containing it at level n)
            t, p0 = refine(n, 0.0)
            _, p1 = refine(n, 1.0)
            assert np.allclose(p0, position(n, t)) and np.allclose(p1, position(n + 1, t))
            assert set(np.round(params(n), 12)) <= set(np.round(t, 12))
            assert set(np.round(params(n + 1), 12)) <= set(np.round(t, 12))
            kk = np.minimum((t * N).astype(int), N - 1)
            lo = cl[kk] / 2 ** n; hi = (cl[kk] + 1) / 2 ** n
            for w in (0.0, .5, 1.0):
                _, pw = refine(n, w)
                assert np.all(pw >= lo - 1e-12) and np.all(pw <= hi + 1e-12)
    # displayed lengths: (4^n - 1) / 2^n, shown exactly or rounded (with \approx) to the digits shown
    for n, (rel, txt) in LENGTH_TEXT.items():
        L = Fraction(4 ** n - 1, 2 ** n)
        decimals = len(txt.split('.')[1])
        assert abs(float(txt) - L) <= .5 * 10 ** -decimals + 1e-12
        assert (rel == '=') == (Fraction(txt) == L)
        if n > 1:
            assert 1.9 < length(n) / length(n - 1) < 2.6                     # "about twice as long"
    out['lengths'] = {n: f'{rel} {txt}' for n, (rel, txt) in LENGTH_TEXT.items()}
    # the moment t* = 0.45: base-4 digits 1, 3, 0, 3, 0, ...; the dot P_n(t*) lies in cell k_n = floor(t* 4^n);
    # each cell is one of the four quarters of the one before; they close in on (0.4, 0.7)
    digits, f = [], T_STAR
    for _ in range(12):
        f *= 4; digits.append(int(f)); f -= int(f)
    assert digits == [1, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3]
    prev = None
    for n in LEVELS:
        k = cell_index(n, T_STAR)
        box = cell_box(n, k)
        dot = position(n, float(T_STAR))
        assert np.all(dot >= box[0] - 1e-12) and np.all(dot <= box[1] + 1e-12)
        assert np.all(box[0] <= np.array([.4, .7])) and np.all(np.array([.4, .7]) <= box[1])
        if prev is not None:
            assert k // 4 == prev[0] and np.all(box[0] >= prev[1][0] - 1e-12) and np.all(box[1] <= prev[1][1] + 1e-12)
            assert abs((box[1] - box[0])[0] * 2 - (prev[1][1] - prev[1][0])[0]) < 1e-12   # a quarter of it
        prev = (k, box)
    # the limit: the fixed point of A_3 A_0 is (4/5, 2/5) = H(0.8), and H(0.45) = A_1(H(0.8)) = (2/5, 7/10)
    h08 = (Fraction(4, 5), Fraction(2, 5))
    a0 = (h08[1] / 2, h08[0] / 2)
    assert (1 - a0[1] / 2, Fraction(1, 2) - a0[0] / 2) == h08
    assert (h08[0] / 2, h08[1] / 2 + Fraction(1, 2)) == LIMIT
    hp = limit_point(T_STAR, 40)
    assert abs(hp[0] - LIMIT[0]) < 1e-9 and abs(hp[1] - LIMIT[1]) < 1e-9
    out['limit_point'] = [float(hp[0]), float(hp[1])]
    # every point is reached: the cells containing a point nest, so their parameter ranges nest, and the
    # parameter they close in on maps back to that point
    for p in OTHER_POINTS:
        prev_k = None
        for n in range(1, 31):
            x, y = xy2cell(n, p)
            assert 0 < p[0] * 2 ** n - x < 1 and 0 < p[1] * 2 ** n - y < 1       # strictly inside its cell
            if n in LEVELS:
                k = int(np.flatnonzero((cells(n)[:, 0] == x) & (cells(n)[:, 1] == y))[0])
                if prev_k is not None:
                    assert k // 4 == prev_k
                prev_k = k
        t = Fraction(prev_k, 4 ** 8)                       # inside the level-8 parameter range of p's cell
        q = limit_point(t, 8)
        assert abs(float(q[0]) - p[0]) <= 1 / 2 ** 8 and abs(float(q[1]) - p[1]) <= 1 / 2 ** 8
    # placement in the scene
    assert np.allclose(SQ_CENTRE, [-0.375, 0.9])
    out['square'] = [to_scene((0, 0)).round(3).tolist(), to_scene((1, 1)).round(3).tolist()]
    out['t_star'] = '9/20'
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=1))

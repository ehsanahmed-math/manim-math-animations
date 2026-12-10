"""Reel 80 (the dragon curve): one integer-grid polyline grown only by the unfold rule.

Unfold rule: let E be the current end point; for every earlier point P, taken in reverse
order, append E + R(P - E), where R is the quarter turn (x, y) -> (-y, x). The swing the
reel animates is exactly this: the copy of the shape turns from 0 to 90 degrees about E.

Everything the narration and captions claim is asserted in `verify()`:
- generation g has 2^g segments, all of them different edges of the grid;
- its turns are the regular paper-folding sequence (the creases of a strip folded in half
  g times in the same direction), checked against the closed form for every g <= 10;
- the curve never crosses itself: a grid point is visited at most twice, and wherever it is
  visited twice both visits turn a corner into opposite quarters (a touch, not a crossing);
- the four quarter-turn copies of generation 10 about the start share no edge, and near the
  start they cover every grid edge (they "lock together").
"""
from functools import lru_cache
import numpy as np

GENS = 10
R90 = np.array([[0, -1], [1, 0]])          # (x, y) -> (-y, x): a quarter turn anticlockwise


def unfold(points):
    """One unfold: the copy of every earlier point, in reverse order, turned 90 degrees about the end."""
    e = points[-1]
    copy = e + (points[-2::-1] - e) @ R90.T
    return np.vstack([points, copy])


@lru_cache(maxsize=None)
def generation(g):
    """Points of generation g (2^g segments), as an int array; generation 0 is one segment."""
    pts = np.array([[0, 0], [1, 0]], dtype=np.int64)
    for _ in range(g):
        pts = unfold(pts)
    pts.setflags(write=False)
    return pts


def swung(points, angle):
    """The existing shape plus its copy turned by `angle` (radians) about the end point.
    angle = pi/2 gives the next generation exactly; angle = 0 lays the copy back on the shape."""
    e = points[-1].astype(float)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return points.astype(float), e + (points[-2::-1] - e) @ rot.T


def turns(points):
    """'L' or 'R' at every inner point (a straight-on step would be an error)."""
    d = np.diff(points, axis=0)
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    assert np.all(cross != 0), 'every inner point must be a corner'
    return ''.join('L' if c > 0 else 'R' for c in cross)


def paperfolding(n):
    """Regular paper-folding sequence, closed form: write k = 2^j * m with m odd;
    the k-th crease is R when m = 1 (mod 4) and L when m = 3 (mod 4)."""
    out = []
    for k in range(1, n + 1):
        m = k
        while m % 2 == 0:
            m //= 2
        out.append('R' if m % 4 == 1 else 'L')
    return ''.join(out)


def edges(points):
    return [tuple(sorted((tuple(a), tuple(b)))) for a, b in zip(points[:-1].tolist(), points[1:].tolist())]


def touch_points(points):
    """Grid points visited twice. Asserts that no point is visited three times and that the two
    visits are both corners using four different directions, so the passes touch without crossing."""
    seen = {}
    for i, p in enumerate(points.tolist()):
        seen.setdefault(tuple(p), []).append(i)
    assert max(len(v) for v in seen.values()) <= 2, 'a grid point visited three times'
    out = []
    n = len(points) - 1
    for p, idx in seen.items():
        if len(idx) < 2:
            continue
        dirs = []
        for i in idx:
            assert 0 < i < n, 'the two ends are never revisited'
            a = tuple(points[i - 1] - points[i]); b = tuple(points[i + 1] - points[i])
            assert a != tuple(-np.array(b)), 'a pass goes straight through a touch point'
            dirs.append({a, b})
        assert not (dirs[0] & dirs[1]) and len(dirs[0] | dirs[1]) == 4      # complementary corners
        out.append(p)
    return out


def rotate_about_origin(points, quarter_turns):
    m = np.linalg.matrix_power(R90, quarter_turns % 4)
    return points @ m.T


def bbox(points):
    return points.min(axis=0).tolist(), points.max(axis=0).tolist()


def covered_square(edge_set):
    """Largest n such that every grid edge inside the square |x|, |y| <= n is in edge_set."""
    def full(n):
        for x in range(-n, n + 1):
            for y in range(-n, n + 1):
                for b in ((x + 1, y), (x, y + 1)):
                    if max(abs(b[0]), abs(b[1])) <= n and tuple(sorted(((x, y), b))) not in edge_set:
                        return False
        return True
    n = 0
    while full(n + 1):
        n += 1
    return n


def verify():
    out = {}
    for g in range(GENS + 1):
        pts = generation(g)
        assert len(pts) == 2 ** g + 1
        assert np.all(np.abs(np.diff(pts, axis=0)).sum(axis=1) == 1)                   # unit grid steps
        e = edges(pts)
        assert len(set(e)) == len(e) == 2 ** g, g                                         # no edge twice
        if g:
            t = turns(pts)
            assert t == paperfolding(2 ** g - 1), g                                       # the creases
            prev = turns(generation(g - 1)) if g > 1 else ''
            flip = prev[::-1].translate(str.maketrans('LR', 'RL'))
            assert t == prev + 'R' + flip                                                 # fold recurrence
            a, b = swung(generation(g - 1), np.pi / 2)
            assert np.allclose(np.vstack([a, b]), pts)                                    # the swing ends exactly here
        touch_points(pts)
        z = complex(*pts[-1])
        assert z == (1 - 1j) ** g                    # end point: sqrt(2) further out, turned 45 degrees, each time
    assert turns(generation(4)) == 'RRLRRLLRRRLLRLL'
    g10 = generation(GENS)
    assert bbox(g10) == ([-10, -37], [21, 10]) and g10[-1].tolist() == [0, -32]
    touches = touch_points(g10)
    four = [rotate_about_origin(g10, k) for k in range(4)]
    all_edges = [e for p in four for e in edges(p)]
    assert len(set(all_edges)) == len(all_edges) == 4096                                  # no shared edge
    filled = covered_square(set(all_edges))
    assert filled == 11                                  # every edge within 11 segments of the start
    union = np.vstack(four)
    assert bbox(union) == ([-37, -37], [37, 37])
    shared_vertices = set(map(tuple, four[0].tolist()))
    shared_vertices = sum(len(shared_vertices & set(map(tuple, p.tolist()))) for p in four[1:])
    out.update(segments={g: 2 ** g for g in range(GENS + 1)}, turns_g4=turns(generation(4)),
               bbox_g10=bbox(g10), end_g10=g10[-1].tolist(), touch_points_g10=len(touches),
               four_copies_edges=len(set(all_edges)), four_copies_bbox=bbox(union),
               four_copies_fill_every_edge_within=filled,
               vertices_g10_shared_with_other_copies=shared_vertices)
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=1))

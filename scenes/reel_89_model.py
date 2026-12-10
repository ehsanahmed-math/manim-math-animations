"""Reel 89 (one rule behind a giraffe's coat): seeds, growing circles and the Voronoi diagram they make.

36 seeds are scattered in a rounded rectangle (6.4 x 7.4, centred at (-0.375, 0.6), in screen units) by deterministic
Poisson-disk dart throwing (no two closer than 0.85). Every seed grows a circle of the same radius t. A point is
claimed by the first circle that reaches it, i.e. by its nearest seed once t reaches that distance, so the region a
seed claims at radius t is exactly

    (its Voronoi cell, clipped to the rectangle)  intersected with  (the disk of radius t around it).

`claimed(i, t)` builds that shape (a convex polygon whose free sides are circle arcs). Walls are pieces of Voronoi
edges, which lie on perpendicular bisectors: every wall point is equally far from its two seeds. Corners (Voronoi
vertices) are equally far from three seeds, and the circle through those three contains no other seed (the Delaunay
property). `verify()` asserts all of this, and checks claimed(i, t) against the nearest-seed rule on a fine grid.
"""
import functools
import hashlib
import math
import numpy as np
from scipy.spatial import Voronoi

C = np.array([-0.375, 0.4])                      # the region: centre, size and corner radius (screen units)
W, H, R_CORNER = 6.4, 7.0, 0.35
N, SPACING, MARGIN = 36, 0.85, 0.3               # seeds, minimum spacing, minimum distance from the region's edge
RNG_SEED = 185                                   # chosen for even cells and a long central wall (searched 0-399)
ARC_STEP = math.radians(3)                       # circle arcs are drawn as polylines with this angular step


def region_polygon(n_corner=10):
    """The rounded rectangle as a convex polygon (counter-clockwise)."""
    pts = []
    hx, hy = W / 2 - R_CORNER, H / 2 - R_CORNER
    for cx, cy, a0 in ((hx, -hy, -90), (hx, hy, 0), (-hx, hy, 90), (-hx, -hy, 180)):
        for k in range(n_corner + 1):
            a = math.radians(a0 + 90 * k / n_corner)
            pts.append(C + [cx + R_CORNER * math.cos(a), cy + R_CORNER * math.sin(a)])
    return np.array(pts)


REGION = region_polygon()


def inside_region(p, margin=0.0):
    """Is p inside the rounded rectangle, at least `margin` from its edge?"""
    d = np.abs(np.asarray(p) - C) - [W / 2 - R_CORNER, H / 2 - R_CORNER]
    outside = np.hypot(*np.maximum(d, 0)) + min(max(d[0], d[1]), 0)
    return outside <= R_CORNER - margin


def poisson_seeds(seed=None):
    """Dart throwing: random points in the region, kept when at least SPACING from every kept point."""
    rng = np.random.default_rng(RNG_SEED if seed is None else seed)
    pts = []
    for _ in range(200000):
        p = C + (rng.random(2) - .5) * [W, H]
        if inside_region(p, MARGIN) and all(np.hypot(*(p - q)) >= SPACING for q in pts):
            pts.append(p)
            if len(pts) == N:
                return np.array(pts)
    raise AssertionError('could not place the seeds')


def clip_convex(poly, clip):
    """Sutherland-Hodgman: polygon `poly` clipped by the convex counter-clockwise polygon `clip`."""
    out = list(map(np.asarray, poly))
    for a, b in zip(clip, np.roll(clip, -1, 0)):
        if not out:
            break
        e = b - a
        side = lambda p: e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        src, out = out, []
        for p, q in zip(src, src[1:] + src[:1]):
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                out.append(p + (q - p) * sp / (sp - sq))
    return np.array(out)


@functools.lru_cache(None)
def diagram():
    """Seeds, clipped cells, walls and corners."""
    s = poisson_seeds()
    far = C + 100 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])       # bound every real cell
    vor = Voronoi(np.vstack([s, far]))
    cells, raw = [], []
    for i in range(N):
        reg = vor.regions[vor.point_region[i]]
        assert -1 not in reg and reg
        poly = vor.vertices[reg]
        c = poly.mean(0)
        poly = poly[np.argsort(np.arctan2(*(poly - c).T[::-1]))]          # counter-clockwise
        raw.append(poly)
        cells.append(clip_convex(poly, REGION))
    interior = [all(inside_region(v) for v in raw[i]) for i in range(N)]
    walls = []                                                           # (i, j, a, b): the wall between seeds i and j
    for (i, j), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if i < N and j < N and -1 not in rv:
            seg = clip_segment(vor.vertices[rv[0]], vor.vertices[rv[1]])
            if seg is not None:
                walls.append((int(min(i, j)), int(max(i, j)), *seg))
    corners = []                                                         # (vertex, (i, j, k)) inside the region
    for vi, v in enumerate(vor.vertices):
        owners = tuple(sorted(i for i in range(N) if vi in vor.regions[vor.point_region[i]]))
        if len(owners) == 3 and inside_region(v):
            corners.append((v, owners))
    return s, cells, interior, walls, corners


def clip_segment(a, b):
    """The part of segment ab inside the region (None if none)."""
    poly = clip_convex([a, b, b, a], REGION) if False else None
    ts = [0.0, 1.0]
    for p, q in zip(REGION, np.roll(REGION, -1, 0)):
        e = q - p
        fa = e[0] * (a[1] - p[1]) - e[1] * (a[0] - p[0])
        fb = e[0] * (b[1] - p[1]) - e[1] * (b[0] - p[0])
        if fa < 0 and fb < 0:
            return None
        if fa < 0 <= fb:
            ts[0] = max(ts[0], fa / (fa - fb))
        elif fb < 0 <= fa:
            ts[1] = min(ts[1], fa / (fa - fb))
    if ts[1] - ts[0] < 1e-9:
        return None
    return a + (b - a) * ts[0], a + (b - a) * ts[1]


def seeds():
    return diagram()[0]


def t_full():
    """The radius at which every cell is full: the farthest any point of a cell is from its seed."""
    s, cells = diagram()[:2]
    return max(float(np.hypot(*(cells[i] - s[i]).T).max()) for i in range(N))


def claimed(i, t):
    """Seed i's claimed region at radius t: its clipped cell intersected with the disk of radius t, as a
    counter-clockwise polyline (arcs sampled every ARC_STEP). Empty array when t <= 0."""
    s, cells = diagram()[:2]
    return poly_disk(cells[i], s[i], t)


def poly_disk(poly, c, t):
    """Convex polygon (counter-clockwise, containing c) intersected with the disk of radius t around c."""
    if t <= 1e-9:
        return np.zeros((0, 2))
    d = np.hypot(*(poly - c).T)
    if d.max() <= t:
        return poly.copy()
    pieces = []                                       # inside-disk parts of the edges, in order
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        A, B, Cc = e @ e, 2 * e @ (a - c), (a - c) @ (a - c) - t * t
        disc = B * B - 4 * A * Cc
        if disc <= 0:
            continue
        r = math.sqrt(disc)
        u0, u1 = max((-B - r) / (2 * A), 0.0), min((-B + r) / (2 * A), 1.0)
        if u1 - u0 > 1e-12:
            pieces.append((a + e * u0, a + e * u1))
    if not pieces:                                    # the circle lies inside the polygon
        k = int(math.ceil(2 * math.pi / ARC_STEP))
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
        return c + t * np.c_[np.cos(ang), np.sin(ang)]
    out = []
    for n, (p, q) in enumerate(pieces):
        out.append(p)
        if np.hypot(*(q - p)) > 1e-12:
            out.append(q)
        p2 = pieces[(n + 1) % len(pieces)][0]
        if np.hypot(*(p2 - q)) > 1e-9:                # free circle arc from q to the next piece (counter-clockwise)
            a0, a1 = math.atan2(*(q - c)[::-1]), math.atan2(*(p2 - c)[::-1])
            if a1 <= a0:
                a1 += 2 * math.pi
            k = max(1, int(math.ceil((a1 - a0) / ARC_STEP)))
            for a in np.linspace(a0, a1, k + 1)[1:-1]:
                out.append(c + t * np.array([math.cos(a), math.sin(a)]))
    return np.array(out)


def wall(i, j, t):
    """The wall between seeds i and j at radius t (the part of their Voronoi edge within t of them), or None."""
    s, walls = diagram()[0], diagram()[3]
    for a_, b_, a, b in walls:
        if (a_, b_) == (min(i, j), max(i, j)):
            return seg_disk(a, b, s[i], t)
    return None


def seg_disk(a, b, c, t):
    e = b - a
    A, B, Cc = e @ e, 2 * e @ (a - c), (a - c) @ (a - c) - t * t
    disc = B * B - 4 * A * Cc
    if disc <= 0:
        return None
    r = math.sqrt(disc)
    u0, u1 = max((-B - r) / (2 * A), 0.0), min((-B + r) / (2 * A), 1.0)
    return (a + e * u0, a + e * u1) if u1 > u0 else None


def points_in_poly(pts, poly):
    """Which of the points pts (n, 2) lie inside the polygon (even-odd rule), vectorised."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        cross = (y0 > y) != (y1 > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cross & (x < xi)
    return inside


def dist_to_poly(pts, poly):
    """Distance from each point to the polygon's boundary, vectorised."""
    best = np.full(len(pts), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        u = np.clip((pts - a) @ e / max(e @ e, 1e-18), 0, 1)
        best = np.minimum(best, np.hypot(*(a + u[:, None] * e - pts).T))
    return best


def checksum():
    return hashlib.sha256(np.round(seeds(), 12).tobytes()).hexdigest()[:16]


DEMO_WALL = (14, 26)                             # the key move's wall; its corner end is shared with seed 19
DEMO_THIRD = 19
DEMO_CELL = 13                                   # the "closest seed wins" cell


def demo():
    """The demo wall as (corner end V, far end F) with the radius at which each end forms, the corner circle's radius,
    and the wall parameter (0 at V, 1 at F) of the two seeds' midpoint, where the wall starts."""
    s, cells, interior, walls, corners = diagram()
    i, j = DEMO_WALL
    seg = [(a, b) for a_, b_, a, b in walls if (a_, b_) == (i, j)][0]
    v = [c for c, o in corners if set(o) == {i, j, DEMO_THIRD}][0]
    V, F = (seg[0], seg[1]) if np.hypot(*(seg[0] - v)) < 1e-9 else (seg[1], seg[0])
    mid = (s[i] + s[j]) / 2
    L = float(np.hypot(*(F - V)))
    u_mid = float((mid - V) @ (F - V) / L ** 2)
    return {'V': V, 'F': F, 'L': L, 'u_mid': u_mid, 'half': float(np.hypot(*(s[i] - s[j]))) / 2,
            'R': float(np.hypot(*(V - s[i]))), 't_F': float(np.hypot(*(F - s[i])))}


def verify_demo():
    s, cells, interior, walls, corners = diagram()
    d = demo()
    i, j = DEMO_WALL
    assert all(interior[m] for m in (i, j, DEMO_THIRD, DEMO_CELL)), 'demos use complete (interior) cells only'
    mid = (s[i] + s[j]) / 2
    assert 0 < d['u_mid'] < 1 and np.hypot(*(d['V'] + d['u_mid'] * (d['F'] - d['V']) - mid)) < 1e-9, \
        'the wall starts at the midpoint of its two seeds (where their circles first touch)'
    others = [np.hypot(*(d['V'] - s[m])) for m in range(N) if m not in (i, j, DEMO_THIRD)]
    assert min(others) > d['R'] + 1e-3, 'the corner circle holds no other seed'
    assert d['L'] >= 1.2
    return {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(v, 4)) for k, v in d.items()}


def verify():
    s, cells, interior, walls, corners = diagram()
    out = {}
    # reproducible seeds, spacing and margin
    assert np.array_equal(poisson_seeds(), s)
    dmin = min(float(np.hypot(*(s[i] - s[j]))) for i in range(N) for j in range(i))
    assert dmin >= SPACING and all(inside_region(p, MARGIN) for p in s)
    out['seeds'] = {'n': N, 'checksum': checksum(), 'closest_pair': round(dmin, 4), 'interior_cells': sum(interior)}
    # walls: both ends equally far from the wall's two seeds (perpendicular bisector), and no seed closer
    worst = 0.0
    for i, j, a, b in walls:
        for p in (a, b, (a + b) / 2):
            di, dj = np.hypot(*(p - s[i])), np.hypot(*(p - s[j]))
            worst = max(worst, abs(di - dj))
            assert np.hypot(*(s - p).T).min() >= di - 1e-9
    assert worst < 1e-9, worst
    # corners: equally far from three seeds, and the circle through them holds no other seed
    worst_c, margin_c = 0.0, math.inf
    for v, (i, j, k) in corners:
        d = [np.hypot(*(v - s[m])) for m in (i, j, k)]
        worst_c = max(worst_c, max(d) - min(d))
        others = [np.hypot(*(v - s[m])) for m in range(N) if m not in (i, j, k)]
        margin_c = min(margin_c, min(others) - max(d))
    assert worst_c < 1e-9 and margin_c > 0, (worst_c, margin_c)
    out['walls'] = {'n': len(walls), 'max_unequal': worst}
    out['corners'] = {'n': len(corners), 'max_unequal': worst_c, 'closest_other_seed_margin': round(margin_c, 4)}
    # the growing circles claim exactly the nearest-seed points within reach (checked on a fine grid)
    tf = t_full()
    xs = np.arange(C[0] - W / 2, C[0] + W / 2, 0.061) + .013
    ys = np.arange(C[1] - H / 2, C[1] + H / 2, 0.061) + .007
    grid = np.array([[x, y] for x in xs for y in ys if inside_region([x, y])])
    dists = np.hypot(*(grid[:, None, :] - s[None]).transpose(2, 0, 1))
    near, dnear = dists.argmin(1), dists.min(1)
    checked = 0
    sag = 1 - math.cos(ARC_STEP / 2)                       # how far a sampled arc sits inside the true circle
    for t in (0.3, 0.45, 0.6, 0.8, tf):
        inside = np.zeros((len(grid), N), bool)
        edge = np.zeros(len(grid), bool)
        for k in range(N):
            poly = claimed(k, t)
            if len(poly):
                inside[:, k] = points_in_poly(grid, poly)
                edge |= dist_to_poly(grid, poly) < 2e-3
        edge |= np.abs(dnear - t) < t * sag + 2e-3         # on a circle (arcs are sampled polylines)
        expect = np.zeros_like(inside)
        expect[np.arange(len(grid)), near] = dnear <= t
        bad = ~edge & (inside != expect).any(1)
        assert not bad.any(), (t, grid[bad][:3])
        checked += int((~edge).sum())
    out['demo'] = verify_demo()
    out['growth'] = {'grid_points_checked': checked, 't_full': round(tf, 4),
                     't_first_meeting': round(dmin / 2, 4)}
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=1))

"""Reel 89: one rule behind a giraffe's coat (Voronoi; Nature's Hidden Math).

One set of 36 seeds and the diagram their equal-speed circles grow into (scenes/reel_89_model.py), drawn on one clock
timed to the measured narration (narration/reel_89_narration.json). Every frame is redrawn from the clock:
- the claimed regions at the growth radius T(t): each seed's Voronoi cell (clipped to the rounded rectangle)
  intersected with its disk, so circles grow, flatten where they meet and become polygons;
- one look blended from four styles: plain (white walls and seeds), giraffe (cream walls, brown patches), dried mud
  (sand plates, dark jittered cracks) and dragonfly wing (the same diagram squeezed into a wing outline, white veins,
  faint blue cells). The restyles are illustrations of the same polygons, not models of how those patterns form;
- the key move, zoomed in: a yellow point slides along one wall with equal yellow distances to its two seeds (live
  readout above), the wall's straight line, then the corner with its third seed and the dashed circle through all three;
- "closest seed wins": a test point moving inside one complete cell, its own distance against the nearest other one.
The hook shows the giraffe pattern finishing, then rewinds to bare seeds; the end rewinds the giraffe pattern and
regrows it into the first frame. An audit checks the layout every frame.
"""
import functools
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from manim import *
from manim.utils.family import extract_mobject_family_members
from latex_support import configure_project_latex
from scenes import reel_89_model as M

configure_project_latex()
config.frame_width, config.frame_height = 9, 16
config.background_color = '#090B12'
BG, WHITE, GREY, PANEL = map(ManimColor, ['#090B12', '#F7F8FC', '#A9B1C3', '#121722'])
BLUE, ORANGE, YELLOW, GREEN = map(ManimColor, ['#4DA3FF', '#FF8A3D', '#FFD84D', '#42D392'])
SAFE = (-3.75, -4.25, 3.0, 5.5)
SAFE_CX = (SAFE[0] + SAFE[2]) / 2
ROOT = Path(__file__).resolve().parents[1]
MODEL = M.verify()                                   # every geometric claim, asserted at import
SEEDS, CELLS = M.seeds(), M.diagram()[1]
TF = M.t_full()
DEMO = M.demo()
I, J = M.DEMO_WALL
K, QC = M.DEMO_THIRD, M.DEMO_CELL

# ---------------------------------------------------------------- narration clock
NARR = json.loads((ROOT / 'narration/reel_89_narration.json').read_text(encoding='utf-8'))
SEGS = NARR['segments']
assert abs(NARR['track_duration'] * 15 - round(NARR['track_duration'] * 15)) < 1e-3
END = round(NARR['track_duration'] * 15) / 15             # whole frames at 15 and 30 fps


def S(i):
    return SEGS[i - 1]['start']


def E(i):
    return SEGS[i - 1]['latest_end'] - .02


def at(i, words):
    """When the words start inside narration line i (by their position in the written sentence)."""
    text = SEGS[i - 1]['text']
    return S(i) + (E(i) - S(i)) * text.index(words) / len(text)


# ---------------------------------------------------------------- the growth radius
T0 = .70                                             # the radius on the first (and last) frame
T_DONE = 2.4                                         # the hook's pattern is complete
R0 = (TF - T0) / T_DONE                              # growth speed across the loop seam
T_RW0 = at(1, 'look like')                           # after a 1-second look, the hook's pattern rewinds ...
T_RW1 = E(1) + .35                                   # ... to bare seeds
T_MEET = at(4, 'meet') + .1                          # the demo pair's circles touch (radius = half their distance)
T_GROW = at(3, 'grow a circle')
T_REGROW = at(13, 'closest seed wins') - .15        # the pattern rewinds to small spots


V_GROW = DEMO['half'] / (T_MEET - T_GROW)          # "all at the same speed": one constant speed until all are full
T_FULL = T_GROW + TF / V_GROW


def build_radius():
    """Smooth radius keys outside the growth; from "grow a circle" until every cell is full it is exactly linear."""
    k = [(-1, T0 - R0), (0, T0), (1, T0 + R0), (T_DONE, TF), (T_RW0, TF), (T_RW1, 0.0), (T_GROW, 0.0),
         (T_FULL, TF), (at(13, 'nature keeps'), TF), (T_REGROW, .2), (END - 1, T0 - R0), (END, T0),
         (END + 1, T0 + R0)]
    ts, vs = zip(*k)
    assert all(b > a for a, b in zip(ts, ts[1:])), ts
    return PchipInterpolator(ts, vs)


RADIUS = build_radius()


def radius(t):
    if T_GROW <= t <= T_FULL:
        return V_GROW * (t - T_GROW)
    return max(0.0, float(RADIUS(t)))


TS = np.arange(0, END, 1 / 30)
assert abs(radius(END) - radius(0)) < 1e-9 and abs(radius(T_MEET) - DEMO['half']) < 1e-9
assert all(radius(t) <= TF + 1e-9 for t in TS)
assert all(abs(radius(t) - V_GROW * (t - T_GROW)) < 1e-9 for t in np.arange(T_GROW, T_FULL, .05))   # constant speed
assert max(radius(t) for t in np.arange(T_RW1, T_GROW, .02)) < 1e-9          # bare seeds until "grow a circle"

# ---------------------------------------------------------------- timeline of looks
class Timeline:
    """Named values that hold, then ramp between times."""

    def __init__(self):
        self.init, self.ramps = {}, {}

    def set(self, name, value):
        self.init[name] = value; self.ramps[name] = []

    def ramp(self, name, t0, t1, value=1, rate=smooth, pulse=False):
        assert t1 > t0 and (not self.ramps[name] or self.ramps[name][-1][1] <= t0 + 1e-9), (name, t0)
        self.ramps[name].append((t0, t1, value, rate, pulse))

    def pulse(self, name, t0, t1, peak=1):
        self.ramp(name, t0, t1, peak, there_and_back, pulse=True)

    def __call__(self, name, t):
        v = self.init[name]
        for t0, t1, v1, rate, pulse in self.ramps[name]:
            if t < t0:
                break
            if t >= t1:
                v = v if pulse else v1; continue
            return v + (v1 - v) * rate((t - t0) / (t1 - t0))
        return v


T_CORNER = at(7, 'you get a corner')


def build_timeline():
    T = Timeline()
    for name, v in {'hook': 1, 'sp': 0, 'dm': 0, 'pu': DEMO['u_mid'], 'bl': 0, 'k3': 0, 'cc': 0,
                    'hl': 0, 'qu': 0, 'wl': 0}.items():
        T.set(name, v)
    T.ramp('hook', E(1) - .15, E(1) + .35, 0)
    T.pulse('sp', S(2), S(2) + .9)                          # "scatter some seeds": a ripple across the seeds
    # every point on the wall is equally far from both seeds: a point slides along the formed part of the wall
    T.ramp('dm', S(5) - .1, S(5) + .3)
    T.ramp('pu', S(5) + .3, at(5, 'as far from one') - .1, .80)
    T.ramp('pu', at(5, 'as far from one'), E(5) - .2, .16)
    T.ramp('pu', S(6) - .1, E(6) - .1, .80)                 # clear of the seeds' segment and its right angle
    # a perfectly straight line: the wall's line, and the right angle where it crosses the seeds' segment
    T.ramp('bl', S(6) - .05, S(6) + .45)
    T.ramp('bl', S(7) - .1, S(7) + .3, 0)
    # where three circles meet: a corner, equally far from three seeds; the circle through them
    T.ramp('pu', S(7) + .2, T_CORNER + .1, 0.0)
    T.ramp('k3', T_CORNER - .05, T_CORNER + .35)
    T.ramp('cc', at(7, 'equally far') - .1, at(7, 'equally far') + .9)
    T.ramp('dm', S(8) - .4, S(8) - .05, 0)
    # closest seed wins: one complete cell, a point moving inside it
    T.ramp('hl', at(8, 'every point') - .2, at(8, 'every point') + .3)
    T.ramp('qu', at(8, 'every point') - .2, E(8) + .5, 1, rate=linear)
    T.ramp('hl', S(9) + .2, S(9) + .6, 0)
    T.pulse('wl', at(9, 'Voronoi') - .1, at(9, 'Voronoi') + .8)
    T.ramp('hook', END - .7, END - .05)
    return T


TL = build_timeline()

# ---------------------------------------------------------------- styles (one look at a time, blended in between)
PLAIN_FILL = ManimColor('#222731')                   # 7% white over the panel, opaque
STYLES = {
    'plain': dict(bg=PANEL, fill=PLAIN_FILL, fill_op=1, tone=0, inset=0, rnd=0, jitter=0, grad=0, line=WHITE,
                  line_w=3.0, line_op=.95, seeds=1, wing=0),
    'giraffe': dict(bg=ManimColor('#EEE0C2'), fill=ManimColor('#995325'), fill_op=1, tone=.10, inset=.07, rnd=.09,
                    jitter=0, grad=0, line=WHITE, line_w=3.0, line_op=0, seeds=0, wing=0),
    'mud': dict(bg=ManimColor('#2A1F16'), fill=ManimColor('#C2A35C'), fill_op=1, tone=.14, inset=.04, rnd=.025,
                jitter=.035, grad=1, line=WHITE, line_w=3.0, line_op=0, seeds=0, wing=0),
    'wing': dict(bg=ManimColor('#0B1322'), fill=BLUE, fill_op=.24, tone=.06, inset=0, rnd=0, jitter=0, grad=0,
                 line=WHITE, line_w=2.4, line_op=.92, seeds=0, wing=1),
}
STYLES['thick'] = dict(STYLES['giraffe'], fill=PLAIN_FILL, tone=0)     # cream walls, cells still dark
STYLES['veins'] = dict(STYLES['wing'], wing=0)                        # wing colours, not yet squeezed
STYLE_SEQ = [  # (start, end, style): each restyle on its words
    (T_RW0 + .2, T_RW1 - .2, 'plain'),
    (at(10, 'Thicken') - .05, at(10, 'and it looks'), 'thick'),         # the white walls thicken into cream ...
    (at(10, 'and it looks') + .1, at(10, 'giraffe'), 'giraffe'),        # ... then the cells fill brown
    (at(11, 'Crack it') - .05, at(11, 'Crack it') + .7, 'mud'),
    (at(12, 'Fill it') - .05, at(12, 'veins') + .3, 'veins'),           # fine white veins on a dark membrane ...
    (at(12, 'you get') - .1, at(12, 'dragonfly') + .3, 'wing'),         # ... turned and squeezed into the wing
    (at(13, 'Not exact') - .1, at(13, 'copies'), 'veins'),             # the wing opens back out ...
    (at(13, 'copies') + .05, at(13, 'but nature') + .1, 'giraffe'),     # ... and turns back into the giraffe
]


def _lerp(a, b, u):
    if isinstance(a, ManimColor):
        return ManimColor.from_rgb((1 - u) * np.array(a.to_rgb()) + u * np.array(b.to_rgb()))
    return (1 - u) * a + u * b


def style_at(t):
    cur, name = dict(STYLES['giraffe']), 'giraffe'
    for t0, t1, target in STYLE_SEQ:
        if t < t0:
            break
        if t >= t1:
            cur, name = dict(STYLES[target]), target
            continue
        u = smooth((t - t0) / (t1 - t0))
        return {k: _lerp(cur[k], STYLES[target][k], u) for k in cur}, f'{name}>{target}'
    return cur, name


assert style_at(0)[1] == style_at(END)[1] == 'giraffe'

# ---------------------------------------------------------------- captions and text
CAPTIONS = [
    (0.0, None),
    (S(2), 'Scatter seeds'),
    (S(3), 'Grow circles together'),
    (S(4), 'Circles meet: a wall'),
    (S(5), 'Equally far from both'),
    (S(6), 'A straight line'),
    (S(7), 'Corner: equal to three'),
    (S(8), 'Closest seed wins'),
    (S(9), 'A Voronoi diagram'),
    (S(10), 'Thicken the walls'),
    (at(10, 'giraffe'), 'Giraffe'),
    (S(11), 'Dried mud'),
    (S(12), 'Fill it with veins'),
    (at(12, 'dragonfly'), 'Dragonfly wing'),
    (S(13), 'Not exact copies'),
    (at(13, 'closest seed wins'), 'Closest seed wins'),
    (END - .75, None),
]
assert all(b[0] - a[0] >= .7 for a, b in zip(CAPTIONS[1:], CAPTIONS[2:])), 'caption chunks too short to read'


def _text_on_baseline(s, size=44):
    """Arial bold words with their baseline at y = 0 (a leading 'x' marks it, then is dropped)."""
    t = Text('x' + s, font='Arial', weight=BOLD, font_size=size, color=WHITE)
    t.shift(DOWN * t.submobjects[0].get_bottom()[1])
    return VGroup(*t.submobjects[1:])


def _math_on_baseline(tex, size=52):
    m = MathTex(r'\boldsymbol{x}', r'\boldsymbol{' + tex + '}', font_size=size, color=WHITE)
    m.shift(DOWN * m[0].get_bottom()[1])
    return m[1]


def caption_mob(spec):
    """Bold Arial words with bold LaTeX for the numbers, sharing one baseline, on a dark panel."""
    rows = []
    for line in spec.split('|'):
        parts = [p for p in re.split(r'(\$[^$]+\$)', line) if p]
        row = VGroup(); x = 0.0; prev = ''
        for p in parts:
            if p.startswith('$'):
                m = _math_on_baseline(p[1:-1]); txt = None
            else:
                m = _text_on_baseline(p.strip()); txt = p
            gap = 0 if not len(row) else (.16 if (prev.endswith(' ') or (txt or '').startswith(' ')) else .05)
            m.shift(RIGHT * (x + gap - m.get_left()[0]))
            x = m.get_right()[0]; row.add(m); prev = txt if txt is not None else 'M'
        rows.append(row)
    for i, r in enumerate(rows):
        r.shift(DOWN * .62 * i - RIGHT * r.get_center()[0])
    body = VGroup(*rows)
    assert body.width <= 6.31, (spec, body.width)
    assert all(len(line) <= 22 for line in re.sub(r'\$[^$]+\$', 'xx', spec).split('|')), spec
    # the panel comes from the font's reach, not these letters, so the words keep one baseline caption to caption
    top, bottom = _caption_reach()[0], _caption_reach()[1] - .62 * (len(rows) - 1)
    assert top >= body.get_top()[1] - 1e-6 and bottom <= body.get_bottom()[1] + 1e-6, spec
    panel = RoundedRectangle(width=body.width + .44, height=top - bottom + .32, corner_radius=.16)
    panel.set_fill(PANEL, opacity=.92).set_stroke(width=0)
    panel.move_to([body.get_center()[0], (top + bottom) / 2, 0])
    return VGroup(panel, body)


@functools.lru_cache(None)
def _caption_reach():
    """How far caption letters and numbers reach above and below the baseline."""
    tall = VGroup(_text_on_baseline("HOSdkl'"), _math_on_baseline(r'0123456789\%'))      # round letters overshoot
    deep = VGroup(_text_on_baseline('gjpqyQ,'), _math_on_baseline(r'0123456789\%'))
    return tall.get_top()[1], deep.get_bottom()[1]


def hook_mob():
    """The brief's "Giraffe, mud, wing: one rule" is 9.7 wide at 54: two lines, centred over the pattern."""
    a = Text('Giraffe, mud, wing:', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    b = Text('one rule', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    a.move_to([FIELD_C[0], SAFE[3] - .08 - a.height / 2, 0])
    b.move_to([FIELD_C[0], a.get_bottom()[1] - .1 - b.height / 2, 0])
    return a, b


def to_box(m):
    return np.array([m.get_corner(DL)[:2], m.get_corner(UR)[:2]])


def inside(box, area, label):
    (x0, y0), (x1, y1) = box
    ok = x0 >= area[0] - 1e-6 and y0 >= area[1] - 1e-6 and x1 <= area[2] + 1e-6 and y1 <= area[3] + 1e-6
    assert ok, (label, np.round(box, 3).tolist())


def disjoint(a, b, gap=0.0):
    (ax0, ay0), (ax1, ay1) = a; (bx0, by0), (bx1, by1) = b
    return ax1 + gap <= bx0 or bx1 + gap <= ax0 or ay1 + gap <= by0 or by1 + gap <= ay0


def live(func):
    group = VGroup(*func().submobjects)
    group.add_updater(lambda g: setattr(g, 'submobjects', list(func().submobjects)))
    return group


def poly_mob(pts2, closed=True):
    """A polygon (or open polyline) as straight cubic segments."""
    p = np.asarray(pts2, float)
    if closed:
        p = np.vstack([p, p[:1]])
    a, b = p[:-1], p[1:]
    ctrl = np.stack([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b], 1).reshape(-1, 2)
    v = VMobject()
    v.set_points(np.c_[ctrl, np.zeros(len(ctrl))])
    return v


def unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 1e-12 else np.zeros(2)


# ---------------------------------------------------------------- layout
FIELD_C = M.C                                        # the region: 6.4 x 7.0 (the brief's 7.4 less 0.4: room for
FIELD_BOX = np.array([M.C - [M.W / 2, M.H / 2], M.C + [M.W / 2, M.H / 2]])  # the two-line hook above it)
READ_Y = 4.62                                        # the distance readouts, above the region
NUMS = [f'{v / 100:.2f}' for v in range(0, 161)]
inside(FIELD_BOX, SAFE, 'region')


def view(p, f, z):
    return FIELD_C + z * (np.asarray(p) - f)


def visible(f, z):
    """The model area the region shows at camera (f, z), as a convex polygon."""
    return f + (M.REGION - FIELD_C) / z


def pick_demo_view():
    """The zoom that holds the demo wall, its three seeds and the corner circle with a margin."""
    pts = [SEEDS[I], SEEDS[J], SEEDS[K], DEMO['V'], DEMO['F']]
    ang = np.linspace(0, 2 * np.pi, 48)
    pts += list(DEMO['V'] + DEMO['R'] * np.c_[np.cos(ang), np.sin(ang)])
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    z = min(2.8, .78 * M.W / (hi - lo)[0], .78 * M.H / (hi - lo)[1])
    return (lo + hi) / 2, z


F_DEMO, Z_DEMO = pick_demo_view()
CELL_TONE = np.random.default_rng(89).uniform(-1, 1, M.N)
CELL_TILT = np.random.default_rng(90).uniform(0, 2 * np.pi, M.N)
CELL_GRAD = (np.arange(M.N) % 3 == 0).astype(float)          # a few mud plates tilted in their shading
JITTER = np.random.default_rng(91).uniform(-1, 1, (M.N, 64, 32))


@functools.lru_cache(None)
def inset_poly(i, d):
    """Cell i moved inward by d on every side: the cell cut by each of its edges' lines moved in by d (convex)."""
    P = CELLS[i]
    if d <= 0:
        return P
    out = P
    for a, b in zip(P, np.roll(P, -1, 0)):
        e = b - a
        L = float(np.hypot(*e))
        if L < 1e-9:
            continue
        n = np.array([-e[1], e[0]]) / L                                         # inward (left of a CCW edge)
        out = M.clip_convex(out, np.array([a + n * d - e * 1e3, a + n * d + e * 1e3,
                                           a + n * d + e * 1e3 + n * 1e3, a + n * d - e * 1e3 + n * 1e3]))
    assert len(out) >= 3 and M.points_in_poly(SEEDS[i][None], out)[0]
    return out


def fillet(P, r):
    """Round every sharp corner (turn over 20 degrees) with radius about r."""
    n = len(P); out = []
    for k in range(n):
        a, b, c = P[k - 1], P[k], P[(k + 1) % n]
        u1, u2 = b - a, c - b
        l1, l2 = np.hypot(*u1), np.hypot(*u2)
        if l1 < 1e-9 or l2 < 1e-9 or math.acos(np.clip(u1 @ u2 / (l1 * l2), -1, 1)) < math.radians(20):
            out.append(b); continue
        rr = min(r, .45 * l1, .45 * l2)
        p1, p2 = b - u1 / l1 * rr, b + u2 / l2 * rr
        for s in np.linspace(0, 1, 6):
            out.append((1 - s) ** 2 * p1 + 2 * s * (1 - s) * b + s * s * p2)
    return np.array(out)


def jitter(P, i, amp):
    """Mud cracks: long straight edges wobble a little (illustrative)."""
    out = []
    for k, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))):
        out.append(a)
        L = float(np.hypot(*(b - a)))
        if L > .1:
            n = min(31, int(L / .07) + 1)
            nrm = np.array([-(b - a)[1], (b - a)[0]]) / L
            for m in range(1, n):
                s = m / n
                out.append(a + (b - a) * s + nrm * amp * math.sin(math.pi * s) * JITTER[i, k % 64, m])
    return np.array(out)


# ---------------------------------------------------------------- the dragonfly wing (illustrative restyle)
WING_BASE, WING_TIP, WING_W = np.array([-3.2, -2.72]), np.array([2.45, 3.45]), 2.7
E1 = unit(WING_TIP - WING_BASE)
E2 = np.array([-E1[1], E1[0]])
WING_L = float(np.hypot(*(WING_TIP - WING_BASE)))


def wing_local(x, y):
    """Wing-frame point: x along the wing (0 base, 1 tip), y across (-0.5 trailing .. 0.5 leading)."""
    return WING_BASE + np.multiply.outer(x, WING_L * E1) + np.multiply.outer(y, WING_W * E2)


def _half_width(x, lead):
    return .5 * np.sqrt(np.clip(1 - (2 * x - 1) ** 2, 0, 1)) * (.25 + .75 * np.sqrt(x)) * (.85 if lead else 1.0)


def build_wing():
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    x = .5 + .5 * np.cos(th)
    y = np.where(np.sin(th) > 0, _half_width(x, True), -_half_width(x, False))
    pts = wing_local(x, y)
    from scipy.spatial import ConvexHull
    hull = pts[ConvexHull(pts).vertices]                      # counter-clockwise, convex
    assert all(M.inside_region(p, .12) for p in hull)
    return hull


WING = build_wing()
xs = np.linspace(.80, .88, 6)
PTERO = np.vstack([wing_local(xs, _half_width(xs, True) - .015), wing_local(xs[::-1], _half_width(xs[::-1], True) - .11)])
LEAD = wing_local(np.linspace(.02, .98, 60), _half_width(np.linspace(.02, .98, 60), True))


WING_MID = WING_BASE + .5 * WING_L * E1
WING_SCALE = np.array([WING_W / M.W, WING_L / M.H])                 # region width -> wing width, height -> length
WING_TURN = math.atan2(E1[1], E1[0]) - math.pi / 2                  # the region's "up" turns to the wing's length


def morph(p, w):
    """The region's diagram turned and squeezed (w = 0 .. 1) into the wing's frame: one rotation and one scaling."""
    if w <= 0:
        return p
    a = WING_TURN * w
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return M.C + (WING_MID - M.C) * w + ((np.asarray(p) - M.C) * (1 + (WING_SCALE - 1) * w)) @ rot.T


assert np.allclose(morph(M.C + [0, -M.H / 2], 1), WING_BASE) and np.allclose(morph(M.C + [0, M.H / 2], 1), WING_TIP)


# ---------------------------------------------------------------- the closest-seed test point's path
def build_q_path():
    """A smooth loop inside cell QC (its outline pulled 72% of the way towards the seed), by arc length."""
    P = SEEDS[QC] + .72 * (CELLS[QC] - SEEDS[QC])
    for _ in range(3):                                          # Chaikin smoothing
        a, b = P, np.roll(P, -1, 0)
        P = np.stack([.75 * a + .25 * b, .25 * a + .75 * b], 1).reshape(-1, 2)
    P = np.vstack([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    return P, s / s[-1]


Q_PATH, Q_S = build_q_path()


def q_at(u):
    u = u % 1.0
    return np.array([np.interp(u, Q_S, Q_PATH[:, 0]), np.interp(u, Q_S, Q_PATH[:, 1])])


def nearest_other(q):
    d = np.hypot(*(SEEDS - q).T); d[QC] = np.inf
    return int(np.argmin(d)), float(d.min())


for _u in np.linspace(0, 1, 400):
    _q = q_at(_u)
    assert np.hypot(*(_q - SEEDS[QC])) < nearest_other(_q)[1] - .05     # the point stays closest to its own seed


def wall_point(u):
    return DEMO['V'] + u * (DEMO['F'] - DEMO['V'])


def pick_closest_view():
    """The zoom that holds cell QC, the test point's loop and every seed it is compared with."""
    pts = np.vstack([CELLS[QC], Q_PATH, [SEEDS[nearest_other(q_at(u))[0]] for u in np.linspace(0, 1, 300)]])
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, float(min(2.0, .74 * M.W / (hi - lo)[0], .74 * M.H / (hi - lo)[1]))


F_Q, Z_Q = pick_closest_view()
CAMERA = [  # (start, end, focus, zoom): the region's view moves between these
    (S(4) - .3, S(4) + .9, F_DEMO, Z_DEMO),               # two circles meet: in on the demo wall
    (S(8) - .25, S(8) + .9, F_Q, Z_Q),                    # each region: one complete cell
    (S(9) - .1, S(9) + .8, FIELD_C, 1.0),                 # "a Voronoi diagram": the whole of it
]


def camera(t):
    f, z = np.asarray(FIELD_C, float), 1.0
    for t0, t1, f1, z1 in CAMERA:
        if t < t0:
            break
        u = 1.0 if t >= t1 else smooth((t - t0) / (t1 - t0))
        f, z = f + (np.asarray(f1) - f) * u, z * (z1 / z) ** u
    return f, z


assert camera(0)[1] == 1 and abs(camera(END)[1] - 1) < 1e-12


# the sliding point stays on the part of the wall that has formed (within the radius of both seeds)
for _t in np.arange(S(5), S(8), 1 / 30):
    assert np.hypot(*(wall_point(TL('pu', _t)) - SEEDS[I])) <= radius(_t) + 1e-9, _t
assert radius(T_CORNER) >= DEMO['R'] and abs(TL('pu', T_CORNER + .1)) < 1e-9


# ---------------------------------------------------------------- the reel
class VoronoiRule(Scene):
    def construct(self):
        self.setup_reel(0.0)
        frames = round(END * config.frame_rate)
        self.play(self.clock.animate.set_value(frames / config.frame_rate), run_time=frames / config.frame_rate - 1e-8,
                  rate_func=linear)
        self.save_checks()

    def setup_reel(self, t0):
        self.states = []
        self.hook_base = hook_mob()
        self.cap_mobs = {s: caption_mob(s) for _, s in CAPTIONS if s}
        self.nums = {s: MathTex(r'\mathbf{' + s + '}', font_size=60) for s in NUMS}     # no LaTeX mid-render
        self.eq, self.lt = MathTex(r'=', font_size=60), MathTex(r'<', font_size=60)
        self.clock = ValueTracker(t0)
        self.tick()
        self.add(live(self.frame))
        self.add(Mobject().add_updater(lambda _: self.audit()))
        self.update_mobjects(0)

    def update_to_time(self, t):
        super().update_to_time(t)
        # live() swaps in new pieces every frame: refresh Cairo's frozen family list (Reel 75).
        self.moving_mobjects = extract_mobject_family_members(self.mobjects, use_z_index=True)

    def tick(self):
        self.t = float(self.clock.get_value())

    def v(self, name):
        return float(TL(name, self.t))

    # ------------------------------------------------------------ one frame
    def frame(self):
        self.tick()
        self.items = [('field', FIELD_BOX)]
        self.inner = []
        self.readout = None                               # (terms, opacity, third-term amount), set by a demo layer
        self.T = radius(self.t)
        self.sty, self.sty_name = style_at(self.t)
        self.f, self.z = camera(self.t)
        return VGroup(self.panel_layer(), self.cell_layer(), self.seed_layer(), self.demo_layer(),
                      self.closest_layer(), self.wing_layer(), self.text_layer())

    def scr(self, p):
        return view(p, self.f, self.z)

    def panel_layer(self):
        p = RoundedRectangle(width=M.W, height=M.H, corner_radius=M.R_CORNER).move_to([*FIELD_C, 0])
        return VGroup(p.set_fill(self.sty['bg'], 1).set_stroke(GREY, 2, opacity=.3)).set_z_index(0)

    def cell_layer(self):
        st, T = self.sty, self.T
        g = VGroup()
        d, w = st['inset'], st['wing']
        clip = visible(self.f, self.z) if self.z > 1.0001 else None
        hl = self.v('hl')
        line_w = st['line_w'] * (1 + .6 * self.v('wl'))
        for i in range(M.N):
            P = M.poly_disk(inset_poly(i, round(d, 4)), SEEDS[i], T - d)
            if len(P) < 3:
                continue
            if st['rnd'] > 1e-3:
                P = fillet(P, st['rnd'])
            if st['jitter'] > 1e-4:
                P = jitter(P, i, st['jitter'])
            if w > 0:
                P = M.clip_convex(morph(P, w), M.REGION)          # mid-squeeze, nothing leaves the panel
                if len(P) < 3:
                    continue
            if clip is not None:
                P = M.clip_convex(P, clip)
                if len(P) < 3:
                    continue
            col = st['fill']
            tone = 1 + st['tone'] * CELL_TONE[i]
            col = ManimColor.from_rgb(np.clip(np.array(col.to_rgb()) * tone, 0, 1))
            op = st['fill_op']
            if i == QC and hl > 0:
                col = _lerp(col, ManimColor('#4A505E'), hl)
            # (polygon, fill opacity, stroke share): as the wing comes in, the part outside its outline fades out
            # (the inside part's opacity is chosen so the two layers composite to exactly `op` inside the wing)
            parts = [(P, op, 1.0)]
            if w > 0:
                Pin = M.clip_convex(P, WING)
                parts = [(P, op * (1 - w), 1 - w)]
                if len(Pin) >= 3:
                    parts.append((Pin, op * w / max(1 - op + op * w, 1e-6), w))
            for Q, f_op, share in parts:
                m = poly_mob(self.scr(Q))
                if st['grad'] > 1e-3 and CELL_GRAD[i]:
                    c1 = _lerp(col, ManimColor.from_rgb(np.clip(np.array(col.to_rgb()) * 1.18, 0, 1)), st['grad'])
                    c2 = _lerp(col, ManimColor.from_rgb(np.array(col.to_rgb()) * .78), st['grad'])
                    m.set_fill([c1, c2], f_op).set_sheen_direction([math.cos(CELL_TILT[i]), math.sin(CELL_TILT[i]), 0])
                else:
                    m.set_fill(col, f_op)
                m.set_stroke(st['line'], line_w, opacity=st['line_op'] * share)
                g.add(m)
        return g.set_z_index(2)

    def seed_layer(self):
        op = self.sty['seeds']
        g = VGroup()
        if op < 1e-3:
            return g
        r = .06 * self.z ** .5
        lo = SEEDS[:, 0].min()
        for i, p in enumerate(SEEDS):
            q = self.scr(p)
            if not M.points_in_poly(q[None], M.REGION)[0]:
                continue
            pulse = TL('sp', self.t - .35 * (p[0] - lo) / M.W)            # a ripple from left to right
            g.add(Circle(radius=r * (1 + .9 * pulse)).move_to([*q, 0]).set_fill(WHITE, op).set_stroke(width=0))
        return g.set_z_index(5)

    def seg(self, a, b, col, width, op=1.0, tick=False):
        a, b = self.scr(a), self.scr(b)
        g = VGroup(Line([*a, 0], [*b, 0]).set_stroke(col, width, opacity=op))
        if tick:                                          # the equal-length mark: one bold tick across the middle
            m, n = (a + b) / 2, unit(np.array([-(b - a)[1], (b - a)[0]]))
            g.add(Line([*(m - .17 * n), 0], [*(m + .17 * n), 0]).set_stroke(col, width + 2, opacity=op))
        self.inner.append(np.array([np.minimum(a, b) - .18, np.maximum(a, b) + .18]))
        return g

    def demo_layer(self):
        g = VGroup()
        dm = self.v('dm')
        if dm < 1e-3:
            return g
        P = wall_point(self.v('pu'))
        h = math.sqrt(max(self.T ** 2 - DEMO['half'] ** 2, 0)) / DEMO['L']       # the formed part of the wall
        u0, u1 = max(0.0, DEMO['u_mid'] - h), min(1.0, DEMO['u_mid'] + h)
        if u1 > u0:
            g.add(self.seg(wall_point(u0), wall_point(u1), WHITE, 7, dm))
        bl = self.v('bl')
        if bl > 1e-3:                                     # the wall's whole line (dashed) and the right angle
            d = unit(DEMO['F'] - DEMO['V'])
            a, b = self.scr(P - 6 * d), self.scr(P + 6 * d)
            seg = M.clip_segment(a, b)
            if seg is not None:
                g.add(DashedLine([*seg[0], 0], [*seg[1], 0], dash_length=.14).set_stroke(WHITE, 3, opacity=.6 * bl * dm))
            mid = (SEEDS[I] + SEEDS[J]) / 2
            g.add(self.seg(SEEDS[I], SEEDS[J], WHITE, 2.5, .55 * bl * dm))
            u, n = unit(SEEDS[J] - SEEDS[I]) * .17 / self.z, d * .17 / self.z
            sq = [mid + u, mid + u + n, mid + n]
            g.add(poly_mob(self.scr(np.array(sq)), closed=False).set_stroke(WHITE, 3, opacity=bl * dm))
        g.add(self.seg(P, SEEDS[I], YELLOW, 6, dm, tick=True), self.seg(P, SEEDS[J], YELLOW, 6, dm, tick=True))
        k3 = self.v('k3')
        if k3 > 1e-3:
            g.add(self.seg(P, SEEDS[K], YELLOW, 6, dm * k3, tick=True))
        cc = self.v('cc')
        if cc > 1e-3:
            c = self.scr(DEMO['V'])
            a0 = math.atan2(*(SEEDS[K] - DEMO['V'])[::-1])
            arc = Arc(radius=DEMO['R'] * self.z, start_angle=a0, angle=2 * math.pi * cc, arc_center=[*c, 0])
            g.add(DashedVMobject(arc, num_dashes=max(2, int(40 * cc)), dashed_ratio=.55).set_stroke(WHITE, 4, opacity=dm))
            r = DEMO['R'] * self.z
            self.inner.append(np.array([c - r - .03, c + r + .03]))
        q = self.scr(P)
        g.add(Circle(radius=.085).move_to([*q, 0]).set_fill(YELLOW, dm).set_stroke(BG, 2, opacity=dm))
        # the readout: the two (then three) distances, equal
        dist = f'{float(np.hypot(*(P - SEEDS[I]))):.2f}'
        assert dist == f'{float(np.hypot(*(P - SEEDS[J]))):.2f}'
        terms = [(dist, YELLOW), ('=', WHITE), (dist, YELLOW)]
        if k3 > 1e-3:
            terms += [('=', WHITE), (dist, YELLOW)]
        self.readout = (terms, dm, k3)
        return g.set_z_index(8)

    def closest_layer(self):
        g = VGroup()
        cs = self.v('hl')
        if cs < 1e-3:
            return g
        q = q_at(self.v('qu'))
        o, d_other = nearest_other(q)
        d_own = float(np.hypot(*(q - SEEDS[QC])))
        a, b = self.scr(q), self.scr(SEEDS[o])
        g.add(DashedLine([*a, 0], [*b, 0], dash_length=.1).set_stroke(WHITE, 4, opacity=.85 * cs))
        self.inner.append(np.array([np.minimum(a, b) - .1, np.maximum(a, b) + .1]))
        g.add(self.seg(q, SEEDS[QC], YELLOW, 6, cs))
        g.add(Circle(radius=.085).move_to([*a, 0]).set_fill(YELLOW, cs).set_stroke(BG, 2, opacity=cs))
        self.readout = ([(f'{d_own:.2f}', YELLOW), ('<', WHITE), (f'{d_other:.2f}', WHITE)], cs, 0)
        return g.set_z_index(8)

    def wing_layer(self):
        g = VGroup()
        w = self.sty['wing']
        if w < 1e-3:
            return g
        g.add(poly_mob(self.scr(WING)).set_stroke(WHITE, 4, opacity=w).set_fill(opacity=0))
        g.add(poly_mob(self.scr(LEAD), closed=False).set_stroke(WHITE, 8, opacity=w))
        g.add(poly_mob(self.scr(PTERO)).set_fill(ManimColor('#2B2118'), .95 * w).set_stroke(WHITE, 2, opacity=w))
        return g.set_z_index(6)

    def text_layer(self):
        g = VGroup()
        h = self.v('hook')
        if h > 1e-3:
            h1, h2 = (m.copy().set_opacity(h) for m in self.hook_base)
            self.items += [('hook', to_box(h1)), ('hook', to_box(h2))]
            g.add(h1, h2)
        ro = self.readout
        if ro and ro[1] > 1e-3:
            terms, op, k3 = ro
            mobs = []
            for i, (s, col) in enumerate(terms):
                assert s in '=<' or s in self.nums, s
                base = self.eq if s == '=' else self.lt if s == '<' else self.nums[s]
                m = base.copy().set_color(col)
                fade = k3 if i >= 3 else 1.0
                mobs.append(m.set_opacity(op * fade))
            row = VGroup(*mobs).arrange(RIGHT, buff=.22).move_to([FIELD_C[0], READ_Y, 0])
            self.items.append(('readout', to_box(row)))
            g.add(row)
        shown = [s for s0, s in CAPTIONS if s0 <= self.t + 1e-9]
        self.shown_caption = shown[-1] if shown else None
        if self.shown_caption:
            cap = self.cap_mobs[self.shown_caption].copy()
            cap.move_to([SAFE_CX, SAFE[1] + .01 + cap.height / 2, 0])
            self.items.append(('caption', to_box(cap)))
            g.add(cap)
        return g.set_z_index(40)

    # ------------------------------------------------------------ checks every frame
    def audit(self):
        t = self.t
        boxes = {}
        for name, box in self.items:
            boxes.setdefault(name, []).append(box)
        for name, bs in boxes.items():
            for b in bs:
                inside(b, SAFE, name)
        for b in self.inner:
            inside(b, (*FIELD_BOX[0], *FIELD_BOX[1]), 'demo lines and marks')
        names = ('field', 'hook', 'readout', 'caption')
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for ba in boxes.get(a, []):
                    for bb in boxes.get(b, []):
                        assert disjoint(ba, bb, .05), (a, b, t)
        self.states.append({'t': round(t, 4), 'radius': round(self.T, 4), 'style': self.sty_name,
                            'zoom': round(self.z, 3), 'caption': self.shown_caption})

    def save_checks(self):
        out = ROOT / 'media/qa/reel_89' / f'render_{config.pixel_height}p{config.frame_rate:g}'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scene_checks.json').write_text(json.dumps({
            'duration': END, 'frames_audited': len(self.states), 'model': MODEL, 'captions': CAPTIONS,
            'radius_first_frame': T0, 'radius_full': TF, 'camera': CAMERA,
            'style_sequence': STYLE_SEQ, 'states': self.states}, indent=1, default=str), encoding='utf-8')


class VoronoiStill(VoronoiRule):
    """Style frame at time AT (one frame, same code path as the reel)."""
    AT = 0.0

    def construct(self):
        self.setup_reel(self.AT)


def _still(name, t):
    return type(name, (VoronoiStill,), {'AT': t})


StillHook = _still('StillHook', 0.3)
StillRewind = _still('StillRewind', T_RW0 + 1.0)
StillSeeds = _still('StillSeeds', S(2) + .5)
StillGrow = _still('StillGrow', at(3, 'all at the same') + .3)
StillWall = _still('StillWall', E(4) - .1)
StillEqual = _still('StillEqual', at(5, 'as far from one') - .2)
StillLine = _still('StillLine', E(6) - .2)
StillCorner = _still('StillCorner', E(7) - .1)
StillClosest = _still('StillClosest', at(8, 'own seed'))
StillVoronoi = _still('StillVoronoi', E(9) - .1)
StillGiraffe = _still('StillGiraffe', E(10))
StillMud = _still('StillMud', E(11) + .2)
StillWing = _still('StillWing', E(12) + .2)
StillEnd = _still('StillEnd', END - 1 / 30)

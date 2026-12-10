"""Reel 96: Da Vinci's tree rule (Nature's Hidden Math).

One branching tree (scenes/reel_96_model.py: every split shares its branch's cross-section area, d^2 = d1^2 + d2^2)
on one clock timed to the measured narration (narration/reel_96_narration.json). Every frame is drawn from the clock:
- the tree: each branch keeps its diameter from fork to fork, so it thins at every fork; grown up to a number of
  levels, its widths from the exponent Delta (2 = Leonardo's rule), swaying in the wind, tinted, or a sepia sketch;
- one disc tray beside the trunk: the trunk's disc on the left; cut discs fly in on the right and flow into one disc,
  each becoming its own wedge (its share of the area), and the pie matches the trunk's disc.
The story: a cut high in the crown; its discs flow into one disc equal to the trunk's (the hook); the cut sweeps; the
branches flow back into the trunk; the tree grows again; one fork shares its disc; cuts at three heights; areas add,
not widths; two equal branches give sqrt 2, not 2; real trees: Delta from 1.8 to 2.3; the wind (one explanation,
2011); Leonardo's notebook; the high cut again, its discs flying into the first frame (seamless loop).
An audit checks the layout every frame.
"""
import functools
import json
from pathlib import Path
import numpy as np
from manim import *
from manim.utils.family import extract_mobject_family_members
from latex_support import configure_project_latex
from scenes import reel_96_model as M

configure_project_latex()
config.frame_width, config.frame_height = 9, 16
config.background_color = '#090B12'
BG, WHITE, GREY, PANEL = map(ManimColor, ['#090B12', '#F7F8FC', '#A9B1C3', '#121722'])
YELLOW, GREEN, BLUE, ORANGE = map(ManimColor, ['#FFD84D', '#42D392', '#4DA3FF', '#FF8A3D'])
BROWN, SEPIA, PARCH = map(ManimColor, ['#9A6236', '#4A2E17', '#E9DCC0'])
SAFE = (-3.75, -4.25, 3.0, 5.5)
SAFE_CX = (SAFE[0] + SAFE[2]) / 2
ROOT = Path(__file__).resolve().parents[1]
MODEL = M.verify()

# ---------------------------------------------------------------- narration clock
NARR = json.loads((ROOT / 'narration/reel_96_narration.json').read_text(encoding='utf-8'))
SEGS = NARR['segments']
assert abs(NARR['track_duration'] * 15 - round(NARR['track_duration'] * 15)) < 1e-3
END = round(NARR['track_duration'] * 15) / 15             # whole frames at 15 and 30 fps


def S(i):
    return SEGS[i - 1]['start']


def E(i):
    return SEGS[i - 1]['latest_end'] - .02


# word onsets inside each cue (from the voice track's pauses and phoneme counts; signal analysis, not listening)
WORD = {k: S(i) + dt for k, (i, dt) in {
    'noticed': (1, 1.24), 'follow': (1, 2.67), 'cut 2': (2, .04), 'anywhere 2': (2, .59), 'and 2': (2, 1.23),
    'branches 2': (2, 1.56), 'trunk 2': (2, 2.60), 'watch': (3, .08), 'split': (3, .76), 'every': (4, .04),
    'branch 4': (4, .70), 'splits': (4, 1.06), 'the 4': (4, 1.67), 'share': (4, 2.51), 'cut 5': (5, .04),
    'height': (5, 1.13), 'gather': (5, 1.71), 'circles': (5, 2.53), 'and 5': (5, 3.78), 'together': (5, 3.97),
    'exactly': (5, 4.76), 'trunk 5': (5, 5.34), 'areas': (6, .61), 'not 6': (6, 1.61), 'two 7': (7, .04),
    'branches 7': (7, .63), 'only': (7, 1.27), 'trunk 7': (7, 1.88), 'about': (7, 2.21), 'one 7': (7, 2.53),
    'four': (7, 3.08),
    'thick': (7, 3.84), 'not 7': (7, 4.49), 'real': (8, .05), 'roughly': (8, 1.26), 'measured': (9, .03),
    'land': (9, .66), 'either': (9, 1.28), 'but': (9, 2.74), 'why': (10, .07), 'one 10': (10, .49),
    'built': (10, 3.03), 'tree 10': (10, 4.17), 'equally': (10, 4.57), 'wind': (10, 5.92), 'so 10': (10, 7.05),
    'weak': (10, 8.16), 'about 11': (11, 1.23), 'ago': (11, 2.53), 'cut 12': (12, .03), 'it 13': (13, .06),
    'adds': (13, .45), 'up 13': (13, .67)}.items()}

# ---------------------------------------------------------------- the tree and its pose
TREE, NB = M.TREE, M.N
LEVEL, PARENT, KIDS = TREE['level'], TREE['parent'], TREE['kids']
LENS = np.linalg.norm(TREE['end'] - TREE['start'], axis=1)
BEND = .0045 * LEVEL * (LEVEL + 1) / 2               # how far a full gust turns a branch (radians), more higher up
MINW = .035                                          # the thinnest twig drawn (phone readability)
D2 = M.diameters()


def _rank():
    """Depth-first order with each fork's children left to right, so a cut's discs run left to right and siblings
    stay neighbours."""
    order = []

    def visit(i):
        order.append(i)
        for k in sorted(KIDS[i], key=lambda k: TREE['end'][k][0]):
            visit(k)
    visit(0)
    rank = np.empty(NB, int)
    rank[order] = np.arange(NB)
    return rank


RANK = _rank()


@functools.lru_cache(maxsize=32)
def pose(delta=2.0, wind=0.0):
    """Branch start and end points (the wind turns each branch by BEND times the gust) and diameters for delta."""
    lean = TREE['lean'] + wind * BEND
    s, e = np.empty((NB, 2)), np.empty((NB, 2))
    for i in range(NB):                                  # parents come first
        s[i] = M.BASE if i == 0 else e[PARENT[i]]
        e[i] = s[i] + LENS[i] * np.array([np.sin(lean[i]), np.cos(lean[i])])
    return s, e, M.diameters(delta)


def cut_discs(h, delta=2.0, wind=0.0):
    """The discs a horizontal cut at height h makes: [(branch, centre, diameter)], left to right."""
    s, e, d = pose(round(delta, 4), round(wind, 4))
    cr = sorted(M.crossing(h, s, e), key=lambda c: RANK[c[0]])
    return [(i, np.array([x, h]), d[i]) for i, x in cr]


# ---------------------------------------------------------------- the disc tray
R_T = .55                                             # the trunk's disc in the tray (radius)
K = 2 * R_T / M.D0                                    # tray discs are K times their size on the tree
TRAY_Y = -1.85
TRUNK_C, SLOT = np.array([.69, TRAY_Y]), np.array([2.35, TRAY_Y])
EQ_C = np.array([(TRUNK_C[0] + SLOT[0]) / 2, TRAY_Y])
UNIT_C = [np.array([1.75, TRAY_Y]), np.array([2.6, TRAY_Y])]       # two equal discs (diameter 1 in tray units)
U = K * D2[1]                                        # the tray unit: one equal branch's diameter
assert abs(U * 2 ** .5 - 2 * R_T) < 1e-12            # sqrt 2 units = the trunk's disc
SHARE_P = 1                                          # the right limb: its fork shares 42% / 58%
SHARE_KIDS = sorted(KIDS[SHARE_P], key=lambda k: TREE['end'][k][0])
CHILD_C = [np.array([1.95, TRAY_Y]), np.array([2.65, TRAY_Y])]


def unit(a):
    return np.array([np.cos(a), np.sin(a)])


def wedges(ds):
    """A pie of discs ds: its radius and wedge edges (anticlockwise from the top), wedge i having disc i's share."""
    a = np.asarray(ds, float) ** 2
    return np.sqrt(a.sum()) / 2, np.pi / 2 + 2 * np.pi * np.concatenate([[0], np.cumsum(a / a.sum())])


def disc_pts(c, r, a_mid, n=64):
    """A circle, starting at the point facing its wedge's apex and running anticlockwise (matches wedge_pts)."""
    k = n // 4
    ang = np.concatenate([np.linspace(a_mid - np.pi, a_mid - np.pi / 2, k, endpoint=False),
                          np.linspace(a_mid - np.pi / 2, a_mid + np.pi / 2, n - 2 * k, endpoint=False),
                          np.linspace(a_mid + np.pi / 2, a_mid + np.pi, k, endpoint=False)])
    return np.asarray(c) + r * np.stack([np.cos(ang), np.sin(ang)], -1)


def wedge_pts(c, R, a0, a1, n=64):
    """Apex, out to the rim at a0, round the arc to a1, back to the apex."""
    k = n // 4
    arc = np.linspace(a0, a1, n - 2 * k, endpoint=False)
    return np.concatenate([c + np.linspace(0, R, k, endpoint=False)[:, None] * unit(a0),
                           c + R * np.stack([np.cos(arc), np.sin(arc)], -1),
                           c + np.linspace(R, 0, k, endpoint=False)[:, None] * unit(a1)])


def flow(t, src, ds, centre, t0, fly=.55, morph=.4, stagger=.03):
    """Discs fly from src [(centre, radius)] to the tray, gather, then flow into one disc of the same total area:
    each disc becomes its own wedge. Returns the shapes, how far the flow has gone (0..1) and when it ends."""
    n = len(ds)
    R, edges = wedges(ds)
    t_m = t0 + stagger * (n - 1) + fly
    m = smooth(float(np.clip((t - t_m) / morph, 0, 1)))
    shapes = []
    for i in range(n):
        if t < t0 + stagger * i:
            continue                                     # still on the tree (the cut's own disc shows it)
        u = smooth(float(np.clip((t - t0 - stagger * i) / fly, 0, 1)))
        mid = (edges[i] + edges[i + 1]) / 2
        r1 = ds[i] / 2
        c = src[i][0] + (centre + .6 * (R - r1) * unit(mid) - src[i][0]) * u
        p = disc_pts(c, src[i][1] + (r1 - src[i][1]) * u, mid)
        if m > 0:
            p = p + (wedge_pts(centre, R, edges[i], edges[i + 1]) - p) * m
        shapes.append(p)
    return shapes, m, t_m + morph


def pie(ds, centre):
    R, edges = wedges(ds)
    return [wedge_pts(centre, R, edges[i], edges[i + 1]) for i in range(len(ds))]


# ---------------------------------------------------------------- timeline of looks
class Timeline:
    """Named values that hold, then ramp between times."""

    def __init__(self):
        self.init, self.ramps = {}, {}

    def set(self, name, value):
        self.init[name] = value; self.ramps[name] = []

    def ramp(self, name, t0, t1, value=1, rate=smooth):
        assert t1 > t0 and (not self.ramps[name] or self.ramps[name][-1][1] <= t0 + 1e-9), (name, t0)
        self.ramps[name].append((t0, t1, value, rate))

    def __call__(self, name, t):
        v = self.init[name]
        for t0, t1, v1, rate in self.ramps[name]:
            if t < t0:
                break
            if t >= t1:
                v = v1; continue
            return v + (v1 - v) * rate((t - t0) / (t1 - t0))
        return v


LOW, MID, HIGH = M.CUTS['low'], M.CUTS['mid'], M.CUTS['high']
REWIND = (WORD['and 2'] - .02, WORD['trunk 2'] + .28)            # the branches flow back into the trunk
GROW = (S(3) - .05, E(3))                                      # seven levels, one after another
SWEEP_END = REWIND[0] - .15
# the cut cycles of "cut across it at any height": (height, discs fly from, "=" shows until)
CYCLES = [(LOW, S(5) + .15, WORD['gather'] - .12), (MID, WORD['gather'] + .2, WORD['and 5'] - .35),
          (HIGH, WORD['and 5'] + .12, S(6) - .15)]
CYCLE_FLY, CYCLE_MORPH = .45, .35
HOOK_FLY = (-1.08, 1.28)                                       # wrapped time: the last cut's discs cross the seam
UNIT_FLY = WORD['branches 7'] - .15
MERGE_T0 = WORD['only'] + .1
DELTA_FLY = WORD['real'] + .25


def build_timeline():
    T = Timeline()
    for name in ('hook', 'cut', 'h', 'trunkdisc', 'trunklab', 'focus', 'fsq', 'fne', 'fdelta', 'slider', 'band',
                 'delta', 'ring', 'ones', 'bar', 'root2', 'ghost', 'not2', 'wind', 'arrows', 'tint',
                 'parch', 'ink'):
        T.set(name, {'hook': 1, 'cut': 1, 'h': HIGH, 'trunkdisc': 1, 'trunklab': 1, 'delta': 2.0}.get(name, 0))
    T.ramp('hook', S(3) - .45, S(3) - .1, 0)
    T.ramp('hook', END - .7, END - .05)
    # the hook: the high cut's discs flow into one disc (wrapped time, see hook_flow); the cut sweeps down and back
    # up; then the branches flow back into the trunk
    T.ramp('h', 1.6, WORD['follow'] + .45, LOW)
    T.ramp('h', WORD['cut 2'] - .05, SWEEP_END, HIGH)
    T.ramp('cut', REWIND[0] - .1, REWIND[0] + .2, 0)
    # one fork shares its disc
    T.ramp('focus', S(4) - .1, S(4) + .3)
    T.ramp('focus', E(4) - .05, S(5) - .1, 0)
    # cuts at three heights
    T.ramp('h', S(5) - .5, S(5) - .45, LOW)
    T.ramp('cut', S(5) - .05, S(5) + .2)
    T.ramp('h', WORD['gather'] - .15, WORD['gather'] + .15, MID)
    T.ramp('h', WORD['and 5'] - .3, WORD['and 5'], HIGH)
    # areas, not widths; two equal branches: sqrt 2, not 2
    T.ramp('h', S(6) - .1, S(6) + .4, LOW)
    T.ramp('fsq', WORD['areas'] - .15, WORD['areas'] + .25)
    T.ramp('fne', WORD['not 6'] - .1, WORD['not 6'] + .25)
    T.ramp('ones', UNIT_FLY + .5, UNIT_FLY + .75)
    T.ramp('ones', MERGE_T0 - .05, MERGE_T0 + .15, 0)
    T.ramp('cut', MERGE_T0 - .1, MERGE_T0 + .2, 0)                # the cut has done its job; clear the labels' way
    T.ramp('bar', WORD['one 7'] - .2, WORD['one 7'] + .1)
    T.ramp('root2', WORD['four'] - .15, WORD['four'] + .2)
    T.ramp('trunklab', WORD['not 7'] - .2, WORD['not 7'] + .05, 0)
    T.ramp('ghost', WORD['not 7'] - .1, WORD['not 7'] + .3)
    T.ramp('not2', WORD['not 7'] - .05, WORD['not 7'] + .25)
    for name in ('bar', 'root2', 'ghost', 'not2', 'fne'):
        T.ramp(name, E(7) + .1, E(7) + .45, 0)
    T.ramp('trunklab', E(7) + .45, E(7) + .75)                    # back once the "not 2" circle has gone
    # real trees: Delta from 1.8 to 2.3
    T.ramp('h', E(7) - .05, E(7) + .4, HIGH)
    T.ramp('cut', E(7) + .05, E(7) + .35)
    T.ramp('fsq', S(8) - .05, S(8) + .3, 0)
    T.ramp('fdelta', S(8) + .3, S(8) + .65)                       # after d^2 has faded (no cross-fade)
    T.ramp('slider', WORD['real'] + .4, WORD['real'] + .8)
    T.ramp('band', WORD['measured'] - .1, WORD['measured'] + .3)
    T.ramp('ring', WORD['measured'] - .1, WORD['measured'] + .3)
    T.ramp('delta', WORD['land'] - .05, WORD['land'] + .55, 1.8)
    T.ramp('delta', WORD['either'], WORD['either'] + .85, 2.3)
    T.ramp('delta', WORD['but'] - .1, WORD['but'] + .5, 2.0)
    for name in ('slider', 'band', 'ring', 'fdelta', 'cut'):
        T.ramp(name, E(9) + .05, E(9) + .45, 0)
    T.ramp('trunkdisc', E(9) + .05, E(9) + .45, 0)
    # the wind: one explanation (2011); built this way, equally strong everywhere
    T.ramp('arrows', WORD['one 10'] + .1, WORD['one 10'] + .6)
    T.ramp('wind', WORD['one 10'] + .1, WORD['one 10'] + .9, .4)
    T.ramp('fsq', WORD['built'] - .15, WORD['built'] + .2)
    T.ramp('fsq', WORD['tree 10'] - .1, WORD['tree 10'] + .3, 0)
    T.ramp('wind', WORD['tree 10'] - .2, WORD['equally'] + .4, 1)
    T.ramp('tint', WORD['equally'] - .1, WORD['equally'] + .6)
    T.ramp('wind', E(10) - .2, E(10) + .45, 0)
    T.ramp('arrows', E(10) - .2, E(10) + .3, 0)
    T.ramp('tint', E(10) - .1, E(10) + .45, 0)
    # Leonardo's notebook: the tree as a sepia sketch, his cut in ink; back to the yellow cut
    T.ramp('parch', S(11) - .2, S(11) + .35)
    T.ramp('ink', WORD['about 11'] - .1, WORD['about 11'] + .4)
    T.ramp('h', S(11), S(11) + .01, MID)
    T.ramp('parch', WORD['ago'] + .05, S(12) - .15, 0)
    T.ramp('ink', WORD['ago'] + .05, S(12) - .3, 0)
    T.ramp('cut', WORD['ago'] + .15, S(12) - .15)
    T.ramp('trunkdisc', WORD['ago'] + .25, S(12) - .05)
    # cut anywhere: the cut climbs to the high cut; it all adds up: its discs fly into the first frame
    T.ramp('h', WORD['cut 12'], WORD['cut 12'] + .75, HIGH)
    return T


TL = build_timeline()


def grown(t):
    """How many levels of branches are grown (7 = the whole tree; the trunk is always there)."""
    if t < REWIND[0] or t >= GROW[1]:
        return float(M.SPLITS)
    if t < REWIND[1]:
        return M.SPLITS * (1 - smooth((t - REWIND[0]) / (REWIND[1] - REWIND[0])))
    if t < GROW[0]:
        return 0.0
    return M.SPLITS * (t - GROW[0]) / (GROW[1] - GROW[0])


def gust(t):
    """The wind's push on the tree (0 calm .. 1 full gust)."""
    w = TL('wind', t)
    return w * (.62 + .38 * np.sin(2 * np.pi * (t - 34) / 1.45)) if w > 1e-4 else 0.0


def hook_tau(t):
    """Wrapped time around the loop seam: the end's last seconds lead into the first frame."""
    return t - END if t > END - 1.5 else t


# ---------------------------------------------------------------- captions and text
CAPTIONS = [
    (0.0, None),
    (S(3), 'Branches split…'),
    (WORD['the 4'], '…and share'),
    (S(5), 'Cut anywhere'),
    (WORD['and 5'] - .05, 'Circles = the trunk'),
    (S(6), 'Areas add, not widths'),
    (S(7), 'Two equal branches'),
    (WORD['about'] - .05, '1.41×, not 2×'),
    (S(8), 'Real trees: roughly'),
    (S(9), 'Close to the rule'),
    (S(10), 'One explanation (2011)'),
    (WORD['tree 10'] - .05, 'Equally strong'),
    (WORD['so 10'] - .05, 'No weak spot'),
    (S(11), 'Spotted ~500 years ago'),
    (S(12), 'Cut anywhere'),
    (S(13), 'It all adds up'),
    (END - .75, None),
]
assert all(b[0] - a[0] >= .7 for a, b in zip(CAPTIONS[1:], CAPTIONS[2:])), 'caption chunks too short to read'


def _text_on_baseline(s, size=44, color=WHITE):
    """Arial bold words with their baseline at y = 0 (a leading 'x' marks it, then is dropped)."""
    t = Text('x' + s, font='Arial', weight=BOLD, font_size=size, color=color)
    t.shift(DOWN * t.submobjects[0].get_bottom()[1])
    return VGroup(*t.submobjects[1:])


def caption_mob(spec):
    """Bold Arial words on a dark panel, one line (two lines would reach the trunk)."""
    body = _text_on_baseline(spec)
    if body.width > 6.31:                                    # a long chunk drops to 42, the guide's smallest size
        body = _text_on_baseline(spec, 42)
    body.shift(-RIGHT * body.get_center()[0])
    assert body.width <= 6.31 and len(spec) <= 22, (spec, body.width)
    top, bottom = _caption_reach()
    assert top >= body.get_top()[1] - 1e-6 and bottom <= body.get_bottom()[1] + 1e-6, spec
    panel = RoundedRectangle(width=body.width + .44, height=top - bottom + .32, corner_radius=.16)
    panel.set_fill(PANEL, opacity=.92).set_stroke(width=0)
    panel.move_to([body.get_center()[0], (top + bottom) / 2, 0])
    return VGroup(panel, body)


@functools.lru_cache(None)
def _caption_reach():
    """How far caption letters reach above and below the baseline."""
    return _text_on_baseline("HOSdkl'?…×(~").get_top()[1], _text_on_baseline('gjpqyQ,…()').get_bottom()[1]


def hook_mob():
    """The brief's "Da Vinci's secret tree rule" is too wide for one line at 54: two lines, centred."""
    a = Text("Da Vinci's secret", font='Arial', weight=BOLD, font_size=54, color=WHITE)
    b = Text('tree rule', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    a.move_to([SAFE_CX, SAFE[3] - .08 - a.height / 2, 0])
    b.move_to([SAFE_CX, a.get_bottom()[1] - .14 - b.height / 2, 0])
    return VGroup(a, b)


def to_box(m):
    return np.array([m.get_corner(DL)[:2], m.get_corner(UR)[:2]])


def inside(box, area, label_):
    (x0, y0), (x1, y1) = box
    ok = x0 >= area[0] - 1e-6 and y0 >= area[1] - 1e-6 and x1 <= area[2] + 1e-6 and y1 <= area[3] + 1e-6
    assert ok, (label_, np.round(box, 3).tolist())


def disjoint(a, b, gap=0.0):
    (ax0, ay0), (ax1, ay1) = a; (bx0, by0), (bx1, by1) = b
    return ax1 + gap <= bx0 or bx1 + gap <= ax0 or ay1 + gap <= by0 or by1 + gap <= ay0


def circle_box(c, r):
    return np.array([np.asarray(c) - r, np.asarray(c) + r])


def vpath(pts, closed=False):
    pts = np.asarray(pts)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    return VMobject().set_points_as_corners(np.c_[pts, np.zeros(len(pts))])


def live(func):
    group = Group(*func().submobjects)
    group.add_updater(lambda g: setattr(g, 'submobjects', list(func().submobjects)))
    return group


# ---------------------------------------------------------------- drawing the tree as one shape
_CIRCLE = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 9)])
_H = 4 / 3 * np.tan(np.pi / 16)


def _line_curves(pts):
    """Closed polygon as straight cubic curves (4 points per curve)."""
    p = np.asarray(pts); q = np.roll(p, -1, 0)
    return np.stack([p, p + (q - p) / 3, p + 2 * (q - p) / 3, q], 1).reshape(-1, 2)


def _circle_curves(c, r):
    """Anticlockwise circle as 8 cubic arcs."""
    a, b = _CIRCLE[:-1], _CIRCLE[1:]
    ta, tb = np.stack([-a[:, 1], a[:, 0]], -1), np.stack([-b[:, 1], b[:, 0]], -1)
    return (c + r * np.stack([a, a + _H * ta, b - _H * tb, b], 1)).reshape(-1, 2)


def tree_shape(idx, s, e, w):
    """Branches idx as one filled shape: each a band of width w from s to e plus a round cap at e, all anticlockwise,
    so overlapping pieces fill once."""
    curves = []
    for i in idx:
        a, b = s[i], e[i]
        v = b - a
        L = np.hypot(*v)
        if L < 1e-4:
            continue
        n = np.array([-v[1], v[0]]) / L * w[i] / 2
        curves.append(_line_curves([a - n, b - n, b + n, a + n]))
        curves.append(_circle_curves(b, w[i] / 2))
    vm = VMobject()
    if curves:
        pts = np.concatenate(curves)
        vm.points = np.c_[pts, np.zeros(len(pts))]
    return vm


# ---------------------------------------------------------------- the reel
class TreeRule(Scene):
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
        self.trunk_lab = Text('trunk', font='Arial', weight=BOLD, font_size=42, color=WHITE)
        self.trunk_lab.move_to([TRUNK_C[0], TRAY_Y - R_T - .14 - self.trunk_lab.height / 2, 0])
        self.eq = MathTex(r'\boldsymbol{=}', font_size=60, color=GREEN).move_to([*EQ_C, 0])
        self.f_sq = MathTex(r'\boldsymbol{d^2 = d_1^2 + d_2^2}', font_size=70, color=WHITE)
        self.f_ne = MathTex(r'\boldsymbol{d \neq d_1 + d_2}', font_size=70, color=GREY)
        self.f_delta = MathTex(r'\boldsymbol{d^{\Delta} = d_1^{\Delta} + d_2^{\Delta}}', font_size=70, color=WHITE)
        self.f_sq.move_to([SAFE_CX, 5.0, 0])
        self.f_delta.move_to([SAFE_CX, 5.0, 0])
        self.f_ne.move_to([SAFE_CX, 4.15, 0])
        self.one_lab = [MathTex(r'\mathbf{1}', font_size=58, color=WHITE).move_to([c[0], TRAY_Y + U / 2 + .32, 0])
                        for c in UNIT_C]
        self.root2 = MathTex(r'\boldsymbol{\sqrt{2}\approx 1.41}', font_size=44, color=WHITE).move_to([1.86, -.62, 0])
        self.not2 = Tex(r'\textbf{not} $\boldsymbol{2}$', font_size=50, color=WHITE)
        self.not2.move_to([2.25, TRAY_Y, 0])
        self.slider_parts = {
            'delta': MathTex(r'\boldsymbol{\Delta}', font_size=62, color=WHITE),
            '1.8': MathTex(r'\mathbf{1.8}', font_size=50, color=WHITE),
            '2': MathTex(r'\mathbf{2}', font_size=50, color=WHITE),
            '2.3': MathTex(r'\mathbf{2.3}', font_size=50, color=WHITE),
            'measured': Text('measured', font='Arial', weight=BOLD, font_size=42, color=WHITE)}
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
        self.items, self.tray_regions = [], []
        self.delta, self.wind = round(self.v('delta'), 4), round(gust(self.t), 4)
        self.s, self.e, self.d = pose(self.delta, self.wind)
        return Group(self.tree_layer(), self.cut_layer(), self.tray_layer(), self.math_layer(), self.text_layer())

    def tree_layer(self):
        g = VGroup()
        pa = self.v('parch')
        if pa > 1e-3:
            panel = RoundedRectangle(width=6.6, height=6.95, corner_radius=.2).set_stroke(width=0)
            panel.set_fill(PARCH, .96 * pa).move_to([-.375, .35, 0])
            g.add(panel); self.items.append(('parchment', to_box(panel)))
        f = np.clip(grown(self.t) - (LEVEL - 1), 0, 1)
        f[0] = 1.0
        idx = np.nonzero(f > 1e-3)[0]
        e = self.s + (self.e - self.s) * f[:, None]
        w = np.maximum(self.d, MINW)
        self.tree_pts = self.sample_tree(idx, e, w)
        col = interpolate_color(BROWN, ORANGE, .8 * self.v('tint'))
        col = interpolate_color(col, SEPIA, pa)
        fo = self.v('focus')
        if fo > 1e-3:
            near = {SHARE_P, *SHARE_KIDS}
            rest = [i for i in idx if i not in near]
            g.add(tree_shape(rest, self.s, e, w).set_fill(col, 1 - .72 * fo).set_stroke(width=0),
                  tree_shape([i for i in idx if i in near], self.s, e, w).set_fill(col, 1).set_stroke(width=0))
        else:
            g.add(tree_shape(idx, self.s, e, w).set_fill(col, 1).set_stroke(width=0))
        return g.set_z_index(1)

    def sample_tree(self, idx, e, w):
        """Points along the drawn branches with their half widths (for the layout audit)."""
        u = np.linspace(0, 1, 7)
        p = self.s[idx, None, :] + (e[idx] - self.s[idx])[:, None, :] * u[None, :, None]
        r = np.repeat(w[idx] / 2, len(u))
        return p.reshape(-1, 2), r

    def disc(self, c, r, op=1.0, color=YELLOW, edge=2):
        return Circle(radius=r).move_to([*c, 0]).set_fill(color, op).set_stroke(BG, edge, op)

    def cut_layer(self):
        g = VGroup()
        c = self.v('cut')
        h = self.v('h')
        if c > 1e-3:
            g.add(DashedLine([SAFE[0] + .05, h, 0], [SAFE[2] - .05, h, 0], dash_length=.17, dashed_ratio=.55)
                  .set_stroke(YELLOW, 5, c))
            glow = 1.0
            if self.t > WORD['it 13'] - .05:                       # "it all adds up": the cut discs swell, then fly
                glow = 1 + .22 * there_and_back(float(np.clip((self.t - WORD['it 13'] + .05) / .7, 0, 1)))
            for _, p, d in cut_discs(h, self.delta, self.wind):
                g.add(self.disc(p, d / 2 * glow, c))
        ink = self.v('ink')
        if ink > 1e-3:                                             # Leonardo's cut, in ink
            g.add(DashedLine([-3.45, MID, 0], [2.7, MID, 0], dash_length=.17, dashed_ratio=.55).set_stroke(SEPIA, 4, ink))
            for _, p, d in cut_discs(MID):
                g.add(Circle(radius=d / 2 + .02).move_to([*p, 0]).set_stroke(SEPIA, 4, ink))
        # one fork shares its disc: the limb's disc below the fork, the two new branches' discs above it
        fo = self.v('focus')
        if fo > 1e-3:
            F = self.e[SHARE_P]
            on_p = max(0.0, min(1.0, (self.t - WORD['every'] - .3) / .2)) * fo
            on_k = max(0.0, min(1.0, (self.t - WORD['share'] + .3) / .2)) * fo
            if on_p > 1e-3:
                g.add(self.disc(self.share_src()[0], self.d[SHARE_P] / 2, on_p))
            if on_k > 1e-3:
                for k in SHARE_KIDS:
                    v = self.e[k] - F
                    g.add(self.disc(F + .32 * v / np.hypot(*v), self.d[k] / 2, on_k))
        return g.set_z_index(5)

    def share_src(self):
        F = self.e[SHARE_P]
        v = F - self.s[SHARE_P]
        return F - .32 * v / np.hypot(*v), self.d[SHARE_P] / 2

    # ------------------------------------------------------------ the tray
    def tray_layer(self):
        g = VGroup()
        t = self.t
        td = self.v('trunkdisc')
        if td > 1e-3:
            g.add(self.disc(TRUNK_C, R_T, td, edge=0))
            self.tray_regions.append(('trunk disc', ('circle', TRUNK_C, R_T)))
            lab = self.v('trunklab') * td
            if lab > 1e-3:
                g.add(self.trunk_lab.copy().set_opacity(lab)); self.items.append(('tray text', to_box(self.trunk_lab)))
        shapes, sep, eq = self.tray_pie(t)
        for pts, op in shapes:
            g.add(vpath(pts, True).set_fill(YELLOW, op).set_stroke(BG, 3, op * sep))
        if eq > 1e-3:                                              # the match: a green "=" that pops in
            g.add(self.eq.copy().scale(1 + .45 * (1 - eq)).set_opacity(eq))
            self.items.append(('tray text', to_box(self.eq)))
        g.add(*self.diameter_beat())
        return g.set_z_index(15)

    def tray_pie(self, t):
        """The tray's moving discs and pie at time t: (shapes [(points, opacity)], separator opacity, "=")."""
        out, sep, eq = [], 1.0, 0.0
        tau = hook_tau(t)
        if tau < 1.6 or t > END - 1.5:                             # the hook: the high cut flows into one disc
            src = [(p, d / 2) for _, p, d in cut_discs(HIGH)]
            shapes, m, t_end = flow(tau, src, [K * d for _, _, d in cut_discs(HIGH)], SLOT, HOOK_FLY[0],
                                    fly=HOOK_FLY[1])
            out = [(p, 1.0) for p in shapes]
            eq = float(np.clip((tau - t_end - .02) / .25, 0, 1))
            if m >= 1:
                self.tray_regions.append(('pie', ('circle', SLOT, R_T)))
        elif tau < REWIND[0] + .65:                                # the sweep, live; then into the trunk's disc
            ds = [K * d for _, _, d in cut_discs(self.v('h'))]
            u = smooth(float(np.clip((t - REWIND[0]) / .5, 0, 1)))
            fade = 1 - float(np.clip((t - REWIND[0] - .5) / .15, 0, 1))
            out = [(p, fade) for p in pie(ds, SLOT + (TRUNK_C - SLOT) * u)]
            sep = 1 - u
            eq = 1 - float(np.clip((t - REWIND[0] + .1) / .2, 0, 1))
            if u < 1e-6:
                self.tray_regions.append(('pie', ('circle', SLOT, R_T)))
        elif WORD['every'] + .3 <= t < S(5) - .1:                  # one fork shares its disc
            out = self.share_shapes(t)
        elif CYCLES[0][1] - .1 <= t < CYCLES[-1][2] + .3:          # cuts at three heights
            for h, t0, t_out in CYCLES:
                if t0 - .1 <= t < t_out + .3:
                    cd = cut_discs(h)
                    shapes, m, t_end = flow(t, [(p, d / 2) for _, p, d in cd], [K * d for _, _, d in cd], SLOT, t0,
                                            fly=CYCLE_FLY, morph=CYCLE_MORPH)
                    op = 1 - float(np.clip((t - t_out) / .25, 0, 1))
                    out = [(p, op) for p in shapes]
                    eq = float(np.clip((t - t_end - .02) / .25, 0, 1)) * op
                    if m >= 1:
                        self.tray_regions.append(('pie', ('circle', SLOT, R_T)))
        elif UNIT_FLY - .1 <= t < E(7) + .5:                       # two equal branches -> sqrt 2
            out, sep = self.unit_shapes(t)
        elif DELTA_FLY - .1 <= t < E(9) + .5:                      # real trees: the high cut for Delta
            cd = cut_discs(HIGH)
            shapes, m, t_end = flow(t, [(p, d / 2) for _, p, d in cd], [K * d for _, _, d in cd], SLOT, DELTA_FLY,
                                    fly=.45, morph=.35)
            fade = 1 - float(np.clip((t - E(9) - .05) / .4, 0, 1))
            if m >= 1:
                ds = [K * d for _, _, d in cut_discs(HIGH, self.delta)]
                shapes = pie(ds, SLOT)
                self.tray_regions.append(('pie', ('circle', SLOT, wedges(ds)[0])))
            out = [(p, fade) for p in shapes]
            near = float(np.clip(1 - abs(self.delta - 2) / .04, 0, 1))     # "=" only while Delta is 2
            eq = float(np.clip((t - t_end - .02) / .25, 0, 1)) * fade * near
        return out, sep, eq

    def share_shapes(self, t):
        """The limb's disc flies to the tray, splits into two wedges (42% and 58% of its area), and each wedge rounds
        into the disc of one new branch."""
        c0, r0 = self.share_src()
        ds = [K * self.d[k] for k in SHARE_KIDS]
        R, edges = wedges(ds)
        t_fly, t_share = WORD['every'] + .45, WORD['the 4'] - .05
        t_split = max(WORD['splits'] - .1, t_fly + .55)
        fade = 1 - float(np.clip((t - E(4) + .05) / .35, 0, 1))
        u = smooth(float(np.clip((t - t_fly) / .5, 0, 1)))
        if t < t_split:                                            # one disc, flying in
            if t < t_fly:
                return []
            return [(disc_pts(c0 + (SLOT - c0) * u, r0 + (R - r0) * u, np.pi / 2), fade)]
        split = smooth(float(np.clip((t - t_split) / .35, 0, 1)))
        m = smooth(float(np.clip((t - t_share) / .7, 0, 1)))
        out = []
        for i in range(2):
            mid = (edges[i] + edges[i + 1]) / 2
            w = wedge_pts(SLOT + .09 * split * unit(mid), R, edges[i], edges[i + 1])
            out.append((w + (disc_pts(CHILD_C[i], ds[i] / 2, mid) - w) * m, fade))
        if m >= 1:
            for i in range(2):
                self.tray_regions.append(('share', ('circle', CHILD_C[i], ds[i] / 2)))
        return out

    def unit_shapes(self, t):
        """Two equal branches: their discs fly to the tray (1 unit across each) and flow into one disc, exactly the
        trunk's (sqrt 2 units across)."""
        cd = cut_discs(LOW)
        assert len(cd) == 2 and abs(cd[0][2] - cd[1][2]) < 1e-15
        fade = 1 - float(np.clip((t - E(7) - .1) / .35, 0, 1))
        if t < MERGE_T0:
            u = smooth(float(np.clip((t - UNIT_FLY) / .55, 0, 1)))
            out = [(disc_pts(p + (c - p) * u, d / 2 + (U / 2 - d / 2) * u, 0), 1.0)
                   for (_, p, d), c in zip(cd, UNIT_C)]
            if u >= 1:
                for c in UNIT_C:
                    self.tray_regions.append(('unit', ('circle', c, U / 2)))
            return out, 1.0
        shapes, m, t_end = flow(t, [(c, U / 2) for c in UNIT_C], [U, U], TRUNK_C, MERGE_T0, fly=.5, morph=.35)
        sep = 1 - float(np.clip((t - t_end) / .3, 0, 1))
        return [(p, fade) for p in shapes], sep

    def diameter_beat(self):
        g = VGroup()
        ones = self.v('ones')
        if ones > 1e-3:                                            # 1 unit across each
            for c, lab in zip(UNIT_C, self.one_lab):
                g.add(Line([c[0] - U / 2, TRAY_Y, 0], [c[0] + U / 2, TRAY_Y, 0]).set_stroke(BG, 6, ones))
                g.add(lab.copy().set_opacity(ones)); self.items.append(('tray text', to_box(lab)))
        bar = self.v('bar')
        if bar > 1e-3:                                             # sqrt 2 units across
            a, b = TRUNK_C - [R_T * bar, 0], TRUNK_C + [R_T * bar, 0]
            g.add(Line([*a, 0], [*b, 0]).set_stroke(BG, 6))
        r2 = self.v('root2')
        if r2 > 1e-3:
            g.add(self.root2.copy().set_opacity(r2)); self.items.append(('tray text', to_box(self.root2)))
        gh = self.v('ghost')
        if gh > 1e-3:                                              # 2 units across: not 2
            r = R_T + (U - R_T) * gh
            g.add(DashedVMobject(Circle(radius=r).move_to([*TRUNK_C, 0]), num_dashes=34).set_stroke(WHITE, 5, min(1, gh * 2)))
            self.tray_regions.append(('ghost', ('circle', TRUNK_C, r)))
        n2 = self.v('not2')
        if n2 > 1e-3:
            g.add(self.not2.copy().set_opacity(n2)); self.items.append(('tray text', to_box(self.not2)))
        return g

    # ------------------------------------------------------------ formulas, the slider, the wind
    def math_layer(self):
        g = VGroup()
        for name, m in (('fsq', self.f_sq), ('fne', self.f_ne), ('fdelta', self.f_delta)):
            op = self.v(name)
            if op > 1e-3:
                g.add(m.copy().set_opacity(op)); self.items.append(('formula', to_box(m)))
        g.add(self.slider())
        g.add(self.arrows())
        ring = self.v('ring')
        if ring > 1e-3 and DELTA_FLY < self.t < E(9) + .5:        # the trunk's size, around the pie
            g.add(Circle(radius=R_T).move_to([*SLOT, 0]).set_stroke(WHITE, 3, .85 * ring))
        return g.set_z_index(25)

    SL_X, SL_Y, SL_V = (-3.0, -1.0), -2.05, (1.75, 2.35)

    def sl_x(self, v):
        (x0, x1), (v0, v1) = self.SL_X, self.SL_V
        return x0 + (v - v0) / (v1 - v0) * (x1 - x0)

    def slider(self):
        g = VGroup()
        op = self.v('slider')
        if op < 1e-3:
            return g
        x0, x1 = self.SL_X
        y = self.SL_Y
        p = self.slider_parts
        lab = p['delta'].copy().next_to([x0, y, 0], LEFT, buff=.14).set_opacity(op)
        g.add(Line([x0, y, 0], [x1, y, 0]).set_stroke(WHITE, 6, op), lab)
        self.items.append(('slider', to_box(lab)))
        b = self.v('band')
        if b > 1e-3:                                               # the measured range, 1.8 to 2.3
            lo, hi = self.sl_x(1.8), self.sl_x(2.3)
            band = Rectangle(width=hi - lo, height=.34).move_to([(lo + hi) / 2, y, 0])
            band.set_fill(WHITE, .32 * b).set_stroke(width=0)
            words = p['measured'].copy().next_to([(lo + hi) / 2, y + .2, 0], UP, buff=.14).set_opacity(b)
            g.add(band, words); self.items.append(('slider', to_box(words)))
        for v in (1.8, 2, 2.3):
            x = self.sl_x(v)
            g.add(Line([x, y - .18, 0], [x, y + .18, 0]).set_stroke(WHITE, 6, op))
            m = p[f'{v:g}'].copy().next_to([x, y - .2, 0], DOWN, buff=.12).set_opacity(op)
            g.add(m); self.items.append(('slider', to_box(m)))
        g.add(Dot([self.sl_x(self.delta), y, 0], radius=.15, color=WHITE).set_opacity(op).set_stroke(BG, 4, op))
        self.items.append(('slider', np.array([[x0 - .05, y - .2], [x1 + .05, y + .2]])))
        return g

    def arrows(self):
        g = VGroup()
        op = self.v('arrows')
        if op < 1e-3:
            return g
        span = SAFE[2] - SAFE[0] - .3
        for k, y in enumerate((-.35, .55, 1.45, 2.35, 3.2)):
            x = SAFE[0] + .1 + ((self.t - 34) * 2.6 + k * 1.37 * span / 5) % span
            L = 1.0 + .45 * gust(self.t)
            edge = min(1.0, (x - SAFE[0]) / .6, (SAFE[2] - .05 - x - L) / .6)
            if edge <= 0:
                continue
            g.add(Arrow([x, y, 0], [x + L, y, 0], buff=0, stroke_width=11, max_tip_length_to_length_ratio=.4,
                        tip_length=.32).set_color(BLUE).set_opacity(op * edge))
        return g

    def text_layer(self):
        g = VGroup()
        h = self.v('hook')
        if h > 1e-3:
            hk = self.hook_base.copy().set_opacity(h)
            self.items.append(('hook', to_box(hk)))
            g.add(hk)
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
        pts, r = self.tree_pts
        inside(np.array([(pts - r[:, None]).min(0), (pts + r[:, None]).max(0)]), SAFE, 'tree')
        boxes = {}
        for name, box in self.items:
            inside(box, SAFE, name)
            if name == 'parchment':
                continue
            boxes.setdefault(name, []).append(box)
            (x0, y0), (x1, y1) = box                                  # words and maths stay off the branches
            hit = (pts[:, 0] > x0 - r - .04) & (pts[:, 0] < x1 + r + .04) & (pts[:, 1] > y0 - r - .04) & \
                  (pts[:, 1] < y1 + r + .04)
            assert not hit.any(), (name, t)
        for name, (_, c, rad) in self.tray_regions:
            inside(circle_box(c, rad), SAFE, name)
            assert (np.hypot(*(pts - c).T) > rad + r + .05).all(), (name, t)     # tray discs clear of the tree
            boxes.setdefault('tray', []).append(circle_box(c, rad))
        apart = ('hook', 'caption', 'formula', 'slider', 'tray')
        for i, a in enumerate(apart):
            for b in apart[i + 1:]:
                for ba in boxes.get(a, []):
                    for bb in boxes.get(b, []):
                        assert disjoint(ba, bb, .05), (a, b, t)
        for ba in boxes.get('tray text', []):                         # tray words clear of the tray's discs
            for bb in boxes.get('tray', []):
                assert disjoint(ba, bb, .03), ('tray text', t)
        texts = [(n, b) for n, b in self.items if n != 'parchment']
        for i, (a, ba) in enumerate(texts):                           # no two text items overlap
            for b, bb in texts[i + 1:]:
                if not a == b == 'slider':                            # (the slider's own parts sit together)
                    assert disjoint(ba, bb, .03), (a, b, t)
        self.states.append({'t': round(t, 4), 'levels': round(grown(t), 3), 'delta': self.delta, 'wind': self.wind,
                            'cut': round(self.v('h'), 3) if self.v('cut') > 1e-3 else None,
                            'caption': self.shown_caption})

    def save_checks(self):
        out = ROOT / 'media/qa/reel_96' / f'render_{config.pixel_height}p{config.frame_rate:g}'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scene_checks.json').write_text(json.dumps({
            'duration': END, 'frames_audited': len(self.states), 'model': MODEL, 'captions': CAPTIONS,
            'states': self.states}, indent=1, default=str), encoding='utf-8')


class TreeStill(TreeRule):
    """Style frame at time AT (one frame, same code path as the reel)."""
    AT = 0.0

    def construct(self):
        self.setup_reel(self.AT)


def _still(name, t):
    return type(name, (TreeStill,), {'AT': t})


StillHook = _still('StillHook', 0.0)
StillEqual = _still('StillEqual', 1.0)
StillSweep = _still('StillSweep', 2.6)
StillRewind = _still('StillRewind', REWIND[0] + .6)
StillBare = _still('StillBare', REWIND[1] + .2)
StillGrow = _still('StillGrow', GROW[0] + 1.0)
StillShare1 = _still('StillShare1', WORD['splits'] + .3)
StillShare2 = _still('StillShare2', WORD['share'] + .2)
StillLow = _still('StillLow', WORD['gather'] - .3)
StillMidFly = _still('StillMidFly', WORD['gather'] + .6)
StillHigh = _still('StillHigh', WORD['trunk 5'] + .1)
StillWidths = _still('StillWidths', E(6))
StillUnits = _still('StillUnits', WORD['only'])
StillRoot2 = _still('StillRoot2', WORD['thick'])
StillNot2 = _still('StillNot2', WORD['not 7'] + .5)
StillDelta18 = _still('StillDelta18', WORD['either'] - .05)
StillDelta23 = _still('StillDelta23', WORD['but'] - .2)
StillWhy = _still('StillWhy', WORD['built'] + .2)
StillWind = _still('StillWind', WORD['wind'])
StillLeonardo = _still('StillLeonardo', WORD['ago'])
StillCutAgain = _still('StillCutAgain', WORD['adds'])
StillEnd = _still('StillEnd', END - 1 / 30)

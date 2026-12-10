"""Reel 80: the dragon curve (fold a strip in half ten times, open every crease to 90 degrees).

One integer-grid polyline grown only by the unfold rule in scenes/reel_80_model.py: the copy
of the whole shape swings a quarter turn about the end point. Its state at any moment is one
number, the progress P: generation floor(P) with the next copy turned frac(P) * 90 degrees, so
every swing (and every fold back) on screen is the construction itself. A real moving camera
(MovingCameraScene) follows the curve; its framing is planned from the curve's true extent at
every moment. Times come from the measured narration cues in narration/reel_80_narration.json.
Everything is redrawn each frame from one clock, and an audit checks the layout every frame.
"""
import json
import math
import re
from pathlib import Path
import numpy as np
from manim import *
from manim.utils.family import extract_mobject_family_members
from latex_support import configure_project_latex
from scenes import reel_80_model as M

configure_project_latex()
config.frame_width, config.frame_height = 9, 16
config.background_color = '#090B12'
BG, WHITE, GREY, PANEL = map(ManimColor, ['#090B12', '#F7F8FC', '#A9B1C3', '#121722'])
BLUE, ORANGE, YELLOW, GREEN = map(ManimColor, ['#4DA3FF', '#FF8A3D', '#FFD84D', '#42D392'])
SAFE = (-3.75, -4.25, 3.0, 5.5)
SAFE_CX = (SAFE[0] + SAFE[2]) / 2
ROOT = Path(__file__).resolve().parents[1]
MODEL = M.verify()                                   # every construction fact, asserted at import

# ---------------------------------------------------------------- narration clock
NARR = json.loads((ROOT / 'narration/reel_80_narration.json').read_text(encoding='utf-8'))
SEGS = NARR['segments']
assert abs(NARR['track_duration'] * 15 - round(NARR['track_duration'] * 15)) < 1e-3
END = round(NARR['track_duration'] * 15) / 15             # whole frames at 15 and 30 fps (712 / 1,424)


def S(i):
    return SEGS[i - 1]['start']


def E(i):
    return SEGS[i - 1]['latest_end'] - .02


def at(i, words):
    """When the words start inside narration line i (by their position in the sentence)."""
    text = SEGS[i - 1]['text']
    return S(i) + (E(i) - S(i)) * text.index(words) / len(text)


def _sm(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- the progress P(t)
# (t0, t1, P0, P1, mode): 'step' eases every single fold on its own (you see each swing);
# 'smooth' eases the whole run (a quick rewind). P holds between ramps.
SEAM = (END - .6, END + .5)                          # the last swing runs across the loop point
LAND10 = at(9, 'one thousand') + .15
RAMPS = [
    (.9, E(1) + .05, 10, 0, 'step'),                                   # "folding ... in half ten times"
    (at(2, 'Open'), at(2, 'dragon') + .15, 0, 10, 'step'),             # "open every crease ... dragon"
    (S(3) + .05, E(3), 10, 0, 'smooth'),                               # "Here's the trick": rewind
    (at(4, 'opens'), at(4, 'simple') + .25, 0, 1, 'smooth'),           # one fold: a corner
    (at(5, 'swings'), E(5) - .05, 1, 2, 'smooth'),                     # a copy swings about its end
    (at(7, 'swing'), at(7, 'and attach') + .1, 2, 3, 'smooth'),        # copy, swing, attach
    (at(8, 'sixteen') - .5, at(8, 'sixteen'), 3, 4, 'smooth'),         # "sixteen"
    (at(8, 'sixteen'), at(8, 'thirty'), 4, 5, 'smooth'),               # "thirty-two"
    (at(8, 'thirty'), LAND10, 5, 10, 'step'),                          # ... 1,024
    (E(14) + 1.05, at(15, 'and a dragon') + .1, 10, 0, 'smooth'),      # "Just folding paper"
    (at(15, 'and a dragon') + .15, SEAM[0], 0, 9, 'step'),             # "and a dragon ..." back to the hook
]
SLOW = RAMPS[3:6]                                    # the three slow swings get a pivot trail
assert all(a[1] <= b[0] for a, b in zip(RAMPS, RAMPS[1:])) and RAMPS[0][0] >= SEAM[1] - END
assert RAMPS[-1][1] <= SEAM[0] + 1e-9


def progress(t):
    if t >= SEAM[0] or t < SEAM[1] - END:
        tt = t if t >= SEAM[0] else t + END
        return 9 + _sm((tt - SEAM[0]) / (SEAM[1] - SEAM[0]))
    p = 10.0
    for t0, t1, p0, p1, mode in RAMPS:
        if t < t0:
            return p
        if t >= t1:
            p = p1; continue
        x = (t - t0) / (t1 - t0)
        if mode == 'smooth':
            return p0 + (p1 - p0) * _sm(x)
        n = abs(p1 - p0); k = min(int(x * n), n - 1)
        return p0 + math.copysign(k + _sm(x * n - k), p1 - p0)
    return p


def landings():
    """(time, generation) whenever a swing lands on a new, larger generation during the build."""
    out = []
    for t0, t1, p0, p1, mode in RAMPS[3:9]:
        n = p1 - p0
        out += [(t0 + (t1 - t0) * (k + 1) / n, p0 + k + 1) for k in range(n)]
    return out


LANDINGS = landings()
assert abs(LANDINGS[-1][0] - LAND10) < 1e-9 and LANDINGS[-1][1] == 10


def shape(p):
    """World points of the curve at progress p: (points of generation g, its copy turned)."""
    g = min(int(math.floor(p + 1e-9)), 10)
    u = 0.0 if g == 10 else p - g
    pts = M.generation(g)
    if u <= 1e-9:
        return pts.astype(float), np.zeros((0, 2)), g, 0.0
    a, b = M.swung(pts, u * math.pi / 2)
    return a, b, g, u


def stroke_std(p):
    """Line width in standard Manim units (4 = 4.8 px on 1080 wide): bold early, 4 at ten folds."""
    return 9 - 5 * min(max((p - 3) / 7, 0), 1)


def corner_r(p):
    """Corner rounding in segments: 0.25 from six folds on, smaller while the figure is huge on screen."""
    return .25 * 2 ** ((min(p, 6) - 6) / 2)


# ---------------------------------------------------------------- camera planning
REGION = (SAFE[0], -2.75, SAFE[2], 4.1)              # where the curve lives: under the hook, above captions
REG_C = np.array([(REGION[0] + REGION[2]) / 2, (REGION[1] + REGION[3]) / 2])
FIT_MARGIN = .16
REG_W = REGION[2] - REGION[0] - 2 * FIT_MARGIN
REG_H = REGION[3] - REGION[1] - 2 * FIT_MARGIN
CAM_HZ = 60


def _circ_filter(a, half, fn):
    n = len(a)
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    return fn(a[idx], axis=1)


def plan_camera():
    """Auto framing at 60 Hz around the loop: the scale is a smoothed lower envelope of the scale
    that fits the curve's true box, so the curve always fits; the centre follows the box."""
    n = round(END * CAM_HZ)
    assert abs(n - END * CAM_HZ) < 1e-6
    need = np.zeros(n); cen = np.zeros((n, 2)); lo = np.zeros((n, 2)); hi = np.zeros((n, 2))
    for j in range(n):
        a, b, _, _ = shape(progress(j / CAM_HZ))
        pts = np.vstack([a, b])
        lo[j], hi[j] = pts.min(0), pts.max(0)
        w, h = np.maximum(hi[j] - lo[j], 1e-9)
        need[j] = min(REG_W / w, REG_H / h)
        cen[j] = (lo[j] + hi[j]) / 2
    H = round(.25 * CAM_HZ)
    env = _circ_filter(np.log(need), H, np.min)
    logs = _circ_filter(env, H // 2, np.mean)
    assert np.all(logs <= np.log(need) + 1e-9)
    c = np.stack([_circ_filter(cen[:, k], H, np.mean) for k in range(2)], 1)
    half = np.stack([REG_W / 2 / np.exp(logs), REG_H / 2 / np.exp(logs)], 1)
    c = np.clip(c, hi - half, lo + half)
    return logs, c


CAM_LOGS, CAM_C = plan_camera()


def auto_camera(t):
    x = (t % END) * CAM_HZ
    j0 = int(math.floor(x)) % len(CAM_LOGS); j1 = (j0 + 1) % len(CAM_LOGS); f = x - math.floor(x)
    return math.exp((1 - f) * CAM_LOGS[j0] + f * CAM_LOGS[j1]), (1 - f) * CAM_C[j0] + f * CAM_C[j1]


def pick_zoom_target():
    """The grid point whose close-up window holds the most touch points (ties: nearest the middle)."""
    g10 = M.generation(10)
    touches = np.array(M.touch_points(g10), float)
    mid = g10.mean(0)
    best = None
    for p in touches:
        near = ((np.abs(touches[:, 0] - p[0]) <= 2.5) & (np.abs(touches[:, 1] - p[1]) <= 3)).sum()
        key = (-near, float(np.linalg.norm(p - mid)))
        if best is None or key < best[0]:
            best = (key, p)
    return best[1], touches


ZOOM_TARGET, TOUCHES = pick_zoom_target()
ZOOM_S = 1.0                                         # screen units per segment in the close-up
ZOOM_Q = np.array([SAFE_CX, .7])
R_MAX = float(np.linalg.norm(M.generation(10), axis=1).max())
UNION_S = min(REG_W, REG_H) / (2 * R_MAX)            # four dragons at any turning angle fit
UNION_Q = REG_C


def blend_camera(sa, ca, qa, s2, c2, q2, w):
    """Zoom between two framings so the second one's anchor glides steadily to its place."""
    if w <= 1e-9:
        return sa, ca, qa
    s = math.exp((1 - w) * math.log(sa) + w * math.log(s2))
    if abs(s2 - sa) / sa < 1e-6:
        g = w
    else:
        g = (1 - sa / s) / (1 - sa / s2)
    return s, ca + (c2 - ca) * g, qa + (q2 - qa) * w


# ---------------------------------------------------------------- the rounded path
def fillet_points(pts, r):
    """Cubic Bezier control points of a polyline with every inner corner rounded: each corner is
    cut back by r along both edges and closed with a circular-arc cubic (any turning angle)."""
    n = len(pts) - 1
    d = np.diff(pts, axis=0)
    u = d / np.linalg.norm(d, axis=1)[:, None]
    seg = np.zeros((n, 4, 2))
    a = pts[:-1] + np.r_[[0.0], np.full(n - 1, r)][:, None] * u
    b = pts[1:] - np.r_[np.full(n - 1, r), [0.0]][:, None] * u
    seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3] = a, a + (b - a) / 3, a + 2 * (b - a) / 3, b
    if n == 1:
        return seg
    phi = np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        k = np.where(phi > 1e-6, 4 / 3 * np.tan(phi / 4) / np.tan(np.minimum(phi, math.pi - 1e-9) / 2), 2 / 3)
    v = pts[1:-1]
    ca, cb = v - r * u[:-1], v + r * u[1:]
    cor = np.stack([ca, ca + (k * r)[:, None] * u[:-1], cb - (k * r)[:, None] * u[1:], cb], 1)
    out = np.zeros((2 * n - 1, 4, 2))
    out[0::2] = seg; out[1::2] = cor
    return out


def chunks_of(bez, first, last, size):
    """Cubic pieces for segments first..last-1 grouped by `size` segments: each segment owns the
    corner before it. Yields (segment range, control points)."""
    for a in range(first, last, size):
        b = min(a + size, last)
        yield a, b, bez[max(2 * a - 1, 0):2 * b - 1]


def path_mob(ctrl):
    v = VMobject()
    p3 = np.zeros((len(ctrl) * 4, 3))
    p3[:, :2] = ctrl.reshape(-1, 2)
    v.set_points(p3)
    return v


GRAD = np.array([BLUE.to_rgb(), GREEN.to_rgb(), YELLOW.to_rgb()])


def grad_rgb(s):
    s = np.clip(s, 0, 1) * 2
    i = np.minimum(s.astype(int), 1)
    f = (s - i)[:, None]
    return GRAD[i] * (1 - f) + GRAD[i + 1] * f


# ---------------------------------------------------------------- captions and text
CAPTIONS = [
    (0.0, None),
    (S(3), "Here's the trick"),
    (S(4), 'One fold: a corner'),
    (S(5), 'Two folds:|swing a copy'),
    (S(6), 'Every new fold does|the same thing'),
    (at(7, 'copy'), 'Copy the whole shape'),
    (at(7, 'swing'), 'Swing a quarter turn|around its end'),
    (at(7, 'and attach'), 'And attach it'),
    (S(8), '$8$ segments'),
    (at(8, 'sixteen'), '$8$ segments, $16$'),
    (at(8, 'thirty'), '$8$ segments, $16$, $32$…'),
    (S(9), '$10$ folds make'),
    (at(9, 'one thousand'), '$1{,}024$ segments'),
    (S(10), "And here's the|strange part:"),
    (S(11), 'The line never|crosses itself'),
    (S(12), 'It only touches|at corners'),
    (S(13), 'And it fits with|copies of itself'),
    (S(14), 'Spin four dragons|around one point'),
    (at(14, 'and they lock'), 'They lock together'),
    (at(14, 'without'), 'No shared edges'),
    (S(15), 'Just folding paper'),
    (at(15, 'and a dragon'), 'A dragon that|never crosses itself'),
    (END - .75, None),
]
assert all(a[0] < b[0] for a, b in zip(CAPTIONS, CAPTIONS[1:]))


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
    panel = RoundedRectangle(width=body.width + .44, height=body.height + .32, corner_radius=.16)
    panel.set_fill(PANEL, opacity=.92).set_stroke(width=0)
    panel.move_to(body)
    return VGroup(panel, body)


def hook_mob():
    l1 = Text('Ten folds. Unfold.', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    l2 = Text('A dragon.', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    hook = VGroup(l1, l2).arrange(DOWN, buff=.14)
    assert hook.width <= SAFE[2] - SAFE[0] - .1, hook.width
    return hook


def counter_mob(g):
    n = f'{2 ** g:,}'.replace(',', '{,}')
    return MathTex(rf'2^{{{g}}} = {n}', font_size=64, color=WHITE)


# ---------------------------------------------------------------- timeline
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


HOOK_OUT = (E(2) + .12, E(2) + .42)
HOOK_IN = (END - .6, END - .15)


def build_timeline():
    T = Timeline()
    for name, v in [('hook', 1), ('gall', 1), ('gfront', 1.5), ('pivot', 0), ('ppulse', 0), ('copyhi', 0),
                    ('lift', 0), ('counter', 0), ('wz', 0), ('rings', 0), ('fblue', 0), ('fan', 0), ('spin', 0),
                    ('wu', 0), ('origin', 0), ('opulse', 0)]:
        T.set(name, v)
    T.ramp('hook', *HOOK_OUT, 0); T.ramp('hook', *HOOK_IN, 1)
    # the build is white with an orange copy; the finished curve wears the gradient
    T.ramp('gall', S(3) + .05, E(3), 0); T.ramp('gall', LAND10, LAND10 + .01, 1)
    T.ramp('gfront', E(3) + .02, E(3) + .03, 0); T.ramp('gfront', LAND10, LAND10 + 1.3, 1.5, rate=linear)
    T.ramp('pivot', S(4) - .25, S(4) + .1); T.ramp('pivot', LAND10 + .1, LAND10 + .5, 0)
    T.pulse('ppulse', at(5, 'around') - .1, at(5, 'around') + .6)
    T.pulse('ppulse', at(6, 'Every') - .05, at(6, 'Every') + .55)
    T.ramp('copyhi', at(6, 'same thing') - .1, at(6, 'same thing') + .3)
    T.ramp('copyhi', at(7, 'and attach'), at(7, 'and attach') + .35, 0)
    T.pulse('lift', at(7, 'copy') - .05, at(7, 'copy') + .6)
    T.ramp('counter', S(8) - .15, S(8) + .2); T.ramp('counter', S(10) - .1, S(10) + .3, 0)
    # the close-up where corners touch
    T.ramp('wz', S(10) - .1, E(11)); T.ramp('wz', E(12) + .05, S(13) + .8, 0)
    T.ramp('rings', at(12, 'touches') - .1, at(12, 'touches') + .25); T.ramp('rings', E(12) + .05, E(12) + .4, 0)
    # four dragons about the start point
    T.ramp('fblue', S(13) + .2, E(13)); T.ramp('fblue', E(14) + .3, E(14) + 1.05, 0)
    T.ramp('origin', at(14, 'one point') - .3, at(14, 'one point'))
    T.ramp('origin', E(14) + .05, E(14) + .4, 0)
    T.pulse('opulse', at(14, 'one point') - .05, at(14, 'one point') + .6)
    # the camera pulls back first, then the copies swing in; at the end they swing away before it zooms in
    T.ramp('wu', at(14, 'Spin') - .3, at(14, 'around'))
    T.ramp('wu', E(14) + .55, E(14) + 1.15, 0)
    T.ramp('fan', at(14, 'around') - .2, at(14, 'and they lock') + .1)
    T.ramp('fan', E(14) + .05, E(14) + .7, 0)
    T.ramp('spin', at(14, 'and they lock') + .1, E(14) + .05)
    T.ramp('spin', E(14) + .05, E(14) + .7, 0)
    return T


TL = build_timeline()
SPIN_DEG = 20


def to_box(m):
    return np.array([m.get_corner(DL)[:2], m.get_corner(UR)[:2]])


def inside_safe(box, label):
    (x0, y0), (x1, y1) = box
    ok = x0 >= SAFE[0] - 1e-6 and y0 >= SAFE[1] - 1e-6 and x1 <= SAFE[2] + 1e-6 and y1 <= SAFE[3] + 1e-6
    assert ok, (label, np.round(box, 3).tolist())


def disjoint(a, b, gap=0.0):
    (ax0, ay0), (ax1, ay1) = a; (bx0, by0), (bx1, by1) = b
    return ax1 + gap <= bx0 or bx1 + gap <= ax0 or ay1 + gap <= by0 or by1 + gap <= ay0


def live(func):
    group = VGroup(*func().submobjects)
    group.add_updater(lambda g: setattr(g, 'submobjects', list(func().submobjects)))
    return group


def rot(pts, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return pts @ np.array([[c, -s], [s, c]]).T


# ---------------------------------------------------------------- the reel
class DragonCurve(MovingCameraScene):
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
        self.counters = {g: counter_mob(g) for g in range(3, 11)}
        self.clock = ValueTracker(t0)
        self.tick()
        self.add(Mobject().add_updater(lambda _: self.tick()))
        self.add(live(self.frame))
        self.add(Mobject().add_updater(lambda _: self.audit()))
        self.tick(); self.update_mobjects(0)

    def update_to_time(self, t):
        super().update_to_time(t)
        # live() swaps in new pieces every frame: refresh Cairo's frozen family list (Reel 75).
        self.moving_mobjects = extract_mobject_family_members(self.mobjects, use_z_index=True)

    def tick(self):
        self.t = float(self.clock.get_value())

    def v(self, name):
        return float(TL(name, self.t))

    # ------------------------------------------------------------ camera
    def place_camera(self):
        t, v = self.t, self.v
        s, c = auto_camera(t)
        q = REG_C
        s, c, q = blend_camera(s, c, q, ZOOM_S, ZOOM_TARGET, ZOOM_Q, v('wz'))
        s, c, q = blend_camera(s, c, q, UNION_S, np.zeros(2), UNION_Q, v('wu'))
        self.s = s
        self.fc = np.array([*(c - q / s), 0.0])
        frame = self.camera.frame
        frame.scale_to_fit_width(9 / s)
        frame.move_to(self.fc)

    def to_screen(self, pts):
        return (pts - self.fc[:2]) * self.s

    def to_world(self, mob):
        """Text and marks are laid out in screen units; this puts them where the camera sees them
        (line widths are in world units under a moving camera, so they are divided by the zoom too)."""
        for m in mob.get_family():
            if isinstance(m, VMobject) and m.has_points() and m.get_stroke_width() > 0:
                m.set_stroke(width=m.get_stroke_width() / self.s, family=False)
        return mob.scale(1 / self.s, about_point=ORIGIN).shift(self.fc)

    # ------------------------------------------------------------ one frame
    def frame(self):
        self.items = []                          # (name, screen box) audited this frame
        self.p = progress(self.t)
        self.place_camera()
        g = VGroup()
        g.add(self.curve_layer())
        g.add(self.mark_layer())
        g.add(self.text_layer())
        return g

    def curve_colors(self, n_old, n_new, gen, u):
        """RGB per segment: white shape and orange copy while building; the gradient once finished."""
        v = self.v
        n = n_old + n_new
        k = np.arange(n) + .5
        s = np.minimum(k / 2 ** (gen + u), 1.0)                       # place along the current curve
        lift = max(_sm(u / .15) * (1 - _sm((u - .85) / .15)), v('copyhi'))
        build = np.tile(np.array(WHITE.to_rgb()), (n, 1))
        build[n_old:] = build[n_old:] * (1 - lift) + np.array(ORANGE.to_rgb()) * lift
        wave = np.clip((v('gfront') - s) / .35, 0, 1)
        gw = (v('gall') * wave * wave * (3 - 2 * wave))[:, None]
        rgb = build * (1 - gw) + grad_rgb(s) * gw
        fb = v('fblue')
        return rgb * (1 - fb) + np.array(BLUE.to_rgb()) * fb

    def curve_layer(self):
        v, s = self.v, self.s
        a, b, gen, u = shape(self.p)
        if not len(b) and gen < 10 and v('copyhi') > 1e-3:              # "copy the whole shape": the copy
            a, b = M.swung(M.generation(gen), 0.0)                         # waits on top, before it swings
        pts = np.vstack([a, b])
        n_old, n_new = len(a) - 1, len(b)
        r = corner_r(self.p)
        width = stroke_std(self.p) + 2.5 * v('wz')
        width = width * (1 - v('wu')) + 2.5 * v('wu')
        rgb = self.curve_colors(n_old, n_new, gen, u)
        fan, spin = v('fan'), v('spin') * SPIN_DEG
        if spin:
            pts = rot(pts, spin)
        bez = fillet_points(pts, r)
        g = VGroup()
        size = max(1, (n_old + n_new) // 128)
        copy_alpha = max(_sm(u / .08), v('copyhi')) if n_new else 0
        lift = v('lift')
        for lo, hi in ((0, n_old), (n_old, n_old + n_new)):
            alpha = 1.0 if lo == 0 else copy_alpha
            if hi <= lo or alpha < 1e-3:
                continue
            w = width * (1 + .7 * lift if lo else 1)
            for c0, c1, ctrl in chunks_of(bez, lo, hi, size):
                col = ManimColor.from_rgb(rgb[c0:c1].mean(0))
                g.add(path_mob(ctrl).set_stroke(col, w / s, opacity=alpha).set_fill(opacity=0))
        # the other three dragons, turned about the shared start point
        if fan > 1e-3:
            g10 = M.generation(10).astype(float)
            for k, col in ((1, ORANGE), (2, YELLOW), (3, GREEN)):
                ang = 90 * k * fan
                alpha = _sm(ang / 12)
                cp = rot(g10, ang + spin)
                bz = fillet_points(cp, r).reshape(-1, 4, 2)
                g.add(path_mob(bz).set_stroke(col, width / s, opacity=alpha).set_fill(opacity=0))
                pts = np.vstack([pts, cp])
        box = self.to_screen(np.array([pts.min(0), pts.max(0)]))
        self.curve_box = box
        self.items.append(('curve', box))
        return g

    def mark_layer(self):
        """The yellow pivot at the end, the pivot trail, touch rings and the shared start point."""
        v, s, t = self.v, self.s, self.t
        g, under = VGroup(), VGroup()
        a, b, gen, u = shape(self.p)
        pv = v('pivot')
        if pv > 1e-3:
            e = M.generation(gen)[-1].astype(float)
            rad = .11 if self.p < 3.5 else .08
            dot = Circle(radius=rad * (1 + .45 * v('ppulse'))).set_fill(YELLOW, pv).set_stroke(BG, 3, opacity=pv)
            g.add(self.to_world(dot).move_to([*e, 0]))
            # the swing's trail: the start point's quarter circle about the end
            for t0, t1, p0, p1, mode in SLOW:
                if t0 <= t <= t1 + .6:
                    e0 = M.generation(p0)[-1].astype(float)
                    rad_w = float(np.linalg.norm(e0))
                    a0 = math.atan2(-e0[1], -e0[0])
                    frac = min(max(self.p - p0, 0), 1) if t <= t1 else 1
                    fade = 1 - _sm((t - t1) / .6)
                    if frac > 1e-3:
                        arc = Arc(radius=rad_w, start_angle=a0, angle=frac * math.pi / 2, arc_center=[*e0, 0])
                        g.add(arc.set_stroke(ORANGE, 3 / s, opacity=.6 * fade * pv))
        rg = v('rings')
        if rg > 1e-3:                            # soft glows behind the curve where two corners meet
            for p in TOUCHES:
                q = self.to_screen(p[None])[0]
                if abs(q[0] - ZOOM_Q[0]) <= 2.6 and abs(q[1] - ZOOM_Q[1]) <= 2.6:
                    glow = Circle(radius=.42).set_fill(YELLOW, .3 * rg).set_stroke(width=0).move_to([*q, 0])
                    self.items.append(('glow', to_box(glow))); under.add(self.to_world(glow))
        og = v('origin')
        if og > 1e-3:
            dot = Circle(radius=.1 * (1 + .6 * v('opulse'))).set_fill(WHITE, og).set_stroke(BG, 3, opacity=og)
            g.add(self.to_world(dot).move_to(ORIGIN))                        # the shared start point
        return VGroup(under.set_z_index(-1), g.set_z_index(10))

    def text_layer(self):
        v = self.v
        g = VGroup()
        h = v('hook')
        if h > 1e-3:
            hook = self.hook_base.copy()
            hook.move_to([SAFE_CX, SAFE[3] - .03 - hook.height / 2, 0]).set_opacity(h)
            self.items.append(('hook', to_box(hook)))
            g.add(self.to_world(hook))
        cv = v('counter')
        if cv > 1e-3:
            gen = max([k for tl, k in LANDINGS if tl <= self.t + 1e-9] + [3])
            since = self.t - max([tl for tl, k in LANDINGS if tl <= self.t + 1e-9] + [-9])
            num = self.counters[min(gen, 10)].copy()
            num.scale(1 + .14 * there_and_back(min(max(since / .3, 0), 1)))
            num.move_to([SAFE_CX, SAFE[3] - .1 - .36, 0]).set_opacity(cv)
            self.items.append(('counter', to_box(num)))
            g.add(self.to_world(num))
        shown = [s for s0, s in CAPTIONS if s0 <= self.t + 1e-9]
        self.shown_caption = shown[-1] if shown else None
        if self.shown_caption:
            cap = self.cap_mobs[self.shown_caption].copy()
            cap.move_to([SAFE_CX, SAFE[1] + .01 + cap.height / 2, 0])
            self.items.append(('caption', to_box(cap)))
            g.add(self.to_world(cap))
        return g.set_z_index(40)

    # ------------------------------------------------------------ checks every frame
    def audit(self):
        t, v = self.t, self.v
        boxes = {}
        for name, box in self.items:
            boxes.setdefault(name, []).append(box)
        close_up = v('wz') > 1e-3
        for name, bs in boxes.items():
            for b in bs:
                if name == 'curve' and close_up:
                    continue                     # the camera push fills the screen on purpose
                inside_safe(b, name)
        if not close_up:
            curve = boxes['curve'][0]
            for name in ('caption', 'hook', 'counter'):
                for b in boxes.get(name, []):
                    assert disjoint(curve, b, .04), (name + ' touches the curve', t)
        for a, b in (('hook', 'counter'), ('caption', 'counter'), ('caption', 'hook')):
            for ba in boxes.get(a, []):
                for bb in boxes.get(b, []):
                    assert disjoint(ba, bb, .05), (a, b, t)
        self.states.append({'t': round(t, 4), 'p': round(self.p, 4), 'scale': round(self.s, 5),
                            'frame_center': [round(x, 4) for x in self.fc[:2]], 'close_up': close_up,
                            'caption': self.shown_caption})

    def save_checks(self):
        out = ROOT / 'media/qa/reel_80' / f'render_{config.pixel_height}p{config.frame_rate:g}'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scene_checks.json').write_text(json.dumps({
            'duration': END, 'frames_audited': len(self.states), 'model': MODEL,
            'zoom_target': ZOOM_TARGET.tolist(), 'union_scale': UNION_S, 'r_max': R_MAX,
            'captions': CAPTIONS, 'ramps': RAMPS, 'landings': LANDINGS, 'states': self.states},
            indent=1, default=str), encoding='utf-8')


class DragonStill(DragonCurve):
    """Style frame at time AT (one frame, same code path as the reel)."""
    AT = 0.0

    def construct(self):
        self.setup_reel(self.AT)


def _still(name, t):
    return type(name, (DragonStill,), {'AT': t})


StillHook = _still('StillHook', 0.25)
StillCorner = _still('StillCorner', (RAMPS[3][0] + RAMPS[3][1]) / 2)
StillCopy = _still('StillCopy', (RAMPS[5][0] + RAMPS[5][1]) / 2)
StillFast = _still('StillFast', LANDINGS[-2][0] - .25)
StillFull = _still('StillFull', LAND10 + 1.4)
StillTouch = _still('StillTouch', at(12, 'corners'))
StillFour = _still('StillFour', at(14, 'without'))
StillEnd = _still('StillEnd', END - 1 / 30)

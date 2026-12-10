"""Reel 83: the Hilbert curve (a line that fills a square, in the limit).

The construction lives in scenes/reel_83_model.py. Everything is redrawn each frame from one clock (times come
from the measured narration cues in narration/reel_83_narration.json):
- the ONE curve is either a finished level, a refinement morph between two levels (every parameter moves
  straight from its place on level n to its place on level n + 1, inside its own level-n cell), or the
  construction of level n + 1 from four copies of level n (shrink into the quarters, turn the bottom copies,
  join with three links);
- the yellow dot is the curve's point at one parameter (one moment of the journey); orange outlines are the
  cells containing that moment, one quarter of the last at each level, and a real camera zooms x2 per level;
- the colour gradient is attached to the parameter t, so it stays with the curve through every change.
An audit checks the layout every frame.
"""
import json
import math
import re
from pathlib import Path
import numpy as np
from manim import *
from manim.utils.family import extract_mobject_family_members
from latex_support import configure_project_latex
from scenes import reel_83_model as M

configure_project_latex()
config.frame_width, config.frame_height = 9, 16
config.background_color = '#090B12'
BG, WHITE, GREY, PANEL = map(ManimColor, ['#090B12', '#F7F8FC', '#A9B1C3', '#121722'])
BLUE, ORANGE, YELLOW, GREEN = map(ManimColor, ['#4DA3FF', '#FF8A3D', '#FFD84D', '#42D392'])
YGREEN = ManimColor('#B8E05A')                      # the gradient's end (yellow-green, distinct from the dot)
SAFE = (-3.75, -4.25, 3.0, 5.5)
SAFE_CX = (SAFE[0] + SAFE[2]) / 2
ROOT = Path(__file__).resolve().parents[1]
MODEL = M.verify()                                   # every construction fact, asserted at import
SQ0, SIDE = M.SQ_ORIGIN, M.SQ_SIDE
assert SAFE[0] < SQ0[0] and SQ0[0] + SIDE < SAFE[2] and SAFE[1] < SQ0[1] and SQ0[1] + SIDE < SAFE[3]
T_STAR = float(M.T_STAR)
LIMIT = np.array([float(M.LIMIT[0]), float(M.LIMIT[1])])
Q_SCREEN = M.SQ_CENTRE                               # where the followed cell sits on screen while zoomed in

# ---------------------------------------------------------------- narration clock
NARR = json.loads((ROOT / 'narration/reel_83_narration.json').read_text(encoding='utf-8'))
SEGS = NARR['segments']
assert abs(NARR['track_duration'] * 15 - round(NARR['track_duration'] * 15)) < 1e-3
END = round(NARR['track_duration'] * 15) / 15             # whole frames at 15 and 30 fps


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


# ---------------------------------------------------------------- colour along the curve
def rgb(c):
    return np.array(ManimColor(c).to_rgb())


G0, G1, G2 = rgb(BLUE), rgb(GREEN), rgb(YGREEN)


def grad_rgb(t):
    """Blue -> green -> yellow-green along the parameter t in [0, 1]."""
    t = np.clip(np.asarray(t, float), 0, 1)[..., None]
    a = np.clip(t * 2, 0, 1); b = np.clip(t * 2 - 1, 0, 1)
    return np.where(t < .5, G0 * (1 - a) + G1 * a, G1 * (1 - b) + G2 * b)


# ---------------------------------------------------------------- geometry helpers
def path_mob(pts2):
    v = VMobject(joint_type=LineJointType.ROUND, cap_style=CapStyleType.ROUND)
    p3 = np.zeros((len(pts2), 3))
    p3[:, :2] = pts2
    v.set_points(p3)
    return v


def polyline_ctrl(P):
    """Cubic control points of a polyline (each straight segment as one cubic)."""
    a, b = P[:-1], P[1:]
    return np.stack([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b], 1).reshape(-1, 2)


def densify(P, T, min_pts=240):
    """Extra points along each straight segment (corners kept), so a coarse level still gets a smooth
    colour gradient when it is drawn in short single-colour pieces."""
    m = len(P)
    if m >= min_pts or m < 2:
        return P, T
    k = int(math.ceil((min_pts - 1) / (m - 1)))
    f = (np.arange(k) / k)[None, :, None]
    P2 = (P[:-1, None] * (1 - f) + P[1:, None] * f).reshape(-1, 2)
    T2 = (T[:-1, None] * (1 - f[..., 0]) + T[1:, None] * f[..., 0]).reshape(-1)
    return np.vstack([P2, P[-1:]]), np.r_[T2, T[-1]]


def box_corners(box):
    (x0, y0), (x1, y1) = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])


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


# ---------------------------------------------------------------- the curve's levels over time
SHRINK1 = (at(3, 'shrink'), at(3, 'shrink') + 1.0)
TURN1 = (at(3, 'turn the'), at(3, 'turn the') + .8)
JOIN1 = (at(3, 'join'), at(3, 'join') + .6)
SHRINK2 = (S(4) + .02, S(4) + .62)
TURN2 = (S(4) + .67, S(4) + 1.12)
JOIN2 = (S(4) + 1.17, S(4) + 1.5)
STEP = .7                                     # one key-move step: refine + shrink the cell + zoom x2
KEY_STARTS = [at(8, 'the dot stays') - .45, at(8, 'inside') - .3, at(8, 'same shrinking') + .2,
              at(8, 'a quarter,') - .05, at(8, 'then a quarter') + .05, S(9) + .05]
PULLBACK = (at(9, 'it lands') - .1, at(9, 'exact point') + .55)
OTHER_STARTS = [at(9, 'and every point') - .05 + .7 * i for i in range(4)]
OTHER_DUR = .6


def build_events():
    ev = []

    def refine(t0, t1, n, w0, w1):
        ev.append(('refine', t0, t1, n, w0, w1))
    # hook: level 7 collapses back, level by level, to level 1
    t = 1.0
    for n, d in zip(range(6, 0, -1), (.35, .35, .35, .4, .45, .5)):
        refine(t, t + d, n, 1.0, 0.0); t += d
    assert t < E(1)
    # the rule, twice: four copies shrink into the quarters, the bottom ones turn, three links join them
    ev.append(('construct', 1, SHRINK1, TURN1, JOIN1))
    ev.append(('construct', 2, SHRINK2, TURN2, JOIN2))
    # quicker: each level refines the one before
    for n, t0 in ((3, at(5, 'Every step')), (4, at(5, 'twice as long') - .15), (5, at(5, 'and the gaps'))):
        refine(t0, t0 + .6, n, 0.0, 1.0)
    # "here's the key": back to level 1
    t = S(6) + .03
    for n in range(5, 0, -1):
        refine(t, t + .25, n, 1.0, 0.0); t += .25
    assert t < S(7)
    # the key move: one level per step, 1 -> 7
    for n, t0 in enumerate(KEY_STARTS, 1):
        refine(t0, t0 + STEP, n, 0.0, 1.0)
    times = [e[1] if e[0] == 'refine' else e[2][0] for e in ev]
    ends = [e[2] if e[0] == 'refine' else e[4][1] for e in ev]
    assert all(a <= b for a, b in zip(ends, times[1:])), 'level events overlap'
    return ev


EVENTS = build_events()


def curve_mode(t):
    """('level', n) | ('refine', n, w) | ('construct', n, ws, wt, wl), and a continuous level for line widths."""
    level = 7
    for e in EVENTS:
        if e[0] == 'refine':
            _, t0, t1, n, w0, w1 = e
            if t < t0:
                break
            if t >= t1:
                level = n + int(round(w1)); continue
            w = w0 + (w1 - w0) * _sm((t - t0) / (t1 - t0))
            return ('refine', n, w), n + w
        _, n, (s0, s1), (u0, u1), (l0, l1) = e
        if t < s0:
            break
        if t >= l1:
            level = n + 1; continue
        ws, wt, wl = _sm((t - s0) / (s1 - s0)), _sm((t - u0) / (u1 - u0)), _sm((t - l0) / (l1 - l0))
        return ('construct', n, ws, wt, wl), n + ws
    return ('level', level), float(level)


def displayed_level(mode):
    """The level whose length the readout shows (it changes halfway through each change)."""
    if mode[0] == 'level':
        return mode[1]
    if mode[0] == 'refine':
        return mode[1] + (mode[2] >= .5)
    return mode[1] + (mode[4] >= .5)


LEVEL_CHANGES = sorted({e[1] + (e[2] - e[1]) / 2 if e[0] == 'refine' else (e[4][0] + e[4][1]) / 2 for e in EVENTS})


def curve_point(mode, tau):
    """The curve's point at parameter tau (unit square) in the current mode (refine: the same morph)."""
    if mode[0] == 'level':
        return M.position(mode[1], tau)
    if mode[0] == 'refine':
        n, w = mode[1], mode[2]
        return M.position(n, tau) * (1 - w) + M.position(n + 1, tau) * w
    raise ValueError('no single parameter point during the construction')


# ---------------------------------------------------------------- the timeline of everything else
def build_timeline():
    T = Timeline()
    for name, v in [('hook', 1), ('draw', .86), ('cop', 1), ('quart', 0), ('read', 0), ('dot', 0), ('tau', .125),
                    ('cells', 0), ('land', 0), ('ring', 0), ('others', 0), ('glow', -1), ('fpulse', 0), ('rpulse', 0)]:
        T.set(name, v)
    # hook: level 7 finishes its sweep, then collapses (EVENTS); the hook text gives way to the readout
    T.ramp('draw', 0, .8, 1, rate=rate_functions.ease_out_sine)
    T.ramp('hook', E(1) + .15, E(1) + .45, 0)
    T.ramp('read', S(2) + .05, S(2) + .35)
    # "this simple path": the dot runs along it; "four quarters": the quarters show
    t0 = at(2, 'simple path')
    T.ramp('dot', t0 - .15, t0 + .1)
    T.ramp('tau', t0, t0 + 1.6, .875, rate=linear)
    T.ramp('dot', t0 + 1.6, t0 + 1.9, 0)
    T.ramp('quart', at(2, 'four quarters') - .1, at(2, 'four quarters') + .35)
    T.ramp('quart', S(4) - .1, S(4) + .3, 0)
    # "twice as long"
    T.pulse('rpulse', at(5, 'twice as long') - .1, at(5, 'twice as long') + .5)
    # "here's the key": the readout leaves; "pick one moment": the dot runs to t* and stays there
    T.ramp('read', S(6) - .3, S(6), 0)
    T.ramp('tau', S(7) - .4, S(7) - .35, .125)
    T.ramp('dot', S(7) - .05, S(7) + .2)
    T.ramp('tau', S(7) + .05, S(7) + 1.45, T_STAR)
    T.ramp('cells', S(8) - .3, S(8) + .05)
    # the limit: the camera pulls back (PULLBACK), the dot settles on the limit point, the ring marks it
    T.ramp('cop', PULLBACK[0] + .3, PULLBACK[1], .22)
    T.ramp('land', at(9, 'it lands'), at(9, 'exact point') + .2)
    T.ramp('ring', at(9, 'exact point') - .1, at(9, 'exact point') + .25)
    T.ramp('others', OTHER_STARTS[0] - .05, OTHER_STARTS[0])
    T.ramp('cells', OTHER_STARTS[0] - .1, OTHER_STARTS[0] + .4, 0)   # the first nest makes way (its ring stays)
    # clear the stage, then level 7 sweeps in, led by the dot
    clear = (E(9) + .2, S(10) - .2)
    for name in ('cop', 'dot', 'cells', 'ring', 'others'):
        T.ramp(name, *clear, 0)
    T.ramp('draw', clear[1] - .05, clear[1], 0)
    T.ramp('cop', clear[1] + .02, clear[1] + .05)
    T.ramp('dot', clear[1] + .02, clear[1] + .2)
    T.ramp('draw', clear[1] + .1, at(10, 'whole square') + .3, 1, rate=rate_functions.ease_in_out_sine)
    T.ramp('dot', at(10, 'whole square') + .3, at(10, 'whole square') + .6, 0)
    T.ramp('read', E(10) + .1, E(10) + .4)
    # Hilbert, 1891: a glow runs along the whole line, start to end; "the whole square": the frame pulses
    T.ramp('glow', S(11) + .05, E(11) + .2, 1.25, rate=linear)
    T.pulse('fpulse', at(13, 'whole square') - .1, at(13, 'whole square') + .6)
    # the loop: the readout leaves, the hook returns, the end of the line pulls back to the first frame's state
    T.ramp('read', END - 1.05, END - .75, 0)
    T.ramp('hook', END - .6, END - .15)
    T.ramp('draw', END - .9, END, .86)
    return T


TL = build_timeline()


# ---------------------------------------------------------------- camera
def blend_camera(sa, ca, qa, s2, c2, q2, w):
    """Zoom between two framings so the second one's anchor glides steadily to its place."""
    if w <= 1e-9:
        return sa, ca, qa
    s = math.exp((1 - w) * math.log(sa) + w * math.log(s2))
    g = w if abs(s2 - sa) / sa < 1e-6 else (1 - sa / s) / (1 - sa / s2)
    return s, ca + (c2 - ca) * g, qa + (q2 - qa) * w


def world(p):
    return M.to_scene(p)


KEY_CELLS = [M.cell_index(n, M.T_STAR) for n in range(1, 8)]
KEY_BOXES = [M.cell_box(n, k) for n, k in zip(range(1, 8), KEY_CELLS)]


def key_frame(n):
    """The framing that holds level n's followed cell (2^(n-1) zoom, its centre on screen at Q)."""
    c = world(KEY_BOXES[n - 1].mean(0))
    return 2.0 ** (n - 1), c, Q_SCREEN


def camera_at(t):
    if t < KEY_STARTS[0] or t >= PULLBACK[1]:
        return 1.0, np.zeros(2), np.zeros(2)
    if t >= PULLBACK[0]:
        sa, ca, qa = key_frame(7)
        L = world(LIMIT)
        return blend_camera(sa, ca, qa, 1.0, L, L, _sm((t - PULLBACK[0]) / (PULLBACK[1] - PULLBACK[0])))
    for n, t0 in enumerate(KEY_STARTS, 1):
        if t < t0:
            return key_frame(n)
        if t < t0 + STEP:
            sa, ca, qa = key_frame(n) if n > 1 else (1.0, world(KEY_BOXES[1].mean(0)), world(KEY_BOXES[1].mean(0)))
            return blend_camera(sa, ca, qa, *key_frame(n + 1), _sm((t - t0) / STEP))
    return key_frame(7)


# ---------------------------------------------------------------- line widths (screen) by level on screen
WIDTH_TABLE = [(1, 7.0), (2, 5.6), (3, 4.2), (4, 3.1), (5, 2.4), (6, 2.0), (7, 1.6)]


def curve_width(level_on_screen):
    xs, ys = zip(*WIDTH_TABLE)
    return float(np.interp(level_on_screen, xs, ys))


# ---------------------------------------------------------------- captions and text
CAPTIONS = [
    (0.0, None),
    (S(2), 'Start simple'),
    (at(2, 'four quarters'), 'Four quarters'),
    (S(3), 'Shrink into quarters'),
    (at(3, 'turn the'), 'Turn corners, join up'),
    (S(4), 'Again and again'),
    (S(5), 'Twice as long'),
    (at(5, 'and the gaps'), 'Gaps twice as small'),
    (S(6), "Here's the key"),
    (S(7), 'Pick one moment'),
    (at(8, 'the dot stays'), 'Inside the same|shrinking square'),
    (at(8, 'a quarter,'), 'A quarter of a quarter'),
    (S(9), 'In the limit'),
    (at(9, 'one exact point'), 'One exact point'),
    (at(9, 'and every point'), 'Every point reached'),
    (S(10), 'One unbroken curve'),
    (S(11), 'David Hilbert, $1891$'),
    (S(12), 'One line.'),
    (S(13), 'The whole square.'),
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
    # The brief's "One line. Fills the whole square?" is 11.3 units wide at 54 (safe width 6.75); with the
    # user's agreement it reads "One line." / "Fills a square?" on two lines.
    a = Text('One line.', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    b = Text('Fills a square?', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    hook = VGroup(a, b).arrange(DOWN, buff=.14)
    assert hook.width <= SAFE[2] - SAFE[0] - .1, hook.width
    return hook


def readout_tex(n):
    rel, txt = M.LENGTH_TEXT[n]
    return r'\text{length}' + rel + txt


READ_Y = 4.78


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


# ---------------------------------------------------------------- the reel
class HilbertCurve(MovingCameraScene):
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
        self.readouts = {n: MathTex(readout_tex(n), font_size=54, color=WHITE) for n in M.LENGTH_TEXT}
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
        s, c, q = camera_at(self.t)
        self.s = s
        self.fc = np.array([*(c - q / s), 0.0])
        frame = self.camera.frame
        frame.scale_to_fit_width(9 / s)
        frame.move_to(self.fc)

    def to_screen(self, pts):
        return (np.asarray(pts) - self.fc[:2]) * self.s

    def to_world(self, mob):
        """Everything is laid out in screen units; this puts it where the camera sees it (line
        widths are in world units under a moving camera, so they are divided by the zoom too)."""
        for m in mob.get_family():
            if isinstance(m, VMobject) and m.has_points() and m.get_stroke_width() > 0:
                m.set_stroke(width=m.get_stroke_width() / self.s, family=False)
        return mob.scale(1 / self.s, about_point=ORIGIN).shift(self.fc)

    def scr(self, unit_pts):
        """Unit-square points -> screen."""
        return self.to_screen(world(unit_pts))

    # ------------------------------------------------------------ one frame
    def frame(self):
        self.items = []                          # (name, screen box) audited this frame
        self.place_camera()
        self.mode, self.level_c = curve_mode(self.t)
        self.close_up = self.s > 1.001
        return VGroup(self.square_layer(), self.curve_layer(), self.cell_layer(), self.dot_layer(),
                      self.text_layer())

    def square_layer(self):
        v = self.v
        g = VGroup()
        sq = self.scr(box_corners(np.array([[0, 0], [1, 1]])))
        g.add(path_mob(polyline_ctrl(sq)).set_stroke(WHITE, 3 * (1 + 1.2 * v('fpulse')), opacity=.9).set_fill(opacity=0))
        qa = v('quart')
        if qa > 1e-3:
            for a, b in (((.5, 0), (.5, 1)), ((0, .5), (1, .5))):
                g.add(path_mob(polyline_ctrl(self.scr(np.array([a, b])))).set_stroke(WHITE, 2.5, opacity=.4 * qa))
        return self.to_world(g)

    def strands(self):
        """The curve as polylines (unit coords) with a colour parameter per vertex."""
        mode = self.mode
        if mode[0] == 'level':
            n = mode[1]
            d = self.v('draw')
            P, T = M.centres(n), M.params(n)
            if d < 1 - 1e-9:
                keep = T <= d
                if not keep.any():
                    return []
                P = np.vstack([P[keep], M.position(n, d)[None]]); T = np.r_[T[keep], d]
            return [(P, T)]
        if mode[0] == 'refine':
            n, w = mode[1], mode[2]
            T, P = M.refine(n, w)
            return [(P, T)]
        n, ws, wt, wl = mode[1:]
        out = []
        for q in range(4):
            P, final = M.construct(n, q, ws, wt)
            out.append((P, M.params(n) * (1 - ws) + final * ws))
        if wl > 1e-3:
            for q, (a, b) in enumerate(M.links(n)):
                P = np.array([a, a + (b - a) * wl])
                out.append((P, np.full(2, (q + 1) / 4)))
        return out

    def curve_layer(self):
        v = self.v
        op = v('cop')
        g = VGroup()
        if op < 1e-3:
            return self.to_world(g)
        width = curve_width(self.level_c - math.log2(self.s))
        glow = v('glow')
        lim = np.array([4.9, 8.4]) + .1
        for P, T in self.strands():
            if len(P) < 2:
                continue
            P, T = densify(P, T)
            S2 = self.scr(P)
            col = grad_rgb(T)
            if -0.2 < glow < 1.2:
                bump = np.exp(-((T - glow) / .035) ** 2)[:, None]
                col = col + (1 - col) * .7 * bump
            m = len(S2)
            size = max(2, int(math.ceil(m / 120)))
            for i0 in range(0, m - 1, size):
                i1 = min(i0 + size, m - 1)
                seg = S2[i0:i1 + 1]
                lo, hi = seg.min(0), seg.max(0)
                if np.any(hi < -lim) or np.any(lo > lim):
                    continue
                c = ManimColor.from_rgb(tuple(np.clip(col[i0:i1 + 1].mean(0), 0, 1)))
                g.add(path_mob(polyline_ctrl(seg)).set_stroke(c, width, opacity=op).set_fill(opacity=0))
        return self.to_world(g)

    def cell_layer(self):
        """Orange outlines: the nested cells of the followed moment, and (later) of a few other points."""
        v = self.v
        g = VGroup()
        ca = v('cells')
        t = self.t
        if ca > 1e-3:
            # zoomed in, only the newest cell and its parent show (older ones are far bigger than the
            # screen); pulling back brings the whole nest into view
            done = 1 + sum(t >= t0 + STEP for t0 in KEY_STARTS)
            w_act = next((_sm((t - t0) / STEP) for t0 in KEY_STARTS if t0 <= t < t0 + STEP), 0.0)
            depth = done + w_act
            pb = _sm((t - PULLBACK[0]) / (PULLBACK[1] - PULLBACK[0]))
            for n in range(1, done + 1):
                rel = depth - n
                a = 1 - .55 * rel if rel <= 1 else max(0.0, .45 * (2 - rel))
                g.add(self.outline(KEY_BOXES[n - 1], max(a, .45 * pb) * ca))
            for n, t0 in enumerate(KEY_STARTS, 1):
                if t0 <= t < t0 + STEP:                       # the newest cell shrinks into one of its quarters
                    w = _sm((t - t0) / STEP)
                    box = KEY_BOXES[n - 1] * (1 - w) + KEY_BOXES[n] * w
                    g.add(self.outline(box, ca))
        oa = v('others')
        if oa > 1e-3:
            for p, t0 in zip(M.OTHER_POINTS, OTHER_STARTS):
                u = (t - t0) / OTHER_DUR
                if u <= 0:
                    continue
                fade = oa * (1 - _sm((u - 1.15) / .6))        # the squares close in, then make way
                if fade < 1e-3:
                    continue
                m = 2 + 5 * min(u, 1)                          # from the level-2 cell down to level 7
                top = int(math.floor(m + 1e-9))
                boxes = {n: self.point_box(p, n) for n in range(2, top + 1)}
                for n, box in boxes.items():
                    g.add(self.outline(box, fade * (1.0 if n == top else .45)))
                if top < 7:
                    w = _sm(m - top)
                    g.add(self.outline(boxes[top] * (1 - w) + self.point_box(p, top + 1) * w, fade))
        return self.to_world(g)

    @staticmethod
    def point_box(p, n):
        x, y = M.xy2cell(n, p)
        s = 1 / 2 ** n
        return np.array([[x * s, y * s], [(x + 1) * s, (y + 1) * s]])

    def outline(self, box, alpha):
        pts = self.scr(box_corners(box))
        return path_mob(polyline_ctrl(pts)).set_stroke(ORANGE, 5, opacity=alpha).set_fill(opacity=0)

    def dot_state(self):
        """(unit position, opacity) of the yellow dot."""
        v = self.v
        a = v('dot')
        if a < 1e-3:
            return None, 0
        t = self.t
        if t >= S(10) - .2:                                    # the finale sweep: the dot leads the line
            return M.position(7, max(v('draw'), 1e-6)), a
        p = curve_point(self.mode, v('tau'))
        land = v('land')
        if land > 0:
            p = p * (1 - land) + LIMIT * land
        return p, a

    def dot_layer(self):
        v = self.v
        g = VGroup()
        p, a = self.dot_state()
        if a > 1e-3:
            c = self.scr(p)
            g.add(Circle(radius=.13).move_to([*c, 0]).set_fill(YELLOW, a).set_stroke(BG, 3, opacity=a))
            self.items.append(('dot', np.array([c - .15, c + .15])))
        ra = v('ring')
        if ra > 1e-3:
            c = self.scr(LIMIT)
            g.add(Circle(radius=.24).move_to([*c, 0]).set_stroke(WHITE, 4, opacity=ra).set_fill(opacity=0))
        oa = v('others')
        if oa > 1e-3:
            for p, t0 in zip(M.OTHER_POINTS, OTHER_STARTS):
                u = (self.t - t0) / OTHER_DUR
                if u <= .7:
                    continue
                al = oa * _sm((u - .7) / .3)
                c = self.scr(np.array(p))
                g.add(Circle(radius=.11).move_to([*c, 0]).set_fill(YELLOW, al).set_stroke(BG, 3, opacity=al))
                g.add(Circle(radius=.21).move_to([*c, 0]).set_stroke(WHITE, 3.5, opacity=al).set_fill(opacity=0))
        return self.to_world(g).set_z_index(20)

    def text_layer(self):
        v = self.v
        g = VGroup()
        h = v('hook')
        if h > 1e-3:
            hook = self.hook_base.copy()
            hook.move_to([SAFE_CX, SAFE[3] - .03 - hook.height / 2, 0]).set_opacity(h)
            self.items.append(('hook', to_box(hook)))
            g.add(hook)
        r = v('read')
        if r > 1e-3:
            n = displayed_level(self.mode)
            num = self.readouts[n].copy().move_to([SAFE_CX, READ_Y, 0])
            p = max([v('rpulse')] + [float(there_and_back(min(max((self.t - tc + .1) / .5, 0), 1)))
                                       for tc in LEVEL_CHANGES if -0.1 <= self.t - tc <= .4])
            num.scale(1 + .1 * p).set_opacity(r)
            self.items.append(('readout', to_box(num)))
            g.add(num)
        shown = [s for s0, s in CAPTIONS if s0 <= self.t + 1e-9]
        self.shown_caption = shown[-1] if shown else None
        if self.shown_caption:
            cap = self.cap_mobs[self.shown_caption].copy()
            cap.move_to([SAFE_CX, SAFE[1] + .01 + cap.height / 2, 0])
            self.items.append(('caption', to_box(cap)))
            g.add(cap)
        return self.to_world(g).set_z_index(40)

    # ------------------------------------------------------------ checks every frame
    def figure_box(self):
        pad = .03
        return self.to_screen(np.array([SQ0 - pad, SQ0 + SIDE + pad]))

    def audit(self):
        t = self.t
        boxes = {}
        for name, box in self.items:
            boxes.setdefault(name, []).append(box)
        for name in ('hook', 'readout', 'caption'):
            for b in boxes.get(name, []):
                inside_safe(b, name)
        fig = self.figure_box()
        if not self.close_up:
            inside_safe(fig, 'figure')
            for name in ('caption', 'hook', 'readout'):
                for b in boxes.get(name, []):
                    assert disjoint(fig, b, .04), (name + ' touches the square', t)
            for b in boxes.get('dot', []):
                inside_safe(b, 'dot')
        texts = ('hook', 'readout', 'caption')
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                for ba in boxes.get(a, []):
                    for bb in boxes.get(b, []):
                        assert disjoint(ba, bb, .05), (a, b, t)
        self.states.append({'t': round(t, 4), 'mode': [self.mode[0]] + [round(float(x), 4) for x in self.mode[1:]],
                            'scale': round(self.s, 5), 'frame_center': [round(x, 4) for x in self.fc[:2]],
                            'close_up': self.close_up, 'caption': self.shown_caption})

    def save_checks(self):
        out = ROOT / 'media/qa/reel_83' / f'render_{config.pixel_height}p{config.frame_rate:g}'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scene_checks.json').write_text(json.dumps({
            'duration': END, 'frames_audited': len(self.states), 'model': MODEL,
            'captions': CAPTIONS, 'events': EVENTS, 'states': self.states}, indent=1, default=str), encoding='utf-8')


class HilbertStill(HilbertCurve):
    """Style frame at time AT (one frame, same code path as the reel)."""
    AT = 0.0

    def construct(self):
        self.setup_reel(self.AT)


def _still(name, t):
    return type(name, (HilbertStill,), {'AT': t})


StillHook = _still('StillHook', 0.3)
StillCollapse = _still('StillCollapse', 2.2)
StillLevel1 = _still('StillLevel1', at(2, 'four quarters') + .5)
StillShrink = _still('StillShrink', SHRINK1[1] + .1)
StillTurn = _still('StillTurn', TURN1[0] + .45)
StillJoin = _still('StillJoin', JOIN1[1] + .1)
StillLevel3 = _still('StillLevel3', JOIN2[1] + .3)
StillLevel6 = _still('StillLevel6', at(5, 'and the gaps') + 1.0)
StillPick = _still('StillPick', E(7) + .1)
StillZoom3 = _still('StillZoom3', KEY_STARTS[2] + STEP + .1)
StillZoom6 = _still('StillZoom6', KEY_STARTS[4] + STEP + .1)
StillLimit = _still('StillLimit', at(9, 'exact point') + .5)
StillEvery = _still('StillEvery', OTHER_STARTS[3] + OTHER_DUR + .1)
StillSweep = _still('StillSweep', at(10, 'covering'))
StillHilbert = _still('StillHilbert', at(11, 'eighteen'))
StillEnd = _still('StillEnd', END - 1 / 30)

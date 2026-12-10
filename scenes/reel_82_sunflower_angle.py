"""Reel 82: the sunflower angle (800 seeds, one rule, one angle).

The construction lives in scenes/reel_82_model.py (Vogel's model): seed k sits at radius c sqrt(k) and
angle k alpha around the centre. Everything is redrawn each frame from one clock (times come from the
measured narration cues in narration/reel_82_narration.json):
- small changes of the angle (the 1-degree snap, the ease onto the golden angle, the nudge) are real
  continuous sweeps of alpha, so every frame is Vogel's model at the angle on the readout;
- big jumps to a new fraction of a turn snap the readout and re-place the seeds in a wave from the
  centre outward (each seed glides the short way round its own circle to its new place);
- in the rule close-up each new seed travels from the previous one, turning by alpha while moving out.
A real moving camera zooms in twice, and an audit checks the layout every frame.
"""
import json
import math
import re
from pathlib import Path
import numpy as np
from manim import *
from manim.utils.family import extract_mobject_family_members
from latex_support import configure_project_latex
from scenes import reel_82_model as M

configure_project_latex()
config.frame_width, config.frame_height = 9, 16
config.background_color = '#090B12'
BG, WHITE, GREY, PANEL = map(ManimColor, ['#090B12', '#F7F8FC', '#A9B1C3', '#121722'])
BLUE, ORANGE, YELLOW, GREEN = map(ManimColor, ['#4DA3FF', '#FF8A3D', '#FFD84D', '#42D392'])
SAFE = (-3.75, -4.25, 3.0, 5.5)
SAFE_CX = (SAFE[0] + SAFE[2]) / 2
ROOT = Path(__file__).resolve().parents[1]
MODEL = M.verify()                                   # every construction fact, asserted at import
N, C, K, GOLD = M.N, M.C, M.K, M.GOLDEN
DOT = .06                                            # seed radius (scene units at 1x)
RIM = M.DISC_R + DOT
assert SAFE[0] < C[0] - RIM and C[0] + RIM < SAFE[2] and SAFE[1] < C[1] - RIM and C[1] + RIM < SAFE[3]

# ---------------------------------------------------------------- narration clock
NARR = json.loads((ROOT / 'narration/reel_82_narration.json').read_text(encoding='utf-8'))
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


# ---------------------------------------------------------------- colours (seeds)
def rgb(c):
    return np.array(ManimColor(c).to_rgb())


RGB_Y, RGB_O, RGB_B, RGB_G = map(rgb, [YELLOW, ORANGE, BLUE, GREEN])
FR = np.sqrt(K / N)
BASE = RGB_Y[None] * (1 - FR)[:, None] + RGB_O[None] * FR[:, None]       # yellow centre -> orange rim
BAND = (K >= M.SPIRAL_BAND[0]) & (K <= M.SPIRAL_BAND[1])
# 34 family: arm = k mod 34; neighbouring arms are 21 apart (mod 34), an odd step, so k's parity alternates them.
C34 = np.where((K % 2 == 0)[:, None], RGB_B[None], RGB_G[None])
# 55 family: arm = k mod 55; neighbouring arms are 34 apart, so the arm order is 34 (k mod 55) mod 55
# (34 * 34 = 1 mod 55); alternate by that order (55 is odd: one seam where two neighbours match).
ARM55 = (34 * (K % 55)) % 55
# each family's arms inside the band, as chains of seeds 34 (or 55) apart, with the arm's colour
ARMS = {fam: [(np.nonzero(BAND & (K % fam == r))[0], col(r)) for r in range(fam)]
        for fam, col in ((34, lambda r: BLUE if r % 2 == 0 else GREEN),
                         (55, lambda r: ORANGE if (34 * r) % 55 % 2 == 0 else YELLOW))}
C55 = np.where((ARM55 % 2 == 0)[:, None], RGB_O[None], RGB_Y[None])
assert (34 * 34) % 55 == 1 and (13 * 21) % 34 == 1

# ---------------------------------------------------------------- geometry helpers
UNIT_CIRCLE = Circle(radius=1, num_components=9).points[:, :2]


def path_mob(pts2):
    v = VMobject()
    p3 = np.zeros((len(pts2), 3))
    p3[:, :2] = pts2
    v.set_points(p3)
    return v


def corners_mob(pts2):
    return VMobject().set_points_as_corners(np.c_[pts2, np.zeros(len(pts2))])


def segment_pts(a, b):
    return np.array([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b])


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


def sqrt_rate(a, b):
    """Grow a seed count from a to b so that the newest seed's radius (c sqrt(n)) moves out steadily."""
    return lambda u: ((math.sqrt(a) + u * (math.sqrt(b) - math.sqrt(a))) ** 2 - a) / (b - a)


# ---------------------------------------------------------------- the angle: holds, sweeps and jumps
FRACS = [(p, q, M.frac_angle(p, q)) for p, q in M.FRACTIONS]
JUMP = .85                                   # seconds for a jump wave to cross the disc
LAG = .55                                    # the rim starts moving this far into the jump


def build_moves():
    mv = []

    def add(t0, t1, a1, kind):
        a0 = mv[-1][3] if mv else GOLD
        assert not mv or mv[-1][1] <= t0 + 1e-9, (t0, kind)
        mv.append((t0, t1, a0, a1, kind))
    add(at(2, 'Change') + .25, at(2, 'falls') + .05, M.NUDGE, 'sweep')         # 137.5 -> 138.5: it falls apart
    add(S(3) + .3, S(3) + .301, GOLD, 'set')                                    # unseen: no seeds are placed
    starts = [at(4, 'half a circle'), S(5) + .05, S(6) + .05, S(7) + .05, S(8) + .05, S(9) + .05, at(9, 'closing')]
    for t0, (p, q, a) in zip(starts, FRACS):
        add(t0, t0 + JUMP, a, 'jump')
    add(at(9, 'thirty-seven'), at(10, 'approximayte'), GOLD, 'ease')          # 13/34 eases onto the golden angle
    add(at(14, 'one degree') - .05, at(14, 'come back'), M.NUDGE, 'sweep')     # nudge: the spokes come back
    add(E(14) + .15, S(15) + 1.0, GOLD, 'sweep')                                # one angle, no gaps
    return mv


MOVES = build_moves()
JUMP_IDS = [i for i, m in enumerate(MOVES) if m[4] == 'jump']
assert len(JUMP_IDS) == len(FRACS)


def angle_state(t):
    """(seed angles in degrees, readout angle, pointer angle, active jump's move index or None, its progress)."""
    a = GOLD
    for i, (t0, t1, a0, a1, kind) in enumerate(MOVES):
        if t < t0:
            break
        if t >= t1:
            a = a1; continue
        u = (t - t0) / (t1 - t0)
        if kind in ('sweep', 'ease'):            # 'ease' starts at once and settles slowly (137.5 by "and a half")
            al = a0 + (a1 - a0) * (_sm(u) if kind == 'sweep' else 1 - (1 - u) ** 4)
            return K * al, al, al, None, 0.0
        if kind == 'jump':
            d = np.mod(K * (a1 - a0) + 180, 360) - 180                    # the short way round
            lag = LAG * (K - 1) / (N - 1)
            e = np.clip((u - lag) / (1 - LAG), 0, 1)
            e = e * e * (3 - 2 * e)
            return K * a0 + d * e, (a1 if u > .1 else a0), a0 + (a1 - a0) * _sm(u), i, u
        return K * a1, a1, a1, None, 0.0
    return K * a, a, a, None, 0.0


# ---------------------------------------------------------------- the timeline
RULE_SEEDS = 6


def build_timeline():
    T = Timeline()
    for name, v in [('hook', 1), ('n', 640), ('readout', 1), ('rlow', 1), ('rpulse', 0), ('zr', 0), ('cmark', 0),
                    ('trace', 0), ('dial', 0), ('dz', 0), ('gtick', 0), ('gpulse', 0), ('glabel', 0), ('tpulse', 0),
                    ('spulse', 0), ('formula', 0), ('wave', 0), ('zs', 0), ('sdim', 0), ('f34', 0), ('f55', 0),
                    ('fib', 0), ('fpulse', 0), ('l34', 0), ('l55', 0)]:
        T.set(name, v)
    # hook: the golden disc finishes blooming ... "one angle" ... the 1-degree change (a sweep in MOVES)
    T.ramp('n', 0, 1.6, N, rate=linear)
    T.pulse('rpulse', at(1, 'one angle') - .1, at(1, 'one angle') + .5)
    T.ramp('hook', E(2) + .15, E(2) + .45, 0)
    T.ramp('rlow', E(2) + .45, E(2) + .85, 0)
    # the rule: clear the disc, zoom to the centre, place seeds one by one, then all 800
    T.ramp('n', E(2) + .1, S(3) + .25, 0)
    T.ramp('zr', S(3) - .15, S(3) + .5)
    T.ramp('cmark', S(3) - .1, S(3) + .3)
    T.ramp('trace', S(3) + .3, S(3) + .5)
    rule = [(at(3, 'place') - .05, .55), (at(3, 'a little') - .05, .5), (at(3, 'turned by') - .05, .5),
            (at(3, 'same angle') - .05, .45), (at(3, 'from the last') - .1, .4)]
    for j, (t0, d) in enumerate(rule, 1):
        T.ramp('n', t0, t0 + d, j)
    t6 = rule[-1][0] + rule[-1][1]
    T.ramp('n', t6 + .02, t6 + .3, RULE_SEEDS)
    T.pulse('rpulse', at(3, 'same angle') - .05, at(3, 'same angle') + .55)
    T.ramp('trace', t6 + .3, t6 + .5, 0)
    T.ramp('cmark', t6 + .3, t6 + .6, 0)
    T.ramp('n', t6 + .35, E(3) + .4, N, rate=sqrt_rate(RULE_SEEDS, N))
    T.ramp('zr', E(3) + .3, E(3) + .45, 0)
    # fractions of a turn (jumps in MOVES); the dial; each spoke count gets a pulse
    T.ramp('dial', S(4) - .05, S(4) + .4)
    jump_end = [MOVES[i][1] for i in JUMP_IDS]
    T.pulse('spulse', at(4, 'line up') - .1, at(4, 'line up') + .45)
    T.pulse('spulse', at(4, 'two spokes') - .1, at(4, 'two spokes') + .5)
    T.pulse('spulse', at(5, 'three spokes') - .1, at(5, 'three spokes') + .5)
    T.pulse('spulse', max(at(6, 'five spokes'), jump_end[2]) - .05, max(at(6, 'five spokes'), jump_end[2]) + .45)
    T.pulse('spulse', max(at(7, 'eight.'), jump_end[3]) - .05, max(at(7, 'eight.'), jump_end[3]) + .45)
    T.pulse('tpulse', at(8, 'leaves gaps') - .1, at(8, 'leaves gaps') + .5)
    # closing in: the dial zooms in on the last fractions; the golden angle's green mark
    T.ramp('dz', at(9, 'closing') + .1, at(9, 'one special') + .25)
    T.ramp('gtick', at(9, 'one special') - .05, at(9, 'one special') + .3)
    T.pulse('gpulse', at(9, 'one special') + .1, at(9, 'one special') + .7)
    T.ramp('glabel', at(9, 'about') - .1, at(9, 'about') + .25)
    T.pulse('gpulse', at(9, 'thirty-seven') - .1, at(9, 'thirty-seven') + .5)
    T.ramp('formula', at(10, 'golden') - .1, at(10, 'golden') + .35)
    # no gaps: the dial leaves; a glow runs out through the even disc
    T.ramp('dial', S(11) - .05, S(11) + .45, 0)
    T.ramp('wave', at(11, 'fill') - .2, at(11, 'gap') + .35, rate=linear)
    # the spirals: zoom in, dim all but the middle band, colour the 34 family, then the 55 family
    T.ramp('readout', S(12) - .1, S(12) + .3, 0)
    T.ramp('formula', S(12) - .1, S(12) + .3, 0)
    T.ramp('zs', S(12) - .05, at(12, 'spirals') + .1)
    T.ramp('sdim', at(12, 'spirals') - .3, at(12, 'spirals') + .3)
    T.ramp('f34', at(12, 'thirty-four') - .15, at(12, 'thirty-four') + .35)
    T.ramp('l34', at(12, 'thirty-four') - .15, at(12, 'thirty-four') + .75)       # the 34 arms draw outward
    T.ramp('f34', at(12, 'fifty-five') - .15, at(12, 'fifty-five') + .35, 0)
    T.ramp('f55', at(12, 'fifty-five') - .15, at(12, 'fifty-five') + .35)
    T.ramp('l55', at(12, 'fifty-five') - .15, at(12, 'fifty-five') + .75)
    T.ramp('fib', S(13) - .05, S(13) + .35)
    T.pulse('fpulse', at(13, 'Fibonacci') + .2, at(13, 'Fibonacci') + .8)
    # the nudge (a sweep in MOVES) and the loop back to the first frame
    T.ramp('fib', S(14) - .15, S(14) + .2, 0)
    T.ramp('f55', S(14) - .1, S(14) + .5, 0)
    T.ramp('sdim', S(14) - .1, S(14) + .5, 0)
    T.ramp('zs', S(14) - .1, S(14) + .6, 0)
    T.ramp('readout', S(14) + .2, S(14) + .5)
    T.ramp('rlow', END - 1.05, END - .65)
    T.ramp('hook', END - .6, END - .15)
    T.ramp('n', END - 1.0, END, 640)
    return T


TL = build_timeline()


# ---------------------------------------------------------------- camera
S_RULE_MAX, S_SPIRAL = 6.5, 1.45


def blend_camera(sa, ca, qa, s2, c2, q2, w):
    """Zoom between two framings so the second one's anchor glides steadily to its place."""
    if w <= 1e-9:
        return sa, ca, qa
    s = math.exp((1 - w) * math.log(sa) + w * math.log(s2))
    g = w if abs(s2 - sa) / sa < 1e-6 else (1 - sa / s) / (1 - sa / s2)
    return s, ca + (c2 - ca) * g, qa + (q2 - qa) * w


def camera_at(t):
    """The disc centre stays put on screen; the rule close-up follows the newest seed outward."""
    zr, zs = TL('zr', t), TL('zs', t)
    if zr > 1e-9:
        n = max(TL('n', t), 1e-6)
        s_rule = min(S_RULE_MAX, max(1.0, 2.6 / (M.c * math.sqrt(n))))
        return blend_camera(1.0, C, C, s_rule, C, C, zr)
    if zs > 1e-9:
        return blend_camera(1.0, C, C, S_SPIRAL, C, C, zs)
    return 1.0, np.zeros(2), np.zeros(2)


# ---------------------------------------------------------------- the dial (screen units)
X0, X1, AY = -3.2, 2.45, -2.77
PTR_GAP = .14                                # pointer tip and hop arcs start this far above the axis
D_START, D_END, D_ANCHOR = (120.0, 180.0), (136.35, 138.85), 137.6


def dial_range(dz):
    w0, w1 = D_START[1] - D_START[0], D_END[1] - D_END[0]
    w = math.exp((1 - dz) * math.log(w0) + dz * math.log(w1))
    f0, f1 = (D_ANCHOR - D_START[0]) / w0, (D_ANCHOR - D_END[0]) / w1
    lo = D_ANCHOR - (f0 + (f1 - f0) * dz) * w
    return lo, lo + w


def dial_x(d, lo, hi):
    return X0 + (d - lo) / (hi - lo) * (X1 - X0)


def in_range(d, lo, hi):
    out = max(lo - d, d - hi, 0) / (hi - lo)
    return float(np.clip(1 - out / .02, 0, 1))


def hop_h(x0, x1):
    return .04 + .08 * min(abs(x1 - x0) / (X1 - X0), 1)


# ---------------------------------------------------------------- captions and text
CAPTIONS = [
    (0.0, None),
    (S(3), 'The rule:'),
    (at(3, 'place'), 'Each seed a bit|farther out'),
    (at(3, 'turned by'), 'Same turn every time'),
    (S(4), 'Half a turn: $2$ spokes'),
    (S(5), 'A third: $3$ spokes'),
    (S(6), '$2/5$: five spokes'),
    (S(7), '$3/8$: eight'),
    (S(8), 'Fractions leave gaps'),
    (S(9), 'Closing in on…'),
    (at(9, 'about'), 'About $137.5^\\circ$'),
    (S(10), 'From the golden ratio'),
    (at(10, 'the number'), 'The hardest number'),
    (at(10, 'approximayte'), 'to approximate'),
    (S(11), 'Seeds never line up'),
    (at(11, 'and they fill'), 'No gaps'),
    (S(12), 'Look closely'),
    (at(12, 'thirty-four'), '$34$ one way'),
    (at(12, 'fifty-five'), '$55$ the other'),
    (S(13), 'Fibonacci numbers'),
    (S(14), 'Nudge it one degree'),
    (at(14, 'and the spokes'), 'Spokes come back'),
    (S(15), 'One angle, no gaps'),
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


def on_panel(mob, pad=.14, opacity=.88):
    panel = RoundedRectangle(width=mob.width + 2 * pad, height=mob.height + 2 * pad, corner_radius=.12)
    panel.set_fill(PANEL, opacity=opacity).set_stroke(width=0).move_to(mob)
    return VGroup(panel, mob)


def hook_mob():
    # The brief's "Change this angle by 1°" is 8.2 units wide at 54 (safe width 6.75); with the user's
    # agreement the hook reads "Change this by 1°", with the readout directly beneath it.
    hook = Text('Change this by 1°', font='Arial', weight=BOLD, font_size=54, color=WHITE)
    assert hook.width <= SAFE[2] - SAFE[0] - .1, hook.width
    return hook


def readout_tex(a):
    return f'{a:.1f}' + r'^\circ'


def fib_mob():
    """The Fibonacci numbers on two centred lines at equation size (one line is 6.9 units wide at 54)."""
    top = MathTex(r'1,\ 1,\ 2,\ 3,\ 5,\ 8,\ 13,', font_size=54, color=WHITE)
    low = MathTex(r'21,\ ', r'34', r',\ ', r'55', r',\ \dots', font_size=54, color=WHITE)
    low[1].set_color(GREEN); low[3].set_color(ORANGE)
    m = VGroup(top, low).arrange(DOWN, buff=.24)
    assert m.width <= 6.3, m.width
    return m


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


# readout / formula / fib row layout at the top
READ_H = MathTex(readout_tex(GOLD), font_size=72).height
READ_W = MathTex(readout_tex(GOLD), font_size=72).width
FORM_TEX = r'\approx\dfrac{360^\circ}{\varphi^2}'
FORM_W, FORM_H = (lambda m: (m.width, m.height))(MathTex(FORM_TEX, font_size=54))
READ_Y = SAFE[3] - .04 - FORM_H / 2                  # readout (and formula, fib row) centre once the hook is gone
PAIR_SHIFT = (READ_W + .2 + FORM_W) / 2 - READ_W / 2  # the readout moves left to make room for the formula


# ---------------------------------------------------------------- the reel
class SunflowerAngle(MovingCameraScene):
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
        self.readouts = {}
        self.formula_base = MathTex(FORM_TEX, font_size=54, color=WHITE)
        self.fib_base = on_panel(fib_mob(), .14, .9)
        self.dial_labels = {120: MathTex(r'120^\circ', font_size=42, color=WHITE),
                            180: MathTex(r'180^\circ', font_size=42, color=WHITE),
                            'g': MathTex(r'137.5^\circ', font_size=42, color=GREEN)}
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

    def readout_mob(self, a):
        key = readout_tex(a)
        if key not in self.readouts:
            self.readouts[key] = MathTex(key, font_size=72, color=WHITE)
        return self.readouts[key]

    # ------------------------------------------------------------ camera
    def place_camera(self):
        s, c, q = camera_at(self.t)
        self.s, self.q = s, q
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

    # ------------------------------------------------------------ one frame
    def frame(self):
        self.items = []                          # (name, screen box) audited this frame
        self.place_camera()
        self.n = self.v('n')
        self.ang, self.read_a, self.ptr_a, self.jump_i, self.jump_u = angle_state(self.t)
        self.close_up = self.v('zr') > 1e-3 or self.v('zs') > 1e-3
        seeds = self.seed_layer()                # also leaves the seeds' screen positions in self.scr
        return VGroup(self.arm_layer(), self.rule_layer(), seeds, self.dial_layer(), self.text_layer())

    def travel_pos(self, j, f):
        """Seed j on its way during the rule: it leaves seed j - 1 (seed 1 leaves the centre), turning by
        alpha while moving out to its own radius."""
        r0 = float(M.radius(j - 1)) if j > 1 else 0.0
        a = math.radians((j - 1) * GOLD + f * GOLD) if j > 1 else math.radians(GOLD)
        rr = r0 + f * (float(M.radius(j)) - r0)
        return C + rr * np.array([math.cos(a), math.sin(a)])

    def seed_layer(self):
        """The 800 seeds as filled dots, grouped by colour and opacity into a few multi-dot shapes."""
        v = self.v
        n = self.n
        whole = int(math.floor(n + 1e-9)); frac = n - whole
        th = np.radians(self.ang)
        r = M.radius()
        pos = np.stack([C[0] + r * np.cos(th), C[1] + r * np.sin(th)], -1)
        size = np.full(N, DOT * math.sqrt(self.s))
        vis = K <= whole
        if frac > 1e-6 and whole < N:
            vis[whole] = True
            if v('trace') > 1e-3 and whole + 1 <= RULE_SEEDS:
                pos[whole] = self.travel_pos(whole + 1, frac)
            else:
                size[whole] *= frac
        size *= 1 + .4 * v('spulse')
        col = BASE.copy()
        w = v('wave')
        if 0 < w < 1:
            centre = w * (math.sqrt(N) + 8) - 4
            bump = np.exp(-((np.sqrt(K) - centre) / 2.0) ** 2)
            size *= 1 + .5 * bump
            col = col + (1 - col) * (.55 * bump)[:, None]
        f34, f55, sd = v('f34'), v('f55'), v('sdim')
        if f34 > 1e-3 or f55 > 1e-3:
            col[BAND] = col[BAND] * (1 - f34 - f55) + C34[BAND] * f34 + C55[BAND] * f55
        alpha = np.ones(N)
        if sd > 1e-3:
            alpha[~BAND] = 1 - .8 * sd
        scr = self.to_screen(pos)
        self.scr = scr
        on = vis & (np.abs(scr[:, 0]) < 4.9) & (np.abs(scr[:, 1]) < 8.4) & (size > 1e-4)
        g = VGroup()
        idx_on = np.nonzero(on)[0]
        if len(idx_on):
            keys = np.concatenate([np.round(col * 24), np.round(alpha * 20)[:, None]], 1).astype(int)[idx_on]
            uk, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
            for gi, key in enumerate(uk):
                idx = idx_on[inv == gi]
                ctrl = (UNIT_CIRCLE[None, :, :] * size[idx, None, None] + scr[idx, None, :]).reshape(-1, 2)
                g.add(path_mob(ctrl).set_fill(ManimColor.from_rgb(tuple(np.clip(key[:3] / 24, 0, 1))), key[3] / 20)
                      .set_stroke(width=0))
        return self.to_world(g)

    def arm_layer(self):
        """The spiral arms in the band: each arm is a chain of seeds 34 (then 55) apart, drawn outward
        as a line under its seeds in the arm's colour (they fade with that family's colours)."""
        g = VGroup()
        for fam in (34, 55):
            op, grow = self.v(f'f{fam}'), self.v(f'l{fam}')
            if op < 1e-3 or grow < 1e-3:
                continue
            for idx, colour in ARMS[fam]:
                full = VMobject().set_points_smoothly(np.c_[self.scr[idx], np.zeros(len(idx))])
                arm = full if grow >= 1 else full.get_subcurve(0, grow)
                g.add(arm.set_stroke(colour, 5, opacity=.8 * op).set_fill(opacity=0))
        return self.to_world(g)

    def rule_layer(self):
        """The rule close-up: the centre, rays to the last seed and the new one, and the turn between them."""
        v = self.v
        g = VGroup()
        cm, tr = v('cmark'), v('trace')
        c = self.to_screen(C)
        if cm > 1e-3:
            g.add(Circle(radius=.09).move_to([*c, 0]).set_stroke(WHITE, 3, opacity=cm).set_fill(opacity=0))
        n = self.n
        if tr > 1e-3 and n > 1e-3:
            whole = int(math.floor(n + 1e-9)); frac = n - whole
            j, f = (whole + 1, frac) if frac > 1e-6 else (whole, 1.0)
            if 1 <= j <= RULE_SEEDS:
                p = self.to_screen(self.travel_pos(j, f))
                ends = [p] + ([self.to_screen(M.seeds(GOLD, [j - 1])[0])] if j > 1 else [])
                for q in ends:
                    g.add(path_mob(segment_pts(c, q)).set_stroke(WHITE, 2.5, opacity=.55 * tr).set_fill(opacity=0))
                if j > 1 and f > .02:
                    a0 = math.radians((j - 1) * GOLD); a1 = a0 + math.radians(f * GOLD)
                    ts = np.linspace(a0, a1, 48)
                    arc = c + .55 * np.stack([np.cos(ts), np.sin(ts)], -1)
                    g.add(corners_mob(arc).set_stroke(WHITE, 4, opacity=tr).set_fill(opacity=0))
                    tip, tan = arc[-1], np.array([-math.sin(a1), math.cos(a1)])
                    nrm = np.array([math.cos(a1), math.sin(a1)])
                    head = np.array([tip + .13 * tan, tip - .02 * tan + .08 * nrm, tip - .02 * tan - .08 * nrm])
                    g.add(Polygon(*[np.r_[h, 0] for h in head]).set_fill(WHITE, tr).set_stroke(width=0))
        return self.to_world(g)

    def dial_layer(self):
        """The angle dial: blue ticks at each fraction as it lands, hops (each fades once it lands), the green
        golden-angle mark, and a white pointer at the current angle."""
        v = self.v
        dl = v('dial')
        g = VGroup()
        if dl < 1e-3:
            return self.to_world(g)
        lo, hi = dial_range(v('dz'))
        X = lambda d: dial_x(d, lo, hi)
        t = self.t
        g.add(Line([X0, AY, 0], [X1, AY, 0]).set_stroke(WHITE, 4, opacity=.9 * dl))
        tick_alpha = {}
        for k, i in enumerate(JUMP_IDS):
            t0, t1, a0, a1, _ = MOVES[i]
            if t < t0:
                break
            ta = dl * _sm((t - (t1 - .3)) / .3) * in_range(a1, lo, hi)
            tick_alpha[FRACS[k][1]] = ta
            h = .12 * (1 + .45 * v('tpulse'))
            if ta > 1e-3:
                x = X(a1)
                g.add(Line([x, AY - h, 0], [x, AY + h, 0]).set_stroke(BLUE, 5, opacity=ta))
            if k >= 1:                                       # hops between fractions zig-zag inward
                u = 1.0 if t >= t1 else _sm((t - t0) / (t1 - t0))
                va = dl * min(in_range(a0, lo, hi), in_range(a1, lo, hi)) * (1 - _sm((t - t1) / .6))   # fades after the hop
                if va > 1e-3 and u > 1e-3:
                    x0, x1 = X(a0), X(a1)
                    vs = np.linspace(0, u, 32)
                    pts = np.stack([x0 + (x1 - x0) * vs, AY + PTR_GAP + hop_h(x0, x1) * np.sin(np.pi * vs)], -1)
                    g.add(corners_mob(pts).set_stroke(BLUE, 3, opacity=.6 * va).set_fill(opacity=0))
        gt = v('gtick') * dl * in_range(GOLD, lo, hi)
        if gt > 1e-3:
            x = X(GOLD)
            g.add(Line([x, AY - .14, 0], [x, AY + .18 * (1 + .6 * v('gpulse')), 0]).set_stroke(GREEN, 7, opacity=gt))
        # pointer: rides the hop arc during a jump
        x = X(self.ptr_a); y = AY + PTR_GAP
        if self.jump_i is not None:
            t0, t1, a0, a1, _ = MOVES[self.jump_i]
            y += hop_h(X(a0), X(a1)) * math.sin(math.pi * _sm(self.jump_u))
        g.add(Polygon([x, y, 0], [x - .09, y + .13, 0], [x + .09, y + .13, 0]).set_fill(WHITE, dl).set_stroke(width=0))
        self.items.append(('dial', to_box(g)))
        for key, d, a in ((180, 180.0, tick_alpha.get(2, 0)), (120, 120.0, tick_alpha.get(3, 0)),
                          ('g', GOLD, v('glabel') * gt)):
            if a > 1e-3:
                lab = self.dial_labels[key].copy()
                lab.move_to([X(d), AY - .18 - lab.height / 2, 0]).set_opacity(a)
                self.items.append(('dlabel', to_box(lab)))
                g.add(lab)
        return self.to_world(g)

    def text_layer(self):
        v = self.v
        g = VGroup()
        h = v('hook')
        hook_bottom = SAFE[3] - .03 - self.hook_base.height
        if h > 1e-3:
            hook = self.hook_base.copy()
            hook.move_to([SAFE_CX, SAFE[3] - .03 - hook.height / 2, 0]).set_opacity(h)
            self.items.append(('hook', to_box(hook)))
            g.add(hook)
        r, fm = v('readout'), v('formula')
        if r > 1e-3:
            num = self.readout_mob(self.read_a).copy()
            y_low = hook_bottom - .1 - READ_H / 2
            y = READ_Y + (y_low - READ_Y) * v('rlow')
            shift = PAIR_SHIFT * min(fm / r, 1)              # the pair keeps its place while both fade out
            num.move_to([SAFE_CX - shift, y, 0]).scale(1 + .08 * v('rpulse')).set_opacity(r)
            self.items.append(('readout', to_box(num)))
            g.add(num)
            if fm > 1e-3:
                f = self.formula_base.copy()                 # rides just right of the readout
                f.move_to([num.get_right()[0] + .2 + FORM_W / 2, READ_Y, 0]).set_opacity(fm * r)
                self.items.append(('formula', to_box(f)))
                g.add(f)
        fb = v('fib')
        if fb > 1e-3:
            row = self.fib_base.copy()
            row.move_to([SAFE_CX, SAFE[3] - .04 - row.height / 2, 0])
            p = v('fpulse')
            if p > 1e-3:
                for part in (row[1][1][1], row[1][1][3]):
                    part.scale(1 + .25 * p)
            row.set_opacity(fb)
            row[0].set_fill(PANEL, .9 * fb)
            self.items.append(('fib', to_box(row)))
            g.add(row)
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
        return self.to_screen(np.array([C - RIM, C + RIM]))

    def audit(self):
        t = self.t
        boxes = {}
        for name, box in self.items:
            boxes.setdefault(name, []).append(box)
        for name, bs in boxes.items():
            for b in bs:
                inside_safe(b, name)
        fig = self.figure_box()
        if not self.close_up:
            inside_safe(fig, 'figure')
            for name in ('caption', 'hook', 'readout', 'formula', 'fib', 'dial', 'dlabel'):
                for b in boxes.get(name, []):
                    assert disjoint(fig, b, .04), (name + ' touches the figure', t)
        texts = ('hook', 'readout', 'formula', 'fib', 'caption', 'dial', 'dlabel')
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                if (a, b) == ('dial', 'dlabel'):
                    continue
                for ba in boxes.get(a, []):
                    for bb in boxes.get(b, []):
                        assert disjoint(ba, bb, .05), (a, b, t)
        labels = boxes.get('dlabel', [])
        assert all(disjoint(x, y, .02) for i, x in enumerate(labels) for y in labels[i + 1:]), ('labels overlap', t)
        self.states.append({'t': round(t, 4), 'alpha': round(float(self.read_a), 4), 'n': round(self.n, 3),
                            'scale': round(self.s, 5), 'frame_center': [round(x, 4) for x in self.fc[:2]],
                            'close_up': self.close_up, 'caption': self.shown_caption})

    def save_checks(self):
        out = ROOT / 'media/qa/reel_82' / f'render_{config.pixel_height}p{config.frame_rate:g}'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'scene_checks.json').write_text(json.dumps({
            'duration': END, 'frames_audited': len(self.states), 'model': MODEL,
            'captions': CAPTIONS, 'moves': MOVES, 'states': self.states}, indent=1, default=str), encoding='utf-8')


class SunflowerStill(SunflowerAngle):
    """Style frame at time AT (one frame, same code path as the reel)."""
    AT = 0.0

    def construct(self):
        self.setup_reel(self.AT)


def _still(name, t):
    return type(name, (SunflowerStill,), {'AT': t})


StillHook = _still('StillHook', 0.3)
StillSnap = _still('StillSnap', at(2, 'falls') + .4)
StillRule = _still('StillRule', at(3, 'turned by') + .3)
StillTwo = _still('StillTwo', at(4, 'two spokes') + .3)
StillFive = _still('StillFive', at(6, 'five spokes') + .4)
StillThirteen = _still('StillThirteen', at(8, 'leaves gaps') + .2)
StillDial = _still('StillDial', at(9, 'about') + .6)
StillGolden = _still('StillGolden', at(10, 'the number') + .3)
StillEven = _still('StillEven', at(11, 'fill') + .3)
StillSpiral34 = _still('StillSpiral34', at(12, 'thirty-four') + .7)
StillSpiral55 = _still('StillSpiral55', at(12, 'fifty-five') + .7)
StillFib = _still('StillFib', S(13) + 1.0)
StillNudge = _still('StillNudge', at(14, 'come back') + .2)
StillEnd = _still('StillEnd', END - 1 / 30)

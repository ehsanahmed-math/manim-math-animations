# Manim Math Animations

Vertical (9:16) maths explainer reels written in [Manim Community](https://www.manim.community/) by **Ehsan Ahmed**, published on the **See The Math** channel: [youtube.com/@SeeTheMath](https://www.youtube.com/@SeeTheMath).

Each reel is one Python scene. A small "model" file computes the mathematics (and checks it), and the scene draws every frame from one clock that is timed to the narration.

| Leonardo's tree rule | Golden angle sunflower | Hilbert curve | Voronoi diagrams | Dragon curve |
|:---:|:---:|:---:|:---:|:---:|
| ![Tree rule](previews/tree_rule.gif) | ![Sunflower](previews/sunflower_angle.gif) | ![Hilbert curve](previews/hilbert_curve.gif) | ![Voronoi](previews/voronoi_rule.gif) | ![Dragon curve](previews/dragon_curve.gif) |

## The reels

| Reel | Mathematics | Scene file | Model file |
|---|---|---|---|
| **Leonardo da Vinci's tree rule** | At every fork, the branches' cross-section areas add up to the parent's: $d^2 = d_1^2 + d_2^2$. Two equal branches are $1/\sqrt2$ as thick, not half. | [`reel_96_tree_rule.py`](scenes/reel_96_tree_rule.py) | [`reel_96_model.py`](scenes/reel_96_model.py) |
| **Why the golden angle packs a sunflower** | Vogel's model: seed $k$ at radius $c\sqrt{k}$, turned $k\alpha$. Fractions of a turn ($\tfrac12, \tfrac13, \tfrac25, \tfrac38, \dots$) make spokes; they close in on the golden angle ($\approx 137.5^\circ$), which fractions approximate worst, so the seeds fill every gap. | [`reel_82_sunflower_angle.py`](scenes/reel_82_sunflower_angle.py) | [`reel_82_model.py`](scenes/reel_82_model.py) |
| **The Hilbert curve** | Four shrunken, turned copies of each level make the next; in the limit one unbroken curve reaches every point of the square (Hilbert, 1891). Shown with nested cells around one moment of the journey. | [`reel_83_hilbert_curve.py`](scenes/reel_83_hilbert_curve.py) | [`reel_83_model.py`](scenes/reel_83_model.py) |
| **Voronoi diagrams** | Circles grow from 36 seeds at the same speed and stop where they meet: each wall is equidistant from two seeds, each corner from three. The same cells, restyled, look like a giraffe's coat, dried mud and a dragonfly's wing. | [`reel_89_voronoi_rule.py`](scenes/reel_89_voronoi_rule.py) | [`reel_89_model.py`](scenes/reel_89_model.py) |
| **The dragon curve** | Fold a strip in half ten times and open every crease to $90^\circ$: each generation is a copy of the whole shape swung a quarter turn about its end. The line never crosses itself, and four dragons spun around one point lock together. | [`reel_80_dragon_curve.py`](scenes/reel_80_dragon_curve.py) | [`reel_80_model.py`](scenes/reel_80_model.py) |

## How the code is organised

- **`scenes/reel_NN_model.py`**: the mathematics only (no drawing). Each model has a `verify()` function that checks its own numbers (for example, that the tree's areas add up at every fork) before anything is drawn.
- **`scenes/reel_NN_*.py`**: the Manim scene. A single clock drives every frame, so the animation always matches the narration timing.
- **`narration/reel_NN_narration.json`**: the on-screen captions and the measured start time of each narrated line.
- Each scene also has a `...Still` class that renders a single frame, for a quick check.

## Render it yourself

Requires Python 3.12, a LaTeX installation (MiKTeX or TeX Live) and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt

# one frame, fast
manim -ql -s scenes/reel_96_tree_rule.py TreeStill

# the full reel in 1080x1920
manim -qh -r 1080,1920 scenes/reel_96_tree_rule.py TreeRule
```

Run the commands from the repository root, so that `from scenes import ...` works.

## Contact

Ehsan Ahmed: MPhil Mathematics, mathematics lecturer, Manim and LaTeX.
[LinkedIn](https://www.linkedin.com/in/ehsan-ahmed-08568a171) · [YouTube: See The Math](https://www.youtube.com/@SeeTheMath)

© Ehsan Ahmed. Shared as a portfolio sample: you may read and run the code to evaluate my work; please don't republish the animations or code without permission.

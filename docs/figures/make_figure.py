"""Draw the docs site's figure, logo, favicon and link card from two real runs.

The figure is the primal gap over time of one `mipfeas` instance, INSTANCE,
solved by HiGHS with and without the heuristics: the v0.1.0 headline runs
(600 s, 16 workers; docs/results.md). The gap is the benchmark's penalty, 2
before the first solution, so the area under each curve, divided by the time
limit, is that run's primal integral.

The trajectories are committed in `lectsched-5-obj.csv`, extracted from the
two logs of the release archive by

    uv run python docs/figures/make_figure.py extract PATCHED.log VANILLA.log

and the drawings are made from that file by

    uv run --with pillow==12.0.0 python docs/figures/make_figure.py

which writes, next to itself, `primal-gap-light.svg` and `primal-gap-dark.svg`
(the landing page's figure, one per Furo colour mode), `logo-light.svg` and
`logo-dark.svg` (the two curves cut out of the figure), `favicon.svg`, and
`primal-gap-card.png` (the light figure on a white 1200x627 card, the image a
link to the site shows on LinkedIn and elsewhere, which render no SVG). The
docs build uses the committed files and never runs this script.

The figure's alt text, on the README and twice on `docs/index.md`, carries
the runs' numbers; the docs build's link card reads the README's. From the
same file,

    uv run python docs/figures/make_figure.py check [--write] FILE...

checks each alt text in the files against the numbers it gives, or with
`--write` rewrites them; the ctest `figure_numbers` runs the check.
"""

import csv
import re
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Pillow is needed only to draw the card
    from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INSTANCE = "lectsched-5-obj"
DATA = HERE / f"{INSTANCE}.csv"
TIME_LIMIT = 600.0
NO_SOLUTION = 2.0  # the benchmark's penalty before the first solution
ARMS = ("vanilla", "patched")  # drawing order: the patched curve on top


@dataclass(frozen=True)
class Palette:
    """Colours of one Furo mode; `accent` is conf.py's color-brand-primary."""

    accent: str
    faded: str
    text: str
    axis: str


LIGHT = Palette(accent="#be123c", faded="#6b7280", text="#111827", axis="#9ca3af")
DARK = Palette(accent="#fb7185", faded="#9ca3af", text="#f3f4f6", axis="#4b5563")
# A browser tab may be light or dark: a rose between the two modes'.
FAVICON_ACCENT = "#e11d48"
FILL_OPACITY = {"vanilla": 0.12, "patched": 0.22}

Steps = list[tuple[float, float]]  # (time, gap) at each new solution


def extract(patched_log: str, vanilla_log: str) -> None:
    """Write DATA from the two runs' logs, scored against the benchmark's z*."""
    sys.path.insert(0, str(ROOT / "bench"))
    from analyze_results import parse_mipfeas_z
    from parse_highs_log import mipfeas_penalty, parse_log_file

    z = parse_mipfeas_z(str(ROOT / "bench" / "mipfeas_optimal_objective.csv"))[INSTANCE]
    with DATA.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "time", "gap"])
        for arm, log in (("patched", patched_log), ("vanilla", vanilla_log)):
            for inc in parse_log_file(log).incumbents:
                if inc.time < TIME_LIMIT:  # as the scorer counts them
                    w.writerow([arm, inc.time, mipfeas_penalty(inc.objective, z)])


def read_steps() -> dict[str, Steps]:
    steps: dict[str, Steps] = {arm: [] for arm in ARMS}
    with DATA.open() as f:
        for row in csv.DictReader(f):
            steps[row["arm"]].append((float(row["time"]), float(row["gap"])))
    return steps


def staircase(steps: Steps) -> Steps:
    """The step function's corners from t = 0 to the limit."""
    points = [(0.0, NO_SOLUTION)]
    for t, gap in steps:
        points += [(t, points[-1][1]), (t, gap)]
    points.append((TIME_LIMIT, points[-1][1]))
    return points


def primal_integral(steps: Steps) -> float:
    corners = staircase(steps)
    area = sum((t1 - t0) * g0 for (t0, g0), (t1, _) in pairwise(corners))
    return area / TIME_LIMIT


# Every alt text in a checked file, whatever it says: an HTML `alt` attribute
# or a MyST `:alt:` option, the text in group 2.  The files checked carry no
# image but the figure's.
ALTS = (
    re.compile(r'((?<![\w-])alt=")([^"\n]*)(")'),
    re.compile(r"(^[ \t]*:alt: )(.*)()$", re.MULTILINE),
)


def seconds(t: float) -> str:
    return f"{t:.1f} s" if t < 10 else f"{t:.0f} s"


def alt_text(steps: dict[str, Steps]) -> str:
    """The figure's alt text: each run's first solution, final gap and integral."""
    p, v = steps["patched"], steps["vanilla"]
    return (
        f"Primal gap over time on {INSTANCE}: with the heuristics a solution "
        f"comes at {seconds(p[0][0])} and the gap falls in steps to "
        f"{p[-1][1]:.2f}, primal integral {primal_integral(p):.2f}; HiGHS alone "
        f"has none until {seconds(v[0][0])} and ends at {v[-1][1]:.2f}, "
        f"primal integral {primal_integral(v):.2f}."
    )


def check_alt(paths: list[str], write: bool) -> int:
    """Hold every alt text in `paths` to `alt_text`; 0 when all equal."""
    alt = alt_text(read_steps())
    failed = 0
    for path in map(Path, paths):
        text = path.read_text()
        found = [m.group(2) for pattern in ALTS for m in pattern.finditer(text)]
        if not found:
            print(f"{path}: no figure alt text")
            failed = 1
        elif all(a == alt for a in found):
            print(f"{path}: the figure alt text matches {DATA.name}")
        elif write:
            for pattern in ALTS:
                text = pattern.sub(lambda m: m.group(1) + alt + m.group(3), text)
            path.write_text(text)
            print(f"{path}: figure alt text rewritten from {DATA.name}")
        else:
            for a in found:
                if a != alt:
                    print(f"{path}: the figure alt text differs:\n--- {a}\n+++ {alt}")
            failed = 1
    return failed


@dataclass(frozen=True)
class Plot:
    """Maps (time, gap) onto a canvas: the plot box and the canvas size."""

    left: float
    top: float
    width: float
    height: float

    def __call__(self, t: float, gap: float) -> tuple[float, float]:
        return (
            self.left + t / TIME_LIMIT * self.width,
            self.top + (1.0 - gap / NO_SOLUTION) * self.height,
        )

    def points(self, corners: Steps) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (self(t, g) for t, g in corners))


def svg(width: float, height: float, title: str, body: list[str]) -> str:
    """A standalone SVG document with a transparent background."""
    return "\n".join(
        [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" '
                f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" role="img">'
            ),
            f"<title>{title}</title>",
            *body,
            "</svg>",
            "",
        ]
    )


def curves(
    plot: Plot, steps: dict[str, Steps], pal: Palette, accent: str, stroke: float
) -> list[str]:
    """Each arm's filled area (its primal integral) and its staircase."""
    body = []
    for arm in ARMS:
        color = accent if arm == "patched" else pal.faded
        corners = staircase(steps[arm])
        area = [(0.0, 0.0), *corners, (TIME_LIMIT, 0.0)]
        body.append(
            f'<polygon points="{plot.points(area)}" fill="{color}" '
            f'fill-opacity="{FILL_OPACITY[arm]}" stroke="none"/>'
        )
        body.append(
            f'<polyline points="{plot.points(corners)}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    return body


FIGURE = Plot(left=52.0, top=14.0, width=572.0, height=230.0)
FIGURE_SIZE = (640.0, 286.0)
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12"'


def draw_figure(steps: dict[str, Steps], pal: Palette) -> str:
    p = FIGURE
    x0, y0 = p(0.0, 0.0)
    x1, y1 = p(TIME_LIMIT, NO_SOLUTION)
    body = [
        (
            f'<g fill="none" stroke="{pal.axis}" stroke-width="1">'
            f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/>'
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/></g>'
        ),
    ]
    labels = []
    for t in range(0, int(TIME_LIMIT) + 1, 100):
        x, _ = p(t, 0.0)
        body.append(
            f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + 4}" stroke="{pal.axis}"/>'
        )
        labels.append(
            f'<text x="{x:.1f}" y="{y0 + 17}" text-anchor="middle">{t}</text>'
        )
    for gap in (0.0, 1.0, 2.0):
        _, y = p(0.0, gap)
        body.append(
            f'<line x1="{x0 - 4}" y1="{y:.1f}" x2="{x0}" y2="{y:.1f}" stroke="{pal.axis}"/>'
        )
        labels.append(
            f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{gap:g}</text>'
        )
    labels.append(f'<text x="{x1}" y="{y0 + 34}" text-anchor="end">time (s)</text>')
    labels.append(
        f'<text transform="translate(14 {(y0 + y1) / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">primal gap (2: no solution)</text>'
    )
    body += curves(p, steps, pal, pal.accent, 2.0)
    # The legend, in the free middle of the plot, with each run's primal integral.
    lx, ly = p(140.0, 1.45)
    for i, (arm, name) in enumerate(
        (("patched", "with mip-heuristics"), ("vanilla", "HiGHS alone"))
    ):
        color = pal.accent if arm == "patched" else pal.faded
        y = ly + 20 * i
        body.append(
            f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{lx + 22:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        labels.append(
            f'<text x="{lx + 30:.1f}" y="{y + 4:.1f}">{name}: primal integral '
            f"{primal_integral(steps[arm]):.2f}</text>"
        )
    body.append(f'<g fill="{pal.text}" {FONT}>{"".join(labels)}</g>')
    return svg(*FIGURE_SIZE, f"Primal gap over time on {INSTANCE}", body)


def draw_mark(
    steps: dict[str, Steps], pal: Palette, accent: str, size: float, stroke: float
) -> str:
    """The two curves alone, on a square: the logo and the favicon."""
    pad = stroke
    plot = Plot(left=pad, top=pad, width=size - 2 * pad, height=size - 2 * pad)
    return svg(size, size, "mip-heuristics", curves(plot, steps, pal, accent, stroke))


CARD_SIZE = (1200, 627)
CARD_MARGIN = 60
SUPERSAMPLE = 4


def draw_card(steps: dict[str, Steps], pal: Palette) -> "Image.Image":
    """The light figure's plot, without its text, on a white card."""
    from PIL import Image, ImageColor, ImageDraw

    s = SUPERSAMPLE
    w, h = CARD_SIZE[0] * s, CARD_SIZE[1] * s
    m = CARD_MARGIN * s
    plot = Plot(left=m, top=m, width=w - 2 * m, height=h - 2 * m)
    image = Image.new("RGB", (w, h), "#ffffff")
    draw = ImageDraw.Draw(image, "RGBA")
    x0, y0 = plot(0.0, 0.0)
    x1, y1 = plot(TIME_LIMIT, NO_SOLUTION)
    draw.line([(x0, y1), (x0, y0), (x1, y0)], fill=pal.axis, width=2 * s)
    for arm in ARMS:
        rgb = ImageColor.getrgb(pal.accent if arm == "patched" else pal.faded)
        corners = [plot(t, g) for t, g in staircase(steps[arm])]
        area = [plot(0.0, 0.0), *corners, plot(TIME_LIMIT, 0.0)]
        draw.polygon(area, fill=(*rgb, round(255 * FILL_OPACITY[arm])))
        draw.line(corners, fill=rgb, width=5 * s, joint="curve")
    return image.resize(CARD_SIZE, Image.Resampling.LANCZOS)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        files = [a for a in sys.argv[2:] if a != "--write"]
        if not files:
            sys.exit("usage: make_figure.py check [--write] FILE...")
        sys.exit(check_alt(files, "--write" in sys.argv[2:]))
    steps = read_steps()
    for arm in ARMS:
        print(f"{arm}: primal integral {primal_integral(steps[arm]):.3f}")
    for mode, pal in (("light", LIGHT), ("dark", DARK)):
        (HERE / f"primal-gap-{mode}.svg").write_text(draw_figure(steps, pal))
        (HERE / f"logo-{mode}.svg").write_text(
            draw_mark(steps, pal, pal.accent, 64.0, 4.0)
        )
    (HERE / "favicon.svg").write_text(
        draw_mark(steps, LIGHT, FAVICON_ACCENT, 32.0, 5.0)
    )
    draw_card(steps, LIGHT).save(HERE / "primal-gap-card.png", optimize=True)


if __name__ == "__main__":
    main()

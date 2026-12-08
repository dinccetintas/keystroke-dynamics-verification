"""Report figures, drawn from numbers already committed (no model is fitted or scored here).

Evaluation numbers come from ``docs/report/tables/`` (written once by ``make eval``, decision 019);
the ROC curves from the delivered ``outputs/scores/*_scores.csv`` files.
Development-CV numbers are the logged 10-fold means of decision 018 (verifier ladder) and the
encoder entries of ``docs/experiments.md``; they are copied below with their source.

Writes hand-written SVGs (no plotting dependency) to ``docs/report/figures/``:
``pipeline.svg``, ``roc.svg``, ``dev_ladder.svg``, ``subjects.svg``, ``robustness.svg`` and
``d9_k200.svg``.
It also re-sets the type of ``d9_distances.svg`` (drawn by ``scripts/d9_figure.py``) to the
report's figure font; its data and geometry are left untouched.

Print scale: every figure's width is ``TEXT_PX`` times the fraction of the 180 mm text width it is
placed at, so one SVG pixel always prints as 0.25 mm and a font size of 10 prints at 7.1 pt.
Titles live in the report captions, not inside the figures.
"""

import math
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_curve

TABLES = Path("docs") / "report" / "tables"
SCORES = Path("outputs") / "scores"
OUT = Path("docs") / "report" / "figures"
POOLED = "pooled (one global threshold)"

TEXT, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e5e5e5", "#bdbdbd", "#ffffff"
FINAL, BASE, A0, A3 = "#257de0", "#8c8c8c", "#f47230", "#00b894"
FINAL_TINT, NEUTRAL_TINT = "#e8f1fc", "#f4f4f4"
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"

# 180 mm of text width = 720 px, so 1 px = 0.25 mm in print. Sizes in px; print size in pt.
TEXT_PX = 720
FS_TICK = 9.5  # 6.7 pt: tick labels, secondary notes
FS = 10  # 7.1 pt: labels and values
FS_HEAD = 10.5  # 7.4 pt: facet and box headings
FS_LETTER = 11.5  # 8.2 pt: panel letters

# Development CV, pooled AUC, 10-fold means (decision 018; docs/experiments.md "d7", "linear").
DEV = [  # (label, k = 10, k = 200, colour, group)
    ("Baseline: scaled Manhattan", 0.7924, 0.9150, BASE, 0),
    ("A0: GRU, CMU only", 0.775, 0.915, A0, 1),
    ("A3: GRU + Part 1", 0.843, 0.943, A3, 1),
    ("E1, mean distance (V0)", 0.8607, 0.9436, FINAL, 2),
    ("E1 + nearest attempt (V1b)", 0.8603, 0.9664, FINAL, 2),
]

# Text constants for the per-subject figure (subject analysis, docs/report/report.md).
SPEARMAN = "+0.78"
HARDEST_RANGE = "1.9–2.2 s"


def width(fraction: float) -> int:
    """SVG width for a figure placed at ``fraction`` of the text width (keeps 1 px = 0.25 mm)."""
    return round(TEXT_PX * fraction)


def svg(w: int, h: int, body: list[str], title: str) -> str:
    """Wrap SVG elements in a document with a white surface and an accessible title."""
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}" role="img">'
        f"<title>{title}</title>"
        f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>'
    )
    return head + "".join(body) + "</svg>"


def text(x, y, s, size=FS, fill=TEXT, anchor="start", weight="normal", extra="") -> str:
    """One text element."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{extra}>{s}</text>'
    )


def letter(x, y, s) -> str:
    """Panel letter, Nature style (bold lower case)."""
    return text(x, y, s, FS_LETTER, weight="bold")


def line(x1, y1, x2, y2, stroke=GRID, w=1, extra="") -> str:
    """One line element."""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{w}" stroke-linecap="round"{extra}/>'
    )


def dot(x, y, fill, r=4, hollow=False, opacity=1.0) -> str:
    """Marker with a surface ring so overlapping marks stay separable."""
    inner = SURFACE if hollow else fill
    op = f' opacity="{opacity}"' if opacity < 1 else ""
    ring = (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 1.5}" fill="{SURFACE}"{op}/>'
        if not hollow
        else ""
    )
    return ring + (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{inner}" stroke="{fill}" '
        f'stroke-width="{1.5 if hollow else 0}"{op}/>'
    )


def arrow(x1, y1, x2, y2, colour=MUTED) -> str:
    """Straight arrow with a small filled head at (x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    bx, by = x2 - 5 * ux, y2 - 5 * uy
    px, py = -uy * 3, ux * 3
    return line(x1, y1, bx, by, colour, 1.2) + (
        f'<path d="M{x2:.1f},{y2:.1f} L{bx + px:.1f},{by + py:.1f} '
        f'L{bx - px:.1f},{by - py:.1f} Z" fill="{colour}"/>'
    )


def box(x, y, w, h, lines, fill=SURFACE, stroke=AXIS, head_weight="600") -> list[str]:
    """Draw a rounded box with a heading line and muted sub-lines, centred."""
    out = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="4" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1"/>'
    ]
    n = len(lines)
    first = y + h / 2 - (n - 1) * 6 + 3.5
    for i, s in enumerate(lines):
        if i == 0:
            out.append(text(x + w / 2, first, s, FS, anchor="middle", weight=head_weight))
        else:
            out.append(text(x + w / 2, first + i * 12, s, FS_TICK, MUTED, "middle"))
    return out


def scale(lo, hi, a, b):
    """Linear map from data [lo, hi] to pixels [a, b]."""
    return lambda v: a + (v - lo) / (hi - lo) * (b - a)


def pipeline() -> str:
    """Draw the approach as four stages: data, embedding, verifier, evaluation."""
    w = width(1.0)
    cw, gap, x0, head_y, top = 168, 16, 2, 4, 34
    bh, vgap = 38, 12
    cols = [
        ("1", "Data and split"),
        ("2", "Embedding, fitted on dev"),
        ("3", "Verifier, per user"),
        ("4", "Choose, freeze, evaluate"),
    ]
    xs = [x0 + i * (cw + gap) for i in range(4)]
    ys = [top + r * (bh + vgap) for r in range(4)]
    body: list[str] = []
    for (num, title), x in zip(cols, xs, strict=True):
        body.append(f'<circle cx="{x + 9}" cy="{head_y + 12}" r="8.5" fill="{TEXT}"/>')
        body.append(text(x + 9, head_y + 15.5, num, FS, SURFACE, "middle", "bold"))
        body.append(text(x + 23, head_y + 16, title, FS_HEAD, weight="600"))
    for x in xs[:-1]:
        body.append(arrow(x + cw + 2, head_y + 12, x + cw + gap - 2, head_y + 12, TEXT))

    def chain(x, rows, fill=SURFACE, stroke=AXIS, colour=MUTED):
        for r, lines in rows:
            body.extend(box(x, ys[r], cw, bh, lines, fill, stroke))
        for (r1, _), (r2, _) in zip(rows, rows[1:], strict=False):
            body.append(arrow(x + cw / 2, ys[r1] + bh + 1, x + cw / 2, ys[r2] - 1, colour))

    # 1. Data: CMU, the brief's split, and the Part 1 data.
    x = xs[0]
    body.extend(
        box(x, ys[0], cw, bh, ("CMU benchmark", "51 people × 400 attempts", "one password"))
    )
    half = (cw - 8) / 2
    body.extend(box(x, ys[1], half, bh, ("34 dev people", "fit and choose"), FINAL_TINT, FINAL))
    body.extend(box(x + half + 8, ys[1], half, bh, ("17 eval people", "locked")))
    body.append(arrow(x + half / 2, ys[0] + bh + 1, x + half / 2, ys[1] - 1))
    body.append(arrow(x + cw - half / 2, ys[0] + bh + 1, x + cw - half / 2, ys[1] - 1))
    body.extend(
        box(
            x,
            ys[2],
            cw,
            bh,
            ("Part 1: Aalto, CA-159", "15,462 + 124 typists, raw events", "one parser for all"),
        )
    )
    body.extend(
        box(
            x,
            ys[3],
            cw,
            bh,
            ("Pre-trained GRU", "matched E1, did not beat it", "tested, not kept"),
            NEUTRAL_TINT,
        )
    )
    body.append(arrow(x + cw / 2, ys[2] + bh + 1, x + cw / 2, ys[3] - 1))
    # 2. Embedding E1, fitted once on the development people.
    chain(
        xs[1],
        [
            (0, ("19 timings", "10 key holds + 9 flights")),
            (1, ("Standardise", "per position")),
            (2, ("WCCN", "shrink each person's", "own variation")),
            (3, ("Unit length", "drop overall size")),
        ],
        FINAL_TINT,
        FINAL,
        FINAL,
    )
    # 3. Verifier V1b for one user.
    x = xs[2]
    chain(
        x,
        [
            (0, ("Enrol k attempts", "k = 10 or 200, stored", "as embeddings")),
            (1, ("New login attempt", "embedded the same way")),
            (2, ("Nearest stored attempt", "score = − distance")),
        ],
    )
    body.extend(box(x, ys[3], half, bh, ("Accept", "≥ threshold"), FINAL_TINT, FINAL))
    body.extend(box(x + half + 8, ys[3], half, bh, ("Second factor", "&lt; threshold")))
    body.append(arrow(x + half / 2, ys[2] + bh + 1, x + half / 2, ys[3] - 1))
    body.append(arrow(x + cw - half / 2, ys[2] + bh + 1, x + cw - half / 2, ys[3] - 1))
    # 4. Model selection on development folds, then one evaluation run.
    chain(
        xs[3],
        [
            (0, ("10 development folds", "17 train / 17 validate")),
            (1, ("Keep a change only if", "+0.011 AUC in 8 of 10 folds")),
            (2, ("Freeze and tag", "system and thresholds")),
            (3, ("One run on 17 new people", "AUC, FPR@TPR95, FNR@TNR99", "bootstrap 95% CIs")),
        ],
    )
    return svg(w, ys[3] + bh + 4, body, "The approach in four stages")


def roc() -> str:
    """Plot ROC curves of the delivered score files, FPR on a log axis, with both operating points.

    Curves come from ``outputs/scores/{baseline,final}_scores.csv`` (the brief's scores.csv files);
    hollow markers are the thresholds frozen before the run (``thresholds_realised.csv``).
    """
    frozen = pd.read_csv(TABLES / "thresholds_realised.csv")
    w = width(1.0)
    left, top, pw, ph, gap = 44, 26, 280, 190, 76
    lo = 1e-3
    y = scale(0.0, 1.0, top + ph, top)
    body: list[str] = []
    models = (("baseline", BASE, "Baseline"), ("final", FINAL, "Final"))
    curves = {m: pd.read_csv(SCORES / f"{m}_scores.csv") for m, _, _ in models}
    for j, k in enumerate((10, 200)):
        ox = left + j * (pw + gap)
        lx = scale(math.log10(lo), 0.0, ox, ox + pw)

        def x(v, lx=lx):
            return lx(math.log10(max(v, lo)))

        body.append(letter(ox - 40, 11, "ab"[j]))
        body.append(text(ox, 11, f"k = {k} enrolment attempts", FS_HEAD, weight="600"))
        for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
            body.append(line(ox, y(v), ox + pw, y(v), GRID))
            body.append(text(ox - 5, y(v) + 3.5, f"{v:.1f}", FS_TICK, MUTED, "end"))
        for v, lab in ((0.001, "0.1%"), (0.01, "1%"), (0.1, "10%"), (1.0, "100%")):
            body.append(line(x(v), top, x(v), top + ph, GRID))
            body.append(text(x(v), top + ph + 13, lab, FS_TICK, MUTED, "middle"))
        body.append(
            text(
                ox + pw / 2,
                top + ph + 27,
                "Impostors accepted (FPR, log scale)",
                FS,
                MUTED,
                "middle",
            )
        )
        if j == 0:
            cy = top + ph / 2
            rot = f' transform="rotate(-90 {ox - 30} {cy})"'
            body.append(text(ox - 30, cy, "Genuine accepted (TPR)", FS, MUTED, "middle", extra=rot))
        # The two operating points of the brief.
        body.append(line(x(0.01), top, x(0.01), top + ph, MUTED, 1, ' stroke-dasharray="3,3"'))
        body.append(text(x(0.01), top - 4, "security point", FS_TICK, MUTED, "middle"))
        body.append(line(ox, y(0.95), ox + pw, y(0.95), MUTED, 1, ' stroke-dasharray="3,3"'))
        body.append(text(ox + pw + 4, y(0.95) + 3, "usability", FS_TICK, MUTED))
        body.append(text(ox + pw + 4, y(0.95) + 14, "point", FS_TICK, MUTED))
        for name, colour, label in models:
            g = curves[name].query("enroll_k == @k")
            fpr, tpr, _ = roc_curve(g.label, g.score)
            pts = [(f, t) for f, t in zip(fpr, tpr, strict=True) if f >= lo]
            pts = [(lo, tpr[fpr <= lo].max() if (fpr <= lo).any() else 0.0), *pts]
            path = " ".join(
                f"{'M' if i == 0 else 'L'}{x(f):.1f},{y(t):.1f}" for i, (f, t) in enumerate(pts)
            )
            body.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.8"/>')
            auc = pd.read_csv(TABLES / f"{name}_intervals.csv").query(
                "metric == 'auc' and enroll_k == @k"
            )
            lgx, rows = (ox + 8, (0.85, 0.76, 0.67)) if j == 0 else (ox + 150, (0.30, 0.18, 0.06))
            ly = y(rows[0] if name == "final" else rows[1])
            body.append(line(lgx, ly - 3.5, lgx + 16, ly - 3.5, colour, 2))
            body.append(text(lgx + 20, ly, f"{label}, AUC {auc.estimate.iloc[0]:.3f}", FS))
        for r in frozen.query("enroll_k == @k").itertuples():
            body.append(dot(x(r.fpr), y(r.tpr), FINAL, 3.2, hollow=True))
        body.append(dot(lgx + 8, y(rows[2]) - 3.5, FINAL, 3.2, hollow=True))
        body.append(text(lgx + 20, y(rows[2]), "Final, frozen thresholds", FS))
    return svg(w, top + ph + 32, body, "ROC curves on the 17 evaluation people")


def dev_ladder() -> str:
    """Development CV: each step's pooled AUC at both k, in the order they were tried."""
    w = width(0.70)
    lo, hi = 0.70, 1.0
    left, pw, top, rh, sep = 160, 290, 26, 20, 7
    x = scale(lo, hi, left, left + pw)
    ys, y = [], top + 10
    for i, row in enumerate(DEV):
        if i and row[4] != DEV[i - 1][4]:
            y += sep
        ys.append(y)
        y += rh
    bottom = ys[-1] + 10
    body: list[str] = []
    # Key, drawn with the marks themselves.
    kx = left + pw - 112
    body.append(dot(kx, 10, MUTED, 3.5, hollow=True))
    body.append(text(kx + 7, 13.5, "k = 10", FS))
    body.append(dot(kx + 58, 10, MUTED, 3.5))
    body.append(text(kx + 65, 13.5, "k = 200", FS))
    for v in (0.7, 0.8, 0.9, 1.0):
        body.append(line(x(v), top, x(v), bottom, GRID))
        body.append(text(x(v), bottom + 12, f"{v:.1f}", FS_TICK, MUTED, "middle"))
    body.append(text(left + pw / 2, bottom + 25, "Pooled AUC, development CV", FS, MUTED, "middle"))
    for v in DEV[0][1:3]:  # baseline reference at both k
        body.append(line(x(v), top, x(v), bottom, AXIS))
    for (label, k10, k200, colour, _), y in zip(DEV, ys, strict=True):
        final = "V1b" in label
        body.append(text(0, y + 3.5, label, FS, weight="600" if final else "normal"))
        body.append(line(x(k10), y, x(k200), y, colour, 2))
        body.append(dot(x(k10), y, colour, 3.5, hollow=True))
        body.append(dot(x(k200), y, colour, 3.5))
        body.append(text(x(k10) - 7, y + 3.5, f"{k10:.3f}", FS_TICK, MUTED, "end"))
        body.append(text(x(k200) + 7, y + 3.5, f"{k200:.3f}", FS_TICK, MUTED))
    return svg(w, bottom + 30, body, "Development ladder")


def subjects() -> str:
    """Per-subject AUC at k = 200 against typing time; baseline to final per person."""
    t = pd.read_csv(TABLES / "subject_analysis.csv").query("enroll_k == 200")
    hardest = set(t.nsmallest(5, "auc_final").subject)
    w = width(0.60)
    left, top, pw, ph = 30, 22, w - 30 - 8, 196
    x = scale(1.8, 5.2, left, left + pw)
    y = scale(0.55, 1.0, top + ph, top)
    body = [text(0, 10, "Per-person AUC, k = 200", FS, MUTED)]
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        body.append(line(left, y(v), left + pw, y(v), GRID))
        body.append(text(left - 5, y(v) + 3.5, f"{v:.1f}", FS_TICK, MUTED, "end"))
    for v in (2, 3, 4, 5):
        body.append(text(x(v), top + ph + 13, f"{v}", FS_TICK, MUTED, "middle"))
    body.append(
        text(
            left + pw / 2,
            top + ph + 27,
            "Median time to type the password at enrolment (s)",
            FS,
            MUTED,
            "middle",
        )
    )
    # Draw the other people first, faded, then the five hardest on top.
    order = sorted(t.itertuples(), key=lambda r: r.subject in hardest)
    for r in order:
        hard = r.subject in hardest
        op = 1.0 if hard else 0.4
        xs = x(r.enrol_total_s)
        body.append(line(xs, y(r.auc_baseline), xs, y(r.auc_final), MUTED if hard else AXIS, 1.2))
        body.append(dot(xs, y(r.auc_baseline), BASE, 3.2, opacity=op))
        body.append(dot(xs, y(r.auc_final), FINAL, 3.2, opacity=op))
    s032 = t.set_index("subject").loc["s032"]
    body.append(text(x(s032.enrol_total_s) + 7, y(s032.auc_final) + 3.5, "s032", FS_TICK, MUTED))
    # Annotation for the five hardest, with a leader to their cluster.
    ax, ay = x(2.55), y(0.80)
    body.append(line(x(2.17), y(0.885), ax - 3, ay - 6, MUTED, 0.8))
    body.append(text(ax, ay - 2, "Five hardest people (dark):", FS))
    body.append(text(ax, ay + 10, f"all type it in {HARDEST_RANGE}", FS))
    body.append(text(ax, y(0.68), f"Spearman, final {SPEARMAN} (baseline +0.75)", FS))
    # Key.
    kx, ky = left + pw - 128, top + ph - 14
    body.append(dot(kx, ky, BASE, 3.2))
    body.append(text(kx + 7, ky + 3.5, "Baseline", FS))
    body.append(dot(kx + 62, ky, FINAL, 3.2))
    body.append(text(kx + 69, ky + 3.5, "Final", FS))
    return svg(w, top + ph + 32, body, "Per-subject AUC against typing time")


def robustness() -> str:
    """Plot evaluation pooled AUC (mean over k, 3 draws) as test timings degrade."""
    r = pd.read_csv(TABLES / "robustness.csv").query("view == @POOLED")
    curves = r.groupby(["model", "axis", "level"])["auc"].mean()
    clean = {}
    for name in ("baseline", "final"):
        m = pd.read_csv(TABLES / f"{name}_metrics.csv")
        clean[name] = m[m.view == POOLED].auc.mean()
    panels = [
        (
            "a",
            "missing",
            "Timings missing (%)",
            [0, 0.1, 0.2, 0.3, 0.5],
            lambda v: f"{v * 100:.0f}",
        ),
        (
            "b",
            "noise",
            "Clock noise, s.d. (ms)",
            [0, 0.005, 0.01, 0.02, 0.04],
            lambda v: f"{v * 1000:.0f}",
        ),
    ]
    w = width(0.70)
    left, top, pw, ph, gap = 30, 24, 196, 150, 50
    y = scale(0.6, 0.95, top + ph, top)
    body: list[str] = []
    for j, (tag, axis, xlabel, levels, fmt) in enumerate(panels):
        ox = left + j * (pw + gap)
        x = scale(levels[0], levels[-1], ox, ox + pw)
        body.append(letter(ox - left if j == 0 else ox - 26, 11, tag))
        body.append(text(ox - 12 if j == 0 else ox, 11, "Pooled AUC", FS, MUTED))
        for v in (0.6, 0.7, 0.8, 0.9):
            body.append(line(ox, y(v), ox + pw, y(v), GRID))
            body.append(text(ox - 5, y(v) + 3.5, f"{v:.1f}", FS_TICK, MUTED, "end"))
        for v in levels:
            body.append(text(x(v), top + ph + 13, fmt(v), FS_TICK, MUTED, "middle"))
        body.append(text(ox + pw / 2, top + ph + 27, xlabel, FS, MUTED, "middle"))
        ends = {}
        for name, colour in (("baseline", BASE), ("final", FINAL)):
            pts = [(v, clean[name] if v == 0 else curves[(name, axis, v)]) for v in levels]
            path = " ".join(
                f"{'M' if i == 0 else 'L'}{x(v):.1f},{y(a):.1f}" for i, (v, a) in enumerate(pts)
            )
            body.append(
                f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2" '
                f'stroke-linejoin="round"/>'
            )
            body += [dot(x(v), y(a), colour, 3.2) for v, a in pts]
            ends[name] = pts[-1][1]
            if j == 0:  # name each line once, at its clean start
                start = pts[0][1]
                dy = -8 if name == "final" else 13
                body.append(
                    text(x(0) + 4, y(start) + dy, "Final" if name == "final" else "Baseline", FS)
                )
        # End values; the higher one sits above its point, the lower one below.
        hi_name = max(ends, key=ends.get)
        for name, a in ends.items():
            dy = -6 if name == hi_name else 12
            body.append(text(x(levels[-1]) + 3, y(a) + dy, f"{a:.3f}", FS_TICK, MUTED))
        note = "Final falls below baseline" if axis == "missing" else "Final stays above baseline"
        body.append(text(ox + pw - 2, y(0.62), note, FS_TICK, MUTED, "end"))
    return svg(w, top + ph + 32, body, "Robustness to missing and noisy timings")


def retype_d9() -> None:
    """Set the d9 figure's text in the report font at print-legible sizes (typography only).

    The figure is placed at the full text width (910 px = 180 mm, so 1 px = 0.198 mm); sizes are
    raised so that the smallest text prints at about 6.7 pt. Data and geometry are not touched.
    Idempotent: a marker attribute on the root records that the file was already re-set.
    """
    path = OUT / "d9_distances.svg"
    s = path.read_text()
    if 'data-type="report"' in s:
        return
    sizes = {"10": "12", "11": "12", "12": "13", "15": "15"}
    s = s.replace('font-family="Helvetica, Arial, sans-serif"', f'font-family="{FONT}"', 1)
    s = re.sub(r'font-size="(\d+)"', lambda m: f'font-size="{sizes.get(m[1], m[1])}"', s)
    s = s.replace("<svg ", '<svg data-type="report" ', 1)
    path.write_text(s)


def restyle_d9() -> None:
    """Drop d9's in-figure title (the caption carries it) and recolour its two classes.

    Genuine and impostor were blue and orange, the colours of the final model and A0 elsewhere;
    they become violet and red (validated pair). The crop removes the two title lines above the
    panels; no data, path or axis is touched. Idempotent via a second marker attribute.
    """
    path = OUT / "d9_distances.svg"
    s = path.read_text()
    if 'data-style="report"' in s:
        return
    s = re.sub(r'<text x="60" y="(24|42)"[^>]*>.*?</text>', "", s)
    width, height = re.search(r'viewBox="0 0 (\d+) (\d+)"', s).groups()
    crop = 48
    s = s.replace(
        f'height="{height}" viewBox="0 0 {width} {height}"',
        f'height="{int(height) - crop}" viewBox="0 {crop} {width} {int(height) - crop}"',
        1,
    )
    s = s.replace("#257de0", "#6a4ce2").replace("#f47230", "#ec4647")
    s = s.replace("<svg ", '<svg data-style="report" ', 1)
    path.write_text(s)


def d9_k200() -> None:
    """Write ``d9_k200.svg``: the k = 200 row of the d9 figure, for the report's page budget.

    A crop of the restyled d9 file (viewBox only) with the three column titles repeated above
    the row; the k = 10 row stays in ``d9_distances.svg``. No data or geometry changes.
    """
    s = (OUT / "d9_distances.svg").read_text()
    width = re.search(r'viewBox="0 \d+ (\d+) (\d+)"', s).group(1)
    top, bottom = 268, 500
    titles = re.findall(r'<text x="\d+" y="62"[^>]*>[^<]*</text>', s)
    moved = "".join(t.replace('y="62"', 'y="284"') for t in titles)
    s = re.sub(
        r'width="\d+" height="\d+" viewBox="[^"]*"',
        f'width="{width}" height="{bottom - top}" viewBox="0 {top} {width} {bottom - top}"',
        s,
        count=1,
    )
    s = s.replace("</svg>", moved + "</svg>")
    s = s.replace("E1, carried (WCCN)", "E1 (WCCN)")
    s = re.sub(r"<text[^>]*>x axis cut[^<]*</text>", "", s)
    s = re.sub(r"<text[^>]*>k = 200</text>", "", s)
    (OUT / "d9_k200.svg").write_text(s)


def main() -> None:
    """Write every figure."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (
        ("pipeline", pipeline),
        ("roc", roc),
        ("dev_ladder", dev_ladder),
        ("subjects", subjects),
        ("robustness", robustness),
    ):
        (OUT / f"{name}.svg").write_text(make() + "\n")
        print(f"wrote {OUT / name}.svg")
    retype_d9()
    restyle_d9()
    d9_k200()
    print(f"re-set type in {OUT / 'd9_distances.svg'}")


if __name__ == "__main__":
    main()

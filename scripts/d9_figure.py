"""D9: genuine against impostor distance distributions, baseline beside the encoders (dev only).

Reads scores already saved by D7 and the encoder choice (``outputs/d7/scores/``): no model is
trained or refitted. Repeat 0 of the development CV (both halves) puts each of the 34
development subjects in a validation half exactly once, scored by a model that never saw them.
Panels: rows k = 10 and k = 200; columns the baseline (scaled Manhattan on the 31 raw
features), E1 (the carried model, WCCN; mean Euclidean on the embedding) and A3 (seed 100;
same scorer). Distance is minus the score. Each curve is a density histogram normalised to its
own area (impostor trials outnumber genuine ones), drawn as a step line; the x axis is shared
within a column (same units) and cut at the column's 99th percentile (values beyond
it are left out of the drawing, not of the normalisation).

Writes ``docs/report/figures/d9_distances.svg`` (hand-written SVG: no plotting dependency) and
appends a table view (medians, overlap, pooled AUC) to ``docs/experiments.md``. The two halves were
scored by different models, so AUC and overlap are computed per half and averaged (decision 001:
scores of different halves are never pooled into a metric); the histograms pool them, as a picture.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from d7_intervals import score_path  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.eval.compare import POOLED  # noqa: E402

FIGURE = Path("docs") / "report" / "figures" / "d9_distances.svg"
MODELS = {  # column title: (arm, seed)
    "Baseline (scaled Manhattan)": ("baseline", None),
    "E1, carried (WCCN)": ("e1", None),
    "A3 (GRU, pre-trained), seed 100": ("a3", 100),
}
TAGS = ("r0h0", "r0h1")
KS = (10, 200)
BINS = 60
CUT = 99  # percentile of all distances in a column where its x axis ends
COLOURS = {1: "#257de0", 0: "#f47230"}  # genuine, impostor (validated pair; labels carry identity)
NAMES = {1: "genuine", 0: "impostor"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
PANEL_W, PANEL_H, LEFT, TOP, GAP_X, GAP_Y = 250, 150, 60, 70, 40, 70


def load(arm: str, seed: int | None) -> pd.DataFrame:
    """Scores of one arm on repeat 0 (both halves), with distance = -score."""
    frame = pd.concat([pd.read_parquet(score_path(arm, seed, t)).assign(tag=t) for t in TAGS])
    return frame.assign(distance=-frame["score"])


def pooled_auc(frame: pd.DataFrame, k: int) -> float:
    """Pooled AUC of one k on one validation half (one model, one global threshold)."""
    rows = evaluate(frame.drop(columns=["distance", "tag"]))
    return float(rows[(rows["view"] == POOLED) & (rows["enroll_k"] == k)]["auc"].iloc[0])


def overlap(genuine: np.ndarray, impostor: np.ndarray, edges: np.ndarray) -> float:
    """Shared area of the two normalised histograms (0 = separated, 1 = identical)."""
    g = np.histogram(genuine, edges)[0] / len(genuine)  # shares of all trials, as drawn
    i = np.histogram(impostor, edges)[0] / len(impostor)
    return float(np.minimum(g, i).sum())


def nice_ticks(low: float, high: float) -> np.ndarray:
    """Four or five round tick values inside ``[low, high]``."""
    raw = (high - low) / 4
    step = 10 ** np.floor(np.log10(raw))
    step *= next(m for m in (1, 2, 2.5, 5, 10) if m * step >= raw)
    return np.arange(np.ceil(low / step) * step, high + 1e-9, step).round(10)


def step_path(density: np.ndarray, edges: np.ndarray, x, y) -> str:
    """SVG path of a step histogram."""
    points = [(x(edges[0]), y(0))]
    for value, a, b in zip(density, edges[:-1], edges[1:], strict=True):
        points += [(x(a), y(value)), (x(b), y(value))]
    points.append((x(edges[-1]), y(0)))
    return "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in points)


def panel(frame, k, edges, ox, oy, show_labels) -> tuple[list[str], dict]:
    """SVG elements of one panel and its table-view numbers."""
    part = frame[frame["enroll_k"] == k]
    data = {label: part.loc[part["label"] == label, "distance"].to_numpy() for label in (1, 0)}
    width = edges[1] - edges[0]
    density = {label: np.histogram(v, edges)[0] / (len(v) * width) for label, v in data.items()}
    top = max(d.max() for d in density.values()) * 1.3  # headroom for the annotation

    def x(v):
        return ox + (v - edges[0]) / (edges[-1] - edges[0]) * PANEL_W

    def y(v):
        return oy + PANEL_H - v / top * PANEL_H

    out = [
        f'<line x1="{ox}" y1="{oy + PANEL_H}" x2="{ox + PANEL_W}" y2="{oy + PANEL_H}" '
        f'stroke="{MUTED}" stroke-width="1"/>'
    ]
    for tick in nice_ticks(edges[0], edges[-1]):
        out.append(f'<line x1="{x(tick):.1f}" y1="{oy}" x2="{x(tick):.1f}" y2="{oy + PANEL_H}" '
                   f'stroke="{GRID}" stroke-width="1"/>')  # fmt: skip
        out.append(f'<text x="{x(tick):.1f}" y="{oy + PANEL_H + 14}" font-size="10" '
                   f'fill="{MUTED}" text-anchor="middle">{tick:g}</text>')  # fmt: skip
    for label in (0, 1):  # impostor first, genuine drawn on top
        path = step_path(density[label], edges, x, y)
        out.append(
            f'<path d="{path} Z" fill="{COLOURS[label]}" fill-opacity="0.12" stroke="none"/>'
        )
        out.append(f'<path d="{path}" fill="none" stroke="{COLOURS[label]}" stroke-width="2" '
                   f'stroke-linejoin="round"/>')  # fmt: skip
    if show_labels:
        for label in (1, 0):
            peak = edges[np.argmax(density[label])] + (edges[1] - edges[0]) / 2
            anchor = "end" if label == 1 else "start"
            dx = -6 if label == 1 else 6
            out.append(
                f'<text x="{x(peak) + dx:.1f}" y="{y(density[label].max()) + 4:.1f}" '
                f'font-size="11" fill="{TEXT}" text-anchor="{anchor}">{NAMES[label]}</text>'
            )
    # Decision 001: scores of different halves (different models) are never pooled into a metric.
    halves = [part[part["tag"] == t] for t in TAGS]
    auc = float(np.mean([pooled_auc(h, k) for h in halves]))
    shared = float(np.mean([overlap(h.loc[h["label"] == 1, "distance"].to_numpy(),
                                    h.loc[h["label"] == 0, "distance"].to_numpy(), edges)
                            for h in halves]))  # fmt: skip
    out.append(f'<text x="{ox + PANEL_W - 4}" y="{oy + 14}" font-size="11" fill="{TEXT}" '
               f'text-anchor="end">AUC {auc:.3f} · overlap {shared:.2f}</text>')  # fmt: skip
    stats = {
        "genuine median": float(np.median(data[1])),
        "impostor median": float(np.median(data[0])),
        "overlap": shared,
        "pooled AUC": auc,
        "genuine n": len(data[1]),
        "impostor n": len(data[0]),
    }
    return out, stats


def main() -> None:
    """Draw the figure, write it and log the table view."""
    frames = {title: load(*arm) for title, arm in MODELS.items()}
    width = LEFT + len(MODELS) * PANEL_W + (len(MODELS) - 1) * GAP_X + 20
    height = TOP + len(KS) * PANEL_H + (len(KS) - 1) * GAP_Y + 86
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" role="img" '
        'aria-label="Genuine and impostor distance distributions for the baseline, E1 and A3">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{LEFT}" y="24" font-size="15" fill="{TEXT}" font-weight="bold">'
        "Distance of a test attempt to its claimed template: genuine against impostor</text>",
        f'<text x="{LEFT}" y="42" font-size="11" fill="{MUTED}">Development subjects (34, each '
        "in a validation half once: CV repeat 0), scored by models that never saw them. Each curve "
        "is normalised to its own area; AUC and overlap: mean of the two halves.</text>",
    ]
    rows = []
    for c, (title, frame) in enumerate(frames.items()):
        ox = LEFT + c * (PANEL_W + GAP_X)
        upper = float(np.quantile(frame["distance"], CUT / 100))
        edges = np.linspace(float(frame["distance"].min()), upper, BINS + 1)
        svg.append(f'<text x="{ox}" y="{TOP - 8}" font-size="12" fill="{TEXT}" '
                   f'font-weight="bold">{title}</text>')  # fmt: skip
        for r, k in enumerate(KS):
            oy = TOP + r * (PANEL_H + GAP_Y)
            parts, stats = panel(frame, k, edges, ox, oy, show_labels=(c == 1 and r == 0))
            svg += parts
            if c == 0:
                svg.append(f'<text x="{ox - 44}" y="{oy + PANEL_H / 2}" font-size="12" '
                           f'fill="{TEXT}">k = {k}</text>')  # fmt: skip
            svg.append(f'<text x="{ox + PANEL_W / 2}" y="{oy + PANEL_H + 30}" font-size="10" '
                       f'fill="{MUTED}" text-anchor="middle">distance</text>')  # fmt: skip
            rows.append({"model": title, "k": k, **stats})
    ly = height - 34
    for i, label in enumerate((1, 0)):
        lx = LEFT + i * 150
        svg.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 22}" y2="{ly - 4}" '
                   f'stroke="{COLOURS[label]}" stroke-width="2"/>')  # fmt: skip
        svg.append(f'<text x="{lx + 28}" y="{ly}" font-size="11" fill="{TEXT}">'
                   f"{NAMES[label]} attempts</text>")  # fmt: skip
    svg.append(f'<text x="{LEFT}" y="{ly + 20}" font-size="10" fill="{MUTED}">x axis cut at '
               f"each column's {CUT:g}th percentile (the rest is left out, not stacked at the "
               "edge); units differ between the baseline and the encoders.</text>")  # fmt: skip
    svg.append("</svg>")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text("\n".join(svg) + "\n")

    table = pd.DataFrame(rows)
    lines = [
        f"## d9 — genuine against impostor distances, figure ({date.today()}, commit "
        f"`{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d9_figure.py`. Saved scores only (no training): CV"
        " repeat 0, both halves (34 development subjects, each once); A3 seed 100. Figure:"
        f" `{FIGURE}`. Table view of the figure:",
        "",
        "| model | k | genuine median | impostor median | overlap (mean of halves) |"
        " pooled AUC (mean of halves) | genuine n |"
        " impostor n |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row[0]} | {row[1]} | {row[2]:.4g} | {row[3]:.4g} | {row[4]:.2f} | {row[5]:.4f} "
            f"| {row[6]} | {row[7]} |"
        )
    entry = "\n".join(lines) + "\n"
    print(entry)
    if "--draft" in sys.argv:  # look at the figure before it is logged
        return
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()

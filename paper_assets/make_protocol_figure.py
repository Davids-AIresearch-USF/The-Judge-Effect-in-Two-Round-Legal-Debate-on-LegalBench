#!/usr/bin/env python3
from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


@dataclass(frozen=True)
class Box:
    xy: Tuple[float, float]
    wh: Tuple[float, float]
    text: str
    fc: str = "#f7f7f7"
    ec: str = "#333333"
    lw: float = 1.2
    fontsize: int = 9


def _wrap_for_box(text: str, *, max_chars: int) -> str:
    max_chars = max(12, int(max_chars))
    lines: list[str] = []
    for raw_line in (text or "").splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        lines.extend(textwrap.fill(raw_line, width=max_chars).splitlines())
    return "\n".join(lines).strip()


def _add_box(ax, box: Box, *, text_wrapped: str) -> Rectangle:
    x, y = box.xy
    w, h = box.wh
    rect = Rectangle((x, y), w, h, facecolor=box.fc, edgecolor=box.ec, linewidth=box.lw)
    ax.add_patch(rect)
    txt = ax.text(
        x + w / 2,
        y + h / 2,
        text_wrapped,
        ha="center",
        va="center",
        fontsize=box.fontsize,
        clip_on=True,
    )
    # Ensure text never renders outside its box (important for small columns).
    txt.set_clip_path(rect)
    return rect


def _arrow(
    ax,
    start,
    end,
    *,
    color="#333333",
    lw=1.2,
    rad=0.0,
    arrowstyle="-|>",
    zorder: float = 0.5,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    patch.set_zorder(zorder)
    ax.add_patch(patch)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a protocol diagram for the judge-effect paper.")
    p.add_argument("--out-dir", type=Path, default=Path("paper_assets/out"))
    p.add_argument("--basename", type=str, default="protocol_diagram")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Canvas in normalized coords.
    fig = plt.figure(figsize=(7.2, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Two vertical columns: NoJudge / Safeguard.
    col_w = 0.44
    gap = 0.04
    x0 = 0.04
    x1 = x0 + col_w + gap

    header_h = 0.10
    y_top = 0.82

    def _chars_for_width(box_w: float, fontsize: int) -> int:
        # Rough heuristic: characters per line ≈ width_points / (0.55*fontsize).
        width_points = box_w * fig.get_figwidth() * 72.0
        return int(width_points / max(6.0, 0.55 * float(fontsize)))

    def _draw(box: Box) -> Rectangle:
        wrapped = _wrap_for_box(box.text, max_chars=_chars_for_width(box.wh[0] * 0.92, box.fontsize))
        return _add_box(ax, box, text_wrapped=wrapped)

    _draw(
        Box(
            (x0, y_top),
            (col_w, header_h),
            "Advocates-Only (nojudge)\nA → B (prediction = B)",
            fc="#fff2cc",
            fontsize=10,
        )
    )
    _draw(
        Box(
            (x1, y_top),
            (col_w, header_h),
            "Safeguard Judge (safeguard)\nA → B → Judge-Neutral",
            fc="#e6ffe6",
            fontsize=10,
        )
    )

    # Round boxes.
    y_round1 = 0.56
    y_round2 = 0.29
    round_h = 0.18

    # NoJudge debate: two rounds, A then B.
    _draw(Box((x0, y_round1), (col_w, round_h), "Round 1:\nAdvocate-A → Advocate-B\n(2 turns)", fontsize=10))
    _draw(
        Box(
            (x0, y_round2),
            (col_w, round_h),
            "Round 2:\nAdvocate-A → Advocate-B\n(2 turns)\nFinal prediction: Advocate-B",
            fontsize=10,
        )
    )

    # Safeguard debate: two rounds, A then B then Judge.
    _draw(Box((x1, y_round1), (col_w, round_h), "Round 1:\nAdvocate-A → Advocate-B → Judge\n(3 turns)", fontsize=10))
    _draw(
        Box(
            (x1, y_round2),
            (col_w, round_h),
            "Round 2:\nAdvocate-A → Advocate-B → Judge\n(3 turns)\nFinal prediction: Judge verdict",
            fontsize=10,
        )
    )

    # Post-hoc evaluation boxes.
    y_metrics = 0.05
    metrics_h = 0.18
    metrics_w = 0.92
    metrics_x = 0.04
    _draw(
        Box(
            (metrics_x, y_metrics),
            (metrics_w, metrics_h),
            "Evaluation outputs stored per sample:\n"
            "1) Accuracy (both conditions)\n"
            "2) MDIA rubric (safeguard only)\n"
            "3) UniEval on final reasoning (both; co-primary)\n"
            "4) UniEval on debate summary (secondary)",
            fc="#f7f7f7",
            fontsize=9,
        )
    )

    # Visual arrows (high-level).
    for x in (x0, x1):
        _arrow(ax, (x + col_w / 2, y_top), (x + col_w / 2, y_round1 + round_h), rad=0.0)
        _arrow(ax, (x + col_w / 2, y_round1), (x + col_w / 2, y_round2 + round_h), rad=0.0)
        _arrow(ax, (x + col_w / 2, y_round2), (x + col_w / 2, y_metrics + metrics_h), rad=0.0)

    pdf_path = out_dir / f"{args.basename}.pdf"
    png_path = out_dir / f"{args.basename}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[ok] wrote {pdf_path} and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

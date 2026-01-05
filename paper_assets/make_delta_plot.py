#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt


DEFAULT_RESULTS_ROOT = Path("/storage3-ciber/daj3/legalbench_judge_effect_runs")
DEFAULT_TASKS = ["hearsay", "contracts"]
DEFAULT_SEEDS = [101, 102, 103]
DEFAULT_SETUPS = ["phi4", "llama4", "qwen25", "qwenA_phiB", "phiA_qwenB"]


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def _dedupe_latest_by_sample_index(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        idx = rec.get("sample_index")
        if idx is None:
            continue
        latest[str(idx)] = rec

    def _key(x: str) -> Any:
        return int(x) if x.isdigit() else x

    return [latest[k] for k in sorted(latest.keys(), key=_key)]


def _get_float(d: Dict[str, Any], *keys: str) -> Optional[float]:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    if isinstance(cur, (int, float)) and not (isinstance(cur, float) and (math.isnan(cur) or math.isinf(cur))):
        return float(cur)
    return None


def _mean(xs: List[float]) -> Optional[float]:
    return float(statistics.mean(xs)) if xs else None


def _stdev(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    if len(xs) < 2:
        return 0.0
    return float(statistics.stdev(xs))


@dataclass(frozen=True)
class RunSummary:
    acc: Optional[float]
    unieval_reason: Optional[float]


def _summarize_run(path: Path) -> RunSummary:
    rows = _dedupe_latest_by_sample_index(_iter_jsonl(path))
    if not rows:
        return RunSummary(acc=None, unieval_reason=None)
    accs: List[float] = []
    urs: List[float] = []
    for r in rows:
        cb = r.get("condition_b") if isinstance(r.get("condition_b"), dict) else {}
        a = cb.get("accuracy")
        if isinstance(a, (int, float)):
            accs.append(float(a))
        ur = _get_float(cb, "unieval_reasoning", "overall")
        if ur is not None:
            urs.append(ur)
    return RunSummary(acc=_mean(accs), unieval_reason=_mean(urs))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate delta plots for the judge-effect sweep.")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--out-dir", type=Path, default=Path("paper_assets/out"))
    p.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", type=str, default=",".join(str(x) for x in DEFAULT_SEEDS))
    p.add_argument("--setups", type=str, default=",".join(DEFAULT_SETUPS))
    p.add_argument("--basename", type=str, default="judge_effect_delta_plot")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    root: Path = args.results_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    setups = [x.strip() for x in args.setups.split(",") if x.strip()]

    # Collect per-seed paired deltas.
    # delta = safeguard - nojudge (paired by seed).
    deltas_acc: Dict[Tuple[str, str], List[float]] = {}
    deltas_uni: Dict[Tuple[str, str], List[float]] = {}

    for task in tasks:
        for setup in setups:
            tmp_uni: List[float] = []
            for seed in seeds:
                no_dir = root / "nojudge" / setup / f"seed{seed}" / task
                sg_dir = root / "safeguard" / setup / f"seed{seed}" / task

                no_path = no_dir / "results_unieval.jsonl"
                if not no_path.exists():
                    no_path = no_dir / "results.jsonl"

                sg_path = sg_dir / "results_unieval.jsonl"
                if not sg_path.exists():
                    sg_path = sg_dir / "results.jsonl"
                if not (no_path.exists() and sg_path.exists()):
                    continue
                no = _summarize_run(no_path)
                sg = _summarize_run(sg_path)
                if no.acc is not None and sg.acc is not None:
                    deltas_acc.setdefault((task, setup), []).append(sg.acc - no.acc)
                # UniEval deltas only if both exist (requires UniEval on both conditions).
                if no.unieval_reason is not None and sg.unieval_reason is not None:
                    tmp_uni.append(sg.unieval_reason - no.unieval_reason)

            # Only publish UniEval deltas once all seeds are available for this (task, setup).
            if len(tmp_uni) == len(seeds):
                deltas_uni[(task, setup)] = tmp_uni

    # Plot: 2 rows (tasks) x 2 cols (Δaccuracy, ΔUniEval(reason)) with error bars.
    fig, axes = plt.subplots(
        nrows=len(tasks),
        ncols=2,
        figsize=(7.2, 3.2 + 1.2 * max(0, len(tasks) - 1)),
        sharex=False,
    )
    if len(tasks) == 1:
        axes = [axes]  # type: ignore

    for row_idx, task in enumerate(tasks):
        ax_acc = axes[row_idx][0]
        ax_uni = axes[row_idx][1]

        xs = list(range(len(setups)))
        means_acc = []
        errs_acc = []
        for setup in setups:
            vals = deltas_acc.get((task, setup), [])
            means_acc.append(_mean(vals) or 0.0)
            errs_acc.append(_stdev(vals) or 0.0)

        ax_acc.bar(xs, means_acc, yerr=errs_acc, capsize=3, color="#4e79a7", alpha=0.9)
        ax_acc.axhline(0.0, color="#333333", linewidth=1.0)
        ax_acc.set_title(f"{task}: ΔAccuracy (safeguard - nojudge)", fontsize=10)
        ax_acc.set_xticks(xs)
        ax_acc.set_xticklabels(setups, rotation=25, ha="right", fontsize=8)
        ax_acc.set_ylabel("Δ accuracy", fontsize=9)
        ax_acc.grid(axis="y", linestyle=":", alpha=0.4)

        # UniEval panel: show deltas where available; mark missing setups as NA.
        available = [(task, setup) in deltas_uni for setup in setups]
        if not any(available):
            ax_uni.axis("off")
            ax_uni.text(
                0.5,
                0.5,
                "UniEval deltas pending\n(run UniEval on both conditions)",
                ha="center",
                va="center",
                fontsize=10,
            )
        else:
            means_uni = []
            errs_uni = []
            colors = []
            for is_avail, setup in zip(available, setups):
                vals = deltas_uni.get((task, setup), [])
                means_uni.append(_mean(vals) or 0.0)
                errs_uni.append(_stdev(vals) or 0.0)
                colors.append("#59a14f" if is_avail else "#c7c7c7")

            bars = ax_uni.bar(xs, means_uni, yerr=errs_uni, capsize=3, color=colors, alpha=0.9)
            for is_avail, bar in zip(available, bars):
                if not is_avail:
                    bar.set_hatch("//")
                    bar.set_edgecolor("#666666")
                    bar.set_linewidth(0.6)

            ax_uni.axhline(0.0, color="#333333", linewidth=1.0)
            ax_uni.set_title(f"{task}: ΔUniEval(reason) (safeguard - nojudge)", fontsize=10)
            ax_uni.set_xticks(xs)
            ax_uni.set_xticklabels(setups, rotation=25, ha="right", fontsize=8)
            ax_uni.set_ylabel("Δ UniEval", fontsize=9)
            ax_uni.grid(axis="y", linestyle=":", alpha=0.4)

            ylim = ax_uni.get_ylim()
            label_y = ylim[0] + (ylim[1] - ylim[0]) * 0.08
            for x, is_avail in zip(xs, available):
                if not is_avail:
                    ax_uni.text(x, label_y, "NA", ha="center", va="bottom", fontsize=8, color="#555555")

    fig.tight_layout()
    pdf_path = out_dir / f"{args.basename}.pdf"
    png_path = out_dir / f"{args.basename}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {pdf_path} and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

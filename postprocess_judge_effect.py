#!/usr/bin/env python3
"""
Postprocess the LegalBench judge-effect sweep.

Computes per-run accuracy (and, when present, MDIA + UniEval overall) and aggregates across seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SEEDS_DEFAULT = [101, 102, 103]
TASKS_DEFAULT = ["hearsay", "contracts"]
SETUPS_DEFAULT = ["phi4", "llama4", "qwen25", "qwenA_phiB", "phiA_qwenB"]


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
    """Keep only the last record per sample_index (handles resume/backfill duplicates)."""
    latest: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        idx = rec.get("sample_index")
        if idx is None:
            continue
        latest[str(idx)] = rec
    if not latest:
        return []
    # Stable-ish output order for debugging/consistency.
    def _key(x: str) -> Any:
        return int(x) if x.isdigit() else x

    return [latest[k] for k in sorted(latest.keys(), key=_key)]


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.mean(values))


def _stdev(values: List[float]) -> Optional[float]:
    if len(values) < 2:
        return 0.0 if values else None
    return float(statistics.stdev(values))


def _get_float(d: Dict[str, Any], *keys: str) -> Optional[float]:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


@dataclass
class RunMetrics:
    condition: str
    setup: str
    seed: int
    task: str
    n: int
    acc_mean: float
    pred_none: int
    mdia_mean: Optional[float]
    unieval_reasoning_overall_mean: Optional[float]
    unieval_summary_overall_mean: Optional[float]


def summarize_one(results_path: Path, *, condition: str, setup: str, seed: int, task: str) -> RunMetrics:
    records = _dedupe_latest_by_sample_index(_iter_jsonl(results_path))
    if not records:
        raise ValueError(f"No records in {results_path}")

    acc: List[float] = []
    pred_none = 0
    mdia_avgs: List[float] = []
    ur_overall: List[float] = []
    us_overall: List[float] = []

    for r in records:
        cb = r.get("condition_b") if isinstance(r.get("condition_b"), dict) else {}
        a = cb.get("accuracy")
        if isinstance(a, (int, float)):
            acc.append(float(a))
        if cb.get("prediction") is None:
            pred_none += 1

        mdia_avg = _get_float(cb, "neural_mdia_avg")
        if mdia_avg is not None:
            mdia_avgs.append(mdia_avg)

        ur = _get_float(cb, "unieval_reasoning", "overall")
        if ur is not None:
            ur_overall.append(ur)
        us = _get_float(cb, "unieval_summary", "overall")
        if us is not None:
            us_overall.append(us)

    return RunMetrics(
        condition=condition,
        setup=setup,
        seed=seed,
        task=task,
        n=len(records),
        acc_mean=float(statistics.mean(acc)) if acc else 0.0,
        pred_none=pred_none,
        mdia_mean=_mean(mdia_avgs),
        unieval_reasoning_overall_mean=_mean(ur_overall),
        unieval_summary_overall_mean=_mean(us_overall),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Postprocess LegalBench judge-effect sweep outputs.")
    p.add_argument(
        "--results-root",
        type=Path,
        default=Path("/storage3-ciber/daj3/legalbench_judge_effect_runs"),
        help="Root directory containing condition/setup/seed/task subdirs.",
    )
    p.add_argument("--seeds", type=str, default="101,102,103", help="Comma-separated seeds.")
    p.add_argument("--tasks", type=str, default="hearsay,contracts", help="Comma-separated tasks.")
    p.add_argument(
        "--setups",
        type=str,
        default="phi4,llama4,qwen25,qwenA_phiB,phiA_qwenB",
        help="Comma-separated setup slugs.",
    )
    p.add_argument("--out", type=Path, default=None, help="Optional path to write summary text.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root: Path = args.results_root
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    setups = [x.strip() for x in args.setups.split(",") if x.strip()]

    rows: List[RunMetrics] = []
    missing: List[Path] = []

    for condition in ["nojudge", "safeguard"]:
        for setup in setups:
            for seed in seeds:
                for task in tasks:
                    run_dir = root / condition / setup / f"seed{seed}" / task
                    results_path = run_dir / ("results_unieval.jsonl" if condition == "safeguard" else "results.jsonl")
                    if not results_path.exists():
                        # For safeguard, accept either with_unieval or raw results.
                        if condition == "safeguard":
                            fallback = run_dir / "results.jsonl"
                            if fallback.exists():
                                results_path = fallback
                            else:
                                missing.append(results_path)
                                continue
                        else:
                            missing.append(results_path)
                            continue
                    try:
                        rows.append(summarize_one(results_path, condition=condition, setup=setup, seed=seed, task=task))
                    except Exception:
                        missing.append(results_path)

    lines: List[str] = []
    lines.append(f"[postprocess] results_root={root}")
    if missing:
        lines.append(f"[postprocess] missing_or_bad={len(missing)} (showing up to 10):")
        for p in missing[:10]:
            lines.append(f"  - {p}")

    def group_key(r: RunMetrics) -> Tuple[str, str, str]:
        return (r.condition, r.setup, r.task)

    groups: Dict[Tuple[str, str, str], List[RunMetrics]] = {}
    for r in rows:
        groups.setdefault(group_key(r), []).append(r)

    lines.append("")
    lines.append("Per-condition accuracy (mean over seeds):")
    for setup in setups:
        for task in tasks:
            for condition in ["nojudge", "safeguard"]:
                rs = groups.get((condition, setup, task), [])
                accs = [x.acc_mean for x in rs]
                mean = _mean(accs)
                std = _stdev(accs)
                if mean is None:
                    continue
                lines.append(f"- {condition} setup={setup} task={task} acc_mean={mean:.3f} acc_std={std:.3f} n_seeds={len(accs)}")

    lines.append("")
    lines.append("Safeguard - NoJudge accuracy deltas (paired by seed):")
    for setup in setups:
        for task in tasks:
            no_rs = {r.seed: r for r in groups.get(("nojudge", setup, task), [])}
            sj_rs = {r.seed: r for r in groups.get(("safeguard", setup, task), [])}
            deltas: List[float] = []
            for seed in seeds:
                if seed in no_rs and seed in sj_rs:
                    deltas.append(sj_rs[seed].acc_mean - no_rs[seed].acc_mean)
            mean = _mean(deltas)
            std = _stdev(deltas)
            if mean is None:
                continue
            lines.append(f"- setup={setup} task={task} delta_mean={mean:.3f} delta_std={std:.3f} n_seeds={len(deltas)}")

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

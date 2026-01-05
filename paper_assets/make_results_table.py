#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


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


def _mean(values: List[float]) -> Optional[float]:
    return float(statistics.mean(values)) if values else None


def _stdev(values: List[float]) -> Optional[float]:
    if not values:
        return None
    if len(values) < 2:
        return 0.0
    return float(statistics.stdev(values))


@dataclass(frozen=True)
class RunMetrics:
    condition: str
    setup: str
    seed: int
    task: str
    n: int
    acc_mean: float
    mdia_mean: Optional[float]
    unieval_reasoning_overall_mean: Optional[float]
    unieval_summary_overall_mean: Optional[float]


def _summarize_file(path: Path, *, condition: str, setup: str, seed: int, task: str) -> RunMetrics:
    rows = _dedupe_latest_by_sample_index(_iter_jsonl(path))
    if not rows:
        raise ValueError(f"empty: {path}")

    acc: List[float] = []
    mdia: List[float] = []
    ur: List[float] = []
    us: List[float] = []

    for r in rows:
        cb = r.get("condition_b") if isinstance(r.get("condition_b"), dict) else {}

        b_acc = cb.get("accuracy")
        if isinstance(b_acc, (int, float)):
            acc.append(float(b_acc))

        md = _get_float(cb, "neural_mdia_avg")
        if md is not None:
            mdia.append(md)

        urv = _get_float(cb, "unieval_reasoning", "overall")
        if urv is not None:
            ur.append(urv)
        usv = _get_float(cb, "unieval_summary", "overall")
        if usv is not None:
            us.append(usv)

    return RunMetrics(
        condition=condition,
        setup=setup,
        seed=seed,
        task=task,
        n=len(rows),
        acc_mean=float(statistics.mean(acc)) if acc else 0.0,
        mdia_mean=_mean(mdia),
        unieval_reasoning_overall_mean=_mean(ur),
        unieval_summary_overall_mean=_mean(us),
    )


def _agg_complete_by_seed(
    by_seed: Dict[int, RunMetrics], seeds: List[int], getter
) -> Tuple[Optional[float], Optional[float]]:
    vals: List[float] = []
    for seed in seeds:
        r = by_seed.get(seed)
        if r is None:
            return None, None
        v = getter(r)
        if v is None:
            return None, None
        vals.append(float(v))
    return _mean(vals), _stdev(vals)

def _fmt_pm(mean: Optional[float], std: Optional[float], *, nd: int = 3) -> str:
    if mean is None:
        return "NA"
    if std is None:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f}±{std:.{nd}f}"

def _latex_escape(text: str) -> str:
    # Minimal escaping for our setup slugs.
    return (
        (text or "")
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _fmt_pm_tex(mean: Optional[float], std: Optional[float], *, nd: int = 3) -> str:
    if mean is None:
        return "--"
    if std is None:
        return f"${mean:.{nd}f}$"
    return f"${mean:.{nd}f}\\pm{std:.{nd}f}$"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate paper-ready results tables for the judge-effect sweep.")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--out-dir", type=Path, default=Path("paper_assets/out"))
    p.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", type=str, default=",".join(str(x) for x in DEFAULT_SEEDS))
    p.add_argument("--setups", type=str, default=",".join(DEFAULT_SETUPS))
    p.add_argument(
        "--prefer-unieval",
        action="store_true",
        help="Prefer results_unieval.jsonl when present (both conditions).",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    root: Path = args.results_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    setups = [x.strip() for x in args.setups.split(",") if x.strip()]

    rows: List[RunMetrics] = []
    missing: List[Path] = []

    for condition in ["nojudge", "safeguard"]:
        for setup in setups:
            for seed in seeds:
                for task in tasks:
                    run_dir = root / condition / setup / f"seed{seed}" / task
                    preferred = "results_unieval.jsonl" if args.prefer_unieval else "results.jsonl"
                    path = run_dir / preferred
                    if not path.exists():
                        fallback = run_dir / "results.jsonl"
                        if fallback.exists():
                            path = fallback
                        else:
                            missing.append(path)
                            continue
                    try:
                        rows.append(_summarize_file(path, condition=condition, setup=setup, seed=seed, task=task))
                    except Exception:
                        missing.append(path)

    # Aggregate by (condition, setup, task).
    by_group: Dict[Tuple[str, str, str], List[RunMetrics]] = {}
    for r in rows:
        by_group.setdefault((r.condition, r.setup, r.task), []).append(r)

    def _agg(values: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
        xs = [x for x in values if x is not None]
        if not xs:
            return None, None
        return _mean(xs), _stdev(xs)

    # CSV output (one row per setup/task with both conditions).
    csv_path = out_dir / "results_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(
            [
                "task",
                "setup",
                "nojudge_acc_mean_pm",
                "safeguard_acc_mean_pm",
                "delta_acc_mean_pm",
                "nojudge_unieval_reasoning_overall_mean_pm",
                "safeguard_unieval_reasoning_overall_mean_pm",
                "delta_unieval_reasoning_overall_mean_pm",
                "safeguard_unieval_summary_overall_mean_pm",
                "safeguard_mdia_mean_pm",
                "notes",
            ]
        )
        for task in tasks:
            for setup in setups:
                no_rs = by_group.get(("nojudge", setup, task), [])
                sj_rs = by_group.get(("safeguard", setup, task), [])

                no_acc = [r.acc_mean for r in no_rs]
                sj_acc = [r.acc_mean for r in sj_rs]
                no_m, no_s = _agg(no_acc)
                sj_m, sj_s = _agg(sj_acc)

                # Paired delta by seed.
                no_by_seed = {r.seed: r for r in no_rs}
                sj_by_seed = {r.seed: r for r in sj_rs}
                deltas = []
                for seed in seeds:
                    if seed in no_by_seed and seed in sj_by_seed:
                        deltas.append(sj_by_seed[seed].acc_mean - no_by_seed[seed].acc_mean)
                d_m, d_s = _agg(deltas)

                md_m, md_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.mdia_mean)

                no_ur_m, no_ur_s = _agg_complete_by_seed(no_by_seed, seeds, lambda r: r.unieval_reasoning_overall_mean)
                sg_ur_m, sg_ur_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.unieval_reasoning_overall_mean)

                dur_m, dur_s = None, None
                if no_ur_m is not None and sg_ur_m is not None:
                    delta_vals = [
                        float(sj_by_seed[seed].unieval_reasoning_overall_mean)  # type: ignore[arg-type]
                        - float(no_by_seed[seed].unieval_reasoning_overall_mean)  # type: ignore[arg-type]
                        for seed in seeds
                    ]
                    dur_m, dur_s = _mean(delta_vals), _stdev(delta_vals)

                us_m, us_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.unieval_summary_overall_mean)

                notes = []
                if any(r.n < 94 for r in no_rs + sj_rs):
                    notes.append("INCOMPLETE")
                if md_m is None:
                    notes.append("MDIA_NA")
                if no_ur_m is None or sg_ur_m is None:
                    notes.append("UNIEVAL_NA")
                if us_m is None:
                    notes.append("UNIEVAL_SUM_NA")

                w.writerow(
                    [
                        task,
                        setup,
                        _fmt_pm(no_m, no_s, nd=3),
                        _fmt_pm(sj_m, sj_s, nd=3),
                        _fmt_pm(d_m, d_s, nd=3),
                        _fmt_pm(no_ur_m, no_ur_s, nd=3),
                        _fmt_pm(sg_ur_m, sg_ur_s, nd=3),
                        _fmt_pm(dur_m, dur_s, nd=3),
                        _fmt_pm(us_m, us_s, nd=3),
                        _fmt_pm(md_m, md_s, nd=3),
                        ";".join(notes),
                    ]
                )

    # Markdown output (human readable).
    md_path = out_dir / "results_table.md"
    lines: List[str] = []
    lines.append(f"results_root={root}")
    if missing:
        lines.append(f"missing_or_bad={len(missing)} (showing up to 10):")
        for p in missing[:10]:
            lines.append(f"- {p}")
        lines.append("")

    def _md_table(task: str) -> None:
        lines.append(f"## Task: {task}")
        lines.append(
            "| setup | nojudge acc | safeguard acc | Δacc | nojudge UniEval(reason) | safeguard UniEval(reason) | ΔUniEval(reason) | safeguard UniEval(sum) | MDIA | notes |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for setup in setups:
            row = next(
                (r for r in csv.DictReader(csv_path.open("r", encoding="utf-8")) if r["task"] == task and r["setup"] == setup),
                None,
            )
            if row is None:
                continue
            lines.append(
                f"| {setup} | {row['nojudge_acc_mean_pm']} | {row['safeguard_acc_mean_pm']} | {row['delta_acc_mean_pm']} | "
                f"{row['nojudge_unieval_reasoning_overall_mean_pm']} | {row['safeguard_unieval_reasoning_overall_mean_pm']} | {row['delta_unieval_reasoning_overall_mean_pm']} | "
                f"{row['safeguard_unieval_summary_overall_mean_pm']} | {row['safeguard_mdia_mean_pm']} | {row['notes']} |"
            )
        lines.append("")

    for task in tasks:
        _md_table(task)

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX table snippet (simple; requires graphicx for \\resizebox).
    # NOTE: This is a snippet meant to be pasted into your main paper .tex AFTER \\begin{document}.
    tex_path = out_dir / "results_table.tex"
    tex_lines: List[str] = []
    tex_lines.append("% Auto-generated by paper_assets/make_results_table.py")
    tex_lines.append("% Paste this snippet into your main FLAIRS paper after \\maketitle (do NOT compile this file by itself).")
    tex_lines.append("% Requires \\usepackage{graphicx} for \\resizebox (FLAIRS-safe).")

    def _append_task_table(task: str) -> None:
        tex_lines.append("\\begin{table*}[t]")
        tex_lines.append("\\centering")
        tex_lines.append("\\small")
        tex_lines.append("\\setlength{\\tabcolsep}{2pt}")
        tex_lines.append("\\resizebox{\\textwidth}{!}{%")
        tex_lines.append("\\begin{tabular}{l c c c c c c c c}")
        tex_lines.append("\\hline")
        tex_lines.append(
            "Setup & \\multicolumn{3}{c}{Accuracy} & \\multicolumn{3}{c}{UniEval (Reason)} & UniEval (Sum) & MDIA \\\\"
        )
        tex_lines.append(
            " & NoJ & Safeguard & $\\Delta$ & NoJ & Safeguard & $\\Delta$ & Safeguard & Safeguard \\\\"
        )
        tex_lines.append("\\hline")

        for setup in setups:
            no_rs = by_group.get(("nojudge", setup, task), [])
            sj_rs = by_group.get(("safeguard", setup, task), [])

            no_acc_m, no_acc_s = _agg([r.acc_mean for r in no_rs])
            sg_acc_m, sg_acc_s = _agg([r.acc_mean for r in sj_rs])

            no_by_seed = {r.seed: r for r in no_rs}
            sj_by_seed = {r.seed: r for r in sj_rs}

            d_acc_m, d_acc_s = _agg([sj_by_seed[seed].acc_mean - no_by_seed[seed].acc_mean for seed in seeds if seed in no_by_seed and seed in sj_by_seed])

            no_ur_m, no_ur_s = _agg_complete_by_seed(no_by_seed, seeds, lambda r: r.unieval_reasoning_overall_mean)
            sg_ur_m, sg_ur_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.unieval_reasoning_overall_mean)
            d_ur_m, d_ur_s = None, None
            if no_ur_m is not None and sg_ur_m is not None:
                delta_vals = [
                    float(sj_by_seed[seed].unieval_reasoning_overall_mean)  # type: ignore[arg-type]
                    - float(no_by_seed[seed].unieval_reasoning_overall_mean)  # type: ignore[arg-type]
                    for seed in seeds
                ]
                d_ur_m, d_ur_s = _mean(delta_vals), _stdev(delta_vals)

            sg_us_m, sg_us_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.unieval_summary_overall_mean)
            sg_mdia_m, sg_mdia_s = _agg_complete_by_seed(sj_by_seed, seeds, lambda r: r.mdia_mean)

            tex_lines.append(
                f"{_latex_escape(setup)} & "
                f"{_fmt_pm_tex(no_acc_m, no_acc_s, nd=3)} & {_fmt_pm_tex(sg_acc_m, sg_acc_s, nd=3)} & {_fmt_pm_tex(d_acc_m, d_acc_s, nd=3)} & "
                f"{_fmt_pm_tex(no_ur_m, no_ur_s, nd=3)} & {_fmt_pm_tex(sg_ur_m, sg_ur_s, nd=3)} & {_fmt_pm_tex(d_ur_m, d_ur_s, nd=3)} & "
                f"{_fmt_pm_tex(sg_us_m, sg_us_s, nd=3)} & {_fmt_pm_tex(sg_mdia_m, sg_mdia_s, nd=3)} \\\\"
            )

        tex_lines.append("\\hline")
        tex_lines.append("\\end{tabular}")
        tex_lines.append("}")
        tex_lines.append(
            f"\\caption{{Judge-effect sweep results for {task} (mean$\\pm$stdev over seeds; deltas paired by seed, safeguard $-$ nojudge). "
            "Accuracy and UniEval (Reason) are co-primary; UniEval (Sum) is a secondary check on safeguard debate summaries.}"
        )
        tex_lines.append(f"\\label{{tab:judge-effect-{task}}}")
        tex_lines.append("\\end{table*}")
        tex_lines.append("")

    for task in tasks:
        _append_task_table(task)
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # Standalone Overleaf-compilable preview file (helps avoid confusion when opening results_table.tex directly).
    standalone_path = out_dir / "results_table_standalone.tex"
    standalone: List[str] = []
    standalone.append("% Auto-generated by paper_assets/make_results_table.py")
    standalone.append("% Standalone preview that compiles in Overleaf; copy the table block into your main paper.")
    standalone.append("\\documentclass[letterpaper]{article}")
    standalone.append("\\usepackage{flairs}")
    standalone.append("\\usepackage{times}")
    standalone.append("\\usepackage{helvet}")
    standalone.append("\\usepackage{courier}")
    standalone.append("\\usepackage{graphicx}")
    standalone.append("\\frenchspacing")
    standalone.append("\\ifdefined\\pdfpagewidth\\setlength{\\pdfpagewidth}{8.5in}\\fi")
    standalone.append("\\ifdefined\\pdfpageheight\\setlength{\\pdfpageheight}{11in}\\fi")
    standalone.append("\\ifdefined\\pdfinfo\\pdfinfo{/Title (Results Table Preview)/Author (Anonymous)}\\fi")
    standalone.append("\\title{Results Table Preview}")
    standalone.append("\\author{Anonymous}")
    standalone.append("\\begin{document}")
    standalone.append("\\maketitle")
    standalone.append("")
    standalone.append("% ---- begin table snippet ----")
    standalone.extend(tex_lines[3:])  # skip comments, include the float env
    standalone.append("% ---- end table snippet ----")
    standalone.append("")
    standalone.append("\\end{document}")
    standalone_path.write_text("\n".join(standalone) + "\n", encoding="utf-8")

    print(f"[ok] wrote {csv_path}")
    print(f"[ok] wrote {md_path}")
    print(f"[ok] wrote {tex_path}")
    print(f"[ok] wrote {standalone_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

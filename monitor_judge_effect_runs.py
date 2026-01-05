#!/usr/bin/env python3
"""
Monitor the LegalBench judge-effect sweep.

Python 3.6 compatible (no dataclasses / __future__.annotations).

This project writes per-run outputs under:
  {results_root}/{condition}/{setup}/seed{seed}/{task}/

Each run appends records to:
  - results.jsonl             (generation)
  - results_unieval.jsonl     (post-hoc UniEval; both conditions)

Slurm array stdout/stderr lives in the repo:
  logs/{jobname}-{array_job_id}_{array_task_id}.out
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_RESULTS_ROOT = Path("/storage3-ciber/daj3/legalbench_judge_effect_runs")
DEFAULT_TASKS = ["hearsay", "contracts"]
DEFAULT_SEEDS = [101, 102, 103]
DEFAULT_SETUPS = ["phi4", "llama4", "qwen25", "qwenA_phiB", "phiA_qwenB"]


class JobFamily(object):
    def __init__(self, jobnames, condition, setups, tasks, seeds):
        self.jobnames = list(jobnames)
        self.condition = condition
        self.setups = list(setups)
        self.tasks = list(tasks)
        self.seeds = list(seeds)

    def array_task_id(self, setup, seed, task):
        setup_idx = self.setups.index(setup)
        seed_idx = self.seeds.index(seed)
        task_idx = self.tasks.index(task)
        n_tasks = len(self.tasks)
        n_seeds = len(self.seeds)
        return setup_idx * (n_tasks * n_seeds) + seed_idx * n_tasks + task_idx


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _count_lines(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as handle:
        for _ in handle:
            n += 1
    return n


def _count_unique_indices(path: Path) -> int:
    """Count unique `sample_index` values (robust to duplicates + partial JSON lines)."""
    seen = set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                idx = obj.get("sample_index")
                if idx is None:
                    continue
                seen.add(str(idx))
    except FileNotFoundError:
        return 0
    return len(seen)


def _pred_none_count(results_jsonl: Path) -> int:
    missing = 0
    for row in _iter_jsonl(results_jsonl):
        cb = row.get("condition_b")
        if isinstance(cb, dict) and cb.get("prediction") is None:
            missing += 1
    return missing


def _mtime_str(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
    except FileNotFoundError:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _find_latest_slurm_out(logs_dir: Path, *, jobnames: List[str], array_task_id: int) -> Optional[Path]:
    candidates: List[Path] = []
    for jobname in jobnames:
        candidates.extend(list(logs_dir.glob(f"{jobname}-*_{array_task_id}.out")))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _tail_contains(path: Path, needles: List[str]) -> bool:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024), os.SEEK_SET)
            tail = handle.read().decode("utf-8", errors="ignore")
    except Exception:
        return False
    for needle in needles:
        if needle in tail:
            return True
    return False


def _squeue_states() -> Dict[Tuple[str, int], str]:
    """
    Returns mapping: (jobname, array_task_id) -> slurm_state (e.g., RUNNING, PENDING).

    Best-effort: returns {} if squeue isn't available or errors.
    """
    if not shutil_which("squeue"):
        return {}
    try:
        out = subprocess.check_output(
            # `-r/--array` expands job arrays to one element per line; we parse the task id from jobid (e.g. 12345_7).
            ["bash", "-lc", "squeue -r -u $USER -h -o '%j|%T|%i'"],
            text=True,
        )
    except Exception:
        return {}

    states: Dict[Tuple[str, int], str] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            continue
        jobname, state, jobid = parts
        # Only consider array jobs like "278502_11".
        if "_" not in jobid:
            continue
        _, array_id = jobid.rsplit("_", 1)
        if not array_id.isdigit():
            continue
        states[(jobname, int(array_id))] = state
    return states


def shutil_which(cmd: str) -> Optional[str]:
    # Python 3.6-compatible shutil.which shim (avoid importing shutil for speed).
    for path in os.environ.get("PATH", "").split(os.pathsep):
        exe = os.path.join(path, cmd)
        if os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
    return None


def _job_family_for(condition, setup, tasks, seeds):
    setup = setup.strip()
    if condition == "nojudge":
        if setup in {"phi4", "qwen25"}:
            jobnames = ["lb-je-nojudge-1gpu", "lb-je-nojudge-a40"]
            if setup == "phi4":
                jobnames.append("lb-je-nojudge-phi4-titanrtx")
            if setup == "qwen25":
                jobnames.append("lb-je-nojudge-qwen25-titanrtx")
            return JobFamily(
                jobnames=jobnames,
                condition="nojudge",
                setups=["phi4", "qwen25"],
                tasks=tasks,
                seeds=seeds,
            )
        return JobFamily(
            jobnames=[
                "lb-je-nojudge-2gpu",
                "lb-je-nojudge-2gpu-h100",
                "lb-je-nojudge-llama4-3gpu",
                "lb-je-nojudge-llama4-a40x4",
            ],
            condition="nojudge",
            setups=["llama4", "qwenA_phiB", "phiA_qwenB"],
            tasks=tasks,
            seeds=seeds,
        )
    if condition == "safeguard":
        if setup in {"phi4", "qwen25"}:
            return JobFamily(
                jobnames=["lb-je-safeguard-2gpu", "lb-je-safeguard-2gpu-h100", "lb-je-safeguard-2gpu-a40x4"],
                condition="safeguard",
                setups=["phi4", "qwen25"],
                tasks=tasks,
                seeds=seeds,
            )
        return JobFamily(
            jobnames=[
                # Dedicated RPC client array for safeguard+llama4.
                "lb-je-safeguard-llama4-rpc-client",
                "lb-je-safeguard-3gpu",
                "lb-je-safeguard-3gpu-h100",
                "lb-je-safeguard-3gpu-a40x4",
            ],
            condition="safeguard",
            setups=["llama4", "qwenA_phiB", "phiA_qwenB"],
            tasks=tasks,
            seeds=seeds,
        )
    raise ValueError(f"Unknown condition={condition!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Monitor LegalBench judge-effect sweep.")
    p.add_argument("--results-root", "--results_root", dest="results_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--expected", type=int, default=94, help="Expected samples per run (default: 94).")
    p.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", type=str, default=",".join(str(x) for x in DEFAULT_SEEDS))
    p.add_argument("--setups", type=str, default=",".join(DEFAULT_SETUPS))
    p.add_argument("--logs-dir", type=Path, default=Path("logs"), help="Repo logs dir containing Slurm .out files.")
    p.add_argument("--watch", type=int, default=0, help="Re-run every N seconds (0 = run once).")
    p.add_argument("--no-clear", action="store_true", help="Do not clear the screen between refreshes.")
    p.add_argument("--only-running", action="store_true", help="Only show runs that have started but are incomplete.")
    p.add_argument("--only-missing", action="store_true", help="Only show missing runs (no outputs yet).")
    return p.parse_args()


def _one_pass(
    *,
    results_root: Path,
    expected: int,
    tasks: List[str],
    seeds: List[int],
    setups: List[str],
    logs_dir: Path,
    only_running: bool,
    only_missing: bool,
) -> int:
    rows: List[Tuple[str, str, str, int, str, str, str, str, str, str]] = []
    missing_runs = 0
    started_runs = 0
    complete_runs = 0
    squeue = _squeue_states()

    for condition in ["nojudge", "safeguard"]:
        for setup in setups:
            for seed in seeds:
                for task in tasks:
                    run_dir = results_root / condition / setup / f"seed{seed}" / task
                    eval_log = run_dir / "logs" / "eval.log"
                    results_jsonl = run_dir / "results.jsonl"
                    unieval_jsonl = run_dir / "results_unieval.jsonl"
                    lock_dir = run_dir / ".lock_run"

                    gen_n = _count_unique_indices(results_jsonl) if results_jsonl.exists() else 0
                    pred_none = "-"
                    if results_jsonl.exists() and gen_n:
                        try:
                            pred_none = str(_pred_none_count(results_jsonl))
                        except Exception:
                            pred_none = "?"

                    unieval_done = "-"
                    if unieval_jsonl.exists():
                        try:
                            unieval_n = _count_unique_indices(unieval_jsonl)
                        except Exception:
                            unieval_n = 0
                        unieval_done = f"{unieval_n}/{expected}"

                    family = _job_family_for(condition, setup, tasks, seeds)
                    array_task_id = family.array_task_id(setup=setup, seed=seed, task=task)
                    slurm_out = _find_latest_slurm_out(logs_dir, jobnames=family.jobnames, array_task_id=array_task_id)

                    # If we currently have a matching Slurm array task in the queue, surface that explicitly.
                    queued = False
                    active = False
                    for jobname in family.jobnames:
                        st = squeue.get((jobname, array_task_id))
                        if not st:
                            continue
                        if st == "PENDING":
                            queued = True
                        else:
                            active = True

                    failed = bool(
                        slurm_out
                        and _tail_contains(
                            slurm_out,
                            needles=[
                                "OutOfMemoryError",
                                "CUDA out of memory",
                                "Traceback (most recent call last):",
                                "RuntimeError:",
                                "srun: error:",
                            ],
                        )
                    )

                    # Prefer "running" if we see an active lock or a very recent eval.log write.
                    # This avoids showing "failed" from a previous attempt while a retry is in-progress.
                    is_locked = lock_dir.exists()
                    is_recent = False
                    if eval_log.exists():
                        try:
                            is_recent = (time.time() - eval_log.stat().st_mtime) < 15 * 60
                        except Exception:
                            is_recent = False

                    state = "missing"
                    if results_jsonl.exists() and gen_n >= expected:
                        state = "complete"
                        complete_runs += 1
                    elif active:
                        state = "running"
                        started_runs += 1
                    elif is_locked or is_recent:
                        state = "running"
                        started_runs += 1
                    elif queued:
                        state = "queued"
                        started_runs += 1
                    elif failed:
                        state = "failed"
                        started_runs += 1
                    elif eval_log.exists():
                        state = "running"
                        started_runs += 1
                    elif run_dir.exists():
                        state = "started"
                        started_runs += 1
                    else:
                        missing_runs += 1

                    if only_running and state not in {"running", "queued", "started"}:
                        continue
                    if only_missing and state != "missing":
                        continue

                    rows.append(
                        (
                            state,
                            condition,
                            setup,
                            seed,
                            task,
                            f"{gen_n}/{expected}",
                            pred_none,
                            unieval_done,
                            str(slurm_out) if slurm_out else "-",
                            str(eval_log) if eval_log.exists() else "-",
                        )
                    )

    rows.sort(key=lambda r: (r[1], r[2], r[3], r[4]))

    header = (
        "state\tcondition\tsetup\tseed\ttask\tgen\tpred_none\tunieval\tslurm_out\teval_log"
    )
    print(header)
    for r in rows:
        print("\t".join(map(str, r)))

    print("")
    # total expected runs (nojudge+safeguard)
    total_expected = 2 * len(setups) * len(seeds) * len(tasks)
    print(f"[summary] results_root={results_root}")
    print(f"[summary] expected_runs={total_expected} expected_samples_per_run={expected}")
    print(f"[summary] complete={complete_runs} started_or_running={started_runs} missing={missing_runs}")
    return 0


def main() -> int:
    args = parse_args()
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    setups = [x.strip() for x in args.setups.split(",") if x.strip()]
    logs_dir = args.logs_dir if args.logs_dir.is_absolute() else (Path(__file__).resolve().parent / args.logs_dir)

    while True:
        if args.watch > 0 and not args.no_clear:
            os.system("clear" if os.name != "nt" else "cls")
        rc = _one_pass(
            results_root=args.results_root,
            expected=args.expected,
            tasks=tasks,
            seeds=seeds,
            setups=setups,
            logs_dir=logs_dir,
            only_running=args.only_running,
            only_missing=args.only_missing,
        )
        if args.watch <= 0:
            return rc
        time.sleep(max(1, args.watch))


if __name__ == "__main__":
    raise SystemExit(main())

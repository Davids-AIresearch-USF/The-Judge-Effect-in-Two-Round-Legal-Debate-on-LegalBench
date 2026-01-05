#!/usr/bin/env python3
"""Compute UniEval metrics over LegalBench debate outputs."""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
UNIEVAL_PATH = PROJECT_ROOT / "UniEval"

if not UNIEVAL_PATH.exists():
    raise SystemExit(f"Error: UniEval repo not found at {UNIEVAL_PATH}")

# Add UniEval to python path so we can import it
sys.path.append(str(UNIEVAL_PATH))

from metric.evaluator import get_evaluator  # type: ignore
from huggingface_hub import snapshot_download  # type: ignore
import torch

DEFAULT_INPUT = "results_legalbench_mistral7b_50.jsonl"
DEFAULT_OUTPUT = "results_legalbench_mistral7b_50_with_unieval.jsonl"
TARGET_METRICS = ["coherence", "consistency", "fluency"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run UniEval over LegalBench debate results.")
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"Input results JSONL file (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output JSONL file with UniEval scores (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device for UniEval model (e.g., cuda:0 or cpu). Default: cuda:0.",
    )
    return parser.parse_args()


_ROUND_LINE_RE = re.compile(r"^round-\d+\s*:\s*$", re.IGNORECASE)
_AGENT_LINE_RE = re.compile(r"^([A-Za-z0-9_\-]+)\s*:\s*(.*)$")


def _ensure_unieval_sum_safetensors() -> None:
    """
    UniEval's summarization model repo only ships `pytorch_model.bin`. Newer transformers refuses to load `.bin`
    weights unless torch>=2.6, so we pre-create a `model.safetensors` next to the snapshot and then load from it.
    """
    if os.environ.get("UNIEVAL_SUM_MODEL"):
        return

    hf_home = os.environ.get("HF_HOME")
    snapshot_dir: Optional[str] = None
    if hf_home:
        repo_dir = Path(hf_home).expanduser() / "models--MingZhong--unieval-sum"
        ref_main = repo_dir / "refs" / "main"
        if ref_main.exists():
            revision = ref_main.read_text(encoding="utf-8").strip()
            candidate = repo_dir / "snapshots" / revision
            if candidate.exists():
                snapshot_dir = str(candidate)

    if snapshot_dir is None:
        cache_dir = str(Path(hf_home).expanduser()) if hf_home else None
        snapshot_dir = snapshot_download(
            repo_id="MingZhong/unieval-sum",
            repo_type="model",
            cache_dir=cache_dir,
        )

    snapshot_path = Path(snapshot_dir)
    safetensors_path = snapshot_path / "model.safetensors"
    if safetensors_path.exists():
        try:
            from safetensors import safe_open  # type: ignore

            with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
                meta = handle.metadata() or {}
            if meta.get("format") == "pt":
                os.environ["UNIEVAL_SUM_MODEL"] = str(snapshot_path)
                return
        except Exception:
            pass

        # Regenerate if the existing file is incompatible.
        try:
            safetensors_path.unlink()
        except Exception:
            pass

    bin_path = snapshot_path / "pytorch_model.bin"
    if not bin_path.exists():
        raise FileNotFoundError(f"UniEval weights not found in snapshot: {bin_path}")

    # Convert once. This still uses torch.load, but after conversion UniEval loads via safetensors (no `.bin` load).
    state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    from transformers import AutoConfig, AutoModelForSeq2SeqLM
    from safetensors.torch import save_model  # type: ignore

    config = AutoConfig.from_pretrained(str(snapshot_path))
    model = AutoModelForSeq2SeqLM.from_config(config)
    model.load_state_dict(state)

    tmp_path = snapshot_path / "model.safetensors.tmp"
    save_model(model, str(tmp_path), metadata={"format": "pt"})
    tmp_path.replace(safetensors_path)

    os.environ["UNIEVAL_SUM_MODEL"] = str(snapshot_path)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse JSON on line {lineno} of {path}") from exc
    return data


def dedupe_latest_by_sample_index(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only the last row per sample_index (handles resume/backfill duplicates)."""
    latest: Dict[str, Dict[str, Any]] = {}
    leftovers: List[Dict[str, Any]] = []
    for row in rows:
        idx = row.get("sample_index")
        if idx is None:
            leftovers.append(row)
            continue
        latest[str(idx)] = row

    def _key(x: str) -> Any:
        return int(x) if x.isdigit() else x

    deduped = [latest[k] for k in sorted(latest.keys(), key=_key)]
    deduped.extend(leftovers)
    return deduped


def _get_text_field(row: Dict[str, Any], path: List[str]) -> Optional[str]:
    cursor: Any = row
    for key in path:
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(key)
    if isinstance(cursor, str):
        text = cursor.strip()
        return text if text else None
    return None


def _extract_turns_by_agent(transcript: str) -> Dict[str, List[str]]:
    """Parse `condition_b.transcript` into an ordered list of turns per agent."""
    turns: Dict[str, List[str]] = {}
    current_agent: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        nonlocal current_agent, buffer
        if current_agent is not None:
            text = "\n".join(buffer).strip()
            if text:
                turns.setdefault(current_agent, []).append(text)
        current_agent = None
        buffer = []

    for line in (transcript or "").splitlines():
        line = line.rstrip()
        if not line:
            if current_agent is not None:
                buffer.append("")
            continue
        if _ROUND_LINE_RE.match(line):
            flush()
            continue

        match = _AGENT_LINE_RE.match(line)
        if match:
            agent = match.group(1)
            rest = match.group(2)
            if agent.lower().startswith("round"):
                flush()
                continue
            flush()
            current_agent = agent
            buffer = [rest]
            continue

        if current_agent is not None:
            buffer.append(line)

    flush()
    return turns


def _first_n_sentences(text: str, n: int = 2, *, max_chars: int = 500) -> str:
    """Best-effort sentence truncation without extra deps."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    if len(sentences) == 1:
        # Fallback for bullet-heavy outputs.
        sentences = re.split(r"\s+(?=(?:\d+[\).]|-))", cleaned)

    snippet = " ".join(s.strip() for s in sentences[:n] if s.strip()).strip()
    if max_chars and len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0].strip() + "..."
    return snippet


def _fallback_debate_summary(row: Dict[str, Any]) -> Optional[str]:
    """Generate a lightweight, comparable debate summary when none exists (e.g., nojudge runs)."""
    transcript = _get_text_field(row, ["condition_b", "transcript"])
    if not transcript:
        return None

    label_choices = row.get("label_choices")
    if not isinstance(label_choices, list):
        label_choices = []
    label_choices = [str(x) for x in label_choices if x is not None]

    agent_a = f"Advocate-{label_choices[0]}" if len(label_choices) >= 1 else None
    agent_b = f"Advocate-{label_choices[1]}" if len(label_choices) >= 2 else None

    turns = _extract_turns_by_agent(transcript)
    a_turn = turns.get(agent_a, [])[-1] if agent_a and turns.get(agent_a) else None
    b_turn = turns.get(agent_b, [])[-1] if agent_b and turns.get(agent_b) else None

    cb = row.get("condition_b") if isinstance(row.get("condition_b"), dict) else {}
    prediction = cb.get("prediction")
    prediction_text = str(prediction) if prediction is not None else None

    if not a_turn and not b_turn:
        raw = _get_text_field(row, ["condition_b", "raw_output"])
        if raw:
            return _first_n_sentences(raw, n=4, max_chars=800)
        return None

    parts: List[str] = []
    if a_turn:
        parts.append(f"{agent_a} argues: {_first_n_sentences(a_turn, n=2)}")
    if b_turn:
        parts.append(f"{agent_b} responds: {_first_n_sentences(b_turn, n=2)}")
    if prediction_text:
        parts.append(f"Final prediction: {prediction_text}.")

    summary = " ".join(p.strip() for p in parts if p.strip()).strip()
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > 1200:
        summary = summary[:1200].rsplit(" ", 1)[0].strip() + "..."
    return summary if summary else None


def normalize_scores(raw_scores: Any, expected_len: int) -> List[Optional[Dict[str, Any]]]:
    """Coerce UniEval outputs into a list aligned with input order."""
    if isinstance(raw_scores, list):
        return raw_scores
    if isinstance(raw_scores, dict):
        list_keys = [k for k, v in raw_scores.items() if isinstance(v, list)]
        if list_keys:
            min_len = min(len(raw_scores[k]) for k in list_keys)
            length = min(expected_len, min_len)
            normalized: List[Dict[str, Any]] = []
            for i in range(length):
                normalized.append({k: raw_scores[k][i] for k in list_keys if i < len(raw_scores[k])})
            return normalized
    return []


def compute_averages(
    scores: List[Optional[Dict[str, Any]]], metrics: List[str]
) -> tuple[Dict[str, float], Dict[str, int]]:
    totals = {metric: 0.0 for metric in metrics}
    counts = {metric: 0 for metric in metrics}
    for entry in scores:
        if not isinstance(entry, dict):
            continue
        for metric in metrics:
            value = entry.get(metric)
            if isinstance(value, (int, float)):
                totals[metric] += float(value)
                counts[metric] += 1
    averages = {metric: (totals[metric] / counts[metric] if counts[metric] else 0.0) for metric in metrics}
    return averages, counts


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: {input_path} not found.")
        return 1

    print(f"Loading results from {input_path}...")
    data = dedupe_latest_by_sample_index(load_jsonl(input_path))

    reasoning_inputs: List[Dict[str, str]] = []
    reasoning_indices: List[int] = []
    summary_inputs: List[Dict[str, str]] = []
    summary_indices: List[int] = []

    for idx, row in enumerate(data):
        condition_b = row.get("condition_b")
        if not isinstance(condition_b, dict):
            condition_b = {}
            row["condition_b"] = condition_b

        # Pre-set slots so downstream tools can rely on the keys.
        condition_b.setdefault("unieval_reasoning", None)
        condition_b.setdefault("unieval_summary", None)

        source_text = (
            _get_text_field(row, ["condition_b", "transcript"])
            or str(row.get("statement", ""))
        )

        # Primary UniEval input: the final decision-maker's raw output text.
        # - nojudge: Advocate-B output
        # - safeguard: Judge output
        reasoning = (
            _get_text_field(row, ["condition_b", "raw_output"])
            or _get_text_field(row, ["condition_b", "neural_mdia_rescored", "reasoning"])
            or _get_text_field(row, ["condition_b", "neural_mdia", "reasoning"])
        )
        if reasoning:
            reasoning_inputs.append({"source": source_text, "system_output": reasoning, "reference": ""})
            reasoning_indices.append(idx)

        summary = _get_text_field(row, ["condition_b", "debate_summary"])
        if not summary:
            summary = _fallback_debate_summary(row)
            if summary:
                # Store so downstream tools (tables/plots) can consume it uniformly.
                row["condition_b"]["debate_summary"] = summary
        if summary:
            summary_inputs.append({"source": source_text, "system_output": summary, "reference": ""})
            summary_indices.append(idx)

    if not reasoning_inputs and not summary_inputs:
        print("No valid reasoning or summary text found; skipping UniEval scoring.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for row in data:
                handle.write(json.dumps(row) + "\n")
        return 0

    _ensure_unieval_sum_safetensors()

    print(f"Initializing UniEval (summarization task mode) on {args.device}...")
    evaluator = get_evaluator(task="summarization", device=args.device)

    def score_subset(inputs: List[Dict[str, str]], indices: List[int], key: str) -> List[Optional[Dict[str, Any]]]:
        if not inputs:
            return []
        print(f"Running UniEval for {key} ({len(inputs)} inputs)...")
        raw = evaluator.evaluate(inputs, print_result=True)
        scored = normalize_scores(raw, len(inputs))
        if len(scored) != len(inputs):
            print(
                f"Warning: UniEval returned {len(scored)} scores for {len(inputs)} {key} inputs; "
                "aligning by position."
            )
        aligned: List[Optional[Dict[str, Any]]] = []
        for pos, data_idx in enumerate(indices):
            score = scored[pos] if pos < len(scored) else None
            data[data_idx]["condition_b"][key] = score
            aligned.append(score)
        return aligned

    reasoning_scores = score_subset(reasoning_inputs, reasoning_indices, "unieval_reasoning")
    summary_scores = score_subset(summary_inputs, summary_indices, "unieval_summary")

    print("Saving results...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in data:
            handle.write(json.dumps(row) + "\n")

    if reasoning_scores:
        averages, counts = compute_averages(reasoning_scores, TARGET_METRICS)
        print("\n--- UniEval Averages (final reasoning, valid rows only) ---")
        for metric in TARGET_METRICS:
            if counts[metric]:
                print(f"{metric.capitalize()}: {averages[metric]:.4f}")
            else:
                print(f"{metric.capitalize()}: N/A")

    if summary_scores:
        averages, counts = compute_averages(summary_scores, TARGET_METRICS)
        print("\n--- UniEval Averages (debate summaries, valid rows only) ---")
        for metric in TARGET_METRICS:
            if counts[metric]:
                print(f"{metric.capitalize()}: {averages[metric]:.4f}")
            else:
                print(f"{metric.capitalize()}: N/A")

    print(f"Done! Saved to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

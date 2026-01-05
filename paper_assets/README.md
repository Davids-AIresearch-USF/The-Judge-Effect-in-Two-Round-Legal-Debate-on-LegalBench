# Paper Assets (auto-generated)

This folder contains small utilities to generate paper-ready figures/tables from the LegalBench judge-effect sweep outputs under `/storage3-ciber/daj3/legalbench_judge_effect_runs`.

## Protocol Diagram

Generate a two-column friendly PDF/PNG figure showing the three evaluation modes:

```bash
python3 paper_assets/make_protocol_figure.py --out-dir paper_assets/out
```

## Results Table

Generate CSV/Markdown/LaTeX tables summarizing accuracy + (when present) MDIA + UniEval:

```bash
python3 paper_assets/make_results_table.py \
  --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs \
  --out-dir paper_assets/out \
  --prefer-unieval
```

Notes:
- UniEval columns will show `NA` until `slurm_judge_effect_unieval_array.sh` has produced `results_unieval.jsonl` for both conditions.

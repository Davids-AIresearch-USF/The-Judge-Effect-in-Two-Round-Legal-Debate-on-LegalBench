# The Judge Effect in Two-Round Legal Debate on LegalBench

This repository contains code and paper assets for a **judge-effect sweep** on LegalBench **hearsay** and **ucc\_v\_common\_law (contracts)**, comparing:

- `nojudge`: advocates-only, 2 rounds (final prediction = last advocate)
- `safeguard`: interactive neutral judge each round, 2 rounds (final prediction = judge verdict)

The camera-ready (FLAIRS) paper sources are in `paper/`.

## Paper (Overleaf)

Upload the contents of `paper/` to Overleaf and set `paper.tex` as the main file.
See `paper/OVERLEAF_CHECKLIST.md`.

## Reproducing tables/figures

The paper tables/figures are generated from the per-run outputs in:
`/storage3-ciber/daj3/legalbench_judge_effect_runs`

Run:

- `python3 paper_assets/make_results_table.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out --prefer-unieval`
- `python3 paper_assets/make_delta_plot.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out`


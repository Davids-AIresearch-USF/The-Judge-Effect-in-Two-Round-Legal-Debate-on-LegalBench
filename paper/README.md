# FLAIRS Short Paper Draft

This folder contains an Overleaf-ready LaTeX draft (FLAIRS template) for the LegalBench judge-effect sweep.

## What to upload to Overleaf

- `paper/paper.tex` (set as the main file)
- `paper/flairs.sty` (must be in the same directory as `paper.tex`; do not modify)
- `paper/protocol_diagram.pdf`
- `paper/judge_effect_delta_plot.pdf`
  
If you instead make a root-level `main.tex` in Overleaf, keep `flairs.sty` in the project root as well.

## Regenerating artifacts

From repo root:

```bash
python3 paper_assets/make_protocol_figure.py --out-dir paper_assets/out
python3 paper_assets/make_results_table.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out --prefer-unieval
python3 paper_assets/make_delta_plot.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out
python3 paper_assets/sync_results_table_into_paper.py --paper-tex paper/paper.tex --table-tex paper_assets/out/results_table.tex
```

Then copy refreshed PDFs into `paper/` for easy Overleaf upload:

```bash
cp -f paper_assets/out/protocol_diagram.pdf paper/protocol_diagram.pdf
cp -f paper_assets/out/judge_effect_delta_plot.pdf paper/judge_effect_delta_plot.pdf
```

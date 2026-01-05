# Overleaf checklist (FLAIRS)

1. Upload these files from `paper/` into Overleaf and set `paper.tex` as the main file:
   - `paper/paper.tex`
   - `paper/flairs.sty` (must be in the same Overleaf folder as `paper.tex`; do not modify)
   - `paper/protocol_diagram.pdf`
   - `paper/judge_effect_delta_plot.pdf`
2. Re-run the local generators whenever UniEval finishes more runs:
   - `python3 paper_assets/make_results_table.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out --prefer-unieval`
   - `python3 paper_assets/make_delta_plot.py --results-root /storage3-ciber/daj3/legalbench_judge_effect_runs --out-dir paper_assets/out`
   - `python3 paper_assets/sync_results_table_into_paper.py --paper-tex paper/paper.tex --table-tex paper_assets/out/results_table.tex`
3. Re-upload updated `paper/paper.tex` + PDFs after regeneration.

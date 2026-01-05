# Local LaTeX (VSCode) quick fix

Your VSCode extensions complain because `pdflatex` and `chktex` are not on `PATH` in this environment.
Since we have Conda available, the safest (no sudo) fix is to create a dedicated environment with TeX tooling.

## Create a Conda environment (recommended)

```bash
source /apps/anaconda3/etc/profile.d/conda.sh
conda create -y -n flairs_tex -c conda-forge chktex tectonic
conda activate flairs_tex
```

Then compile (recommended):

```bash
tectonic -X compile paper/paper.tex --outdir paper/build
```

## VSCode LaTeX Workshop

- Make sure VSCode is launched from a shell where `conda activate flairs_tex` is active (so it can find `tectonic` and `chktex`).
- Optional: configure LaTeX Workshop to build with Tectonic by adding this to `.vscode/settings.json` in your paper project:

```json
{
  "latex-workshop.latex.recipes": [
    {
      "name": "tectonic",
      "tools": ["tectonic"]
    }
  ],
  "latex-workshop.latex.tools": [
    {
      "name": "tectonic",
      "command": "tectonic",
      "args": ["-X", "compile", "%DOC%", "--outdir", "paper/build"]
    }
  ],
  "latex-workshop.latex.recipe.default": "tectonic"
}
```
- If you don’t want chktex linting, disable it in settings:
  - `latex-workshop.linting.chktex.enabled = false`

# Understanding MeanFlow: editable tutorial

An English mathematical companion to the generative-shortcut implementations.
It is independent of the completed experiment report and does not change
training code, checkpoints, or recorded results.

The tutorial covers the three immediate questions (time sampling, curricula,
and JVP), the MeanFlow derivation and training algorithm, a solvable Gaussian
example, and the distinctive equations in Shortcut Models, AlphaFlow, iMF,
progressive MeanFlow weighting, Consistency Models, reflow, and DDPM.

## Rebuild

Run from this directory. XeLaTeX, latexmk, and a normal TeX Live installation
with TeX Gyre fonts and the DejaVu Sans Mono font are required. The supplied figures are vector PDFs, so
Python is not needed just to rebuild the document.

Ensure your TeX Live installation's bin directory is on PATH.

    latexmk -xelatex -interaction=nonstopmode -halt-on-error meanflow_tutorial.tex

To regenerate the figures and the independent numerical checks, use Python
with the project's existing NumPy, Matplotlib, and PyTorch dependencies:

    python make_figures.py
    python verify_math.py

verify_math.py uses CPU float64 and writes math_verification.json. It does
not train a generator or implement a new experimental baseline. The sampler
figure uses 500,000 simulated draws with NumPy seed 7; the staged-curriculum
figure is explicitly illustrative.

The bibliography is embedded in the LaTeX source; no BibTeX step, model
checkpoint, dataset, or network download is needed.

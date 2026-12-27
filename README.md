# QCAV: Quantum Concept Activation Vectors

Repository: https://github.com/dev-Adhithiya/qcav

Code, figures, and IEEE manuscript for post-hoc, depth-resolved concept auditing of a frozen parameterized quantum circuit.

## Reproduce

```powershell
python -m pip install -r requirements.txt
cd src
python smoke_test.py
python run_experiments.py
python strengthen.py
python ieee_experiments.py
cd ..\paper
pdflatex qcav_paper.tex
pdflatex qcav_paper.tex
```

Fashion-MNIST is downloaded automatically on the first `ieee_experiments.py` run.

## Layout

- `src/` experiment code
- `results/` metrics JSON
- `figures/` paper figures
- `paper/qcav_paper.tex` IEEE manuscript

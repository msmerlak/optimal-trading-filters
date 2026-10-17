# Reproduce the paper

Numerical checks, figure generators and saved data for
*Optimal Trading Filters and the Value of Predictive Signals*.
This directory sits alongside `arxiv/`; it is outside the arXiv source ZIP.

## Environment and checks

From the repository root, with Python 3.11 or newer:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r reproduce/requirements.txt
.venv/bin/python reproduce/run.py
```

The requirements pin the library versions used for validation. The runner uses
a temporary Matplotlib cache and limits numerical-library threads to one unless
the caller has already set those environment variables. Its nine check groups
cover spectral factors, OU and fractional trading, Bessel predictor normalization
and causal projection, scale mixtures and signal ordering, finite windows,
cutoff filters, risk-controlled holdings, fractional-predictor formulas, initial
trading history, separable convex costs and the Gaussian spectral limit.
Formulas are compared against independent quadrature or finite-dimensional
optimization where implemented.

The default runner updates the supplemental Gaussian-limit JSON in
`additional/`. It leaves the three manuscript figure files unchanged.

## Regenerate the manuscript figures

```sh
.venv/bin/python reproduce/run.py --figures
python3 arxiv/build.py
```

| Manuscript figure | Generator | Saved data |
| --- | --- | --- |
| 1: Market and predictor memory | `plot_four_cases.py` | `data/four-case-filters-data.json` |
| 2: Predictor paths and values | `plot_predictor_paths.py` | `data/predictor-paths-data.json` |
| 3: Value and causality loss | `plot_value_heatmap.py` | `data/value-heatmap-data.json` |

The generators write PDFs and PNG previews to `../arxiv/figures/`. Data live in
`data/`. All output paths are relative to the scripts' locations, so calls with
absolute script paths also work outside the repository root. For example:

```sh
# Re-render figure 3 from the saved grid without recomputing model values.
.venv/bin/python reproduce/plot_value_heatmap.py --plot-only

# Recompute figure 1 or figure 2 independently.
.venv/bin/python reproduce/plot_four_cases.py
.venv/bin/python reproduce/plot_predictor_paths.py
```

Full regeneration recomputes quadratures, optimized rates and deterministic
simulated paths; runtime depends on the machine. Plotting requires LaTeX,
Latin Modern fonts and Poppler's `pdftoppm`. The manuscript additionally uses
REVTeX 4.2. On Debian/Ubuntu:

```sh
sudo apt-get install texlive-latex-extra texlive-fonts-recommended \
  texlive-publishers lmodern poppler-utils
```

On macOS, TeX Live/MacTeX supplies LaTeX; install Poppler separately. Building
from the supplied figure PDFs needs Python's standard library, pdfLaTeX,
BibTeX and the manuscript's TeX packages; the numerical libraries are only
needed for checks or figure generation.

## Supporting figures

`plot_bessel_time.py`, `plot_optimal_speed.py`, `plot_max_causal_value.py`,
`plot_value_phases.py`, `check_and_plot.py` and
`check_fractional_predictors.py` retain supporting experiments and write optional
outputs to `additional/`. These assets are outside both the three manuscript
figures and the arXiv source archive. Some code uses historical parameter names:
`alpha_m` corresponds to the manuscript's impact exponent `nu_m`, and `alpha_s`
to its predictor exponent `nu_s`; inspect each function's definition before
reusing parameters across checks.

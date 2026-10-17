# Optimal Trading Filters and the Value of Predictive Signals

Manuscript, figures, numerical checks and reproduction data.

- [`arxiv/`](arxiv/README.md): arXiv manuscript, bibliography, PDF and figures.
- [`reproduce/`](reproduce/README.md): standalone reproduction code, pinned
  dependencies, saved numerical data and supporting figures.

## Run the numerical checks

From the repository root, using Python 3.11 or newer:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r reproduce/requirements.txt
.venv/bin/python reproduce/run.py
```

The runner checks spectral factors and causal projections, signal-value formulas,
optimized rates and smoothness comparisons, finite-window constraints, cutoff
filters, initial trading history and separable convex costs. It limits numerical
library threads and uses a temporary Matplotlib cache. The default checks also
recompute the supplemental Gaussian-limit JSON in `reproduce/additional/`;
the three manuscript figures are regenerated only with `--figures`.

## Regenerate figures and build the paper

```sh
.venv/bin/python reproduce/run.py --figures
python3 arxiv/build.py
```

The generators write manuscript PDFs/PNG previews to `arxiv/figures/`, numerical
data to `reproduce/data/`, and optional supporting outputs to
`reproduce/additional/`. Paths are resolved from script locations, independent
of the working directory. See the [reproduction guide](reproduce/README.md) for
individual commands and the figure-to-script mapping.

Figure generation needs LaTeX, Latin Modern fonts and Poppler (`pdftoppm`).
Building the arXiv manuscript requires `pdflatex`, `bibtex` and REVTeX 4.2.
For Debian/Ubuntu, the system dependencies are:

```sh
sudo apt-get install texlive-latex-extra texlive-fonts-recommended \
  texlive-publishers lmodern poppler-utils
```

TeX Live or MacTeX provides the LaTeX dependencies on macOS; install Poppler
separately. The supplied manuscript PDF and figure PDFs can be read without
installing Python or TeX.

## Submission builds

```sh
# Rebuild and check the arXiv source archive in isolation.
python3 arxiv/package.py

```

The arXiv archive is written to `arxiv/optimal-trading-filters-arxiv.zip` and
contains the manuscript source, bibliography and three figure PDFs. The build
rejects unresolved references and overfull boxes; the archive is also compiled
after extraction. CI runs the numerical checks and arXiv packaging workflow.

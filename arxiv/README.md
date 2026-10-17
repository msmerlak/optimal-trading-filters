# arXiv manuscript

*Optimal Trading Filters and the Value of Predictive Signals*

- `optimal-trading-filters.tex`: manuscript source.
- `references.bib` / `optimal-trading-filters.bbl`: bibliography source/output.
- `optimal-trading-filters.pdf`: compiled paper.
- `figures/`: the three manuscript figures as PDF and PNG files.
- [`../reproduce/`](../reproduce/README.md): numerical checks, figure generators,
  pinned dependencies and saved data, kept separately from the submission.

## Build

From the repository root:

```sh
python3 arxiv/build.py
```

Requires pdfLaTeX, BibTeX, REVTeX 4.2 and the manuscript's TeX packages.
The build uses the supplied figure PDFs, updates the manuscript PDF/BBL, and
rejects unresolved references and overfull boxes. Intermediate files go to
`.build/`.

## Prepare the source archive

```sh
python3 arxiv/package.py
```

This rebuilds the paper and produces `optimal-trading-filters-arxiv.zip` with
only the TeX source, `.bib`, `.bbl` and three figure PDFs. It then extracts and
compiles the archive in isolation. Numerical code and data are not included.

## Reproduce the numerical work

```sh
.venv/bin/python -m pip install -r reproduce/requirements.txt
.venv/bin/python reproduce/run.py
.venv/bin/python reproduce/run.py --figures
```

The final command also regenerates the manuscript figures and their saved data;
rebuild the PDF afterwards. Environment setup, dependencies and individual
figure commands are documented in the [reproduction guide](../reproduce/README.md).
The [validation record](VALIDATION.md) describes earlier mathematical and
numerical checks; its historical notes are separate from the source archive.

## Sources

- arXiv TeX submission guidance:
  https://info.arxiv.org/help/submit_tex.html

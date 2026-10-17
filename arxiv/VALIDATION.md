# Submission validation

Baseline validation on 2026-10-14 used Python 3.11.11, NumPy 2.4.6,
SciPy 1.17.1, Matplotlib 3.11.0, and pdfTeX 1.40.29. The paper has 15 pages.
The post-review submission revision is recorded below; baseline counts and
regeneration statements refer to the earlier revision.

## Mathematical review

We reviewed the final manuscript's displayed derivations and their hypotheses:

- The adapted optimizer, gain/cost identity, and information gap follow from
  completing the square after the assumed causal change of variables.
  The domain and range assumptions in Appendix A remain necessary.
- The OU, local-cost, two-EMA, Bessel, and cutoff factors agree with their
  friction spectra and the stated Fourier convention. The normalized predictor
  spectra integrate to the specified variance.
- The coherent-signal bound follows from the anticipative spectral objective.
  Differentiation gives the stated power-law carrier frequency and OU rate.
- The beta scale-mixture identity and linearity of a fixed filter's objective
  give the rate-optimized smoothness ordering. The Gaussian spectral limit uses
  the delayed innovations factor and bounded inverse friction.
- The finite-window formula is a constrained projection. The half-line
  continuation uses the stated relative-payoff comparison and inherited impact.
- The nonlinear formula follows from conditional expectation and pointwise
  conjugacy, subject to the stated isomorphism and attainment assumptions.

We found no additional mathematical discrepancy in this review. The review
covers the final manuscript; archived drafts are retained as historical work.
Numerical checks cover the parameter sets in the scripts. They do not establish
all infinite-dimensional domain claims. A proof-assistant certification and a
complete audit of the cited literature were outside this validation.

## Numerical validation

All nine check groups passed:

| Check | Coverage |
| --- | --- |
| `check_and_plot.check()` | Spectral factors, OU values, fractional operations, kernel limits |
| `check_bessel_predictors.py` | Normalization, complex projections, independent time/frequency integrals, smooth predictors |
| `check_signal_selection.py` | Scale mixture, optimized ordering, fixed-rate reversals |
| `check_boundaries.py` | Finite-window factors, liquidation constraints, Gaussian projection |
| `check_cutoff_filters.py` | Kernel mixture, Cauchy versus derivative quadrature, cutoff optima, risk benchmark, tail cancellation |
| `check_initial_history.py` | Initialized policy, inherited impact, first-order condition, relative-payoff energy, initial limits |
| `check_convex_costs.py` | Conditional convex formula versus direct finite-tree optimization, duality and Bregman identities |
| `check_fractional_predictors.checks()` | Fractional-predictor values and finite-horizon checks |
| `plot_max_causal_value.make_data()` | Gaussian-limit quadrature, independent causal FFT projection, finite-smoothness bounds |

The cutoff check initially failed because a local impact-strength variable
named `gamma` shadowed `scipy.special.gamma`. Renaming that variable to
`strength` allowed the independent projection checks to run and pass.

The half-line checks gave maximum absolute residuals of `1.04e-9` for Abel
reconstruction and `4.94e-9` for the first-order condition. The derivative
identity had maximum relative error `3.11e-15`.

We regenerated all three manuscript figures, including their independent
integral, objective, covariance, and quadrature-refinement checks. All three
JSON data files and PNG previews are byte-for-byte identical to the files
present before reorganization. The additional Gaussian-limit data also match
byte for byte. The reported benchmark values remain:

| Quantity | Value |
| --- | --- |
| Coherent-signal bound, `nu_m=3/4`, unit beta/strength/variance | 0.28493838 |
| Best OU value | 0.16237976 |
| Best value at `nu_s=-2` | 0.21216030 |
| Preferred rate at `nu_s=-2` | 1.40638230 |
| Full Matérn-family supremum | 0.2314366783 |

## Source and archive validation

- All 93 labels and 32 cited keys resolve; environments balance and figure
  assets exist.
- The manuscript prose and equations are preserved. Its three figure paths
  now point into `figures/`.
- A fresh BibTeX/LaTeX build passes without unresolved references, duplicate
  labels, rerun requests, or overfull boxes.
- The compiled paper's extracted text and pagination match the earlier PDF.
  Visual inspection covered the title page, all three figure pages, the
  half-line appendix, and the final bibliography page.
- The source ZIP contains six files: the main `.tex`, `.bib`, `.bbl`, and three
  figure PDFs. The extracted ZIP compiles in isolation using `pdflatex` and
  the bundled bibliography.
- A relocation audit accounted for all 487 inventoried source, data, figure,
  and working files. Pre-existing deletions were preserved.

Re-run the numerical and source checks with:

```sh
.venv/bin/python reproduce/run.py --figures
python3 scripts/check_manuscript.py
bash scripts/make_arxiv_submission.sh
```

Local execution logs are in `.build/reproduction.log`,
`.build/initial-history-checks.log`, `.build/convex-cost-checks.log`, and
`.build/submission-check.log`. These build artifacts are gitignored.

## Post-review submission revision — 2026-10-17

- Clarified the Gaussian-limit centering/tail proof, convex payoff dual,
  completed-space rates, noncoercive scope, rational/improper responses,
  fixed-risk benchmark, and candidate-specific conditional-drift assumption.
  Targeted independent review found no introduced mathematical error.
- Source whitespace-word count decreased from 7666 to 7584; the prose-only
  proxy decreased from 6666 to 6574. The PDF remains 15 pages. Original
  numbered displays, labels, citations, figure blocks and assets are preserved.
- All nine current numerical groups passed again. The default runner rewrites
  its supplemental Gaussian-limit JSON; manuscript figures were not regenerated.
- The current source checker passes 94 labels and 32 cited keys. A fresh build
  and compilation of the extracted six-file source ZIP pass without layout or
  unresolved-reference errors. ZIP CRC and member bytes match current sources.
- Evidence: `../notes/trading-filters-submission/`, including `length-check.json`,
  `targeted-review.txt`, `numerical-checks.log`, `package.log`, `final-check.log`,
  and `delivery-hashes.json`. The archive is `optimal-trading-filters-arxiv.zip`.
  It has been prepared locally; it has not been uploaded to arXiv.

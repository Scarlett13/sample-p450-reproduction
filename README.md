# sample-p450-reproduction

A reproduction and re-evaluation of the computational validation in the SAMPLE
paper, on the cytochrome P450 chimera benchmark.

Coursework for Biomedical AI, Master of Computer Science, University of Antwerp.

Source paper: Rapp, J. T., Bremer, B. J. & Romero, P. A. Self-driving laboratories
to autonomously navigate the protein fitness landscape. *Nature Chemical
Engineering* **1**, 97–107 (2024).
Reference code: https://github.com/RomeroLab/SAMPLE_code
(archived at doi:10.5281/zenodo.10048592).

## What this repository does

The SAMPLE paper tests its agent in simulation before running it on a robot. It
reports a classifier accuracy and a correlation for thermostability under
ten-fold cross-validation, and it compares acquisition functions by how fast
they find a thermostable chimera.

Random cross-validation is a poor fit for a combinatorial library. A chimera
that differs from another in one block out of eight is close to a duplicate of
it, so a random split puts near-identical sequences on both sides of the fold
boundary and the model is scored partly on sequences it has effectively seen.
Here that risk is measurable rather than hypothetical: 649 pairs of sequences
sit at block-distance 1, and 475 of the 518 have at least one such neighbour.

This repository re-runs the validation under a split design that prevents that,
and checks by test — not by assertion — that the agent never reads a measurement
it has not paid for.

### The three questions

1. How much does random cross-validation inflate measured model quality on this
   benchmark?
2. Does the paper's strategy comparison survive a leak-free evaluation?
3. Is the Gaussian process surrogate well behaved over the course of a run?

## Headline results

Model quality, pooled out of fold:

| Split | Balanced accuracy | AUROC | Pearson r | MAE (°C) |
|---|---|---|---|---|
| Buffered grouped 10-fold | 0.805 | 0.884 | 0.796 | 2.171 |
| Block-holdout | 0.721 | 0.802 | 0.575 | 3.390 |
| Random 10-fold (leaky baseline) | 0.823 | 0.895 | 0.806 | 2.085 |

- Random cross-validation inflates balanced accuracy by about 1.8 points and
  AUROC by 0.011. The intervals exclude zero. The effect is smaller than the
  near-duplicate structure of the library would suggest.
- The paper's central claim reproduces: both probability-weighted acquisition
  functions beat random selection, and both reach either target in every one of
  the 1,000 trials.
- Plain upper-confidence-bound selection is **worse than random** on the primary
  statistic. This is specific to the main study's configuration, not a property
  of the rule: it reverses under several sensitivity settings.
- The Gaussian process gives no advantage in point prediction over logistic and
  ridge regression on these features, under any split, to three decimal places.
  Its contribution is the uncertainty estimate, which the acquisition functions
  need.

The full write-up, with every table filled from the result CSVs, is in
`docs/REPORT.md`.

## Data

The data files are the ones distributed with the reference code and are used
unmodified and read-only. Their SHA-256 hashes are checked at every run, and the
loader refuses to proceed if any count below fails to match.

| Quantity | Value |
|---|---|
| Design space | 3⁸ = 6,561 chimeras (3 parents, 8 blocks) |
| Study set | 518 sequences |
| Active, with measured T50 | 187 |
| Confirmed non-functional | 331 |
| T50 range | 39.2 – 64.4 °C (mean 50.3, median 50.3) |
| Alignment length | 466 positions (259 constant, 207 polymorphic) |
| One-hot feature dimension | 746 (259 constant + 487 polymorphic) |

### Thermostability targets

Both targets come from the authors' own analysis script,
`analyze_batch_simulation.py` in `RomeroLab/SAMPLE_code`:

```python
temp_thresh = (max(T50s)-min(T50s))*0.9 + min(T50s) # 90% of the max
#temp_thresh = np.percentile(T50s,95) # 95th percentile
#temp_thresh = max(T50s) - 1
```

- **61.88 °C** — the active line, 90% of the way from the lowest to the highest
  measured T50. Met by 3 of 518 sequences.
- **58.80 °C** — the authors' commented-out alternative, the 95th percentile
  (58.71), rounded up to the nearest observed value. Met by 10 of 518.

The second target is reported because an endpoint met by three sequences is too
noisy to compare strategies on. Both are hard-coded constants, never recomputed
at run time, and both are compared with `>=`. Recomputing a percentile at run
time would let a numpy change move the target silently.

## Method

**Encoding.** One-hot over (block, alignment position, amino acid) across all 466
positions. The 259 constant positions are kept on purpose: under a `DotProduct`
kernel they add a fixed offset to every inner product and act as the model's
intercept, without which the prior pulls predictions toward zero while the
observed values sit near 50 °C. The encoding takes no labels, so it is built
once, before any split.

**Model.** A Gaussian process classifier on all 518 sequences and a Gaussian
process regressor on the 187 active ones, both with
`DotProduct(sigma_0=1) + WhiteKernel(noise_level=1)` from the reference
implementation. Both parameters are then fitted by maximising the log marginal
likelihood on each fold's training data. Nothing is selected on held-out
performance and no grid search is run. Logistic regression and ridge are carried
alongside as baselines.

**Splits.**

- *Buffered grouped 10-fold* — sequences are clustered by block-composition
  Hamming distance with complete linkage at a threshold of 2, and whole clusters
  go to one fold. Training rows within distance 1 of a test row are then dropped.
  Metrics are pooled out of fold, never averaged across folds.
- *Block-holdout* — every chimera taking a given parent at a given block is held
  out together. A stress test, not the primary split. It takes no buffer, for a
  reason set out in the specification.
- *Random 10-fold* — kept and reported as a labelled leaky baseline, so the size
  of the leak is a measured quantity rather than an argument.

**Simulation.** 1,000 independent trials per strategy, 100 experiments per trial
counting the initial draw, four strategies: random, UCB (β = 2), UCB-positive,
Expected UCB. The primary statistic, declared in advance, is the area under the
best-so-far curve.

**Leakage control.** Hidden measurements sit behind an interface that only
returns a value through `reveal(index)`. Six tests enforce this. The strongest,
`test_selection_invariant_to_hidden_labels`, permutes the hidden values of every
candidate the agent did not select and re-runs from the same seed: if the agent
had read them, the run would diverge.

## Reproducibility

Every run records the commit, the library versions and the SHA-256 of the
specification, and **refuses to start from a working tree whose code or data
differs from that commit** unless `--allow-dirty` is passed, in which case the
result is labelled untraceable.

The main study was first run before that check existed, so its results were not
traceable. It was re-run from a clean tree at commit `7f11c74`, and all 167
result files that both runs wrote came out identical byte for byte. That turned
a design claim into a measurement.

Reference environment:

| | |
|---|---|
| Python | 3.14.2 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |
| Platform | Windows 11 |

These are not the versions the SAMPLE authors used, whose code dates from 2023.
That is why the result is reported as "the claim reproduces" rather than "the
numbers match".

`docs/specification.pdf` is frozen. Its SHA-256 is recorded inside the result
files, so editing it breaks the chain that ties those results to the document
that governed them.

## Layout

```
data/     raw .data and .aln files, unmodified, read-only
src/
  dataset.py        parse the files, rebuild the 518-set, assert the counts
  features.py       one-hot encoding; takes no labels
  splits.py         grouped CV and block-holdout, with distance assertions
  models.py         GP classifier, GP regressor, baselines, fallback logic
  acquisition.py    the four selection strategies
  simulate.py       the active-learning loop; the selector never sees hidden y
  analyse.py        trajectory statistics: curves, targets, paired tests
  model_quality.py  pooled out-of-fold evaluation under the three splits
  diagnostics.py    per-fit GP records, fallback and noise-bound statistics
  intervals.py      bootstrap, Wilson, t and Welch; every interval carries
                    its method and its resampling unit
  sensitivity.py    sensitivity configurations and the restricted-seed baseline
  plots.py          the figures a run writes, and the shared colours and
                    drawing helpers
  figures.py        assembles the report figures from the result CSVs and
                    records the commit they were drawn at
  report_plots.py   draws the six report figures at their placed widths
  run.py            runs the trials, aggregates, writes the CSVs
  main.py           CLI only: argument parsing and dispatch
tests/    the six leakage tests plus unit tests per module
tools/
  build_report.py   fills the tables in docs/REPORT.md from the result CSVs
docs/     specification.pdf (frozen), REPORT.md
results/  run outputs, git-ignored, except results/figures/
```

`results/figures/` holds the six report figures, the CSVs behind them, and a
`settings.json` recording the commit they were drawn at and that the tree was
clean. Each figure is drawn at the width it is placed at, so its text appears at
its printed size rather than shrunk by a scaling factor.

## Setup on Windows

Clone with line-ending conversion off, or the data files will be corrupted:

```
git config --global core.autocrlf false
git clone <this repository>
cd sample-p450-reproduction
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

## Running

```
python -m src.main --out results --n-jobs 6
python -m src.main --sensitivity all --main-results results --out results --n-jobs 6
python -m src.main --figures --main-results results
python tools/build_report.py . . --compare-with results_untraceable
```

The main study takes about 70 minutes at `--n-jobs 6` on six physical cores, and
roughly 4 hours serially. Results are bit-identical for any `--n-jobs`: BLAS is
pinned to one thread per worker and the per-trial seed is the only source of
randomness. A run with any size other than the declared one is labelled a smoke
run.

The last command only applies if you have an earlier run to compare against;
drop `--compare-with` otherwise.

Note that the entry module needs an `if __name__ == "__main__":` guard. `joblib`
on Windows spawns processes rather than forking, so without it the child
processes re-import the module and the run hangs.

Tests:

```
.venv\Scripts\python.exe -m pytest -q
```

389 tests, all passing on a fresh clone.

## Attribution

The data files and the reference implementation are the work of the Romero Lab
and are used under their own terms. Everything in `src/`, `tests/`, `tools/` and
`docs/` is work for this course.

Part of the implementation was written by an AI coding agent working to
`docs/specification.pdf`, which fixed every methodological choice in advance.
Which parts, and which decisions were made by the group, is set out in the agent
development record submitted with the report.

## References

Rapp, J. T., Bremer, B. J. & Romero, P. A. Self-driving laboratories to
autonomously navigate the protein fitness landscape. *Nature Chemical
Engineering* **1**, 97–107 (2024).

Otey, C. R. et al. Structure-guided recombination creates an artificial family
of cytochromes P450. *PLoS Biology* **4**, e112 (2006).

Li, Y. et al. A diverse family of thermostable cytochrome P450s created by
recombination of stabilizing fragments. *Nature Biotechnology* **25**, 1051–1056
(2007).

Valavi, R. et al. blockCV: an R package for generating spatially or
environmentally separated folds for k-fold cross-validation of species
distribution models. *Methods in Ecology and Evolution* **10**, 225–232 (2019).

Pedregosa, F. et al. Scikit-learn: machine learning in Python. *Journal of
Machine Learning Research* **12**, 2825–2830 (2011).

Harris, C. R. et al. Array programming with NumPy. *Nature* **585**, 357–362
(2020).

Virtanen, P. et al. SciPy 1.0: fundamental algorithms for scientific computing
in Python. *Nature Methods* **17**, 261–272 (2020).

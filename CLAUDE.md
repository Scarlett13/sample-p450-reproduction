# Bayesian optimization on a protein fitness landscape

## Context
Course project for Biomedical AI, Master of Computer Science, University of Antwerp.
We reproduce and stress-test the machine-learning method of Rapp, Bremer & Romero,
Nature Chemical Engineering 1, 97-107 (2024). The data and the authors' reference
code are public: github.com/RomeroLab/SAMPLE_code, Zenodo 10.5281/zenodo.10048592.
In practice this is a tabular machine-learning project: 518 rows, 746 one-hot
columns, two scikit-learn models, four selection rules. There is no laboratory
work, no sequence design and no new biology in this repository.

## Hard rules
1. `data/` is read-only. Never edit, regenerate, reformat, rename or move anything
   in it. If a parse fails, fix the parser, not the file.
2. No network access. Everything needed is already in `data/`.
3. `docs/specification.pdf` decides everything. If the code and the spec disagree,
   the spec wins. If the spec is silent on a choice, STOP and ask me. Do not pick.
4. `reference/` is for reading only. Never import from it, never copy a file out of
   it. Cite it in a comment when you follow its behaviour: `# ref: sim.py L23`.
5. Tests first, for every module. A module is not finished until its own tests pass
   and the full suite still passes.
6. No notebooks. Plain `.py` modules under `src/`, plus one CLI entry point.
7. Every random seed is explicit and passed in. Never read a global seed, never call
   `np.random.seed` inside a module, never leave a seed unset.
8. Do not tune hyperparameters. They are fixed in advance in spec section 2.3.
9. Dependencies: numpy, scipy, scikit-learn, pandas, matplotlib, pytest. Nothing
   else. Do not add a package without asking.
10. Keep each module under about 200 lines. If it grows past that, the design is
    wrong - say so instead of writing more.
11. This project runs on native Windows, not WSL or Linux. Every path is built with
    pathlib.Path - never a hard-coded "/" and never string concatenation. Open
    every text file with encoding="utf-8". When a test spawns a second process,
    use sys.executable, never the literal string "python".

## Verified numbers - assert these, do not recompute them from theory
- 518 sequences in the study set
- 187 active (a measured T50), 331 confirmed non-functional. Balance 36% / 64%
- T50 range 39.2 to 64.4 C; mean 50.3
- 466 alignment positions, of which 207 are polymorphic
- 746 one-hot features
- Full combinatorial space 3^8 = 6561 (8 blocks, 3 parents)
- Paper's target 61.88 C = 39.2 + 0.9 * 25.2, met by exactly 3 of 518 sequences
- Softer target 58.8 C (95th percentile), met by 10 of 518
If a computed number disagrees with this list, the code is wrong. Stop and report
it. Do not change the list.

## The rule that matters most
In `simulate.py`, a hidden measurement must never reach a model, an acquisition
function, or a selection decision. Only measurements the loop has already "paid
for" are visible. Every function that touches hidden values must say so in its
name, and must be called only by the code that reveals a measurement after a
choice is already made.

## Style
- Type hints on every public function.
- Docstrings say what, and cite the spec section that fixed the choice.
- No clever one-liners. This code gets read by a professor, not by a compiler.
- Prefer an assertion with a message over a comment.
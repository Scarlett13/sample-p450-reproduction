"""Sensitivity runs: configurations, restricted-seed baseline, ranking comparison (spec 3.6).

Each run changes one thing about the main study and uses all four strategies,
200 trials and seeds 0-199, a prefix of the main study's seeds. It is compared
with the main study restricted to those same 200 seeds, so a difference cannot
be an artefact of trial count.

Did the ranking move? Both rankings, by mean AUC, are printed side by side, and
the six pairs are listed for both studies. The criterion is a change of sign in
a pair's median difference. A p-value crossing 0.05 is a threshold artefact: it
is flagged, but it never decides. Power is matched, so a change in significance
cannot come from trial count either (POWER_NOTE).

Medians within ZERO_TOLERANCE of zero have no sign. A median that is zero in
one study only is flagged (touches_zero), and is not a reversal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.analyse import ALPHA, AUC, PairedResult, paired_comparisons, snap_zeros, strategy_means
from src.dataset import StudySet
from src.features import encode, encode_compact
from src.intervals import N_RESAMPLES, Interval
from src.models import DOT_PRODUCT, MATERN
from src.simulate import Trajectory

SENSITIVITY_SEED = 0
SENSITIVITY_TRIALS = 200
SENSITIVITY_BUDGET = 100
REDUCED = "REDUCED-TRIAL RUN: 200 trials (seeds 0-199), not the 1,000-trial main study"
POWER_NOTE = ("Power is matched: both studies use the same seeds, so a change in significance cannot come from "
              "trial count. Significance changes are flagged but are not the criterion; only a change of sign "
              "in a pair's median difference is.")


@dataclass(frozen=True)
class SensitivityConfig:
    """The main study with one thing changed."""

    name: str
    what: str
    kernel: str = DOT_PRODUCT
    encoding: str = "one_hot_746"
    n_init: int = 1


CONFIGS = {config.name: config for config in (
    SensitivityConfig("matern", "Matern(nu=2.5) kernel, regressor with normalize_y", kernel=MATERN),
    SensitivityConfig("compact24", "compact 24-dim encoding (8 blocks x 3 parents)", encoding="compact_24"),
    *(SensitivityConfig(f"n_init_{n}", f"N_init = {n}", n_init=n) for n in (1, 3, 5, 10, 15)),
)}


def is_official(trials: int, budget: int) -> bool:
    """True only at the spec 3.6 settings; anything smaller is a smoke test of the code."""
    return trials == SENSITIVITY_TRIALS and budget == SENSITIVITY_BUDGET


def run_label(config: SensitivityConfig, trials: int, budget: int) -> str:
    """The label on every table and figure of the run."""
    kind = REDUCED if is_official(trials, budget) else f"SMOKE RUN of a sensitivity check ({trials} trials), not a result"
    return f"{kind}; {config.what}"


def features_for(config: SensitivityConfig, study: StudySet) -> np.ndarray:
    if config.encoding == "compact_24":
        return encode_compact(study.blocks)
    return encode(study.blocks, study.polymorphic_positions, study.alignment)


def restrict_to_seeds(
    by_strategy: dict[str, list[Trajectory]], seeds: Sequence[int],
) -> dict[str, list[Trajectory]]:
    """The main study restricted to exactly these seeds, per strategy; raises if any is missing."""
    wanted = set(seeds)
    restricted = {}
    for name, trajectories in by_strategy.items():
        kept = [t for t in trajectories if t.seed in wanted]
        if len(kept) != len(wanted) or {t.seed for t in kept} != wanted:
            raise ValueError(f"main study, {name}: needs each of the {len(wanted)} sensitivity seeds once, "
                             f"found {len(kept)} trials")
        restricted[name] = kept
    return restricted


# --- the comparison -------------------------------------------------------------

@dataclass(frozen=True)
class RankRow:
    strategy: str
    n_trials: int
    main_rank: int
    main_mean_auc: float
    main_mean_auc_interval: Interval
    sensitivity_rank: int
    sensitivity_mean_auc: float
    sensitivity_mean_auc_interval: Interval


@dataclass(frozen=True)
class PairChange:
    strategy_a: str
    strategy_b: str
    main_median_difference: float
    main_median_difference_interval: Interval
    main_p_holm: float
    sensitivity_median_difference: float
    sensitivity_median_difference_interval: Interval
    sensitivity_p_holm: float
    sign_changed: bool  # the criterion
    touches_zero: bool  # zero in exactly one study: no sign to compare, not a reversal
    significance_changed: bool  # flagged only, never the criterion


@dataclass(frozen=True)
class Comparison:
    ranking: tuple[RankRow, ...]
    pairs: tuple[PairChange, ...]

    @property
    def ranking_moved(self) -> bool:
        """Spec 3.6: some pair's median difference changed sign."""
        return any(pair.sign_changed for pair in self.pairs)


def _pair_change(main: PairedResult, sensitivity: PairedResult) -> PairChange:
    assert (main.strategy_a, main.strategy_b) == (sensitivity.strategy_a, sensitivity.strategy_b)
    signs = np.sign(snap_zeros(np.array([main.median_difference, sensitivity.median_difference])))
    return PairChange(
        main.strategy_a, main.strategy_b,
        main.median_difference, main.median_difference_interval, main.p_pratt_holm,
        sensitivity.median_difference, sensitivity.median_difference_interval, sensitivity.p_pratt_holm,
        sign_changed=bool(signs[0] * signs[1] < 0),
        touches_zero=bool((signs == 0).sum() == 1),
        significance_changed=(main.p_pratt_holm < ALPHA) != (sensitivity.p_pratt_holm < ALPHA),
    )


def _ranks(means: list[float]) -> list[int]:
    """1 = highest mean AUC."""
    order = np.argsort(-np.asarray(means), kind="stable")
    ranks = np.empty(len(means), dtype=int)
    ranks[order] = np.arange(1, len(means) + 1)
    return ranks.tolist()


def compare(
    main: dict[str, list[Trajectory]], sensitivity: dict[str, list[Trajectory]], *, seed: int,
    n_resamples: int = N_RESAMPLES,
) -> Comparison:
    """Rankings by mean AUC and all pairs, main study vs sensitivity run, on the same seeds."""
    if list(main) != list(sensitivity):
        raise ValueError(f"both studies must have the same strategies, got {list(main)} and {list(sensitivity)}")
    main = restrict_to_seeds(main, sorted({t.seed for ts in sensitivity.values() for t in ts}))
    budgets = {t.budget for study in (main, sensitivity) for ts in study.values() for t in ts}
    if len(budgets) != 1:
        raise ValueError(f"both studies must use the same budget, got {sorted(budgets)}")
    main_means, other_means = (strategy_means(study, AUC, seed=seed, n_resamples=n_resamples)
                               for study in (main, sensitivity))
    main_ranks, other_ranks = (_ranks([row.mean for row in rows]) for rows in (main_means, other_means))
    ranking = tuple(RankRow(m.strategy, m.n_trials, mr, m.mean, m.mean_interval, sr, s.mean, s.mean_interval)
                    for m, s, mr, sr in zip(main_means, other_means, main_ranks, other_ranks))
    pairs = tuple(_pair_change(a, b) for a, b in zip(
        paired_comparisons(main, AUC, seed=seed, n_resamples=n_resamples),
        paired_comparisons(sensitivity, AUC, seed=seed, n_resamples=n_resamples)))
    return Comparison(ranking, pairs)


def comparison_text(comparison: Comparison, label: str) -> str:
    """The comparison as printed: both rankings side by side, the pairs beneath, the verdict."""
    lines = [label, "", "Ranking by mean AUC (C), main study restricted to the same seeds | this run:"]
    for row in comparison.ranking:
        lines.append(f"  {row.strategy}: rank {row.main_rank}, {row.main_mean_auc:.2f} {row.main_mean_auc_interval} | "
                     f"rank {row.sensitivity_rank}, {row.sensitivity_mean_auc:.2f} {row.sensitivity_mean_auc_interval}")
    lines += ["", "Pairs, median paired AUC difference (C) and Holm p, main | this run:"]
    for pair in comparison.pairs:
        flags = [text for flag, text in ((pair.sign_changed, "SIGN CHANGED"),
                                         (pair.touches_zero, "zero in one study, no reversal"),
                                         (pair.significance_changed, "significance changed (not the criterion)"))
                 if flag]
        lines.append(f"  {pair.strategy_a} - {pair.strategy_b}: "
                     f"{pair.main_median_difference:+.3f} {pair.main_median_difference_interval} "
                     f"p={pair.main_p_holm:.3g} | {pair.sensitivity_median_difference:+.3f} "
                     f"{pair.sensitivity_median_difference_interval} p={pair.sensitivity_p_holm:.3g}"
                     + (f"  [{'; '.join(flags)}]" if flags else ""))
    verdict = "MOVED" if comparison.ranking_moved else "did not move"
    lines += ["", f"The ranking {verdict} (criterion: a change of sign in a pair's median difference).", POWER_NOTE]
    return "\n".join(lines) + "\n"

"""Evaluate fixed Best-of-K policies on randomized recommendation observations.

The K/N estimator requires uniform logging over the candidate pool. This file
only computes the estimator and paired user-cluster bootstrap; it does not
claim to verify that logging assumption or construct counterfactual features.
"""

from __future__ import annotations

from itertools import combinations, permutations
from math import comb, factorial
from typing import Any

import numpy as np
import polars as pl


RANKERS = ("EU", "Completion", "Video score")
OUTCOMES = {
    "is_like": "Likes",
    "is_follow": "Follows",
    "is_forward": "Shares",
    "is_comment": "Comments",
    "is_profile_enter": "Profile visits",
    "is_hate": "Dislikes",
}


def _winner_indices(scores: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    """Break exact score ties using keys independent of logged-item position."""
    maximum = scores.max(axis=1, keepdims=True)
    tied = scores == maximum
    return np.argmax(np.where(tied, tie_keys[:, :, None], -np.inf), axis=1)


def evaluate(
    sample: pl.DataFrame,
    scores: np.ndarray,
    seed: int = 20261104,
    bootstrap_draws: int = 1000,
) -> dict[str, Any]:
    """Estimate three policy values and paired uncertainty for six outcomes.

    ``scores`` has shape (observations, K, 3), with the logged video in column
    zero and rankers ordered EU, Completion, Video score. All rows are retained,
    including zero plays and zero engagement. Bootstrap users are sampled with
    replacement; every policy shares the same bootstrap weights and denominator.
    """
    scores = np.asarray(scores)
    n = sample.height
    if scores.ndim != 3 or scores.shape[0] != n or scores.shape[2] != len(RANKERS):
        raise ValueError("scores must have shape (sample rows, K, 3)")
    k = scores.shape[1]
    if n == 0 or k < 2 or bootstrap_draws < 2:
        raise ValueError("Need observations, at least two candidates, and two bootstrap draws")
    if not np.isfinite(scores).all():
        raise ValueError("Every candidate score must be finite")
    required = ["context_id", "user_id", *OUTCOMES]
    missing = sorted(set(required) - set(sample.columns))
    if missing:
        raise ValueError(f"Missing sample columns: {missing}")
    if any(sample[column].null_count() for column in required):
        raise ValueError("Context identifiers, user identifiers, and outcomes must be complete")
    if sample["context_id"].n_unique() != n:
        raise ValueError("context_id must identify each sampled observation uniquely")
    y = sample.select(list(OUTCOMES)).to_numpy().astype(np.float64, copy=False)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Engagement outcomes must be binary zero/one labels")
    _, user_codes = np.unique(sample["user_id"].to_numpy(), return_inverse=True)
    g = int(user_codes.max()) + 1
    if g < 2:
        raise ValueError("At least two users are required for a user-cluster bootstrap")

    tie_rng = np.random.default_rng(seed)
    tie_keys = tie_rng.random((n, k))
    winners = _winner_indices(scores, tie_keys)
    matched = winners == 0
    tie_counts = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1)
    outcome_count = len(OUTCOMES)
    # The first six columns estimate the random policy. Subsequent blocks of
    # six estimate EU, Completion, and Video score with K * outcome * match.
    contributions = np.column_stack([
        y, *[k * y * matched[:, r, None] for r in range(len(RANKERS))]
    ])
    user_n = np.bincount(user_codes, minlength=g).astype(np.float64)
    user_sums = np.column_stack([
        np.bincount(user_codes, weights=contributions[:, j], minlength=g)
        for j in range(contributions.shape[1])
    ])
    point = user_sums.sum(axis=0) / n
    bootstrap_rng = np.random.default_rng(seed + 1)
    bootstrap = np.empty((bootstrap_draws, contributions.shape[1]), dtype=np.float64)
    cluster_probabilities = np.full(g, 1.0 / g)
    smallest_bootstrap_n = np.inf
    largest_bootstrap_n = 0.0
    for start in range(0, bootstrap_draws, 32):
        stop = min(start + 32, bootstrap_draws)
        multiplicities = bootstrap_rng.multinomial(g, cluster_probabilities, size=stop - start)
        denominators = multiplicities @ user_n
        bootstrap[start:stop] = (multiplicities @ user_sums) / denominators[:, None]
        smallest_bootstrap_n = min(smallest_bootstrap_n, float(denominators.min()))
        largest_bootstrap_n = max(largest_bootstrap_n, float(denominators.max()))

    def interval(values: np.ndarray) -> tuple[float, float]:
        """Return the 2.5% and 97.5% quantiles of the bootstrap values (a 95% interval)."""
        low, high = np.quantile(values, [0.025, 0.975])
        return float(low), float(high)

    common = {"n_observations": n, "n_users": g, "k": k}
    policy_rows = []
    outcome_rows = []
    pair_rows = []
    diagnostic_rows = []
    for outcome_index, (outcome, label) in enumerate(OUTCOMES.items()):
        base_low, base_high = interval(bootstrap[:, outcome_index])
        outcome_rows.append({
            **common, "outcome": outcome, "outcome_label": label,
            "events": int(y[:, outcome_index].sum()),
            "random_value_percent": 100 * float(point[outcome_index]),
            "random_ci95_percent_low": 100 * base_low,
            "random_ci95_percent_high": 100 * base_high,
        })
        for r, ranker in enumerate(RANKERS):
            column = (r + 1) * outcome_count + outcome_index
            low, high = interval(bootstrap[:, column])
            lift_bootstrap = bootstrap[:, column] - bootstrap[:, outcome_index]
            lift_low, lift_high = interval(lift_bootstrap)
            policy_rows.append({
                **common, "outcome": outcome, "outcome_label": label, "ranker": ranker,
                "policy_value": float(point[column]),
                "policy_value_percent": 100 * float(point[column]),
                "ci95_percent_low": 100 * low, "ci95_percent_high": 100 * high,
                "lift_vs_random_pp": 100 * float(point[column] - point[outcome_index]),
                "lift_ci95_pp_low": 100 * lift_low, "lift_ci95_pp_high": 100 * lift_high,
                "logged_matches": int(matched[:, r].sum()),
                "matched_events": int(y[matched[:, r], outcome_index].sum()),
            })
        for first, second in combinations(range(len(RANKERS)), 2):
            a = (first + 1) * outcome_count + outcome_index
            b = (second + 1) * outcome_count + outcome_index
            low, high = interval(bootstrap[:, a] - bootstrap[:, b])
            pair_rows.append({
                **common, "outcome": outcome, "outcome_label": label,
                "ranker_a": RANKERS[first], "ranker_b": RANKERS[second],
                "comparison": f"{RANKERS[first]} - {RANKERS[second]}",
                "difference_pp": 100 * float(point[a] - point[b]),
                "ci95_pp_low": 100 * low, "ci95_pp_high": 100 * high,
                "ci95_excludes_zero": bool(low > 0 or high < 0),
            })
    for r, ranker in enumerate(RANKERS):
        matches = int(matched[:, r].sum())
        diagnostic_rows.append({
            **common, "ranker": ranker,
            "logged_matches": matches,
            "match_rate_percent": 100 * matches / n,
            "reference_match_rate_percent_if_uniform": 100 / k,
            "effective_sample_size": matches,
            "candidate_sets_with_score_ties": int((tie_counts[:, r] > 1).sum()),
            "matched_likes": int(y[matched[:, r], 0].sum()),
        })
    summary = {
        **common,
        "ranker_order": list(RANKERS),
        "outcomes": OUTCOMES,
        "seed": seed,
        "tie_seed": seed,
        "bootstrap_seed": seed + 1,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_method": "Paired percentile bootstrap, resampling users with replacement",
        "bootstrap_denominator": "Actual number of rows in each resampled collection of user clusters",
        "smallest_bootstrap_rows": int(smallest_bootstrap_n),
        "largest_bootstrap_rows": int(largest_bootstrap_n),
        "tie_method": "Common independent uniform tie keys across all three rankers",
        "estimator": "K / N * sum(observed outcome * indicator logged candidate wins)",
        "logging_assumption": "Logged item uniform over the same pool used to sample K-1 other candidates",
        "estimand": "One-step engagement when selecting the best of a uniform K-item candidate set at logged contexts",
        "zero_outcome_rows_retained": True,
        "values_clipped_to_unit_interval": False,
        "bootstrap_conditions_on": "Frozen rankers, sampled candidate sets, and tie keys",
    }
    return {
        "policy_values": pl.DataFrame(policy_rows),
        "pairwise_differences": pl.DataFrame(pair_rows),
        "winner_diagnostics": pl.DataFrame(diagnostic_rows),
        "outcome_summary": pl.DataFrame(outcome_rows),
        "summary": summary,
    }


def run_contract_tests() -> dict[str, Any]:
    """Check unbiasedness and tie handling by enumerating a small population."""
    m, k = 4, 3
    pool_scores = np.array([
        [0.1, 1.0, 0.0], [0.9, 1.0, 0.0],
        [0.6, 0.0, 0.0], [0.3, 0.0, 0.0],
    ])
    reward = np.array([0.0, 1.0, 0.0, 1.0])
    estimator_mean = np.zeros(len(RANKERS))
    target_mean = np.zeros(len(RANKERS))
    logging_cases = m * comb(m - 1, k - 1) * factorial(k)
    target_cases = comb(m, k) * factorial(k)
    for logged in range(m):
        for others in combinations([v for v in range(m) if v != logged], k - 1):
            candidate = np.array([logged, *others])
            for keys in permutations(range(k)):
                winners = _winner_indices(pool_scores[candidate][None, :, :], np.array(keys)[None, :])[0]
                estimator_mean += k * reward[logged] * (winners == 0) / logging_cases
    for candidate_tuple in combinations(range(m), k):
        candidate = np.array(candidate_tuple)
        for keys in permutations(range(k)):
            winners = _winner_indices(pool_scores[candidate][None, :, :], np.array(keys)[None, :])[0]
            target_mean += reward[candidate[winners]] / target_cases
    if not np.allclose(estimator_mean, target_mean, atol=1e-12, rtol=0):
        raise AssertionError("Finite-population unbiasedness failed, including tied scores")
    sample = pl.DataFrame({
        "context_id": np.arange(4), "user_id": [0, 0, 1, 1],
        **{column: [0, 0, 0, 1] if column == "is_like" else [0, 0, 0, 0] for column in OUTCOMES},
    })
    scores = np.repeat(pool_scores[None, :3, :], 4, axis=0)
    small = evaluate(sample, scores, seed=10, bootstrap_draws=50)
    if small["summary"]["n_observations"] != 4:
        raise AssertionError("Zero-outcome rows were removed")
    baseline_like = small["outcome_summary"].filter(pl.col("outcome") == "is_like")["random_value_percent"][0]
    if baseline_like != 25.0:
        raise AssertionError("The random baseline did not retain zero labels")
    if small["policy_values"].filter(pl.col("outcome") != "is_like")["policy_value"].sum() != 0:
        raise AssertionError("Zero outcomes must produce zero policy values")
    return {
        "finite_population_unbiasedness": "passed",
        "ties_including_all_equal_scores": "passed",
        "zero_outcomes_retained": "passed",
        "maximum_enumerated_bias": float(np.max(np.abs(estimator_mean - target_mean))),
        "enumerated_policy_values": target_mean.tolist(),
    }


def _logged_candidate_ranks(scores: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    """Integer ranks of column zero, with independent shared random tie keys."""
    if tie_keys.shape != scores.shape[:2]:
        raise ValueError("Tie keys must have shape (observations, candidates)")
    ranks = np.empty((scores.shape[0], scores.shape[2]), dtype=np.int32)
    for r in range(scores.shape[2]):
        values = scores[:, :, r]
        logged = values[:, :1]
        higher = (values > logged).sum(axis=1)
        tied_ahead = ((values == logged) & (tie_keys > tie_keys[:, :1])).sum(axis=1)
        ranks[:, r] = 1 + higher + tied_ahead
    return ranks


def evaluate_top_q(
    sample: pl.DataFrame,
    scores: np.ndarray,
    q_percentages: tuple[float, ...] = (1, 2, 5, 10, 20),
    seed: int = 20261106,
    bootstrap_draws: int = 1000,
) -> dict[str, Any]:
    """Compute logged ranks once, then evaluate the existing like comparison."""
    scores = np.asarray(scores)
    n = sample.height
    if scores.ndim != 3 or scores.shape[0] != n or scores.shape[2] != len(RANKERS):
        raise ValueError("scores must have shape (sample rows, total candidates, 3)")
    if n == 0 or scores.shape[1] < 2 or bootstrap_draws < 2:
        raise ValueError("Need observations, at least two candidates, and two bootstrap draws")
    if not np.isfinite(scores).all():
        raise ValueError("Every candidate score must be finite")
    tie_keys = np.random.default_rng(seed).random(scores.shape[:2])
    ranks = _logged_candidate_ranks(scores, tie_keys)
    result = evaluate_top_q_from_ranks(
        sample, ranks, scores.shape[1], q_percentages=q_percentages,
        outcome="is_like", seed=seed, bootstrap_draws=bootstrap_draws,
    )
    tied_rows = {
        ranker: int(((scores[:, :, r] == scores[:, :1, r]).sum(axis=1) > 1).sum())
        for r, ranker in enumerate(RANKERS)
    }
    result["rank_diagnostics"] = result["rank_diagnostics"].with_columns(
        pl.col("ranker").replace_strict(tied_rows, return_dtype=pl.Int64).alias("logged_score_tied_rows")
    )
    result["summary"]["ranks_source"] = "Computed once from the supplied candidate scores"
    return result


def evaluate_top_q_from_ranks(
    sample: pl.DataFrame,
    ranks: np.ndarray,
    total_candidates: int,
    q_percentages: tuple[float, ...] = (1, 2, 5, 10, 20),
    outcome: str = "is_like",
    seed: int = 20261106,
    bootstrap_draws: int = 1000,
) -> dict[str, Any]:
    """Recompute an outcome's Top-q SNIPS statistics from saved integer ranks.

    This function does not read model scores, regenerate candidates, or score
    videos. Reusing the seed across outcomes gives identical user-bootstrap
    draws. Every model/q ratio uses its own selected-impression denominator.
    """
    n = sample.height
    if n == 0 or bootstrap_draws < 2:
        raise ValueError("Need observations and at least two bootstrap draws")
    if not isinstance(total_candidates, (int, np.integer)) or total_candidates < 2:
        raise ValueError("total_candidates must be an integer at least two")
    ranks = np.asarray(ranks)
    if ranks.shape != (n, len(RANKERS)):
        raise ValueError("ranks must have shape (sample rows, 3)")
    if not np.issubdtype(ranks.dtype, np.number) or not np.isfinite(ranks).all():
        raise ValueError("Saved ranks must be finite numbers")
    if not np.equal(ranks, np.rint(ranks)).all() or np.any((ranks < 1) | (ranks > total_candidates)):
        raise ValueError("Saved ranks must be integers between one and total_candidates")
    ranks = ranks.astype(np.int32, copy=False)
    required = ["context_id", "user_id", outcome]
    if not set(required).issubset(sample.columns):
        raise ValueError(f"Missing sample columns: {sorted(set(required)-set(sample.columns))}")
    if any(sample[column].null_count() for column in required):
        raise ValueError("Identifiers and observed outcomes must be complete")
    if not np.array_equal(sample["context_id"].to_numpy(), np.arange(n)):
        raise ValueError("Rows must be ordered by context_id, exactly 0,...,N-1")
    y = sample[outcome].to_numpy().astype(np.float64, copy=False)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{outcome} must be a binary observed label")
    label = OUTCOMES.get(outcome, outcome)
    lower_is_better = outcome == "is_hate"
    m = int(total_candidates)
    qs = np.asarray(q_percentages, dtype=np.float64)
    if qs.ndim != 1 or len(qs) == 0 or not np.isfinite(qs).all():
        raise ValueError("q_percentages must be a nonempty finite sequence")
    if np.any((qs <= 0) | (qs > 100)) or len(np.unique(qs)) != len(qs):
        raise ValueError("q values must be distinct percentages in (0,100]")
    raw_cutoffs = m * qs / 100
    cutoffs = np.rint(raw_cutoffs).astype(np.int32)
    if np.any(cutoffs < 1) or not np.allclose(raw_cutoffs, cutoffs, atol=1e-10, rtol=0):
        raise ValueError("Each q must select an exact positive integer number of candidates")
    _, users = np.unique(sample["user_id"].to_numpy(), return_inverse=True)
    g = int(users.max()) + 1
    if g < 2:
        raise ValueError("At least two users are needed for the user-cluster bootstrap")
    # Columns are q-major and ranker-minor: q1/EU, q1/Completion, ... .
    selected = np.column_stack([ranks[:, r] <= cutoff for cutoff in cutoffs for r in range(len(RANKERS))])
    user_selected = np.column_stack([
        np.bincount(users, weights=selected[:, j], minlength=g)
        for j in range(selected.shape[1])
    ])
    user_likes = np.column_stack([
        np.bincount(users, weights=y * selected[:, j], minlength=g)
        for j in range(selected.shape[1])
    ])
    user_n = np.bincount(users, minlength=g).astype(np.float64)
    user_all_likes = np.bincount(users, weights=y, minlength=g)
    count = user_selected.sum(axis=0)
    positives = user_likes.sum(axis=0)
    point = np.divide(positives, count, out=np.full(len(count), np.nan), where=count > 0)
    random_point = float(y.mean())
    bootstrap = np.full((bootstrap_draws, selected.shape[1]), np.nan, dtype=np.float64)
    random_bootstrap = np.empty(bootstrap_draws)
    rng = np.random.default_rng(seed + 1)
    for start in range(0, bootstrap_draws, 32):
        stop = min(start + 32, bootstrap_draws)
        multiplicities = rng.multinomial(g, np.full(g, 1.0 / g), size=stop-start)
        denominators = multiplicities @ user_selected
        numerators = multiplicities @ user_likes
        bootstrap[start:stop] = np.divide(
            numerators, denominators,
            out=np.full_like(numerators, np.nan), where=denominators > 0,
        )
        random_bootstrap[start:stop] = (multiplicities @ user_all_likes) / (multiplicities @ user_n)

    def interval(values: np.ndarray) -> tuple[float, float, int]:
        """Return the 95% interval of the finite bootstrap values and how many there were (NaN if none)."""
        available = values[np.isfinite(values)]
        if len(available) == 0:
            return float("nan"), float("nan"), 0
        low, high = np.quantile(available, [0.025, 0.975])
        return float(low), float(high), len(available)

    common = {
        "n_observations": n, "n_users": g, "total_candidates": m,
        "outcome": outcome, "outcome_label": label, "lower_is_better": lower_is_better,
    }
    policy_rows, pair_rows, diagnostic_rows = [], [], []
    for qi, (q, cutoff) in enumerate(zip(qs, cutoffs)):
        q_common = {**common, "q_percent": float(q), "top_count": int(cutoff)}
        for r, ranker in enumerate(RANKERS):
            j = qi * len(RANKERS) + r
            low, high, valid = interval(bootstrap[:, j])
            lift_low, lift_high, _ = interval(bootstrap[:, j] - random_bootstrap)
            policy_rows.append({
                **q_common, "ranker": ranker,
                "policy_value": float(point[j]), "policy_value_percent": 100 * float(point[j]),
                "ci95_percent_low": 100 * low, "ci95_percent_high": 100 * high,
                "lift_vs_random_pp": 100 * float(point[j] - random_point),
                "lift_ci95_pp_low": 100 * lift_low, "lift_ci95_pp_high": 100 * lift_high,
                "selected_rows": int(count[j]), "selected_events": int(positives[j]),
                **({"selected_likes": int(positives[j])} if outcome == "is_like" else {}),
                "selection_rate_percent": 100 * float(count[j]) / n,
                "valid_bootstrap_draws": valid,
            })
            diagnostic_rows.append({
                **q_common, "ranker": ranker,
                "selected_rows": int(count[j]), "selected_events": int(positives[j]),
                **({"selected_likes": int(positives[j])} if outcome == "is_like" else {}),
                "selection_rate_percent": 100 * float(count[j]) / n,
                "reference_selection_rate_percent_if_uniform": float(q),
                "effective_sample_size": int(count[j]),
                "logged_score_tied_rows": None,
                "zero_denominator_bootstrap_draws": bootstrap_draws - valid,
            })
        for first, second in combinations(range(len(RANKERS)), 2):
            a, b = qi * len(RANKERS) + first, qi * len(RANKERS) + second
            low, high, valid = interval(bootstrap[:, a] - bootstrap[:, b])
            pair_rows.append({
                **q_common, "ranker_a": RANKERS[first], "ranker_b": RANKERS[second],
                "comparison": f"{RANKERS[first]} - {RANKERS[second]}",
                "difference_pp": 100 * float(point[a] - point[b]),
                "ci95_pp_low": 100 * low, "ci95_pp_high": 100 * high,
                "ci95_excludes_zero": bool(low > 0 or high < 0),
                "valid_bootstrap_draws": valid,
            })
    baseline_low, baseline_high, _ = interval(random_bootstrap)
    summary = {
        **common, "q_percentages": qs.tolist(), "top_counts": cutoffs.tolist(),
        "ranker_order": list(RANKERS),
        "sample_events": int(y.sum()),
        **({"sample_like_events": int(y.sum())} if outcome == "is_like" else {}),
        "random_value_percent": 100 * random_point,
        "random_ci95_percent_low": 100 * baseline_low, "random_ci95_percent_high": 100 * baseline_high,
        "seed": seed, "tie_seed": seed, "bootstrap_seed": seed + 1,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_method": "Paired percentile bootstrap, resampling users jointly across all rankers and q values",
        "bootstrap_denominator": "Actual selected-row count for each ranker and q in each resampled set of users",
        "zero_denominator_policy": "Undefined draws remain NaN; intervals use finite draws and report their count",
        "interval_scope": "Pointwise 95% intervals, not simultaneous confidence bands",
        "tie_method": "Common independent uniform tie keys; higher tie key ranks first among exactly equal scores",
        "estimator": f"sum({'like' if outcome == 'is_like' else outcome} * indicator logged rank <= L) / sum(indicator logged rank <= L)",
        "ips_weights_before_cancellation": "M / L for a retained logged video, zero otherwise",
        "logging_assumption": "Logged video uniform over the same eligible pool as the other sampled candidates, conditional on context",
        "estimand": f"Immediate {'like' if outcome == 'is_like' else label.lower()} probability when uniformly choosing among the highest L of M sampled candidates at logged contexts",
        "finite_sample_note": "SNIPS is a ratio estimator and can be biased in finite samples; uniform logging alone does not make the ratio exactly unbiased",
        "bootstrap_conditions_on": "Frozen rankers, sampled candidate sets, and tie keys",
        "ranks_source": "Provided saved integer ranks; scores are not read or recomputed",
        "cross_outcome_pairing": "The same sample, seed, and bootstrap_draws reproduce identical user weights across outcomes",
        "zero_outcome_rows_retained": True,
        "undefined_point_estimates": int(np.isnan(point).sum()),
        "undefined_bootstrap_estimates": int(np.isnan(bootstrap).sum()),
    }
    return {
        "policy_values": pl.DataFrame(policy_rows),
        "pairwise_differences": pl.DataFrame(pair_rows),
        "rank_diagnostics": pl.DataFrame(diagnostic_rows),
        "logged_ranks": ranks,
        "summary": summary,
    }


def run_top_q_contract_tests() -> dict[str, Any]:
    """Check ranks, finite-population expectations, ratios, and pairing."""
    m, total = 4, 3
    reward = np.array([0.0, 1.0, 0.0, 1.0])
    pool_scores = np.array([[0.1, 1.0, 0.0], [0.9, 1.0, 0.0], [0.6, 0.0, 0.0], [0.3, 0.0, 0.0]])
    maximum_error = 0.0
    logging_cases = m * comb(m-1, total-1) * factorial(total)
    target_cases = comb(m, total) * factorial(total)
    for cutoff in (1, 2, 3):
        expected_numerator, expected_denominator, target = np.zeros(3), np.zeros(3), np.zeros(3)
        for logged in range(m):
            for others in combinations([v for v in range(m) if v != logged], total-1):
                candidate = np.array([logged, *others])
                for keys in permutations(range(total)):
                    rank = _logged_candidate_ranks(pool_scores[candidate][None, :, :], np.array(keys)[None, :])[0]
                    weight = total / cutoff * (rank <= cutoff)
                    expected_numerator += weight * reward[logged] / logging_cases
                    expected_denominator += weight / logging_cases
        for subset in combinations(range(m), total):
            candidate = np.array(subset)
            for keys in permutations(range(total)):
                key = np.array(keys)
                for r in range(3):
                    order = np.lexsort((-key, -pool_scores[candidate, r]))
                    target[r] += reward[candidate[order[:cutoff]]].mean() / target_cases
        error = max(float(np.max(np.abs(expected_numerator-target))), float(np.max(np.abs(expected_denominator-1))))
        maximum_error = max(maximum_error, error)
        if error > 1e-12:
            raise AssertionError("Top-q IPS numerator/denominator expectations fail finite-population enumeration")
    n, candidates = 60, 10
    rng = np.random.default_rng(44)
    distinct_scores = rng.normal(size=(n, candidates))
    identical = np.repeat(distinct_scores[:, :, None], 3, axis=2)
    likes = (np.arange(n) % 3 == 0).astype(int)
    sample = pl.DataFrame({"context_id": np.arange(n), "user_id": np.arange(n)//3, "is_like": likes})
    result = evaluate_top_q(sample, identical, (20, 100), seed=77, bootstrap_draws=80)
    if not np.all(result["logged_ranks"] == result["logged_ranks"][:, :1]):
        raise AssertionError("Identical rankers received different logged ranks")
    if not (result["pairwise_differences"]["difference_pp"] == 0).all():
        raise AssertionError("Identical rankers have a nonzero paired difference")
    if not (result["pairwise_differences"]["ci95_pp_low"] == 0).all() or not (result["pairwise_differences"]["ci95_pp_high"] == 0).all():
        raise AssertionError("Identical rankers have nonzero paired intervals")
    for q, cutoff in [(20, 2), (100, 10)]:
        keep = result["logged_ranks"][:, 0] <= cutoff
        actual = result["policy_values"].filter((pl.col("q_percent")==q) & (pl.col("ranker")=="EU"))["policy_value"][0]
        if not np.isclose(actual, likes[keep].mean()):
            raise AssertionError("Top-q SNIPS differs from the manual selected-like mean")
    keep = result["logged_ranks"][:, 0] <= 2
    user_codes = sample["user_id"].to_numpy()
    group_count = int(user_codes.max()) + 1
    selected_by_user = np.bincount(user_codes, weights=keep, minlength=group_count)
    likes_by_user = np.bincount(user_codes, weights=keep * likes, minlength=group_count)
    draws = np.random.default_rng(78).multinomial(group_count, np.full(group_count, 1 / group_count), size=80)
    denominator = draws @ selected_by_user
    numerator = draws @ likes_by_user
    manual = np.divide(numerator, denominator, out=np.full(80, np.nan), where=denominator > 0)
    expected_ci = 100 * np.quantile(manual[np.isfinite(manual)], [0.025, 0.975])
    actual_ci = result["policy_values"].filter((pl.col("q_percent")==20) & (pl.col("ranker")=="EU")).select(["ci95_percent_low", "ci95_percent_high"]).to_numpy()[0]
    if not np.allclose(expected_ci, actual_ci):
        raise AssertionError("Bootstrap did not recompute the selected-row denominator")
    all_tied = np.zeros((n, candidates, 3))
    ties = evaluate_top_q(sample, all_tied, (20, 100), seed=77, bootstrap_draws=50)
    keys = np.random.default_rng(77).random((n, candidates))
    expected_rank = 1 + (keys > keys[:, :1]).sum(axis=1)
    if not np.array_equal(ties["logged_ranks"], np.repeat(expected_rank[:, None], 3, axis=1)):
        raise AssertionError("All-tied scores do not use independent common tie ordering")
    if not np.allclose(ties["policy_values"].filter(pl.col("q_percent")==100)["policy_value"].to_numpy(), likes.mean()):
        raise AssertionError("Top-100% should equal the random baseline")
    never_selected = np.zeros((n, candidates, 3))
    never_selected[:, 0] = -1
    empty = evaluate_top_q(sample, never_selected, (10,), seed=77, bootstrap_draws=20)
    if empty["summary"]["undefined_point_estimates"] != 3 or not np.isnan(empty["policy_values"]["policy_value"].to_numpy()).all():
        raise AssertionError("Zero selected-row denominators must remain undefined")
    return {
        "finite_population_weighted_expectations_including_ties": "passed",
        "maximum_enumerated_expectation_error": maximum_error,
        "manual_self_normalized_ratio": "passed",
        "manual_user_bootstrap_selected_denominator": "passed",
        "identical_policy_paired_zero_difference": "passed",
        "common_random_tie_ranks": "passed",
        "top_100_percent_equals_random": "passed",
        "zero_denominator_remains_undefined": "passed",
        "finite_sample_ratio_unbiasedness_claimed": False,
    }

"""Top-q self-normalized OPE on the random log, from logged-video ranks.

Input: a `logged_video_ranks.parquet` with one row per randomized exposure,
the outcome columns, `user_id`, and one `rank_<ranker>` column per ranker
(rank 1 = best among the M candidates in that context).

For ranker r and cutoff L (the top L of M candidates), the estimate is

    V_r(L) = sum_n 1{R_nr <= L} Y_n / sum_n 1{R_nr <= L},

the mean observed outcome among exposures whose logged video the ranker
places in its top L. Uncertainty: paired user-cluster bootstrap (users drawn
with replacement; all of a user's exposures kept; the same draws for every
ranker, cutoff and outcome), percentile intervals. Primary tests follow the
CS 329H preanalysis plan: likes and dislikes at Top 1%, EU against the
completion and video-score rankers, Holm-adjusted bootstrap p-values.

Usage:
    python3 topq_ope_local.py RANKS.parquet OUTPUT_DIR [--draws 500] [--seed 20261106]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

OUTCOMES = {"is_like": False, "is_hate": True, "is_follow": False, "is_forward": False}  # lower_is_better
LABELS = {"is_like": "Like", "is_hate": "Hate (dislike)", "is_follow": "Follow", "is_forward": "Share"}
Q_PERCENT = (0.5, 1.0, 2.0, 5.0, 10.0)
PRIMARY = {"q": 1.0, "outcomes": ("is_like", "is_hate"), "focal": "eu", "comparators": ("completion", "video_score")}


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Return Holm-adjusted p-values (step-down, monotone, capped at 1) in the original order."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (m - position) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def main() -> None:
    """Compute Top-q rates of every ranker and the focal ranker's paired differences with user-cluster bootstrap
    intervals and Holm-adjusted p-values, from a file of logged-video ranks; writes CSV tables to output_dir.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("ranks")
    parser.add_argument("output_dir")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--candidates", type=int, default=7571)
    parser.add_argument("--focal", default="eu")
    args = parser.parse_args()

    frame = pl.read_parquet(args.ranks)
    rankers = [c[len("rank_"):] for c in frame.columns if c.startswith("rank_")]
    if args.focal not in rankers:
        raise ValueError(f"Focal ranker rank_{args.focal} not found; have {rankers}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cutoffs = {q: int(round(q * args.candidates / 100)) for q in Q_PERCENT}

    users, user_index = np.unique(frame["user_id"].to_numpy(), return_inverse=True)
    n_users = len(users)
    ranks = frame.select([f"rank_{r}" for r in rankers]).to_numpy()
    outcomes = frame.select(list(OUTCOMES)).to_numpy().astype(np.float64)

    # Per-user sums: selected rows and selected events for every (ranker, cutoff, outcome).
    keys, count_cols, event_cols = [], [], []
    for ri, ranker in enumerate(rankers):
        for q, top in cutoffs.items():
            selected = (ranks[:, ri] <= top).astype(np.float64)
            count = np.bincount(user_index, weights=selected, minlength=n_users)
            for oi, outcome in enumerate(OUTCOMES):
                keys.append((ranker, q, top, outcome))
                count_cols.append(count)
                event_cols.append(np.bincount(user_index, weights=selected * outcomes[:, oi], minlength=n_users))
    counts = np.stack(count_cols, axis=1)
    events = np.stack(event_cols, axis=1)
    point = events.sum(0) / counts.sum(0)

    rng = np.random.default_rng(args.seed)
    draws = np.empty((args.draws, len(keys)))
    for b in range(args.draws):
        weight = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users).astype(np.float64)
        draws[b] = (weight @ events) / (weight @ counts)
    index = {key[:2] + (key[3],): i for i, key in enumerate(keys)}

    random_rate = outcomes.mean(0)
    rows = []
    for i, (ranker, q, top, outcome) in enumerate(keys):
        low, high = np.percentile(draws[:, i], [2.5, 97.5])
        rows.append({"outcome": outcome, "outcome_label": LABELS[outcome], "lower_is_better": OUTCOMES[outcome],
                     "q_percent": q, "top_count": top, "ranker": ranker,
                     "policy_value_percent": 100 * point[i], "ci95_percent_low": 100 * low,
                     "ci95_percent_high": 100 * high, "selected_rows": int(counts[:, i].sum()),
                     "selected_events": int(round(events[:, i].sum())),
                     "random_rate_percent": 100 * random_rate[list(OUTCOMES).index(outcome)]})
    pl.DataFrame(rows).write_csv(out / "policy_values.csv")

    pairs, primary_rows = [], []
    for outcome in OUTCOMES:
        for q, top in cutoffs.items():
            a = index[(args.focal, q, outcome)]
            for other in rankers:
                if other == args.focal:
                    continue
                b = index[(other, q, outcome)]
                diff_draws = draws[:, a] - draws[:, b]
                low, high = np.percentile(diff_draws, [2.5, 97.5])
                p = min(1.0, 2 * min((diff_draws <= 0).mean(), (diff_draws >= 0).mean()))
                row = {"outcome": outcome, "q_percent": q, "top_count": top,
                       "comparison": f"{args.focal} - {other}",
                       "difference_pp": 100 * (point[a] - point[b]),
                       "ci95_pp_low": 100 * low, "ci95_pp_high": 100 * high,
                       "bootstrap_p_two_sided": p, "ci95_excludes_zero": bool(low > 0 or high < 0)}
                pairs.append(row)
                if q == PRIMARY["q"] and outcome in PRIMARY["outcomes"] and other in PRIMARY["comparators"] \
                        and args.focal == PRIMARY["focal"]:
                    primary_rows.append(dict(row))
    pl.DataFrame(pairs).write_csv(out / "pairwise_differences.csv")
    if primary_rows:
        adjusted = holm(np.asarray([r["bootstrap_p_two_sided"] for r in primary_rows]))
        for r, p in zip(primary_rows, adjusted):
            r["holm_adjusted_p"] = float(p)
        pl.DataFrame(primary_rows).write_csv(out / "primary_tests_holm.csv")
    (out / "ope_summary.json").write_text(json.dumps({
        "input": str(Path(args.ranks).resolve()), "rows": frame.height, "users": int(n_users),
        "rankers": rankers, "focal": args.focal, "candidates": args.candidates, "cutoffs": cutoffs,
        "bootstrap_draws": args.draws, "seed": args.seed,
        "random_rates_percent": {o: 100 * float(r) for o, r in zip(OUTCOMES, random_rate)},
    }, indent=2))
    print(f"Wrote {out}: {len(rankers)} rankers, {frame.height:,} rows, {n_users:,} users, {args.draws} draws")


if __name__ == "__main__":
    main()

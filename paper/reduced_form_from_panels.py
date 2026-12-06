"""Re-estimate the reduced-form regressions (session return; same-day continued watching) from the saved panels,
using the original estimation functions, and compare with the stored coefficient files.

The panels were built by python_code_KuaiRand_full/analyze_full_session_mean_eu_and_score_return.py and
analyze_first_k_daily_eu_score_remaining_positive_watch.py (run with the new EU label through
evaluation/run_retention_new_eu.py). Rebuilding the panels needs the full pre-period log and labels; re-estimating from the
panels needs only this repo. Outputs: results/reduced_form/<label>/*_joint_standardized_twfe.csv and *_nested_comparisons.csv.
Usage: python paper/reduced_form_from_panels.py [repo root] [new|old]"""
import sys
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else "new"
sys.path.insert(0, str(ROOT / "python_code_KuaiRand_full"))
import numpy as np, pandas as pd, polars as pl  # noqa: E402
import analyze_full_session_mean_eu_and_score_return as S  # noqa: E402
import analyze_first_k_daily_eu_score_remaining_positive_watch as F  # noqa: E402

P = ROOT / "processed_data_KuaiRand"
RUNS = {"new": ("kuairand_full_session_new_eu_completion_score_return_v1", "kuairand_first_k_daily_new_eu_completion_score_positive_watch_v1"),
        "old": ("kuairand_full_session_eu_completion_score_return_v2", "kuairand_first_k_daily_eu_completion_score_positive_watch_v2")}
OUT = ROOT / "results" / "reduced_form" / LABEL; OUT.mkdir(parents=True, exist_ok=True)


def session() -> pd.DataFrame:
    """Re-estimate the session-return regressions (joint and nested) from the saved session panel and compare them with
    the stored coefficients.
    """
    d = P / RUNS[LABEL][0]
    panel = pl.read_parquet(d / "full_session_eu_completion_score_return_panel.parquet")
    exposures = ["full_session_mean_eu", "full_session_mean_completion", "full_session_mean_score"]
    comparison = panel.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in exposures]))
    controls = ["log1p_session_recommendations", "log1p_session_play_minutes", "eu_label_coverage"]
    joint, nested = [], []
    for outcome in ["log1p_next_session_gap_minutes", "return_within_1h", "return_within_6h", "return_within_24h"]:
        j, n = S.fit_joint_and_nested_twfe(comparison, outcome, exposures, controls); joint += j; nested += n
    joint, nested = pd.DataFrame(joint), pd.DataFrame(nested)
    joint.to_csv(OUT / "full_session_eu_completion_score_return_joint_standardized_twfe.csv", index=False)
    nested.to_csv(OUT / "full_session_eu_completion_score_return_nested_comparisons.csv", index=False)
    return compare(joint, pd.read_csv(d / "full_session_eu_completion_score_return_joint_standardized_twfe.csv"), ["outcome", "exposure"])


def first_k() -> pd.DataFrame:
    """Re-estimate the first-K continued-watching regressions for every K and minimum label count from the saved panel
    and compare them with the stored coefficients.
    """
    d = P / RUNS[LABEL][1]
    combined = pl.read_parquet(d / "first_k_daily_eu_completion_score_positive_watch_panel.parquet")
    joint, nested = [], []
    for k in F.K_VALUES:
        panel = combined.filter(pl.col("K") == k)
        for minimum_labels in (1, 10):
            j, n = F.fit_joint_and_nested_models(panel, k, minimum_labels); joint += j; nested += n
    joint, nested = pd.DataFrame(joint), pd.DataFrame(nested)
    joint.to_csv(OUT / "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv", index=False)
    nested.to_csv(OUT / "first_k_daily_eu_completion_score_positive_watch_nested_comparisons.csv", index=False)
    return compare(joint, pd.read_csv(d / "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv"), ["K", "minimum_early_eu_labels", "exposure"])


def compare(new: pd.DataFrame, stored: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Merge new and stored estimates on `keys` and add the absolute differences of the coefficient and its 95% CI."""
    m = new.merge(stored, on=keys, suffixes=("", "_stored"), validate="1:1")
    for c in ["coefficient_per_within_fe_sd", "ci95_low", "ci95_high"]:
        m[c + "_absdiff"] = (m[c] - m[c + "_stored"]).abs()
    return m


if __name__ == "__main__":
    for name, fn in [("session return", session), ("same-day continued watching", first_k)]:
        m = fn()
        print(f"{name} ({LABEL} label): {len(m)} coefficients re-estimated; max |difference| from the stored results: "
              f"coefficient {m.coefficient_per_within_fe_sd_absdiff.max():.2e}, interval bounds {max(m.ci95_low_absdiff.max(), m.ci95_high_absdiff.max()):.2e}")

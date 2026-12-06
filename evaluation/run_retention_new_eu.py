"""Re-run the Nov-4 retention analyses with the new EU label, original 2,193 users, every other setting unchanged.
The new labels are put on the old row index by rekey_new_eu_original_users.py; this wrapper only swaps the EU source
and the output folders (old outputs are not touched).
Usage: python run_retention_new_eu.py session|firstk"""
import sys
from pathlib import Path
CODE = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])) + "/python_code_KuaiRand_full"); sys.path.insert(0, str(CODE))
PROC = CODE.parent / "processed_data_KuaiRand"
NEW_EU = str(PROC / "kuairand_eu_labels_new_on_original_rows_v1" / "eu_labels" / "*.parquet")
import analyze_early_eu_behavioral_response as A
import analyze_first_k_daily_eu_score_remaining_usage as U
A.EU_GLOB = NEW_EU; U.EU_GLOB = NEW_EU
if sys.argv[1] == "session":
    import analyze_full_session_mean_eu_and_score_return as M
    out = PROC / "kuairand_full_session_new_eu_completion_score_return_v1"; stem = "full_session_eu_completion_score_return"
else:
    import analyze_first_k_daily_eu_score_remaining_positive_watch as M
    out = PROC / "kuairand_first_k_daily_new_eu_completion_score_positive_watch_v1"; stem = "first_k_daily_eu_completion_score_positive_watch"
M.OUTPUT_ROOT = out
M.PANEL_PATH = out / f"{stem}_panel.parquet"
M.COEFFICIENT_PATH = out / f"{stem}_twfe.csv"
M.JOINT_COEFFICIENT_PATH = out / f"{stem}_joint_standardized_twfe.csv"
M.NESTED_COMPARISON_PATH = out / f"{stem}_nested_comparisons.csv"
M.SUMMARY_PATH = out / "run_summary.json"
print("EU source:", A.EU_GLOB, "| output:", out, flush=True)
M.main()

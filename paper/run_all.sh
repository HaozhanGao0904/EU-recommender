#!/usr/bin/env bash
# Quickstart: regenerate every reported result from the processed data in this repo (CPU, about 1-2 minutes), write the paper's tables and Figure 3,
# then check the regenerated files against results/reference/. Run from anywhere: bash paper/run_all.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
PY="${PYTHON:-python}"   # interpreter; override with PYTHON=python3 if needed
W=processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci
V=processed_data_KuaiRand/kuairand_eval_videos_only_v1/evaluation/with_level_ci
mkdir -p results/logs results/tables
FRAME_FLAG="--from-frame"; [ -d KuaiRand-27K/data ] && FRAME_FLAG=""   # with the raw log present, rebuild the frames from the rank files
echo "[1/6] Top-q OPE, full catalog (7 rankers x 9 outcomes x 5 q, 500 user-cluster bootstrap draws)"
"$PY" evaluation/ope_baselines_levels_90ci.py . $FRAME_FLAG > results/logs/ope.log
echo "[2/6] Top-q OPE, videos-only catalog (robustness check)"
"$PY" evaluation/ope_videos_only_catalog_levels_90ci.py . $FRAME_FLAG > results/logs/ope_videos_only.log
echo "[3/6] OPE tables and extra sections (secondary outcomes, significance counts, full catalog vs videos-only)"
"$PY" evaluation/make_ope_tables.py $W > results/logs/ope_tables.log
"$PY" evaluation/full_catalog_doc_extras.py . > /dev/null
echo "[4/6] completion within duration bins"
"$PY" evaluation/completion_by_duration_bins_full_all.py . > results/logs/completion_bins.log
"$PY" evaluation/completion_by_duration_all_tables.py $W/completion_by_duration_all > /dev/null
echo "[5/6] reduced form (session return, same-day watching), new and old EU labels, from the saved panels"
if "$PY" -c "import polars" 2>/dev/null; then
  "$PY" paper/reduced_form_from_panels.py . new | tee results/logs/reduced_form_new.log
  "$PY" paper/reduced_form_from_panels.py . old | tee results/logs/reduced_form_old.log
  "$PY" evaluation/make_retention_tables.py . results/reduced_form > /dev/null
else echo "  skipped: polars not installed (pip install -r requirements.txt)"; fi
echo "[6/6] paper tables (LaTeX, main text and appendix) and Figure 3 -> results/paper_tables/, results/figures/"
if [ -f results/reduced_form/new/panel_summaries.json ]; then
  "$PY" paper/make_paper_tables.py . | tee results/logs/paper_tables.log
else echo "  skipped: needs step 5 (polars)"; fi
"$PY" paper/make_ope_figures.py . > /dev/null
cp $W/tables_bold_best.md $W/tables_eu_minus_method_colored.md $W/doc_extras.md results/tables/
cp $W/completion_by_duration_all/tables_simple.md results/tables/completion_by_duration.md
[ -f results/reduced_form/retention_reduced_form_tables.md ] && cp results/reduced_form/retention_reduced_form_tables.md results/tables/
echo "--- comparison with results/reference ---"
fail=0
check() { if cmp -s "$1" "$2"; then echo "identical  $3"; else echo "DIFFERENT  $3"; fail=1; fi; }
for f in baselines_topq_rates.csv baselines_topq_differences_90ci.csv baselines_topq_duration.csv tables_bold_best.md tables_eu_minus_method_colored.md doc_extras.md; do
  check $W/$f results/reference/ope/$f "ope/$f"; done
for f in baselines_topq_rates.csv baselines_topq_differences_90ci.csv baselines_topq_duration.csv; do
  check $V/$f results/reference/ope_videos_only/$f "ope_videos_only/$f"; done
for f in completion_by_duration_bins.csv completion_decomposition.csv tables_simple.md; do
  check $W/completion_by_duration_all/$f results/reference/completion_by_duration/$f "completion_by_duration/$f"; done
[ -f results/reduced_form/retention_reduced_form_tables.md ] && check results/reduced_form/retention_reduced_form_tables.md \
  results/reference/reduced_form/retention_reduced_form_tables_20261205.md "reduced_form/retention_reduced_form_tables.md"
[ $fail -eq 0 ] && echo "All regenerated outputs match the reported results." || echo "Some outputs differ from the reference; see above."

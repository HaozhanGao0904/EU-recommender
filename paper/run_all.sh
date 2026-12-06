#!/usr/bin/env bash
# Quickstart: regenerate every table and figure of the paper from the processed data in this repo (CPU, about 1-2 minutes),
# then check the regenerated files against results/reference/. Run from anywhere: bash paper/run_all.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
PY="${PYTHON:-python}"   # interpreter; override with PYTHON=python3 if needed
W=processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci
mkdir -p results/logs results/tables
FRAME_FLAG="--from-frame"; [ -d KuaiRand-27K/data ] && FRAME_FLAG=""   # with the raw log present, rebuild the frame from the rank files
echo "[1/6] Top-q OPE (7 rankers x 9 outcomes x 5 q, 500 user-cluster bootstrap draws)"; "$PY" evaluation/ope_baselines_levels_90ci.py . $FRAME_FLAG > results/logs/ope.log
echo "[2/6] OPE tables";                     "$PY" evaluation/make_ope_tables.py $W > results/logs/ope_tables.log
echo "[3/6] completion within duration bins"; "$PY" evaluation/completion_by_duration_bins_full_all.py . > results/logs/completion_bins.log
"$PY" evaluation/completion_by_duration_all_tables.py $W/completion_by_duration_all > /dev/null
"$PY" evaluation/full_catalog_doc_extras.py . > /dev/null
echo "[4/6] second-link context coefficients"; "$PY" paper/link2_coefficients.py . > /dev/null
echo "[5/6] figures";                         "$PY" paper/make_figures.py . > /dev/null
echo "[6/6] reduced-form regressions from the saved panels"
if "$PY" -c "import polars" 2>/dev/null; then "$PY" paper/reduced_form_from_panels.py . new | tee results/logs/reduced_form.log; else echo "  skipped: polars not installed (pip install -r requirements.txt)"; fi
cp $W/tables_bold_best.md $W/tables_eu_minus_method_colored.md $W/doc_extras.md results/tables/
cp $W/completion_by_duration_all/tables_simple.md results/tables/completion_by_duration.md
echo "--- comparison with results/reference ---"
fail=0
for f in baselines_topq_rates.csv baselines_topq_differences_90ci.csv baselines_topq_duration.csv tables_bold_best.md tables_eu_minus_method_colored.md; do
  if cmp -s $W/$f results/reference/ope/$f; then echo "identical  $f"; else echo "DIFFERENT  $f"; fail=1; fi; done
for f in completion_by_duration_bins.csv completion_decomposition.csv tables_simple.md; do
  if cmp -s $W/completion_by_duration_all/$f results/reference/completion_by_duration/$f; then echo "identical  completion_by_duration/$f"; else echo "DIFFERENT  completion_by_duration/$f"; fail=1; fi; done
[ $fail -eq 0 ] && echo "All regenerated outputs match the reported results." || echo "Some outputs differ from the reference; see above."
"$PY" paper/make_latex_tables.py > /dev/null && echo "LaTeX tables written to paper/latex_tables/ (from the checked outputs)"

#!/bin/bash
# Build the baseline labels, then train the D2Q, WTG, DVR and PDA baselines one after another.
# Each run takes about as long as the completion ranker did (about 20 minutes
# with MPS). Logs go to python_code_KuaiRand_full/baselines/logs/.
#
# Usage, from anywhere:
#     bash python_code_KuaiRand_full/baselines/run_all_baselines.sh   (from the repo root)
#
# Use the same Python that runs your Jupyter notebooks (it needs torch and
# pyarrow). Override it with:  PYTHON=/opt/anaconda3/bin/python bash run_all_baselines.sh

set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python3}"
SCRIPT=python_code_KuaiRand_full/baselines/train_baseline_mlp.py
LOGS=python_code_KuaiRand_full/baselines/logs
mkdir -p "$LOGS"

run() {
    local name="$1"; shift
    local done_marker="python_code_KuaiRand_full/model_outputs/kuairand_baseline_${name}_apr08_11_train_apr12_val_v1/run_summary.json"
    if [ -f "$done_marker" ]; then
        echo "[skip] $name already finished"
        return
    fi
    echo "[start] $name  $(date '+%H:%M')"
    "$PYTHON" "$SCRIPT" "$@" 2>&1 | tee "$LOGS/$name.log"
    echo "[done]  $name  $(date '+%H:%M')"
}

# Labels for D2Q and WTG/DVR (duration bins, quantiles, WTG); skipped if already built.
if [ ! -f processed_data_KuaiRand/kuairand_baseline_labels_v1/label_statistics.json ]; then
    "$PYTHON" python_code_KuaiRand_full/baselines/build_baseline_labels.py 2>&1 | tee "$LOGS/labels.log"
fi

# METHODS limits which baselines to train, e.g.  METHODS="wtg pda" bash run_all_baselines.sh
METHODS="${METHODS:-d2q wtg dvr pda}"
for method in $METHODS; do
    case "$method" in
        d2q) run d2q --method d2q ;;
        wtg) run wtg --method wtg ;;
        dvr) SCRIPT_SAVED=$SCRIPT; SCRIPT=python_code_KuaiRand_full/baselines/train_dvr_mlp.py
             run dvr; SCRIPT=$SCRIPT_SAVED ;;
        pda)
            # gamma grid inside the paper's search range [0.02, 0.25]; the best
            # validation loss (popularity term included) picks the one we evaluate.
            for g in 0.02 0.08 0.14 0.20; do
                tag="pda_gamma$(printf '%.2f' "$g" | tr . p)"
                run "$tag" --method pda --gamma "$g"
            done ;;
        *) echo "unknown method $method"; exit 1 ;;
    esac
done
echo "All baselines finished $(date '+%H:%M')"

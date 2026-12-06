# Baselines as recommenders: D2Q, WTG, PDA

Debiasing methods from the literature (D2Q, WTG/DVR, PDA), each turned into a recommender that
scores every candidate video in a KuaiRand random-log context, so they can be
evaluated with the same Top-q OPE as EU, completion and video score.

## Shared setup (identical to the completion ranker)

Reference model: `model_outputs/kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2`.

| Item | Value |
|---|---|
| Training rows | partition role 0: complete sessions ending April 8–11 (UTC+8), eligible users |
| Early stopping | role 1: April 12; patience 5, at most 50 epochs |
| Inputs | the same feature contract (53 logical features) and the same normalization file |
| Network | Notebook 05 `FeatureEncoder` + 3 hidden layers (256, 128, 64), SiLU, dropout 0.1 |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-5, batch 16,384, gradient clip 5, seed 20260724 |
| What changes | the output (one scalar instead of ten heads) and the loss |

The trainer executes Notebook 05's own code (cells 1 and 6), so the shared
pieces are the same code, not a copy. Checked: encoder and trunk tensors have
the completion model's shapes, and scoring-time outputs equal training-time
outputs exactly.

All label statistics are fitted on role 0 only. Nothing touches the random log.

## The three baselines

### D2Q (Zhan et al., KDD'22), duration bias
- **Groups**: 30 equal-frequency groups of video duration (the paper's best M),
  cut on the standardized `i_video_duration_log1p` feature, the same column that
  exists at scoring time. 339,807–353,304 training rows per group.
- **Label**: within-group empirical CDF of watch time (seconds), mid-rank for ties; range [0, 1].
- **Loss**: MSE between sigmoid(output) and the label (paper: sigmoid output, squared error).
- **Two recommenders from the same trained model**:
  - `d2q` (primary): rank by the predicted quantile sigmoid(output). Duration
    does not enter the ranking.
  - `d2q_watch`: the predicted quantile mapped back to watch time through the
    candidate's duration group (paper Eq. 3, 1,001-point quantile table per
    group). At a high predicted quantile this favors long videos (quantile 0.9
    maps to about 10 s for short videos and 40 s for long ones).

### WTG (Zheng et al., MM'22), duration bias
- **Bins**: 1-second duration bins, merged upward where a bin has fewer than
  10,000 training rows (the paper requires more than 10,000 per bin): 270 bins,
  182 of exactly one second, the last starting at 881 s.
- **Label**: WTG = (watch time − bin mean) / bin standard deviation.
  Heavy right tail (role-0 median −0.34, 99.9th percentile 7.9, maximum 63.5); not clipped, as in the paper.
- **Loss**: MSE on WTG. **Ranking score**: predicted WTG.
- **Deviations**: DVR's adversarial duration branch is not implemented, and
  duration stays an input (shared-feature rule). The paper also filters videos
  to 5–120 s; we keep all durations.

### DVR (Zheng et al., MM'22), duration bias: the paper's full method
- `train_dvr_mlp.py`. Same WTG label as above, plus the two pieces the paper adds:
  - **Duration removed from the inputs**: the normalized `i_video_duration_log1p`
    column is set to 0 for every row, in training and in scoring.
  - **Adversarial duration regressor**: a 1x1 dense layer predicts the
    standardized log duration from the predicted WTG, behind a gradient-reversal
    layer, so the backbone minimizes (WTG MSE) - 0.1 x (duration MSE) while the
    adversary minimizes 0.1 x (duration MSE). alpha = 0.1 (paper, Appendix A.4).
- Early stopping on the validation WTG MSE. **Ranking score**: predicted WTG.
- **Deviation**: the paper keeps only 5-120 s videos (under 0.1% of its data
  dropped); in KuaiRand that would drop 20.7% of the training rows, so all
  durations are kept.
- The label-only `wtg` run stays available as an extra column
  (`BASELINE_METHODS=d2q,wtg,dvr,pda`); the default set is `d2q,dvr,pda`.

### PDA (Zhang et al., SIGIR'21), popularity bias
- **Popularity**: m = the video's share of all logged exposures that day (one stage per day, UTC+8).
- **Training model**: logit = f(u, i) + γ · log m, binary cross-entropy on
  completion (the completion ranker's label), so PDA differs from the
  completion ranker only by the popularity deconfounding.
- **Ranking score**: f(u, i), the deconfounded score (the paper's PD; the
  paper's PDA variant adds predicted future popularity back, which we do not use).
- **γ**: grid {0.02, 0.08, 0.14, 0.20} inside the paper's range [0.02, 0.25];
  the run with the lowest April-12 validation BCE (popularity term included) is evaluated.
- **Deviation**: the paper uses matrix factorization with pairwise BPR and
  ELU'(f)·m^γ. Our logs have explicit negatives (exposed, not completed), so the
  model is pointwise, with the popularity effect multiplicative on the odds.

## Files and order of use

| Step | File | Where it runs |
|---|---|---|
| 1. Labels | `build_baseline_labels.py` → `processed_data_KuaiRand/kuairand_baseline_labels_v1/` | done (39 s) |
| 2. Train | `run_all_baselines.sh` (calls `train_baseline_mlp.py` six times) | Mac, MPS, about 2 hours |
| 3. Score | `modal_run_full_catalog_baselines.py` (+ `full_catalog_worker_baselines.py`, `baseline_scoring.py`) | Modal, after EU is frozen |
| 4. Evaluate | `topq_ope_local.py RANKS.parquet OUTPUT_DIR --draws 500` | locally |

Step 3, from the project root. Environment variables (all optional):
`EU_MODEL_RUN` (EU model folder in `processed_data_KuaiRand`, default the 13d
model), `BASELINE_METHODS` (any of `d2q,wtg,pda`, default all three; each must
have a finished run), `FINAL_EVAL_RUN_NAME` (a new output folder for every run
with different models).

Early run with D2Q only (current EU):

```
BASELINE_METHODS=d2q FINAL_EVAL_RUN_NAME=kuairand_full_catalog_eval_d2q_v1 /opt/anaconda3/bin/modal run --detach python_code_KuaiRand_full/baselines/modal_run_full_catalog_baselines.py
BASELINE_METHODS=d2q FINAL_EVAL_RUN_NAME=kuairand_full_catalog_eval_d2q_v1 /opt/anaconda3/bin/python python_code_KuaiRand_full/baselines/modal_run_full_catalog_baselines.py --collect
python3 python_code_KuaiRand_full/baselines/topq_ope_local.py processed_data_KuaiRand/kuairand_full_catalog_eval_d2q_v1/logged_video_ranks.parquet processed_data_KuaiRand/kuairand_full_catalog_eval_d2q_v1/ope --draws 500
```

Final run: the same three commands with `EU_MODEL_RUN=<frozen EU folder>`, no
`BASELINE_METHODS`, and `FINAL_EVAL_RUN_NAME=kuairand_full_catalog_final_eval_v1`.

The new EU model must keep the `EURegressor` class and the 94-input contract.

`topq_ope_local.py` reproduces the 13d point estimates exactly (60 of 60, differences around 1e-16) on the 13d rank file.

`reference_nb05_cells/` holds plain-text copies of Notebook 05 cells, for reading only.

# From Completion to Preference: learning recommendation targets from biased implicit feedback

Code and processed data for the CS 329H final project. Short-video platforms train recommenders on completion or watch time,
which are distorted by context (video length, position in the session, time of day) and by users' own selection behavior.
We estimate a two-link structural model of viewing:

1. **Behavioral link:** a user's utility $U$ for a video, compared with a data-driven, user-specific selectivity threshold, sets a
   latent mental state $z$ (interested or not).
2. **Contextual link:** given $z$, the observed log watch ratio and explicit actions (like, follow, comment, share, profile enter,
   hate) depend on context features, which absorb contextual biases.

The posterior expected utility $E[U \mid \text{watching}, \text{actions}]$ (the **EU label**) replaces completion as the training
target of a neural ranker. We evaluate it with Top-q self-normalized off-policy evaluation on KuaiRand's uniformly random
exposures, against a completion ranker and four literature baselines (D2Q, D2Q mapped to watch time, WTG/DVR, PDA).

**Reported version:** the full candidate catalog of 7,571 items (ads and picture posts included), 1,053,068 covered random-log
exposures from 22,821 users.

---

## Quickstart (CPU, about 1–2 minutes)

```bash
git lfs install && git lfs pull            # the processed data is stored with Git LFS
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10 or later (tested with 3.10 and 3.13)
pip install -r requirements.txt
bash paper/run_all.sh                       # set PYTHON=python3 if `python` is not on PATH
```

`paper/run_all.sh` regenerates every table and figure of the paper from the processed data in `processed_data_KuaiRand/`
and compares the regenerated files with `results/reference/`. Expected output ends with
`All regenerated outputs match the reported results.` (all comparisons are byte-identical), and the reduced-form step prints a
maximum absolute difference of about 1e-15 from the stored coefficients.

If the raw KuaiRand-27K logs are placed in `KuaiRand-27K/data/` (see Data), the OPE step rebuilds its analysis frame from the
ranker outputs and the raw log instead of loading the saved frame; the result is identical.

## Which script produces which result

| Paper result | Script | Output |
|---|---|---|
| Top-q rates of the 7 rankers, 9 outcomes, q = 0.5–10% (level tables, 90% intervals) | `evaluation/ope_baselines_levels_90ci.py`, `evaluation/make_ope_tables.py` | `results/tables/tables_bold_best.md` |
| EU minus each method, paired 90% intervals (colored tables) | same | `results/tables/tables_eu_minus_method_colored.md` |
| OPE curves (figure) | `paper/make_figures.py` | `results/figures/fig_ope_curves.{pdf,png}` |
| Secondary outcomes (comment, forward, follow); event counts; mean duration of selected videos | `evaluation/full_catalog_doc_extras.py` | `results/tables/doc_extras.md` |
| Completion rate within video-duration bins (Simpson's paradox), all 6 baselines | `evaluation/completion_by_duration_bins_full_all.py`, `evaluation/completion_by_duration_all_tables.py` | `results/tables/completion_by_duration.md` |
| Completion gap at each baseline's duration mix (figure) | `paper/make_figures.py` | `results/figures/fig_completion_gap.{pdf,png}` |
| Contextual-link coefficients (duration elasticity, position, hour of day, history features) | `paper/link2_coefficients.py` | `results/tables/link2_coefficients.md` |
| LaTeX versions of the paper's tables (main-text Top-q table, appendix tables) | `paper/make_latex_tables.py` | `paper/latex_tables/*.tex` |
| Reduced form: session return and same-day continued watching vs EU (joint regressions, within-R² comparisons) | `paper/reduced_form_from_panels.py` (estimation code in `python_code_KuaiRand_full/analyze_*.py`) | `results/reduced_form/new/` |

The regression specifications (fixed effects, controls, clustering, units) are written out in the docstrings of
`python_code_KuaiRand_full/analyze_full_session_mean_eu_and_score_return.py` and
`python_code_KuaiRand_full/analyze_first_k_daily_eu_score_remaining_positive_watch.py`.

## Repository structure

```
README.md, requirements.txt, requirements-pipeline.txt, DATA_MANIFEST.md
paper/                        scripts that build the paper's tables and figures from processed data (+ run_all.sh)
evaluation/                   off-policy evaluation, duration-bin analysis, table generators, reduced-form wrappers
python_code_KuaiRand_full/    the full pipeline: notebooks 01-10, 18 and the modules/scripts they call
  baselines/                  D2Q, WTG/DVR, PDA: labels, training, full-catalog scoring
  text_author_features/       raw-history EU predictor: video texts, text embeddings, features, training, scoring
  videos_only_eval/           optional videos-only catalog (not used in the reported results)
  model_outputs/              trained completion model and baseline checkpoints (small)
overnight_runner/             run_job.py + jobs/*.json: the exact sequence of pipeline steps that produced the results
processed_data_KuaiRand/      processed data needed by paper/run_all.sh (Git LFS)
results/                      regenerated tables/figures; results/reference/ holds the reported versions
scripts/                      export of the larger processed data (see DATA_MANIFEST.md)
```

## Data

- **Raw data:** KuaiRand-27K (Gao et al., CIKM 2022), <https://kuairand.com/>. Download `KuaiRand-27K.tar.gz` from
  <https://zenodo.org/records/10439422> and the supplementary video captions and categories from
  <https://zenodo.org/records/18159199>, and unpack so that `KuaiRand-27K/data/log_standard_4_08_to_4_21_27k_part1.csv` etc.
  exist at the repo root. The raw data (about 53 GB unpacked) is not redistributed here.
- **Processed data in this repo (about 370 MB):** ranker outputs on the random log, the analysis frame, the fitted structural
  model (`final_state_dict.pt`, action parameters, feature specification) and the reduced-form panels.
- **Larger intermediate data (about 110 GB):** listed with sizes in `DATA_MANIFEST.md`; rebuilt by the pipeline below or copied
  into the repo with `scripts/export_processed_data.py`.

## Full pipeline

Every step was run with `overnight_runner/run_job.py <job>`; the job files in `overnight_runner/jobs/` record the exact
notebook cells, scripts, arguments and environment variables. Run them from the repo root (`python overnight_runner/run_job.py setup`, …).
`setup` builds a shadow project root (`overnight_runner/root/`) in which the preprocessing notebooks are re-run for the
expanded user sample (activity thresholds set by environment variables in `nb02.json`).

| Stage | Jobs (in order) | Main code | Compute |
|---|---|---|---|
| 0. Targets from raw logs | (run Notebook 01 once) | `01_clean_data_construct_prediction_targets.ipynb` | CPU |
| 0b. Original-sample runs whose outputs later stages reuse | run notebooks 05, 06 (head weights), 11 (EU MLP; its feature statistics are reused), 11f (larger EU MLP), 12, 13 (random-log features and scores used as audit references), 13d (first full-catalog run; its staged assets and shards are reused) | these notebooks and the modules they import | local CPU/MPS; 11f and 13d on Modal |
| 1. Features for the expanded sample | `setup`, `nb02`, `nb03`, `nb04`, `nb05` (data cells), `nb07`, `python overnight_runner/burnin_exclusions.py .`, `nb08`, `nb09` | notebooks 02–09, `kuairand_preperiod_history.py`, `kuairand_preperiod_context.py` | CPU, hours; ~50 GB disk |
| 2. Structural model with actions (warm start) | `prep_labels`, `struct_launch`, `struct_status`, `struct_collect` | `kuairand_structural_eu_actions*.py`, `modal_structural_eu_actions_expanded.py` | Modal GPU |
| 3. Utility-in-actions structural model → EU labels (84.8M rows) | `uo_launch`, `uo_status`, `uo_collect`, `uo_verify` | `kuairand_structural_eu_utility_only_expanded.py`, `kuairand_structural_eu_utility_actions.py` | Modal H100, about 3.4 h |
| 4. Raw-history EU predictor | `python python_code_KuaiRand_full/build_utility_only_predictor_inputs.py`, `rh_texts_v2`, `rh_embed_launch`, `rh_embed_collect`, `rh_inputs`, `rh_train_launch`, `rh_train_collect` | `text_author_features/` | Modal GPU |
| 5. Score the full catalog in every random-log context (EU, completion) | `ope_texts_v3`, `ope_embed_*`, `ope_assets`, `ope_tests`, `ope_stage`, `ope_pilot`, `ope_launch`, `ope_collect` | `text_author_features/modal_run_full_catalog_raw_history.py`, `text_author_features/kuairand_raw_history_asof.py` | Modal L4, about 19 container-hours (≈ $30) |
| 6. Baselines | labels + training: `baselines/run_all_baselines.sh`; score: `bl_stage`, `bl_pilot`, `bl_launch`, `bl_collect_parts` | `baselines/` | train on a laptop GPU (MPS), about 20 min per model; score on Modal L40S, about 7 container-hours (≈ $18) |
| 7. Evaluation, tables, figures | `paper/run_all.sh` | `evaluation/`, `paper/` | CPU, 1–2 min |
| 8. Reduced form (session return, same-day watching) | `python evaluation/rekey_new_eu_original_users.py .`, then `ret_session`, `ret_firstk` | `analyze_*.py`, `evaluation/run_retention_new_eu.py` | CPU, minutes |

Modal stages need a Modal account (`modal token new`) and the packages in `requirements-pipeline.txt`. Each `modal_*.py` script has
`stage`, `pilot`, `launch`, `status` and `collect` entry points; the pilot runs a few contexts and checks them against local
computations before the paid run.

## Reproducibility notes

- **Seeds:** bootstrap draws use `numpy.random.default_rng(20261106 + 1)` (500 multinomial user-cluster draws); baseline and
  completion models use seed 20260724; structural estimation is deterministic (full-batch L-BFGS from a saved warm start).
- **No leakage:** all features for a random-log context use only interactions in strictly earlier request blocks; the structural
  model and predictors use the pre-period (April 8–21, 2022) only; the random log (April 22 – May 8) is used only for evaluation.
- **Machine-specific paths:** every script resolves paths relative to the repo root; set `CFP_ROOT` to override.
- **Documentation in the code:** every module, class and function (in the scripts and in the notebooks' code cells) has a
  docstring that says what it does and, where it is not obvious, what goes in and comes out.
- Some scripts in `python_code_KuaiRand_full/` belong to earlier model versions that the final pipeline still imports or that the
  job files reference; they are kept so that every job runs, and the README stages list the ones that produce the reported results.

## Attribution

- Dataset: C. Gao, S. Li, Y. Zhang, J. Chen, B. Li, W. Lei, P. Jiang, X. He. KuaiRand: An Unbiased Sequential Recommendation Dataset
  with Randomly Exposed Videos. CIKM 2022.
- Baselines are our re-implementations from the papers (no code copied): D2Q (Zhan et al., KDD 2022), WTG and DVR
  (Zheng et al., MM 2022), PDA (Zhang et al., SIGIR 2021). See `python_code_KuaiRand_full/baselines/README.md`.
- Video-text embeddings use the pretrained `BAAI/bge-small-zh-v1.5` encoder through `sentence-transformers`.
- AI assistance: parts of the code were written with AI coding assistants under the authors' direction and review.

## License

- KuaiRand is released under the Creative Commons Attribution 4.0 International license (CC BY 4.0). The processed data in
  `processed_data_KuaiRand/` is derived from it and is shared under the same terms, with the citation above.
- Code license: **to be chosen by the authors** before the repository is made public (add a `LICENSE` file, e.g. MIT).

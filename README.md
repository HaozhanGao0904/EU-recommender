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

`paper/run_all.sh` regenerates every reported result from the processed data in `processed_data_KuaiRand/` and compares the
regenerated files with `results/reference/`. Expected output ends with `All regenerated outputs match the reported results.`
(all comparisons are byte-identical); the reduced-form steps also print the largest difference from the stored coefficients
(about 1e-16) and from the stored panel summaries (0).

If the raw KuaiRand-27K logs are placed in `KuaiRand-27K/data/` (see Data), the two OPE steps rebuild their analysis frames from
the ranker outputs and the raw log instead of loading the saved frames; the result is identical.

## Which script produces which result

| Result | Script | Output |
|---|---|---|
| Top-q rates of the 7 rankers, 9 outcomes, q = 0.5–10%, with 90% intervals (full catalog) | `evaluation/ope_baselines_levels_90ci.py`, `evaluation/make_ope_tables.py` | `results/tables/tables_bold_best.md` |
| EU minus each method, paired 90% intervals | same | `results/tables/tables_eu_minus_method_colored.md` |
| Secondary outcomes (comment, forward, follow); significant cells per ranker; full catalog vs videos-only (same significance in 176 of 180 cells); mean duration within bins | `evaluation/full_catalog_doc_extras.py` | `results/tables/doc_extras.md` |
| Videos-only catalog (robustness check: the 76 ads and 216 picture posts removed from the candidates) | `evaluation/ope_videos_only_catalog_levels_90ci.py` | `processed_data_KuaiRand/kuairand_eval_videos_only_v1/evaluation/with_level_ci/` |
| Completion rate within video-duration bins, all 6 baselines; EU minus each baseline at the baseline's (or EU's) duration mix | `evaluation/completion_by_duration_bins_full_all.py`, `evaluation/completion_by_duration_all_tables.py` | `results/tables/completion_by_duration.md` (all numbers: `processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci/completion_by_duration_all/`) |
| Reduced form: session return and same-day continued watching vs EU, new and old EU labels (joint regressions), with base rates and sample sizes | `paper/reduced_form_from_panels.py` (estimation code in `python_code_KuaiRand_full/analyze_*.py`), `evaluation/make_retention_tables.py` | `results/tables/retention_reduced_form_tables.md`; coefficients in `results/reduced_form/{new,old}/` |

The regression specifications (fixed effects, controls, clustering, units) are written out in the docstrings of
`python_code_KuaiRand_full/analyze_full_session_mean_eu_and_score_return.py` and
`python_code_KuaiRand_full/analyze_first_k_daily_eu_score_remaining_positive_watch.py`.

## Paper tables and figures

Step 6 of `paper/run_all.sh` writes every table of the paper as LaTeX and draws Figure 3:

| Paper item | Script | Output |
|---|---|---|
| Table 1 (reduced form) | `paper/make_paper_tables.py` | `results/paper_tables/table1_reduced_form.tex` |
| Table 2 (completion, pooled and within duration bins) | `paper/make_paper_tables.py` | `results/paper_tables/table2_completion.tex` |
| Figure 3 (EU's advantage on six engagement outcomes) | `paper/make_ope_figures.py` | `results/figures/ope_row1_like_hate_share.png`, `results/figures/ope_row2_profile_longview_shortview.png` |
| Appendix G.1, Tables 5–13 (Top-q rates and differences, nine outcomes) | `paper/make_paper_tables.py` | `results/paper_tables/appendix_ope.tex` |
| Appendix G.2, Tables 14–21 (duration mix, completion by duration bin, robustness, decomposition) | `paper/make_paper_tables.py` | `results/paper_tables/appendix_bins.tex` (counts quoted in the text are printed to `results/logs/paper_tables.log`) |
| Appendix G.3, Table 22 (all reduced-form specifications) | `paper/make_paper_tables.py` | `results/paper_tables/appendix_rf_full.tex` |
| Appendix G.4, Figure 4 (distributions of video duration, play duration, watch ratio) | `python paper/make_watch_distributions.py .` (needs the raw log in `KuaiRand-27K/data/`) | `results/figures/video_duration.png`, `play_duration.png`, `watch_ratio.png` |

Figures 1 and 2 are schematic illustrations of the model, not results. Tables 3 and 4 list covariates and features.
The LaTeX tables use the color macros defined in the paper's preamble and at the top of its appendix.

## Repository structure

```
README.md, requirements.txt, requirements-pipeline.txt, DATA_MANIFEST.md
paper/                        run_all.sh (quickstart), the reduced-form re-estimation, and the scripts that write the paper's tables and figures
evaluation/                   off-policy evaluation, duration-bin analysis, table generators, reduced-form wrappers
python_code_KuaiRand_full/    the full pipeline: notebooks 01-13d, 18 and the modules/scripts they call
  baselines/                  D2Q, WTG/DVR, PDA: labels, training, full-catalog scoring
  text_author_features/       raw-history EU predictor: video texts, text embeddings, features, training, scoring
  videos_only_eval/           videos-only catalog (robustness check): excluded items and rank corrections
  model_outputs/              trained completion model and baseline checkpoints (small)
overnight_runner/             run_job.py + jobs/*.json: the exact sequence of pipeline steps that produced the results
processed_data_KuaiRand/      processed data needed by paper/run_all.sh (Git LFS)
results/                      regenerated tables; results/reference/ holds the reported versions
scripts/                      export of the larger processed data (see DATA_MANIFEST.md)
```

## Data

- **Raw data:** KuaiRand-27K (Gao et al., CIKM 2022), <https://kuairand.com/>. Download `KuaiRand-27K.tar.gz` from
  <https://zenodo.org/records/10439422> and the supplementary video captions and categories from
  <https://zenodo.org/records/18159199>, and unpack so that `KuaiRand-27K/data/log_standard_4_08_to_4_21_27k_part1.csv` etc.
  exist at the repo root. The raw data (about 53 GB unpacked) is not redistributed here.
- **Processed data in this repo (about 490 MB):** ranker outputs on the random log, the analysis frames, the videos-only rank
  corrections, the fitted structural model (`final_state_dict.pt`, action parameters, feature specification) and the reduced-form panels.
- **Larger intermediate data (about 110 GB):** listed with sizes in `DATA_MANIFEST.md`; rebuilt by the pipeline below or copied
  into the repo with `scripts/export_processed_data.py`.

## Full pipeline

Run everything from the repo root, in the order below. A step is a notebook (run in Jupyter), a plain command, or a job:
`python overnight_runner/run_job.py <job>` runs `overnight_runner/jobs/<job>.json`, which records the exact notebook cells, string
patches, script, arguments and environment variables that were used. The `setup` job builds a shadow project root
(`overnight_runner/root/`) in which notebooks 02–09 are re-run for the expanded user sample (activity thresholds set by
environment variables in `nb02.json`); later stages read from it.

| Stage | Steps (in order) | Main code | Compute |
|---|---|---|---|
| 0. Original sample (2,193 users); its outputs are reused later | notebooks 01–10; then 11 (EU MLP; its feature statistics are reused), 11f, 12, 13 (audit references), 13d (first full-catalog run; its staged assets are reused), 18 (actions model; warm start for stage 2); `python python_code_KuaiRand_full/materialize_preperiod_completion_predictions.py`; reduced form with the old EU label: `python python_code_KuaiRand_full/analyze_full_session_mean_eu_and_score_return.py`, `python python_code_KuaiRand_full/analyze_first_k_daily_eu_score_remaining_positive_watch.py` | the notebooks and the modules they import | local CPU/MPS; 11f, 13d and 18 on Modal |
| 1. Features for the expanded sample (22,821 users) | `setup`, `nb02`, `nb03`, `nb04`, `nb05` (data cells), `nb07`, `python overnight_runner/burnin_exclusions.py .`, `nb08`, `nb09` | notebooks 02–09, `kuairand_preperiod_history.py`, `kuairand_preperiod_context.py` | CPU, hours; ~50 GB disk |
| 2. Structural model with actions (warm start for stage 3) | `prep_labels`, `struct_check`, `struct_launch`, `struct_status`, `struct_collect` | `kuairand_structural_eu_actions*.py`, `modal_structural_eu_actions_expanded.py` | CPU check, then Modal GPU |
| 3. Utility-in-actions structural model → EU labels (84.8M rows) | `smoke_u`, `uo_check5`, `uo_launch`, `uo_status`, `uo_collect`, `uo_verify` | `kuairand_structural_eu_utility_only_expanded.py`, `kuairand_structural_eu_utility_actions.py`, `smoke_utility_only_actions.py` | CPU checks, then Modal H100, about 3.4 h |
| 4. Raw-history EU predictor | `python python_code_KuaiRand_full/build_utility_only_predictor_inputs.py`; video texts and embeddings: `ta_texts`, `ta_embed_launch`, `ta_embed_collect` (v1), `rh_texts_v2`, `rh_embed_launch`, `rh_embed_collect` (v2); `rh_inputs`, `rh_train_launch`, `rh_train_collect` | `text_author_features/` | Modal L4 (embeddings), L40S (training) |
| 5. Score the full catalog in every random-log context (EU, completion) | `ope_texts_v3`, `ope_embed_launch`, `ope_embed_collect` (v3 texts), `ope_assets`, `ope_tests`, `ope_stage`, `ope_pilot`, `ope_launch`, `ope_status`, `ope_collect` | `text_author_features/modal_run_full_catalog_raw_history.py`, `text_author_features/kuairand_raw_history_asof.py` | Modal L4, about 19 container-hours (≈ $30) |
| 6. Baselines | labels + training: `bash python_code_KuaiRand_full/baselines/run_all_baselines.sh`; scoring: `bl_stage`, `bl_pilot`, `bl_launch`, `bl_status`, `bl_collect_parts` | `baselines/` | train on a laptop GPU (MPS), about 20 min per model; score on Modal L40S, about 7 container-hours (≈ $18) |
| 7. Videos-only catalog (robustness check) | `python python_code_KuaiRand_full/videos_only_eval/build_excluded_items.py .`, `vo_pilot`, `vo_launch`, `vo_status`, `vo_collect` | `videos_only_eval/` | Modal L4/L40S |
| 8. Reduced form with the new EU label | `python evaluation/rekey_new_eu_original_users.py .`, `ret_session`, `ret_firstk` | `evaluation/run_retention_new_eu.py`, `analyze_*.py` | CPU, minutes |
| 9. Evaluation and tables | `bash paper/run_all.sh` | `evaluation/`, `paper/` | CPU, 1–2 min |

Modal stages need a Modal account (`modal token new`) and the packages in `requirements-pipeline.txt`. The `modal_*.py` scripts
have entry points such as `stage`, `pilot`, `launch`, `status` and `collect`; where there is a pilot, it runs a few contexts and
checks them against local computations before the paid run.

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

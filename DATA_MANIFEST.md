# Processed data: what is in the repo and what is not

The repo ships the processed files that `paper/run_all.sh` needs (about 490 MB, tracked with Git LFS). The larger intermediate
files of the full pipeline are listed below. They are rebuilt by the pipeline stages in the README, or can be copied into this
repo with `python scripts/export_processed_data.py --source <folder holding processed_data_KuaiRand> --max-gb <budget>`.
Paths under `overnight_runner/root/` belong to the expanded-sample shadow root (see README, stage 1). That folder is ignored by `.gitignore`; to upload exported folders from it, add them with `git add -f`.

| Size (GB) | Path (relative to the original project root) | In repo |
|---|---|---|
| 8.29 | `overnight_runner/root/processed_data_KuaiRand/kuairand_pretraining_history_features_v2` | no |
| 7.93 | `overnight_runner/root/processed_data_KuaiRand/kuairand_pretraining_static_features_eligible_users.parquet` | no |
| 7.75 | `processed_data_KuaiRand/kuairand_eu_predictor_raw_history_v1` | no |
| 7.22 | `overnight_runner/root/processed_data_KuaiRand/kuairand_pretraining_mlp_dataset_v1` | no |
| 6.40 | `processed_data_KuaiRand/kuairand_structural_eu_actions_expanded_v1` | no |
| 6.25 | `processed_data_KuaiRand/kuairand_structural_eu_utility_only_expanded_v1` | partly |
| 5.54 | `processed_data_KuaiRand/kuairand_video_text_v3` | no |
| 5.33 | `overnight_runner/root/processed_data_KuaiRand/kuairand_structural_eu_estimation_v1` | no |
| 4.42 | `processed_data_KuaiRand/kuairand_pretraining_static_features.parquet` | no |
| 4.21 | `processed_data_KuaiRand/kuairand_ope_raw_history_v1` | no |
| 4.06 | `processed_data_KuaiRand/kuairand_structural_eu_actions_v1` | no |
| 4.04 | `overnight_runner/root/processed_data_KuaiRand/kuairand_structural_eu_apr08_21_v2` | no |
| 3.95 | `processed_data_KuaiRand/kuairand_post_randomization_targets.parquet` | no |
| 3.28 | `processed_data_KuaiRand/kuairand_structural_eu_em_canonical_v3` | no |
| 2.96 | `processed_data_KuaiRand/kuairand_eu_predictor_utility_only_v1` | no |
| 2.88 | `processed_data_KuaiRand/kuairand_pretraining_targets.parquet` | no |
| 2.88 | `processed_data_KuaiRand/kuairand_structural_eu_estimation_v1` | partly |
| 2.54 | `processed_data_KuaiRand/kuairand_video_text_v2` | no |
| 2.44 | `processed_data_KuaiRand/kuairand_pretraining_history_features_v2` | no |
| 2.30 | `processed_data_KuaiRand/kuairand_pretraining_static_features_eligible_users.parquet` | no |
| 2.30 | `processed_data_KuaiRand/kuairand_eu_prediction_mlp_v1_75epochs` | no |
| 2.27 | `overnight_runner/root/processed_data_KuaiRand/kuairand_pretraining_context_features_v1` | no |
| 2.11 | `processed_data_KuaiRand/kuairand_pretraining_mlp_dataset_v1` | no |
| 1.41 | `processed_data_KuaiRand/kuairand_video_metadata_memmap_v2` | no |
| 1.29 | `processed_data_KuaiRand/kuairand_structural_eu_apr08_21_v2` | no |
| 1.21 | `processed_data_KuaiRand/kuairand_video_text_v1` | no |
| 0.81 | `overnight_runner/root/processed_data_KuaiRand/kuairand_category_beliefs_apr08_21_lastk_v2` | no |
| 0.70 | `processed_data_KuaiRand/kuairand_head_weights_apr13_train_apr14_validation_v1` | no |
| 0.67 | `processed_data_KuaiRand/kuairand_pretraining_context_features_v1` | no |
| 0.64 | `processed_data_KuaiRand/kuairand_baseline_labels_v1` | no |
| 0.39 | `processed_data_KuaiRand/kuairand_eu_labels_new_on_original_rows_v1` | no |
| 0.28 | `processed_data_KuaiRand/kuairand_full_catalog_baselines_v1` | partly |
| 0.24 | `processed_data_KuaiRand/kuairand_full_catalog_best_eu_20261104_v1` | partly |
| 0.22 | `processed_data_KuaiRand/kuairand_post_random_eu_features_v1` | no |
| 0.19 | `processed_data_KuaiRand/kuairand_preperiod_completion_predictions_v1` | no |
| 0.13 | `overnight_runner/root/processed_data_KuaiRand/kuairand_pretraining_mlp_session_partition_v2` | no |
| 0.13 | `processed_data_KuaiRand/kuairand_video_upload_day_memmap_v1` | no |
| 0.12 | `processed_data_KuaiRand/kuairand_eval_videos_only_v1` | partly |
| 0.12 | `processed_data_KuaiRand/kuairand_post_random_rank_predictions_v1` | no |
| 0.11 | `processed_data_KuaiRand/kuairand_category_beliefs_apr08_21_lastk_v2` | no |
| 0.08 | `processed_data_KuaiRand/kuairand_structural_eu_estimation_canonical_v2` | no |
| 0.08 | `overnight_runner/root/processed_data_KuaiRand/kuairand_post_random_static_features.parquet` | no |
| 0.08 | `processed_data_KuaiRand/kuairand_post_random_static_features.parquet` | partly |
| 0.06 | `processed_data_KuaiRand/kuairand_static_preprocessing_eligible_train.pkl` | no |
| 0.06 | `overnight_runner/root/processed_data_KuaiRand/kuairand_static_preprocessing_eligible_train.pkl` | no |
| 0.05 | `processed_data_KuaiRand/kuairand_full_catalog_raw_history_eu_v1` | partly |
| 0.05 | `processed_data_KuaiRand/kuairand_full_catalog_utility_only_eu_v1` | no |
| 0.04 | `processed_data_KuaiRand/kuairand_pretraining_mlp_session_partition_v2` | no |
| 0.04 | `processed_data_KuaiRand/kuairand_eu_mlp_wide_deep_v1_20261104` | no |
| 0.03 | `processed_data_KuaiRand/kuairand_full_session_new_eu_completion_score_return_v1` | partly |
| 0.03 | `processed_data_KuaiRand/kuairand_full_session_eu_completion_score_return_v2` | partly |
| 0.03 | `processed_data_KuaiRand/kuairand_early_eu_behavioral_response_v1` | no |
| 0.01 | `processed_data_KuaiRand/kuairand_first_k_daily_new_eu_completion_score_positive_watch_v1` | partly |
| 0.01 | `processed_data_KuaiRand/kuairand_first_k_daily_eu_completion_score_positive_watch_v2` | partly |
| 0.01 | `overnight_runner/root/processed_data_KuaiRand/kuairand_structural_eu_actions_labels_expanded_v1` | no |
| 0.01 | `processed_data_KuaiRand/kuairand_first_k_daily_eu_score_usage_v1` | no |
| 0.01 | `processed_data_KuaiRand/kuairand_daily_eu_usage_twfe_v1` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_structural_eu_actions_labels_v1` | no |
| 0.00 | `overnight_runner/root/processed_data_KuaiRand/kuairand_eligible_pretraining_users.parquet` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_eligible_pretraining_users.parquet` | no |
| 0.00 | `processed_data_KuaiRand/.DS_Store` | no |
| 0.00 | `processed_data_KuaiRand/target_pairwise_correlations.csv` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_static_feature_run_summary.json` | no |
| 0.00 | `overnight_runner/root/processed_data_KuaiRand/kuairand_static_feature_run_summary.json` | no |
| 0.00 | `processed_data_KuaiRand/target_raw_input_issues.csv` | no |
| 0.00 | `processed_data_KuaiRand/target_quality_report.csv` | no |
| 0.00 | `processed_data_KuaiRand/target_integrity_checks.csv` | no |
| 0.00 | `processed_data_KuaiRand/retention_reduced_form_tables_20261205.md` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_target_schema.json` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_static_preprocessing_summary.json` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_static_preprocessing_eligible_train_summary.json` | no |
| 0.00 | `processed_data_KuaiRand/kuairand_static_feature_schema_filtered.json` | no |
| 0.00 | `overnight_runner/root/processed_data_KuaiRand/kuairand_static_preprocessing_eligible_train_summary.json` | no |
| 0.00 | `overnight_runner/root/processed_data_KuaiRand/kuairand_static_feature_schema_filtered.json` | no |
| 0.00 | `overnight_runner/root/processed_data_KuaiRand/kuairand_structural_eu_estimation_canonical_v2` | no |

Total listed: 110.6 GB. Raw KuaiRand-27K (about 53 GB unpacked) is not redistributed; see README.

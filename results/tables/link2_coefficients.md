# Second-link context coefficients (log watch ratio)

Units: change in log watch ratio per 1 standard deviation of the feature (per 0 -> 1 for binary features). 0.1 is roughly a 10% higher watch ratio.

Average category intercept by state (log watch ratio): not interested -2.680, interested -0.483.

| Feature | Not interested | Interested |
|---|---|---|
| `i_video_duration_log1p` | -1.2246 | -0.4423 |
| `base_session_position` | -0.0598 | -0.0745 |
| `base_session_position_sq` | +0.0173 | +0.0732 |
| `block_size_log1p` | +0.0225 | -0.0149 |
| `ctx_time_sin` | +0.0084 | +0.0074 |
| `ctx_time_cos` | +0.0026 | +0.0044 |
| `ctx_is_weekend` | -0.0001 | -0.0041 |
| `hist_has_author_history` | -0.0134 | +0.0237 |
| `hist_ema_watch_ratio` | +0.0805 | -0.0993 |
| `hist_ema_any_watch` | +0.0312 | -0.0175 |
| `hist_ema_complete` | -0.0730 | +0.0410 |
| `hist_ema_long_view` | +0.0624 | +0.0692 |
| `hist_ema_rewatch` | +0.0218 | +0.0774 |
| `hist_ema_short_view` | -0.3081 | +0.0002 |
| `hist_ema_active_engagement` | -0.0171 | +0.0057 |
| `hist_user_cat1_ema_long_view` | +0.0837 | +0.0190 |
| `hist_has_cat1_history` | -0.0577 | -0.1091 |
| `hist_cat1_recency` | +0.0042 | +0.0167 |
| `hist_cat_entropy_l2` | +0.0098 | -0.0004 |
| `hist_author_recency` | +0.0057 | +0.0027 |
| `hist_prev_session_request_count_log1p` | +0.0166 | -0.0179 |
| `hist_intersession_gap_hours` | +0.0081 | +0.0035 |

## Duration

Elasticity of the watch ratio with respect to video duration: not interested -1.004, interested -0.362. Elasticity of seconds watched (1 + the above): not interested -0.004, interested +0.638. Doubling the duration multiplies the watch ratio by 0.50 (not interested) and 0.78 (interested).

## Position in the session (block rank / number of blocks; 0 = start, 1 = end)

| Position | Not interested | Interested |
|---|---|---|
| 0.1 | +0.0688 | +0.0279 |
| 0.25 | +0.0403 | +0.0012 |
| 0.5 | -0.0016 | -0.0191 |
| 0.75 | -0.0363 | -0.0095 |
| 1 | -0.0639 | +0.0302 |

## Hour of day (Beijing time; one sine-cosine pair, so peak and trough are 12 h apart by construction)

| Hour | Not interested | Interested |
|---|---|---|
| 0 | +0.0076 | +0.0100 |
| 3 | +0.0157 | +0.0163 |
| 6 | +0.0169 | +0.0153 |
| 9 | +0.0105 | +0.0075 |
| 12 | +0.0003 | -0.0024 |
| 15 | -0.0078 | -0.0087 |
| 18 | -0.0091 | -0.0077 |
| 21 | -0.0027 | +0.0000 |

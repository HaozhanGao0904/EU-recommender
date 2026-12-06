"""Build row-aligned training labels for the D2Q, WTG and PDA baselines.

Every statistic that defines a label (D2Q duration groups and watch-time CDFs,
WTG duration bins and their means and standard deviations) is fitted on
partition role 0 only: April 8-11, the same rows that trained the completion
ranker (`kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2`).
Nothing here reads the random log.

Output, one sidecar per dataset part, row-aligned with
`kuairand_pretraining_mlp_dataset_v1/parts/part-XXXXX.parquet`:

    kuairand_baseline_labels_v1/parts/part-XXXXX.npy   float32, shape (n, 4)
        column 0  d2q_label   within-duration-group watch-time quantile in [0, 1]
        column 1  wtg_label   (watch time - bin mean) / bin std
        column 2  pda_logpop  log of the video's share of that day's exposures
        column 3  d2q_group   duration group index (stored as float)
    Invalid labels are NaN. Validity follows the dataset's `mask_y_complete`,
    which is 1 exactly when play time and duration are both valid.

    kuairand_baseline_labels_v1/d2q_tables.npz
        group_boundaries   inner cut points on the standardized
                           `i_video_duration_log1p` feature (scoring uses the
                           same column, so group assignment is identical)
        inverse_quantiles  (groups, 1001) watch-time quantiles in seconds,
                           used to map a predicted quantile back to watch time
    kuairand_baseline_labels_v1/label_statistics.json

The script streams one dataset part at a time and stays under about 1.5 GB.

    python3 python_code_KuaiRand_full/baselines/build_baseline_labels.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D2Q_GROUPS = 30            # paper's best setting (Zhan et al., KDD'22, Table 2)
D2Q_QUANTILE_POINTS = 1001
WTG_MIN_ROWS_PER_BIN = 10_000  # paper: "each bin has over 10,000 data points"
LOCAL_OFFSET_MS = 8 * 3600 * 1000
DAY_MS = 86_400_000
TRAIN_ROLE = 0
VIDEO_BITS = 26            # key = day_index << VIDEO_BITS | video_id
COLUMNS = ["static_row_index", "video_id", "time_ms", "i_video_duration_log1p", "mask_y_complete"]


def locate_project_root() -> Path:
    """Return the first of the working directory and this file's parents that holds processed_data_KuaiRand/ and
    python_code_KuaiRand_full/.
    """
    for candidate in [Path.cwd().resolve(), *Path(__file__).resolve().parents]:
        if (candidate / "processed_data_KuaiRand").is_dir() and (
            candidate / "python_code_KuaiRand_full"
        ).is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


def mid_rank_cdf(sorted_sample: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Empirical CDF with ties counted as half: (#below + #equal / 2) / n."""
    below = np.searchsorted(sorted_sample, values, side="left")
    not_above = np.searchsorted(sorted_sample, values, side="right")
    return ((below + not_above) / 2.0 / len(sorted_sample)).astype(np.float32)


def greedy_second_bins(seconds: np.ndarray, minimum_rows: int) -> np.ndarray:
    """Lower edges (whole seconds) of 1-second bins, merged upward until each
    holds at least `minimum_rows` training rows; a short last bin joins the
    previous one."""
    counts = np.bincount(seconds)
    edges, running = [0], 0
    for second, count in enumerate(counts):
        running += int(count)
        if running >= minimum_rows and second + 1 < len(counts):
            edges.append(second + 1)
            running = 0
    if running < minimum_rows and len(edges) > 1:
        edges.pop()
    return np.asarray(edges, dtype=np.int64)


def read_part(dataset_dir: Path, partition_dir: Path, name: str, play_s: np.ndarray, dur_s: np.ndarray):
    """Read one dataset part with its session roles, play time and duration (seconds) and its completion mask."""
    table = pq.ParquetFile(dataset_dir / "parts" / name).read(columns=COLUMNS)
    roles = np.load(partition_dir / "parts" / f"{Path(name).stem}.npy")
    if len(roles) != table.num_rows:
        raise AssertionError(f"Partition sidecar length mismatch for {name}")
    sri = table["static_row_index"].to_numpy()
    mask = np.nan_to_num(table["mask_y_complete"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    watch, duration = play_s[sri], dur_s[sri]
    valid = (mask == 1) & np.isfinite(watch) & (watch >= 0) & np.isfinite(duration) & (duration > 0)
    return {
        "video": table["video_id"].to_numpy().astype(np.int64),
        "day": ((table["time_ms"].to_numpy() + LOCAL_OFFSET_MS) // DAY_MS).astype(np.int64),
        "dur_feature": table["i_video_duration_log1p"].to_numpy().astype(np.float32),
        "role": roles.astype(np.uint8),
        "watch": watch, "duration": duration, "valid": valid,
    }


def main() -> None:
    """Build row-aligned baseline labels for every dataset part and write them with their statistics.

    Columns (see the module docstring): the D2Q quantile of watch time within its duration group, WTG (watch time
    standardized within 1-second duration bins, merged to at least 10,000 training rows), the log of the video's
    share of the day's exposures (PDA), and the D2Q duration group. Bins and quantiles are fitted on role 0 only.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-name", default="kuairand_baseline_labels_v1")
    args = parser.parse_args()

    started = time.time()
    root = locate_project_root()
    processed = root / "processed_data_KuaiRand"
    dataset_dir = processed / "kuairand_pretraining_mlp_dataset_v1"
    partition_dir = processed / "kuairand_pretraining_mlp_session_partition_v2"
    static_path = processed / "kuairand_pretraining_static_features_eligible_users.parquet"
    output_dir = processed / args.output_name
    if (output_dir / "label_statistics.json").is_file():
        raise FileExistsError(f"{output_dir} already holds labels; choose a new --output-name")
    (output_dir / "parts").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text())
    part_names = list(manifest["part_names"])

    # Raw watch time and duration in seconds, indexed by static_row_index (= row position).
    static_file = pq.ParquetFile(static_path)
    play_s = np.empty(static_file.metadata.num_rows, dtype=np.float32)
    dur_s = np.empty(static_file.metadata.num_rows, dtype=np.float32)
    offset = 0
    for i in range(static_file.metadata.num_row_groups):
        group = static_file.read_row_group(i, columns=["play_time_ms", "duration_ms"])
        n = group.num_rows
        play_s[offset:offset + n] = group["play_time_ms"].to_numpy(zero_copy_only=False) / 1000.0
        dur_s[offset:offset + n] = group["duration_ms"].to_numpy(zero_copy_only=False) / 1000.0
        offset += n
    print(f"static rows {offset:,} loaded ({time.time() - started:.0f}s)", flush=True)

    # Pass 1: training sample for the label statistics and (day, video) keys for popularity.
    fit_x, fit_watch, fit_seconds, keys = [], [], [], []
    rows = valid_rows = 0
    first_day = None
    for name in part_names:
        part = read_part(dataset_dir, partition_dir, name, play_s, dur_s)
        if int(part["video"].max()) >= 1 << VIDEO_BITS:
            raise AssertionError("video_id exceeds the popularity key width")
        first_day = int(part["day"].min()) if first_day is None else min(first_day, int(part["day"].min()))
        fit = part["valid"] & (part["role"] == TRAIN_ROLE)
        fit_x.append(part["dur_feature"][fit])
        fit_watch.append(part["watch"][fit])
        fit_seconds.append(np.floor(part["duration"][fit]).astype(np.int32))
        keys.append((part["day"] << VIDEO_BITS) | part["video"])
        rows += len(part["video"])
        valid_rows += int(part["valid"].sum())
    fit_x = np.concatenate(fit_x)
    fit_watch = np.concatenate(fit_watch).astype(np.float64)
    fit_seconds = np.concatenate(fit_seconds)
    keys = np.concatenate(keys)
    print(f"rows={rows:,} valid={valid_rows:,} fit={len(fit_x):,} ({time.time() - started:.0f}s)", flush=True)

    # D2Q: equal-frequency duration groups, within-group watch-time CDF.
    boundaries = np.unique(np.quantile(fit_x, np.arange(1, D2Q_GROUPS) / D2Q_GROUPS))
    fit_group = np.searchsorted(boundaries, fit_x, side="right")
    n_groups = len(boundaries) + 1
    probability_grid = np.linspace(0.0, 1.0, D2Q_QUANTILE_POINTS)
    group_samples = [np.sort(fit_watch[fit_group == g]) for g in range(n_groups)]
    if min(len(s) for s in group_samples) == 0:
        raise AssertionError("A D2Q group has no training rows")
    inverse = np.stack([np.quantile(s, probability_grid) for s in group_samples])

    # WTG: 1-second duration bins (merged where sparse), bin mean and std of watch time.
    edges = greedy_second_bins(fit_seconds, WTG_MIN_ROWS_PER_BIN)
    fit_bin = np.searchsorted(edges, fit_seconds, side="right") - 1
    bin_rows = np.bincount(fit_bin, minlength=len(edges))
    bin_mean = np.bincount(fit_bin, weights=fit_watch, minlength=len(edges)) / bin_rows
    bin_sq = np.bincount(fit_bin, weights=fit_watch ** 2, minlength=len(edges)) / bin_rows
    bin_std = np.sqrt(np.maximum(bin_sq - bin_mean ** 2, 0.0))
    if (bin_std <= 0).any():
        raise AssertionError("A WTG bin has zero watch-time variance")
    del fit_x, fit_watch, fit_seconds, fit_group, fit_bin

    # PDA: per-day exposure counts of each video.
    keys.sort()
    unique_keys, key_counts = np.unique(keys, return_counts=True)
    del keys
    day_of_key = (unique_keys >> VIDEO_BITS)
    day_totals = {int(d): int(key_counts[day_of_key == d].sum()) for d in np.unique(day_of_key)}
    print(f"statistics fitted: {n_groups} D2Q groups, {len(edges)} WTG bins, "
          f"{len(unique_keys):,} day-video pairs ({time.time() - started:.0f}s)", flush=True)

    # Pass 2: labels for every row, written per part.
    summary_values = {"d2q": [], "wtg": [], "logpop": []}
    for name in part_names:
        part = read_part(dataset_dir, partition_dir, name, play_s, dur_s)
        n, valid = len(part["video"]), part["valid"]
        group = np.searchsorted(boundaries, part["dur_feature"], side="right")
        d2q = np.full(n, np.nan, dtype=np.float32)
        for g in np.unique(group[valid]):
            chosen = valid & (group == g)
            d2q[chosen] = mid_rank_cdf(group_samples[g], part["watch"][chosen].astype(np.float64))
        seconds = np.floor(np.where(valid, part["duration"], 0.0)).astype(np.int64)
        wtg_bin = np.searchsorted(edges, seconds, side="right") - 1
        wtg = np.full(n, np.nan, dtype=np.float32)
        wtg[valid] = ((part["watch"][valid] - bin_mean[wtg_bin[valid]]) / bin_std[wtg_bin[valid]]).astype(np.float32)
        key = (part["day"] << VIDEO_BITS) | part["video"]
        position = np.searchsorted(unique_keys, key)
        if not np.array_equal(unique_keys[position], key):
            raise AssertionError("Popularity lookup failed")
        day_values, day_inverse = np.unique(part["day"], return_inverse=True)
        totals = np.asarray([day_totals[int(d)] for d in day_values], dtype=np.float64)[day_inverse]
        logpop = np.log(key_counts[position] / totals).astype(np.float32)
        block = np.stack([d2q, wtg, logpop, group.astype(np.float32)], axis=1).astype(np.float32)
        np.save(output_dir / "parts" / f"{Path(name).stem}.npy", block)
        train = part["role"] == TRAIN_ROLE
        take = np.random.default_rng(0).random(n) < 0.05
        summary_values["d2q"].append(d2q[train & take])
        summary_values["wtg"].append(wtg[train & take])
        summary_values["logpop"].append(logpop[train & take])

    np.savez(output_dir / "d2q_tables.npz", group_boundaries=boundaries,
             inverse_quantiles=inverse, probability_grid=probability_grid)

    def q(values: list[np.ndarray]) -> dict[str, float]:
        """Return selected quantiles (0, 0.1%, 1%, 50%, 99%, 99.9%, 100%) of the finite values of the given arrays."""
        values = np.concatenate(values)
        values = values[np.isfinite(values)]
        points = [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0]
        return {str(p): float(v) for p, v in zip(points, np.quantile(values, points))}

    statistics = {
        "fit_scope": "partition role 0 (April 8-11 complete sessions) with valid play time and duration",
        "source_dataset_fingerprint": manifest["fingerprint"],
        "rows": rows, "valid_rows": valid_rows,
        "fit_rows": int(sum(len(s) for s in group_samples)),
        "columns": ["d2q_label", "wtg_label", "pda_logpop", "d2q_group"],
        "d2q": {
            "requested_groups": D2Q_GROUPS, "groups": n_groups,
            "grouping_feature": "i_video_duration_log1p (standardized, as stored in the dataset and in scoring frames)",
            "group_boundaries": boundaries.tolist(),
            "group_training_rows": [int(len(s)) for s in group_samples],
            "group_training_watch_median_seconds": [float(np.median(s)) for s in group_samples],
            "label_definition": "mid-rank empirical CDF of watch time (seconds) within the group's role-0 sample",
            "label_quantiles_role0_5pct_sample": q(summary_values["d2q"]),
        },
        "wtg": {
            "bin_rule": f"1-second duration bins from interaction duration_ms, merged upward until >= {WTG_MIN_ROWS_PER_BIN:,} role-0 rows",
            "bins": int(len(edges)),
            "bin_lower_edges_seconds": edges.tolist(),
            "bin_training_rows": bin_rows.tolist(),
            "bin_mean_seconds": bin_mean.tolist(),
            "bin_std_seconds": bin_std.tolist(),
            "label_quantiles_role0_5pct_sample": q(summary_values["wtg"]),
        },
        "pda": {
            "stage": "local calendar day, UTC+8",
            "popularity": "the video's logged exposures that day / all logged exposures that day (eligible-user standard log)",
            "first_day_index_utc8": first_day,
            "day_totals": {str(k): v for k, v in sorted(day_totals.items())},
            "logpop_quantiles_role0_5pct_sample": q(summary_values["logpop"]),
        },
        "seconds": time.time() - started,
    }
    (output_dir / "label_statistics.json").write_text(json.dumps(statistics, indent=2))
    print(json.dumps({k: statistics[k] for k in ["rows", "valid_rows", "fit_rows", "seconds"]}))
    for key in ["d2q", "wtg"]:
        print(key, statistics[key]["label_quantiles_role0_5pct_sample"])
    print("pda logpop", statistics["pda"]["logpop_quantiles_role0_5pct_sample"])


if __name__ == "__main__":
    main()

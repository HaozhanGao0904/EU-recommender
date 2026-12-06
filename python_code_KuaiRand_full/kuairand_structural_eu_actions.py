"""Structural EU with explicit-feedback measurements (state-dependent version).

This module re-estimates the Notebook 09c/10 structural model after adding one
measurement equation per explicit action. Every existing equation is unchanged:

    U_n ~ N(mu_ik, sigma_ik^2),  z_n = 1{U_n >= tau_g},
    pi_n = Phi((mu_ik - tau_g) / sigma_ik)                       (first link)
    y_n | z_n = z ~ N(m_zn, v_zn)                                (watch-ratio link)

New: for each action s (like, follow, comment, share, profile entry) with
a_ns = 1 if the action happened on interaction n,

    P(a_ns = 1 | z_n = z, y_n, x_n)
        = Phi(c_zs + r_s * ystd_n + x_n' psi_s + tab_s[tab_n])       (probit)

c_zs is a state-specific intercept; r_s (effect of the standardized log watch
ratio ystd_n), psi_s (numeric mean-link features) and tab_s (tab effects) are
shared by both states. Given z_n, y_n and x_n, actions are independent. An
action whose validity mask is 0 contributes nothing.

Row likelihood:
    L_n = sum_z pi_n(z) * f_z(y_n) * prod_s P(a_ns | z, y_n, x_n)

The penalized objective is the Notebook 10 objective (mean negative log
likelihood + normalized score-anchor penalty + measurement ridge) plus a ridge
on the action slopes. With every action removed it equals Notebook 10 exactly.

Stages (run from the project root or anywhere inside it):
    python python_code_KuaiRand_full/kuairand_structural_eu_actions.py prepare
    python python_code_KuaiRand_full/kuairand_structural_eu_actions.py fit --device mps
    python python_code_KuaiRand_full/kuairand_structural_eu_actions.py smoke   # small CPU test

`prepare` aligns action labels to the prepared structural rows (CPU, pyarrow).
`fit` loads every prepared row into memory, warm-starts from the selected
Notebook 10 checkpoint, fits the action equations with the old posterior held
fixed, then maximizes the full penalized observed-data objective with
full-batch L-BFGS (strong-Wolfe line search, so every accepted step lowers the
objective), and exports EU labels in the Notebook 10 format.

Preconditioning: each user-category utility and each mega-session threshold is
optimized on a rescaled coordinate, mu_working = mu_free * mu_scale with
mu_scale = sqrt(N / max(rows in the cell, 20)) (thresholds likewise). This is a
change of variables only; the objective and its optimum are unchanged. Without
it the gradient for a cell with ~300 of 23.4M rows is ~10^4 times smaller than
for a measurement intercept, and L-BFGS barely moves the utilities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

ALL_ACTIONS = ["is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter", "is_hate"]
DEFAULT_ACTIONS = ["is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter"]

KNOWN_CATEGORY_COUNT = 38
MU_ANCHOR_LAMBDA = 0.05            # Notebook 10
MU_ANCHOR_RELIABILITY_FLOOR = 0.05  # Notebook 10
MEASUREMENT_RIDGE_LAMBDA = 1e-5    # Notebook 10
ACTION_RIDGE_LAMBDA = 1e-5         # same strength for the new action slopes
PRECONDITION_MIN_ROWS = 20.0       # floor on rows per cell when rescaling coordinates
TAU_ABS_BOUND = 5.0
MIN_UTILITY_SIGMA = 1e-4
MIN_MEASUREMENT_VARIANCE = 1e-4
MIN_LOG_VARIANCE = -8.0
MAX_LOG_VARIANCE = 6.0
PARQUET_COMPRESSION = "snappy"

PREP_DIRNAME = "kuairand_structural_eu_estimation_v1"
EM_DIRNAME = "kuairand_structural_eu_em_canonical_v3"
STATIC_FILENAME = "kuairand_pretraining_static_features.parquet"
ACTION_LABEL_DIRNAME = "kuairand_structural_eu_actions_labels_v1"
DEFAULT_RUN_NAME = "kuairand_structural_eu_actions_v1"

ROW_KEY = ["user_id", "video_id", "time_ms"]
EXPORT_ID_COLUMNS = [
    "static_row_index", "source_file", "source_row_index", "user_id", "video_id",
    "time_ms", "session_role_code", "base_session_ordinal", "meta_session_index",
    "dense_category_index", "log_watch_ratio",
]


def locate_project_root(start: Path | None = None) -> Path:
    """Return the project root (the folder holding processed_data_KuaiRand/), searching from `start` or the working
    directory upward, then from this file's location.
    """
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "python_code_KuaiRand_full").is_dir() and (candidate / "processed_data_KuaiRand").is_dir():
            return candidate
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "processed_data_KuaiRand").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dict as indented JSON through a temporary file (non-JSON numbers are written as floats)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=float) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------
# Stage 1: align action labels to the prepared structural rows
# ----------------------------------------------------------------------------

def prepare_action_labels(processed: Path, overwrite: bool = False) -> dict[str, Any]:
    """Write one action-label part per prepared part, row-aligned.

    Joins on (user_id, video_id, time_ms) with the pre-period static table.
    Stores every action in ALL_ACTIONS and its validity mask, so the choice of
    actions in `fit` never requires re-preparation.
    """
    prep_root = processed / PREP_DIRNAME
    manifest = read_json(prep_root / "preparation_manifest.json")
    part_names = manifest["part_names"]
    out_root = processed / ACTION_LABEL_DIRNAME
    done_path = out_root / "action_label_manifest.json"
    if done_path.exists() and not overwrite:
        done = read_json(done_path)
        if done.get("preparation_fingerprint") == manifest["preparation_fingerprint"]:
            print("Action labels already prepared:", out_root, flush=True)
            return done
    (out_root / "parts").mkdir(parents=True, exist_ok=True)  # parts are overwritten in place
    import tempfile
    tmp_root = Path(tempfile.mkdtemp(prefix="kuairand_action_buckets_"))  # outside the project folder

    # 1. Bucket the static table by prepared part (parts are user-partitioned).
    part_of_user: dict[int, int] = {}
    for i, name in enumerate(part_names):
        users = pq.read_table(prep_root / "prepared_interactions" / name, columns=["user_id"])["user_id"].to_numpy()
        for u in np.unique(users):
            part_of_user[int(u)] = i
    max_user = max(part_of_user) + 1
    user_map = np.full(max_user, -1, np.int32)
    for u, i in part_of_user.items():
        user_map[u] = i
    columns = ROW_KEY + ALL_ACTIONS + [f"mask_{a}" for a in ALL_ACTIONS]
    static = pq.ParquetFile(processed / STATIC_FILENAME)
    writers: dict[int, pq.ParquetWriter] = {}
    t0 = time.time()
    for g in range(static.num_row_groups):
        table = static.read_row_group(g, columns=columns)
        users = table["user_id"].to_numpy()
        bucket = np.where(users < max_user, user_map[np.minimum(users, max_user - 1)], -1)
        keep = bucket >= 0
        if not keep.any():
            continue
        table = table.filter(pa.array(keep))
        bucket = bucket[keep]
        for i in np.unique(bucket):
            piece = table.filter(pa.array(bucket == i))
            if i not in writers:
                writers[i] = pq.ParquetWriter(tmp_root / f"b{i:05d}.parquet", piece.schema)
            writers[i].write_table(piece)
    for writer in writers.values():
        writer.close()
    print(f"Bucketed static labels in {time.time() - t0:.1f}s", flush=True)

    # 2. Join each prepared part to its bucket, preserving prepared row order.
    summary = {"parts": [], "duplicate_key_rows": 0}
    for i, name in enumerate(part_names):
        keys = pq.read_table(prep_root / "prepared_interactions" / name, columns=ROW_KEY).to_pandas()
        labels = pq.read_table(tmp_root / f"b{i:05d}.parquet").to_pandas()
        duplicates = int(labels.duplicated(ROW_KEY).sum())
        labels = labels.drop_duplicates(ROW_KEY)
        merged = keys.merge(labels, on=ROW_KEY, how="left", validate="one_to_one")
        missing = int(merged[ALL_ACTIONS[0]].isna().sum())
        if missing:
            raise AssertionError(f"{name}: {missing} prepared rows have no action labels")
        out = pd.DataFrame({
            **{f"a_{a}": merged[a].astype(np.int8).to_numpy() for a in ALL_ACTIONS},
            **{f"m_{a}": merged[f"mask_{a}"].astype(np.int8).to_numpy() for a in ALL_ACTIONS},
        })
        out.to_parquet(out_root / "parts" / name, index=False, compression=PARQUET_COMPRESSION)
        rates = {a: float(out[f"a_{a}"][out[f"m_{a}"] == 1].mean()) for a in ALL_ACTIONS}
        summary["parts"].append({"name": name, "rows": len(out), "duplicate_key_rows": duplicates, "action_rates": rates})
        summary["duplicate_key_rows"] += duplicates
    shutil.rmtree(tmp_root)
    summary.update({
        "status": "complete",
        "preparation_fingerprint": manifest["preparation_fingerprint"],
        "join_key": ROW_KEY,
        "actions_stored": ALL_ACTIONS,
        "rows": int(sum(p["rows"] for p in summary["parts"])),
    })
    write_json(done_path, summary)
    print(f"Action labels written: {summary['rows']:,} rows -> {out_root}", flush=True)
    return summary


# ----------------------------------------------------------------------------
# Data loading (numpy, then torch)
# ----------------------------------------------------------------------------

def standardize_numeric(frame: pd.DataFrame, columns: list[str], spec: dict[str, Any]) -> np.ndarray:
    """Standardize the given numeric columns with the frozen measurement-feature spec (binary columns stay as they are).
    """
    output = np.empty((len(frame), len(columns)), dtype=np.float32)
    for j, column in enumerate(columns):
        values = frame[column].to_numpy(np.float32)
        stats = spec["numeric_statistics"][column]
        output[:, j] = values if stats["is_binary"] else (values - float(stats["mean"])) / float(stats["std"])
    return output


def encode_level2_category(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Map level-2 category codes to their positions in the fitted vocabulary; unknown codes raise AssertionError."""
    contract = spec["level2_category_vocabulary"]
    fitted = np.asarray(contract["level2_codes"], dtype=np.int64)
    cat2 = frame["i_cat_level2_id"].to_numpy(np.int64)
    positions = np.searchsorted(fitted, cat2)
    if np.any(positions >= len(fitted)) or np.any(fitted[positions] != cat2):
        raise AssertionError("Level-2 code outside the fitted structural vocabulary")
    return positions.astype(np.int32)


def load_rows(
    processed: Path,
    spec: dict[str, Any],
    actions: list[str],
    part_names: list[str],
    max_parts: int | None = None,
    max_rows_per_part: int | None = None,
) -> dict[str, np.ndarray]:
    """Load the structural-estimation rows and their action labels for the given parts into model-ready arrays.

    Returns:
        A dict of arrays: user, category, meta-session, tab, activity and upload indices, log watch ratio `y`,
        standardized mean and variance covariates, and one 0/1 column per action.
    """
    prep_root = processed / PREP_DIRNAME
    label_root = processed / ACTION_LABEL_DIRNAME / "parts"
    mean_cols = list(spec["mean_numeric_active"])
    var_cols = list(spec["variance_numeric_active"])
    needed = sorted(set(
        ["user_index", "category_index", "meta_session_index", "log_watch_ratio", "ctx_tab",
         "u_user_active_degree", "i_upload_type", "i_cat_level2_id"] + mean_cols + var_cols
    ))
    pieces: list[dict[str, np.ndarray]] = []
    names = part_names[:max_parts] if max_parts else part_names
    for name in names:
        frame = pq.read_table(prep_root / "prepared_interactions" / name, columns=needed).to_pandas()
        labels = pq.read_table(label_root / name).to_pandas()
        if len(labels) != len(frame):
            raise AssertionError(f"{name}: action labels are not row-aligned")
        if max_rows_per_part:
            frame = frame.iloc[:max_rows_per_part].reset_index(drop=True)
            labels = labels.iloc[:max_rows_per_part].reset_index(drop=True)
        pieces.append({
            "user": frame["user_index"].to_numpy(np.int32),
            "category": frame["category_index"].to_numpy(np.int32),
            "meta": frame["meta_session_index"].to_numpy(np.int32),
            "y": frame["log_watch_ratio"].to_numpy(np.float32),
            "x_mean": standardize_numeric(frame, mean_cols, spec),
            "x_var": standardize_numeric(frame, var_cols, spec),
            "tab": frame["ctx_tab"].to_numpy(np.int32),
            "active": frame["u_user_active_degree"].to_numpy(np.int32),
            "upload": frame["i_upload_type"].to_numpy(np.int32),
            "level2_category": encode_level2_category(frame, spec),
            "action": np.stack([labels[f"a_{a}"].to_numpy(np.float32) for a in actions], axis=1)
            if actions else np.zeros((len(frame), 0), np.float32),
            "action_mask": np.stack([labels[f"m_{a}"].to_numpy(np.float32) for a in actions], axis=1)
            if actions else np.zeros((len(frame), 0), np.float32),
        })
        print(f"  loaded {name}: {len(frame):,} rows", flush=True)
    return {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def build_model_class():
    """Return the StructuralEUWithActions torch module class (built inside a function so torch is imported lazily)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def reference_effect(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Look up effects for `index` in a table whose first level is the reference (effect 0); returns rows x states.
        """
        return F.pad(table, (1, 0))[:, index].T

    class StructuralEUWithActions(nn.Module):
        """Notebook 10 working-coordinate model plus action equations."""

        MEASUREMENT_NAMES = [
            "mean_category", "mean_level2_deviation", "mean_beta", "logvar_level2_category",
            "logvar_beta", "mean_tab", "mean_active", "mean_upload", "logvar_tab", "logvar_active",
        ]

        def __init__(self, fixed: dict[str, np.ndarray], spec: dict[str, Any], meta_user_index: np.ndarray, n_actions: int):
            """Set up fixed inputs (anchors, utility scales, normalization weights) and the free parameters.

            Free parameters: utility means mu (user x category), thresholds tau (meta-session), the watch-ratio measurement
            model given the state, and the action equations.
            """
            super().__init__()
            n_meta = len(meta_user_index)
            anchor = torch.as_tensor(fixed["mu_score_anchor"], dtype=torch.float32)
            sigma = torch.as_tensor(fixed["relative_sigma_score_calibration"], dtype=torch.float32)
            self.register_buffer("anchor", anchor)
            self.register_buffer("base_sigma", sigma.clamp_min(MIN_UTILITY_SIGMA))
            self.register_buffer("omega", torch.as_tensor(fixed["normalization_weight"], dtype=torch.float32))
            self.register_buffer(
                "anchor_reliability",
                torch.as_tensor(fixed["shrinkage_weight"], dtype=torch.float32).clamp_min(MU_ANCHOR_RELIABILITY_FLOOR),
            )
            self.register_buffer("meta_user_index", torch.as_tensor(meta_user_index, dtype=torch.long))
            self.register_buffer(
                "meta_session_positive_counts",
                torch.as_tensor(fixed["structural_positive_rows_by_meta_session"], dtype=torch.float32),
            )
            # Optimized coordinates; working values = free * scale (see module docstring).
            self.register_buffer("mu_scale", torch.ones_like(anchor))
            self.register_buffer("tau_scale", torch.ones(n_meta))
            self.mu_free = nn.Parameter(anchor.clone())
            self.tau_free = nn.Parameter(torch.zeros(n_meta))
            d_mean = len(spec["mean_numeric_active"])
            d_var = len(spec["variance_numeric_active"])
            maxima = spec["categorical_max_index"]
            self.mean_category = nn.Parameter(torch.zeros(2, KNOWN_CATEGORY_COUNT))
            self.mean_level2_deviation = nn.Parameter(torch.zeros(2, int(spec["mean_level2_category"]["deviation_levels"])))
            self.mean_beta = nn.Parameter(torch.zeros(2, d_mean))
            self.logvar_level2_category = nn.Parameter(torch.zeros(2, int(spec["variance_level2_category"]["total_levels"])))
            self.logvar_beta = nn.Parameter(torch.zeros(2, d_var))
            self.mean_tab = nn.Parameter(torch.zeros(2, maxima["ctx_tab"]))
            self.mean_active = nn.Parameter(torch.zeros(2, maxima["u_user_active_degree"]))
            self.mean_upload = nn.Parameter(torch.zeros(2, maxima["i_upload_type"]))
            self.logvar_tab = nn.Parameter(torch.zeros(2, maxima["ctx_tab"]))
            self.logvar_active = nn.Parameter(torch.zeros(2, maxima["u_user_active_degree"]))
            # New action equations.
            self.n_actions = n_actions
            self.action_intercept = nn.Parameter(torch.zeros(2, n_actions))   # c_zs
            self.action_watch = nn.Parameter(torch.zeros(n_actions))         # r_s
            self.action_beta = nn.Parameter(torch.zeros(n_actions, d_mean))  # psi_s
            self.action_tab = nn.Parameter(torch.zeros(n_actions, maxima["ctx_tab"]))
            self.register_buffer("y_center", torch.tensor(0.0))
            self.register_buffer("y_scale", torch.tensor(1.0))

        @property
        def mu_working(self) -> torch.Tensor:
            """Utility means mu in working coordinates (free parameter times its scale)."""
            return self.mu_free * self.mu_scale

        @property
        def tau_working(self) -> torch.Tensor:
            """Selectivity thresholds tau in working coordinates (free parameter times its scale)."""
            return self.tau_free * self.tau_scale

        def set_working(self, mu_working: torch.Tensor, tau_working: torch.Tensor) -> None:
            """Set mu and tau from working-coordinate values."""
            with torch.no_grad():
                self.mu_free.copy_(mu_working / self.mu_scale)
                self.tau_free.copy_(tau_working / self.tau_scale)

        def set_scales(self, mu_scale: torch.Tensor, tau_scale: torch.Tensor) -> None:
            """Change the optimization coordinates while keeping working values fixed."""
            mu, tau = self.mu_working.detach().clone(), self.tau_working.detach().clone()
            with torch.no_grad():
                self.mu_scale.copy_(mu_scale)
                self.tau_scale.copy_(tau_scale)
            self.set_working(mu, tau)

        def action_parameters(self) -> list[nn.Parameter]:
            """Return the action-equation parameters (intercepts, watch-ratio slopes, covariate slopes, tab effects)."""
            return [self.action_intercept, self.action_watch, self.action_beta, self.action_tab]

        def normalized_parameters(self):
            """Return mu, sigma and tau in the normalized scale (each user's weighted utility mean 0 and second moment 1).

            Returns:
                (mu, sigma, tau, center, scale), where center and scale are each user's normalization constants.
            """
            center = (self.omega * self.mu_working).sum(dim=1, keepdim=True)
            centered = self.mu_working - center
            scale = (self.omega * (self.base_sigma.square() + centered.square())).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
            mu = centered / scale
            sigma = self.base_sigma / scale
            tau = (self.tau_working - center.squeeze(1)[self.meta_user_index]) / scale.squeeze(1)[self.meta_user_index]
            return mu, sigma, tau, center.squeeze(1), scale.squeeze(1)

        def project_normalized_thresholds(self) -> float:
            """Clip normalized thresholds to [-TAU_ABS_BOUND, TAU_ABS_BOUND] in place; return the largest excess removed.
            """
            with torch.no_grad():
                _, _, tau, center, scale = self.normalized_parameters()
                excess = float((tau.abs() - TAU_ABS_BOUND).clamp_min(0).max().cpu())
                clipped = tau.clamp(-TAU_ABS_BOUND, TAU_ABS_BOUND)
                self.tau_free.copy_((center[self.meta_user_index] + clipped * scale[self.meta_user_index]) / self.tau_scale)
            return excess

        def measurement_moments(self, b):
            """Return the mean and variance of the log watch ratio in each latent state (rows x 2) for a batch."""
            mean = self.mean_category[:, b["category"]].T + reference_effect(self.mean_level2_deviation, b["level2_category"])
            mean = mean + b["x_mean"] @ self.mean_beta.T
            mean = mean + reference_effect(self.mean_tab, b["tab"]) + reference_effect(self.mean_active, b["active"])
            mean = mean + reference_effect(self.mean_upload, b["upload"])
            raw_logvar = self.logvar_level2_category[:, b["level2_category"]].T + b["x_var"] @ self.logvar_beta.T
            raw_logvar = raw_logvar + reference_effect(self.logvar_tab, b["tab"]) + reference_effect(self.logvar_active, b["active"])
            variance = raw_logvar.clamp(MIN_LOG_VARIANCE, MAX_LOG_VARIANCE).exp() + MIN_MEASUREMENT_VARIANCE
            return mean, variance

        def action_loglik(self, b) -> torch.Tensor:
            """Per-state log P(observed actions | z, y, x); shape (rows, 2)."""
            if self.n_actions == 0:
                return torch.zeros(len(b["y"]), 2, device=b["y"].device)
            ystd = (b["y"] - self.y_center) / self.y_scale
            common = ystd[:, None] * self.action_watch[None, :] + b["x_mean"] @ self.action_beta.T
            common = common + F.pad(self.action_tab, (1, 0))[:, b["tab"]].T
            out = []
            for z in (0, 1):
                eta = common + self.action_intercept[z][None, :]
                ll = b["action"] * torch.special.log_ndtr(eta) + (1 - b["action"]) * torch.special.log_ndtr(-eta)
                out.append((ll * b["action_mask"]).sum(dim=1))
            return torch.stack(out, dim=1)

        def row_terms(self, b, use_actions: bool = True) -> dict[str, torch.Tensor]:
            """Compute each row's state probabilities, measurement and action log-densities and log-likelihood.

            The state is high when the utility U ~ N(mu, sigma) exceeds the threshold tau. With `use_actions` False only the
            watch ratio enters (the watch-only model).
            """
            mu = self.mu_working[b["user"], b["category"]]
            sigma = self.base_sigma[b["user"], b["category"]].clamp_min(MIN_UTILITY_SIGMA)
            tau = self.tau_working[b["meta"]]
            a = (mu - tau) / sigma
            log_pi = torch.stack([torch.special.log_ndtr(-a), torch.special.log_ndtr(a)], dim=1)
            mean, variance = self.measurement_moments(b)
            log_density = -0.5 * (math.log(2 * math.pi) + variance.log() + (b["y"][:, None] - mean).square() / variance)
            log_joint = log_pi + log_density
            if use_actions:
                log_joint = log_joint + self.action_loglik(b)
            return {
                "log_joint": log_joint,
                "log_likelihood": torch.logsumexp(log_joint, dim=1),
                "measurement_mean": mean,
            }

        def penalties(self):
            """Return the three penalty terms: the mu anchor penalty, the measurement ridge and the action ridge."""
            mu, _, _, _, _ = self.normalized_parameters()
            anchor = 0.5 * MU_ANCHOR_LAMBDA * (self.anchor_reliability * (mu - self.anchor).square()).sum() / self.anchor_reliability.sum()
            ridge_tensors = [self.mean_level2_deviation, self.mean_beta, self.logvar_beta, self.mean_tab,
                             self.mean_active, self.mean_upload, self.logvar_tab, self.logvar_active]
            ridge = 0.5 * MEASUREMENT_RIDGE_LAMBDA * sum(t.square().sum() for t in ridge_tensors)
            action_ridge = 0.5 * ACTION_RIDGE_LAMBDA * (
                self.action_watch.square().sum() + self.action_beta.square().sum() + self.action_tab.square().sum()
            )
            return anchor, ridge, action_ridge

    return StructuralEUWithActions


# ----------------------------------------------------------------------------
# Objective evaluation over all rows (chunked)
# ----------------------------------------------------------------------------

class RowData:
    """All rows held on one device; chunks are views, indices cast per chunk."""

    INDEX_KEYS = ("user", "category", "meta", "tab", "active", "upload", "level2_category")

    def __init__(self, arrays: dict[str, np.ndarray], device, chunk_rows: int):
        """Move the row arrays to `device` as tensors and remember the chunk size."""
        import torch
        self.n = len(arrays["y"])
        self.chunk_rows = chunk_rows
        self.tensors = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}

    def chunks(self):
        """Yield (start, stop, batch) for consecutive chunks of rows, with index columns cast to int64."""
        for start in range(0, self.n, self.chunk_rows):
            stop = min(start + self.chunk_rows, self.n)
            b = {k: v[start:stop] for k, v in self.tensors.items()}
            for k in self.INDEX_KEYS:
                b[k] = b[k].long()
            yield start, stop, b


def observed_objective(model, data: RowData, use_actions: bool = True, backward: bool = False) -> dict[str, float]:
    """Evaluate (and optionally backpropagate) the mean observed-data log-likelihood and penalized objective.

    Returns:
        A dict with the mean log-likelihood, the penalties and the penalized objective.
    """
    import torch
    total_ll = 0.0
    gap_sum = 0.0
    for _, _, b in data.chunks():
        with torch.set_grad_enabled(backward):
            terms = model.row_terms(b, use_actions=use_actions)
            ll = terms["log_likelihood"].sum()
            if backward:
                (-ll / data.n).backward()
        total_ll += float(terms["log_likelihood"].detach().double().sum().cpu())
        gap_sum += float((terms["measurement_mean"][:, 1] - terms["measurement_mean"][:, 0]).detach().double().sum().cpu())
    with torch.set_grad_enabled(backward):
        anchor, ridge, action_ridge = model.penalties()
        penalty = anchor + ridge + (action_ridge if use_actions else 0.0 * action_ridge)
        if backward:
            penalty.backward()
    mean_nll = -total_ll / data.n
    return {
        "rows": data.n,
        "full_log_likelihood": total_ll,
        "mean_negative_log_likelihood": mean_nll,
        "anchor_penalty": float(anchor.detach().cpu()),
        "measurement_ridge": float(ridge.detach().cpu()),
        "action_ridge": float(action_ridge.detach().cpu()) if use_actions else 0.0,
        "penalized_objective": mean_nll + float(penalty.detach().cpu()),
        "mean_state1_minus_state0_measurement_mean": gap_sum / data.n,
    }


def posterior_gamma(model, data: RowData, use_actions: bool) -> np.ndarray:
    """Return each row's posterior probability of the high state, with or without the action equations."""
    import torch
    out = np.empty(data.n, dtype=np.float32)
    with torch.no_grad():
        for start, stop, b in data.chunks():
            lj = model.row_terms(b, use_actions=use_actions)["log_joint"]
            out[start:stop] = torch.softmax(lj, dim=1)[:, 1].float().cpu().numpy()
    return out


def fit_action_block(model, data: RowData, gamma: np.ndarray, max_iter: int, log) -> dict[str, float]:
    """Maximize the expected complete-data action log likelihood with gamma fixed.

    This objective is concave in the action parameters, so it gives a stable
    starting point before the joint fit.
    """
    import torch
    g = torch.as_tensor(gamma, device=data.tensors["y"].device)
    params = model.action_parameters()
    frozen = [p for p in model.parameters() if all(p is not q for q in params)]
    for p in frozen:
        p.requires_grad_(False)
    optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=20,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        """L-BFGS closure for the action block: expected complete-data action log-likelihood (posterior weights fixed) plus ridge.
        """
        optimizer.zero_grad()
        total = 0.0
        for start, stop, b in data.chunks():
            ll = model.action_loglik(b)
            w = g[start:stop]
            q = (w * ll[:, 1] + (1 - w) * ll[:, 0]).sum()
            (-q / data.n).backward()
            total += float(q.detach().double().cpu())
        _, _, action_ridge = model.penalties()
        action_ridge.backward()
        value = -total / data.n + float(action_ridge.detach().cpu())
        return torch.tensor(value, dtype=torch.float64)

    before = float(closure())
    optimizer.step(closure)
    after = float(closure())
    for p in frozen:
        p.requires_grad_(True)
    log(f"Action block (gamma fixed): expected action NLL {before:.6f} -> {after:.6f}")
    return {"action_block_objective_before": before, "action_block_objective_after": after}


def fit_joint(model, data: RowData, outer_steps: int, inner_iter: int, rel_tol: float, patience: int,
              log, checkpoint_fn, max_minutes: float = float("inf")) -> list[dict[str, float]]:
    """Full-batch L-BFGS on the penalized observed-data objective."""
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=inner_iter, history_size=30,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-13)

    def closure():
        """L-BFGS closure for the joint fit: recompute the penalized objective and its gradient over all rows."""
        optimizer.zero_grad()
        metrics = observed_objective(model, data, use_actions=True, backward=True)
        return torch.tensor(metrics["penalized_objective"], dtype=torch.float64)

    history = []
    best = observed_objective(model, data, use_actions=True)
    history.append({"outer_step": 0, **best, "seconds": 0.0})
    log(f"Joint start: penalized objective {best['penalized_objective']:.8f}")
    stale = 0
    t0 = time.time()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_obj = best["penalized_objective"]
    for step in range(1, outer_steps + 1):
        optimizer.step(closure)
        metrics = observed_objective(model, data, use_actions=True)
        improvement = history[-1]["penalized_objective"] - metrics["penalized_objective"]
        if improvement < -1e-7 * max(1.0, abs(history[-1]["penalized_objective"])):
            # Should not happen with a strong-Wolfe line search; keep the best point and stop instead of crashing.
            model.load_state_dict(best_state)
            log(f"  step {step}: objective rose by {-improvement:.3e}; restored the previous best point and stopped")
            history[-1]["stop_reason"] = "objective_increase_restored_best"
            break
        # Same threshold support as Notebook 10: project normalized thresholds onto [-5, 5].
        excess = model.project_normalized_thresholds()
        if excess > 0:
            optimizer.state.clear()  # parameters jumped; restart the L-BFGS memory
        if excess > 0:
            metrics = observed_objective(model, data, use_actions=True)
            log(f"  step {step}: projected thresholds back to |tau| <= {TAU_ABS_BOUND:g} (max excess {excess:.3f}); "
                f"objective after projection {metrics['penalized_objective']:.8f}")
        relative = (history[-1]["penalized_objective"] - metrics["penalized_objective"]) / max(abs(history[-1]["penalized_objective"]), 1e-12)
        history.append({"outer_step": step, **metrics, "relative_improvement": relative,
                        "threshold_projection_excess": excess, "seconds": time.time() - t0})
        if metrics["penalized_objective"] < best_obj:  # global best feasible point
            best_obj = metrics["penalized_objective"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (time.time() - t0) / 60 > max_minutes:
            log(f"Stopping: wall-time limit of {max_minutes:g} minutes reached")
            history[-1]["stop_reason"] = "wall_time_limit"
            break
        log(f"  step {step}: objective {metrics['penalized_objective']:.8f}  rel. improvement {relative:.2e}  "
            f"mean NLL {metrics['mean_negative_log_likelihood']:.6f}  ({time.time() - t0:.0f}s)")
        checkpoint_fn(step, metrics)
        if relative < -1e-3:  # a step made the feasible objective clearly worse: stop (best point restored below)
            log(f"Stopping: step {step} raised the objective by {-relative:.2e} (relative)")
            history[-1]["stop_reason"] = "objective_rose_after_projection"
            break
        stale = stale + 1 if 0 <= relative < rel_tol else 0
        if stale >= patience:
            log(f"Converged: relative improvement below {rel_tol:g} for {patience} outer steps")
            break
    model.load_state_dict(best_state)  # every exit returns the best feasible point
    log(f"Returning the best feasible point: penalized objective {best_obj:.8f}")
    return history


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------

def inverse_mills(log_pdf, log_tail):
    """Return exp(log_pdf - log_tail), the inverse Mills ratio, computed in logs and capped at exp(20)."""
    import torch
    return torch.exp((log_pdf - log_tail).clamp(max=20.0))


def export_labels(model, processed: Path, spec, actions, part_names, out_root: Path, device, chunk_rows: int,
                  max_parts=None, max_rows_per_part=None, log=print) -> dict[str, Any]:
    """Write EU labels for every row, part by part, and return summary totals.

    EU = E[U | watch ratio, actions] mixes the truncated-normal means of U above and below the threshold with the
    posterior state probabilities. The watch-only posterior is written alongside for comparison.
    """
    import torch
    prep_root = processed / PREP_DIRNAME
    label_dir = out_root / "eu_labels"
    label_dir.mkdir(parents=True, exist_ok=True)  # each part file is overwritten in place
    with torch.no_grad():
        mu_t, sigma_t, tau_t, _, _ = model.normalized_parameters()
    totals = {"rows": 0, "eu_sum": 0.0, "eu_sumsq": 0.0, "gamma_sum": 0.0, "gamma_watch_only_sum": 0.0}
    names = part_names[:max_parts] if max_parts else part_names
    for name in names:
        arrays = load_rows(processed, spec, actions, [name], max_rows_per_part=max_rows_per_part)
        data = RowData(arrays, device, chunk_rows)
        frames = []
        with torch.no_grad():
            for _, _, b in data.chunks():
                gamma = torch.softmax(model.row_terms(b, use_actions=True)["log_joint"], dim=1)[:, 1]
                gamma_w = torch.softmax(model.row_terms(b, use_actions=False)["log_joint"], dim=1)[:, 1]
                mu_b = mu_t[b["user"], b["category"]]
                sigma_b = sigma_t[b["user"], b["category"]]
                tau_b = tau_t[b["meta"]]
                a = (tau_b - mu_b) / sigma_b
                log_pdf = -0.5 * (math.log(2 * math.pi) + a.square())
                high = mu_b + sigma_b * inverse_mills(log_pdf, torch.special.log_ndtr(-a))
                low = mu_b - sigma_b * inverse_mills(log_pdf, torch.special.log_ndtr(a))
                eu = gamma * high + (1 - gamma) * low
                eu_w = gamma_w * high + (1 - gamma_w) * low
                frames.append(pd.DataFrame({
                    "posterior_high_state_probability": gamma.float().cpu().numpy(),
                    "posterior_high_state_probability_watch_only": gamma_w.float().cpu().numpy(),
                    "eu_if_low_state": low.float().cpu().numpy(),
                    "eu_if_high_state": high.float().cpu().numpy(),
                    "EU": eu.float().cpu().numpy(),
                    "EU_watch_only": eu_w.float().cpu().numpy(),
                    "mu_hat": mu_b.float().cpu().numpy(),
                    "sigma_hat": sigma_b.float().cpu().numpy(),
                    "tau_hat": tau_b.float().cpu().numpy(),
                }))
        posterior = pd.concat(frames, ignore_index=True)
        if not np.isfinite(posterior.to_numpy(np.float64)).all():
            raise FloatingPointError(f"Nonfinite EU output in {name}")
        ids = pq.read_table(prep_root / "prepared_interactions" / name, columns=EXPORT_ID_COLUMNS).to_pandas()
        if max_rows_per_part:
            ids = ids.iloc[:max_rows_per_part].reset_index(drop=True)
        saved = pd.concat([ids, posterior], axis=1)
        saved.to_parquet(label_dir / name, index=False, compression=PARQUET_COMPRESSION, row_group_size=250_000)
        totals["rows"] += len(saved)
        totals["eu_sum"] += float(saved["EU"].sum())
        totals["eu_sumsq"] += float((saved["EU"].astype(np.float64) ** 2).sum())
        totals["gamma_sum"] += float(saved["posterior_high_state_probability"].sum())
        totals["gamma_watch_only_sum"] += float(saved["posterior_high_state_probability_watch_only"].sum())
        log(f"  exported {name}")
        del data
    n = totals["rows"]
    return {
        "eu_rows": n,
        "eu_mean": totals["eu_sum"] / n,
        "eu_sd": math.sqrt(max(totals["eu_sumsq"] / n - (totals["eu_sum"] / n) ** 2, 0.0)),
        "mean_posterior_high_state_probability": totals["gamma_sum"] / n,
        "mean_posterior_high_state_probability_watch_only": totals["gamma_watch_only_sum"] / n,
    }


def export_parameters(model, fixed, meta: pd.DataFrame, actions, out_root: Path) -> None:
    """Write the fitted parameters to out_root: utility means and scales per user and category, thresholds per
    meta-session, and the measurement and action coefficients.
    """
    import torch
    with torch.no_grad():
        mu, sigma, tau, center, scale = (t.cpu().numpy() for t in model.normalized_parameters())
    user_ids = fixed["user_ids"].astype(np.int64)
    pd.DataFrame({
        "user_id": np.repeat(user_ids, KNOWN_CATEGORY_COUNT),
        "user_index": np.repeat(np.arange(len(user_ids)), KNOWN_CATEGORY_COUNT),
        "dense_category_index": np.tile(np.arange(1, KNOWN_CATEGORY_COUNT + 1), len(user_ids)),
        "category_index": np.tile(np.arange(KNOWN_CATEGORY_COUNT), len(user_ids)),
        "mu_hat": mu.ravel(), "sigma_hat": sigma.ravel(),
        "mu_working": model.mu_working.detach().cpu().numpy().ravel(),
        "mu_score_anchor": fixed["mu_score_anchor"].ravel(),
        "normalization_weight": fixed["normalization_weight"].ravel(),
        "structural_positive_rows": fixed["structural_positive_rows_by_user_category"].ravel(),
    }).to_parquet(out_root / "user_category_utility_parameters.parquet", index=False)
    meta = meta.copy()
    meta["tau_working"] = model.tau_working.detach().cpu().numpy()
    meta["tau_hat"] = tau
    meta.to_parquet(out_root / "meta_session_selectivity_parameters.parquet", index=False)
    action_params = {
        "actions": actions,
        "equation": "Phi(c_zs + r_s * ystd + x_mean' psi_s + tab_s[tab])  (probit)",
        "ystd_center": float(model.y_center), "ystd_scale": float(model.y_scale),
        "intercept_state0": dict(zip(actions, model.action_intercept[0].detach().cpu().tolist())),
        "intercept_state1": dict(zip(actions, model.action_intercept[1].detach().cpu().tolist())),
        "state1_minus_state0_log_odds": dict(zip(actions, (model.action_intercept[1] - model.action_intercept[0]).detach().cpu().tolist())),
        "watch_ratio_slope": dict(zip(actions, model.action_watch.detach().cpu().tolist())),
    }
    write_json(out_root / "action_parameters.json", action_params)
    state = {name: p.detach().cpu() for name, p in model.state_dict().items()}
    state["mu_working"] = model.mu_working.detach().cpu()
    state["tau_working"] = model.tau_working.detach().cpu()
    torch.save(state, out_root / "final_state_dict.pt")


# ----------------------------------------------------------------------------
# Main fit routine
# ----------------------------------------------------------------------------

def resolve_device(requested: str):
    """Return the first usable torch device: the requested one, or with "auto" CUDA, then MPS, then CPU."""
    import torch
    candidates = []
    if requested == "auto":
        if torch.cuda.is_available():
            candidates.append(torch.device("cuda"))
        if torch.backends.mps.is_available():
            candidates.append(torch.device("mps"))
        candidates.append(torch.device("cpu"))
    else:
        candidates = [torch.device(requested), torch.device("cpu")]
    for device in candidates:
        try:
            _ = torch.special.log_ndtr(torch.tensor([0.0, 1.0], device=device))
            return device
        except Exception:
            continue
    return torch.device("cpu")


def run_fit(args) -> dict[str, Any]:
    """Fit the model (watch-only re-optimization, action warm-up, then joint L-BFGS), export labels and parameters.

    Checks that the watch-only objective reproduces Notebook 10 and that the high state has the higher watch ratio.
    Returns a dict of fit results.
    """
    import torch
    torch.manual_seed(20261204)
    processed = Path(args.processed_root) if args.processed_root else locate_project_root() / "processed_data_KuaiRand"
    prep_root = processed / PREP_DIRNAME
    out_root = Path(args.output_root) if args.output_root else processed / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "fit_log.txt"

    def log(message: str) -> None:
        """Print a time-stamped message and append it to fit_log.txt."""
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a") as handle:
            handle.write(line + "\n")

    actions = [a for a in args.actions.split(",") if a] if args.actions else []
    unknown = set(actions) - set(ALL_ACTIONS)
    if unknown:
        raise ValueError(f"Unknown actions: {sorted(unknown)}")
    device = resolve_device(args.device)
    manifest = read_json(prep_root / "preparation_manifest.json")
    spec = read_json(prep_root / "measurement_feature_spec.json")
    fixed = dict(np.load(prep_root / "structural_fixed_inputs.npz"))
    meta = pd.read_parquet(prep_root / "meta_sessions.parquet").sort_values("meta_session_index").reset_index(drop=True)
    checkpoint_path = Path(args.init_checkpoint) if args.init_checkpoint else processed / EM_DIRNAME / "best_em_structural_model.pt"
    config = {
        "run_name": args.run_name, "actions": actions, "device": str(device),
        "max_parts": args.max_parts, "max_rows_per_part": args.max_rows_per_part,
        "chunk_rows": args.chunk_rows, "outer_steps": args.outer_steps, "inner_iter": args.inner_iter,
        "action_block_iter": args.action_block_iter, "rel_tol": args.rel_tol, "patience": args.patience,
        "mu_anchor_lambda": MU_ANCHOR_LAMBDA, "measurement_ridge_lambda": MEASUREMENT_RIDGE_LAMBDA,
        "action_ridge_lambda": ACTION_RIDGE_LAMBDA,
        "preparation_fingerprint": manifest["preparation_fingerprint"],
        "init_checkpoint": str(checkpoint_path),
        "init_checkpoint_sha256": sha256_file(checkpoint_path),
        "code_sha256": sha256_file(Path(__file__)),
        "optimizer": "action block with notebook-10 posterior fixed, then full-batch L-BFGS (strong Wolfe) on the penalized observed-data objective",
        "precondition": bool(args.precondition), "precondition_min_rows": PRECONDITION_MIN_ROWS,
        "action_link": "probit",
    }
    write_json(out_root / "fit_config.json", config)
    log(f"Device {device}; actions {actions}; output {out_root}")

    t0 = time.time()
    arrays = load_rows(processed, spec, actions, manifest["part_names"], args.max_parts, args.max_rows_per_part)
    log(f"Loaded {len(arrays['y']):,} rows in {time.time() - t0:.0f}s")
    data = RowData(arrays, device, args.chunk_rows)
    y_center, y_scale = float(arrays["y"].mean()), float(arrays["y"].std())
    n_users, n_meta = fixed["mu_score_anchor"].shape[0], len(meta)
    cell_counts = np.bincount(arrays["user"].astype(np.int64) * KNOWN_CATEGORY_COUNT + arrays["category"],
                              minlength=n_users * KNOWN_CATEGORY_COUNT).reshape(n_users, KNOWN_CATEGORY_COUNT).astype(np.float64)
    meta_counts = np.bincount(arrays["meta"], minlength=n_meta).astype(np.float64)
    del arrays

    Model = build_model_class()
    model = Model(fixed, spec, meta["user_index"].to_numpy(np.int64), len(actions)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = dict(checkpoint["state_dict"])
    mu_init, tau_init = state.pop("mu_working").to(device), state.pop("tau_working").to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"action_intercept", "action_watch", "action_beta", "action_tab", "y_center", "y_scale",
                       "mu_free", "tau_free", "mu_scale", "tau_scale"}
    if set(missing) - allowed_missing or unexpected:
        raise AssertionError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    with torch.no_grad():
        model.y_center.fill_(y_center)
        model.y_scale.fill_(y_scale)
    model.set_working(mu_init, tau_init)
    if args.precondition:
        n_rows = float(cell_counts.sum())
        mu_scale = torch.as_tensor(np.sqrt(n_rows / np.maximum(cell_counts, PRECONDITION_MIN_ROWS)), dtype=torch.float32, device=device)
        tau_scale = torch.as_tensor(np.sqrt(n_rows / np.maximum(meta_counts, PRECONDITION_MIN_ROWS)), dtype=torch.float32, device=device)
        model.set_scales(mu_scale, tau_scale)
        if (model.mu_working - mu_init).abs().max() > 1e-4 * (1 + mu_init.abs().max()):
            raise AssertionError("Preconditioning changed the working utilities")

    # Reproduce the Notebook 10 objective (no actions) before changing anything.
    baseline = observed_objective(model, data, use_actions=False)
    log(f"Notebook 10 checkpoint, watch-only objective on these rows: mean NLL {baseline['mean_negative_log_likelihood']:.10f}, "
        f"penalized {baseline['penalized_objective']:.10f}")
    full_rows = int(sum(int(p["written_rows"]) for p in manifest["parts"]))
    reproduction = None
    if data.n == full_rows:
        reference = checkpoint["evaluation"]["mean_negative_log_likelihood"]
        reproduction = abs(baseline["mean_negative_log_likelihood"] - reference)
        log(f"Reproduction check vs saved Notebook 10 mean NLL {reference:.10f}: |diff| = {reproduction:.2e}")
        if reproduction > 1e-5:
            raise AssertionError("Watch-only objective does not reproduce Notebook 10")

    results: dict[str, Any] = {"config": config, "watch_only_baseline": baseline, "reproduction_abs_diff": reproduction}
    if actions:
        gamma_old = posterior_gamma(model, data, use_actions=False)
        results["action_block"] = fit_action_block(model, data, gamma_old, args.action_block_iter, log)
        del gamma_old

    if args.outer_steps > 0:  # with no actions this re-optimizes the Notebook 10 model itself
        def save_checkpoint(step: int, metrics: dict[str, float]) -> None:
            """Save the current parameters, outer step and metrics to latest_checkpoint.pt."""
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "outer_step": step, "evaluation": metrics, "config": config}, out_root / "latest_checkpoint.pt")

        history = fit_joint(model, data, args.outer_steps, args.inner_iter, args.rel_tol, args.patience, log,
                            save_checkpoint, max_minutes=args.max_fit_minutes)
        pd.DataFrame(history).to_csv(out_root / "objective_history.csv", index=False)
        results["history_final"] = history[-1]
    excess = model.project_normalized_thresholds()
    final = observed_objective(model, data, use_actions=True)
    results["final"] = final
    results["threshold_projection_max_excess"] = excess
    if final["mean_state1_minus_state0_measurement_mean"] <= 0:
        raise AssertionError("State orientation flipped: average high-minus-low watch mean is not positive")
    log(f"Final penalized objective {final['penalized_objective']:.8f}; mean state gap "
        f"{final['mean_state1_minus_state0_measurement_mean']:.4f}; threshold projection excess {excess:.2e}")
    del data
    if device.type == "cuda":
        torch.cuda.empty_cache()

    export_parameters(model, fixed, meta, actions, out_root)
    results["export"] = export_labels(model, processed, spec, actions, manifest["part_names"], out_root, device,
                                      args.chunk_rows, args.max_parts, args.max_rows_per_part, log)
    results["seconds"] = time.time() - t0
    results["status"] = "complete"
    write_json(out_root / "run_summary.json", results)
    log(f"Done in {results['seconds'] / 60:.1f} min -> {out_root}")
    return results


def main() -> None:
    """Command-line entry point: `prepare` builds the action labels, `fit` runs the estimation, `smoke` a small test fit.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "fit", "smoke"])
    parser.add_argument("--processed-root", default=None, help="processed_data_KuaiRand directory (default: auto)")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--actions", default=",".join(DEFAULT_ACTIONS),
                        help="comma-separated subset of " + ",".join(ALL_ACTIONS) + "; empty string = watch only")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--chunk-rows", type=int, default=2_000_000)
    parser.add_argument("--outer-steps", type=int, default=60)
    parser.add_argument("--inner-iter", type=int, default=20)
    parser.add_argument("--action-block-iter", type=int, default=100)
    parser.add_argument("--rel-tol", type=float, default=1e-7)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-parts", type=int, default=None)
    parser.add_argument("--max-rows-per-part", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-fit-minutes", type=float, default=150.0,
                        help="stop the joint L-BFGS after this many minutes and export the best point")
    parser.add_argument("--no-precondition", dest="precondition", action="store_false",
                        help="optimize mu/tau on their original working coordinates")
    args = parser.parse_args()

    if args.stage == "prepare":
        processed = Path(args.processed_root) if args.processed_root else locate_project_root() / "processed_data_KuaiRand"
        prepare_action_labels(processed, overwrite=args.overwrite)
    elif args.stage == "smoke":
        args.run_name = args.run_name + "_smoke"
        args.max_parts = args.max_parts or 1
        args.max_rows_per_part = args.max_rows_per_part or 200_000
        args.outer_steps = min(args.outer_steps, 3)
        args.inner_iter = min(args.inner_iter, 10)
        args.action_block_iter = min(args.action_block_iter, 30)
        args.chunk_rows = min(args.chunk_rows, 100_000)
        run_fit(args)
    else:
        run_fit(args)


if __name__ == "__main__":
    main()

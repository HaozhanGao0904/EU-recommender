"""Structural EU with state-dependent action equations, re-estimated on the expanded user sample.

Same model and objective as kuairand_structural_eu_actions.py: Notebook 10 selection and watch-ratio
measurement, plus probit action equations P(a_s = 1 | z, y, x) = Phi(c_zs + r_s ystd + x'psi_s + tab_s),
for six actions: like, follow, comment, share, profile entry, hate.

Sample: users with >= 200 distinct request blocks and >= 500 distinct positive interactions in Apr 8-21
(22,901 users; the original 2,194 users are a subset), rebuilt by the overnight shadow pipeline
(Notebooks 02-09 with frozen preprocessing; added users use a 500-recommendation burn-in).

Frozen (so the original users' likelihood is reproduced exactly at the start):
  * the measurement feature spec of the original preparation (standardization, level-2 vocabulary);
    level-2 codes outside that vocabulary map to the unknown level (code 0);
  * ystd centering and scaling of the original actions fit.
Start values: original users' utilities and mega-session thresholds, the measurement equation and the five
original action equations come from the original actions fit. Added users start at their score anchors,
with each mega-session threshold at the median normalized threshold of the original fit. The hate
equation starts at its marginal rate.

Stages:
  prepare : write action labels aligned to the expanded prepared rows (new folder, never the original one)
  check   : CPU; rebuild the start point and evaluate the original users' rows only; must reproduce the
            original fit's mean NLL (hate masked)
  fit     : GPU; the reproduction check again on all rows, then the action block and the joint fit, export
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuairand_structural_eu_actions as base  # noqa: E402

ACTIONS = ["is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter", "is_hate"]
RUN_NAME = "kuairand_structural_eu_actions_expanded_v1"
EXPANDED_LABEL_DIRNAME = "kuairand_structural_eu_actions_labels_expanded_v1"
base.ACTION_LABEL_DIRNAME = EXPANDED_LABEL_DIRNAME  # never the original label folder
UNSEEN_LEVEL2 = {"rows": 0}
UNSEEN_CATEGORICAL: dict[str, int] = {}


def tolerant_level2(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Map level-2 category codes to positions in the frozen vocabulary; codes unseen in the original sample map to the
    unknown code 0 (and are counted in UNSEEN_LEVEL2).
    """
    fitted = np.asarray(spec["level2_category_vocabulary"]["level2_codes"], dtype=np.int64)
    if fitted[0] != 0:
        raise AssertionError("level-2 vocabulary must start with the unknown code 0")
    cat2 = frame["i_cat_level2_id"].to_numpy(np.int64)
    pos = np.searchsorted(fitted, cat2)
    ok = (pos < len(fitted)) & (fitted[np.minimum(pos, len(fitted) - 1)] == cat2)
    UNSEEN_LEVEL2["rows"] += int((~ok).sum())
    return np.where(ok, pos, 0).astype(np.int32)


base.encode_level2_category = tolerant_level2
_original_load_rows = base.load_rows


def load_rows_frozen_levels(processed, spec, actions, part_names, max_parts=None, max_rows_per_part=None):
    """base.load_rows, then map categorical levels absent from the original sample to the reference level 0.

    Used everywhere, including base.export_labels, so no index can exceed the frozen coefficient tables."""
    arr = _original_load_rows(processed, spec, actions, part_names, max_parts, max_rows_per_part)
    maxima = spec["categorical_max_index"]
    for key, col in [("tab", "ctx_tab"), ("active", "u_user_active_degree"), ("upload", "i_upload_type")]:
        if int(arr[key].min()) < 0:
            raise AssertionError(f"negative {col} index")
        unseen = arr[key] > int(maxima[col])
        UNSEEN_CATEGORICAL[col] = UNSEEN_CATEGORICAL.get(col, 0) + int(unseen.sum())
        arr[key] = np.where(unseen, 0, arr[key]).astype(arr[key].dtype)
    return arr


base.load_rows = load_rows_frozen_levels


def fast_model_class():
    """The base model with every table lookup done by F.embedding.

    Forward values are identical to the base class (same gathers). Only the backward changes: advanced indexing
    accumulates gradients with atomic adds into a few table cells (slow on GPU when a table has only 6-174 levels
    and millions of rows hit it); F.embedding's backward sorts the indices and reduces segment by segment."""
    import torch
    import torch.nn.functional as F
    Base = base.build_model_class()

    def lookup(table, index):          # table (2, K) -> (n, 2), same as table[:, index].T
        """Return table[:, index].T (rows x states) via an embedding lookup, which has a faster backward pass on GPU."""
        return F.embedding(index, table.T)

    def reference(table, index):       # same as F.pad(table, (1, 0))[:, index].T
        """Return the effects of `index` in a table whose level 0 is the reference (effect 0), via an embedding lookup.
        """
        return F.embedding(index, F.pad(table, (1, 0)).T)

    class FastStructuralEUWithActions(Base):
        """The state-dependent action model of kuairand_structural_eu_actions.py with GPU-friendly lookups (same values).
        """

        def measurement_moments(self, b):
            """Return the mean and variance of the log watch ratio in each latent state (rows x 2) for a batch."""
            mean = lookup(self.mean_category, b["category"]) + reference(self.mean_level2_deviation, b["level2_category"])
            mean = mean + b["x_mean"] @ self.mean_beta.T
            mean = mean + reference(self.mean_tab, b["tab"]) + reference(self.mean_active, b["active"])
            mean = mean + reference(self.mean_upload, b["upload"])
            raw_logvar = lookup(self.logvar_level2_category, b["level2_category"]) + b["x_var"] @ self.logvar_beta.T
            raw_logvar = raw_logvar + reference(self.logvar_tab, b["tab"]) + reference(self.logvar_active, b["active"])
            variance = raw_logvar.clamp(base.MIN_LOG_VARIANCE, base.MAX_LOG_VARIANCE).exp() + base.MIN_MEASUREMENT_VARIANCE
            return mean, variance

        def action_loglik(self, b):
            """Return each row's log-likelihood of its observed actions given each state (rows x 2); zeros without actions.

            P(a_s = 1 | z, y, x) = Phi(c_zs + r_s * standardized y + x' psi_s + tab_s); unobserved actions are masked out.
            """
            if self.n_actions == 0:
                return torch.zeros(len(b["y"]), 2, device=b["y"].device)
            ystd = (b["y"] - self.y_center) / self.y_scale
            common = ystd[:, None] * self.action_watch[None, :] + b["x_mean"] @ self.action_beta.T
            common = common + reference(self.action_tab, b["tab"])
            out = []
            for z in (0, 1):
                eta = common + self.action_intercept[z][None, :]
                ll = b["action"] * torch.special.log_ndtr(eta) + (1 - b["action"]) * torch.special.log_ndtr(-eta)
                out.append((ll * b["action_mask"]).sum(dim=1))
            return torch.stack(out, dim=1)

        def row_terms(self, b, use_actions: bool = True):
            """Return each row's log joint density of (state, watch ratio, actions), its log-likelihood and measurement means.
            """
            mu = self.mu_working[b["user"], b["category"]]       # large tables: indexing is already fast
            sigma = self.base_sigma[b["user"], b["category"]].clamp_min(base.MIN_UTILITY_SIGMA)
            tau = self.tau_working[b["meta"]]
            a = (mu - tau) / sigma
            log_pi = torch.stack([torch.special.log_ndtr(-a), torch.special.log_ndtr(a)], dim=1)
            mean, variance = self.measurement_moments(b)
            log_density = -0.5 * (math.log(2 * math.pi) + variance.log() + (b["y"][:, None] - mean).square() / variance)
            log_joint = log_pi + log_density
            if use_actions:
                log_joint = log_joint + self.action_loglik(b)
            return {"log_joint": log_joint, "log_likelihood": torch.logsumexp(log_joint, dim=1), "measurement_mean": mean}

    return FastStructuralEUWithActions


def gradient_agreement(model_fast, data, n_chunks: int = 2) -> dict[str, float]:
    """Max relative gradient difference between the fast and the base lookups on the first chunks."""
    import torch
    slow = base.build_model_class()
    grads = {}
    for name, cls in [("fast", None), ("base", slow)]:
        m = model_fast
        if cls is not None:
            m = cls.__new__(cls)
            m.__dict__ = model_fast.__dict__  # same parameters and buffers, base methods
        m.zero_grad(set_to_none=True)
        for i, (_, _, b) in enumerate(data.chunks()):
            if i >= n_chunks:
                break
            (-m.row_terms(b, use_actions=True)["log_likelihood"].sum()).backward()
        grads[name] = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
    model_fast.zero_grad(set_to_none=True)
    out = {}
    for k, g in grads["base"].items():
        out[k] = float((grads["fast"][k] - g).abs().max() / g.abs().max().clamp_min(1e-30))
    return out


def load_to_device(processed: Path, spec, part_names, device, chunk_rows, max_parts=None, max_rows_per_part=None,
                   keep_user_flags: np.ndarray | None = None):
    """Load prepared rows part by part straight into device tensors (low host memory)."""
    import torch
    names = part_names[:max_parts] if max_parts else part_names
    lists: dict[str, list] = {}
    for name in names:
        arr = base.load_rows(processed, spec, ACTIONS, [name], None, max_rows_per_part)
        if keep_user_flags is not None:
            keep = keep_user_flags[arr["user"]]
            arr = {k: v[keep] for k, v in arr.items()}
        for k, v in arr.items():
            lists.setdefault(k, []).append(torch.as_tensor(v).to(device))
        del arr
    data = base.RowData.__new__(base.RowData)
    data.tensors = {}
    for k in list(lists):
        data.tensors[k] = torch.cat(lists.pop(k))
    data.n = int(len(data.tensors["y"]))
    data.chunk_rows = chunk_rows
    return data


def read_inputs(processed: Path, old_processed: Path, init_dir: Path) -> dict[str, Any]:
    """Read the expanded-sample preparation (manifest, fixed inputs, meta-sessions), the frozen feature spec and the
    original fit, and check that the original users' rows are unchanged in the expanded sample.
    """
    prep_root, old_prep = processed / base.PREP_DIRNAME, old_processed / base.PREP_DIRNAME
    out = {
        "manifest": base.read_json(prep_root / "preparation_manifest.json"),
        "spec": base.read_json(old_prep / "measurement_feature_spec.json"),  # frozen
        "fixed": dict(np.load(prep_root / "structural_fixed_inputs.npz")),
        "meta": pd.read_parquet(prep_root / "meta_sessions.parquet").sort_values("meta_session_index").reset_index(drop=True),
        "old_fixed": dict(np.load(old_prep / "structural_fixed_inputs.npz")),
        "old_meta": pd.read_parquet(old_prep / "meta_sessions.parquet").sort_values("meta_session_index").reset_index(drop=True),
        "init_summary": base.read_json(init_dir / "run_summary.json"),
    }
    for key in ["meta", "old_meta"]:
        if not np.array_equal(out[key]["meta_session_index"].to_numpy(), np.arange(len(out[key]))):
            raise AssertionError(f"{key}: meta_session_index is not 0..n-1")
    new_uid = out["fixed"]["user_ids"].astype(np.int64)
    old_uid = out["old_fixed"]["user_ids"].astype(np.int64)
    if np.any(np.diff(new_uid) <= 0):
        raise AssertionError("expanded user_ids are not sorted and unique")
    pos = np.searchsorted(new_uid, old_uid)
    if not (pos < len(new_uid)).all() or not (new_uid[np.minimum(pos, len(new_uid) - 1)] == old_uid).all():
        raise AssertionError("An original user is missing from the expanded sample")
    checks = {}
    for k in ["mu_score_anchor", "relative_sigma_score_calibration", "normalization_weight", "shrinkage_weight",
              "structural_positive_rows_by_user_category"]:
        d = float(np.abs(out["fixed"][k][pos].astype(np.float64) - out["old_fixed"][k].astype(np.float64)).max())
        checks[k] = d
        if d > 1e-5:
            raise AssertionError(f"{k} of original users changed by {d}")
    key = ["user_id", "session_role_code", "first_base_session_ordinal", "last_base_session_ordinal"]
    mm = out["old_meta"][key + ["meta_session_index"]].merge(
        out["meta"][key + ["meta_session_index"]], on=key, how="left", suffixes=("_old", "_new"), validate="one_to_one")
    if mm["meta_session_index_new"].isna().any():
        raise AssertionError(f"{int(mm['meta_session_index_new'].isna().sum())} original mega-sessions are missing")
    n_old_users_meta = int(out["meta"]["user_id"].isin(old_uid).sum())
    if n_old_users_meta != len(out["old_meta"]):
        raise AssertionError(f"original users have {n_old_users_meta} mega-sessions now vs {len(out['old_meta'])} before")
    d = float(np.abs(out["fixed"]["structural_positive_rows_by_meta_session"][mm["meta_session_index_new"].to_numpy(np.int64)]
                     - out["old_fixed"]["structural_positive_rows_by_meta_session"][mm["meta_session_index_old"].to_numpy(np.int64)]).max())
    checks["structural_positive_rows_by_meta_session"] = d
    if d > 0:
        raise AssertionError("positive rows per original mega-session changed")
    out.update({"pos": pos, "meta_map": mm, "fixed_checks": checks})
    return out


def build_start_model(inp: dict[str, Any], init_dir: Path, device, hate_rate: float, log,
                      tau_quantile: float = 0.5, mu_noise: float = 0.0, seed: int = 0):
    """Main start: added users' mu at their anchors, added mega-session thresholds at the median original normalized
    threshold. Alternative starts (robustness): another quantile for the thresholds and Gaussian noise (sd mu_noise,
    normalized units) on the added users' starting utilities."""
    import torch
    fixed, meta, spec = inp["fixed"], inp["meta"], inp["spec"]
    init_actions = list(inp["init_summary"]["config"]["actions"])
    Model = fast_model_class()
    model = Model(fixed, spec, meta["user_index"].to_numpy(np.int64), len(ACTIONS)).to(device)
    state = torch.load(init_dir / "final_state_dict.pt", map_location=device, weights_only=False)
    old_mu, old_tau = state.pop("mu_working"), state.pop("tau_working")
    old_actions = {k: state.pop(k) for k in ["action_intercept", "action_watch", "action_beta", "action_tab"]}
    sized = ["mu_free", "tau_free", "mu_scale", "tau_scale", "anchor", "base_sigma", "omega", "anchor_reliability",
             "meta_user_index", "meta_session_positive_counts"]
    for k in sized:
        state.pop(k, None)  # user- and session-sized tensors come from the expanded inputs
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - set(sized) - set(old_actions) or unexpected:
        raise AssertionError(f"Start state mismatch: missing={missing}, unexpected={unexpected}")
    if "y_center" not in state or "y_scale" not in state:
        raise AssertionError("ystd centering is not in the start state")
    pos = torch.as_tensor(inp["pos"], device=device)
    mm = inp["meta_map"]
    new_idx = torch.as_tensor(mm["meta_session_index_new"].to_numpy(np.int64), device=device)
    old_idx = torch.as_tensor(mm["meta_session_index_old"].to_numpy(np.int64), device=device)
    mu_init = model.mu_working.detach().clone()          # anchors for every user
    if mu_noise > 0:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        mu_init = mu_init + (mu_noise * torch.randn(mu_init.shape, generator=gen)).to(device)
    mu_init[pos] = old_mu.to(device)
    model.set_working(mu_init, torch.zeros(len(meta), device=device))
    # thresholds: original mega-sessions keep theirs; added ones start at the original median normalized threshold
    with torch.no_grad():
        _, _, _, center, scale = model.normalized_parameters()
        old_user_flag = torch.zeros(len(fixed["user_ids"]), dtype=torch.bool, device=device)
        old_user_flag[pos] = True
        tau_old_working = old_tau.to(device)[old_idx]
        tau_old_norm = (tau_old_working - center[model.meta_user_index[new_idx]]) / scale[model.meta_user_index[new_idx]]
        tau0 = float(torch.quantile(tau_old_norm.float().cpu(), tau_quantile))
        tau_init = center[model.meta_user_index] + tau0 * scale[model.meta_user_index]
        tau_init[new_idx] = tau_old_working
    model.set_working(mu_init, tau_init)
    with torch.no_grad():
        for j, a in enumerate(ACTIONS):
            if a in init_actions:
                i = init_actions.index(a)
                model.action_intercept[:, j] = old_actions["action_intercept"][:, i]
                model.action_watch[j] = old_actions["action_watch"][i]
                model.action_beta[j] = old_actions["action_beta"][i]
                model.action_tab[j] = old_actions["action_tab"][i]
            else:
                model.action_intercept[:, j] = float(torch.special.ndtri(torch.tensor(min(max(hate_rate, 1e-6), 0.5))))
    log(f"Start: {int(old_user_flag.sum())} original users warm-started; added mega-sessions start at normalized "
        f"threshold {tau0:.4f}; ystd centering {float(model.y_center):.6f}, scale {float(model.y_scale):.6f}")
    return model, old_user_flag.cpu().numpy(), [j for j, a in enumerate(ACTIONS) if a not in init_actions], tau0


def old_user_loglik(model, data, old_user_flags: np.ndarray, mask_actions: list[int]) -> tuple[float, int]:
    """Return the summed log-likelihood and row count of the original users, with the listed actions masked out."""
    import torch
    saved = data.tensors["action_mask"][:, mask_actions].clone()
    data.tensors["action_mask"][:, mask_actions] = 0.0
    flags = torch.as_tensor(old_user_flags, device=data.tensors["y"].device)
    total, rows = 0.0, 0
    with torch.no_grad():
        for _, _, b in data.chunks():
            keep = flags[b["user"]]
            ll = model.row_terms(b, use_actions=True)["log_likelihood"]
            total += float(ll[keep].double().sum().cpu())
            rows += int(keep.sum().cpu())
    data.tensors["action_mask"][:, mask_actions] = saved
    return total, rows


def make_logger(path: Path):
    """Return a function that prints a time-stamped message and appends it to `path`."""
    def log(message: str) -> None:
        """Print a time-stamped message and append it to the log file."""
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with path.open("a") as handle:
            handle.write(line + "\n")
    return log


def hate_marginal_rate(data) -> float:
    """Return the share of rows (with the hate label observed) where the user marked hate."""
    j = ACTIONS.index("is_hate")
    m = data.tensors["action_mask"][:, j]
    return float((data.tensors["action"][:, j] * m).sum() / m.sum().clamp_min(1))


def run_check(args) -> dict[str, Any]:
    """Original users' rows only, on CPU: the start point must reproduce the original fit."""
    import torch
    processed, init_dir = Path(args.processed_root), Path(args.init_dir)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = make_logger(out_root / "check_log.txt")
    inp = read_inputs(processed, Path(args.old_processed_root), init_dir)
    log(f"Inputs read: {len(inp['fixed']['user_ids']):,} users, {len(inp['meta']):,} mega-sessions; fixed-input checks {inp['fixed_checks']}")
    flags = np.zeros(len(inp["fixed"]["user_ids"]), dtype=bool)
    flags[inp["pos"]] = True
    device = torch.device("cpu")
    data = load_to_device(processed, inp["spec"], inp["manifest"]["part_names"], device, args.chunk_rows,
                          args.max_parts, args.max_rows_per_part, keep_user_flags=flags)
    log(f"Loaded {data.n:,} original-user rows; level-2 codes outside the frozen vocabulary: {UNSEEN_LEVEL2['rows']:,}")
    model, old_flags, extra, tau0 = build_start_model(inp, init_dir, device, 3e-4, log)
    total, rows = old_user_loglik(model, data, old_flags, extra)
    agreement = gradient_agreement(model, data)
    log(f"Fast-lookup gradients vs base gradients (max relative difference): {max(agreement.values()):.2e}")
    ref = inp["init_summary"]["final"]
    result = {"gradient_agreement": agreement, "rows": rows, "reference_rows": ref["rows"], "mean_nll": -total / rows,
              "reference_mean_nll": ref["mean_negative_log_likelihood"], "abs_diff": abs(-total / rows - ref["mean_negative_log_likelihood"]),
              "level2_unseen_rows_original_users": UNSEEN_LEVEL2["rows"], "unseen_categorical_rows_original_users": dict(UNSEEN_CATEGORICAL), "fixed_checks": inp["fixed_checks"], "tau0": tau0}
    result["ok"] = bool(rows == ref["rows"] and result["abs_diff"] < 2e-5 and max(agreement.values()) < 5e-3)
    base.write_json(out_root / "check_result.json", result)
    log(f"CHECK {'PASSED' if result['ok'] else 'FAILED'}: {rows:,} rows (reference {ref['rows']:,}); mean NLL {result['mean_nll']:.10f} "
        f"vs {ref['mean_negative_log_likelihood']:.10f} (|diff| {result['abs_diff']:.2e})")
    if not result["ok"]:
        raise AssertionError("reproduction check failed")
    return result


def run_fit(args) -> dict[str, Any]:
    """Fit the action model on the expanded sample, warm-started from the original fit, and export labels and parameters.

    Checks that the start point reproduces the original users' likelihood and that the state orientation is kept.
    """
    import torch
    torch.manual_seed(20261205)
    processed, old_processed, init_dir = Path(args.processed_root), Path(args.old_processed_root), Path(args.init_dir)
    out_root = Path(args.output_root) if args.output_root else processed / RUN_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    log = make_logger(out_root / "fit_log.txt")
    device = base.resolve_device(args.device)
    inp = read_inputs(processed, old_processed, init_dir)
    manifest, spec, fixed, meta = inp["manifest"], inp["spec"], inp["fixed"], inp["meta"]
    config = {
        "run_name": RUN_NAME, "actions": ACTIONS, "device": str(device), "chunk_rows": args.chunk_rows,
        "outer_steps": args.outer_steps, "inner_iter": args.inner_iter, "action_block_iter": args.action_block_iter,
        "rel_tol": args.rel_tol, "patience": args.patience, "max_fit_minutes": args.max_fit_minutes,
        "max_parts": args.max_parts, "max_rows_per_part": args.max_rows_per_part,
        "preparation_fingerprint": manifest["preparation_fingerprint"], "users": int(len(fixed["user_ids"])),
        "meta_sessions": int(len(meta)), "init_actions": inp["init_summary"]["config"]["actions"],
        "init_state_sha256": base.sha256_file(init_dir / "final_state_dict.pt"),
        "code_sha256": base.sha256_file(Path(__file__)), "base_code_sha256": base.sha256_file(Path(base.__file__)),
        "mu_anchor_lambda": base.MU_ANCHOR_LAMBDA, "measurement_ridge_lambda": base.MEASUREMENT_RIDGE_LAMBDA,
        "action_ridge_lambda": base.ACTION_RIDGE_LAMBDA, "precondition_min_rows": base.PRECONDITION_MIN_ROWS,
        "fixed_input_checks": inp["fixed_checks"],
        "start": {"tau_quantile": args.tau_start_quantile, "mu_noise": args.mu_start_noise, "seed": args.start_seed},
    }
    base.write_json(out_root / "fit_config.json", config)
    log(f"Device {device}; {config['users']:,} users; {config['meta_sessions']:,} mega-sessions; actions {ACTIONS}")
    t0 = time.time()
    data = load_to_device(processed, spec, manifest["part_names"], device, args.chunk_rows, args.max_parts, args.max_rows_per_part)
    log(f"Loaded {data.n:,} rows in {time.time() - t0:.0f}s; level-2 codes outside the frozen vocabulary: {UNSEEN_LEVEL2['rows']:,} rows; other unseen levels {UNSEEN_CATEGORICAL}")
    hate_rate = hate_marginal_rate(data)
    model, old_flags, extra, tau0 = build_start_model(inp, init_dir, device, hate_rate, log,
                                                      args.tau_start_quantile, args.mu_start_noise, args.start_seed)
    n_users, n_meta = len(fixed["user_ids"]), len(meta)
    cell = data.tensors["user"].long() * base.KNOWN_CATEGORY_COUNT + data.tensors["category"].long()
    cell_counts = torch.bincount(cell, minlength=n_users * base.KNOWN_CATEGORY_COUNT).reshape(n_users, base.KNOWN_CATEGORY_COUNT).double()
    meta_counts = torch.bincount(data.tensors["meta"].long(), minlength=n_meta).double()
    del cell
    n_rows = float(cell_counts.sum())
    before_mu = model.mu_working.detach().clone()
    model.set_scales(torch.sqrt(n_rows / cell_counts.clamp_min(base.PRECONDITION_MIN_ROWS)).float(),
                     torch.sqrt(n_rows / meta_counts.clamp_min(base.PRECONDITION_MIN_ROWS)).float())
    if (model.mu_working - before_mu).abs().max() > 1e-4 * (1 + before_mu.abs().max()):
        raise AssertionError("Preconditioning changed the working utilities")

    total_old, rows_old = old_user_loglik(model, data, old_flags, extra)
    ref = inp["init_summary"]["final"]
    repro = abs(-total_old / max(rows_old, 1) - ref["mean_negative_log_likelihood"])
    log(f"Original users at the start: {rows_old:,} rows (reference {ref['rows']:,}), mean NLL {-total_old / max(rows_old, 1):.10f} "
        f"vs {ref['mean_negative_log_likelihood']:.10f} (|diff| {repro:.2e}); hate marginal rate {hate_rate:.6f}")
    full = args.max_parts is None and args.max_rows_per_part is None
    if full and (rows_old != ref["rows"] or repro > 2e-5):
        raise AssertionError("The expanded data and start point do not reproduce the original users' likelihood")
    results: dict[str, Any] = {"config": config, "rows": data.n, "tau0": tau0, "hate_rate": hate_rate,
                               "original_users_start": {"rows": rows_old, "mean_nll": -total_old / max(rows_old, 1),
                                                        "reference_mean_nll": ref["mean_negative_log_likelihood"], "abs_diff": repro}}
    start = base.observed_objective(model, data, use_actions=True)
    results["start_all_users"] = start
    log(f"All users at the start: mean NLL {start['mean_negative_log_likelihood']:.6f}, penalized {start['penalized_objective']:.6f}")
    gamma = base.posterior_gamma(model, data, use_actions=False)
    results["action_block"] = base.fit_action_block(model, data, gamma, args.action_block_iter, log)
    del gamma

    def save_checkpoint(step: int, metrics: dict[str, float]) -> None:
        """Save the current parameters, outer step and metrics to latest_checkpoint.pt (and commit the Modal volume if set).
        """
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "outer_step": step, "evaluation": metrics, "config": config}, out_root / "latest_checkpoint.pt")
        if args.commit_fn is not None:
            args.commit_fn()

    if args.outer_steps > 0:
        history = base.fit_joint(model, data, args.outer_steps, args.inner_iter, args.rel_tol, args.patience, log,
                                 save_checkpoint, max_minutes=args.max_fit_minutes)
        pd.DataFrame(history).to_csv(out_root / "objective_history.csv", index=False)
        results["history_final"] = history[-1]
    excess = model.project_normalized_thresholds()
    final = base.observed_objective(model, data, use_actions=True)
    results["final"] = final
    results["threshold_projection_max_excess"] = excess
    if final["mean_state1_minus_state0_measurement_mean"] <= 0:
        raise AssertionError("State orientation flipped")
    log(f"Final penalized objective {final['penalized_objective']:.8f}; mean NLL {final['mean_negative_log_likelihood']:.6f}; "
        f"state gap {final['mean_state1_minus_state0_measurement_mean']:.4f}")
    del data
    if device.type == "cuda":
        torch.cuda.empty_cache()
    base.export_parameters(model, fixed, meta, ACTIONS, out_root)
    results["export"] = base.export_labels(model, processed, spec, ACTIONS, manifest["part_names"], out_root, device,
                                           args.chunk_rows, args.max_parts, args.max_rows_per_part, log)
    results["level2_unseen_rows_total_including_export"] = UNSEEN_LEVEL2["rows"]
    results["unseen_categorical_rows_total_including_export"] = dict(UNSEEN_CATEGORICAL)
    results["seconds"] = time.time() - t0
    results["status"] = "complete"
    base.write_json(out_root / "run_summary.json", results)
    log(f"Done in {results['seconds'] / 60:.1f} min -> {out_root}")
    return results


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser (stages prepare, check and fit, plus input, output and tuning options)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prepare", "check", "fit"])
    p.add_argument("--processed-root", required=True)
    p.add_argument("--old-processed-root", default=None)
    p.add_argument("--init-dir", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--chunk-rows", type=int, default=2_000_000)
    p.add_argument("--outer-steps", type=int, default=80)
    p.add_argument("--inner-iter", type=int, default=20)
    p.add_argument("--action-block-iter", type=int, default=100)
    p.add_argument("--rel-tol", type=float, default=1e-7)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-parts", type=int, default=None)
    p.add_argument("--max-rows-per-part", type=int, default=None)
    p.add_argument("--max-fit-minutes", type=float, default=150.0)
    p.add_argument("--tau-start-quantile", type=float, default=0.5)
    p.add_argument("--mu-start-noise", type=float, default=0.0)
    p.add_argument("--start-seed", type=int, default=0)
    return p


def main() -> None:
    """Command-line entry point: `prepare` builds the action labels, `check` runs the input checks, `fit` the estimation.
    """
    a = parser().parse_args()
    a.commit_fn = None
    if a.stage == "prepare":
        print(base.prepare_action_labels(Path(a.processed_root), overwrite=True))
    elif a.stage == "check":
        run_check(a)
    else:
        run_fit(a)


if __name__ == "__main__":
    main()

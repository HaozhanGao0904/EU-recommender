"""Structural EU with explicit-feedback measurements that depend on utility itself.

Same structural model as kuairand_structural_eu_actions.py (Notebook 10 first link and
watch-ratio link, unchanged); only the action equations change. For each action s
(like, follow, comment, share, profile entry, hate):

    P(a_ns = 1 | U_n, y_n, x_n)
        = Phi(alpha_{z_n s} + beta_s * U_n + r_s * ystd_n + x_n' psi_s + tab_s[tab_n])   (probit)
    z_n = 1{U_n >= tau_g}

U_n is the user's normalized utility (for every user, mean 0 and total variance 1 over the
categories the user watches, as in Notebook 10), so beta_s is comparable across users.
alpha_{zs} keeps a possible jump at the threshold; beta_s lets an action say how far above
or below the threshold the utility was; r_s keeps the opportunity effect of watching time.

Row likelihood (U_n = mu_ik + sigma_ik * eps_n, eps_n ~ N(0, 1), d_n = (mu_ik - tau_g) / sigma_ik):

    L_n = sum_z f_z(y_n) * integral over {eps: z(eps) = z} of phi(eps) * prod_s P(a_ns | eps) d eps

Each region integral is P_z * E[prod_s P(a_ns | eps) | region z] with P_1 = Phi(d_n),
P_0 = Phi(-d_n). The expectation is computed in probability space: eps = Phi^{-1}(P_z t) for the
lower region and -Phi^{-1}(P_1 t) for the upper region, t = v^3, v on Gauss-Legendre nodes in
[0, 1] (the cube puts more points in the far tail, where an action can pull the posterior). The weights sum to one, so when beta = 0 the integral is exact and the likelihood equals
the state-only model's.

EU_n = E[U_n | y_n, a_n] = mu_ik + sigma_ik * E[eps_n | y_n, a_n] (posterior mean of utility).
The within-region posterior mean of eps uses the closed-form truncated-normal mean plus the
quadrature estimate of how the actions shift it (control variate), so it is exact at beta = 0.
EU_watch_only drops the row's own actions (Notebook 10 formula with these parameters).

Start: the final state of the state-only actions fit (kuairand_structural_eu_actions_v1/actions):
alpha_{zs} = c_zs, r_s, psi_s, tab_s copied, beta_s = 0; hate starts at its marginal rate.
At that start, with hate masked out, the objective must reproduce that fit's final objective.

Stages:
    python python_code_KuaiRand_full/kuairand_structural_eu_utility_actions.py fit --device cuda
    python python_code_KuaiRand_full/kuairand_structural_eu_utility_actions.py smoke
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
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuairand_structural_eu_actions as base  # noqa: E402

ALL_ACTIONS = ["is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter", "is_hate"]
DEFAULT_RUN_NAME = "kuairand_structural_eu_utility_actions_v1"
INIT_RUN = "kuairand_structural_eu_actions_v1/actions"
DEFAULT_NODES = 16
QUADRATURE_POWER = 3
LOG_REGION_FLOOR = -80.0  # regions with probability below e^-80 carry no weight; keeps Phi^{-1} finite


def quadrature_rule(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes t in (0, 1] and weights summing to one for E[g] over a region, with t = v^3."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    v, wv = (x + 1) / 2, w / 2
    # t = v^3 / (v^3 + (1-v)^3): nodes dense near both ends of each region (far tail and threshold)
    den = v ** 3 + (1 - v) ** 3
    t, wt = v ** 3 / den, wv * 3 * v ** 2 * (1 - v) ** 2 / den ** 2
    wt = wt / wt.sum()  # exact already (polynomial integrand); removes rounding
    return t, wt


def build_model_class(n_nodes: int = DEFAULT_NODES):
    """Return the StructuralEUUtilityActions torch module class with `n_nodes` Gauss-Legendre nodes per state region
    (torch is imported lazily).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    Base = base.build_model_class()
    t_np, w_np = quadrature_rule(n_nodes)
    half_log_2pi = 0.5 * math.log(2 * math.pi)

    class NdtriFromLog(torch.autograd.Function):
        """eps = Phi^{-1}(exp(log_u)) with a backward pass that stays finite in the tails."""

        @staticmethod
        def forward(ctx, log_u):
            """Return the standard-normal quantile of u = exp(log_u), saving inputs for the backward pass."""
            eps = torch.special.ndtri(log_u.exp())
            ctx.save_for_backward(log_u, eps)
            return eps

        @staticmethod
        def backward(ctx, grad):
            """Gradient of the quantile with respect to log_u: u / phi(eps), computed in logs for stability."""
            log_u, eps = ctx.saved_tensors
            # d eps / d log_u = u / phi(eps)
            return grad * torch.exp(log_u + half_log_2pi + 0.5 * eps.square())

    class StructuralEUUtilityActions(Base):
        """State-dependent action model in which each action also depends on the utility itself:
        P(a_s = 1 | U, z, y, x) = Phi(alpha_zs + beta_s U + r_s * standardized y + x' psi_s + tab_s).

        The action likelihood is integrated over U within each state region by quadrature in row_terms.
        """

        def __init__(self, fixed, spec, meta_user_index, n_actions: int):
            """Add the utility slopes beta_s (initialized at 0) and the quadrature rule to the state-only model."""
            super().__init__(fixed, spec, meta_user_index, n_actions)
            self.action_utility = nn.Parameter(torch.zeros(n_actions))  # beta_s
            self.register_buffer("quad_log_t", torch.as_tensor(np.log(t_np), dtype=torch.float32))
            self.register_buffer("quad_log_w", torch.as_tensor(np.log(w_np), dtype=torch.float32))
            self.register_buffer("quad_w", torch.as_tensor(w_np, dtype=torch.float32))

        def action_parameters(self):
            """Return the state-only model's action parameters plus the utility slopes beta_s."""
            return super().action_parameters() + [self.action_utility]

        def penalties(self):
            """Return the state-only model's penalties, with a ridge on the utility slopes added to the action ridge."""
            anchor, ridge, action_ridge = super().penalties()
            action_ridge = action_ridge + 0.5 * base.ACTION_RIDGE_LAMBDA * self.action_utility.square().sum()
            return anchor, ridge, action_ridge

        def region_nodes(self, d):
            """Quadrature points for eps in the lower (z = 0) and upper (z = 1) region; (rows, K) each."""
            log_p0 = torch.special.log_ndtr(-d).clamp_min(LOG_REGION_FLOOR)
            log_p1 = torch.special.log_ndtr(d).clamp_min(LOG_REGION_FLOOR)
            eps0 = NdtriFromLog.apply(log_p0[:, None] + self.quad_log_t[None, :])
            eps1 = -NdtriFromLog.apply(log_p1[:, None] + self.quad_log_t[None, :])
            return eps0, eps1

        def row_terms(self, b, use_actions: bool = True, return_posterior: bool = False):
            """Compute each row's log joint density of (state, watch ratio, actions) and its log-likelihood.

            With actions, each state's term integrates the action likelihood over U restricted to that state's region. With
            `return_posterior`, the quadrature nodes and their posterior weights are returned too, for computing EU.
            """
            # First link on working coordinates (identical to the state-only model).
            mu_w = self.mu_working[b["user"], b["category"]]
            sigma_w = self.base_sigma[b["user"], b["category"]].clamp_min(base.MIN_UTILITY_SIGMA)
            tau_w = self.tau_working[b["meta"]]
            d = (mu_w - tau_w) / sigma_w
            log_pi = torch.stack([torch.special.log_ndtr(-d), torch.special.log_ndtr(d)], dim=1)
            mean, variance = self.measurement_moments(b)
            log_density = -0.5 * (math.log(2 * math.pi) + variance.log() + (b["y"][:, None] - mean).square() / variance)
            log_joint = log_pi + log_density
            out = {"measurement_mean": mean}
            if use_actions and self.n_actions > 0:
                mu_t, sigma_t, _, _, _ = self.normalized_parameters()
                mu_n = mu_t[b["user"], b["category"]]
                sigma_n = sigma_t[b["user"], b["category"]]
                eps0, eps1 = self.region_nodes(d)
                ystd = (b["y"] - self.y_center) / self.y_scale
                common = ystd[:, None] * self.action_watch[None, :] + b["x_mean"] @ self.action_beta.T
                common = common + F.pad(self.action_tab, (1, 0))[:, b["tab"]].T  # (rows, S)
                sign = (2 * b["action"] - 1)[:, None, :]
                mask = b["action_mask"][:, None, :]
                region_ll, node_post = [], []
                for z, eps in ((0, eps0), (1, eps1)):
                    u = mu_n[:, None] + sigma_n[:, None] * eps  # (rows, K)
                    eta = common[:, None, :] + self.action_intercept[z][None, None, :] + u[:, :, None] * self.action_utility[None, None, :]
                    node_ll = (torch.special.log_ndtr(sign * eta) * mask).sum(dim=2) + self.quad_log_w[None, :]
                    region_ll.append(torch.logsumexp(node_ll, dim=1))
                    if return_posterior:
                        node_post.append(torch.softmax(node_ll, dim=1))
                log_joint = log_joint + torch.stack(region_ll, dim=1)
                if return_posterior:
                    out.update({"eps_nodes": (eps0, eps1), "node_posterior": node_post, "mu_n": mu_n, "sigma_n": sigma_n})
            out["log_joint"] = log_joint
            out["log_likelihood"] = torch.logsumexp(log_joint, dim=1)
            out["d"] = d
            return out

    return StructuralEUUtilityActions


# ----------------------------------------------------------------------------
# Initialization from the state-only actions fit
# ----------------------------------------------------------------------------

def load_init_state(model, path: Path, init_actions: list[str], actions: list[str], hate_rate: float, device):
    """Copy structural and action parameters; beta = 0; actions absent from the start fit begin at their rate."""
    import torch
    state = torch.load(path, map_location=device, weights_only=False)
    mu_init, tau_init = state.pop("mu_working").to(device), state.pop("tau_working").to(device)
    action_keys = ["action_intercept", "action_watch", "action_beta", "action_tab"]
    old = {k: state.pop(k).to(device) for k in action_keys}
    for k in ["mu_free", "tau_free", "mu_scale", "tau_scale"]:
        state.pop(k, None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = set(action_keys) | {"action_utility", "mu_free", "tau_free", "mu_scale", "tau_scale",
                                  "quad_log_t", "quad_log_w", "quad_w"}
    if set(missing) - allowed or unexpected:
        raise AssertionError(f"Start state mismatch: missing={missing}, unexpected={unexpected}")
    with torch.no_grad():
        for j, a in enumerate(actions):
            if a in init_actions:
                i = init_actions.index(a)
                model.action_intercept[:, j] = old["action_intercept"][:, i]
                model.action_watch[j] = old["action_watch"][i]
                model.action_beta[j] = old["action_beta"][i]
                model.action_tab[j] = old["action_tab"][i]
            else:
                c = float(torch.special.ndtri(torch.tensor(min(max(hate_rate, 1e-6), 0.5))))
                model.action_intercept[:, j] = c
                model.action_watch[j] = 0.0
                model.action_beta[j] = 0.0
                model.action_tab[j] = 0.0
        model.action_utility.zero_()
    model.set_working(mu_init, tau_init)
    return mu_init, tau_init


def fit_action_warmup(model, data, max_iter: int, log) -> dict[str, float]:
    """L-BFGS on the action parameters only (structural parameters held at the start values)."""
    import torch
    params = model.action_parameters()
    frozen = [p for p in model.parameters() if all(p is not q for q in params)]
    for p in frozen:
        p.requires_grad_(False)
    optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=20,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        """L-BFGS closure: penalized objective and gradient with only the action parameters free."""
        optimizer.zero_grad()
        m = base.observed_objective(model, data, use_actions=True, backward=True)
        return torch.tensor(m["penalized_objective"], dtype=torch.float64)

    before = base.observed_objective(model, data, use_actions=True)["penalized_objective"]
    optimizer.step(closure)
    after = base.observed_objective(model, data, use_actions=True)["penalized_objective"]
    for p in frozen:
        p.requires_grad_(True)
    log(f"Action warm-up (structural parameters fixed): penalized objective {before:.8f} -> {after:.8f}")
    return {"action_warmup_before": before, "action_warmup_after": after}


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------

def posterior_utility(model, b):
    """gamma, gamma_watch_only, E[U | data], E[U | watching only] and the per-state means; all (rows,)."""
    import torch
    t = model.row_terms(b, use_actions=True, return_posterior=True)
    tw = model.row_terms(b, use_actions=False)
    gamma = torch.softmax(t["log_joint"], dim=1)[:, 1]
    gamma_w = torch.softmax(tw["log_joint"], dim=1)[:, 1]
    d = t["d"]
    log_phi = -0.5 * (math.log(2 * math.pi) + d.square())
    # closed-form truncated means of eps: upper region eps >= -d, lower region eps < -d
    m1 = base.inverse_mills(log_phi, torch.special.log_ndtr(d))
    m0 = -base.inverse_mills(log_phi, torch.special.log_ndtr(-d))
    if "eps_nodes" in t:
        (e0, e1), (p0, p1) = t["eps_nodes"], t["node_posterior"]
        w = model.quad_w[None, :]
        # control variate: quadrature shift of the mean caused by the actions, added to the exact mean
        m0a = m0 + (p0 * e0).sum(1) - (w * e0).sum(1)
        m1a = m1 + (p1 * e1).sum(1) - (w * e1).sum(1)
        mu_n, sigma_n = t["mu_n"], t["sigma_n"]
    else:
        m0a, m1a = m0, m1
        mu_t, sigma_t, _, _, _ = model.normalized_parameters()
        mu_n, sigma_n = mu_t[b["user"], b["category"]], sigma_t[b["user"], b["category"]]
    high, low = mu_n + sigma_n * m1a, mu_n + sigma_n * m0a
    eu = gamma * high + (1 - gamma) * low
    eu_w = gamma_w * (mu_n + sigma_n * m1) + (1 - gamma_w) * (mu_n + sigma_n * m0)
    return {"gamma": gamma, "gamma_w": gamma_w, "eu": eu, "eu_w": eu_w, "high": high, "low": low,
            "mu_n": mu_n, "sigma_n": sigma_n}


def export_labels(model, processed: Path, spec, actions, part_names, out_root: Path, device, chunk_rows: int,
                  max_parts=None, max_rows_per_part=None, log=print) -> dict[str, Any]:
    """Write EU = E[U | watch ratio, actions] for every row, part by part, computed by quadrature over U.

    The posterior high-state probability, with and without actions, is written alongside. Returns summary totals.
    """
    import torch
    prep_root = processed / base.PREP_DIRNAME
    label_dir = out_root / "eu_labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        _, _, tau_t, _, _ = model.normalized_parameters()
    totals = {"rows": 0, "eu_sum": 0.0, "eu_sumsq": 0.0, "gamma_sum": 0.0, "gamma_watch_only_sum": 0.0}
    names = part_names[:max_parts] if max_parts else part_names
    for name in names:
        arrays = base.load_rows(processed, spec, actions, [name], max_rows_per_part=max_rows_per_part)
        data = base.RowData(arrays, device, chunk_rows)
        frames = []
        with torch.no_grad():
            for _, _, b in data.chunks():
                p = posterior_utility(model, b)
                frames.append(pd.DataFrame({
                    "posterior_high_state_probability": p["gamma"].float().cpu().numpy(),
                    "posterior_high_state_probability_watch_only": p["gamma_w"].float().cpu().numpy(),
                    "eu_if_low_state": p["low"].float().cpu().numpy(),
                    "eu_if_high_state": p["high"].float().cpu().numpy(),
                    "EU": p["eu"].float().cpu().numpy(),
                    "EU_watch_only": p["eu_w"].float().cpu().numpy(),
                    "mu_hat": p["mu_n"].float().cpu().numpy(),
                    "sigma_hat": p["sigma_n"].float().cpu().numpy(),
                    "tau_hat": tau_t[b["meta"]].float().cpu().numpy(),
                }))
        posterior = pd.concat(frames, ignore_index=True)
        if not np.isfinite(posterior.to_numpy(np.float64)).all():
            raise FloatingPointError(f"Nonfinite EU output in {name}")
        ids = pq.read_table(prep_root / "prepared_interactions" / name, columns=base.EXPORT_ID_COLUMNS).to_pandas()
        if max_rows_per_part:
            ids = ids.iloc[:max_rows_per_part].reset_index(drop=True)
        saved = pd.concat([ids, posterior], axis=1)
        saved.to_parquet(label_dir / name, index=False, compression=base.PARQUET_COMPRESSION, row_group_size=250_000)
        totals["rows"] += len(saved)
        totals["eu_sum"] += float(saved["EU"].sum())
        totals["eu_sumsq"] += float((saved["EU"].astype(np.float64) ** 2).sum())
        totals["gamma_sum"] += float(saved["posterior_high_state_probability"].sum())
        totals["gamma_watch_only_sum"] += float(saved["posterior_high_state_probability_watch_only"].sum())
        log(f"  exported {name}")
        del data
    n = totals["rows"]
    return {"eu_rows": n, "eu_mean": totals["eu_sum"] / n,
            "eu_sd": math.sqrt(max(totals["eu_sumsq"] / n - (totals["eu_sum"] / n) ** 2, 0.0)),
            "mean_posterior_high_state_probability": totals["gamma_sum"] / n,
            "mean_posterior_high_state_probability_watch_only": totals["gamma_watch_only_sum"] / n}


def export_parameters(model, fixed, meta, actions, out_root: Path) -> None:
    """Write the fitted parameters as in the state-only model, adding the utility slopes and the equation to
    action_parameters.json, and save the final state dict.
    """
    import torch
    base.export_parameters(model, fixed, meta, actions, out_root)  # utilities, thresholds, state dict
    p = base.read_json(out_root / "action_parameters.json")
    p["equation"] = "Phi(alpha_zs + beta_s * U + r_s * ystd + x_mean' psi_s + tab_s[tab]),  z = 1{U >= tau}  (probit)"
    p["utility_slope_beta"] = dict(zip(actions, model.action_utility.detach().cpu().tolist()))
    p["note"] = "intercept_state0/1 are alpha_0s/alpha_1s; state1_minus_state0_log_odds is alpha_1s - alpha_0s (probit index)"
    base.write_json(out_root / "action_parameters.json", p)
    state = {name: q.detach().cpu() for name, q in model.state_dict().items()}
    state["mu_working"] = model.mu_working.detach().cpu()
    state["tau_working"] = model.tau_working.detach().cpu()
    torch.save(state, out_root / "final_state_dict.pt")


# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------

def run_fit(args) -> dict[str, Any]:
    """Fit the model starting from the state-only action fit (action warm-up, then joint L-BFGS) and export labels.

    Checks that the start objective reproduces the state-only fit and that the state orientation is kept.
    """
    import torch
    torch.manual_seed(20261205)
    processed = Path(args.processed_root) if args.processed_root else base.locate_project_root() / "processed_data_KuaiRand"
    prep_root = processed / base.PREP_DIRNAME
    out_root = Path(args.output_root) if args.output_root else processed / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "fit_log.txt"

    def log(message: str) -> None:
        """Print a time-stamped message and append it to fit_log.txt."""
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a") as handle:
            handle.write(line + "\n")

    actions = [a for a in args.actions.split(",") if a]
    if set(actions) - set(ALL_ACTIONS) or not actions:
        raise ValueError(f"Actions must be a nonempty subset of {ALL_ACTIONS}")
    init_dir = Path(args.init_dir) if args.init_dir else processed / INIT_RUN
    init_state = init_dir / "final_state_dict.pt"
    init_summary = base.read_json(init_dir / "run_summary.json")
    init_actions = list(init_summary["config"]["actions"])
    device = base.resolve_device(args.device)
    manifest = base.read_json(prep_root / "preparation_manifest.json")
    spec = base.read_json(prep_root / "measurement_feature_spec.json")
    fixed = dict(np.load(prep_root / "structural_fixed_inputs.npz"))
    meta = pd.read_parquet(prep_root / "meta_sessions.parquet").sort_values("meta_session_index").reset_index(drop=True)
    config = {
        "run_name": args.run_name, "actions": actions, "device": str(device), "quadrature_nodes": args.nodes,
        "max_parts": args.max_parts, "max_rows_per_part": args.max_rows_per_part, "chunk_rows": args.chunk_rows,
        "outer_steps": args.outer_steps, "inner_iter": args.inner_iter, "warmup_iter": args.warmup_iter,
        "rel_tol": args.rel_tol, "patience": args.patience, "max_fit_minutes": args.max_fit_minutes,
        "mu_anchor_lambda": base.MU_ANCHOR_LAMBDA, "measurement_ridge_lambda": base.MEASUREMENT_RIDGE_LAMBDA,
        "action_ridge_lambda": base.ACTION_RIDGE_LAMBDA, "preparation_fingerprint": manifest["preparation_fingerprint"],
        "init_state": str(init_state), "init_state_sha256": base.sha256_file(init_state), "init_actions": init_actions,
        "code_sha256": base.sha256_file(Path(__file__)), "base_code_sha256": base.sha256_file(Path(base.__file__)),
        "action_link": "probit; index alpha_zs + beta_s U + r_s ystd + x'psi_s + tab_s",
        "precondition": True, "precondition_min_rows": base.PRECONDITION_MIN_ROWS,
    }
    base.write_json(out_root / "fit_config.json", config)
    log(f"Device {device}; actions {actions}; {args.nodes} quadrature nodes per region; output {out_root}")

    t0 = time.time()
    arrays = base.load_rows(processed, spec, actions, manifest["part_names"], args.max_parts, args.max_rows_per_part)
    log(f"Loaded {len(arrays['y']):,} rows in {time.time() - t0:.0f}s")
    hate_rate = float(arrays["action"][:, actions.index("is_hate")].mean()) if "is_hate" in actions else 0.0
    data = base.RowData(arrays, device, args.chunk_rows)
    y_center, y_scale = float(arrays["y"].mean()), float(arrays["y"].std())
    n_users, n_meta = fixed["mu_score_anchor"].shape[0], len(meta)
    cell_counts = np.bincount(arrays["user"].astype(np.int64) * base.KNOWN_CATEGORY_COUNT + arrays["category"],
                              minlength=n_users * base.KNOWN_CATEGORY_COUNT).reshape(n_users, base.KNOWN_CATEGORY_COUNT).astype(np.float64)
    meta_counts = np.bincount(arrays["meta"], minlength=n_meta).astype(np.float64)
    del arrays

    Model = build_model_class(args.nodes)
    model = Model(fixed, spec, meta["user_index"].to_numpy(np.int64), len(actions)).to(device)
    mu_init, _ = load_init_state(model, init_state, init_actions, actions, hate_rate, device)
    with torch.no_grad():
        model.y_center.fill_(y_center)
        model.y_scale.fill_(y_scale)
    n_rows = float(cell_counts.sum())
    model.set_scales(
        torch.as_tensor(np.sqrt(n_rows / np.maximum(cell_counts, base.PRECONDITION_MIN_ROWS)), dtype=torch.float32, device=device),
        torch.as_tensor(np.sqrt(n_rows / np.maximum(meta_counts, base.PRECONDITION_MIN_ROWS)), dtype=torch.float32, device=device))
    if (model.mu_working - mu_init).abs().max() > 1e-4 * (1 + mu_init.abs().max()):
        raise AssertionError("Preconditioning changed the working utilities")

    # Reproduce the state-only fit at the start (beta = 0, actions absent from that fit masked out).
    extra = [j for j, a in enumerate(actions) if a not in init_actions]
    saved_mask = data.tensors["action_mask"][:, extra].clone() if extra else None
    if extra:
        data.tensors["action_mask"][:, extra] = 0.0
    start = base.observed_objective(model, data, use_actions=True)
    if extra:
        data.tensors["action_mask"][:, extra] = saved_mask
        del saved_mask
    full_rows = int(sum(int(p["written_rows"]) for p in manifest["parts"]))
    reproduction = None
    log(f"Start (beta = 0, new actions masked): mean NLL {start['mean_negative_log_likelihood']:.10f}")
    if data.n == full_rows:
        reference = init_summary["final"]["mean_negative_log_likelihood"]
        reproduction = abs(start["mean_negative_log_likelihood"] - reference)
        log(f"Reproduction check vs the state-only actions fit, mean NLL {reference:.10f}: |diff| = {reproduction:.2e}")
        if reproduction > 2e-5:
            raise AssertionError("Start objective does not reproduce the state-only actions fit")

    results: dict[str, Any] = {"config": config, "start_reproduction": start, "reproduction_abs_diff": reproduction}
    results["action_warmup"] = fit_action_warmup(model, data, args.warmup_iter, log)
    log("After warm-up, beta: " + ", ".join(f"{a} {float(b):+.4f}" for a, b in zip(actions, model.action_utility.detach().cpu())))

    def save_checkpoint(step: int, metrics: dict[str, float]) -> None:
        """Save the current parameters, outer step and metrics to latest_checkpoint.pt."""
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "outer_step": step, "evaluation": metrics, "config": config}, out_root / "latest_checkpoint.pt")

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
        raise AssertionError("State orientation flipped: average high-minus-low watch mean is not positive")
    log(f"Final penalized objective {final['penalized_objective']:.8f}; beta: "
        + ", ".join(f"{a} {float(b):+.4f}" for a, b in zip(actions, model.action_utility.detach().cpu())))
    del data
    if device.type == "cuda":
        torch.cuda.empty_cache()
    export_parameters(model, fixed, meta, actions, out_root)
    results["export"] = export_labels(model, processed, spec, actions, manifest["part_names"], out_root, device,
                                      args.chunk_rows, args.max_parts, args.max_rows_per_part, log)
    results["seconds"] = time.time() - t0
    results["status"] = "complete"
    base.write_json(out_root / "run_summary.json", results)
    log(f"Done in {results['seconds'] / 60:.1f} min -> {out_root}")
    return results


def main() -> None:
    """Command-line entry point: `fit` runs the estimation, `smoke` a small test fit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["fit", "smoke"])
    parser.add_argument("--processed-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--init-dir", default=None, help="folder with the state-only actions fit (final_state_dict.pt, run_summary.json)")
    parser.add_argument("--actions", default=",".join(ALL_ACTIONS))
    parser.add_argument("--nodes", type=int, default=DEFAULT_NODES)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-rows", type=int, default=500_000)
    parser.add_argument("--outer-steps", type=int, default=80)
    parser.add_argument("--inner-iter", type=int, default=20)
    parser.add_argument("--warmup-iter", type=int, default=60)
    parser.add_argument("--rel-tol", type=float, default=1e-7)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-parts", type=int, default=None)
    parser.add_argument("--max-rows-per-part", type=int, default=None)
    parser.add_argument("--max-fit-minutes", type=float, default=300.0)
    args = parser.parse_args()
    if args.stage == "smoke":
        args.run_name = args.run_name + "_smoke"
        args.max_parts = args.max_parts or 1
        args.max_rows_per_part = args.max_rows_per_part or 200_000
        args.outer_steps = min(args.outer_steps, 3)
        args.inner_iter = min(args.inner_iter, 10)
        args.warmup_iter = min(args.warmup_iter, 20)
        args.chunk_rows = min(args.chunk_rows, 100_000)
    run_fit(args)


if __name__ == "__main__":
    main()

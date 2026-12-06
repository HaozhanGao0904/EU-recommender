"""Structural EU on the expanded sample with action equations that depend on utility and context only.

For each action s (like, follow, comment, share, profile entry, hate) and exposure n:
    P(a_ns = 1 | U_n, x_n) = Phi(c_s + beta_s * U_n + x_n' psi_s + tab_s[tab_n])          (probit)
    U_n = mu_ik + sigma_ik * eps_n,  eps_n ~ N(0, 1)   (normalized utility, as in Notebook 10)
No state-specific intercept and no watch-ratio term. Selection z_n = 1{U_n >= tau_g} and the watch-ratio
measurement y_n | z_n are the Notebook 10 equations, unchanged. Given U_n (and x_n), the watch ratio and the
actions are independent. The row likelihood integrates over U_n: 16 Gauss-Legendre nodes in each region
(kuairand_structural_eu_utility_actions.py).
    EU_n = E[U_n | y_n, a_n];  EU_watch_only = E[U_n | y_n] with the same parameters.

Two changes to the expanded fit, decided on 2026-12-05:
  1. Cells (user x category) with no structural rows: mu is the category average, i.e. the score anchor
     (the category's pooled mean, in the user's normalized units), and is not optimized.
  2. The anchor penalty is rescaled so that each cell's prior is worth as many rows as in the original
     2,193-user fit: lambda_mu = 0.05 * (N/sum rho)_original / (N/sum rho)_expanded  (about 0.1017).

Start: the expanded state-version fit (utilities, thresholds, watch link; its action context coefficients),
with one constant per action c_s = (1 - gbar) c_0s + gbar c_1s (gbar = mean watch-only acceptance probability),
beta_s = 0, then an action warm-up (structural parameters fixed), then the joint L-BFGS fit.

Stages:
  check : CPU, on a few hundred users: beta = 0 equivalence with the state model; hand-integrated likelihood
          and EU; finite-difference gradients; frozen empty cells; an end-to-end mini fit and export
  bench : GPU timing of one objective + gradient evaluation
  fit   : GPU, all rows
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuairand_structural_eu_actions_expanded as E  # noqa: E402  (patches base: expanded labels, frozen levels)
import kuairand_structural_eu_utility_actions as UA  # noqa: E402

base = E.base
base.TAU_ABS_BOUND = float("inf")  # no bound on normalized thresholds (decided 2026-12-05): projection becomes a no-op
ACTIONS = E.ACTIONS
RUN_NAME = "kuairand_structural_eu_utility_only_expanded_v1"
ORIGINAL_ANCHOR_LAMBDA = 0.05


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def model_class(n_nodes: int = UA.DEFAULT_NODES):
    """Return the UtilityOnlyExpanded torch module class, built on the utility-actions model with `n_nodes` quadrature
    nodes per state region (torch is imported lazily).
    """
    import torch
    import torch.nn.functional as F
    Parent = UA.build_model_class(n_nodes)

    def lookup(table, index):      # same values as table[:, index].T, faster backward on GPU
        """Return table[:, index].T (rows x states) via an embedding lookup, which has a faster backward pass on GPU."""
        return F.embedding(index, table.T)

    def reference(table, index):   # same values as F.pad(table, (1, 0))[:, index].T
        """Return the effects of `index` in a table whose level 0 is the reference (effect 0), via an embedding lookup.
        """
        return F.embedding(index, F.pad(table, (1, 0)).T)

    class UtilityOnlyExpanded(Parent):
        """Utility-only action model on the expanded sample: P(a_s = 1 | U, x) = Phi(c_s + beta_s U + x' psi_s + tab_s).

        Actions depend on the latent utility U and context only, not on the state or the watch ratio. Their likelihood is
        integrated over U within each state region by Gauss-Legendre quadrature inside row_terms.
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

        def normalized_parameters(self):
            """Notebook 10 normalization, with cells that have no rows fixed at their anchor g (closed form).

            For user i with active cells O and empty cells E: w_e = c + s g_e on E, so
            c = wbar + s B / p and s^2 (1 - C - B^2/p) = sum_k omega_k sigma_k^2 + sum_O omega_k (w_k - wbar)^2,
            p = sum_O omega, wbar = sum_O omega w / p, B = sum_E omega g, C = sum_E omega g^2."""
            if not hasattr(self, "active_cell"):
                return super().normalized_parameters()
            w, om, act = self.mu_working, self.omega, self.active_cell
            om_a, om_e = om * act, om * (~act)
            p = om_a.sum(1, keepdim=True)
            wbar = (om_a * w).sum(1, keepdim=True) / p
            v = (om * self.base_sigma.square()).sum(1, keepdim=True) + (om_a * (w - wbar).square()).sum(1, keepdim=True)
            B = (om_e * self.anchor).sum(1, keepdim=True)
            C = (om_e * self.anchor.square()).sum(1, keepdim=True)
            scale = (v / (1 - C - B.square() / p)).clamp_min(1e-8).sqrt()
            center = wbar + scale * B / p
            mu = torch.where(act, (w - center) / scale, self.anchor)
            sigma = self.base_sigma / scale
            tau = (self.tau_working - center.squeeze(1)[self.meta_user_index]) / scale.squeeze(1)[self.meta_user_index]
            return mu, sigma, tau, center.squeeze(1), scale.squeeze(1)

        def action_parameters(self):
            """Return the action parameters that are estimated: constants c_s, context slopes psi_s, tab effects and beta_s.
            """
            # c_s = action_intercept[0]; action_intercept[1] and action_watch are not used
            return [self.action_intercept, self.action_beta, self.action_tab, self.action_utility]

        def action_context(self, b):
            """c_s + x_n' psi_s + tab_s[tab_n], (rows, S): everything in the action index except beta_s * U_n."""
            return self.action_intercept[0][None, :] + b["x_mean"] @ self.action_beta.T + reference(self.action_tab, b["tab"])

        def action_loglik(self, b):
            """Not used in this model: the action likelihood is integrated over utility inside row_terms."""
            raise NotImplementedError("utility-only actions are integrated inside row_terms")

        def row_terms(self, b, use_actions: bool = True, return_posterior: bool = False):
            """Compute each row's log joint density of (state, watch ratio, actions) and its log-likelihood.

            The state is high when U > tau. With actions, each state's term integrates the probit action likelihood over U
            restricted to that state's region. With `return_posterior`, the quadrature nodes and their posterior weights are
            returned too, for computing EU = E[U | watch ratio, actions].
            """
            mu_w = self.mu_working[b["user"], b["category"]]
            sigma_w = self.base_sigma[b["user"], b["category"]].clamp_min(base.MIN_UTILITY_SIGMA)
            tau_w = self.tau_working[b["meta"]]
            d = (mu_w - tau_w) / sigma_w          # same in working and normalized units
            log_pi = torch.stack([torch.special.log_ndtr(-d), torch.special.log_ndtr(d)], dim=1)
            mean, variance = self.measurement_moments(b)
            log_density = -0.5 * (math.log(2 * math.pi) + variance.log() + (b["y"][:, None] - mean).square() / variance)
            log_joint = log_pi + log_density
            out = {"measurement_mean": mean}
            if use_actions and self.n_actions > 0:
                mu_t, sigma_t, _, _, _ = self.normalized_parameters()
                mu_n, sigma_n = mu_t[b["user"], b["category"]], sigma_t[b["user"], b["category"]]
                eps0, eps1 = self.region_nodes(d)
                common = self.action_context(b)
                sign = (2 * b["action"] - 1)[:, None, :]
                mask = b["action_mask"][:, None, :]
                region_ll, node_post = [], []
                for eps in (eps0, eps1):
                    u = mu_n[:, None] + sigma_n[:, None] * eps                       # (rows, K)
                    eta = common[:, None, :] + u[:, :, None] * self.action_utility[None, None, :]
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

    return UtilityOnlyExpanded


# ----------------------------------------------------------------------------
# Setup helpers
# ----------------------------------------------------------------------------

def rows_per_unit_reliability(fixed: dict[str, np.ndarray]) -> float:
    """Return the number of structural rows per unit of anchor reliability (summed over user-category cells), used to
    rescale the anchor penalty to the expanded sample.
    """
    rho = np.maximum(fixed["shrinkage_weight"].astype(np.float64), base.MU_ANCHOR_RELIABILITY_FLOOR)
    return float(fixed["structural_positive_rows_by_user_category"].astype(np.float64).sum() / rho.sum())


def set_anchor_lambda(inp: dict[str, Any], log) -> dict[str, float]:
    """Keep each cell's prior worth as many rows as in the original fit (penalty is divided by sum rho)."""
    original, expanded = rows_per_unit_reliability(inp["old_fixed"]), rows_per_unit_reliability(inp["fixed"])
    lam = ORIGINAL_ANCHOR_LAMBDA * original / expanded
    base.MU_ANCHOR_LAMBDA = lam
    log(f"Anchor penalty: N/sum(rho) original {original:.2f}, expanded {expanded:.2f}; lambda_mu 0.05 -> {lam:.6f}")
    return {"rows_per_unit_rho_original": original, "rows_per_unit_rho_expanded": expanded, "mu_anchor_lambda": lam}


def build_start(inp: dict[str, Any], start_state: Path, data, device, n_nodes: int, log):
    """Model at the expanded state-version fit; one constant per action; beta = 0; action_watch fixed at 0."""
    import torch
    fixed, meta, spec = inp["fixed"], inp["meta"], inp["spec"]
    Model = model_class(n_nodes)
    model = Model(fixed, spec, meta["user_index"].to_numpy(np.int64), len(ACTIONS)).to(device)
    UA.load_init_state(model, start_state, ACTIONS, ACTIONS, 0.0, device)
    gbar = float(base.posterior_gamma(model, data, use_actions=False).mean())
    with torch.no_grad():
        c = (1 - gbar) * model.action_intercept[0] + gbar * model.action_intercept[1]
        model.action_intercept[0] = c
        model.action_intercept[1] = c
        model.action_watch.zero_()
        model.action_utility.zero_()
    model.action_watch.requires_grad_(False)
    log(f"Start from {start_state}; mean watch-only acceptance probability {gbar:.4f}; "
        "start constants c_s: " + ", ".join(f"{a} {float(v):+.3f}" for a, v in zip(ACTIONS, model.action_intercept[0])))
    return model, gbar


def cell_and_meta_counts(model, data):
    """Count rows per user-category cell and per meta-session, as float64 tensors."""
    import torch
    n_users, n_cat = model.mu_working.shape
    cell = data.tensors["user"].long() * n_cat + data.tensors["category"].long()
    cell_counts = torch.bincount(cell, minlength=n_users * n_cat).reshape(n_users, n_cat).double()
    meta_counts = torch.bincount(data.tensors["meta"].long(), minlength=model.tau_working.shape[0]).double()
    return cell_counts, meta_counts


def precondition(model, cell_counts, meta_counts) -> None:
    """Rescale the working coordinates of mu and tau by the square root of rows per cell or meta-session (better
    conditioning for L-BFGS), checking that the utilities themselves do not change.
    """
    import torch
    n_rows = float(cell_counts.sum())
    before = model.mu_working.detach().clone()
    model.set_scales(torch.sqrt(n_rows / cell_counts.clamp_min(base.PRECONDITION_MIN_ROWS)).float(),
                     torch.sqrt(n_rows / meta_counts.clamp_min(base.PRECONDITION_MIN_ROWS)).float())
    if (model.mu_working - before).abs().max() > 1e-4 * (1 + before.abs().max()):
        raise AssertionError("Preconditioning changed the working utilities")


def set_empty_cells(model, empty) -> dict[str, float]:
    """Empty cells (no structural rows) are fixed at the anchor inside normalized_parameters (closed form)."""
    import torch
    with torch.no_grad():
        mu0, _, _, _, _ = model.normalized_parameters()
        before = float((mu0 - model.anchor)[empty].abs().max()) if bool(empty.any()) else 0.0
        model.register_buffer("active_cell", (~empty).to(model.anchor.device))
        om = model.omega
        p = (om * model.active_cell).sum(1)
        B = (om * (~model.active_cell) * model.anchor).sum(1)
        C = (om * (~model.active_cell) * model.anchor.square()).sum(1)
        if bool((p <= 0).any()):
            raise AssertionError("a user has no normalization weight on cells with rows")
        den = 1 - C - B.square() / p
        if bool((den <= 0.05).any()):
            raise AssertionError(f"normalization denominator too small: {float(den.min())}")
        mu1, _, _, _, _ = model.normalized_parameters()
        after = float((mu1 - model.anchor)[empty].abs().max()) if bool(empty.any()) else 0.0
    return {"empty_cells": int(empty.sum()), "max_abs_normalized_minus_anchor_before": before,
            "max_abs_normalized_minus_anchor_after": after, "min_normalization_denominator": float(den.min()),
            "max_empty_omega_mass": float((om * (~model.active_cell)).sum(1).max())}


def empty_cell_deviation(model, empty) -> float:
    """Return the largest absolute gap between normalized mu and its anchor over cells with no rows (0 if none)."""
    import torch
    with torch.no_grad():
        mu, _, _, _, _ = model.normalized_parameters()
        return float((mu - model.anchor)[empty].abs().max()) if bool(empty.any()) else 0.0


def equivalence_check(model, data, n_chunks: int = 1) -> float:
    """beta = 0: the utility-only row likelihood must equal the state model's with c_0s = c_1s = c_s and r_s = 0."""
    import torch
    if float(model.action_utility.abs().max()) != 0.0 or float(model.action_watch.abs().max()) != 0.0:
        raise AssertionError("equivalence check needs beta = 0 and action_watch = 0")
    if float((model.action_intercept[0] - model.action_intercept[1]).abs().max()) != 0.0:
        raise AssertionError("equivalence check needs equal intercepts")
    State = E.fast_model_class()
    ref = State.__new__(State)
    ref.__dict__ = model.__dict__          # same parameters and buffers, state-model methods
    worst = 0.0
    with torch.no_grad():
        for i, (_, _, b) in enumerate(data.chunks()):
            if i >= n_chunks:
                break
            a = model.row_terms(b, use_actions=True)["log_likelihood"]
            r = State.row_terms(ref, b, use_actions=True)["log_likelihood"]
            worst = max(worst, float((a - r).abs().max()))
    return worst


def export_action_parameters(model, spec, out_root: Path) -> dict[str, Any]:
    """Write the fitted action equations (constants, utility coefficients, context coefficients, tab effects) to
    action_parameters.json and return them.
    """
    p = {
        "equation": "P(a_s = 1 | U, x) = Phi(c_s + beta_s * U + x_mean' psi_s + tab_s[tab])  (probit); U normalized utility",
        "actions": ACTIONS,
        "constant_c": dict(zip(ACTIONS, model.action_intercept[0].detach().cpu().tolist())),
        "utility_coefficient_beta": dict(zip(ACTIONS, model.action_utility.detach().cpu().tolist())),
        "context_coefficients_psi": {a: v for a, v in zip(ACTIONS, model.action_beta.detach().cpu().tolist())},
        "context_feature_names": spec["mean_numeric_active"],
        "tab_effects": {a: v for a, v in zip(ACTIONS, model.action_tab.detach().cpu().tolist())},
    }
    base.write_json(out_root / "action_parameters.json", p)
    return p


# ----------------------------------------------------------------------------
# Check (CPU)
# ----------------------------------------------------------------------------

def hand_rows(md, b, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log L_n and E[U_n | y_n, a_n] by direct integration on a fine grid (float64), independent of the quadrature."""
    import torch
    with torch.no_grad():
        mu_t, sigma_t, _, _, _ = md.normalized_parameters()
        mean, var = md.measurement_moments(b)
        y = b["y"]
        dens = torch.exp(-0.5 * (y[:, None] - mean).square() / var) / torch.sqrt(2 * math.pi * var)   # (n, 2)
        common = (md.action_intercept[0][None, :] + b["x_mean"] @ md.action_beta.T
                  + torch.nn.functional.pad(md.action_tab, (1, 0))[:, b["tab"]].T)                 # plain indexing
        grid = torch.linspace(-12.0, 12.0, 480001, dtype=torch.float64)
        h = float(grid[1] - grid[0])
        phi = torch.exp(-0.5 * grid.square()) / math.sqrt(2 * math.pi)
        out_ll, out_eu = [], []
        for r in rows:
            u_i, k_i, g_i = int(b["user"][r]), int(b["category"][r]), int(b["meta"][r])
            mu, sg = float(mu_t[u_i, k_i]), float(sigma_t[u_i, k_i])
            d = float((md.mu_working[u_i, k_i] - md.tau_working[g_i]) / md.base_sigma[u_i, k_i].clamp_min(base.MIN_UTILITY_SIGMA))
            u = mu + sg * grid
            prod = torch.ones_like(grid)
            for s in range(len(ACTIONS)):
                if float(b["action_mask"][r, s]) == 0:
                    continue
                p1 = torch.special.ndtr(common[r, s] + md.action_utility[s] * u)
                prod = prod * (p1 if float(b["action"][r, s]) == 1 else 1 - p1)
            w = torch.full_like(grid, h)
            w[0] = w[-1] = h / 2
            upper = grid >= -d
            g = phi * prod * w
            i0, i1 = float(g[~upper].sum()), float(g[upper].sum())
            m0, m1 = float((g * u)[~upper].sum()), float((g * u)[upper].sum())
            L = float(dens[r, 0]) * i0 + float(dens[r, 1]) * i1
            out_ll.append(math.log(L))
            out_eu.append((float(dens[r, 0]) * m0 + float(dens[r, 1]) * m1) / L)
    return np.array(out_ll), np.array(out_eu)


def run_check(args) -> dict[str, Any]:
    """Run the pre-fit checks on a random subset of users and write the results.

    Checks: (1) with beta = 0 the likelihood equals the state model's; (2) the quadrature log-likelihood and EU match a
    float64 hand integration; (3) gradients match finite differences; (4) cells with no rows stay at their anchor; and
    (5) a short warm-up, joint step and label export run end to end.
    """
    import torch
    torch.manual_seed(0)
    processed, out_root = Path(args.processed_root), Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = E.make_logger(out_root / "check_log.txt")
    inp = E.read_inputs(processed, Path(args.old_processed_root), Path(args.init_dir))
    lam = set_anchor_lambda(inp, log)
    rng = np.random.default_rng(20261205)
    flags = np.zeros(len(inp["fixed"]["user_ids"]), dtype=bool)
    flags[rng.choice(len(flags), args.check_users, replace=False)] = True
    full_empty = inp["fixed"]["structural_positive_rows_by_user_category"] == 0
    empty_mass = (inp["fixed"]["normalization_weight"] * full_empty).sum(1)
    flags[np.argsort(-empty_mass)[:10]] = True   # users whose normalization rests mostly on empty cells (incl. 8173)
    flags[8173] = True
    cpu = torch.device("cpu")
    data = E.load_to_device(processed, inp["spec"], inp["manifest"]["part_names"], cpu, 100_000,
                            max_parts=args.max_parts, keep_user_flags=flags)
    log(f"{args.check_users} random users, {data.n:,} rows")
    model, gbar = build_start(inp, Path(args.start_state), data, cpu, args.nodes, log)
    res: dict[str, Any] = {"anchor": lam, "rows": data.n, "gbar": gbar}

    # 1. beta = 0 equivalence with the state model (all chunks)
    res["equivalence_max_abs_diff"] = equivalence_check(model, data, n_chunks=10**9)
    log(f"1. beta = 0 vs state model with equal intercepts and r = 0: max |log L diff| = {res['equivalence_max_abs_diff']:.2e}")

    # nonzero action parameters for the remaining checks (the smoke-test betas)
    smoke = base.read_json(Path(args.smoke_summary))
    with torch.no_grad():
        for j, a in enumerate(ACTIONS):
            model.action_utility[j] = float(smoke["beta"][a])
            model.action_intercept[0, j] = float(smoke["constant"][a])
            model.action_intercept[1, j] = float(smoke["constant"][a])

    # 2. hand integration (float64) for rows with actions and rows without; 8 and 16 nodes
    has = torch.nonzero((data.tensors["action"] * data.tensors["action_mask"]).sum(1) > 0).squeeze(1).numpy()
    pick = np.concatenate([rng.choice(has, 12, replace=False), rng.choice(data.n, 6, replace=False)])
    b64 = {k: v[torch.as_tensor(pick)] for k, v in data.tensors.items()}
    for k in base.RowData.INDEX_KEYS:
        b64[k] = b64[k].long()
    for k in ["y", "x_mean", "x_var", "action", "action_mask"]:
        b64[k] = b64[k].double()
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("quad_")}
    hand, md64 = None, None
    for nodes in (args.nodes, 8):
        md = model_class(nodes)(inp["fixed"], inp["spec"], inp["meta"]["user_index"].to_numpy(np.int64), len(ACTIONS)).double()
        missing, unexpected = md.load_state_dict({k: (v.double() if v.is_floating_point() else v) for k, v in state.items()}, strict=False)
        if unexpected or any(not k.startswith("quad_") for k in missing):
            raise AssertionError(f"float64 copy mismatch: missing={missing}, unexpected={unexpected}")
        if nodes == args.nodes:
            md64 = md
        if hand is None:
            hand = hand_rows(md, b64, np.arange(len(pick)))
        with torch.no_grad():
            code_ll = md.row_terms(b64)["log_likelihood"].numpy()
            code_eu = UA.posterior_utility(md, b64)["eu"].numpy()
        res[f"hand_{nodes}_nodes"] = {"max_abs_logL_diff": float(np.abs(code_ll - hand[0]).max()),
                                      "max_abs_EU_diff": float(np.abs(code_eu - hand[1]).max()),
                                      "max_abs_EU_diff_rows_with_actions": float(np.abs(code_eu - hand[1])[:12].max())}
        log(f"2. hand integration vs code, {nodes} nodes per region: {res[f'hand_{nodes}_nodes']}")

    # 3. finite-difference gradients of the penalized objective (float64, 3,000 rows)
    sub = torch.as_tensor(rng.choice(data.n, 3000, replace=False))
    d64 = base.RowData.__new__(base.RowData)
    d64.tensors = {k: (v[sub].double() if v.is_floating_point() else v[sub]) for k, v in data.tensors.items()}
    d64.n, d64.chunk_rows = 3000, 1000
    md64.zero_grad()
    base.observed_objective(md64, d64, use_actions=True, backward=True)
    u0, k0, g0 = int(d64.tensors["user"][0]), int(d64.tensors["category"][0]), int(d64.tensors["meta"][0])
    checks = [("action_utility", (0,)), ("action_utility", (5,)), ("action_intercept", (0, 0)), ("action_beta", (1, 3)),
              ("action_tab", (0, 0)), ("mu_free", (u0, k0)), ("tau_free", (g0,)), ("mean_beta", (1, 5)), ("logvar_beta", (0, 1))]
    fd = {}
    for name, ix in checks:
        p = getattr(md64, name)
        auto = float(p.grad[ix])
        hh = 1e-6 * max(1.0, abs(float(p[ix])))
        with torch.no_grad():
            p[ix] += hh
        fp = base.observed_objective(md64, d64, use_actions=True)["penalized_objective"]
        with torch.no_grad():
            p[ix] -= 2 * hh
        fm = base.observed_objective(md64, d64, use_actions=True)["penalized_objective"]
        with torch.no_grad():
            p[ix] += hh
        num = (fp - fm) / (2 * hh)
        fd[f"{name}{ix}"] = {"autograd": auto, "finite_difference": num, "rel_diff": abs(num - auto) / max(abs(num), 1e-12)}
    res["finite_difference"] = fd
    res["finite_difference_worst"] = max(v["rel_diff"] for k, v in fd.items() if abs(v["finite_difference"]) > 1e-9)
    log("3. finite differences: " + "; ".join(f"{k} rel {v['rel_diff']:.1e}" for k, v in fd.items()))

    # 4. empty cells (no rows in the full sample) fixed at the anchor; stability over 3 outer steps
    cell_counts, meta_counts = cell_and_meta_counts(model, data)
    precondition(model, cell_counts, meta_counts)
    empty = torch.as_tensor(full_empty)
    res["empty_cells"] = set_empty_cells(model, empty)
    model.project_normalized_thresholds()
    before = model.mu_working.detach().clone()
    hist = base.fit_joint(model, data, 3, 5, 1e-7, 3, log, lambda s, m: None)
    moved = (model.mu_working.detach() - before).abs()
    res["empty_cells"]["max_move_nonempty"] = float(moved[~empty].max())
    res["empty_cells"]["after_fit_max_abs_normalized_minus_anchor"] = empty_cell_deviation(model, empty)
    with torch.no_grad():
        res["stability"] = {"objectives": [h["penalized_objective"] for h in hist],
                            "max_abs_normalized_mu": float(model.normalized_parameters()[0].abs().max())}
    log(f"4. empty cells: {res['empty_cells']}")

    # 5. end-to-end: warm-up, one joint step, export a slice
    res["warmup"] = UA.fit_action_warmup(model, data, 3, log)
    model.action_watch.requires_grad_(False)  # the warm-up re-enables every parameter it froze
    hist = base.fit_joint(model, data, 1, 2, 1e-7, 3, log, lambda s, m: None)
    res["mini_fit_final"] = hist[-1]["penalized_objective"]
    base.export_parameters(model, inp["fixed"], inp["meta"], ACTIONS, out_root)
    export_action_parameters(model, inp["spec"], out_root)
    res["export"] = UA.export_labels(model, processed, inp["spec"], ACTIONS, inp["manifest"]["part_names"], out_root, cpu,
                                     100_000, max_parts=1, max_rows_per_part=50_000, log=log)
    lab = pd.read_parquet(out_root / "eu_labels" / inp["manifest"]["part_names"][0])
    res["export_columns"] = list(lab.columns)
    res["export_finite"] = bool(np.isfinite(lab.select_dtypes("number").to_numpy(np.float64)).all())
    log(f"5. end-to-end mini fit and export: {res['export']}")

    res["ok"] = bool(res["equivalence_max_abs_diff"] < 1e-4
                     and res[f"hand_{args.nodes}_nodes"]["max_abs_logL_diff"] < 1e-4
                     and res[f"hand_{args.nodes}_nodes"]["max_abs_EU_diff"] < 2e-3
                     and res["finite_difference_worst"] < 1e-4
                     and res["empty_cells"]["after_fit_max_abs_normalized_minus_anchor"] < 1e-5 and res["empty_cells"]["max_move_nonempty"] > 0
                     and res["stability"]["objectives"][-1] <= res["stability"]["objectives"][0]
                     and res["stability"]["max_abs_normalized_mu"] < 20
                     and res["empty_cells"]["max_abs_normalized_minus_anchor_after"] < 1e-4
                     and res["export_finite"])
    base.write_json(out_root / "check_result.json", res)
    log(f"CHECK {'PASSED' if res['ok'] else 'FAILED'}")
    return res


# ----------------------------------------------------------------------------
# Bench (GPU)
# ----------------------------------------------------------------------------

def run_bench(args) -> dict[str, Any]:
    """Time one objective-and-gradient evaluation on GPU for a subset of rows and project the time for the full sample.
    """
    import torch
    processed, out_root = Path(args.processed_root), Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = E.make_logger(out_root / "bench_log.txt")
    inp = E.read_inputs(processed, Path(args.old_processed_root), Path(args.init_dir))
    set_anchor_lambda(inp, log)
    dev = torch.device("cuda")
    data = E.load_to_device(processed, inp["spec"], inp["manifest"]["part_names"], dev, args.chunk_rows, max_parts=args.max_parts)
    total_rows = int(sum(int(p["written_rows"]) for p in inp["manifest"]["parts"]))
    log(f"bench rows {data.n:,} of {total_rows:,}")
    res = {"rows": data.n, "total_rows": total_rows}
    for nodes in (args.nodes, 8):
        model, _ = build_start(inp, Path(args.start_state), data, dev, nodes, log)
        with torch.no_grad():
            model.action_utility.fill_(0.3)
        for chunk in (2_000_000, 4_000_000):
            data.chunk_rows = chunk
            torch.cuda.reset_peak_memory_stats()
            base.observed_objective(model, data, use_actions=True, backward=True)   # warm
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(2):
                model.zero_grad()
                base.observed_objective(model, data, use_actions=True, backward=True)
            torch.cuda.synchronize()
            sec = (time.time() - t) / 2
            key = f"nodes{nodes}_chunk{chunk}"
            res[key] = {"seconds": sec, "projected_full_eval_seconds": sec * total_rows / data.n,
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            log(f"{key}: {res[key]}")
        del model
        torch.cuda.empty_cache()
    base.write_json(out_root / "bench_result.json", res)
    return res


# ----------------------------------------------------------------------------
# Fit (GPU)
# ----------------------------------------------------------------------------

def run_fit(args) -> dict[str, Any]:
    """Fit the utility-only model on the expanded sample (action warm-up, then joint L-BFGS) and export EU labels.

    Checkpoints every outer step and reports every 5 steps how much EU moved on 2M probe rows.
    """
    import torch
    torch.manual_seed(20261205)
    processed, out_root = Path(args.processed_root), Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = E.make_logger(out_root / "fit_log.txt")
    device = base.resolve_device(args.device)
    inp = E.read_inputs(processed, Path(args.old_processed_root), Path(args.init_dir))
    anchor = set_anchor_lambda(inp, log)
    config = {"run_name": RUN_NAME, "actions": ACTIONS, "device": str(device), "nodes": args.nodes, "chunk_rows": args.chunk_rows,
              "warmup_iter": args.warmup_iter, "outer_steps": args.outer_steps, "inner_iter": args.inner_iter,
              "rel_tol": args.rel_tol, "patience": args.patience, "max_fit_minutes": args.max_fit_minutes,
              "start_state": args.start_state, "start_state_sha256": base.sha256_file(Path(args.start_state)),
              "code_sha256": {Path(m.__file__).name: base.sha256_file(Path(m.__file__)) for m in (sys.modules[__name__], E, UA, base)},
              "anchor": anchor, "measurement_ridge_lambda": base.MEASUREMENT_RIDGE_LAMBDA, "action_ridge_lambda": base.ACTION_RIDGE_LAMBDA,
              "max_parts": args.max_parts}
    base.write_json(out_root / "fit_config.json", config)
    t0 = time.time()
    data = E.load_to_device(processed, inp["spec"], inp["manifest"]["part_names"], device, args.chunk_rows, max_parts=args.max_parts)
    log(f"Loaded {data.n:,} rows in {time.time() - t0:.0f}s")
    model, gbar = build_start(inp, Path(args.start_state), data, device, args.nodes, log)
    cell_counts, meta_counts = cell_and_meta_counts(model, data)
    if args.max_parts is None:
        fixed_counts = torch.as_tensor(inp["fixed"]["structural_positive_rows_by_user_category"], dtype=torch.float64, device=device)
        if not torch.equal(cell_counts, fixed_counts):
            raise AssertionError("row counts per cell differ from the fixed inputs")
    precondition(model, cell_counts, meta_counts)
    results: dict[str, Any] = {"config": config, "rows": data.n, "gbar": gbar}
    results["equivalence_max_abs_diff"] = equivalence_check(model, data, n_chunks=2)
    log(f"beta = 0 equivalence with the state model (first 2 chunks): max |log L diff| {results['equivalence_max_abs_diff']:.2e}")
    if results["equivalence_max_abs_diff"] > 1e-4:
        raise AssertionError("utility-only likelihood at beta = 0 does not match the state model")
    empty = cell_counts == 0
    results["empty_cells"] = set_empty_cells(model, empty)
    model.project_normalized_thresholds()  # anchoring moves center/scale; start from a feasible point
    log(f"Empty cells fixed at the anchor: {results['empty_cells']}")
    results["start"] = base.observed_objective(model, data, use_actions=True)
    log(f"Start (beta = 0): mean NLL {results['start']['mean_negative_log_likelihood']:.6f}, penalized {results['start']['penalized_objective']:.6f}")
    results["action_warmup"] = UA.fit_action_warmup(model, data, args.warmup_iter, log)
    model.action_watch.requires_grad_(False)  # the warm-up re-enables every parameter it froze
    log("After warm-up, beta: " + ", ".join(f"{a} {float(b):+.4f}" for a, b in zip(ACTIONS, model.action_utility.detach().cpu())))

    probe = {k: v[: min(2_000_000, data.n)] for k, v in data.tensors.items()}
    for k in base.RowData.INDEX_KEYS:
        probe[k] = probe[k].long()

    def probe_eu():
        """Return the current posterior EU of the probe rows."""
        with torch.no_grad():
            return UA.posterior_utility(model, probe)["eu"].detach().clone()

    last = {"eu": probe_eu()}

    def checkpoint(step: int, metrics: dict[str, float]) -> None:
        """Save the parameters and metrics; every 5 steps also log how far EU on the probe rows moved since the last probe.
        """
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "outer_step": step,
                    "evaluation": metrics, "config": config}, out_root / "latest_checkpoint.pt")
        if step % 5 == 0:
            eu = probe_eu()
            diff = (eu - last["eu"]).abs()
            log(f"  step {step}: EU on 2M probe rows moved by mean {float(diff.mean()):.5f}, max {float(diff.max()):.4f} since the last probe; "
                "beta " + ", ".join(f"{a} {float(b):+.4f}" for a, b in zip(ACTIONS, model.action_utility.detach().cpu())))
            last["eu"] = eu
        if args.commit_fn is not None:
            args.commit_fn()

    history = base.fit_joint(model, data, args.outer_steps, args.inner_iter, args.rel_tol, args.patience, log, checkpoint,
                             max_minutes=args.max_fit_minutes)
    pd.DataFrame(history).to_csv(out_root / "objective_history.csv", index=False)
    results["history_final"] = history[-1]
    results["threshold_projection_max_excess"] = model.project_normalized_thresholds()
    final = base.observed_objective(model, data, use_actions=True)
    results["final"] = final
    results["empty_cells"]["final_max_abs_normalized_minus_anchor"] = empty_cell_deviation(model, empty)
    if final["mean_state1_minus_state0_measurement_mean"] <= 0:
        raise AssertionError("State orientation flipped")
    log(f"Final penalized objective {final['penalized_objective']:.8f}; mean NLL {final['mean_negative_log_likelihood']:.6f}; beta: "
        + ", ".join(f"{a} {float(b):+.4f}" for a, b in zip(ACTIONS, model.action_utility.detach().cpu())))
    del data, probe, last
    if device.type == "cuda":
        torch.cuda.empty_cache()
    base.export_parameters(model, inp["fixed"], inp["meta"], ACTIONS, out_root)
    results["action_parameters"] = export_action_parameters(model, inp["spec"], out_root)
    results["export"] = UA.export_labels(model, processed, inp["spec"], ACTIONS, inp["manifest"]["part_names"], out_root, device,
                                         args.chunk_rows, args.max_parts, None, log)
    results["seconds"] = time.time() - t0
    results["status"] = "complete"
    base.write_json(out_root / "run_summary.json", results)
    log(f"Done in {results['seconds'] / 60:.1f} min -> {out_root}")
    return results


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser (stages check, bench and fit, plus input, output and tuning options)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["check", "bench", "fit"])
    p.add_argument("--processed-root", required=True)
    p.add_argument("--old-processed-root", required=True)
    p.add_argument("--init-dir", required=True, help="original actions fit (run_summary.json), read by the input checks")
    p.add_argument("--start-state", required=True, help="final_state_dict.pt of the expanded state-version fit")
    p.add_argument("--output-root", required=True)
    p.add_argument("--smoke-summary", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--nodes", type=int, default=UA.DEFAULT_NODES)
    p.add_argument("--chunk-rows", type=int, default=2_000_000)
    p.add_argument("--warmup-iter", type=int, default=30)
    p.add_argument("--outer-steps", type=int, default=80)
    p.add_argument("--inner-iter", type=int, default=20)
    p.add_argument("--rel-tol", type=float, default=1e-7)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-fit-minutes", type=float, default=150.0)
    p.add_argument("--max-parts", type=int, default=None)
    p.add_argument("--check-users", type=int, default=200)
    return p


def main() -> None:
    """Command-line entry point: run the chosen stage."""
    a = parser().parse_args()
    a.commit_fn = None
    {"check": run_check, "bench": run_bench, "fit": run_fit}[a.stage](a)


if __name__ == "__main__":
    main()

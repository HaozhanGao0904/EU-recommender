"""Smoke test: action equations with utility and context only (no state intercepts, no watch ratio), expanded sample.

P(a_ns = 1 | U_n, x_n) = Phi(c_s + beta_s * U_n + x_n' psi_s + tab_s[tab_n]),  U_n = mu_ik + sigma_ik * eps_n
c_s: one constant per action (same in both states); beta_s: utility coefficient; x_n: the 22 standardized context
features of the action equations; no ystd term. Watching link and selection unchanged.
Structural parameters (mu, sigma, tau, watching link) are held at the expanded state-version fit; only the action
parameters are fit (L-BFGS) on a random subset of users. The question: the sign of beta_s.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))  # repo root
sys.path.insert(0, str(ROOT / "python_code_KuaiRand_full"))
import kuairand_structural_eu_actions_expanded as E   # patches base: expanded labels, frozen levels
import kuairand_structural_eu_utility_actions as UA
base = E.base
torch.manual_seed(0)
SHADOW = ROOT / "overnight_runner/root/processed_data_KuaiRand"
FIT = ROOT / "processed_data_KuaiRand/kuairand_structural_eu_actions_expanded_v1"
OUT = FIT / "smoke_utility_only_actions"
OUT.mkdir(exist_ok=True)
N_USERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ACTIONS = UA.ALL_ACTIONS


def log(m):
    """Print a time-stamped message and append it to the run's log.txt."""
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as h:
        h.write(line + "\n")


Parent = UA.build_model_class(UA.DEFAULT_NODES)


class UtilityOnly(Parent):
    """Same quadrature over U; action index c_s + beta_s U + x'psi_s + tab_s (action_intercept[0] = c_s)."""

    def row_terms(self, b, use_actions=True, return_posterior=False):
        """Per-row log joint over the two states for batch `b`: selection and watch-ratio terms, plus (if use_actions) the
        action likelihood integrated over U by quadrature, with the utility-only action index; optionally the node posteriors.
        """
        F = torch.nn.functional
        mu_w = self.mu_working[b["user"], b["category"]]
        sigma_w = self.base_sigma[b["user"], b["category"]].clamp_min(base.MIN_UTILITY_SIGMA)
        tau_w = self.tau_working[b["meta"]]
        d = (mu_w - tau_w) / sigma_w
        log_pi = torch.stack([torch.special.log_ndtr(-d), torch.special.log_ndtr(d)], dim=1)
        mean, variance = self.measurement_moments(b)
        log_density = -0.5 * (math.log(2 * math.pi) + variance.log() + (b["y"][:, None] - mean).square() / variance)
        log_joint = log_pi + log_density
        out = {"measurement_mean": mean}
        if use_actions:
            mu_t, sigma_t, _, _, _ = self.normalized_parameters()
            mu_n, sigma_n = mu_t[b["user"], b["category"]], sigma_t[b["user"], b["category"]]
            eps0, eps1 = self.region_nodes(d)
            common = b["x_mean"] @ self.action_beta.T + F.pad(self.action_tab, (1, 0))[:, b["tab"]].T + self.action_intercept[0][None, :]
            sign = (2 * b["action"] - 1)[:, None, :]
            mask = b["action_mask"][:, None, :]
            region_ll, node_post = [], []
            for eps in (eps0, eps1):
                u = mu_n[:, None] + sigma_n[:, None] * eps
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


inp = E.read_inputs(SHADOW, ROOT / "processed_data_KuaiRand", ROOT / "processed_data_KuaiRand/kuairand_structural_eu_actions_v1/actions")
fixed, meta, spec = inp["fixed"], inp["meta"], inp["spec"]
rng = np.random.default_rng(20261205)
flags = np.zeros(len(fixed["user_ids"]), bool)
flags[rng.choice(len(flags), N_USERS, replace=False)] = True
t0 = time.time()
data = E.load_to_device(SHADOW, spec, inp["manifest"]["part_names"], torch.device("cpu"), 200_000, keep_user_flags=flags)
log(f"{N_USERS} random users, {data.n:,} rows loaded in {time.time() - t0:.0f}s; action rates "
    + ", ".join(f"{a} {float(r):.4f}" for a, r in zip(ACTIONS, (data.tensors['action'] * data.tensors['action_mask']).sum(0) / data.tensors['action_mask'].sum(0))))
model = UtilityOnly(fixed, spec, meta["user_index"].to_numpy(np.int64), len(ACTIONS))
UA.load_init_state(model, FIT / "final_state_dict.pt", ACTIONS, ACTIONS, 4.8e-4, "cpu")
gamma_bar = 0.295
with torch.no_grad():
    c0, c1 = model.action_intercept[0].clone(), model.action_intercept[1].clone()
    model.action_intercept[0] = (1 - gamma_bar) * c0 + gamma_bar * c1  # one constant per action, shared by both states
    model.action_intercept[1] = model.action_intercept[0]
    model.action_watch.zero_()
model.action_watch.requires_grad_(False)
start = base.observed_objective(model, data, use_actions=True)
log(f"start (beta = 0): mean NLL {start['mean_negative_log_likelihood']:.6f}")
res = UA.fit_action_warmup(model, data, 40, log)
beta = dict(zip(ACTIONS, model.action_utility.detach().tolist()))
cst = dict(zip(ACTIONS, model.action_intercept[0].detach().tolist()))
log("beta (utility coefficient): " + ", ".join(f"{a} {b:+.4f}" for a, b in beta.items()))
log("constant c: " + ", ".join(f"{a} {b:+.3f}" for a, b in cst.items()))
# finite-difference curvature of the profile in each beta -> rough standard error
model.action_utility.requires_grad_(True)
se = {}
with torch.no_grad():
    for j, a in enumerate(ACTIONS):
        h = 0.02
        f0 = base.observed_objective(model, data, use_actions=True)["penalized_objective"]
        model.action_utility[j] += h; fp = base.observed_objective(model, data, use_actions=True)["penalized_objective"]
        model.action_utility[j] -= 2 * h; fm = base.observed_objective(model, data, use_actions=True)["penalized_objective"]
        model.action_utility[j] += h
        curv = (fp + fm - 2 * f0) / h ** 2 * data.n  # second derivative of the total negative log likelihood
        se[a] = float(1 / math.sqrt(curv)) if curv > 0 else float("nan")
log("rough standard errors (other parameters held fixed): " + ", ".join(f"{a} {s:.4f}" for a, s in se.items()))
# how EU moves on liked rows
with torch.no_grad():
    eu, euw, like = [], [], []
    for _, _, b in data.chunks():
        p = UA.posterior_utility(model, b)
        eu.append(p["eu"]); euw.append(p["eu_w"]); like.append(b["action"][:, 0])
    eu, euw, like = torch.cat(eu).numpy(), torch.cat(euw).numpy(), torch.cat(like).numpy()
diff = eu - euw
summary = {"users": N_USERS, "rows": data.n, "beta": beta, "rough_se_beta": se, "constant": cst, "warmup": res,
           "start_mean_nll": start["mean_negative_log_likelihood"],
           "EU_minus_watch_only_liked_rows": float(diff[like == 1].mean()), "EU_minus_watch_only_other_rows": float(diff[like == 0].mean()),
           "liked_rows": int(like.sum())}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
log(f"EU minus watch-only EU: liked rows {summary['EU_minus_watch_only_liked_rows']:+.3f}, other rows {summary['EU_minus_watch_only_other_rows']:+.4f} ({int(like.sum()):,} liked rows)")
log(f"done in {(time.time() - t0) / 60:.1f} min")

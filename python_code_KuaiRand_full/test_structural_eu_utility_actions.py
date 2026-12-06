"""Numerical checks for kuairand_structural_eu_utility_actions.py (CPU, small data).

1. Reduction: with beta = 0 and hate masked, the row log likelihood and EU equal the
   state-only actions model's at the same parameters.
2. Quadrature accuracy: with beta far from zero, 8 / 12 / 24 nodes against 400 nodes.
3. Gradients: autograd against central finite differences (float64).
4. Timing: one objective + gradient evaluation, state-only model vs this model.

Usage: KUAIRAND_PROCESSED_ROOT=<processed_data_KuaiRand> python test_structural_eu_utility_actions.py
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuairand_structural_eu_actions as base  # noqa: E402
import kuairand_structural_eu_utility_actions as ua  # noqa: E402

P = Path(os.environ["KUAIRAND_PROCESSED_ROOT"]) if os.environ.get("KUAIRAND_PROCESSED_ROOT") else base.locate_project_root() / "processed_data_KuaiRand"
prep = P / base.PREP_DIRNAME
spec = base.read_json(prep / "measurement_feature_spec.json")
fixed = dict(np.load(prep / "structural_fixed_inputs.npz"))
meta = pd.read_parquet(prep / "meta_sessions.parquet").sort_values("meta_session_index").reset_index(drop=True)
names = base.read_json(prep / "preparation_manifest.json")["part_names"]
init_dir = P / ua.INIT_RUN
init_actions = base.read_json(init_dir / "run_summary.json")["config"]["actions"]
ACTIONS = ua.ALL_ACTIONS
assert ACTIONS[:5] == init_actions, (ACTIONS, init_actions)
arrays = base.load_rows(P, spec, ACTIONS, names[:1], max_rows_per_part=200_000)
meta_user = meta["user_index"].to_numpy(np.int64)


def new_model(nodes, dtype=torch.float32):
    """Build the utility-actions model with `nodes` quadrature nodes, initialized from the state-only actions fit."""
    m = ua.build_model_class(nodes)(fixed, spec, meta_user, len(ACTIONS))
    ua.load_init_state(m, init_dir / "final_state_dict.pt", init_actions, ACTIONS, 3e-4, "cpu")
    with torch.no_grad():
        m.y_center.fill_(float(arrays["y"].mean())); m.y_scale.fill_(float(arrays["y"].std()))
    return m.to(dtype)


def old_model(dtype=torch.float32):
    """Build the state-only actions model and load its fitted state, for comparison."""
    m = base.build_model_class()(fixed, spec, meta_user, len(init_actions))
    s = torch.load(init_dir / "final_state_dict.pt", map_location="cpu", weights_only=False)
    mu, tau = s.pop("mu_working"), s.pop("tau_working")
    for k in ["mu_free", "tau_free", "mu_scale", "tau_scale"]:
        s.pop(k)
    m.load_state_dict(s, strict=False)
    m.set_working(mu, tau)
    with torch.no_grad():
        m.y_center.fill_(float(arrays["y"].mean())); m.y_scale.fill_(float(arrays["y"].std()))
    return m.to(dtype)


def batch(n, dtype=torch.float32, drop_hate=False, five=False):
    """Return the first `n` rows as a model batch; optionally mask the hate action or keep only five actions."""
    b = {k: torch.as_tensor(v[:n]) for k, v in arrays.items()}
    for k in base.RowData.INDEX_KEYS:
        b[k] = b[k].long()
    for k in ["y", "x_mean", "x_var", "action", "action_mask"]:
        b[k] = b[k].to(dtype)
    if five:
        b["action"], b["action_mask"] = b["action"][:, :5].contiguous(), b["action_mask"][:, :5].contiguous()
    elif drop_hate:
        b["action_mask"] = b["action_mask"].clone(); b["action_mask"][:, 5] = 0
    return b


def old_eu(m, b):
    """EU of the state-only model: mixes the truncated-normal means of U above and below tau with the posterior state
    probabilities.
    """
    g = torch.softmax(m.row_terms(b, use_actions=True)["log_joint"], 1)[:, 1]
    mu_t, sigma_t, tau_t, _, _ = m.normalized_parameters()
    mu, sg, tau = mu_t[b["user"], b["category"]], sigma_t[b["user"], b["category"]], tau_t[b["meta"]]
    a = (tau - mu) / sg
    lp = -0.5 * (math.log(2 * math.pi) + a.square())
    hi = mu + sg * base.inverse_mills(lp, torch.special.log_ndtr(-a))
    lo = mu - sg * base.inverse_mills(lp, torch.special.log_ndtr(a))
    return g * hi + (1 - g) * lo


torch.set_grad_enabled(False)
print(f"rows {len(arrays['y']):,}; action rates", dict(zip(ACTIONS, arrays["action"].mean(0).round(5))))

# 1. Reduction to the state-only model at beta = 0
for dtype in (torch.float32, torch.float64):
    mo, mn = old_model(dtype), new_model(12, dtype)
    bo, bn = batch(200_000, dtype, five=True), batch(200_000, dtype, drop_hate=True)
    lo, ln = mo.row_terms(bo)["log_likelihood"], mn.row_terms(bn)["log_likelihood"]
    eo, en = old_eu(mo, bo), ua.posterior_utility(mn, bn)["eu"]
    print(f"[1] {dtype}: max |loglik new - old| = {(ln - lo).abs().max():.2e}; max |EU new - old| = {(en - eo).abs().max():.2e}")

# 2. Quadrature accuracy with beta far from zero
beta = torch.tensor([0.8, 0.5, 0.5, 0.8, 0.6, -0.5], dtype=torch.float64)
b64 = batch(50_000, torch.float64)
ref = new_model(400, torch.float64)
with torch.no_grad():
    ref.action_utility.copy_(beta)
lr, er = ref.row_terms(b64)["log_likelihood"], ua.posterior_utility(ref, b64)["eu"]
acted = b64["action"].sum(1) > 0
for k in (8, 12, 24):
    m = new_model(k, torch.float64)
    with torch.no_grad():
        m.action_utility.copy_(beta)
    l, e = m.row_terms(b64)["log_likelihood"], ua.posterior_utility(m, b64)["eu"]
    print(f"[2] {k:3d} nodes: loglik max err {(l - lr).abs().max():.2e}, mean err {(l - lr).abs().mean():.2e}, "
          f"rows with an action max err {(l - lr)[acted].abs().max():.2e}; EU max err {(e - er).abs().max():.2e}, "
          f"mean err {(e - er).abs().mean():.2e}")
print(f"    EU moved by beta (400 nodes vs beta = 0): mean |change| on rows with an action "
      f"{(er - ua.posterior_utility(new_model(400, torch.float64), b64)['eu'])[acted].abs().mean():.3f}")

# 3. Gradients vs central finite differences (float64, 3,000 rows)
torch.set_grad_enabled(True)
m = new_model(12, torch.float64)
with torch.no_grad():
    m.action_utility.copy_(beta)
bs = batch(3_000, torch.float64)


def objective():
    """Return the mean negative log-likelihood of the test batch (the function checked by finite differences)."""
    return -m.row_terms(bs)["log_likelihood"].mean()


m.zero_grad()
objective().backward()
u0, c0, g0 = int(bs["user"][0]), int(bs["category"][0]), int(bs["meta"][0])
checks = [("beta_like", m.action_utility, (0,)), ("beta_hate", m.action_utility, (5,)),
          ("alpha_1_like", m.action_intercept, (1, 0)), ("r_comment", m.action_watch, (2,)),
          ("mu_free[row 0 cell]", m.mu_free, (u0, c0)), ("tau_free[row 0 session]", m.tau_free, (g0,)),
          ("mean_beta[1,0]", m.mean_beta, (1, 0))]
for name, p, idx in checks:
    h = 1e-5
    with torch.no_grad():
        p[idx] += h; fp = float(objective()); p[idx] -= 2 * h; fm = float(objective()); p[idx] += h
    fd, ad = (fp - fm) / (2 * h), float(p.grad[idx])
    print(f"[3] {name:26s} autograd {ad:+.6e}  finite diff {fd:+.6e}  rel err {abs(ad - fd) / max(abs(fd), 1e-12):.1e}")

# 4. Timing: objective + gradient on 200,000 rows (CPU)
for label, mk, bk in (("state-only, 5 actions", lambda: old_model(), lambda: batch(200_000, five=True)),
                      ("utility, 6 actions, 12 nodes", lambda: new_model(12), lambda: batch(200_000)),
                      ("utility, 6 actions, 8 nodes", lambda: new_model(8), lambda: batch(200_000))):
    mm, bb = mk(), bk()
    times = []
    for _ in range(3):
        mm.zero_grad(); t = time.time()
        (-mm.row_terms(bb)["log_likelihood"].mean()).backward()
        times.append(time.time() - t)
    print(f"[4] {label:30s} {min(times):.3f}s per objective + gradient")

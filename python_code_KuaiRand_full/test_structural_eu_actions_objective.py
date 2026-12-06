"""Independent checks of kuairand_structural_eu_actions.py: reproduction of Notebook 10, hand-computed row likelihood, finite-difference gradients. Run: python python_code_KuaiRand_full/test_structural_eu_actions_objective.py"""
import sys, math, numpy as np, pandas as pd, torch, pyarrow.parquet as pq
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuairand_structural_eu_actions as M
torch.manual_seed(0); rng = np.random.default_rng(0)
import os
P = Path(os.environ['KUAIRAND_PROCESSED_ROOT']) if 'KUAIRAND_PROCESSED_ROOT' in os.environ else M.locate_project_root() / 'processed_data_KuaiRand'
prep = P / M.PREP_DIRNAME
spec = M.read_json(prep/'measurement_feature_spec.json'); man = M.read_json(prep/'preparation_manifest.json')
fixed = dict(np.load(prep/'structural_fixed_inputs.npz'))
meta = pd.read_parquet(prep/'meta_sessions.parquet').sort_values('meta_session_index').reset_index(drop=True)
acts = M.DEFAULT_ACTIONS
arr = M.load_rows(P, spec, acts, man['part_names'], max_parts=1)
Model = M.build_model_class()
model = Model(fixed, spec, meta['user_index'].to_numpy(np.int64), len(acts))
ck = torch.load(P/M.EM_DIRNAME/'best_em_structural_model.pt', map_location='cpu', weights_only=False)
st = dict(ck['state_dict']); mu0, tau0 = st.pop('mu_working'), st.pop('tau_working')
print(model.load_state_dict(st, strict=False)); model.set_working(mu0, tau0)
# preconditioning scales as in run_fit
cell = np.bincount(arr['user'].astype(np.int64)*38+arr['category'], minlength=fixed['mu_score_anchor'].size).reshape(-1,38).astype(float)
metac = np.bincount(arr['meta'], minlength=len(meta)).astype(float)
model.set_scales(torch.tensor(np.sqrt(cell.sum()/np.maximum(cell,20)),dtype=torch.float32), torch.tensor(np.sqrt(cell.sum()/np.maximum(metac,20)),dtype=torch.float32))
print('max |mu_working - checkpoint| after rescaling:', float((model.mu_working-mu0).abs().max()), ' tau:', float((model.tau_working-tau0).abs().max()))
with torch.no_grad(): model.y_center.fill_(float(arr['y'].mean())); model.y_scale.fill_(float(arr['y'].std()))

# ---- Test 1: watch-only posterior reproduces Notebook 10
data = M.RowData(arr, torch.device('cpu'), 200_000)
g = M.posterior_gamma(model, data, use_actions=False)
ref = pq.read_table(P/M.EM_DIRNAME/'eu_labels/part-00000.parquet', columns=['posterior_high_state_probability']).to_pandas().iloc[:, 0].values
print('TEST 1  max |gamma(watch only) - notebook 10 gamma| =', np.abs(g-ref).max())

# ---- Test 2: hand computation of the row log likelihood with random nonzero action parameters (float64)
with torch.no_grad():
    model.action_intercept.copy_(torch.randn(2, len(acts))*0.5 - 2)
    model.action_watch.copy_(torch.randn(len(acts))*0.3)
    model.action_beta.copy_(torch.randn(len(acts), model.action_beta.shape[1])*0.05)
    model.action_tab.copy_(torch.randn(len(acts), model.action_tab.shape[1])*0.1)
md = Model(fixed, spec, meta['user_index'].to_numpy(np.int64), len(acts)).double()
md.load_state_dict({k: v.double() if v.is_floating_point() else v for k, v in model.state_dict().items()})
# make sure some sampled rows have actions
has = np.where(arr['action'].sum(1) > 0)[0]; idx = np.concatenate([rng.choice(has, 5, replace=False), rng.choice(len(arr['y']), 5, replace=False)])
b = {k: torch.as_tensor(v[idx]) for k, v in arr.items()}
for k in M.RowData.INDEX_KEYS: b[k] = b[k].long()
for k in ['y', 'x_mean', 'x_var', 'action', 'action_mask']: b[k] = b[k].double()
code_ll = md.row_terms(b)['log_likelihood'].detach().numpy()
Phi = lambda x: 0.5*(1+math.erf(x/math.sqrt(2)))
sd = {k: v.detach().double().numpy() for k, v in md.state_dict().items()}
mu_w = sd['mu_free']*sd['mu_scale']; tau_w = sd['tau_free']*sd['tau_scale']
def ref_eff(tab, i):
    """Effect of level i in a reference-coded table (level 0 is the reference with effect 0)."""
    return 0.0 if i == 0 else tab[i-1]
manual = []
for r in range(len(idx)):
    u, k, gm = int(b['user'][r]), int(b['category'][r]), int(b['meta'][r]); y = float(b['y'][r])
    sig = max(sd['base_sigma'][u, k], 1e-4); a = (mu_w[u, k]-tau_w[gm])/sig
    pi1 = Phi(a); pi = [1-pi1, pi1]
    xm = b['x_mean'][r].numpy(); xv = b['x_var'][r].numpy()
    tab, act, upl, l2 = int(b['tab'][r]), int(b['active'][r]), int(b['upload'][r]), int(b['level2_category'][r])
    L = 0.0
    for z in (0, 1):
        m = sd['mean_category'][z, k] + ref_eff(sd['mean_level2_deviation'][z], l2) + xm@sd['mean_beta'][z] \
            + ref_eff(sd['mean_tab'][z], tab) + ref_eff(sd['mean_active'][z], act) + ref_eff(sd['mean_upload'][z], upl)
        lv = sd['logvar_level2_category'][z, l2] + xv@sd['logvar_beta'][z] + ref_eff(sd['logvar_tab'][z], tab) + ref_eff(sd['logvar_active'][z], act)
        v = math.exp(min(max(lv, -8), 6)) + 1e-4
        f = math.exp(-0.5*(y-m)**2/v)/math.sqrt(2*math.pi*v)
        ystd = (y - float(sd['y_center']))/float(sd['y_scale'])
        pa = 1.0
        for s in range(len(acts)):
            eta = sd['action_intercept'][z, s] + sd['action_watch'][s]*ystd + xm@sd['action_beta'][s] + ref_eff(sd['action_tab'][s], tab)
            p1 = Phi(eta); a_ = float(b['action'][r, s]); msk = float(b['action_mask'][r, s])
            pa *= (p1 if a_ == 1 else 1-p1) if msk == 1 else 1.0
        L += pi[z]*f*pa
    manual.append(math.log(L))
print('TEST 2  rows checked:', len(idx), ' with at least one action:', int((b['action'].sum(1) > 0).sum()))
print('        max |code log L - hand log L| =', np.abs(code_ll-np.array(manual)).max())

# ---- Test 3: finite-difference gradient check of the full penalized objective (float64, 3,000 rows)
sub = rng.choice(len(arr['y']), 3000, replace=False)
arr64 = {k: (v[sub].astype(np.float64) if v.dtype == np.float32 else v[sub]) for k, v in arr.items()}
d64 = M.RowData(arr64, torch.device('cpu'), 1000)
def obj():
    """Return the penalized objective of the float64 model on the test rows (the function checked by finite differences).
    """
    return M.observed_objective(md, d64, use_actions=True)['penalized_objective']
md.zero_grad(); M.observed_objective(md, d64, use_actions=True, backward=True)
u0, k0 = int(arr64['user'][0]), int(arr64['category'][0]); g0 = int(arr64['meta'][0])
checks = [('mu_free', (u0, k0)), ('tau_free', (g0,)), ('action_intercept', (1, 0)), ('action_intercept', (0, 4)),
          ('action_watch', (2,)), ('action_beta', (0, 3)), ('action_tab', (0, 0)), ('mean_beta', (1, 5)), ('logvar_beta', (0, 1))]
worst = 0
for name, ix in checks:
    p = getattr(md, name); auto = float(p.grad[ix]); h = 1e-6
    with torch.no_grad(): p[ix] += h
    fp = obj()
    with torch.no_grad(): p[ix] -= 2*h
    fm = obj()
    with torch.no_grad(): p[ix] += h
    fd = (fp-fm)/(2*h); rel = abs(fd-auto)/max(abs(fd), 1e-12)
    worst = max(worst, rel)
    print(f'        {name}{ix}: autograd {auto:+.6e}  finite difference {fd:+.6e}  rel. diff {rel:.1e}')
print('TEST 3  worst relative difference:', worst)

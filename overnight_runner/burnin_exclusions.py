"""Users whose burn-in boundary session has no following EU session (Notebook 08 cell 2 logic); patch nb08 to drop them.

Run after the nb07 job and before nb08, from the repo root:  python overnight_runner/burnin_exclusions.py .
Writes overnight_runner/burnin_excluded_users.json and the matching patch in overnight_runner/jobs/nb08.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1])  # project root as seen by this process
K = ROOT / "overnight_runner/root/processed_data_KuaiRand/kuairand_category_beliefs_apr08_21_lastk_v2/k_2000"
fb = pd.read_parquet(K / "frozen_user_normalization_beliefs.parquet", columns=["user_id"])
esi = pd.read_parquet(K / "eu_session_index.parquet")
orig = pd.read_parquet(ROOT / "processed_data_KuaiRand/kuairand_eligible_pretraining_users.parquet")["user_id"].to_numpy(np.int64)
eligible = np.sort(fb["user_id"].unique().astype(np.int64))
a = esi.loc[esi["user_id"].isin(eligible)].sort_values(["user_id", "session_ordinal"]).copy()
a["cum"] = a.groupby("user_id", sort=False)["recommendation_rows"].cumsum()
burn = np.where(a["user_id"].isin(orig).to_numpy(), 2000, 500)
cross = a.loc[a["cum"].to_numpy() >= burn].groupby("user_id", sort=False).first().reset_index()
never = np.setdiff1d(eligible, cross["user_id"].to_numpy(np.int64))
keys = set(zip(a["user_id"].to_numpy(np.int64), a["session_ordinal"].to_numpy(np.int64)))
nofollow = np.array([u for u, s in zip(cross["user_id"].to_numpy(np.int64), cross["session_ordinal"].to_numpy(np.int64))
                     if (u, s + 1) not in keys], dtype=np.int64)
excluded = np.union1d(never, nofollow)
out = {"eligible_users": int(len(eligible)), "never_reach_burn_in": never.tolist(), "no_following_session": nofollow.tolist(),
       "user_ids": excluded.tolist(), "original_users_excluded": int(np.isin(excluded, orig).sum())}
(ROOT / "overnight_runner/burnin_excluded_users.json").write_text(json.dumps(out))
print({k: (v if not isinstance(v, list) else len(v)) for k, v in out.items()})
if out["original_users_excluded"]:
    raise SystemExit("an original user would be excluded; stop")
job_path = ROOT / "overnight_runner/jobs/nb08.json"
job = json.loads(job_path.read_text())
old = 'eu_session_index = pd.read_parquet(primary_belief_dir / "eu_session_index.parquet")\n'
new = old + ("# OVERNIGHT PATCH: drop added users whose 500-recommendation burn-in leaves no later EU session\n"
             "_excluded = json.load(open('${ROOT}/overnight_runner/burnin_excluded_users.json'))['user_ids']\n"
             "print('[overnight] users excluded at burn-in:', len(_excluded))\n"
             "frozen_beliefs = frozen_beliefs.loc[~frozen_beliefs['user_id'].isin(_excluded)].reset_index(drop=True)\n"
             "eu_session_index = eu_session_index.loc[~eu_session_index['user_id'].isin(_excluded)].reset_index(drop=True)\n")
job["patches"] = [p for p in job["patches"] if p.get("old") != old] + ([{"cell": 2, "old": old, "new": new}] if len(excluded) else [])
job_path.write_text(json.dumps(job, indent=1))
print("nb08 patches:", [(p["cell"], p["old"][:40]) for p in job["patches"]])

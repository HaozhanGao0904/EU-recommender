"""Put the new EU labels (kuairand_structural_eu_utility_only_expanded_v1) on the ORIGINAL 2,193-user row index.
The expanded preparation renumbered static_row_index, so rows are matched on the raw-log key (source_file,
source_row_index). Output keeps the old label shards' layout: static_row_index (old numbering), EU (new), EU_old.
Usage: python rekey_new_eu_original_users.py ROOT"""
import sys, glob
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
P = Path(sys.argv[1]) / "processed_data_KuaiRand"
OLD = sorted(glob.glob(str(P / "kuairand_structural_eu_em_canonical_v3/eu_labels/*.parquet")))
NEW = sorted(glob.glob(str(P / "kuairand_structural_eu_utility_only_expanded_v1/eu_labels/*.parquet")))
OUT = P / "kuairand_eu_labels_new_on_original_rows_v1/eu_labels"; OUT.mkdir(parents=True, exist_ok=True)
users = set()
for f in OLD: users |= set(pc.unique(pq.read_table(f, columns=["user_id"])["user_id"]).to_pylist())
users = pa.array(sorted(users))
files = {}
keys, eus = [], []
for f in NEW:
    t = pq.read_table(f, columns=["source_file", "source_row_index", "user_id", "EU"]); t = t.filter(pc.is_in(t["user_id"], value_set=users))
    sf = t["source_file"].to_pylist(); code = np.array([files.setdefault(s, len(files)) for s in sf], np.int64)
    keys.append(code * 10**10 + t["source_row_index"].to_numpy().astype(np.int64)); eus.append(t["EU"].to_numpy().astype(np.float64))
k = np.concatenate(keys); e = np.concatenate(eus); o = np.argsort(k); k, e = k[o], e[o]
assert len(np.unique(k)) == len(k), "duplicate raw-log keys in new labels"
tot, miss = 0, 0
for f in OLD:
    t = pq.read_table(f, columns=["static_row_index", "source_file", "source_row_index", "EU"]).to_pandas()
    code = t.source_file.map(files).to_numpy()
    if np.isnan(code.astype(float)).any(): raise AssertionError(f"{f}: unknown source file")
    q = code.astype(np.int64) * 10**10 + t.source_row_index.to_numpy(np.int64)
    j = np.searchsorted(k, q); ok = (j < len(k)) & (k[np.minimum(j, len(k) - 1)] == q)
    miss += int((~ok).sum()); tot += len(t)
    out = pd.DataFrame({"static_row_index": t.static_row_index.to_numpy(np.int64), "EU": np.where(ok, e[np.minimum(j, len(k) - 1)], np.nan), "EU_old": t.EU.to_numpy(np.float64)})
    out.to_parquet(OUT / Path(f).name, index=False)
print(f"original users {len(users)}, new label rows for them {len(k):,}, old label rows {tot:,}, unmatched {miss}")

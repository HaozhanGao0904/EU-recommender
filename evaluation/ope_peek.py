"""Print timing of finished shards of the running raw-history OPE (reads part audits from the Modal volume)."""
import json, modal
vol = modal.Volume.from_name("recsys-kuairand-random-features")
root = "/expanded_ope/kuairand_full_catalog_raw_history_eu_v1/results/part_audits"
rows = []
for e in vol.listdir(root):
    a = json.loads(b"".join(vol.read_file(e.path)).decode())
    rows.append((a["shard"]["shard_index"], a["rows"], round(a["preprocessing_seconds"]), round(a["candidate_feature_seconds"]), round(a["scoring_seconds"]), round(a["seconds"])))
rows.sort()
print("shard rows pre cand score total(s)")
for r in rows:
    print(*r)
if rows:
    tot = sum(r[1] for r in rows); sec = sum(r[5] for r in rows); print(f"{len(rows)} shards, {tot} rows, {sec/tot*1000:.1f} ms per context; projected total GPU-hours for 1,053,068 contexts: {sec/tot*1053068/3600:.1f}")

"""Assets for OPE scoring with the raw-history predictor (kuairand_raw_history_asof.py definitions).

Universe = the fixed 7,571-video candidate pool. Events = every row of the raw standard logs 4/08-4/21 and 4/22-5/08 and the
random log 4/22-5/08 (all users), streamed in chunks. Writes to processed_data_KuaiRand/kuairand_ope_raw_history_v1/assets/:
  universe.npz          candidate keys (author, level-2/3, music, duration bucket) and text vectors (text table v3)
  video_store.npz       all users' events of candidate videos (VideoStore)
  author_store.npz      all users' events of candidate authors' videos (AuthorStore)
  user_events/part-XXXX.parquet  events of the OPE (covered) users, one file per OPE shard (user range of the OPE run):
                        user, time_ms, aidx, cat2, cat3, midx, dbin, comp, is_like, is_follow, has_text, tix (row in text table v3)
  global_rates.json     the training global rates (copied from the raw-history inputs manifest, NOT recomputed)
"""
import json, time
import numpy as np, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
import kuairand_raw_history_asof as A

ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2]))); P = ROOT / "processed_data_KuaiRand"; D = ROOT / "KuaiRand-27K/data"
FILES = ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv",
         "log_standard_4_22_to_5_08_27k_part1.csv", "log_standard_4_22_to_5_08_27k_part2.csv", "log_random_4_22_to_5_08_27k.csv"]
TEXT = P / "kuairand_video_text_v3"; META = P / "kuairand_video_metadata_memmap_v2"
POOL = P / "kuairand_full_catalog_best_eu_20261104_v1/inputs/candidate_pool.parquet"
OPE = P / "kuairand_full_catalog_utility_only_eu_v1"
OUT = P / "kuairand_ope_raw_history_v1/assets"
TYPES = {"user_id": pa.int32(), "video_id": pa.int64(), "time_ms": pa.int64(), "play_time_ms": pa.int64(), "duration_ms": pa.int64(),
         "long_view": pa.int8(), **{c: pa.int8() for c in A.OUTCOMES if c.startswith("is_")}}
t0 = time.time()
def log(m):
    """Print a message with the seconds elapsed since the script started."""
    print(f"{m} ({time.time()-t0:.0f}s)", flush=True)


def derive(tb, text_ids, text_has, mm):
    """Turn one raw-log table into event columns for the as-of stores: completion and short-view flags, author,
    level-2/3 categories, music, duration bin and the row of the video in the text table.
    """
    e = {c: tb.column(c).to_numpy() for c in TYPES}
    e["comp"] = (e["play_time_ms"] >= e["duration_ms"]).astype(np.int8); e["short"] = (e["play_time_ms"] < 2000).astype(np.int8)
    v = e["video_id"]
    e["author"] = np.asarray(mm["author_id"][v]).astype(np.int64); e["cat2"] = np.asarray(mm["cat_level2_id"][v]).astype(np.int16)
    e["cat3"] = np.asarray(mm["cat_level3_id"][v]).astype(np.int16); e["music"] = np.asarray(mm["music_id"][v]).astype(np.int64)
    e["dbin"] = np.searchsorted(A.DUR_EDGES, np.asarray(mm["video_duration_ms"][v]), side="right").astype(np.int8)
    j = np.searchsorted(text_ids, v); j = np.minimum(j, len(text_ids) - 1); assert (text_ids[j] == v).all(), "event video missing from text table v3"
    e["tix"] = j.astype(np.int32); e["has_text"] = text_has[j].astype(np.int8)
    return e


def main():
    """Build the OPE scoring assets: the candidate universe, the video and author stores over all logs, the global
    rates, and one per-shard file of user events, then write a manifest.
    """
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "user_events").mkdir(exist_ok=True)
    tv = pq.read_table(TEXT / "video_texts.parquet", columns=["video_id", "has_text"])
    text_ids, text_has = tv.column(0).to_numpy(), tv.column(1).to_numpy(); text_pca = np.load(TEXT / "pca32.npy", mmap_mode="r")
    mm = {k: np.load(META / f"{k}.npy", mmap_mode="r") for k in ["author_id", "cat_level2_id", "cat_level3_id", "music_id", "video_duration_ms"]}
    pool = np.sort(pq.read_table(POOL, columns=["video_id"]).column(0).to_numpy().astype(np.int64))
    uni = A.Universe.from_meta(pool, META, text_ids, text_has, text_pca); uni.save(OUT / "universe.npz")
    log(f"universe {len(pool)} videos, {len(uni.authors)} authors, {len(uni.musics)} music ids, {int(uni.has_text.sum())} with text")
    covered = np.load(OPE / "covered_users.npy").astype(np.int64)
    shards = json.loads((OPE / "launch_config.json").read_text())["shards"]
    lows = np.array([s["lower_user"] for s in shards]); highs = np.array([s["upper_user"] for s in shards])
    schema = pa.schema([("user_id", pa.int32()), ("time_ms", pa.int64()), ("aidx", pa.int32()), ("cat2", pa.int16()), ("cat3", pa.int16()),
                        ("midx", pa.int32()), ("dbin", pa.int8()), ("comp", pa.int8()), ("is_like", pa.int8()), ("is_follow", pa.int8()),
                        ("has_text", pa.int8()), ("tix", pa.int32())])
    writers = {}
    V, Au = {k: [] for k in ["vidx", "time_ms"] + A.OUTCOMES}, {k: [] for k in ["aidx", "time_ms", "comp", "is_like", "is_follow"]}
    counts = {"events": 0, "user_events": 0, "by_file": {}}
    for f in FILES:
        reader = pcsv.open_csv(D / f, read_options=pcsv.ReadOptions(block_size=1 << 28),
                               convert_options=pcsv.ConvertOptions(include_columns=list(TYPES), column_types=TYPES))
        n_file = 0
        for batch in reader:
            tb = pa.Table.from_batches([batch]); e = derive(tb, text_ids, text_has, mm); n_file += tb.num_rows
            vidx, aidx, midx = A.event_keys(uni, e["video_id"], e["author"], e["music"])
            k = vidx >= 0
            V["vidx"].append(vidx[k]); V["time_ms"].append(e["time_ms"][k])
            for o in A.OUTCOMES:
                V[o].append(e[o][k])
            k = aidx >= 0
            Au["aidx"].append(aidx[k]); Au["time_ms"].append(e["time_ms"][k])
            for o in ["comp", "is_like", "is_follow"]:
                Au[o].append(e[o][k])
            u = e["user_id"].astype(np.int64); k = np.isin(u, covered)
            sh = np.searchsorted(highs, u[k], side="left")          # shard with lower <= u <= upper
            assert (lows[sh] <= u[k]).all() and (u[k] <= highs[sh]).all(), "covered user outside every shard"
            cols = {"user_id": u[k].astype(np.int32), "time_ms": e["time_ms"][k], "aidx": aidx[k], "cat2": e["cat2"][k], "cat3": e["cat3"][k],
                    "midx": midx[k], "dbin": e["dbin"][k], "comp": e["comp"][k], "is_like": e["is_like"][k], "is_follow": e["is_follow"][k],
                    "has_text": e["has_text"][k], "tix": e["tix"][k]}
            for s in np.unique(sh):
                m = sh == s
                if s not in writers:
                    writers[s] = pq.ParquetWriter(OUT / "user_events" / f"part-{shards[s]['shard_index']:04d}.parquet", schema, compression="zstd")
                writers[s].write_table(pa.table({c: pa.array(v[m], type=schema.field(c).type) for c, v in cols.items()}))
            counts["user_events"] += int(k.sum())
        counts["by_file"][f] = n_file; counts["events"] += n_file; log(f"{f}: {n_file:,} rows")
    for w in writers.values():
        w.close()
    V = {c: np.concatenate(v) for c, v in V.items()}; Au = {c: np.concatenate(v) for c, v in Au.items()}
    vs = A.video_store(V["vidx"], V["time_ms"], V); vs.to_npz(OUT / "video_store.npz")
    as_ = A.author_store(Au["aidx"], Au["time_ms"], Au); as_.to_npz(OUT / "author_store.npz")
    g = json.loads((P / "kuairand_eu_predictor_raw_history_v1/inputs/inputs_manifest.json").read_text())["global_rates"]
    (OUT / "global_rates.json").write_text(json.dumps(g, indent=2))
    man = {**counts, "video_store_events": int(len(vs.key)), "author_store_events": int(len(as_.key)), "shards_with_users": len(writers),
           "covered_users": int(len(covered)), "text_table": str(TEXT), "seconds": time.time() - t0}
    (OUT.parent / "assets_manifest.json").write_text(json.dumps(man, indent=2)); print(json.dumps(man, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Step 1 of the text/author predictor: the text of every video that the expanded structural labels or the random-log
candidate pool use. text = caption + " " + show_cover_text (hashtags kept); empty when both are missing.
Output: processed_data_KuaiRand/kuairand_video_text_v1/video_texts.parquet (video_id, text, has_text)."""
import json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2]))); P = ROOT / "processed_data_KuaiRand"; OUT = P / "kuairand_video_text_v1"
ids = np.load(OUT / "label_video_ids.npy")
pool = pq.read_table(P / "kuairand_full_catalog_best_eu_20261104_v1/inputs/candidate_pool.parquet", columns=["video_id"]).column(0).to_numpy()
ids = np.unique(np.concatenate([ids, pool.astype(np.int64)]))
t0 = time.time(); keep = []
for ch in pd.read_csv(ROOT / "KuaiRand-27K/data/kuairand_video_captions.csv", usecols=["final_video_id", "caption", "show_cover_text"],
                      dtype={"final_video_id": np.int64, "caption": str, "show_cover_text": str}, chunksize=2_000_000):
    ch = ch[np.isin(ch.final_video_id.to_numpy(), ids)]
    ch["text"] = (ch.caption.fillna("") + " " + ch.show_cover_text.fillna("")).str.strip()
    keep.append(ch[["final_video_id", "text"]].rename(columns={"final_video_id": "video_id"}))
d = pd.concat(keep, ignore_index=True).drop_duplicates("video_id")
d = pd.DataFrame({"video_id": ids}).merge(d, on="video_id", how="left"); d["text"] = d.text.fillna(""); d["has_text"] = (d.text.str.len() > 0).astype(np.int8)
d.to_parquet(OUT / "video_texts.parquet", index=False)
m = {"videos": int(len(d)), "with_text": int(d.has_text.sum()), "pool_videos": int(len(pool)), "pool_with_text": int(d[d.video_id.isin(pool)].has_text.sum()),
     "median_chars": float(d.text[d.has_text == 1].str.len().median()), "seconds": time.time() - t0}
(OUT / "manifest.json").write_text(json.dumps(m, indent=2)); print(m)

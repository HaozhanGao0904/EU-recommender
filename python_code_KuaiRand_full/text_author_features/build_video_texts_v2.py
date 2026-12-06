"""Text table v2: every video in the raw standard log 4/08-4/21 (all users) plus every video of text table v1 (label videos
and the candidate pool). History features read the whole raw log, so every history video needs a text vector, not only the
label videos. Same text definition as v1 (caption + " " + show_cover_text). v1 is not modified.
Output: processed_data_KuaiRand/kuairand_video_text_v2/video_texts.parquet (video_id sorted, text, has_text, in_v1)."""
import json, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2]))); P = ROOT / "processed_data_KuaiRand"
V1, OUT = P / "kuairand_video_text_v1", P / "kuairand_video_text_v2"; OUT.mkdir(exist_ok=True)
t0 = time.time()
raw = [pcsv.read_csv(ROOT / "KuaiRand-27K/data" / f, convert_options=pcsv.ConvertOptions(include_columns=["video_id"], column_types={"video_id": pa.int64()})).column(0).to_numpy()
       for f in ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv"]]
v1 = pq.read_table(V1 / "video_texts.parquet")
ids = np.unique(np.concatenate(raw + [v1.column("video_id").to_numpy()]))
keep = []
for ch in pd.read_csv(ROOT / "KuaiRand-27K/data/kuairand_video_captions.csv", usecols=["final_video_id", "caption", "show_cover_text"],
                      dtype={"final_video_id": np.int64, "caption": str, "show_cover_text": str}, chunksize=2_000_000):
    ch = ch[np.isin(ch.final_video_id.to_numpy(), ids)]
    ch["text"] = (ch.caption.fillna("") + " " + ch.show_cover_text.fillna("")).str.strip()
    keep.append(ch[["final_video_id", "text"]].rename(columns={"final_video_id": "video_id"}))
d = pd.concat(keep, ignore_index=True).drop_duplicates("video_id")
d = pd.DataFrame({"video_id": ids}).merge(d, on="video_id", how="left"); d["text"] = d.text.fillna(""); d["has_text"] = (d.text.str.len() > 0).astype(np.int8)
d["in_v1"] = np.isin(d.video_id.to_numpy(), v1.column("video_id").to_numpy()).astype(np.int8)
# v1 rows must keep exactly the same text
chk = d[d.in_v1 == 1].merge(v1.to_pandas()[["video_id", "text"]], on="video_id", suffixes=("", "_v1"))
assert len(chk) == v1.num_rows and (chk.text == chk.text_v1).all(), "v2 text differs from v1"
d.to_parquet(OUT / "video_texts.parquet", index=False)
m = {"videos": int(len(d)), "with_text": int(d.has_text.sum()), "in_v1": int(d.in_v1.sum()),
     "new_videos": int((d.in_v1 == 0).sum()), "new_with_text": int(((d.in_v1 == 0) & (d.has_text == 1)).sum()), "seconds": time.time() - t0}
(OUT / "manifest.json").write_text(json.dumps(m, indent=2)); print(m)

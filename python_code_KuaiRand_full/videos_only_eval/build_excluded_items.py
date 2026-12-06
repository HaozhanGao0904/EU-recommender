"""List the catalog items that are not real videos, for the videos-only evaluation.

Excluded: video_type == AD, or upload_type in {LongPicture, PictureSet}, read from KuaiRand-27K/data/video_features_basic_27k.csv for the
7,571-item full-catalog candidate pool (training is unchanged; only the evaluation catalog changes).
Writes processed_data_KuaiRand/kuairand_eval_videos_only_v1/excluded_items.parquet (video_id, video_type, upload_type) and summary.json.
Usage: python build_excluded_items.py <project root>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq

R = Path(sys.argv[1]); P = R / "processed_data_KuaiRand"; OUT = P / "kuairand_eval_videos_only_v1"
OUT.mkdir(parents=True, exist_ok=True)
pool = pq.read_table(P / "kuairand_full_catalog_baselines_v1/inputs/candidate_pool.parquet", columns=["video_id"]).to_pandas()
ids = np.sort(pool.video_id.to_numpy().astype(np.int64))
reader = pcsv.open_csv(R / "KuaiRand-27K/data/video_features_basic_27k.csv", read_options=pcsv.ReadOptions(block_size=64 << 20),
                       convert_options=pcsv.ConvertOptions(include_columns=["video_id", "video_type", "upload_type"],
                                                           column_types={"video_id": pa.int64(), "video_type": pa.string(), "upload_type": pa.string()}))
meta = pd.concat([pa.Table.from_batches([b]).filter(pa.array(np.isin(b.column(0).to_numpy(), ids))).to_pandas() for b in reader])
assert meta.video_id.is_unique and len(meta) == len(ids), "every pool item must have exactly one metadata row"
bad = meta[(meta.video_type == "AD") | meta.upload_type.isin(["LongPicture", "PictureSet"])].sort_values("video_id").reset_index(drop=True)
bad.to_parquet(OUT / "excluded_items.parquet", index=False)
summary = {"pool_items": int(len(ids)), "excluded_items": int(len(bad)), "kept_items": int(len(ids) - len(bad)),
           "by_type": {f"{a}/{b}": int(n) for (a, b), n in bad.groupby(["video_type", "upload_type"]).size().items()},
           "rule": "video_type == AD or upload_type in {LongPicture, PictureSet}", "source": "KuaiRand-27K/data/video_features_basic_27k.csv"}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))

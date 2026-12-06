"""(copy of modal_embed_video_texts_v2.py) Text vectors for the videos that text table v3 adds (post-period / random-log videos outside v2): same frozen BAAI/bge-small-zh-v1.5 encoder
(normalised, max 128 tokens) and the SAME PCA as v1 (v1's mean and components, not refitted), on Modal L4 (4 shards).
collect merges v2 vectors (copied unchanged) and the new ones into kuairand_video_text_v3/pca32.npy, aligned with v3's
video_texts.parquet. Videos without text keep a zero vector.
    python modal_embed_video_texts_v3.py launch
    python modal_embed_video_texts_v3.py collect
"""
import json, sys, time
from pathlib import Path
import modal
import numpy as np

PROJECT_ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2])))
V1 = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_video_text_v1"  # source of the PCA model only
V2 = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_video_text_v2"
OUT = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_video_text_v3"
REMOTE = "/text_embed/kuairand_video_text_v3"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-video-text-embed-v3"
MODEL = "BAAI/bge-small-zh-v1.5"
N_SHARDS, MAX_TOKENS = 4, 128

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
         .pip_install("numpy==2.1.3", "pandas==2.2.3", "pyarrow==21.0.0", "sentence-transformers==3.3.1", "transformers==4.46.3")
         .run_commands(f"python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{MODEL}')\""))


@app.function(image=image, volumes={"/vol": volume}, gpu="L4", cpu=8, memory=32768, timeout=2 * 3600, retries=0)
def encode(shard: int) -> dict:
    """Modal GPU task: embed one shard of the new video texts with the frozen sentence encoder and save the vectors."""
    import pyarrow.parquet as pq
    from sentence_transformers import SentenceTransformer
    t = pq.read_table(f"/vol{REMOTE}/inputs/new_texts.parquet")
    rows = np.array_split(np.arange(t.num_rows), N_SHARDS)[shard]
    texts = t.column("text").to_numpy(zero_copy_only=False)[rows].tolist()
    model = SentenceTransformer(MODEL, device="cuda").half(); model.max_seq_length = MAX_TOKENS
    t0 = time.time()
    emb = model.encode(texts, batch_size=1024, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    m = np.load(f"/vol{REMOTE}/inputs/pca_model_v1.npz")
    proj = ((emb.astype(np.float32) - m["mean"].astype(np.float32)) @ m["components"].astype(np.float32)).astype(np.float16)
    d = Path(f"/vol{REMOTE}/emb"); d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"rows_{shard}.npy", rows); np.save(d / f"pca32_{shard}.npy", proj); volume.commit()
    return {"shard": shard, "n": int(len(rows)), "seconds": time.time() - t0}


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=3 * 3600, retries=0)
def pipeline() -> list:
    """Modal task: encode every shard and return their summaries."""
    return list(encode.map(range(N_SHARDS)))


def launch() -> None:
    """Select the videos with text that the previous table lacks, upload their texts and start the encoding on Modal
    (detached), once.
    """
    import pandas as pd
    path = OUT / "embed_launch.json"
    if path.exists():
        print(path.read_text()); return
    v2 = pd.read_parquet(OUT / "video_texts.parquet")
    new = v2[(v2.in_v2 == 0) & (v2.has_text == 1)].reset_index().rename(columns={"index": "v2_row"})[["v2_row", "video_id", "text"]]
    new.to_parquet(OUT / "new_texts.parquet", index=False)
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(OUT / "new_texts.parquet"), f"{REMOTE}/inputs/new_texts.parquet")
        batch.put_file(str(V1 / "pca_model.npz"), f"{REMOTE}/inputs/pca_model_v1.npz")
    with modal.enable_output(), app.run(detach=True):
        call = pipeline.spawn().object_id
    path.write_text(json.dumps({"app_name": APP_NAME, "call_id": call, "new_texts": int(len(new))}, indent=2)); print(path.read_text())


def collect() -> None:
    """Wait for the encoding, project the new vectors with the frozen PCA, and write the merged 32-d table (earlier
    vectors copied unchanged) aligned with the new text table's rows.
    """
    import pandas as pd, pyarrow.parquet as pq
    rec = json.loads((OUT / "embed_launch.json").read_text())
    res = modal.FunctionCall.from_id(rec["call_id"]).get()
    new = pd.read_parquet(OUT / "new_texts.parquet")
    v2 = pq.read_table(OUT / "video_texts.parquet", columns=["video_id", "has_text", "in_v2"]).to_pandas()
    out = np.zeros((len(v2), 32), np.float16)
    v1ids = pq.read_table(V2 / "video_texts.parquet", columns=["video_id"]).column(0).to_numpy(); v1p = np.load(V2 / "pca32.npy")
    j = np.searchsorted(v2.video_id.to_numpy(), v1ids); assert (v2.video_id.to_numpy()[j] == v1ids).all(); out[j] = v1p
    for s in range(rec.get("n_shards", N_SHARDS)):
        rows, proj = [], []
        for name, lst in [(f"rows_{s}.npy", rows), (f"pca32_{s}.npy", proj)]:
            tmp = OUT / (name + ".download")
            with tmp.open("wb") as h:
                for block in volume.read_file(f"{REMOTE}/emb/{name}"):
                    h.write(block)
            lst.append(np.load(tmp)); tmp.unlink()
        out[new.v2_row.to_numpy()[rows[0]]] = proj[0]
    assert np.array_equal(out[j], v1p), "v2 vectors changed"
    assert (np.abs(out[(v2.has_text.to_numpy() == 0)]).sum() == 0), "videos without text must have zero vectors"
    filled = np.abs(out).sum(1) > 0
    assert filled[v2.has_text.to_numpy() == 1].all(), "a video with text has no vector"
    np.save(OUT / "pca32.npy", out)
    summary = {"shards": res, "videos": int(len(v2)), "with_vector": int(filled.sum())}
    (OUT / "embed_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"launch": launch, "collect": collect}[sys.argv[1]]()

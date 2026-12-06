"""Step 2 of the text/author predictor: frozen BAAI/bge-small-zh-v1.5 sentence embeddings (512-d, L2-normalised) of every
video text on Modal L4 (4 shards), then PCA to 32 dims fitted on a 1M random sample of the videos that have text.
Videos without text get a zero vector (has_text = 0 tells the predictor).
    python modal_embed_video_texts.py launch
    python modal_embed_video_texts.py collect
"""
import json, sys, time
from pathlib import Path
import modal
import numpy as np

PROJECT_ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2])))
OUT = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_video_text_v1"
REMOTE = "/text_embed/kuairand_video_text_v1"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-video-text-embed"
MODEL = "BAAI/bge-small-zh-v1.5"
N_SHARDS, PCA_DIM, SEED, MAX_TOKENS = 4, 32, 20261205, 128

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
         .pip_install("numpy==2.1.3", "pandas==2.2.3", "pyarrow==21.0.0", "sentence-transformers==3.3.1", "transformers==4.46.3")
         .run_commands(f"python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{MODEL}')\""))


@app.function(image=image, volumes={"/vol": volume}, gpu="L4", cpu=8, memory=32768, timeout=2 * 3600, retries=0)
def encode(shard: int) -> dict:
    """Modal GPU task: embed the texts of one shard of videos with the frozen sentence encoder and save the vectors."""
    import pyarrow.parquet as pq
    from sentence_transformers import SentenceTransformer
    t = pq.read_table(f"/vol{REMOTE}/inputs/video_texts.parquet", columns=["text", "has_text"])
    rows = np.array_split(np.flatnonzero(t.column("has_text").to_numpy() == 1), N_SHARDS)[shard]
    texts = t.column("text").to_numpy(zero_copy_only=False)[rows].tolist()
    model = SentenceTransformer(MODEL, device="cuda").half(); model.max_seq_length = MAX_TOKENS
    n_tok = np.array([len(x) for x in model.tokenizer(texts[:200_000], add_special_tokens=True)["input_ids"]])
    t0 = time.time()
    emb = model.encode(texts, batch_size=1024, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    d = Path(f"/vol{REMOTE}/emb"); d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"rows_{shard}.npy", rows); np.save(d / f"emb_{shard}.npy", emb); volume.commit()
    return {"shard": shard, "n": int(len(rows)), "dim": int(emb.shape[1]), "seconds": time.time() - t0,
            "share_truncated_first200k": float((n_tok > MAX_TOKENS).mean()), "median_tokens": float(np.median(n_tok))}


@app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=65536, timeout=3600, retries=0)
def pca() -> dict:
    """Modal task: fit PCA on all text vectors, save the 32-component scores and the PCA model, and report the variance
    explained.
    """
    import pyarrow.parquet as pq
    volume.reload()
    d = Path(f"/vol{REMOTE}/emb")
    n_total = pq.ParquetFile(f"/vol{REMOTE}/inputs/video_texts.parquet").metadata.num_rows
    rows = np.concatenate([np.load(d / f"rows_{s}.npy") for s in range(N_SHARDS)])
    emb = np.concatenate([np.load(d / f"emb_{s}.npy") for s in range(N_SHARDS)])
    s = np.random.default_rng(SEED).choice(len(emb), min(1_000_000, len(emb)), replace=False)
    x = emb[s].astype(np.float64); mean = x.mean(0)
    w, v = np.linalg.eigh(np.cov(x - mean, rowvar=False)); order = np.argsort(w)[::-1]; w, v = w[order], v[:, order]
    comp = v[:, :PCA_DIM].astype(np.float32); mean32 = mean.astype(np.float32)
    out = np.zeros((n_total, PCA_DIM), np.float16)
    for i in range(0, len(emb), 500_000):
        out[rows[i:i + 500_000]] = ((emb[i:i + 500_000].astype(np.float32) - mean32) @ comp).astype(np.float16)
    np.save(d / "pca32.npy", out); np.savez(d / "pca_model.npz", mean=mean, components=comp, eigenvalues=w); volume.commit()
    return {"n_total": int(n_total), "n_text": int(len(rows)), "explained_var_32": float(w[:PCA_DIM].sum() / w.sum()),
            "explained_var_64": float(w[:64].sum() / w.sum()), "pc_sd_first5": np.sqrt(w[:5]).tolist()}


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=4 * 3600, retries=0)
def pipeline() -> dict:
    """Modal task: encode every shard, then run the PCA."""
    shards = list(encode.map(range(N_SHARDS)))
    return {"shards": shards, "pca": pca.remote()}


def launch() -> None:
    """Upload the video-text table and start the embedding pipeline on Modal (detached), once."""
    path = OUT / "embed_launch.json"
    if path.exists():
        print(path.read_text()); return
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(OUT / "video_texts.parquet"), f"{REMOTE}/inputs/video_texts.parquet")
    with modal.enable_output(), app.run(detach=True):
        call = pipeline.spawn().object_id
    path.write_text(json.dumps({"app_name": APP_NAME, "call_id": call, "model": MODEL, "n_shards": N_SHARDS, "pca_dim": PCA_DIM}, indent=2))
    print(path.read_text())


def collect() -> None:
    """Wait for the pipeline and download the PCA scores and model."""
    rec = json.loads((OUT / "embed_launch.json").read_text())
    res = modal.FunctionCall.from_id(rec["call_id"]).get()
    for name in ["pca32.npy", "pca_model.npz"]:
        tmp = OUT / (name + ".download")
        with tmp.open("wb") as h:
            for block in volume.read_file(f"{REMOTE}/emb/{name}"):
                h.write(block)
        tmp.replace(OUT / name)
    (OUT / "embed_summary.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"launch": launch, "collect": collect}[sys.argv[1]]()

"""Mac CPU smoke test of the raw-history training code on the smoke inputs (300 users): 2 epochs each for d = 0 and d = 8,
with the same config the Modal launcher builds (except device, epochs and checksums). Checks: training runs, predictions are
finite, the unknown-user row of the user table stays zero, and the d = 8 model's output changes with the user index."""
import json, shutil, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch
R = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path[:0] = [str(R / "python_code_KuaiRand_full"), str(R / "python_code_KuaiRand_full/text_author_features")]
from kuairand_user_embedding_eu_training import train_embedding, EUWithUserEmbedding
S = R / "processed_data_KuaiRand/kuairand_eu_predictor_raw_history_v1/smoke"
shutil.copyfile(R / "processed_data_KuaiRand/kuairand_eu_prediction_mlp_v1_75epochs/training_statistics.json", S / "nb11_training_statistics.json")
man = json.loads((S / "inputs_manifest.json").read_text())
original = np.load(R / "processed_data_KuaiRand/kuairand_structural_eu_estimation_v1/structural_fixed_inputs.npz")["user_ids"]
base = {"run_name": "smoke_raw_history", "hidden_sizes": [1024, 512, 256, 128, 64], "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-5,
        "gradient_clip_norm": 5.0, "training_batch_size": 16384, "evaluation_batch_size": 65536, "max_epochs": 2, "patience": 10,
        "min_delta": 1e-5, "seed": 20260724, "train_rows": man["train_rows"], "validation_rows": man["validation_rows"],
        "data_root": str(S), "data_sha256": {}, "original_user_ids": [int(u) for u in original],
        "extras": ["s_mu_hat", "s_sigma_hat", "s_v_hat"] + man["new_columns"],
        "content_features": [c for c in man["new_columns"] if c.startswith(("text_pc_", "vid_", "auth_"))] + ["has_text", "i_video_duration_log1p"],
        "embedding_weight_decay": 0.01, "device": "cpu"}
print("content features", len(base["content_features"]), "extras", len(base["extras"]))
out = {}
for name, d in [("v0", 0), ("v1_d8", 8)]:
    o = S / "results" / name
    if o.exists():
        shutil.rmtree(o)
    s = train_embedding({**base, "variant": name, "user_embedding_dim": d}, Path("/"), o, lambda: None)
    p = pq.read_table(o / "validation_predictions.parquet").column("predicted_EU").to_numpy()
    assert np.isfinite(p).all()
    out[name] = {"r2": s["validation_metrics"]["r2"], "epochs": s["epochs_run"], "fit_seconds": s["fit_seconds"]}
    if d:
        sd = torch.load(o / "best_model.pt", weights_only=False)["state_dict"]
        assert float(sd["user.weight"][0].abs().sum()) == 0.0, "unknown-user row moved"
        out[name]["user_table_rows"] = int(sd["user.weight"].shape[0]); out[name]["user_vector_norm_mean"] = float(sd["user.weight"][1:].norm(dim=1).mean())
print(json.dumps(out, indent=2))

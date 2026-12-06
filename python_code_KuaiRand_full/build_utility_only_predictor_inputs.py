"""Training/validation inputs for the EU predictor, utility-only action model labels (copy of build_expanded_predictor_inputs.py; only paths and the fingerprint line differ).

1. Notebook 11 preparation, unchanged code (kuairand_eu_mlp._prepare_one_part): the 94 Notebook 11 features
   (frozen-preprocessed engagement features + K=2000 pre-session beliefs) joined to the new EU labels.
2. Three structural features per row:
     s_mu_hat, s_sigma_hat : the user's normalized utility mean and spread for the video's category
     s_v_hat               : video effect = sum of (EU - mu_hat) over the video's training-role rows (roles 0-3)
                             / (number of those rows + kappa); a training row leaves itself out.
                             kappa = within-video / between-video variance (one-way ANOVA, training rows).
   For the random log, v_hat uses all structural rows (Apr 8-21) with the same kappa (written to video_effects.parquet).
3. train.parquet (roles 0-3) and validation.parquet (role 4), same column layout as the Notebook 11e inputs plus the
   three structural columns.

Usage: python python_code_KuaiRand_full/build_utility_only_predictor_inputs.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REAL = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))  # repo root
SHADOW = REAL / "overnight_runner/root"  # shadow project root of the expanded-sample run
STRUCT = REAL / "processed_data_KuaiRand/kuairand_structural_eu_utility_only_expanded_v1"
NB11_OUT = SHADOW / "processed_data_KuaiRand/kuairand_eu_prediction_mlp_utility_only_v1"
OUT = REAL / "processed_data_KuaiRand/kuairand_eu_predictor_utility_only_v1/inputs"
EXTRA = ["s_mu_hat", "s_sigma_hat", "s_v_hat"]
sys.path.insert(0, str(REAL / "python_code_KuaiRand_full"))
import kuairand_eu_mlp as M  # noqa: E402


class ExpandedConfig(M.EUMLPConfig):
    """Notebook 11 preparation settings with the EU labels read from the utility-only structural fit."""
    @property
    def structural_eu_root(self) -> Path:
        """Folder of the utility-only structural EU labels."""
        return STRUCT


def main() -> None:
    """Build the predictor's train (roles 0-3) and validation (role 4) files: Notebook 11's 94 features joined to the
    utility-only EU labels, plus the structural features s_mu_hat, s_sigma_hat and s_v_hat; writes them with a manifest.
    """
    t0 = time.time()
    summary = json.loads((STRUCT / "run_summary.json").read_text())
    names = sorted(p.name for p in (STRUCT / "eu_labels").glob("part-*.parquet"))
    manifest_path = STRUCT / "structural_eu_output_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({"status": "complete", "eu_rows": int(summary["export"]["eu_rows"]),
                                             "em_estimation_fingerprint": hashlib.sha256(json.dumps(summary["config"], sort_keys=True, default=str).encode()).hexdigest()[:16],
                                             "note": "written by build_expanded_predictor_inputs.py for Notebook 11 preparation"}, indent=2))
    config = ExpandedConfig(project_root=SHADOW, run_mode="full", output_root=NB11_OUT)
    prep = M.prepare_eu_prediction_data(config)
    print(f"Notebook 11 preparation: {prep['rows']:,} rows, roles {prep['rows_by_role']} ({time.time() - t0:.0f}s)", flush=True)
    contract = M.augmented_feature_contract(config)
    features = M._feature_columns(contract)

    # pass 1: video sums of r = EU - mu_hat (training roles, and all roles)
    sums = []
    for name in prep["part_names"]:
        e = pq.read_table(STRUCT / "eu_labels" / name, columns=["video_id", "session_role_code", "EU", "mu_hat"]).to_pandas()
        e["r"] = (e["EU"].astype(np.float64) - e["mu_hat"].astype(np.float64))
        e["q"] = e["r"] ** 2
        e["train"] = e["session_role_code"].isin([0, 1, 2, 3])
        e["n"] = 1.0
        a = e.groupby("video_id")[["n", "r"]].sum().rename(columns={"n": "n_all", "r": "s_all"})
        t = e[e["train"]].groupby("video_id")[["n", "r", "q"]].sum().rename(columns={"n": "n_tr", "r": "s_tr", "q": "q_tr"})
        sums.append(a.join(t, how="outer").fillna(0.0))
    g = pd.concat(sums).groupby(level=0).sum()
    tr = g[g["n_tr"] > 0]
    n, S, Q = tr["n_tr"].to_numpy(), tr["s_tr"].to_numpy(), tr["q_tr"].to_numpy()
    N, J = n.sum(), len(tr)
    m_all = S.sum() / N
    within = (Q - S ** 2 / n).sum() / (N - J)
    between = max(((n * (S / n - m_all) ** 2).sum() - (J - 1) * within) / (N - (n ** 2).sum() / N), 1e-12)
    kappa = within / between
    print(f"video effects: training rows {N:,.0f}, videos {J:,}, kappa {kappa:.2f}, between share {between / (between + within):.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ve = pd.DataFrame({"video_id": g.index.to_numpy(np.int64), "n_plays_all": g["n_all"].to_numpy(np.int64),
                       "v_hat_all": (g["s_all"] / (g["n_all"] + kappa)).to_numpy(np.float32),
                       "n_plays_train": g["n_tr"].to_numpy(np.int64)})
    ve.to_parquet(OUT.parent / "video_effects.parquet", index=False)
    n_tr = g["n_tr"]
    s_tr = g["s_tr"]

    # pass 2: write train / validation
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {"train": 0, "validation": 0}
    meta_cols = ["static_row_index", "user_id", "time_ms", "session_role_code"]
    try:
        for name in prep["part_names"]:
            p = pd.read_parquet(config.prepared_parts_root / name, columns=list(dict.fromkeys(meta_cols + ["video_id"] + features + ["EU"])))
            e = pq.read_table(STRUCT / "eu_labels" / name, columns=["static_row_index", "video_id", "EU", "mu_hat", "sigma_hat", "session_role_code"]).to_pandas()
            if not (np.array_equal(p["static_row_index"].to_numpy(), e["static_row_index"].to_numpy())
                    and np.array_equal(p["EU"].to_numpy(np.float32), e["EU"].to_numpy(np.float32))):
                raise AssertionError(f"{name}: prepared rows and EU labels are not row-aligned")
            r = e["EU"].to_numpy(np.float64) - e["mu_hat"].to_numpy(np.float64)
            nj = n_tr.reindex(e["video_id"]).fillna(0).to_numpy()
            sj = s_tr.reindex(e["video_id"]).fillna(0).to_numpy()
            is_train = e["session_role_code"].isin([0, 1, 2, 3]).to_numpy()
            nj = np.where(is_train, nj - 1, nj)
            sj = np.where(is_train, sj - r, sj)
            p["s_mu_hat"] = e["mu_hat"].to_numpy(np.float32)
            p["s_sigma_hat"] = e["sigma_hat"].to_numpy(np.float32)
            p["s_v_hat"] = (sj / (nj + kappa)).astype(np.float32)
            p = p.drop(columns=["video_id"])
            for split, roles in [("train", [0, 1, 2, 3]), ("validation", [4])]:
                part = p[p["session_role_code"].isin(roles)]
                table = pa.Table.from_pandas(part, preserve_index=False)
                if split not in writers:
                    writers[split] = pq.ParquetWriter(OUT / f"{split}.parquet", table.schema, compression="zstd")
                writers[split].write_table(table)
                counts[split] += len(part)
            print(f"  {name}: train {counts['train']:,}, validation {counts['validation']:,}", flush=True)
    finally:
        for w in writers.values():
            w.close()
    if counts["train"] != prep["training_rows"] or counts["validation"] != prep["validation_rows"]:
        raise AssertionError("split row counts differ from the Notebook 11 preparation")
    contract["feature_contract_note"] = "Notebook 11 contract; the expanded run appends s_mu_hat, s_sigma_hat, s_v_hat"
    (OUT / "feature_contract.json").write_text(json.dumps(contract, indent=2))
    out = {"status": "complete", "train_rows": counts["train"], "validation_rows": counts["validation"],
           "rows_by_role": prep["rows_by_role"], "kappa": kappa, "within_video_variance": within,
           "between_video_variance": between, "training_videos": int(J), "training_rows_for_video_effects": int(N),
           "train_users": int(pq.read_table(OUT / "train.parquet", columns=["user_id"])["user_id"].to_pandas().nunique()),
           "seconds": time.time() - t0}
    (OUT / "inputs_manifest.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    main()

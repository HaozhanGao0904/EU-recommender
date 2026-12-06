"""Score full-catalog candidates with EU, completion, video score and the baselines.

`score_candidates_with_baselines` reproduces `kuairand_topq_cloud_worker.
score_candidates` line for line for the first three columns (EU, completion,
video score) and appends one column per baseline, computed from the same
engagement-model input batch (the baselines share the completion ranker's
feature contract and normalization).

Baseline ranking scores (one trained model can feed several columns):
    d2q        sigmoid(output): the predicted within-duration-group quantile.
               Duration does not enter the ranking (primary D2Q recommender).
    d2q_watch  inverse_quantiles[g](sigmoid(output)), g = duration group of the
               candidate's standardized i_video_duration_log1p: the quantile
               mapped back to watch time, as in Zhan et al., Eq. 3
    wtg        output (predicted Watch Time Gain; label-only version)
    dvr        output (predicted WTG from the DVR model, whose input duration
               column is set to 0 after normalization, as in training)
    pda        output (f(u,i); the popularity term is used only in training)

The models to load are listed in `baselines/selected_baselines.json` under
the project root (any subset of d2q, wtg, pda may be present):
    {"d2q": "<model dir>", "wtg": "<model dir>", "pda": "<model dir>",
     "d2q_tables": "<npz path>"}  (paths relative to the project root)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from torch import nn

import kuairand_eu_mlp as eu
import kuairand_multitask_mlp as engagement
import kuairand_post_random_rank_predictions as ranking

BASELINE_NAMES = ["d2q", "wtg", "dvr", "pda"]          # trained models
BASELINE_COLUMNS = ["d2q", "d2q_watch", "wtg", "dvr", "pda"]  # ranking columns, in order
COLUMNS_OF = {"d2q": ["d2q", "d2q_watch"], "wtg": ["wtg"], "dvr": ["dvr"], "pda": ["pda"]}
SELECTION_FILE = "baselines/selected_baselines.json"


class BaselineMLP(nn.Module):
    """Same layout and state-dict keys as train_baseline_mlp.BaselineMLP."""

    def __init__(self, contract: dict[str, Any], hidden_sizes: tuple[int, ...], dropout: float):
        """Build the completion model's feature encoder, an MLP trunk of the given widths (SiLU, dropout) and a scalar head.
        """
        super().__init__()
        self.encoder = engagement.FeatureEncoder(contract)
        layers: list[nn.Module] = []
        width = self.encoder.output_dimension
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(dropout)])
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, continuous, binary, one_hot, embedding) -> torch.Tensor:
        """Return the scalar output for each row."""
        return self.head(self.trunk(self.encoder(continuous, binary, one_hot, embedding))).squeeze(1)


def load_baselines(project_root: Path, model_objects: tuple) -> dict[str, Any]:
    """Load the selected baseline checkpoints onto the scoring device."""
    resources, _, _, device, _ = model_objects
    project_root = Path(project_root)
    selection = json.loads((project_root / SELECTION_FILE).read_text())
    contract = resources["engagement_spec"]["feature_contract"]
    loaded: dict[str, Any] = {"device": device, "models": {}, "describe": {}}
    present = [name for name in BASELINE_NAMES if name in selection]
    if not present:
        raise ValueError("selected_baselines.json names no baseline model")
    loaded["columns"] = [column for name in present for column in COLUMNS_OF[name]]
    for name in present:
        model_dir = project_root / selection[name]
        spec = json.loads((model_dir / "model_spec.json").read_text())
        if spec["method"] != name:
            raise AssertionError(f"{model_dir} holds a {spec['method']} model, not {name}")
        if spec["feature_contract"] != contract:
            raise AssertionError(f"{name} was trained with a different feature contract")
        model = BaselineMLP(contract, tuple(spec["architecture"]["hidden_sizes"]),
                            float(spec["architecture"]["dropout_after_each_hidden_layer"]))
        checkpoint = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        loaded["models"][name] = model.to(device).eval()
        loaded.setdefault("zeroed", {})[name] = [contract["continuous_features"].index(f)
                                                 for f in spec.get("zeroed_input_features", [])]
        loaded["describe"][name] = {"dir": selection[name], "best_epoch": int(checkpoint["best_epoch"]),
                                    "gamma": spec.get("gamma")}
    if "d2q" not in present:
        return loaded
    tables = np.load(project_root / selection["d2q_tables"])
    loaded["d2q_boundaries"] = np.asarray(tables["group_boundaries"], dtype=np.float64)
    loaded["d2q_inverse"] = np.asarray(tables["inverse_quantiles"], dtype=np.float64)
    loaded["d2q_grid"] = np.asarray(tables["probability_grid"], dtype=np.float64)
    return loaded


def d2q_watch_time(quantile: np.ndarray, duration_feature: np.ndarray, baselines: dict[str, Any]) -> np.ndarray:
    """Map predicted within-group quantiles back to watch time (seconds)."""
    group = np.searchsorted(baselines["d2q_boundaries"], duration_feature, side="right")
    out = np.empty(len(quantile), dtype=np.float64)
    for g in np.unique(group):
        chosen = group == g
        out[chosen] = np.interp(quantile[chosen], baselines["d2q_grid"], baselines["d2q_inverse"][g])
    return out


def baseline_columns(table: pa.Table, chosen: np.ndarray, inputs: dict[str, torch.Tensor],
                     baselines: dict[str, Any]) -> np.ndarray:
    """Score the chosen rows with every baseline model and return one column per ranking score.

    DVR sees its zeroed inputs (duration set to 0); D2Q_watch maps D2Q's predicted quantile back to watch time.
    """
    outputs = {}
    for name, model in baselines["models"].items():
        model_inputs = inputs
        zeroed = baselines.get("zeroed", {}).get(name, [])
        if zeroed:
            continuous = inputs["continuous"].clone()
            continuous[:, zeroed] = 0.0
            model_inputs = {**inputs, "continuous": continuous}
        outputs[name] = model(**model_inputs).detach().double().cpu().numpy()
    columns = {}
    if "d2q" in outputs:
        quantile = 1.0 / (1.0 + np.exp(-outputs["d2q"]))
        duration = np.asarray(table["i_video_duration_log1p"].to_numpy(zero_copy_only=False), dtype=np.float64)[chosen]
        columns["d2q"] = quantile
        columns["d2q_watch"] = d2q_watch_time(quantile, duration, baselines)
    for name in ["wtg", "dvr", "pda"]:
        if name in outputs:
            columns[name] = outputs[name]
    return np.stack([columns[name] for name in baselines["columns"]], axis=1)


def score_candidates_with_baselines(frame, model_objects: tuple, baselines: dict[str, Any],
                                    batch_rows: int = 65_536) -> np.ndarray:
    """Columns: EU, completion, video score, then baselines["columns"] in order."""
    resources, eu_model, engagement_model, device, _ = model_objects
    table = frame.to_arrow()
    zeros = pa.array(np.zeros(frame.height, dtype=np.float32))
    table = table.append_column("EU", zeros)
    for name in engagement.TARGET_COLUMNS + engagement.MASK_COLUMNS:
        table = table.append_column(name, zeros)
    score = np.empty((frame.height, 3 + len(baselines["columns"])), dtype=np.float64)
    weights = np.asarray([resources["head_weights"]["weights_on_raw_probabilities"][h] for h in engagement.TARGET_COLUMNS])
    with torch.inference_mode():
        for start in range(0, frame.height, batch_rows):
            stop = min(start + batch_rows, frame.height)
            chosen = np.arange(start, stop, dtype=np.int64)
            eb = eu._model_batch(table, chosen, resources["eu_spec"]["feature_contract"], resources["eu_statistics"])
            mb = engagement._batch_from_table(table, chosen, resources["engagement_spec"]["feature_contract"], resources["engagement_statistics"])
            out = eu_model(**ranking._move_model_inputs(eb, device)).cpu().numpy()
            engagement_inputs = ranking._move_model_inputs(mb, device)
            prob = torch.sigmoid(engagement_model(**engagement_inputs)).cpu().numpy()
            score[start:stop, 0] = out * resources["eu_statistics"]["target_scale"] + resources["eu_statistics"]["target_center"]
            score[start:stop, 1] = prob[:, engagement.TARGET_COLUMNS.index("y_complete")]
            score[start:stop, 2] = prob.astype(np.float64) @ weights + resources["head_weights"]["score_intercept"]
            score[start:stop, 3:] = baseline_columns(table, chosen, engagement_inputs, baselines)
    if not np.isfinite(score).all():
        raise AssertionError("A candidate score is nonfinite")
    return score

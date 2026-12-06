"""Context coefficients of the structural model's second link (mental state -> log watch ratio).

Model (fitted in kuairand_structural_eu_utility_only_expanded_v1): given the latent state z in {0, 1} (1 = interested,
i.e. utility above the user's threshold), the log watch ratio is normal with mean
    m_z = category effect + level-2 deviation + x' beta_z + tab/activity/upload effects,
where x holds 22 context features, each standardized with the frozen original-sample spec (binary features left as 0/1).
This script reads beta_z (`mean_beta`, shape 2 x 22) from the saved fit and writes
results/tables/link2_coefficients.md: every coefficient (units: log watch ratio per 1 SD, or per 0 -> 1 for binary features),
the implied duration elasticity, and the position and time-of-day profiles.
Usage: python paper/link2_coefficients.py [repo root]"""
import io, json, sys, zipfile, pickle, collections
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
P = ROOT / "processed_data_KuaiRand"
FIT = P / "kuairand_structural_eu_utility_only_expanded_v1" / "final_state_dict.pt"
SPEC = P / "kuairand_structural_eu_estimation_v1" / "measurement_feature_spec.json"
DURATION_LOG1P_SD_RAW = 1.1338642792812574  # notebook 02 standardization of log1p(duration in s), kuairand_static_preprocessing_summary.json


def load_state_dict(path: Path) -> dict:
    """Read a torch state_dict saved with torch.save without needing torch (float/int tensors only)."""
    try:
        import torch
        return {k: v.detach().cpu().numpy() for k, v in torch.load(path, map_location="cpu").items()}
    except ImportError:
        pass
    dtypes = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}
    z = zipfile.ZipFile(path); root = z.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        """Unpickler for a torch checkpoint that rebuilds tensors as NumPy arrays, so torch is not needed."""

        def find_class(self, module, name):
            """Replace torch's tensor-rebuild and OrderedDict hooks with NumPy-based ones; other classes load as usual.
            """
            if name == "_rebuild_tensor_v2":
                def rebuild(storage, offset, size, stride, *args):
                    """Rebuild a tensor as a NumPy array from its storage, offset, shape and strides (a scalar for empty shapes).
                    """
                    if len(size) == 0:
                        return storage[offset]
                    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=[s * storage.itemsize for s in stride]).copy()
                return rebuild
            if name == "_rebuild_parameter":
                return lambda data, *args: data
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if name.endswith("Storage"):
                return name
            return super().find_class(module, name)

        def persistent_load(self, pid):
            """Read a tensor storage from the checkpoint's zip archive as a 1-D NumPy array of the storage's dtype."""
            _, storage_type, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dtypes.get(storage_type, np.float32))

    return Unpickler(io.BytesIO(z.read(f"{root}/data.pkl"))).load()


def main() -> None:
    """Write results/tables/link2_coefficients.md: the second-link coefficients of every context feature in each state,
    the duration elasticity of watch ratio and watch time, and the position and hour-of-day profiles.
    """
    state = load_state_dict(FIT)
    spec = json.loads(SPEC.read_text())
    names, stats = spec["mean_numeric_active"], spec["numeric_statistics"]
    beta = np.asarray(state["mean_beta"], dtype=float)  # (state, feature); state 0 = not interested, 1 = interested
    assert beta.shape == (2, len(names))
    out = ["# Second-link context coefficients (log watch ratio)", "",
           "Units: change in log watch ratio per 1 standard deviation of the feature (per 0 -> 1 for binary features). "
           "0.1 is roughly a 10% higher watch ratio.", "",
           f"Average category intercept by state (log watch ratio): not interested {np.asarray(state['mean_category']).mean(1)[0]:+.3f}, "
           f"interested {np.asarray(state['mean_category']).mean(1)[1]:+.3f}.", "",
           "| Feature | Not interested | Interested |", "|---|---|---|"]
    out += [f"| `{n}` | {beta[0, j]:+.4f} | {beta[1, j]:+.4f} |" for j, n in enumerate(names)]
    # duration: d log(watch ratio) / d log(duration); play-time elasticity = 1 + that
    j = names.index("i_video_duration_log1p")
    ratio_elasticity = beta[:, j] / (stats["i_video_duration_log1p"]["std"] * DURATION_LOG1P_SD_RAW)
    out += ["", "## Duration", "",
            f"Elasticity of the watch ratio with respect to video duration: not interested {ratio_elasticity[0]:+.3f}, interested {ratio_elasticity[1]:+.3f}. "
            f"Elasticity of seconds watched (1 + the above): not interested {1 + ratio_elasticity[0]:+.3f}, interested {1 + ratio_elasticity[1]:+.3f}. "
            f"Doubling the duration multiplies the watch ratio by {2 ** ratio_elasticity[0]:.2f} (not interested) and {2 ** ratio_elasticity[1]:.2f} (interested)."]
    jp, jq = names.index("base_session_position"), names.index("base_session_position_sq")
    sp, sq = stats["base_session_position"], stats["base_session_position_sq"]
    out += ["", "## Position in the session (block rank / number of blocks; 0 = start, 1 = end)", "", "| Position | Not interested | Interested |", "|---|---|---|"]
    for p in [0.1, 0.25, 0.5, 0.75, 1.0]:
        e = beta[:, jp] * (p - sp["mean"]) / sp["std"] + beta[:, jq] * (p * p - sq["mean"]) / sq["std"]
        out.append(f"| {p:g} | {e[0]:+.4f} | {e[1]:+.4f} |")
    js, jc = names.index("ctx_time_sin"), names.index("ctx_time_cos")
    ss, sc = stats["ctx_time_sin"], stats["ctx_time_cos"]
    out += ["", "## Hour of day (Beijing time; one sine-cosine pair, so peak and trough are 12 h apart by construction)", "",
            "| Hour | Not interested | Interested |", "|---|---|---|"]
    for h in range(0, 24, 3):
        th = 2 * np.pi * h / 24
        e = beta[:, js] * (np.sin(th) - ss["mean"]) / ss["std"] + beta[:, jc] * (np.cos(th) - sc["mean"]) / sc["std"]
        out.append(f"| {h} | {e[0]:+.4f} | {e[1]:+.4f} |")
    dest = ROOT / "results" / "tables"; dest.mkdir(parents=True, exist_ok=True)
    (dest / "link2_coefficients.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

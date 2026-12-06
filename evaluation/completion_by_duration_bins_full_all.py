"""ALL-BASELINES COPY: EU vs every baseline (completion, D2Q, D2Q_watch, WTG, DVR, PDA); outputs in completion_by_duration_all/.
FULL-CATALOG COPY (7,571 items incl. ads and picture posts; frame from ope_baselines_levels_90ci.py; k = round(q * 7571 / 100)).
Is EU's aggregate completion loss to the completion-only ranker (and PDA) a composition effect (Simpson's paradox)?

Data: evaluation/with_level_ci/analysis_frame.parquet (full catalog, 1,053,068 covered random exposures; rows with mask_y_complete == 1).
For ranker r and Top-q set S_r(q) (full-catalog rank <= round(q * 7571 / 100)), and duration bin b:
    n_{r,b}  = # selected exposures in bin b,   c_{r,b} = # of them completed,   rate_{r,b} = c_{r,b} / n_{r,b}
    w_{r,b}  = n_{r,b} / sum_b n_{r,b}           (ranker r's duration mix)
Aggregate gap      G   = sum_b w_{E,b} rate_{E,b} - sum_b w_{C,b} rate_{C,b}                      (E = EU, C = comparator)
Kitagawa split     G   = sum_b (w_{E,b} - w_{C,b}) * (rate_{E,b} + rate_{C,b}) / 2      [composition]
                       + sum_b (rate_{E,b} - rate_{C,b}) * (w_{E,b} + w_{C,b}) / 2      [within-bin]   (exact; needs both n > 0 in every bin)
Standardized gaps over "common" bins (both n >= MIN_N), weights renormalized on those bins:
    std_to_C = sum_b w_{C,b} (rate_{E,b} - rate_{C,b}),   std_to_E = sum_b w_{E,b} (rate_{E,b} - rate_{C,b}); coverage = share of that ranker's
    selected rows inside the common bins.
Intervals: 500 multinomial user-cluster bootstrap draws (seed 20261106 + 1), 90% percentile intervals; every quantity recomputed per draw.
Two binnings: FINE (15 bins, 1-s bins between 7 and 12 s) and COARSE (5 bins) as a sensitivity check.
Usage: python completion_by_duration_bins.py <project root>"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
R = Path(sys.argv[1]); EV = R / "processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci"
OUT = EV / "completion_by_duration_all"; OUT.mkdir(exist_ok=True)
N_KEPT, MIN_N = 7571, 50
BINS = {"fine": [0, 7, 8, 9, 10, 11, 12, 14, 16, 20, 25, 30, 45, 60, 120, np.inf], "coarse": [0, 10, 20, 45, 120, np.inf]}
RANK = {"EU": "rank_eu_raw_history", "completion": "rank_completion_13d", "D2Q": "rank_d2q", "D2Q_watch": "rank_d2q_watch", "WTG": "rank_wtg", "DVR": "rank_dvr", "PDA": "rank_pda"}
df = pd.read_parquet(EV / "analysis_frame.parquet")
df = df[df.mask_y_complete == 1].reset_index(drop=True)
dur = df.duration_ms.to_numpy() / 1000; y = df.y_complete.to_numpy().astype(float)
_, u = np.unique(df.user_id.to_numpy(), return_inverse=True); U = u.max() + 1
W = np.random.default_rng(20261106 + 1).multinomial(U, np.full(U, 1.0 / U), size=500).astype(float)
print(f"rows {len(df):,}; users {U:,}; random completion {100 * y.mean():.2f}%", flush=True)

def per_draw(sel, b, nb):
    """(point, draws) arrays of selected counts and completions per bin; draws shape (500, nb)."""
    n_u = np.zeros((U, nb)); c_u = np.zeros((U, nb))
    np.add.at(n_u, (u[sel], b[sel]), 1.0); np.add.at(c_u, (u[sel], b[sel]), y[sel])
    return (n_u.sum(0), c_u.sum(0)), (W @ n_u, W @ c_u)

def stats(nE, cE, nC, cC, common):
    """Aggregate gap, Kitagawa split, standardized gaps; arrays may be (nb,) or (draws, nb)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rE, rC = cE / nE, cC / nC
        wE, wC = nE / nE.sum(-1, keepdims=True), nC / nC.sum(-1, keepdims=True)
        agg = cE.sum(-1) / nE.sum(-1) - cC.sum(-1) / nC.sum(-1)
        both = (nE > 0) & (nC > 0)
        comp = np.where(both, (wE - wC) * (rE + rC) / 2, 0).sum(-1)
        within = np.where(both, (rE - rC) * (wE + wC) / 2, 0).sum(-1)
        m = common
        wCc, wEc = np.where(m, nC, 0), np.where(m, nE, 0)
        std_C = np.where(m, (rE - rC) * wCc, 0).sum(-1) / wCc.sum(-1)
        std_E = np.where(m, (rE - rC) * wEc, 0).sum(-1) / wEc.sum(-1)
        cov_C, cov_E = wCc.sum(-1) / nC.sum(-1), wEc.sum(-1) / nE.sum(-1)
    return {"aggregate_gap": agg, "composition": comp, "within_bin": within, "std_to_comparator_mix": std_C, "std_to_EU_mix": std_E,
            "coverage_comparator": cov_C, "coverage_EU": cov_E, "both_nonempty_all_bins": both.all(-1) if both.ndim == 1 else both.all(-1).mean()}

bin_rows, sum_rows = [], []
for bname, edges in BINS.items():
    b = np.digitize(dur, edges[1:-1]); nb = len(edges) - 1
    labels = [f"[{edges[i]:g}, {edges[i+1]:g})" for i in range(nb)]
    for q in [0.5, 1, 2, 5, 10]:
        k = int(round(q * N_KEPT / 100))
        pts, drs = {}, {}
        for r, col in RANK.items():
            pts[r], drs[r] = per_draw(df[col].to_numpy() <= k, b, nb)
        for comp in ["completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]:
            (nE, cE), (nC, cC) = pts["EU"], pts[comp]
            (dnE, dcE), (dnC, dcC) = drs["EU"], drs[comp]
            common = (nE >= MIN_N) & (nC >= MIN_N)
            pt = stats(nE, cE, nC, cC, common); dr = stats(dnE, dcE, dnC, dcC, common)
            row = {"binning": bname, "q": q, "comparator": comp, "common_bins": int(common.sum()), "kitagawa_exact": bool(pt["both_nonempty_all_bins"])}
            for key in ["aggregate_gap", "composition", "within_bin", "std_to_comparator_mix", "std_to_EU_mix"]:
                v = dr[key][np.isfinite(dr[key])]
                row[key] = 100 * pt[key]; row[key + "_lo"], row[key + "_hi"] = 100 * np.quantile(v, .05), 100 * np.quantile(v, .95)
            row["coverage_comparator"], row["coverage_EU"] = pt["coverage_comparator"], pt["coverage_EU"]
            sum_rows.append(row)
            with np.errstate(invalid="ignore", divide="ignore"):
                dd = dcE / dnE - dcC / dnC
            for i in range(nb):
                lo, hi = (np.nanquantile(dd[:, i], [.05, .95]) if common[i] else (np.nan, np.nan))
                bin_rows.append({"binning": bname, "q": q, "comparator": comp, "bin_s": labels[i], "n_EU": int(nE[i]), "n_comp": int(nC[i]),
                                 "rate_EU": 100 * cE[i] / nE[i] if nE[i] else np.nan, "rate_comp": 100 * cC[i] / nC[i] if nC[i] else np.nan,
                                 "diff": 100 * (cE[i] / nE[i] - cC[i] / nC[i]) if common[i] else np.nan, "lo": 100 * lo, "hi": 100 * hi,
                                 "share_EU": nE[i] / nE.sum(), "share_comp": nC[i] / nC.sum()})
bins_df, sum_df = pd.DataFrame(bin_rows), pd.DataFrame(sum_rows)
bins_df.to_csv(OUT / "completion_by_duration_bins.csv", index=False); sum_df.to_csv(OUT / "completion_decomposition.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
f = lambda r, k: f"{r[k]:+.2f} [{r[k+'_lo']:+.2f}, {r[k+'_hi']:+.2f}]"
for bname in BINS:
    s = sum_df[sum_df.binning == bname].copy()
    for k in ["aggregate_gap", "composition", "within_bin", "std_to_comparator_mix", "std_to_EU_mix"]:
        s[k + "_ci"] = s.apply(lambda r: f(r, k), axis=1)
    print(f"\n=== {bname} bins: EU minus comparator, completion rate (pp)")
    print(s[["comparator", "q", "aggregate_gap_ci", "composition_ci", "within_bin_ci", "std_to_comparator_mix_ci", "coverage_EU",
             "std_to_EU_mix_ci", "coverage_comparator", "common_bins", "kitagawa_exact"]].round(3).to_string(index=False))
x = bins_df[(bins_df.binning == "fine") & (bins_df.comparator == "completion") & bins_df.q.isin([1, 5, 10])].copy()
x["cell"] = x.apply(lambda r: (f"{r.rate_EU:.1f} vs {r.rate_comp:.1f}: {r['diff']:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" if np.isfinite(r["diff"]) else f"n={r.n_EU}/{r.n_comp}"), axis=1)
print("\n=== fine bins, EU vs completion: rate_EU vs rate_comp: diff [90% CI] (cells with n < 50 on either side show n_EU/n_comp)")
print(x.pivot_table(index="bin_s", columns="q", values="cell", aggfunc="first").reindex([f"[{a:g}, {b:g})" for a, b in zip(BINS['fine'][:-1], BINS['fine'][1:])]).to_string())
y2 = bins_df[(bins_df.binning == "fine") & (bins_df.comparator == "completion") & bins_df.q.isin([1, 5, 10])]
print("\n=== duration mix (share of selected rows) EU / completion, fine bins")
print(y2.assign(m=lambda t: t.share_EU.map("{:.3f}".format) + " / " + t.share_comp.map("{:.3f}".format)).pivot_table(index="bin_s", columns="q", values="m", aggfunc="first")
      .reindex([f"[{a:g}, {b:g})" for a, b in zip(BINS['fine'][:-1], BINS['fine'][1:])]).to_string())

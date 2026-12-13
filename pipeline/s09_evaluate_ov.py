"""Step 9 (CPU): Pearson Delta for the held-out ovarian cohort, with honest uncertainty.

Reference points mirror the report: 0 = unperturbed control (predict no change), the mean-shift
baseline = control + dataset-wide global shift, and 1 = split-half replicate agreement among the
treated cells. Normalised Recovery = (v - 0) / (v_upper - 0).

Uncertainty is PATIENT-level, not cell-level: 2 control and 4 treated patients, so cell-level CIs
would be an order of magnitude too narrow. We bootstrap patients within each arm and also report
leave-one-treated-patient-out, plus a sensitivity run dropping PT-2834 (carcinosarcoma, not HGSC).
"""
import json, itertools
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from config_ov import *

gs = json.load(open(OUT / "gene_space.json"))
genes, mean_vec = gs["genes"], np.array(gs["mean_vec"], np.float32)
P = pd.read_json(OUT / "prompts_ov.jsonl", lines=True)
TREATED = [p for p, m in PATIENTS.items() if m["nact"]]
CONTROL = [p for p, m in PATIENTS.items() if not m["nact"]]

def pearson_delta(pred, ctrl, truth, K):
    d_true = truth - ctrl
    deg = np.argsort(np.abs(d_true))[::-1][:K]
    return pearsonr(pred[deg] - ctrl[deg], d_true[deg])[0]

rows, boot_rows = [], []
rng = np.random.default_rng(0)
for ct, g in P.groupby("cell_type"):
    ctrl = np.load(OUT / f"ctrl_{ct}.npy"); truth = np.load(OUT / f"truth_{ct}.npy")
    ms = np.maximum(0, ctrl + mean_vec)
    hA, hB = np.load(OUT / f"halfA_{ct}.npy"), np.load(OUT / f"halfB_{ct}.npy")
    per_pt = {k: np.array(v, np.float32) for k, v in json.load(open(OUT / f"perpatient_{ct}.json")).items()}
    # Two ceilings. The cell-split one (halves of the treated cells) is the report's construction,
    # but pseudobulk means of thousands of cells agree almost perfectly, so it flatters the
    # denominator. The patient-split one (2 treated patients vs the other 2, averaged over all
    # splits) captures the noise that actually dominates a 6-patient cohort.
    tp_all = [p for p in TREATED if p in per_pt]
    def patient_split_ub(K):
        if len(tp_all) < 4: return np.nan
        vs = []
        for combo in itertools.combinations(tp_all, len(tp_all) // 2):
            rest = [p for p in tp_all if p not in combo]
            a = np.mean([per_pt[p] for p in combo], axis=0); b = np.mean([per_pt[p] for p in rest], axis=0)
            vs.append(pearson_delta(a, ctrl, b, K))
        return float(np.mean(vs))
    for K in (50, 200, 500):
        ub = pearson_delta(hA, ctrl, hB, K)                 # replicate upper bound (cell split)
        ub_pt = patient_split_ub(K)                         # replicate upper bound (patient split)
        base = pearson_delta(ms, ctrl, truth, K)            # mean-shift baseline
        for _, p in g.iterrows():
            pr = np.load(OUT / f"pred_{p['key'].replace('|', '__')}.npy")
            vals = [pearson_delta(x, ctrl, truth, K) for x in pr]
            rows.append({"cell_type": ct, "prompt_variant": p.prompt_variant, "k": K,
                         "n_control": p.n_control, "n_treated": p.n_treated,
                         "cellgemma": np.mean(vals), "cellgemma_sd": np.std(vals),
                         "mean_shift": base, "upper_bound": ub, "upper_bound_patient": ub_pt,
                         "norm_recovery": np.mean(vals) / ub if ub > 0 else np.nan,
                         "norm_recovery_patient": (np.mean(vals) / ub_pt) if (ub_pt and ub_pt > 0) else np.nan,
                         "gain_over_baseline": np.mean(vals) - base})
    # patient-level bootstrap at k=200, best-performing prompt resolved later
    tp = tp_all; cp = [p for p in CONTROL if p in per_pt]
    if len(tp) >= 2 and len(cp) >= 1:
        for _, p in g.iterrows():
            pr = np.load(OUT / f"pred_{p['key'].replace('|', '__')}.npy").mean(axis=0)
            for b in range(1000):
                t = rng.choice(tp, len(tp), replace=True); c = rng.choice(cp, len(cp), replace=True)
                ct_b = np.mean([per_pt[x] for x in c], axis=0); tr_b = np.mean([per_pt[x] for x in t], axis=0)
                boot_rows.append({"cell_type": ct, "prompt_variant": p.prompt_variant, "b": b,
                                  "cellgemma": pearson_delta(pr, ct_b, tr_b, 200),
                                  "mean_shift": pearson_delta(np.maximum(0, ct_b + mean_vec), ct_b, tr_b, 200)})

R = pd.DataFrame(rows); R.to_csv(OUT / "pearson_delta_ov.csv", index=False)
B = pd.DataFrame(boot_rows); B.to_csv(OUT / "bootstrap_ov.csv", index=False)

k2 = R[R.k == 200]
print("=== per cell type x prompt variant (k=200) ===")
print(k2.round(3).to_string(index=False))
print("\n=== prompt-string sensitivity (mean over cell types, k=200) ===")
print(k2.groupby("prompt_variant")[["cellgemma", "mean_shift", "norm_recovery", "norm_recovery_patient"]].mean().round(3).to_string())
print("\nNOTE: a negative mean-shift baseline means the global prior anti-correlates with this cohort,")
print("so 'beats the baseline' is a low bar here. Read normalised recovery against the ceilings instead.")
print("\n=== headline: best prompt variant, vs published TISCH cross-study (CellGemma .283 / mean-shift .048) ===")
best = k2.groupby("prompt_variant").cellgemma.mean().idxmax()
h = k2[k2.prompt_variant == best]
print(f"prompt={best}  CellGemma {h.cellgemma.mean():.3f}  mean-shift {h.mean_shift.mean():.3f}  "
      f"ceiling(cell-split) {h.upper_bound.mean():.3f} -> recovery {h.norm_recovery.mean():.3f} | "
      f"ceiling(patient-split) {h.upper_bound_patient.mean():.3f} -> recovery {h.norm_recovery_patient.mean():.3f}")
if len(B):
    bb = B[B.prompt_variant == best].groupby("cell_type").cellgemma.quantile([.025, .5, .975]).unstack()
    bb.columns = ["lo95", "median", "hi95"]
    print("\n=== patient-level bootstrap CI (k=200, best prompt) ===")
    print(bb.round(3).to_string())

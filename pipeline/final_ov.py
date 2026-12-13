"""Consistent estimator throughout: truth = equal-weight mean of per-patient pseudobulks (the
patient is the unit), control = pooled control pseudobulk the model was actually conditioned on.
Primary prompt = p1_tisch_label (the cohort's own TISCH2 annotation); others reported as a range."""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import pearsonr
pd.set_option('display.width', 250)
res, bundle = sys.argv[1], sys.argv[2]
gs = json.load(open(f"{bundle}/gene_space.json")); mv = np.array(gs["mean_vec"], np.float32)
TREATED = ["PT-5150","PT-6885","PT-4806","PT-2834"]
PV = ["p1_tisch_label","p2_full","p3_agents","p4_bare_agents","p5_generic"]
CTS = ["Malignant","Myeloid","TNK","Plasma","B","Endothelial","Fibroblast"]
def pdelta(pred, ctrl, truth, K=200):
    d = truth - ctrl; deg = np.argsort(np.abs(d))[::-1][:K]
    return pearsonr(pred[deg]-ctrl[deg], d[deg])[0]
rng = np.random.default_rng(7); out = []
for ct in CTS:
    ctrl = np.load(f"{bundle}/ctrl_{ct}.npy")
    per = {k: np.array(v, np.float32) for k, v in json.load(open(f"{bundle}/perpatient_{ct}.json")).items()}
    tp = [p for p in TREATED if p in per]
    truth = np.mean([per[p] for p in tp], axis=0)
    ms = pdelta(np.maximum(0, ctrl + mv), ctrl, truth)
    pts = {pv: pdelta(np.load(f"{res}/pred_{ct}__{pv}.npy").mean(0), ctrl, truth) for pv in PV}
    pr1 = np.load(f"{res}/pred_{ct}__p1_tisch_label.npy").mean(0)
    if len(tp) >= 2:
        v = [pdelta(pr1, ctrl, np.mean([per[x] for x in rng.choice(tp, len(tp), replace=True)], axis=0)) for _ in range(2000)]
        lo, hi, pg = *np.percentile(v, [2.5, 97.5]), float(np.mean(np.array(v) > 0))
    else: lo = hi = pg = np.nan
    out.append({"cell_type": ct, "n_pt": len(tp), "primary_p1": pts["p1_tisch_label"],
                "lo95": lo, "hi95": hi, "P(>0)": pg,
                "prompt_min": min(pts.values()), "prompt_max": max(pts.values()),
                "mean_shift": ms, "ceiling_pt": np.nan})
# patient-split ceiling where 4 treated patients exist
import itertools
for r in out:
    ct = r["cell_type"]; 
    per = {k: np.array(v, np.float32) for k, v in json.load(open(f"{bundle}/perpatient_{ct}.json")).items()}
    tp = [p for p in TREATED if p in per]; ctrl = np.load(f"{bundle}/ctrl_{ct}.npy")
    if len(tp) >= 4:
        vs = [pdelta(np.mean([per[x] for x in c], 0), ctrl, np.mean([per[x] for x in tp if x not in c], 0))
              for c in itertools.combinations(tp, 2)]
        r["ceiling_pt"] = float(np.mean(vs))
F = pd.DataFrame(out)
F["recovery"] = F.primary_p1 / F.ceiling_pt
print("=== FINAL: Pearson delta vs neoadjuvant platinum/taxane, k=200, patient-level ===")
print(F.round(3).to_string(index=False))
print("\npublished TISCH cross-study (9 cohorts pooled): CellGemma 0.283 | mean-shift 0.048 | ceiling 0.880 | recovery 0.32")
m = F[F.cell_type == "Malignant"].iloc[0]
print(f"\nMalignant here: {m.primary_p1:.3f} [{m.lo95:.3f}, {m.hi95:.3f}] | mean-shift {m.mean_shift:.3f} | ceiling {m.ceiling_pt:.3f} | recovery {m.recovery:.2f}")
F.to_csv("/home/claude/ov_results/final_table.csv", index=False)

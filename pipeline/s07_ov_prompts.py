"""Step 7 (CPU): pseudobulks, ground-truth deltas and CellGemma prompts for the held-out OV cohort.

Unit of analysis = cell type. For each type we build a chemo-naive control pseudobulk and the
post-NACT pseudobulk, plus per-patient pseudobulks so the evaluator can resample patients rather
than cells (n=2 control / 4 treated patients: cell-level CIs would be dishonestly narrow).

Conditioning follows the report: this cohort is BOTH an unseen context and an unseen perturbation,
so the prompt carries the dataset-wide global prior (Mean Global prediction), the same regime the
published TISCH cross-study number was produced under.
"""
import json
import numpy as np, pandas as pd, scanpy as sc
from config_ov import *

A = sc.read_h5ad(OUT / "ov_gse147082.h5ad")
genes = list(A.var_names); gidx = {g: i for i, g in enumerate(genes)}
md = {k.upper(): float(v) for k, v in json.load(open(DATA / "tisch_mean_delta_global.json")).items()}
mean_vec = np.array([md.get(g.upper(), 0.0) for g in genes], np.float32)

def pseudobulk(mask):
    """Mean of log-normalised cells — TISCH2 cohorts are used pre-normalised (Table M.4: no re-norm)."""
    X = A[mask].X
    return np.asarray(X.mean(axis=0)).ravel().astype(np.float32)

def sentence(v, k=TOP_K):
    order = np.argsort(v)[::-1]
    return " ".join(genes[i] for i in order[:k] if v[i] > 0)

ct_counts = pd.crosstab(A.obs.cell_type, A.obs.arm)
usable = [c for c in ct_counts.index
          if ct_counts.loc[c].get("control", 0) >= MIN_CELLS_PER_GROUP
          and ct_counts.loc[c].get("treated", 0) >= MIN_CELLS_PER_GROUP]
print("evaluable cell types:", usable)

prompts, rows = [], []
for ct in usable:
    m_ct = (A.obs.cell_type == ct).values
    ctrl = pseudobulk(m_ct & (A.obs.arm == "control").values)
    truth = pseudobulk(m_ct & (A.obs.arm == "treated").values)
    baseline = np.maximum(0.0, ctrl + mean_vec)
    np.save(OUT / f"ctrl_{ct}.npy", ctrl); np.save(OUT / f"truth_{ct}.npy", truth)

    # per-patient pseudobulks for patient-level resampling
    per_pt = {}
    for pt in A.obs.patient.unique():
        m = m_ct & (A.obs.patient == pt).values
        if m.sum() >= MIN_CELLS_PER_GROUP: per_pt[pt] = pseudobulk(m).tolist()
    json.dump(per_pt, open(OUT / f"perpatient_{ct}.json", "w"))

    # split-half replicate upper bound: how well treated cells predict treated cells
    idx = np.where(m_ct & (A.obs.arm == "treated").values)[0]
    rng = np.random.default_rng(0); rng.shuffle(idx); h = len(idx) // 2
    for tag, half in (("A", idx[:h]), ("B", idx[h:])):
        m = np.zeros(A.n_obs, bool); m[half] = True
        np.save(OUT / f"half{tag}_{ct}.npy", pseudobulk(m))

    src, mg = sentence(ctrl), sentence(baseline)
    for pkey, ptext in TREATMENT_PROMPTS.items():
        prompts.append({"key": f"{ct}|{pkey}", "cell_type": ct, "prompt_variant": pkey,
                        "treatment_text": ptext,
                        "n_control": int(ct_counts.loc[ct, "control"]),
                        "n_treated": int(ct_counts.loc[ct, "treated"]),
                        "patients": list(per_pt),
                        "prompt": f"{PREAMBLE}\n\n{ptext}\n\nSource: {src}\n\n"
                                  f"Mean Global prediction: {mg}\nTarget: "})
    d = truth - ctrl
    rows.append({"cell_type": ct, "n_control": int(ct_counts.loc[ct, "control"]),
                 "n_treated": int(ct_counts.loc[ct, "treated"]), "n_patients": len(per_pt),
                 "n_abs_delta_gt_0.5": int((np.abs(d) > 0.5).sum()), "max_abs_delta": round(float(np.abs(d).max()), 2)})

json.dump({"genes": genes, "mean_vec": mean_vec.tolist()}, open(OUT / "gene_space.json", "w"))
pd.DataFrame(prompts).to_json(OUT / "prompts_ov.jsonl", orient="records", lines=True)
print(pd.DataFrame(rows).to_string(index=False))
print(f"\n{len(prompts)} prompts ({len(usable)} cell types x {len(TREATMENT_PROMPTS)} prompt variants)")

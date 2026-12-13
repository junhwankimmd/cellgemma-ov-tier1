"""Step 6 (CPU): GEO raw counts -> QC'd, normalised, cell-typed AnnData for OV_GSE147082.

Six per-patient CSVs (genes x cells, raw counts). Treatment arm comes from the GEO series matrix,
not from our own guess. Cell typing is Leiden + marker scoring into the major compartments the
source paper describes, because the comparison CellGemma is scored on is per cellular context.
"""
import json, sys, tarfile
import gc
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy import sparse
from config_ov import *

sc.settings.verbosity = 1
sc.settings.n_jobs = 1
genes_tisch = list(json.load(open(DATA / "tisch_mean_delta_global.json")).keys())
gene_set = {g.upper() for g in genes_tisch}

adatas = []
for pid, meta in PATIENTS.items():
    f = RAW / f"{meta['gsm']}_{pid}.csv.gz"
    # Subset to the decoder gene space and go sparse BEFORE concat: the dense union of six
    # per-patient matrices (~35k genes) does not fit in memory.
    hdr = pd.read_csv(f, index_col=0, nrows=0)
    df = pd.read_csv(f, index_col=0, dtype={c: np.float32 for c in hdr.columns})   # genes x cells
    df = df[~df.index.duplicated()]
    df = df.loc[df.index.str.upper().isin(gene_set)]
    X = sparse.csr_matrix(df.to_numpy().T)                    # cells x genes
    a = ad.AnnData(X, obs=pd.DataFrame(index=[f"{pid}_{b}" for b in df.columns]),
                   var=pd.DataFrame(index=df.index.astype(str)))
    del df
    a.obs["patient"] = pid
    a.obs["arm"] = "treated" if meta["nact"] else "control"
    a.obs["histology"] = meta["histology"]
    adatas.append(a)
    print(f"{pid}: {a.n_obs} cells x {a.n_vars} genes ({a.obs['arm'].iloc[0]})", flush=True)
    gc.collect()

A = ad.concat(adatas, join="outer", fill_value=0)
A.var_names_make_unique()
del adatas; gc.collect()
print("concat:", A.shape, "| arms:", A.obs.arm.value_counts().to_dict())

# QC
A.var["mt"] = A.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(A, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
keep = (A.obs.n_genes_by_counts >= MIN_GENES) & (A.obs.pct_counts_mt <= MAX_MITO * 100)
print(f"QC: keep {int(keep.sum())}/{A.n_obs}")
A = A[keep].copy()
A.layers["counts"] = A.X.copy()

# Normalise to the TISCH2 convention, then restrict to the tisch decoder's gene universe
sc.pp.normalize_total(A, target_sum=TARGET_SUM); sc.pp.log1p(A)
upper2name = {v.upper(): v for v in A.var_names}
present = [g for g in genes_tisch if g.upper() in upper2name]
A = A[:, [upper2name[g.upper()] for g in present]].copy(); gc.collect()
A.uns["gene_space"] = present
print(f"gene space: {len(present)}/{len(genes_tisch)} of the tisch decoder genes present")

# Clustering on a copy (scaling must not touch the matrix we pseudobulk from)
W = A.copy()
sc.pp.highly_variable_genes(W, n_top_genes=2000, batch_key="patient")
W = W[:, W.var.highly_variable].copy()
sc.pp.scale(W, max_value=10); sc.tl.pca(W, n_comps=30)
sc.pp.neighbors(W, n_neighbors=15); sc.tl.leiden(W, resolution=1.0, key_added="leiden", flavor="igraph", n_iterations=2)
A.obs["leiden"] = W.obs["leiden"].values
print("clusters:", A.obs.leiden.nunique())

# Marker scoring -> label each cluster by its top-scoring compartment
for ct, mk in MARKERS.items():
    present_mk = [g for g in mk if g in A.var_names]
    sc.tl.score_genes(A, present_mk, score_name=f"sc_{ct}")
scores = A.obs[[f"sc_{c}" for c in MARKERS]].groupby(A.obs.leiden, observed=True).mean()
scores.columns = list(MARKERS)
A.obs["cell_type"] = A.obs.leiden.map(scores.idxmax(axis=1)).astype(str)
print(scores.round(2).to_string())
print("\ncell types:"); print(pd.crosstab(A.obs.cell_type, A.obs.arm).to_string())
print("\nper patient:"); print(pd.crosstab(A.obs.cell_type, A.obs.patient).to_string())

A.write(OUT / "ov_gse147082.h5ad")
A.obs[["patient","arm","histology","leiden","cell_type"]].to_csv(OUT / "cell_metadata.csv")
print("\nwrote", OUT / "ov_gse147082.h5ad")

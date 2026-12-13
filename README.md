# CellGemma on the held-out TISCH2 ovarian cohort (OV_GSE147082)

An independent, per-cell-type evaluation of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
on one of the nine cross-study held-out clinical cohorts named in Table A.1 of the
CellGemma technical report.

The headline: **the malignant compartment reproduces the published TISCH2 cross-study
figure; every other compartment is at or below zero.**

Discussion thread: [google/cellgemma-e4b #39](https://huggingface.co/google/cellgemma-e4b/discussions/39)

## Why this cohort

`OV_GSE147082` is the only gynaecologic cohort in Table A.1 and it sits in the held-out
cross-study set. Unlike the Tahoe-100M conditions, where split membership is not
published (see discussion [#1](https://huggingface.co/google/cellgemma-e4b/discussions/1)),
its exclusion from training is stated rather than inferred.

Six patients from GSE147082: two untreated, four after neoadjuvant platinum/taxane.
9,885 cells after QC, 16,625 of 18,542 `tisch`-decoder genes present.

## Result

Pearson Δ on the top 200 true DEGs by |Δ|, patient-level, prompt
`"Neoadjuvant platinum/taxane chemo"`. Control is the pooled untreated pseudobulk the
model was conditioned on. Ceilings are split-half replicate correlations with the
halves split by patient.

| Cell type | Treated pts | Pearson Δ | 95% CI | Mean-shift | Ceiling |
| --- | --- | --- | --- | --- | --- |
| Malignant | 4 | 0.275 | 0.136 – 0.308 | 0.059 | 0.834 |
| Plasma | 2 | 0.125 | −0.158 – 0.237 | −0.195 | — |
| Endothelial | 2 | −0.061 | −0.318 – 0.158 | −0.061 | — |
| Myeloid | 2 | −0.063 | −0.210 – 0.135 | −0.079 | — |
| Fibroblast | 4 | −0.118 | −0.209 – −0.060 | −0.205 | 0.764 |
| T/NK | 2 | −0.176 | −0.276 – −0.007 | −0.176 | — |
| B | 1 | −0.231 | — | −0.249 | — |

Only Malignant and Fibroblast had enough treated patients for a patient-split ceiling.
At 0.834 and 0.764, the ceiling is not what limits the non-malignant compartments.

### Compartment composition

UMI share by compartment, which moves substantially between arms:

| Compartment | Untreated | Treated |
| --- | --- | --- |
| Malignant | 56.9% | 37.5% |
| Fibroblast | 23.8% | 46.9% |
| T/NK | 6.4% | 3.0% |
| Myeloid | 4.6% | 4.9% |
| Plasma | 4.6% | 4.4% |
| B | 2.5% | 0.6% |
| Endothelial | 0.9% | 2.6% |

## Two things to read before trusting these numbers

### 1. The estimator was corrected after the first run

`pipeline/s09_evaluate_ov.py` is the first-pass evaluation. Its bootstrap resampled
**both** the control and the treated arm, so the predicted delta (`pred − ctrl_b`) and
the true delta (`true_b − ctrl_b`) shared the same `−ctrl_b` noise term. That shared
term manufactures correlation, and it made the compartments that were *abstaining*
look best (Fibroblast median +0.72, T/NK +0.78).

`pipeline/final_ov.py` is the authoritative analysis. It holds the control fixed —
it is what the model was conditioned on — and resamples the treated arm only. Truth is
the equal-weight mean of per-patient pseudobulks.

**The notebook's stored outputs come from `s09` and are superseded.** They are left in
place deliberately rather than re-run, so the correction is auditable. The tables above
and in the HF thread come from `final_ov.py` (`data/out/final_table.csv`).

### 2. The matrices were rebuilt, not downloaded

TISCH2's processed matrices were not reachable (`tisch.compbio.cn` returns 404), so
they were rebuilt from the GEO raw counts with a standard recipe: `normalize_total`
to 1e4, `log1p`, Leiden clustering, marker scoring for cell-type assignment
(`pipeline/s06_build_ov_dataset.py`, markers in `pipeline/config_ov.py`).

These are therefore **not TISCH2's own matrices**. Any difference in TISCH2's
preprocessing — different QC thresholds, a different clustering resolution, a
different label set — will show up in these numbers. This is the single most
likely source of disagreement with the published row.

## Reproducing

```bash
pip install scanpy leidenalg igraph anndata transformers accelerate safetensors scipy

cd pipeline
python s06_build_ov_dataset.py     # GEO raw -> ov_gse147082.h5ad  (~5 min, needs ~7 GB RAM)
python s07_ov_prompts.py           # pseudobulks, split-halves, 35 prompts
python s08_run_tisch.py 5          # GPU inference, 5 samples per condition (~1 h on an L4)
python final_ov.py                 # the authoritative evaluation
```

Steps 1–2 are optional: their outputs are committed under `data/out/`. Step 3 needs a
GPU and a Hugging Face token with access to the model.

`notebooks/CellGemma_OV_Tier1_colab.ipynb` runs the same thing on Colab.

## What is and is not in this repo

`data/out/ov_gse147082.h5ad` (226 MB) is **not committed** — it exceeds GitHub's file
size limit and `s06` rebuilds it from `data/raw/` in about five minutes.

```
pipeline/     config, s06–s09, final_ov.py
notebooks/    the Colab notebook (outputs from s09, superseded — see above)
data/raw/     the six GSE147082 per-patient count matrices, as downloaded from GEO
data/out/
  perpatient_*.json     per-patient pseudobulks: the inputs the model actually saw
  ctrl_*.npy            pooled untreated pseudobulk per cell type
  truth_*.npy           treated pseudobulk per cell type
  halfA_*, halfB_*.npy  patient-split halves used for the ceilings
  prompts_ov.jsonl      the 35 prompts, verbatim
  pred_*.npy            decoder output, 5 samples per condition
  generations_ov.jsonl  raw +GENE/−GENE text from the model
  pearson_delta_ov.csv  s09 output (superseded)
  bootstrap_ov.csv      s09 bootstrap (superseded)
  final_table.csv       final_ov.py output — the numbers above
  corrected_bootstrap.csv
```

## Design limits

Cross-sectional, not paired: different patients in the two arms. Two untreated and four
treated patients. Histology is mixed (4 HGSC, 1 serous, 1 MMMT). Five of seven
compartments are underpowered for a patient-split ceiling.

## Data

GSE147082 (Olalekan et al.), public GEO data, redistributed here unmodified under its
original terms for reproducibility.

## Related community threads

- [#39](https://huggingface.co/google/cellgemma-e4b/discussions/39) — these results
- [#36](https://huggingface.co/google/cellgemma-e4b/discussions/36) — how a TISCH2 condition is defined; these numbers' interpretation depends on the answer
- [#28](https://huggingface.co/google/cellgemma-e4b/discussions/28) — the decoder's silent fallback to `mean_delta_global`, documented first
- [#23](https://huggingface.co/google/cellgemma-e4b/discussions/23) — generation collapse and output length as a diagnostic
- [#1](https://huggingface.co/google/cellgemma-e4b/discussions/1) — exact train/test split manifests

## License

Code: MIT. Results and derived data: CC BY 4.0. GSE147082 retains its original terms.

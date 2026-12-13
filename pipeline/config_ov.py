"""Tier 1 — CellGemma accuracy evaluation on the TISCH2 held-out ovarian cohort (OV_GSE147082).

Why this cohort: the CellGemma technical report (Table A.1) names all 20 TISCH2 clinical cohorts and
their split. OV_GSE147082 sits in the 9 held-out *cross-study* test cohorts — so it was never trained
on, and unlike every Tahoe condition its holdout status is published rather than guessed.
Clinical annotation: neoadjuvant platinum/taxane chemotherapy vs chemo-naive baseline.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"; RAW = DATA / "raw"; OUT = DATA / "out"; OUT.mkdir(parents=True, exist_ok=True)

MODEL_ID = "google/cellgemma-e4b"
DECODER = "tisch"                 # dataset-specific ExpressionDecoder for the clinical cohorts

# Neoadjuvant status read from the GEO series matrix (characteristics_ch1: "neoadjuvant therapy").
# PT-2834 is a malignant mixed Mullerian tumour (carcinosarcoma), not HGSC -> flagged for sensitivity.
PATIENTS = {
    "PT-3232": dict(gsm="GSM4416534", nact=False, histology="HGSC"),
    "PT-3401": dict(gsm="GSM4416538", nact=False, histology="HGSC"),
    "PT-5150": dict(gsm="GSM4416535", nact=True,  histology="Serous"),
    "PT-6885": dict(gsm="GSM4416536", nact=True,  histology="HGSC"),
    "PT-4806": dict(gsm="GSM4416537", nact=True,  histology="HGSC"),
    "PT-2834": dict(gsm="GSM4416539", nact=True,  histology="MMMT"),
}

# TISCH2's own processed matrices are not reachable (tisch.compbio.cn returns 404 for the
# documented paths), so we rebuild from GEO raw counts with the standard TISCH2 recipe.
# The report states clinical cohorts were used "pre-normalized in the source database"
# (Table M.4: no pseudobulk k, no re-normalisation), so this is a reconstruction, not a copy.
TARGET_SUM = 1e4          # TISCH2/scanpy convention
MIN_GENES, MAX_MITO = 200, 0.20
TOP_K = 1000              # K_source: top expressed genes in the cell sentence
MIN_CELLS_PER_GROUP = 30  # drop cell type x arm groups thinner than this

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# The exact treatment string the authors trained on is NOT published. Prompt wording is known to
# matter (model card: "changing it can degrade predictions"), so we run a panel and report the
# spread as a measured quantity rather than silently picking one.
TREATMENT_PROMPTS = {
    "p1_tisch_label":  "Neoadjuvant platinum/taxane chemo",
    "p2_full":         "Treatment: Neoadjuvant platinum/taxane chemotherapy",
    "p3_agents":       "Treatment: carboplatin and paclitaxel",
    "p4_bare_agents":  "carboplatin, paclitaxel",
    "p5_generic":      "Treatment: neoadjuvant chemotherapy",
}

MARKERS = {
    "Malignant":   ["EPCAM","KRT8","KRT18","KRT19","PAX8","WT1","MUC16","CLDN3","KRT7"],
    "Fibroblast":  ["COL1A1","COL1A2","COL3A1","DCN","LUM","PDGFRB","ACTA2","THY1"],
    "Endothelial": ["PECAM1","VWF","CDH5","CLDN5","RAMP2","EGFL7"],
    "TNK":        ["CD3D","CD3E","CD2","TRAC","IL7R","NKG7","GNLY","KLRD1"],
    "B":           ["MS4A1","CD79A","CD79B","CD19","BANK1"],
    "Plasma":      ["MZB1","JCHAIN","DERL3","XBP1","TNFRSF17"],
    "Myeloid":     ["CD68","CD14","LYZ","AIF1","C1QA","C1QB","CSF1R","ITGAM"],
    "DC":          ["CD1C","FCER1A","CLEC9A","LILRA4","IRF8"],
    "Mast":        ["TPSAB1","TPSB2","CPA3","MS4A2","KIT"],
}

# In Silico DU-145 Prostate Cancer Bioactivity Prediction (*Paederia foetida* Linn.)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-00A087.svg)](https://www.rdkit.org/)
[![R ggplot2](https://img.shields.io/badge/Figures-R%20ggplot2%20(300%20DPI)-3C5488.svg)](scripts/04_render_nature_figures.R)

Curated, leakage-free QSAR machine learning pipeline for predicting human **DU-145 prostate carcinoma** cytotoxicity (`CHEMBL613508`) and prioritizing bioactive phytochemicals from ***Paederia foetida* Linn.** as part of an integrative *in silico* discovery workflow (*Zainur et al.*).

---

## Highlights (v2.0 Curated Pipeline)

- **Standardized ChEMBL_37 Dataset (`n = 4,789`)**: Curated from **8,604** raw human DU-145 `IC50` records across 736 publications (1996–2025) via strict functional assay filtering (`assay_type = 'F'`), RDKit desalting, charge neutralization, removal of metals/radicals/MW outliers (`100–1,000 Da`), InChIKey deduplication (**7,571** unique compounds across **2,479** Murcko scaffolds; **0** overlap with *P. foetida*), and gray-zone exclusion (`Active ≤ 10 µM` [`n = 3,186`] vs. `Not Active ≥ 50 µM` [`n = 1,603`]).
- **Hybrid Molecular Representation (`1,027` retained features)**: Combines **MACCS 166 keys** (`140` retained), **Morgan ECFP4** circular fingerprints (`radius = 2`, `1,024` bits → `868` retained), and **22 RDKit 2D physicochemical descriptors** (`19` retained after fold-wise variance & collinearity pruning, `|r| > 0.92`) inside a leakage-free `scikit-learn` `ColumnTransformer` pipeline.
- **Dual External Validation & Anti-Shortcut Diagnostics**:
  - **5-Fold Bemis-Murcko Scaffold-Grouped CV** (`n = 3,829`, 1,456 scaffolds): **ROC-AUC = 0.899**, **PR-AUC = 0.929**, **Balanced Acc = 80.2%**, **MCC = 0.642**.
  - **20% Held-Out Scaffold External Test** (`n = 960`, 336 unseen scaffolds, 0 overlap): **ROC-AUC = 0.829**, **PR-AUC = 0.923**, **Balanced Acc = 74.5%**, **Sensitivity = 75.5%**, **Specificity = 73.4%**, **MCC = 0.455** (`TP = 515`, `TN = 204`, `FP = 74`, `FN = 167` at `P ≥ 0.50`).
  - **Prospective Temporal External Validation (2021–2025, `n = 635`)**: **ROC-AUC = 0.808**, **PR-AUC = 0.819**, **Accuracy = 80.2%**, **MCC = 0.526**.
  - **20× Y-Randomization**: **ROC-AUC = 0.514 ± 0.048**, **MCC = 0.000** (confirms genuine SAR signal).
  - **Applicability Domain (AD)** via max ECFP4 Tanimoto similarity + **Reference Drug Sanity Checks** (paclitaxel, doxorubicin, docetaxel, talazoparib, olaparib → Active; water, ethanol, aspirin, ibuprofen, paracetamol → Not Active).
- **Prospective *P. foetida* Screening & Multi-Stage Consensus**: **54/59** entries (**35/40** unique parent structures) predicted active at `P ≥ 0.50`, retaining all 6 Lipinski-compliant PARP1 docking candidates (`CID 44593378`, `CID 75055027`, geniposide, licarin A, arbutin, and acuminatin).
- **Publication-Quality Figures**: Rendered at **300 DPI PNG** (`ragg`) and **vector PDF** (`cairo_pdf`) via R `ggplot2` + `ggsci` (NPG palette) + `patchwork`.

---

## Summary of Validation Performance (`SVM-RBF`, `C = 2.0`, `γ = 0.02`, `P ≥ 0.50`)

| Evaluation Protocol | *n* | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | Sensitivity | Specificity | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5-Fold Scaffold CV (OOF) | 3,829 | **0.899** | **0.929** | 84.2% | 80.2% | 89.8% | 70.6% | 0.642 |
| 20% Held-Out Scaffold Test | 960 | **0.829** | **0.923** | 74.9% | 74.5% | 75.5% | 73.4% | 0.455 |
| Prospective Temporal Test (2021–2025) | 635 | **0.808** | **0.819** | 80.2% | 76.2% | 83.2% | 69.2% | 0.526 |
| 20× Y-Randomization (Null Control) | 960 | 0.514 ± 0.048 | — | — | — | — | — | 0.000 |

---

## Repository Structure

```text
.
├── scripts/
│   ├── 01_download_chembl_du145.py      # Retrieve CHEMBL613508 IC50 (nM) via ChEMBL REST API
│   ├── 02_curate_du145_chembl.py        # RDKit standardization, deduplication & 10 vs 50 uM labeling
│   ├── 03_train_and_validate_du145.py   # 5x6 benchmark, tuning, scaffold/temporal/Y-rand/AD & screening
│   └── 04_render_nature_figures.R       # Nature-style R ggplot2 300-DPI PNG + vector PDF figures
├── data/
│   ├── raw/                             # Raw ChEMBL DU-145 IC50 CSV (8,604) & P. foetida library (59)
│   ├── curated/                         # Curation audit, master curated (7,571), binary QSAR set (4,789)
│   └── splits/                          # 22 2D descriptors & deterministic 80/20 Murcko scaffold split
├── models/
│   └── best_du145_hybrid_svm_model.joblib   # Trained hybrid SVM-RBF pipeline (compressed)
├── results/
│   ├── benchmark/                       # 5 feature sets x 6 models CV benchmark & tuning summary
│   ├── validation/                      # Metrics JSON/CSV, scaffold/temporal preds, Y-rand, AD, sanity checks
│   ├── predictions/                     # P. foetida predictions, integrated 59x28 matrix & consensus ranking
│   └── plot_source_data/                # Pre-computed ROC & PR curve points for figure reproduction
├── figures/
│   ├── png_300dpi/                      # 300-DPI publication PNGs (Figs 2a, 2b, 3a, 3b, S1, S2)
│   └── pdf_vector/                      # Vector PDF equivalents
├── environment.yml                      # Conda environment (Python + RDKit + scikit-learn)
├── environment_r_plots.yml              # Conda environment (R + ggplot2 + ggsci + patchwork + ragg)
├── requirements.txt                     # Pip requirements
└── LICENSE                              # MIT License
```

---

## Quick Start & Reproduction

### 1. Setup Environment
```bash
# Option A: Conda (recommended for RDKit)
conda env create -f environment.yml
conda activate du145-qsar

# Option B: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Full ML Pipeline End-to-End
```bash
# (Optional) Re-download raw ChEMBL DU-145 IC50 records from EMBL-EBI
python scripts/01_download_chembl_du145.py

# Step 1: Curate & standardize dataset (8,604 -> 7,571 -> 4,789)
python scripts/02_curate_du145_chembl.py

# Step 2: Benchmark 5x6 models, tune hybrid SVM-RBF, run external validations & screen P. foetida
python scripts/03_train_and_validate_du145.py
```

### 3. Reproduce Nature-Style 300-DPI Figures (R `ggplot2`)
```bash
conda env create -f environment_r_plots.yml
conda activate du145-r-plots
Rscript scripts/04_render_nature_figures.R
```

---

## Citation & Contact

If you use this code or curated dataset in your research, please cite:
- **Manuscript**: Zainur A, Suparningtyas JF, Marzelino A, Rahman FI, Nafisah W, Prakoso I, Fitmawati F, Sari AN. *Integrative In Silico Discovery of Potential PARP1 Inhibitors from Paederia foetida Linn. as Potential Agents for Prostate Cancer Therapy.* (In preparation).
- **Bioactivity Data Source**: Zdrazil B, et al. The ChEMBL Database in 2023. *Nucleic Acids Res.* 2024;52(D1):D1180–D1192. doi:10.1093/nar/gkad1004.

**Maintainer**: Faris Izzatur Rahman (`farisizzaturrahman@gmail.com`)  
**License**: MIT License (see [LICENSE](LICENSE))

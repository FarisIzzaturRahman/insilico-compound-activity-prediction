#   

This repository contains code to **generate molecular fingerprints (RDKit MACCS keys)** and train classical **machine‑learning classifiers** to predict compound activity from SMILES strings.  
---

## What’s included

- Fingerprint generation from SMILES (**MACCS keys**, 167 bits)
- Baseline model comparison (DT / RF / SVM / KNN / GB / Logistic Regression)
- Hyperparameter tuning (GridSearchCV) for SVM
- Figure scripts to reproduce plots used in the manuscript (model metrics, grid search heatmaps, confusion matrix)
- Inference script for predicting labels for new compounds

---

## Repository structure

```
.
├── data/
│   ├── raw/                # raw input files (Excel/CSV)
│   └── processed/          # derived features (fingerprints)
├── notebooks/              # exploratory & narrative notebooks
├── results/                # predicted values from testing data
├── figures/                # saved figures used in the paper
└── models/                 # trained models (.pkl)
```
---

## Installation

### Option A — Conda (recommended for RDKit)
```bash
conda env create -f environment.yml
conda activate maccs-ml
```

### Option B — pip (may not work on all systems for RDKit)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Data availability

1. **All source code**
2. **Training and test datasets** 
3. **Figure scripts** 

---

## Notes on reproducibility

- Randomness is controlled with a fixed `--seed` (default `42`).
- Train/test split is **stratified** by label.
- All scripts save outputs to disk (tables + figures).

---

## Citation

If you use this repository, please cite the paper and the Zenodo dataset:

- **Code:** Zenodo DOI (recommended; enable GitHub‑Zenodo integration for versioned releases)  
- **Dataset:** Zenodo DOI *[replace]*

---

## License

MIT Licence

---

## Contact

For questions: Faris Izzatur Rahman (farisizzaturrahman@gmail.com)

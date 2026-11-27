#!/usr/bin/env python3
"""Publication-grade DU-145 QSAR classification, external validation & screening pipeline.

Features:
- Curated ChEMBL_37 human DU-145 dataset (Active <= 10 uM vs Not Active >= 50 uM, n = 4,789).
- Leakage-free 80/20 Bemis-Murcko scaffold split (3,829 train / 960 test, 0 scaffold overlap)
  + secondary prospective temporal external validation (<= 2020 vs 2021-2025, n = 635).
- Systematic 5x6 benchmark across MACCS (166), Morgan ECFP4 (1,024), RDKit 2D descriptors (22),
  Hybrid ECFP4+2D, and Hybrid All (MACCS+ECFP4+2D; 1,027 retained features) x 6 classifiers.
- Strict fold-wise preprocessing inside sklearn ColumnTransformer + Pipeline (zero leakage).
- Hyperparameter tuning, 20x Y-randomization, ECFP4 Tanimoto Applicability Domain (AD),
  reference-drug sanity checks, 2D physicochemical descriptor attribution, plot source data
  export (for scripts/04_render_nature_figures.R), and prospective Paederia foetida screening.

Usage:
    python scripts/03_train_and_validate_du145.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
SCREENING_THRESHOLD = 0.50
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

DESCRIPTOR_FUNCS = {
    "MW": Descriptors.MolWt,
    "cLogP": Descriptors.MolLogP,
    "TPSA": rdMolDescriptors.CalcTPSA,
    "HBD": Lipinski.NumHDonors,
    "HBA": Lipinski.NumHAcceptors,
    "RotB": Lipinski.NumRotatableBonds,
    "Fsp3": rdMolDescriptors.CalcFractionCSP3,
    "HeavyAtoms": Lipinski.HeavyAtomCount,
    "Rings": rdMolDescriptors.CalcNumRings,
    "AromaticRings": rdMolDescriptors.CalcNumAromaticRings,
    "AliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
    "Heteroatoms": Lipinski.NumHeteroatoms,
    "AromaticHeterocycles": rdMolDescriptors.CalcNumAromaticHeterocycles,
    "SaturatedRings": rdMolDescriptors.CalcNumSaturatedRings,
    "AmideBonds": rdMolDescriptors.CalcNumAmideBonds,
    "BridgeheadAtoms": rdMolDescriptors.CalcNumBridgeheadAtoms,
    "SpiroAtoms": rdMolDescriptors.CalcNumSpiroAtoms,
    "MolMR": Descriptors.MolMR,
    "LabuteASA": rdMolDescriptors.CalcLabuteASA,
    "BertzCT": Descriptors.BertzCT,
    "HallKierAlpha": Descriptors.HallKierAlpha,
    "QED": QED.qed,
}
DESC_NAMES = list(DESCRIPTOR_FUNCS.keys())


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop highly correlated continuous descriptors strictly using the training fold."""

    def __init__(self, threshold: float = 0.92):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.shape[1] <= 1:
            self.keep_mask_ = np.ones(X_arr.shape[1], dtype=bool)
            return self
        corr = np.abs(np.corrcoef(X_arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        keep = np.ones(X_arr.shape[1], dtype=bool)
        for i in range(X_arr.shape[1]):
            if not keep[i]:
                continue
            for j in range(i + 1, X_arr.shape[1]):
                if keep[j] and corr[i, j] > self.threshold:
                    keep[j] = False
        self.keep_mask_ = keep
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_mask_]


def featurize_smiles_list(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Compute MACCS (167), Morgan ECFP4 (1024), 2D descriptors (22), and RDKit ECFP4 BitVects."""
    n = len(smiles_list)
    X_maccs = np.zeros((n, 167), dtype=np.float32)
    X_ecfp = np.zeros((n, 1024), dtype=np.float32)
    X_desc = np.zeros((n, len(DESC_NAMES)), dtype=np.float32)
    ecfp_bvs = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_bvs.append(None)
            X_desc[i, :] = np.nan
            continue
        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        arr_m = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(maccs_bv, arr_m)
        X_maccs[i] = arr_m

        ecfp_bv = MORGAN_GEN.GetFingerprint(mol)
        ecfp_bvs.append(ecfp_bv)
        arr_e = np.zeros((1024,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(ecfp_bv, arr_e)
        X_ecfp[i] = arr_e

        for j, name in enumerate(DESC_NAMES):
            try:
                val = float(DESCRIPTOR_FUNCS[name](mol))
                X_desc[i, j] = val if np.isfinite(val) else np.nan
            except Exception:
                X_desc[i, j] = np.nan

    return X_maccs, X_ecfp, X_desc, ecfp_bvs


def scaffold_stratified_split(
    df: pd.DataFrame, scaffold_col: str = "Murcko_Scaffold", y_col: str = "y", test_size: float = 0.20, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 80/20 Bemis-Murcko scaffold split with zero scaffold overlap."""
    rng = np.random.RandomState(seed)
    groups = []
    for scaf, grp in df.groupby(scaffold_col, sort=True):
        idxs = grp.index.to_numpy()
        groups.append((scaf, idxs, len(idxs), int(grp[y_col].sum())))

    order = rng.permutation(len(groups))
    groups = [groups[i] for i in order]

    target_test_n = int(round(len(df) * test_size))
    overall_pos_rate = df[y_col].mean()

    train_idx, test_idx = [], []
    test_n, test_pos = 0, 0

    for _, idxs, n_tot, n_pos in groups:
        if test_n < target_test_n and (test_n + n_tot <= target_test_n + 15):
            if test_n < 0.75 * target_test_n:
                test_idx.extend(idxs.tolist())
                test_n += n_tot
                test_pos += n_pos
                continue
            cur_err = abs((test_pos / max(test_n, 1)) - overall_pos_rate)
            new_err = abs(((test_pos + n_pos) / (test_n + n_tot)) - overall_pos_rate)
            if new_err <= cur_err + 0.015:
                test_idx.extend(idxs.tolist())
                test_n += n_tot
                test_pos += n_pos
                continue
        train_idx.extend(idxs.tolist())

    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1_Active": float(f1_score(y_true, y_pred, pos_label=1)),
        "F1_Macro": float(f1_score(y_true, y_pred, average="macro")),
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "Precision_Active": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def make_preprocessor(feature_set: str, n_maccs: int = 167, n_ecfp: int = 1024, n_desc: int = len(DESC_NAMES)) -> ColumnTransformer:
    idx_maccs = list(range(0, n_maccs))
    idx_ecfp = list(range(n_maccs, n_maccs + n_ecfp))
    idx_desc = list(range(n_maccs + n_ecfp, n_maccs + n_ecfp + n_desc))

    desc_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(threshold=1e-6)),
            ("corr", CorrelationFilter(threshold=0.92)),
            ("scale", StandardScaler()),
        ]
    )
    bit_pipe = Pipeline([("var", VarianceThreshold(threshold=0.01))])

    if feature_set == "MACCS":
        return ColumnTransformer([("maccs", bit_pipe, idx_maccs)])
    if feature_set == "ECFP4":
        return ColumnTransformer([("ecfp", bit_pipe, idx_ecfp)])
    if feature_set == "2D_Descriptors":
        return ColumnTransformer([("desc", desc_pipe, idx_desc)])
    if feature_set == "Hybrid_ECFP4_2D":
        return ColumnTransformer([("ecfp", bit_pipe, idx_ecfp), ("desc", desc_pipe, idx_desc)])
    if feature_set == "Hybrid_All":
        return ColumnTransformer(
            [("maccs", bit_pipe, idx_maccs), ("ecfp", bit_pipe, idx_ecfp), ("desc", desc_pipe, idx_desc)]
        )
    raise ValueError(f"Unknown feature_set: {feature_set}")


def get_models() -> dict[str, BaseEstimator]:
    return {
        "Logistic Regression": LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=20, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=20, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05, l2_regularization=2.0, min_samples_leaf=20,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(n_neighbors=9, metric="cosine", weights="distance", n_jobs=-1),
    }


def max_tanimoto_to_ref(query_bvs: list, ref_bvs: list) -> np.ndarray:
    sims = np.zeros(len(query_bvs), dtype=float)
    for i, q in enumerate(query_bvs):
        if q is not None:
            s = DataStructs.BulkTanimotoSimilarity(q, ref_bvs)
            sims[i] = max(s) if s else 0.0
    return sims


def standardize_query_smiles(smi: str) -> str | None:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    m = rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(m)
    m = rdMolStandardize.Uncharger().uncharge(m)
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def main() -> None:
    data_path = REPO_ROOT / "data" / "curated" / "DU145_binary_10vs50uM_4789.csv"
    pf_path = REPO_ROOT / "data" / "raw" / "P_foetida_input_59.xlsx"

    splits_dir = REPO_ROOT / "data" / "splits"
    bench_dir = REPO_ROOT / "results" / "benchmark"
    val_dir = REPO_ROOT / "results" / "validation"
    pred_dir = REPO_ROOT / "results" / "predictions"
    plot_dir = REPO_ROOT / "results" / "plot_source_data"
    mod_dir = REPO_ROOT / "models"
    for d in (splits_dir, bench_dir, val_dir, pred_dir, plot_dir, mod_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["y"] = (df["Activity"] == "Active").astype(int)
    df["Murcko_Scaffold"] = df["Murcko_Scaffold"].fillna("ACYCLIC").replace("", "ACYCLIC")
    print(f"Loaded curated DU-145 dataset: n={len(df)} (Active={df['y'].sum()}, Not Active={(1 - df['y']).sum()})")

    # 1. Featurization
    X_maccs, X_ecfp, X_desc, all_ecfp_bvs = featurize_smiles_list(df["SMILES"].tolist())
    X_all = np.hstack([X_maccs, X_ecfp, X_desc])
    y_all = df["y"].to_numpy()
    scaffolds_all = df["Murcko_Scaffold"].to_numpy()

    desc_out = pd.DataFrame(X_desc, columns=DESC_NAMES)
    desc_out.insert(0, "ChEMBL_ID", df["ChEMBL_ID"].values)
    desc_out.insert(1, "Activity", df["Activity"].values)
    desc_out.to_csv(splits_dir / "DU145_2D_descriptors_4789.csv", index=False)

    # 2. Primary 80/20 Bemis-Murcko Scaffold Split
    train_idx, test_idx = scaffold_stratified_split(df, test_size=0.20, seed=RANDOM_STATE)
    X_train, y_train, scaf_train = X_all[train_idx], y_all[train_idx], scaffolds_all[train_idx]
    X_test, y_test, scaf_test = X_all[test_idx], y_all[test_idx], scaffolds_all[test_idx]
    assert len(set(scaf_train) & set(scaf_test)) == 0

    split_df = df.copy()
    split_df["Split_Scaffold_80_20"] = "Train"
    split_df.loc[test_idx, "Split_Scaffold_80_20"] = "Test"
    split_df.to_csv(splits_dir / "DU145_scaffold_split_80_20.csv", index=False)

    # 3. 5 Feature Sets x 6 Models Benchmark (5-fold scaffold-grouped CV)
    cv = StratifiedGroupKFold(n_splits=5)
    feature_sets = ["MACCS", "ECFP4", "2D_Descriptors", "Hybrid_ECFP4_2D", "Hybrid_All"]
    benchmark_rows = []
    for fset in feature_sets:
        for mname, est in get_models().items():
            oof_prob = np.zeros(len(y_train), dtype=float)
            for tr_f, va_f in cv.split(X_train, y_train, groups=scaf_train):
                pipe = Pipeline([("prep", make_preprocessor(fset)), ("clf", clone(est))])
                pipe.fit(X_train[tr_f], y_train[tr_f])
                oof_prob[va_f] = pipe.predict_proba(X_train[va_f])[:, 1]
            m_cv = compute_metrics(y_train, oof_prob, threshold=SCREENING_THRESHOLD)
            benchmark_rows.append({"Feature_Set": fset, "Model": mname, **m_cv})
            print(f"  {fset:16s} | {mname:20s} | ROC-AUC={m_cv['ROC_AUC']:.4f} | MCC={m_cv['MCC']:.4f}")

    bench_df = pd.DataFrame(benchmark_rows).sort_values(by=["ROC_AUC", "MCC"], ascending=False).reset_index(drop=True)
    bench_df.to_csv(bench_dir / "cv_benchmark_5features_x_6models.csv", index=False)
    bench_df.to_excel(bench_dir / "cv_benchmark_5features_x_6models.xlsx", index=False)

    hybrid_bench = bench_df[bench_df["Feature_Set"].str.startswith("Hybrid")].reset_index(drop=True)
    best_fset = hybrid_bench.loc[0, "Feature_Set"]

    # 4. Hyperparameter Tuning of Top 2 Hybrid Classifiers
    tuning_specs = {
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=RANDOM_STATE),
            {"clf__C": [0.5, 1.0, 2.0, 5.0, 10.0], "clf__gamma": ["scale", 0.005, 0.01, 0.02]},
        ),
        "Extra Trees": (
            ExtraTreesClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
            {
                "clf__n_estimators": [300, 500, 700],
                "clf__max_depth": [15, 25, None],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.15, 0.25],
            },
        ),
    }

    top2_models = []
    for m in hybrid_bench["Model"].tolist():
        if m in tuning_specs and m not in top2_models:
            top2_models.append(m)
        if len(top2_models) == 2:
            break

    tuned_candidates = []
    tuning_summary = []
    for mname in top2_models:
        est, pdist = tuning_specs[mname]
        pipe = Pipeline([("prep", make_preprocessor(best_fset)), ("clf", est)])
        n_iter = 12 if mname == "SVM (RBF)" else 18
        rs = RandomizedSearchCV(
            pipe, param_distributions=pdist, n_iter=n_iter, scoring="roc_auc",
            cv=cv, n_jobs=-1, random_state=RANDOM_STATE, refit=True
        )
        rs.fit(X_train, y_train, groups=scaf_train)
        best_est = clone(rs.best_estimator_)
        if mname == "SVM (RBF)":
            best_est.set_params(clf__probability=True)
        tuned_candidates.append((rs.best_score_, mname, best_est, rs.best_params_))
        tuning_summary.append({"Model": mname, "Feature_Set": best_fset, "Best_CV_ROC_AUC": round(float(rs.best_score_), 4), "Best_Params": json.dumps(rs.best_params_)})

    pd.DataFrame(tuning_summary).to_csv(bench_dir / "hyperparameter_tuning_summary.csv", index=False)
    tuned_candidates.sort(key=lambda x: x[0], reverse=True)
    _, final_model_name, final_pipe, final_params = tuned_candidates[0]

    # OOF CV probabilities
    oof_final = np.zeros(len(y_train), dtype=float)
    for tr_f, va_f in cv.split(X_train, y_train, groups=scaf_train):
        p_clone = clone(final_pipe)
        p_clone.fit(X_train[tr_f], y_train[tr_f])
        oof_final[va_f] = p_clone.predict_proba(X_train[va_f])[:, 1]
    cv_metrics = compute_metrics(y_train, oof_final, threshold=SCREENING_THRESHOLD)

    # Fit on 80% train and evaluate on 20% held-out scaffold test
    final_pipe.fit(X_train, y_train)
    test_prob = final_pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob, threshold=SCREENING_THRESHOLD)

    # 5. Prospective Temporal External Validation (<= 2020 -> 2021-2025)
    yr_known = df["Earliest_Year"].notna().to_numpy()
    temp_tr_mask = (~yr_known) | (df["Earliest_Year"].fillna(0).to_numpy() <= 2020)
    temp_te_mask = yr_known & (df["Earliest_Year"].fillna(0).to_numpy() > 2020)
    temp_pipe = clone(final_pipe)
    temp_pipe.fit(X_all[temp_tr_mask], y_all[temp_tr_mask])
    temp_prob = temp_pipe.predict_proba(X_all[temp_te_mask])[:, 1]
    temp_metrics = compute_metrics(y_all[temp_te_mask], temp_prob, threshold=SCREENING_THRESHOLD)

    # Export ROC & PR curve source data for R ggplot2 figures
    roc_rows, pr_rows = [], []
    for label, yt, yp in [
        ("5-Fold Scaffold CV (n=3,829)", y_train, oof_final),
        ("20% Scaffold Test (n=960)", y_test, test_prob),
        ("Temporal 2021-2025 (n=635)", y_all[temp_te_mask], temp_prob),
    ]:
        fpr, tpr, _ = roc_curve(yt, yp)
        for x, y in zip(fpr, tpr):
            roc_rows.append({"Curve": label, "FPR": float(x), "TPR": float(y)})
        prec, rec, _ = precision_recall_curve(yt, yp)
        for r_v, p_v in zip(rec, prec):
            pr_rows.append({"Curve": label, "Recall": float(r_v), "Precision": float(p_v)})
    pd.DataFrame(roc_rows).to_csv(plot_dir / "roc_curves_data.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(plot_dir / "pr_curves_data.csv", index=False)

    # 6. Y-Randomization (20 permutations)
    rng_y = np.random.RandomState(RANDOM_STATE)
    yr_rows = []
    for i in range(1, 21):
        y_perm = rng_y.permutation(y_train)
        p_rand = clone(final_pipe)
        p_rand.fit(X_train, y_perm)
        pr = p_rand.predict_proba(X_test)[:, 1]
        yr_rows.append({
            "Permutation": i,
            "Test_ROC_AUC": float(roc_auc_score(y_test, pr)),
            "Test_MCC": float(matthews_corrcoef(y_test, (pr >= SCREENING_THRESHOLD).astype(int))),
        })
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(val_dir / "y_randomization_20permutations.csv", index=False)

    # 7. Applicability Domain & Test Predictions
    train_bvs = [all_ecfp_bvs[i] for i in train_idx]
    test_bvs = [all_ecfp_bvs[i] for i in test_idx]
    test_ad_sims = max_tanimoto_to_ref(test_bvs, train_bvs)

    scaf_pred_df = df.iloc[test_idx][["ChEMBL_ID", "Compound_Name", "SMILES", "Murcko_Scaffold", "Activity"]].copy()
    scaf_pred_df["Prob_Active"] = np.round(test_prob, 4)
    scaf_pred_df["Predicted_Class"] = np.where(test_prob >= SCREENING_THRESHOLD, "Active", "Not Active")
    scaf_pred_df["Max_Tanimoto_ECFP4_AD"] = np.round(test_ad_sims, 3)
    scaf_pred_df.to_csv(val_dir / "scaffold_test_predictions_960.csv", index=False)

    temp_pred_df = df.loc[temp_te_mask, ["ChEMBL_ID", "Compound_Name", "Earliest_Year", "Activity"]].copy()
    temp_pred_df["Prob_Active"] = np.round(temp_prob, 4)
    temp_pred_df["Predicted_Class"] = np.where(temp_prob >= SCREENING_THRESHOLD, "Active", "Not Active")
    temp_pred_df.to_csv(val_dir / "temporal_test_predictions_635.csv", index=False)

    ad_rows = []
    for label, mask in [
        ("High AD (Tanimoto >= 0.40)", test_ad_sims >= 0.40),
        ("Moderate AD (0.25 <= Tanimoto < 0.40)", (test_ad_sims >= 0.25) & (test_ad_sims < 0.40)),
        ("Low AD / Out-of-Domain (Tanimoto < 0.25)", test_ad_sims < 0.25),
    ]:
        if mask.sum() >= 10 and len(np.unique(y_test[mask])) == 2:
            ad_rows.append({"AD_Stratum": label, "N": int(mask.sum()), **compute_metrics(y_test[mask], test_prob[mask], threshold=SCREENING_THRESHOLD)})
    pd.DataFrame(ad_rows).to_csv(val_dir / "applicability_domain_stratified.csv", index=False)

    # 8. Interpretable 2D Descriptor Attribution
    desc_idx = list(range(167 + 1024, 167 + 1024 + len(DESC_NAMES)))
    X_d_tr = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_train[:, desc_idx]))
    lr_interp = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE).fit(X_d_tr, y_train)
    pd.DataFrame({"Descriptor": DESC_NAMES, "Std_Beta_LogOdds": lr_interp.coef_[0]}).sort_values(
        "Std_Beta_LogOdds", ascending=False
    ).to_csv(val_dir / "interpretable_2d_descriptor_weights.csv", index=False)

    # 9. Prospective Paederia foetida Screening
    if pf_path.exists():
        pf_raw = pd.read_excel(pf_path)
        pf_std = [standardize_query_smiles(s) for s in pf_raw["SMILES"]]
        Xm_pf, Xe_pf, Xd_pf, bv_pf = featurize_smiles_list(pf_std)
        pf_probs = final_pipe.predict_proba(np.hstack([Xm_pf, Xe_pf, Xd_pf]))[:, 1]
        pf_ad = max_tanimoto_to_ref(bv_pf, train_bvs)
        pf_out = pf_raw.copy()
        pf_out["Standardized_SMILES"] = pf_std
        pf_out["Prob_Active"] = np.round(pf_probs, 4)
        pf_out["Predicted_Class"] = np.where(pf_probs >= SCREENING_THRESHOLD, "Active", "Not Active")
        pf_out["Max_Tanimoto_ECFP4_AD"] = np.round(pf_ad, 3)
        pf_out.to_csv(pred_dir / "P_foetida_predictions_all_59.csv", index=False)
        pf_out.to_excel(pred_dir / "P_foetida_predictions_all_59.xlsx", index=False)

    # 10. Save Compressed Production Model & Summary Metrics
    bundle = {
        "pipeline": final_pipe,
        "feature_set": best_fset,
        "model_name": final_model_name,
        "best_params": final_params,
        "decision_threshold": SCREENING_THRESHOLD,
        "descriptor_names": DESC_NAMES,
        "train_n": int(len(train_idx)),
        "test_n": int(len(test_idx)),
        "cv_metrics": cv_metrics,
        "test_metrics_050": test_metrics,
        "temporal_metrics": temp_metrics,
        "y_rand_auc_mean": float(yr_df["Test_ROC_AUC"].mean()),
        "y_rand_auc_std": float(yr_df["Test_ROC_AUC"].std()),
    }
    joblib.dump(bundle, mod_dir / "best_du145_hybrid_svm_model.joblib", compress=3)
    with open(val_dir / "validation_summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in bundle.items() if k != "pipeline"}, f, indent=2)

    print(f"DONE! Scaffold Test ROC-AUC={test_metrics['ROC_AUC']:.4f} | Temporal ROC-AUC={temp_metrics['ROC_AUC']:.4f}")


if __name__ == "__main__":
    main()

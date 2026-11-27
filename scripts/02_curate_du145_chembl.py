#!/usr/bin/env python3
"""Curate human DU-145 prostate cancer IC50 bioactivity dataset from ChEMBL.

Performs strict cheminformatics curation:
1. Functional cell-based assay filtering (assay_type == 'F', IC50 in nM).
2. RDKit structure validation, desalting, charge neutralization, and
   exclusion of metals/organometallics, radicals, and extreme MW outliers (100-1000 Da).
3. Deduplication by standardized parent InChIKey with conflict removal.
4. Binary activity labeling with gray-zone buffer (Active <= 10 uM, Not Active >= 50 uM)
   plus Bemis-Murcko scaffold and earliest publication year metadata for leakage-free
   scaffold and temporal external validation.

Usage:
    python scripts/02_curate_du145_chembl.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ATOMIC_NUMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}  # H,B,C,N,O,F,Si,P,S,Cl,Br,I
VALID_RELATIONS = {"=", "<", "<=", ">", ">="}


def standardize_smiles(smiles: str) -> tuple[str | None, str | None, str | None, float | None, str]:
    """Return (parent_smiles, inchikey, scaffold_smiles, mw, status)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, None, None, "missing_smiles"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None, None, "invalid_smiles"

    lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    mol = lfc.choose(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, None, None, "empty_after_desalt"

    atom_nums = {a.GetAtomicNum() for a in mol.GetAtoms()}
    if not atom_nums.issubset(ALLOWED_ATOMIC_NUMS) or 6 not in atom_nums:
        return None, None, None, None, "inorganic_or_metal"

    if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
        return None, None, None, None, "radical"

    uncharger = rdMolStandardize.Uncharger()
    mol = uncharger.uncharge(mol)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None, None, None, "sanitize_failed"

    mw = float(Descriptors.MolWt(mol))
    if mw < 100.0 or mw > 1000.0:
        return None, None, None, mw, "mw_out_of_range"

    parent_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    flat_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    try:
        ik = inchi.MolToInchiKey(mol)
    except Exception:
        ik = flat_smiles

    try:
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), canonical=True)
    except Exception:
        scaf = ""

    return parent_smiles, ik, scaf, mw, "ok"


def assign_binary_label(
    group: pd.DataFrame, active_max_uM: float, inactive_min_uM: float, strict_gt_inactive: bool = False
) -> tuple[str, float]:
    """Assign conflict-free binary label for a deduplicated compound group."""
    is_act = (group["standard_relation"].isin(["=", "<", "<="])) & (group["IC50_uM"] <= active_max_uM)
    if strict_gt_inactive:
        is_inact = (
            ((group["standard_relation"] == "=") & (group["IC50_uM"] > inactive_min_uM))
            | ((group["standard_relation"].isin([">", ">="])) & (group["IC50_uM"] >= inactive_min_uM))
        )
    else:
        is_inact = (group["standard_relation"].isin(["=", ">", ">="])) & (group["IC50_uM"] >= inactive_min_uM)

    n_act = int(is_act.sum())
    n_inact = int(is_inact.sum())

    exact = group[group["standard_relation"] == "="]["IC50_uM"]
    rep_ic50 = float(exact.median()) if len(exact) > 0 else float(group["IC50_uM"].median())

    if n_act > 0 and n_inact > 0:
        return "Conflict", rep_ic50
    if n_act > 0:
        return "Active", rep_ic50
    if n_inact > 0:
        return "Not Active", rep_ic50
    return "Ambiguous_or_GrayZone", rep_ic50


def main() -> None:
    raw_csv = REPO_ROOT / "data" / "raw" / "chembl_du145_raw_8604.csv"
    pf_xlsx = REPO_ROOT / "data" / "raw" / "P_foetida_input_59.xlsx"
    out_dir = REPO_ROOT / "data" / "curated"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_csv)
    audit = [("0. Raw ChEMBL DU-145 IC50 (nM) records", len(raw_df))]

    # 1. Functional cell-based assays
    df = raw_df[raw_df["assay_type"] == "F"].copy()
    audit.append(("1. Functional cell-based assays (assay_type='F')", len(df)))

    # 2. Valid numeric IC50 and relation
    df["IC50_nM"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[
        df["IC50_nM"].notna()
        & (df["IC50_nM"] > 1e-4)
        & (df["IC50_nM"] <= 1e7)
        & df["standard_relation"].isin(VALID_RELATIONS)
    ].copy()
    df["IC50_uM"] = df["IC50_nM"] / 1000.0
    audit.append(("2. Valid numeric IC50 (0.0001 nM - 10 mM) & relation", len(df)))

    # 3. RDKit chemical standardization
    uniq_smiles = df["canonical_smiles"].dropna().unique()
    cache = {s: standardize_smiles(s) for s in uniq_smiles}
    std_res = [cache.get(s, (None, None, None, None, "missing_smiles")) for s in df["canonical_smiles"]]
    df["Standardized_SMILES"] = [r[0] for r in std_res]
    df["InChIKey"] = [r[1] for r in std_res]
    df["Murcko_Scaffold"] = [r[2] for r in std_res]
    df["MW"] = [r[3] for r in std_res]
    df["Curation_Status"] = [r[4] for r in std_res]

    status_counts = df["Curation_Status"].value_counts().to_dict()
    df = df[df["Curation_Status"] == "ok"].copy()
    audit.append(("3. Valid curated organic small molecules (100-1000 Da, desalted, neutral, no metals/radicals)", len(df)))

    # 4. Deduplicate by InChIKey
    records = []
    for ik, grp in df.groupby("InChIKey", sort=False):
        pref_names = grp["molecule_pref_name"].dropna().unique().tolist()
        pref_name = pref_names[0] if pref_names else None
        chembl_ids = grp["parent_molecule_chembl_id"].dropna().unique().tolist()
        if not chembl_ids:
            chembl_ids = grp["molecule_chembl_id"].dropna().unique().tolist()
        primary_chembl_id = chembl_ids[0]
        compound_name = pref_name if pref_name else primary_chembl_id

        years = pd.to_numeric(grp["document_year"], errors="coerce").dropna()
        earliest_year = int(years.min()) if len(years) > 0 else np.nan
        docs = sorted(set(grp["document_chembl_id"].dropna().astype(str)))

        lbl_10_50, rep_ic50 = assign_binary_label(grp, active_max_uM=10.0, inactive_min_uM=50.0, strict_gt_inactive=False)
        lbl_10_100, _ = assign_binary_label(grp, active_max_uM=10.0, inactive_min_uM=100.0, strict_gt_inactive=False)
        lbl_100_split, _ = assign_binary_label(grp, active_max_uM=100.0, inactive_min_uM=100.0, strict_gt_inactive=True)

        exact_vals = grp[grp["standard_relation"] == "="]["IC50_uM"]
        exact_median_uM = float(exact_vals.median()) if len(exact_vals) > 0 else np.nan
        pIC50 = float(-np.log10(exact_median_uM * 1e-6)) if pd.notna(exact_median_uM) and exact_median_uM > 0 else np.nan

        records.append(
            {
                "ChEMBL_ID": primary_chembl_id,
                "Compound_Name": compound_name,
                "Preferred_Name": pref_name if pref_name else "",
                "SMILES": grp["Standardized_SMILES"].iloc[0],
                "InChIKey": ik,
                "Murcko_Scaffold": grp["Murcko_Scaffold"].iloc[0],
                "MW": round(float(grp["MW"].iloc[0]), 2),
                "N_Measurements": len(grp),
                "Relations": ",".join(sorted(set(grp["standard_relation"].astype(str)))),
                "Representative_IC50_uM": round(rep_ic50, 4),
                "Exact_Median_IC50_uM": round(exact_median_uM, 4) if pd.notna(exact_median_uM) else np.nan,
                "pIC50": round(pIC50, 3) if pd.notna(pIC50) else np.nan,
                "Activity_10_50uM": lbl_10_50,
                "Activity_10_100uM": lbl_10_100,
                "Activity_100uM_Cutoff": lbl_100_split,
                "Earliest_Year": earliest_year,
                "Document_ChEMBL_IDs": ";".join(docs),
            }
        )

    master_df = pd.DataFrame(records).sort_values(
        by=["Preferred_Name", "Representative_IC50_uM"], ascending=[False, True]
    ).reset_index(drop=True)
    audit.append(("4. Unique curated parent compounds (deduplicated by InChIKey)", len(master_df)))

    bin_10_50 = master_df[master_df["Activity_10_50uM"].isin(["Active", "Not Active"])].copy()
    bin_10_50 = bin_10_50.rename(columns={"Activity_10_50uM": "Activity"})
    audit.append(("5. Binary QSAR dataset (Active <= 10 uM vs Not Active >= 50 uM)", len(bin_10_50)))

    bin_cols = [
        "ChEMBL_ID", "Compound_Name", "Preferred_Name", "SMILES", "InChIKey",
        "Murcko_Scaffold", "MW", "N_Measurements", "Relations",
        "Representative_IC50_uM", "Exact_Median_IC50_uM", "pIC50",
        "Activity", "Earliest_Year", "Document_ChEMBL_IDs",
    ]
    master_df.to_csv(out_dir / f"DU145_ChEMBL_master_curated_{len(master_df)}.csv", index=False)
    bin_10_50[bin_cols].to_csv(out_dir / f"DU145_binary_10vs50uM_{len(bin_10_50)}.csv", index=False)
    bin_10_50[bin_cols].to_excel(out_dir / f"DU145_binary_10vs50uM_{len(bin_10_50)}.xlsx", index=False)
    pd.DataFrame(audit, columns=["Curation_Step", "Record_Count"]).to_csv(out_dir / "curation_funnel_audit.csv", index=False)

    # Check structural overlap with P. foetida screening library
    if pf_xlsx.exists():
        pf_df = pd.read_excel(pf_xlsx)
        pf_iks = {standardize_smiles(str(s))[1] for s in pf_df["SMILES"]} - {None}
        overlap_pf = master_df[master_df["InChIKey"].isin(pf_iks)]
        print(f"Structural overlap with P. foetida library: {len(overlap_pf)}")

    print("=== CURATION FUNNEL AUDIT ===")
    for step, cnt in audit:
        print(f"  {step}: {cnt}")
    print("Removed during chemical standardization:", {k: v for k, v in status_counts.items() if k != "ok"})
    print("Class counts (10 vs 50 uM):", bin_10_50["Activity"].value_counts().to_dict())


if __name__ == "__main__":
    main()

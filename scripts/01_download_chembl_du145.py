#!/usr/bin/env python3
"""Download human DU-145 prostate cancer IC50 bioactivity records from ChEMBL REST API.

Target: CHEMBL613508 (DU-145 human prostate carcinoma cell line)
Endpoint: IC50 standardized in nanomolar (nM)
Output: data/raw/chembl_du145_raw_8604.csv (or current ChEMBL release count)
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = REPO_ROOT / "data" / "raw" / "chembl_du145_raw_8604.csv"
CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

KEEP_COLS = [
    "activity_id",
    "molecule_chembl_id",
    "parent_molecule_chembl_id",
    "molecule_pref_name",
    "canonical_smiles",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "document_chembl_id",
    "document_year",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
]


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"Accept": "application/json", "User-Agent": "du145-qsar-pipeline/2.0"})

    rows: list[dict] = []
    offset = 0
    limit = 1000

    while True:
        params = {
            "target_chembl_id": "CHEMBL613508",
            "standard_type": "IC50",
            "standard_units": "nM",
            "limit": limit,
            "offset": offset,
        }
        resp = session.get(CHEMBL_ACTIVITY_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("activities", [])
        rows.extend({k: rec.get(k) for k in KEEP_COLS} for rec in batch)
        total = payload.get("page_meta", {}).get("total_count", len(rows))
        print(f"Fetched offset={offset:5d} | batch={len(batch):4d} | accumulated={len(rows):5d}/{total}")
        if not payload.get("page_meta", {}).get("next") or not batch:
            break
        offset += limit
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} raw ChEMBL DU-145 IC50 records -> {OUT_CSV}")


if __name__ == "__main__":
    main()

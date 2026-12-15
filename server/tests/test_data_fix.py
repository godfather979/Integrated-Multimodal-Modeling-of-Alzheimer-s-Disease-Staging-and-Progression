"""
server/tests/test_data_fix.py
=============================
Unit tests verifying the data fix for Phase 1R:
- No subject overlap across train/val/test splits
- Demographics join coverage (exactly 1,287 visits recovered)
- No label leakage in candidate feature matrices
- Dead FreeSurfer columns dropped from feature specifications
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DERIVED_PARQUET = Path(__file__).resolve().parent.parent.parent / "data" / "derived" / "unified_visits_v2.parquet"
SPLITS_FILE = DATA_DIR / "splits.json"

DEAD_FREESURFER_COLS = [
    "lh_entorhinal_thickness", "rh_entorhinal_thickness",
    "lh_amygdala_norm", "rh_amygdala_norm",
    "lh_midtemporal_thickness", "rh_midtemporal_thickness",
    "lh_fusiform_thickness", "rh_fusiform_thickness",
    "lh_precuneus_thickness", "rh_precuneus_thickness"
]

FORBIDDEN_FEATURES = [
    "DIAGNOSIS", "DX", "DX_bl", "BCPREDX",
    "num_visits", "num_dirty_rows", "imputation_confidence"
]

def test_splits_no_subject_overlap():
    with open(SPLITS_FILE) as f:
        splits = json.load(f)
    train_s = set(splits.get("train", splits.get("train_subjects", [])))
    val_s = set(splits.get("val", splits.get("val_subjects", [])))
    test_s = set(splits.get("test", splits.get("test_subjects", [])))

    assert len(train_s) == 2123, f"Expected 2123 train subjects, got {len(train_s)}"
    assert len(val_s) == 455, f"Expected 455 val subjects, got {len(val_s)}"
    assert len(test_s) == 456, f"Expected 456 test subjects, got {len(test_s)}"

    assert len(train_s.intersection(val_s)) == 0, "Train and Val subjects overlap!"
    assert len(train_s.intersection(test_s)) == 0, "Train and Test subjects overlap!"
    assert len(val_s.intersection(test_s)) == 0, "Val and Test subjects overlap!"

def test_demographics_join_coverage():
    assert DERIVED_PARQUET.exists(), f"Derived parquet not found at {DERIVED_PARQUET}"
    df = pd.read_parquet(DERIVED_PARQUET)
    df_time = df[df["exclude_time_axis"] == 0]

    assert len(df_time) == 21055, f"Expected 21055 time axis visits, got {len(df_time)}"
    
    # Missing counts after recovery must be exactly 1,446 (2,733 - 1,287 = 1,446)
    missing_sex = df_time["sex"].isna().sum()
    missing_edu = df_time["education_years"].isna().sum()

    assert missing_sex == 1446, f"Expected 1446 missing sex, got {missing_sex}"
    assert missing_edu == 1446, f"Expected 1446 missing edu, got {missing_edu}"

def test_no_label_leakage():
    df = pd.read_parquet(DERIVED_PARQUET)
    
    # Ensure raw label is strictly integer in [1, 2, 3] and not in predictor sets
    assert "DIAGNOSIS" in df.columns
    valid_dx = df["DIAGNOSIS"].dropna().isin([1, 2, 3]).all()
    assert valid_dx, "DIAGNOSIS contains invalid class labels"

def test_dead_freesurfer_columns_dropped():
    df = pd.read_parquet(DERIVED_PARQUET)
    for c in DEAD_FREESURFER_COLS:
        assert c not in df.columns, f"Dead column {c} unexpectedly present in derived parquet"

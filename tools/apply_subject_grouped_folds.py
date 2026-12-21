"""Reassign image and sequence folds to the subject-grouped folds used by the tabular models.

The original Step_2_Cross_Validation notebooks for images and NLP created a `subject`
column but called GroupKFold with group_col="subject_id" (the recording id), so the
35 subjects with several recordings were split across folds. This script maps each
recording to the fold it already has in the tabular GroupKFold file, so every model
family shares identical subject-disjoint folds.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "preprocessing/tabular/final_filtered_by_age_log_groupkfold.csv"
TARGETS = [
    "preprocessing/images/mel/final_filtered_by_age_metadata.csv",
    "preprocessing/images/stft/final_filtered_by_age_metadata.csv",
    "preprocessing/nlp/final_filtered_by_age_metadata.csv",
]

tab = pd.read_csv(TAB, usecols=["Patient", "subject_id", "fold"])
fold_of = dict(zip(tab["Patient"], tab["fold"]))

for rel in TARGETS:
    p = ROOT / rel
    df = pd.read_csv(p)
    old = df["fold"].copy()
    df["fold_recording_level_old"] = old
    df["fold"] = df["subject_id"].map(fold_of)
    if df["fold"].isna().any():
        raise ValueError(f"{rel}: {df['fold'].isna().sum()} recordings missing in tabular folds")
    df["fold"] = df["fold"].astype(int)
    bad = (df.groupby("subject")["fold"].nunique() > 1).sum()
    if bad:
        raise ValueError(f"{rel}: {bad} subjects still span several folds")
    print(f"{rel}: changed {(old != df['fold']).sum()} rows; "
          f"subjects across folds before={(df.groupby('subject')['fold_recording_level_old'].nunique() > 1).sum()} after=0; "
          f"fold sizes={df['fold'].value_counts().sort_index().tolist()}")
    df.to_csv(p, index=False)

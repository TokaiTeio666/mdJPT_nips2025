"""Merge STAI, BIS and TIPI phenotype tables into one CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / "data/raw/ds007609"
out = ROOT / "data/processed/phenotypes.csv"
df = pd.read_csv(raw / "participants.tsv", sep="\t")
for name in ("stai", "bis", "tipi"):
    t = pd.read_csv(raw / "phenotype" / f"{name}.tsv", sep="\t").replace("n/a", pd.NA)
    df = df.merge(t, on="participant_id", how="left")
for c in df.columns:
    if c not in ("participant_id", "sex"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
df.to_csv(out, index=False)
print(df.head().to_string(index=False))
print(f"\nwrote {out}  shape={df.shape}")
print(df[["stai_trait", "stai_state", "bis_total", "age"]].describe().round(2).to_string())

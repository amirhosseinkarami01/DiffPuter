#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ARIA → DiffPuter preparation
* Label encode all categoricals (no one-hot)
* No imputation for categoricals
* Compute cat_classes after preprocessing
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from generate_mask import generate_mask

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
RAW_PATH      = "/teamspace/studios/this_studio/MockData_Rezaii_20251004_ARIA.xlsx"
TYPES_PATH    = "/teamspace/studios/this_studio/col_types_v2 (4).xlsx"
PREP_DATA_DIR = "/teamspace/studios/this_studio/Preprocessed"
DATA_DIR      = "datasets/neurology_ARIA"
INFO_DIR      = "datasets/Info"
DATANAME      = "neurology_ARIA"
MASK_RATIO    = 0.3
MASK_NUM      = 10
RANDOM_STATE  = 42

os.makedirs(PREP_DATA_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INFO_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 1. Load raw + filter
# ----------------------------------------------------------------------
def load_raw_and_filter():
    df = pd.read_excel(RAW_PATH)
    col_types_df = pd.read_excel(TYPES_PATH)

    existing = set(df.columns)
    type_map = {}
    dropped = []
    for _, row in col_types_df.iterrows():
        c = row['column']
        if c in existing:
            type_map[c] = row['type']
        else:
            dropped.append(c)

    if dropped:
        print(f"Dropped {len(dropped)} columns (not in data): {sorted(dropped)[:10]}...")

    keep = [c for c in df.columns if c in type_map]
    df = df[keep].copy()
    df.to_csv(f"{PREP_DATA_DIR}/00_raw_filtered.csv", index=False)
    print(f"Saved 00_raw_filtered.csv ({len(df.columns)} cols)")
    return df, type_map

# ----------------------------------------------------------------------
# 2. MoCA → MMSE
# ----------------------------------------------------------------------
def moca_to_mmse(df,
                 moca='Montreal_Cognitive_Assessment.montreal_cognitive_assessment_moca',
                 mmse='Mini_Mental_State_Examination.total_score'):
    if moca not in df.columns or mmse not in df.columns:
        print("MoCA/MMSE columns missing – skipping")
        return df
    df = df.copy()
    mapping = [5,7,9,10,11,12,13,14,15,16,17,18,19,20,20,21,22,23,24,
               25,25,26,27,27,28,28,29,29,29,30,30]
    df[moca] = pd.to_numeric(df[moca], errors='coerce').clip(0,30)
    df[mmse] = pd.to_numeric(df[mmse], errors='coerce')
    mask = df[mmse].isna() & df[moca].notna()
    df.loc[mask, mmse] = df.loc[mask, moca].map(lambda v: mapping[int(v)])
    df.to_csv(f"{PREP_DATA_DIR}/01_moca_mmse.csv", index=False)
    print(f"Converted {mask.sum()} MoCA → MMSE")
    return df

# ----------------------------------------------------------------------
# 3. Target cleaning + filter
# ----------------------------------------------------------------------
def clean_targets_filter(df,
                         targets=['ARIA.E_detected','ARIA.H_detected'],
                         infusion='# of Completed Lecanemab Infusions'):
    targets = [c for c in targets if c in df.columns]
    if not targets: return df
    df = df.copy()
    for c in targets: df[c] = df[c].fillna(0).astype(int)
    if infusion in df.columns:
        pre = len(df)
        df = df[~((df[targets[0]]==0) & (df[targets[1]]==0) & (df[infusion]<7))]
        print(f"Filtered {pre-len(df)} rows")
    df.to_csv(f"{PREP_DATA_DIR}/02_targets_filtered.csv", index=False)
    return df

# ----------------------------------------------------------------------
# 4. Categorical cleaning (guarantees string type)
# ----------------------------------------------------------------------
def clean_bad_categorical(series):
    s = series.astype(str).str.lower().str.strip()
    s = s.str.replace(r'\s+', ' ', regex=True)
    junk = ['nan','n/a','na','missing','not asked','prefer not to say',
            'decline','declined','unknown','unspecified','not applicable','no answer']
    s = s.replace(junk, 'junk')
    non_junk = s[s != 'junk']
    if len(non_junk):
        freq = non_junk.value_counts(normalize=True)
        rare = freq[freq < 0.01].index
        s = s.replace(rare, 'other')
    return s

def smart_categorical_clean(df, type_map):
    cat_cols = [c for c,t in type_map.items()
                if t in ('binary_categorical','ordinal_categorical','nominal_categorical')]

    to_clean = []
    for c in cat_cols:
        if c not in df.columns: continue
        s = df[c].dropna()
        uniq_ratio = s.nunique() / len(s) if len(s) else 0
        avg_len = s.astype(str).str.len().mean() if len(s) else 0
        if uniq_ratio > 0.1 or avg_len > 15:
            to_clean.append(c)

    print(f"Cleaning {len(to_clean)} categorical columns")
    for col in to_clean:
        series = df[col].astype(str)                # <-- force string
        series = clean_bad_categorical(series)      # <-- same cleaning
        series = series.replace('nan', np.nan)      # <-- restore NaN
        df[col] = series

    df.to_csv(f"{PREP_DATA_DIR}/03_cat_cleaned.csv", index=False)
    return df, type_map
# ----------------------------------------------------------------------
# 5. Drop datetime + text + convert types
# ----------------------------------------------------------------------
def drop_datetime_and_convert(df, type_map):
    dt_cols = [c for c,t in type_map.items() if t == 'datetime']
    df = df.drop(columns=dt_cols, errors='ignore')
    txt_cols = [c for c,t in type_map.items() if t == 'text']
    if txt_cols:
        df = df.drop(columns=txt_cols, errors='ignore')
        for c in txt_cols: type_map.pop(c, None)
    for c,t in type_map.items():
        if c not in df.columns: continue
        if t == 'identifier':
            df[c] = df[c].astype('str')
        elif t in ('numerical','target_numerical'):
            df[c] = pd.to_numeric(df[c], errors='coerce')
        elif t in ('binary_categorical','ordinal_categorical','nominal_categorical'):
            df[c] = df[c].astype('object')
    df = df.replace(['N/A','NA','missing','nan',''], np.nan)
    df.to_csv(f"{PREP_DATA_DIR}/04_typed.csv", index=False)
    return df

# ----------------------------------------------------------------------
# 6. Split
# ----------------------------------------------------------------------
def split(df):
    train, tmp = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    val, test = train_test_split(tmp, test_size=0.5, random_state=RANDOM_STATE)
    return train, val, test

# ----------------------------------------------------------------------
# 7. Label encode (fit *after* mode-imputation so cat_classes are correct)
# ----------------------------------------------------------------------
def safe_label_encode(train_series, series):
    """Encode a series using a LabelEncoder fitted on the *training* series."""
    valid = train_series.dropna()
    if len(valid) == 0:
        return pd.Series([-1] * len(series), index=series.index)

    le = LabelEncoder()
    le.fit(valid.astype(str))                # force string → uniform type
    def _map(x):
        if pd.isna(x):
            return -1
        try:
            return le.transform([str(x)])[0]
        except Exception:
            return -1
    return series.map(_map)


def encode(train, val, test, type_map):
    cat_cols = [c for c,t in type_map.items()
                if t in ('binary_categorical','ordinal_categorical','nominal_categorical')]

    dfs = {'train': train.copy(), 'val': val.copy(), 'test': test.copy()}
    encoders = {}

    for c in cat_cols:
        # ---- Fit on *training* column (already mode-imputed) ----
        train_series = dfs['train'][c]

        # ---- Transform all three splits ----
        for k in dfs:
            dfs[k][c] = safe_label_encode(train_series, dfs[k][c])

        # ---- Save the *fitted* encoder for cat_classes later ----
        le = LabelEncoder()
        le.fit(train_series.dropna().astype(str))
        encoders[c] = le

    for k, d in dfs.items():
        d.to_csv(f"{PREP_DATA_DIR}/05_encoded_{k}.csv", index=False)

    print("Saved 05_encoded_*.csv")
    return dfs['train'], dfs['val'], dfs['test'], encoders
# ----------------------------------------------------------------------
# 8. Imputation + stability (NOW IMPUTES CATEGORICALS TOO)
# ----------------------------------------------------------------------
def impute_and_stabilise(train, val, test, type_map):
    dfs = {'train': train.copy(), 'val': val.copy(), 'test': test.copy()}

    # ---------- 1. Numeric columns ----------
    num_cols = [c for c,t in type_map.items() if t in ('numerical','target_numerical')]
    viable_num = [c for c in num_cols if dfs['train'][c].notna().any()]
    if viable_num:
        imp_num = SimpleImputer(strategy='median')
        imp_num.fit(dfs['train'][viable_num])
        for k in dfs:
            dfs[k][viable_num] = imp_num.transform(dfs[k][viable_num])

    # ---------- 2. Categorical columns (mode imputation) ----------
    cat_cols = [c for c,t in type_map.items()
                if t in ('binary_categorical','ordinal_categorical','nominal_categorical')]

    if cat_cols:
        # Fit a *per-column* mode on the **training** split
        mode_imputer = {}
        for c in cat_cols:
            mode_val = dfs['train'][c].mode()
            mode_val = mode_val[0] if len(mode_val) > 0 else -1   # fallback
            mode_imputer[c] = mode_val

        # Apply to **all** splits (train / val / test)
        for k in dfs:
            for c, mode in mode_imputer.items():
                mask = dfs[k][c].isnull() | (dfs[k][c] == -1)
                dfs[k].loc[mask, c] = mode

    # ---------- 3. Safety (inf → 0, final NaN → 0) ----------
    for k in dfs:
        d = dfs[k]
        d.replace([np.inf, -np.inf], 0, inplace=True)
        d.fillna(0, inplace=True)          # should be no NaNs left

    # ---------- 4. Clip numeric outliers ----------
    if viable_num:
        still_num = [c for c in viable_num if c in dfs['train'].columns]
        if still_num:
            q_low  = dfs['train'][still_num].quantile(0.01)
            q_high = dfs['train'][still_num].quantile(0.99)
            for k in dfs:
                dfs[k][still_num] = dfs[k][still_num].clip(lower=q_low, upper=q_high, axis=1)

    # ---------- 5. Save ----------
    for k, d in dfs.items():
        d.to_csv(f"{PREP_DATA_DIR}/06_final_{k}.csv", index=False)

    return dfs['train'], dfs['val'], dfs['test']


# ----------------------------------------------------------------------
# 9. Build final dataset + cat_classes
# ----------------------------------------------------------------------
def build_diffputer(train, val, test, type_map, encoders):
    # --------------------------------------------------------------
    # 1. Concatenate splits (order does NOT matter yet)
    # --------------------------------------------------------------
    test = pd.concat([val, test], ignore_index=True)
    full = pd.concat([train, test], ignore_index=True)

    # --------------------------------------------------------------
    # 2. Build a *stable* column order:
    #     numeric  → categorical → target
    # --------------------------------------------------------------
    cols = list(train.columns)                     # keep original order as base
    final_type_map = {c: type_map[c] for c in cols if c in type_map}

    num_cols = [c for c in cols if final_type_map.get(c) in ('numerical','target_numerical')]
    cat_cols = [c for c in cols if final_type_map.get(c) in ('binary_categorical',
                                                             'ordinal_categorical',
                                                             'nominal_categorical')]
    tgt_cols = [c for c in cols if final_type_map.get(c, '').startswith('target_')]
    tgt_cols = ['ARIA.E_detected', 'ARIA.H_detected']

    # ---- sanity check -------------------------------------------------
    ordered_cols = num_cols + cat_cols + tgt_cols
    print(tgt_cols)
    missing = set(cols) - set(ordered_cols)
    if missing:
        print(f"Deleted columns {missing}")
        # raise ValueError(f"Columns lost during re-ordering: {missing}")

    # ---- apply the same order to EVERY DataFrame ----------------------
    train = train[ordered_cols]
    test  = test[ordered_cols]
    full  = full[ordered_cols]

    # --------------------------------------------------------------
    # 3. Re-compute indices *after* re-ordering
    # --------------------------------------------------------------
    num_idx = list(range(len(num_cols)))                     # 0 … N-1
    cat_idx = list(range(len(num_cols), len(num_cols)+len(cat_cols)))
    target_idx = [idx for idx, col in enumerate(ordered_cols) if col in tgt_cols] if tgt_cols else []

    print(f"num_idx: {len(num_idx)}, cat_idx: {len(cat_idx)}, target_idx: {len(target_idx)}")

    # --------------------------------------------------------------
    # 4. Save CSVs (now in the guaranteed order)
    # --------------------------------------------------------------
    full.to_csv(f"{DATA_DIR}/data.csv", index=False)
    train.to_csv(f"{DATA_DIR}/train.csv", index=False)
    test.to_csv(f"{DATA_DIR}/test.csv", index=False)
    print("Saved data.csv / train.csv / test.csv (deterministic order)")

    # --------------------------------------------------------------
    # 5. cat_classes (still from the encoders)
    # --------------------------------------------------------------
    cat_classes = []
    for col in cat_cols:
        if col in encoders:
            cat_classes.append(len(encoders[col].classes_))
        else:
            cat_classes.append(1)
    print(f"cat_classes: {cat_classes}")

    # --------------------------------------------------------------
    # 6. info.json
    # --------------------------------------------------------------
    info = {
        "num_col_idx": num_idx,
        "cat_col_idx": cat_idx,
        "target_col_idx": target_idx,
        "cat_classes": cat_classes
    }
    os.makedirs(INFO_DIR, exist_ok=True)
    with open(f"{INFO_DIR}/{DATANAME}.json", "w") as f:
        json.dump(info, f, indent=4)

    # --------------------------------------------------------------
    # 7. Masks
    # --------------------------------------------------------------
    for m in ['MCAR', 'MAR', 'MNAR_logistic_T2']:
        generate_mask(DATANAME, m, mask_num=MASK_NUM, p=MASK_RATIO, reproduce=True)
    print("Masks generated")
# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    df, type_map = load_raw_and_filter()
    df = moca_to_mmse(df)
    df = clean_targets_filter(df)
    df, type_map = smart_categorical_clean(df, type_map)
    df = drop_datetime_and_convert(df, type_map)
    train, val, test = split(df)
    train, val, test, encoders = encode(train, val, test, type_map)
    train, val, test = impute_and_stabilise(train, val, test, type_map)
    build_diffputer(train, val, test, type_map, encoders)
    print("\nAll done! Run: python main.py --dataname neurology_ARIA --mask MCAR --ratio 30")

if __name__ == "__main__":
    main()

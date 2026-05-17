import pandas as pd
import numpy as np
from config import DATA_PATH, TIME_COL, TARGET_COL, CONTEXT, CONT_FEATURES, CAT_FEATURES

def load_windows():
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Parse and sort by time
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    needed = [TIME_COL, TARGET_COL] + CONT_FEATURES + CAT_FEATURES
    df = df[needed].copy()

    #  Continuous features
    df_cont = df[CONT_FEATURES].values.astype(np.float32)
    df_cont = np.nan_to_num(df_cont, nan=0.0)

    #  Categorical features
    cat_maps = {}
    cat_encoded = np.zeros((len(df), len(CAT_FEATURES)), dtype=np.int64)

    for j, c in enumerate(CAT_FEATURES):
        s = df[c]
        uniq = sorted(s.dropna().unique().tolist())
        m = {v: i + 1 for i, v in enumerate(uniq)}
        cat_maps[c] = m
        cat_encoded[:, j] = s.map(m).fillna(0).astype(np.int64).values

    df_cat = cat_encoded

    #  Build temporal windows
    X_cont, X_cat, y = [], [], []
    label_indices = df.index[df[TARGET_COL].notna()]

    for i in label_indices:
        if i < CONTEXT:
            continue
        w = slice(i - CONTEXT, i + 1)
        X_cont.append(df_cont[w])
        X_cat.append(df_cat[w])
        y.append(df.loc[i, TARGET_COL])

    X_cont = np.asarray(X_cont, dtype=np.float32)
    X_cat = np.asarray(X_cat, dtype=np.int64)
    y = np.asarray(y)

    return X_cont, X_cat, y, cat_maps


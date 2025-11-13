#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dataset2.py – Label-encoded categorical loader
* No binary encoding
* Uses cat_classes from info.json
* Returns 11 values
"""

import os
import json
import numpy as np
import pandas as pd

DATA_DIR = 'datasets'

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dataset2.py – loader that respects the deterministic order written by data_prepare.py
"""

import os
import json
import numpy as np
import pandas as pd

DATA_DIR = 'datasets'

def load_dataset(dataname, idx=0, mask_type='MCAR', ratio='30'):
    data_dir  = f'{DATA_DIR}/{dataname}'
    info_path = f'{DATA_DIR}/Info/{dataname}.json'

    # --------------------------------------------------------------
    # 1. Load info (contains the *exact* indices after re-ordering)
    # --------------------------------------------------------------
    with open(info_path, 'r') as f:
        info = json.load(f)

    num_idx      = info['num_col_idx']
    cat_idx      = info['cat_col_idx']
    target_idx   = info.get('target_col_idx', [])
    cat_classes  = info.get('cat_classes', [2] * len(cat_idx))

    # --------------------------------------------------------------
    # 2. Load CSVs (columns are already in the correct order)
    # --------------------------------------------------------------
    train_df = pd.read_csv(f'{data_dir}/train.csv')
    test_df  = pd.read_csv(f'{data_dir}/test.csv')
    data_df  = pd.read_csv(f'{data_dir}/data.csv')
    print(train_df.columns)

    # --------------------------------------------------------------
    # 3. Load masks (they cover **all** columns, including identifier)
    # --------------------------------------------------------------
    train_mask = np.load(f'{data_dir}/masks/rate{ratio}/{mask_type}/train_mask_{idx}.npy')
    test_mask  = np.load(f'{data_dir}/masks/rate{ratio}/{mask_type}/test_mask_{idx}.npy')

    # --------------------------------------------------------------
    # 4. Drop identifier column (the first column in the raw CSVs)
    # --------------------------------------------------------------
    identifier_idx = 0
    # feature_idx = [i for i in range(train_df.shape[1]) if i != identifier_idx]
    feature_idx = [i for i in range(train_df.shape[1])]

    # train_mask = train_mask[:, feature_idx]
    # test_mask  = test_mask[:,  feature_idx]

    # --------------------------------------------------------------
    # 5. Split numeric / categorical using the *saved* indices
    # --------------------------------------------------------------
    train_num = train_df.iloc[:, num_idx].values.astype(np.float32)
    test_num  = test_df.iloc[:,  num_idx].values.astype(np.float32)

    train_cat = train_df.iloc[:, cat_idx].values.astype(np.float32)
    test_cat  = test_df.iloc[:,  cat_idx].values.astype(np.float32)

    train_tar =  train_df.iloc[:, target_idx].values.astype(np.float32)
    test_tar = test_df.iloc[:, target_idx].values.astype(np.float32)

    # --------------------------------------------------------------
    # 6. Build final X (no extra columns, exact order)
    # --------------------------------------------------------------
    train_X = np.hstack([train_num, train_cat, train_tar])
    test_X  = np.hstack([test_num , test_cat, test_tar])

    # --------------------------------------------------------------
    # 7. Masks – already aligned with the feature matrix
    # --------------------------------------------------------------
    train_mask_ext = train_mask
    test_mask_ext  = test_mask

    # dummy cat_bin_num (kept for compatibility with the old API)
    cat_bin_num = np.array([1] * len(cat_idx), dtype=int)

    # --------------------------------------------------------------
    # 8. Return the 11-tuple expected by DiffPuter
    # --------------------------------------------------------------
    return (
        train_X, test_X,
        train_mask, test_mask,          # ori_*_mask (full feature masks)
        train_num, test_num,
        train_cat, test_cat,            # cat indices (already label-encoded)
        train_mask_ext, test_mask_ext,
        cat_bin_num
    )

# ----------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------
def mean_std(data, mask):
    mask = ~mask
    mask = mask.astype(np.float32)
    mask_sum = mask.sum(0)
    mask_sum[mask_sum == 0] = 1
    mean = (data * mask).sum(0) / mask_sum
    var = ((data - mean) ** 2 * mask).sum(0) / mask_sum
    std = np.sqrt(var)
    return mean, std

def get_eval(dataname, X_recon, X_true, truth_cat_idx, num_num, cat_bin_num, mask, oos=False):
    num_mask = mask[:, :num_num].astype(bool)
    num_pred = X_recon[:, :num_num]
    num_true = X_true[:, :num_num]
    div = num_pred[num_mask] - num_true[num_mask]
    mae = np.abs(div).mean()
    rmse = np.sqrt((div**2).mean())
    return mae, rmse

# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
# """
# dataset2.py – robust version for DiffPuter
# * Handles FULL 149-column masks (including target)
# * Drops only identifier
# * Returns exactly 11 values
# """

# import numpy as np
# import pandas as pd
# import os
# import json

# DATA_DIR = 'datasets'


# def load_dataset(dataname, idx=0, mask_type='MCAR', ratio='30'):
#     data_dir = f'{DATA_DIR}/{dataname}'
#     info_path = f'{DATA_DIR}/Info/{dataname}.json'
#     print()

#     # ------------------------------------------------------------------
#     # 1. Load info.json
#     # ------------------------------------------------------------------
#     with open(info_path, 'r') as f:
#         info = json.load(f)
#     target_col_idx = np.array(info['target_col_idx'], dtype=int)

#     # ------------------------------------------------------------------
#     # 2. Load CSVs + FULL masks
#     # ------------------------------------------------------------------
#     train_df = pd.read_csv(f'{data_dir}/train.csv')
#     test_df  = pd.read_csv(f'{data_dir}/test.csv')
#     data_df  = pd.read_csv(f'{data_dir}/data.csv')

#     train_mask_path = f'{data_dir}/masks/rate{ratio}/{mask_type}/train_mask_{idx}.npy'
#     test_mask_path  = f'{data_dir}/masks/rate{ratio}/{mask_type}/test_mask_{idx}.npy'

#     if not os.path.exists(train_mask_path):
#         raise FileNotFoundError(f"Mask not found: {train_mask_path}")
#     if not os.path.exists(test_mask_path):
#         raise FileNotFoundError(f"Mask not found: {test_mask_path}")

#     full_train_mask = np.load(train_mask_path)  # (N, 149)
#     full_test_mask  = np.load(test_mask_path)   # (N, 149)

#     cols = train_df.columns.tolist()
#     print(cols[:5])
#     n_cols = len(cols)

#     if full_train_mask.shape[1] != n_cols:
#         raise ValueError(f"Mask has {full_train_mask.shape[1]} cols, but CSV has {n_cols}")

#     # ------------------------------------------------------------------
#     # 3. Drop only identifier (keep target in mask)
#     # ------------------------------------------------------------------
#     identifier_idx = [0]
#     feature_cols_idx = [i for i in range(n_cols) if i not in identifier_idx]
#     print("Feature columns (after dropping ID and extra target):", feature_cols_idx[:10], "...")

#     ori_train_mask = full_train_mask
#     ori_test_mask  = full_test_mask

#     train_mask = full_train_mask[:, feature_cols_idx]
#     test_mask  = full_test_mask[:, feature_cols_idx]

#     # ------------------------------------------------------------------
#     # 4. Get column names from info.json (MUST BE BEFORE USE!)
#     # ------------------------------------------------------------------
#     num_col_names = [train_df.columns[i] for i in info['num_col_idx']]
#     cat_col_names = [train_df.columns[i] for i in info['cat_col_idx']]

#     print(f"NUMERIC columns (from info.json): {len(num_col_names)}")
#     print(f"CATEGORICAL columns (from info.json): {len(cat_col_names)}")

#     # ------------------------------------------------------------------
#     # 5. Numeric part
#     # ------------------------------------------------------------------
#     train_num = train_df[num_col_names].values.astype(np.float32)
#     test_num  = test_df[num_col_names].values.astype(np.float32)

#     # ------------------------------------------------------------------
#     # 6. Categorical part – binary encoding (by name)
#     # ------------------------------------------------------------------
#     train_cat_bin = []
#     test_cat_bin  = []
#     cat_bin_num   = []
#     train_cat_idx_list = []
#     test_cat_idx_list  = []

#     if cat_col_names:
#         print(f"Processing {len(cat_col_names)} categorical columns...")
#         data_cat = data_df[cat_col_names].astype(str)

#         for col in cat_col_names:
#             map_path_bin = f'{data_dir}/{col}_map_bin.json'
#             map_path_idx = f'{data_dir}/{col}_map_idx.json'

#             if not os.path.exists(map_path_bin):
#                 print(f'  Creating binary map for: {col}')
#                 categories = data_cat[col].dropna().unique()
#                 if len(categories) == 0:
#                     print(f"    WARNING: No values in {col}. Using 1 bit (0).")
#                     n_bits = 1
#                     cat_to_bin = {'__null__': '0'}
#                     cat_to_idx = {'__null__': 0}
#                 else:
#                     n_cat = len(categories)
#                     n_bits = max((n_cat - 1).bit_length(), 1)
#                     cat_to_bin = {cat: format(i, f'0{n_bits}b') for i, cat in enumerate(categories)}
#                     cat_to_idx = {cat: i for i, cat in enumerate(categories)}

#                 with open(map_path_bin, 'w') as f:
#                     json.dump(cat_to_bin, f)
#                 with open(map_path_idx, 'w') as f:
#                     json.dump(cat_to_idx, f)
#             else:
#                 with open(map_path_bin, 'r') as f:
#                     cat_to_bin = json.load(f)
#                 sample = next(iter(cat_to_bin.values()))
#                 n_bits = len(sample)
#                 with open(map_path_idx, 'r') as f:
#                     cat_to_idx = json.load(f)

#             fill = '0' * n_bits
#             train_enc = train_df[col].astype(str).map(cat_to_bin).fillna(fill)
#             test_enc  = test_df[col].astype(str).map(cat_to_bin).fillna(fill)

#             train_bin = np.array([list(map(int, b)) for b in train_enc], dtype=np.float32)
#             test_bin  = np.array([list(map(int, b)) for b in test_enc], dtype=np.float32)

#             train_cat_bin.append(train_bin)
#             test_cat_bin.append(test_bin)
#             cat_bin_num.append(n_bits)

#             train_idx = train_df[col].astype(str).map(cat_to_idx).fillna(-1).values.astype(np.int64)
#             test_idx  = test_df[col].astype(str).map(cat_to_idx).fillna(-1).values.astype(np.int64)
#             train_cat_idx_list.append(train_idx)
#             test_cat_idx_list.append(test_idx)

#         # Concatenate AFTER loop
#         train_cat_bin = np.concatenate(train_cat_bin, axis=1)
#         test_cat_bin  = np.concatenate(test_cat_bin, axis=1)
#         cat_bin_num   = np.array(cat_bin_num, dtype=int)
#         train_cat_idx = np.stack(train_cat_idx_list, axis=1)
#         test_cat_idx  = np.stack(test_cat_idx_list, axis=1)

#         print(f"Final: {len(cat_bin_num)} categorical columns → {cat_bin_num.sum()} bits total")

#         if len(cat_bin_num) != len(cat_col_names):
#             raise ValueError(f"cat_bin_num length {len(cat_bin_num)} != cat_col_names {len(cat_col_names)}")

#     else:
#         train_cat_bin = np.empty((train_num.shape[0], 0), dtype=np.float32)
#         test_cat_bin  = np.empty((test_num.shape[0], 0), dtype=np.float32)
#         train_cat_idx = np.empty((train_num.shape[0], 0), dtype=np.int64)
#         test_cat_idx  = np.empty((test_num.shape[0], 0), dtype=np.int64)
#         cat_bin_num   = np.array([], dtype=int)

#     # ------------------------------------------------------------------
#     # 7. Final X (features + target)
#     # ------------------------------------------------------------------
#     train_X = np.concatenate([train_num, train_cat_bin], axis=1)
#     test_X  = np.concatenate([test_num, test_cat_bin], axis=1)
#     print(f'dataset: train_X shape {train_X.shape}')

#     # ------------------------------------------------------------------
#     # 8. Extend masks for binary bits
#     # ------------------------------------------------------------------
#     def extend_binary_mask(mask, bin_counts):
#         if mask.shape[1] == 0:
#             return np.zeros((mask.shape[0], 0), dtype=bool)
#         if len(bin_counts) != mask.shape[1]:
#             raise ValueError(f"bin_counts length {len(bin_counts)} != mask columns {mask.shape[1]}")

#         n_rows, n_cats = mask.shape
#         total_bits = bin_counts.sum()
#         extended = np.zeros((n_rows, total_bits), dtype=bool)
#         start = 0
#         for i, bits in enumerate(bin_counts):
#             end = start + bits
#             if bits > 0:
#                 extended[:, start:end] = np.tile(mask[:, i:i+1], (1, bits))
#             start = end
#         return extended

#     if len(cat_col_names) > 0:
#         n_num = len(num_col_names)
#         num_mask_train = train_mask[:, :n_num]
#         cat_mask_train = train_mask[:, n_num:]
#         num_mask_test  = test_mask[:, :n_num]
#         cat_mask_test  = test_mask[:, n_num:]

#         cat_mask_train_ext = extend_binary_mask(cat_mask_train, cat_bin_num)
#         cat_mask_test_ext  = extend_binary_mask(cat_mask_test, cat_bin_num)

#         train_mask_ext = np.concatenate([num_mask_train, cat_mask_train_ext], axis=1)
#         test_mask_ext  = np.concatenate([num_mask_test, cat_mask_test_ext], axis=1)
#     else:
#         train_mask_ext = train_mask
#         test_mask_ext  = test_mask

#     # ------------------------------------------------------------------
#     # 9. Return 11 values
#     # ------------------------------------------------------------------
#     return (
#         train_X, test_X,
#         ori_train_mask, ori_test_mask,
#         train_num, test_num,
#         train_cat_idx, test_cat_idx,
#         train_mask_ext, test_mask_ext,
#         cat_bin_num
#     )


# # ----------------------------------------------------------------------
# # mean_std & get_eval – FIXED
# # ----------------------------------------------------------------------
# def mean_std(data, mask):
#     mask = ~mask
#     mask = mask.astype(np.float32)
#     mask_sum = mask.sum(0)
#     mask_sum[mask_sum == 0] = 1
#     mean = (data * mask).sum(0) / mask_sum
#     var = ((data - mean) ** 2 * mask).sum(0) / mask_sum
#     std = np.sqrt(var)
#     return mean, std


# def get_eval(dataname, X_recon, X_true, truth_cat_idx, num_num, cat_bin_num, mask, oos=False):
#     data_dir = f'{DATA_DIR}/{dataname}'
#     info_path = f'{DATA_DIR}/Info/{dataname}.json'
#     with open(info_path, 'r') as f:
#         info = json.load(f)

#     train_df = pd.read_csv(f'{data_dir}/train.csv')
#     cols = train_df.columns.tolist()

#     num_col_names = [cols[i] for i in info['num_col_idx']]
#     cat_col_names = [cols[i] for i in info['cat_col_idx']]

#     num_true = X_true[:, :num_num]
#     cat_true = truth_cat_idx
#     num_pred = X_recon[:, :num_num]
#     cat_pred = X_recon[:, num_num:]

#     num_mask = mask[:, [cols.index(c) for c in num_col_names]].astype(bool)
#     cat_mask = mask[:, [cols.index(c) for c in cat_col_names]].astype(bool)

#     div = num_pred[num_mask] - num_true[num_mask]
#     mae = np.abs(div).mean()
#     rmse = np.sqrt((div**2).mean())
#     return mae, rmse

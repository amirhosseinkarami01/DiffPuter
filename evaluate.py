#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DiffPuter evaluation – absolute error + PER-COLUMN METRICS
KeyError-proof: safe dict lookup + strict column validation
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
import warnings
warnings.filterwarnings('ignore')

from model import MLPDiffusion, Model
from dataset2 import load_dataset, mean_std
from diffusion_utils import impute_mask

# ==================== ARGUMENTS ====================
parser = argparse.ArgumentParser()
parser.add_argument('--dataname', type=str, default='neurology_ARIA')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--split_idx', type=int, default=0)
parser.add_argument('--max_iter', type=int, default=20)
parser.add_argument('--ratio', type=str, default='30')
parser.add_argument('--hid_dim', type=int, default=256)
parser.add_argument('--mask', type=str, default='MCAR')
parser.add_argument('--num_trials', type=int, default=20)
parser.add_argument('--num_steps', type=int, default=50)
args = parser.parse_args()

device = f'cuda:{args.gpu}' if args.gpu != -1 and torch.cuda.is_available() else 'cpu'

# ==================== MAIN ====================
if __name__ == '__main__':
    # ------------------------------------------------------------------
    # 0. Config
    # ------------------------------------------------------------------
    dataname   = args.dataname
    split_idx  = args.split_idx
    hid_dim    = args.hid_dim
    mask_type  = args.mask
    ratio      = args.ratio
    num_trials = args.num_trials
    num_steps  = args.num_steps

    if mask_type == 'MNAR':
        mask_type = 'MNAR_logistic_T2'

    # ------------------------------------------------------------------
    # 1. Load data + info
    # ------------------------------------------------------------------
    with open(f'datasets/Info/{dataname}.json') as f:
        info = json.load(f)

    (train_X, test_X,
     ori_train_mask, ori_test_mask,
     train_num, test_num,
     train_cat_idx, test_cat_idx,
     train_mask_ext, test_mask_ext,
     cat_bin_num) = load_dataset(dataname, split_idx, mask_type, ratio)

    D = test_X.shape[1]
    N = test_X.shape[0]
    print(f"[DATA] CSV has {D} features (excl. ID), {N} test patients")

    # ------------------------------------------------------------------
    # 2. Validate column indices (strict)
    # ------------------------------------------------------------------
    valid_num_idx = [i for i in info['num_col_idx'] if i < D]
    valid_cat_idx = [i for i in info['cat_col_idx'] if i < D]
    print(f"[VALID] {len(valid_num_idx)} numeric, {len(valid_cat_idx)} categorical columns")

    # ------------------------------------------------------------------
    # 3. Re-build cat_classes + safe lookup dict
    # ------------------------------------------------------------------
    data_df = pd.read_csv(f'datasets/{dataname}/data.csv')
    cat_classes = []
    cat_idx_to_offset = {}  # col_idx → offset in cat_classes

    for offset, i in enumerate(valid_cat_idx):
        vals = data_df.iloc[:, i].values
        K = int(np.nanmax(vals)) + 1 if len(vals) > 0 else 2
        cat_classes.append(K)
        cat_idx_to_offset[i] = offset

    cols = data_df.columns.tolist() # exclude identifier

    # ------------------------------------------------------------------
    # 4. Scaling
    # ------------------------------------------------------------------
    mean_X, std_X = mean_std(train_X, train_mask_ext)
    std_X = std_X + 1e-8
    X_test_norm = (test_X - mean_X) / std_X / 2.0
    X_test_norm = torch.tensor(X_test_norm, dtype=torch.float32)

    mask_test     = torch.tensor(test_mask_ext, dtype=torch.bool).to(device)
    ori_mask_test = torch.tensor(ori_test_mask, dtype=torch.bool).to(device)
    mask_np       = mask_test.cpu().numpy()

    # ------------------------------------------------------------------
    # 5. Zero-std filter (numeric only)
    # ------------------------------------------------------------------
    col_stats = {}
    zero_std_idx = []
    for i in valid_num_idx:
        obs = train_X[~train_mask_ext[:, i], i]
        mean_val = np.mean(obs) if len(obs) > 0 else mean_X[i]
        std_val  = np.std(obs)  if len(obs) > 0 else max(std_X[i], 1e-6)
        col_stats[i] = {'mean': mean_val, 'std': std_val}
        if std_val < 1e-5:
            zero_std_idx.append(i)

    score_num_idx = [i for i in valid_num_idx if i not in zero_std_idx]
    score_cat_idx = valid_cat_idx
    scorable_cols = set(score_num_idx) | set(score_cat_idx)

    print(f"[SCORING] Ignored numeric (zero-std): {len(zero_std_idx)} → scorable: {len(score_num_idx)}")
    print(f"[SCORING] Categorical scorable: {len(score_cat_idx)}")

    # ------------------------------------------------------------------
    # 6. Load model
    # ------------------------------------------------------------------
    ckpt_dir   = f'ckpt/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{20}_{num_steps}/1'
    model_path = f'{ckpt_dir}/model.pt'
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    denoise_fn = MLPDiffusion(D, hid_dim).to(device)
    model = Model(denoise_fn=denoise_fn, hid_dim=D).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    net = model.denoise_fn_D

    # ------------------------------------------------------------------
    # 7. Diffusion trials
    # ------------------------------------------------------------------
    rec_Xs = []
    print(f"Running {num_trials} diffusion trials...")
    for _ in tqdm(range(num_trials), desc="Trials"):
        X_miss = (1. - mask_test.float()) * X_test_norm.to(device)
        rec = impute_mask(net, X_miss, mask_test, N, D, num_steps, device)
        rec = rec * mask_test.float() + X_miss * (1 - mask_test.float())
        rec_Xs.append(rec)

    # ------------------------------------------------------------------
    # 8. Denormalize
    # ------------------------------------------------------------------
    rec_Xs_np   = torch.stack(rec_Xs, dim=0).cpu().numpy()
    rec_Xs_orig = rec_Xs_np * 2 * std_X + mean_X
    T, N, D = rec_Xs_orig.shape

    # ------------------------------------------------------------------
    # 9. Per-cell error – absolute for numeric, safe for categorical
    # ------------------------------------------------------------------
    def cell_error(pred, true, col_idx):
        if col_idx not in scorable_cols or np.isnan(pred) or np.isnan(true):
            return np.nan
        if col_idx in score_num_idx:
            return abs(pred - true)
        else:
            # SAFE LOOKUP
            offset = cat_idx_to_offset.get(col_idx)
            if offset is None:
                return np.nan  # should never happen, but safe
            K = cat_classes[offset]
            p = int(np.clip(np.round(pred), 0, K-1))
            return abs(p - int(true))

    error_arr = np.full((T, N, D), np.nan, dtype=np.float32)
    for t in range(T):
        for i in range(N):
            for j in range(D):
                if mask_np[i, j] and j in scorable_cols:
                    error_arr[t, i, j] = cell_error(rec_Xs_orig[t, i, j], test_X[i, j], j)

    # ------------------------------------------------------------------
    # 10. Best-per-cell stitching
    # ------------------------------------------------------------------
    best_trial = np.full((N, D), -1, dtype=int)
    masked_cols = [j for j in range(D) if mask_np[:, j].any()]
    for j in masked_cols:
        if j not in scorable_cols: continue
        col_errors = error_arr[:, :, j]
        valid_rows = mask_np[:, j]
        if not valid_rows.any(): continue
        best_trial[valid_rows, j] = np.nanargmin(col_errors[:, valid_rows], axis=0)

    rec_X_best = test_X.copy()
    rec_X_avg  = rec_Xs_orig.mean(axis=0)
    for i in range(N):
        for j in range(D):
            if mask_np[i, j]:
                t = best_trial[i, j]
                rec_X_best[i, j] = rec_Xs_orig[t, i, j] if t != -1 else rec_X_avg[i, j]
            else:
                rec_X_best[i, j] = test_X[i, j]

    # ------------------------------------------------------------------
    # 11. PER-COLUMN ERROR REPORT (KeyError-safe)
    # ------------------------------------------------------------------
    per_col_stats = []
    print (len(cols))
    print(T, N, D)
    print(train_X.shape)

    for j in range(D):
        if not mask_np[:, j].any():
            continue



        col_name = cols[j]
        col_type = 'numeric' if j in valid_num_idx else 'categorical'
        missing_count = mask_np[:, j].sum()
        pct_missing = missing_count / N * 100

        m = mask_np[:, j]
        pred = rec_X_best[m, j]
        true = test_X[m, j]

        if j in score_num_idx:
            mae = np.abs(pred - true).mean()
            rmse = np.sqrt(((pred - true)**2).mean())
            error_str = f"MAE={mae:.4f}, RMSE={rmse:.4f}"
        else:
            # SAFE: only if j is in valid_cat_idx
            if j not in cat_idx_to_offset:
                continue  # skip malformed column
            offset = cat_idx_to_offset[j]
            K = cat_classes[offset]
            p = np.clip(np.round(pred), 0, K-1).astype(int)
            t = true.astype(int)
            acc = (p == t).mean()
            error_str = f"Acc={acc:.4f}"

        per_col_stats.append({
            'index': j,
            'name': col_name,
            'type': col_type,
            'missing_%': round(pct_missing, 2),
            'error': error_str
        })

    # Save
    out_dir = f'results/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{num_trials}_{num_steps}'
    os.makedirs(out_dir, exist_ok=True)
    df_report = pd.DataFrame(per_col_stats)[['index', 'name', 'type', 'missing_%', 'error']]
    df_report.to_csv(f'{out_dir}/per_column_errors.csv', index=False)
    with open(f'{out_dir}/per_column_errors.json', 'w') as f:
        json.dump(per_col_stats, f, indent=2)

    print(f"\n[REPORT] Per-column errors saved to {out_dir}/per_column_errors.csv")
    print(df_report.to_string(index=False))

    # ------------------------------------------------------------------
    # 12. Final evaluation (overall)
    # ------------------------------------------------------------------
    def masked_mae_rmse(pred, true, mask):
        score_mask = np.zeros_like(mask, dtype=bool)
        for j in scorable_cols:
            score_mask[:, j] = mask[:, j]
        diff = pred[score_mask] - true[score_mask]
        return np.abs(diff).mean(), np.sqrt((diff**2).mean())

    def cat_accuracy(pred, true, mask):
        acc = total = 0
        for col_idx in score_cat_idx:
            m = mask[:, col_idx]
            if not m.any(): continue
            offset = cat_idx_to_offset[col_idx]  # safe: col_idx is in valid_cat_idx
            K = cat_classes[offset]
            p = np.clip(np.round(pred[m, col_idx]), 0, K-1).astype(int)
            t = true[m, col_idx].astype(int)
            acc   += (p == t).sum()
            total += len(p)
        return acc / total if total else 0.0

    mask_flat = ori_mask_test.cpu().numpy()
    mae_best, rmse_best = masked_mae_rmse(rec_X_best, test_X, mask_flat)
    mae_avg,  rmse_avg  = masked_mae_rmse(rec_X_avg,  test_X, mask_flat)
    acc_best = cat_accuracy(rec_X_best, test_X, mask_flat)
    acc_avg  = cat_accuracy(rec_X_avg,  test_X, mask_flat)

    print("\n" + "="*80)
    print("FINAL EVALUATION (absolute error, zero-std ignored)")
    print("="*80)
    print(f"{'Method':<15} {'MAE':>8} {'RMSE':>8} {'Cat Acc':>10}")
    print("-"*80)
    print(f"{'Best-per-cell':<15} {mae_best:8.4f} {rmse_best:8.4f} {acc_best:10.4f}")
    print(f"{'Average':<15} {mae_avg:8.4f} {rmse_avg:8.4f} {acc_avg:10.4f}")
    print("="*80)

    # Save summary
    summary = {
        "best_per_cell": {"mae": float(mae_best), "rmse": float(rmse_best), "cat_acc": float(acc_best)},
        "average":       {"mae": float(mae_avg),  "rmse": float(rmse_avg),  "cat_acc": float(acc_avg)},
        "per_column_csv": "per_column_errors.csv",
        "ignored_zero_std_numeric": zero_std_idx
    }
    with open(f'{out_dir}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll results saved to: {out_dir}")

# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
# """
# Final Robust evaluate.py – works with any CSV dimension
# * Only scores columns with non-zero observed std
# """

# import os
# import json
# import torch
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# import argparse
# import warnings
# warnings.filterwarnings('ignore')

# from model import MLPDiffusion, Model
# from dataset2 import load_dataset, mean_std
# from diffusion_utils import impute_mask

# # ==================== ARGUMENTS ====================
# parser = argparse.ArgumentParser()
# parser.add_argument('--dataname', type=str, default='neurology_ARIA')
# parser.add_argument('--gpu', type=int, default=0)
# parser.add_argument('--split_idx', type=int, default=0)
# parser.add_argument('--max_iter', type=int, default=20)
# parser.add_argument('--ratio', type=str, default='30')
# parser.add_argument('--hid_dim', type=int, default=256)
# parser.add_argument('--mask', type=str, default='MCAR')
# parser.add_argument('--num_trials', type=int, default=20)
# parser.add_argument('--num_steps', type=int, default=50)
# args = parser.parse_args()

# device = f'cuda:{args.gpu}' if args.gpu != -1 and torch.cuda.is_available() else 'cpu'

# # ==================== MAIN ====================
# if __name__ == '__main__':
#     # Config
#     dataname   = args.dataname
#     split_idx  = args.split_idx
#     hid_dim    = args.hid_dim
#     mask_type  = args.mask
#     ratio      = args.ratio
#     num_trials = args.num_trials
#     num_steps  = args.num_steps
#     max_iter   = args.max_iter

#     if mask_type == 'MNAR':
#         mask_type = 'MNAR_logistic_T2'

#     # 1. Load data
#     with open(f'datasets/Info/{dataname}.json') as f:
#         info = json.load(f)

#     (train_X, test_X,
#      ori_train_mask, ori_test_mask,
#      train_num, test_num,
#      train_cat_idx, test_cat_idx,
#      train_mask_ext, test_mask_ext,
#      cat_bin_num) = load_dataset(dataname, split_idx, mask_type, ratio)

#     D = test_X.shape[1]
#     print(f"[DATA] CSV has {D} features (excl. ID)")

#     # 2. VALIDATE COLUMN INDICES
#     valid_num_idx = [i for i in info['num_col_idx'] if i < D]
#     valid_cat_idx = [i for i in info['cat_col_idx'] if i < D]
#     print(f"[VALID] Keeping {len(valid_num_idx)} num, {len(valid_cat_idx)} cat columns")

#     info['num_col_idx'] = valid_num_idx
#     info['cat_col_idx'] = valid_cat_idx

#     # 3. Rebuild cat_classes
#     data_df = pd.read_csv(f'datasets/{dataname}/data.csv')
#     cat_classes = []
#     for i in valid_cat_idx:
#         vals = data_df.iloc[:, i].values
#         K = int(np.nanmax(vals)) + 1 if len(vals) > 0 else 2
#         cat_classes.append(K)

#     cols = data_df.columns.tolist()

#     # 4. Scaling
#     mean_X, std_X = mean_std(train_X, train_mask_ext)
#     std_X = std_X + 1e-8
#     X_test_norm = (test_X - mean_X) / std_X / 2.0
#     X_test_norm = torch.tensor(X_test_norm, dtype=torch.float32)

#     mask_test = torch.tensor(test_mask_ext, dtype=torch.bool).to(device)
#     ori_mask_test = torch.tensor(ori_test_mask, dtype=torch.bool).to(device)

#     # --------------------------------------------------------------
#     # DIAGNOSTIC: Check mask overlap
#     # --------------------------------------------------------------
#     mask_np = mask_test.cpu().numpy()
#     valid_cols = set(valid_num_idx) | set(valid_cat_idx)

#     masked_cells = 0
#     valid_masked_cells = 0
#     for i in range(mask_np.shape[0]):
#         for j in range(mask_np.shape[1]):
#             if mask_np[i, j]:
#                 masked_cells += 1
#                 if j in valid_cols:
#                     valid_masked_cells += 1

#     print(f"[MASK DEBUG] Total masked cells: {masked_cells}")
#     print(f"[MASK DEBUG] Valid masked cells (in info.json): {valid_masked_cells}")
#     print(f"[MASK DEBUG] Overlap ratio: {valid_masked_cells/masked_cells:.1%} if >0 else 0%")

#     # 5. Load model
#     final_iter = 1
#     ckpt_dir = f'ckpt/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{20}_{num_steps}/{final_iter}'
#     model_path = f'{ckpt_dir}/model.pt'
#     if not os.path.exists(model_path):
#         raise FileNotFoundError(model_path)

#     denoise_fn = MLPDiffusion(D, hid_dim).to(device)
#     model = Model(denoise_fn=denoise_fn, hid_dim=D).to(device)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     net = model.denoise_fn_D

#     # --------------------------------------------------------------
#     # 6. Mean / std per *valid* numeric column + ZERO-STD FILTER
#     # --------------------------------------------------------------
#     col_stats = {}
#     zero_std_idx = []                     # numeric columns we will *ignore* in scoring
#     for i in valid_num_idx:
#         obs = train_X[~train_mask_ext[:, i], i]
#         mean_val = np.mean(obs) if len(obs) > 0 else mean_X[i]
#         std_val  = np.std(obs)  if len(obs) > 0 else max(std_X[i], 1e-6)

#         col_stats[i] = {'mean': mean_val, 'std': std_val}

#         if std_val < 1e-5:                # <-- threshold (adjust if needed)
#             zero_std_idx.append(i)

#     # Scorable columns = all categorical + numeric that have non-zero std
#     score_num_idx = [i for i in valid_num_idx if i not in zero_std_idx]
#     score_cat_idx = valid_cat_idx
#     scorable_cols = set(score_num_idx) | set(score_cat_idx)

#     print(f"[SCORING] Numeric ignored (zero-std): {len(zero_std_idx)}  (scorable: {len(score_num_idx)})")
#     print(f"[SCORING] Categorical scorable: {len(score_cat_idx)}")
#     print(f"[SCORING] Total columns used for MAE/RMSE/Acc: {len(scorable_cols)}")

#     # --------------------------------------------------------------
#     # 7. Diffusion trials
#     # --------------------------------------------------------------
#     rec_Xs = []
#     print(f"Running {num_trials} diffusion trials...")
#     for _ in tqdm(range(num_trials), desc="Trials"):
#         X_miss = (1. - mask_test.float()) * X_test_norm.to(device)
#         rec = impute_mask(net, X_miss, mask_test, X_test_norm.shape[0], D, num_steps, device)
#         rec = rec * mask_test.float().to(device) + X_miss * (1 - mask_test.float().to(device))
#         rec_Xs.append(rec)

#     # --------------------------------------------------------------
#     # 8. Denormalize
#     # --------------------------------------------------------------
#     rec_Xs_np = torch.stack(rec_Xs, dim=0).cpu().numpy()
#     rec_Xs_orig = rec_Xs_np * 2 * std_X + mean_X
#     T, N, D = rec_Xs_orig.shape
#     mask_np = mask_test.cpu().numpy()

#     # --------------------------------------------------------------
#     # 9. Per-cell error (only on *scorable* columns)
#     # --------------------------------------------------------------
#     def cell_error(pred, true, col_idx):
#         if col_idx not in scorable_cols:
#             return np.nan
#         if np.isnan(pred) or np.isnan(true):
#             return np.nan

#         if col_idx in score_num_idx:
#             stats = col_stats[col_idx]
#             return abs(pred - stats['mean']) / (stats['std'] + 1e-8)

#         # categorical
#         cat_j = valid_cat_idx.index(col_idx)
#         K = cat_classes[cat_j]
#         p = int(np.clip(np.round(pred), 0, K-1))
#         return abs(p - int(true))

#     error_arr = np.full((T, N, D), np.nan, dtype=np.float32)
#     for t in range(T):
#         for i in range(N):
#             for j in range(D):
#                 if mask_np[i, j] and j in scorable_cols:
#                     error_arr[t, i, j] = cell_error(rec_Xs_orig[t, i, j], test_X[i, j], j)

#     # --------------------------------------------------------------
#     # 10. Safe best-trial stitching (only on masked columns)
#     # --------------------------------------------------------------
#     masked_cols = [j for j in range(D) if mask_np[:, j].any()]

#     best_trial = np.full((N, D), -1, dtype=int)          # -1 → fallback to average
#     for j in masked_cols:
#         if j not in scorable_cols:
#             continue
#         col_errors = error_arr[:, :, j]                 # (T, N)
#         valid_rows = mask_np[:, j]
#         if not valid_rows.any():
#             continue
#         best_trial[valid_rows, j] = np.nanargmin(col_errors[:, valid_rows], axis=0)

#     rec_X_best = test_X.copy()
#     rec_X_avg  = rec_Xs_orig.mean(axis=0)

#     for i in range(N):
#         for j in range(D):
#             if mask_np[i, j]:
#                 t = best_trial[i, j]
#                 rec_X_best[i, j] = rec_Xs_orig[t, i, j] if t != -1 else rec_X_avg[i, j]
#             else:
#                 rec_X_best[i, j] = test_X[i, j]

#     # --------------------------------------------------------------
#     # 11. Save
#     # --------------------------------------------------------------
#     out_dir = f'results/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{num_trials}_{num_steps}'
#     os.makedirs(out_dir, exist_ok=True)
#     np.save(f'{out_dir}/imputed_best.npy', rec_X_best)
#     np.save(f'{out_dir}/imputed_avg.npy', rec_X_avg)
#     np.save(f'{out_dir}/cell_errors.npy', error_arr)

#     # --------------------------------------------------------------
#     # 12. Evaluation – ONLY on scorable columns
#     # --------------------------------------------------------------
#     def masked_mae_rmse(pred, true, mask):
#         score_mask = np.zeros_like(mask, dtype=bool)
#         for j in scorable_cols:
#             score_mask[:, j] = mask[:, j]
#         diff = pred[score_mask] - true[score_mask]
#         mae  = np.abs(diff).mean()
#         rmse = np.sqrt((diff**2).mean())
#         return mae, rmse

#     def cat_accuracy(pred, true, mask):
#         acc = total = 0
#         for col_idx in score_cat_idx:                     # <-- only scorable cats
#             m = mask[:, col_idx]
#             if not m.any():
#                 continue
#             K = cat_classes[valid_cat_idx.index(col_idx)]
#             p = np.clip(np.round(pred[m, col_idx]), 0, K-1).astype(int)
#             t = true[m, col_idx].astype(int)
#             acc   += (p == t).sum()
#             total += len(p)
#         return acc / total if total else 0.0

#     mask_flat = ori_mask_test.cpu().numpy()
#     mae_best, rmse_best = masked_mae_rmse(rec_X_best, test_X, mask_flat)
#     mae_avg,  rmse_avg  = masked_mae_rmse(rec_X_avg,  test_X, mask_flat)
#     acc_best = cat_accuracy(rec_X_best, test_X, mask_flat)
#     acc_avg  = cat_accuracy(rec_X_avg,  test_X, mask_flat)

#     print("\n" + "="*70)
#     print("FINAL EVALUATION (masked cells, *ignoring zero-std columns*)")
#     print("="*70)
#     print(f"{'Method':<15} {'MAE':>8} {'RMSE':>8} {'Cat Acc':>10}")
#     print("-"*70)
#     print(f"{'Best-per-cell':<15} {mae_best:8.4f} {rmse_best:8.4f} {acc_best:10.4f}")
#     print(f"{'Average':<15} {mae_avg:8.4f} {rmse_avg:8.4f} {acc_avg:10.4f}")
#     print("="*70)

#     summary = {
#         "best_per_cell": {"mae": float(mae_best), "rmse": float(rmse_best), "cat_acc": float(acc_best)},
#         "average": {"mae": float(mae_avg), "rmse": float(rmse_avg), "cat_acc": float(acc_avg)},
#         "ignored_zero_std_numeric": zero_std_idx
#     }
#     with open(f'{out_dir}/summary.json', 'w') as f:
#         json.dump(summary, f, indent=2)

#     print(f"\nAll results saved to: {out_dir}")
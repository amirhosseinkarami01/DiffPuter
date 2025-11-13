#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
main2.py – DiffPuter with type-aware EDM loss
* Uses cat_bin_num
* Passes mask to loss
* Uses extended mask for binary bits
"""

import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import warnings
import time
from tqdm import tqdm
import json

from model import MLPDiffusion, Model
from dataset2 import load_dataset, get_eval, mean_std
from diffusion_utils import sample_step, impute_mask

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description='Missing Value Imputation')
parser.add_argument('--dataname', type=str, default='california')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--split_idx', type=int, default=0)
parser.add_argument('--max_iter', type=int, default=10)
parser.add_argument('--ratio', type=str, default='30')
parser.add_argument('--hid_dim', type=int, default=1024)
parser.add_argument('--mask', type=str, default='MCAR')
parser.add_argument('--num_trials', type=int, default=20)
parser.add_argument('--num_steps', type=int, default=50)

args = parser.parse_args()

# GPU
if args.gpu != -1 and torch.cuda.is_available():
    args.device = f'cuda:{args.gpu}'
else:
    args.device = 'cpu'

if __name__ == '__main__':
    dataname = args.dataname
    split_idx = args.split_idx
    device = args.device
    hid_dim = args.hid_dim
    mask_type = args.mask
    ratio = args.ratio
    num_trials = args.num_trials
    num_steps = args.num_steps

    if mask_type == 'MNAR':
        mask_type = 'MNAR_logistic_T2'

    # ------------------------------------------------------------------
    # 1. Load dataset + info
    # ------------------------------------------------------------------
    with open(f'datasets/Info/{dataname}.json') as f:
        info = json.load(f)

    (
        train_X, test_X,
        ori_train_mask, ori_test_mask,
        train_num, test_num,
        train_cat_idx, test_cat_idx,
        train_mask_ext, test_mask_ext,  # ← extended for binary bits
        cat_bin_num
    ) = load_dataset(dataname, split_idx, mask_type, ratio)

    train_X.

    # --------------------------------------------------------------
    # Compute number of classes for each categorical column (on TRAIN)
    # --------------------------------------------------------------
    import pandas as pd
    print(train_cat_idx)

    cat_classes = []
    train_df = pd.read_csv("/teamspace/studios/this_studio/V2/DiffPuter/datasets/neurology_ARIA/data.csv")  
    print(train_df.columns[:10])            # labels are 0 … max

    print(train_X[0,:])
    print("\n=== CATEGORICAL CARDINALITY DEBUG ===")
    for col_idx in info['cat_col_idx']:
        col_vals = train_X[:, col_idx]                     # raw label-encoded values
        K = int(col_vals.max()) + 1    

        col_name = train_df.columns[col_idx] # <-- column name from CSV
        if K > 10:
            print(f"col_idx={col_idx:3d} | K={K:4d} | name='{col_name}'  <<< HIGH CARDINALITY")
        else:
            print(f"col_idx={col_idx:3d} | K={K:4d} | name='{col_name}'")

        cat_classes.append(K)

    print(f"\ncat_classes → {cat_classes}  (total cat columns: {len(cat_classes)})")
    print(f"cat_classes → {cat_classes}  (total cat columns: {len(cat_classes)})")

    mean_X, std_X = mean_std(train_X, train_mask_ext)
    in_dim = train_X.shape[1]

    # ------------------------------------------------------------------
    # 2. Safe scaling
    # ------------------------------------------------------------------
    std_X = std_X + 1e-8
    X = (train_X - mean_X) / std_X / 2
    X_test = (test_X - mean_X) / std_X / 2

    X = torch.tensor(X, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    mask_train = torch.tensor(train_mask_ext, dtype=torch.bool)  # ← extended
    mask_test  = torch.tensor(test_mask_ext , dtype=torch.bool)

    MAEs = []
    RMSEs = []
    MAEs_out = []
    RMSEs_out = []
    start_time = time.time()

    # ------------------------------------------------------------------
    # 3. EM loop
    # ------------------------------------------------------------------
    for iteration in range(args.max_iter):
        # ------------------ M-STEP ------------------
        ckpt_dir = f'ckpt/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{num_trials}_{num_steps}'
        os.makedirs(f'{ckpt_dir}/{iteration}', exist_ok=True)
        print(f'iteration: {iteration} | {ckpt_dir}')

        if iteration == 0:
            X_miss = (1. - mask_train.float()) * X
            train_data = X_miss.numpy()
        else:
            print(f'Loading X_miss from {ckpt_dir}/iter_{iteration}.npy')
            X_miss = np.load(f'{ckpt_dir}/iter_{iteration}.npy') / 2
            train_data = X_miss

        batch_size = 128
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4)

        num_epochs = 10000 + 1
        denoise_fn = MLPDiffusion(in_dim, hid_dim).to(device)

        # ------------------ MODEL WITH cat_classes ------------------
        model = Model(
            denoise_fn=denoise_fn,
            hid_dim=in_dim,
            # info=info,
            # cat_classes=cat_classes  # ← REQUIRED
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=50)

        model.train()
        best_loss = float('inf')
        patience = 0

        pbar = tqdm(range(num_epochs), desc='Training')
        for epoch in pbar:
            batch_loss = 0.0
            len_input = 0
            for batch in train_loader:
                inputs = batch.float().to(device)
                # ------------------ MASK-AWARE LOSS ------------------
                miss_mask = mask_train[:inputs.shape[0]].to(device)  # (B, D) bool
                loss = model(inputs, mask=miss_mask)                 # ← pass mask
                if torch.isnan(loss):
                    print("NaN loss – skipping")
                    continue
                batch_loss += loss.item() * len(inputs)
                len_input += len(inputs)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            curr_loss = batch_loss / len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss = curr_loss
                patience = 0
                torch.save(model.state_dict(), f'{ckpt_dir}/{iteration}/model.pt')
            else:
                patience += 1
                if patience == 3000:
                    print('Early stopping')
                    break

            pbar.set_postfix(loss=curr_loss)
            if epoch % 1000 == 0:
                torch.save(model.state_dict(), f'{ckpt_dir}/{iteration}/model.pt')

        # ------------------ E-STEP: Imputation ------------------
        # In-sample
        rec_Xs = []
        for trial in tqdm(range(num_trials), desc='In-sample imputation'):
            X_miss = (1. - mask_train.float()) * X
            X_miss = X_miss.to(device)
            impute_X = X_miss

            denoise_fn = MLPDiffusion(in_dim, hid_dim).to(device)
            # model = Model(denoise_fn=denoise_fn, hid_dim=in_dim, info=info, cat_bin_num=cat_bin_num).to(device)
            model = Model(
                denoise_fn=denoise_fn,
                hid_dim=in_dim,
                # info=info,
                # cat_classes=cat_classes  # ← REQUIRED
            ).to(device)
            model.load_state_dict(torch.load(f'{ckpt_dir}/{iteration}/model.pt'))

            net = model.denoise_fn_D
            num_samples, dim = X.shape[0], X.shape[1]
            rec_X = impute_mask(net, impute_X, mask_train, num_samples, dim, num_steps, device)
            mask_int = mask_train.to(torch.float).to(device)
            rec_X = rec_X * mask_int + impute_X * (1 - mask_int)
            rec_Xs.append(rec_X)

        rec_X = torch.stack(rec_Xs, dim=0).mean(0)
        rec_X = rec_X.cpu().numpy() * 2
        X_true = X.cpu().numpy() * 2
        np.save(f'{ckpt_dir}/iter_{iteration+1}.npy', rec_X)

        pred_X = rec_X.copy()
        len_num = train_num.shape[1]
        pred_X[:, len_num:] = pred_X[:, len_num:] * std_X[len_num:] + mean_X[len_num:]

        mae, rmse = get_eval(dataname, pred_X, X_true, train_cat_idx, train_num.shape[1], cat_bin_num, ori_train_mask)
        MAEs.append(mae)
        RMSEs.append(rmse)
        print('in-sample', mae, rmse)

        # Out-of-sample
        rec_Xs = []
        for trial in tqdm(range(num_trials), desc='Out-of-sample imputation'):
            X_miss = (1. - mask_test.float()) * X_test
            X_miss = X_miss.to(device)
            impute_X = X_miss

            denoise_fn = MLPDiffusion(in_dim, hid_dim).to(device)
            model = Model(
                denoise_fn=denoise_fn, hid_dim=in_dim, 
                # info=info, cat_bin_num=cat_bin_num
                ).to(device)
            model.load_state_dict(torch.load(f'{ckpt_dir}/{iteration}/model.pt'))

            net = model.denoise_fn_D
            num_samples, dim = X_test.shape[0], X_test.shape[1]
            rec_X = impute_mask(net, impute_X, mask_test, num_samples, dim, num_steps, device)
            mask_int = mask_test.to(torch.float).to(device)
            rec_X = rec_X * mask_int + impute_X * (1 - mask_int)
            rec_Xs.append(rec_X)

        rec_X = torch.stack(rec_Xs, dim=0).mean(0)
        rec_X = rec_X.cpu().numpy() * 2
        X_true = X_test.cpu().numpy() * 2

        pred_X = rec_X.copy()
        pred_X[:, len_num:] = pred_X[:, len_num:] * std_X[len_num:] + mean_X[len_num:]

        mae_out, rmse_out = get_eval(dataname, pred_X, X_true, test_cat_idx, test_num.shape[1], cat_bin_num, ori_test_mask, oos=True)
        MAEs_out.append(mae_out)
        RMSEs_out.append(rmse_out)

        result_save_path = f'results/{dataname}/rate{ratio}/{mask_type}/{split_idx}/{num_trials}_{num_steps}'
        os.makedirs(result_save_path, exist_ok=True)
        with open(f'{result_save_path}/result.txt', 'a+') as f:
            f.write(f'iteration {iteration}, MAE: in-sample: {mae}, out-of-sample: {mae_out}\n')
            f.write(f'iteration {iteration}: RMSE: in-sample: {rmse}, out-of-sample: {rmse_out}\n')
        print('out-of-sample', mae_out, rmse_out)
        print(f'saving results to {result_save_path}')

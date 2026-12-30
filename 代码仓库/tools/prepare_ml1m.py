# -*- coding: utf-8 -*-
"""把 MovieLens-1M 原始评分转成 ReChorus Top-K 任务的 train/dev/test.csv。
流程与 ReChorus 自带的 data/MovieLens_1M/MovieLens-1M.ipynb（Top-K 部分）一致：
评分>=4 视为正反馈；用户、物品做 5-core 过滤；按全局时间 80%/10%/10% 划分；
去掉训练集中没出现过的用户和物品；dev/test 每条正样本配 99 个负样本。
唯一差别：日期统一按 UTC 计算，避免不同电脑时区不同导致划分不同。

用法: python prepare_ml1m.py <ml-1m 文件夹> <输出文件夹>
"""
import os
import sys
import numpy as np
import pandas as pd

NEG_ITEMS = 99


def five_core(df):
    while True:
        n = len(df)
        pos = df[df.rating >= 4]
        uc, ic = pos.user_id.value_counts(), pos.item_id.value_counts()
        df = df[df.user_id.isin(uc[uc >= 5].index) & df.item_id.isin(ic[ic >= 5].index)]
        if len(df) == n:
            return df


def negatives(df, all_items, clicked, seed):
    rng = np.random.RandomState(seed)
    return [rng.choice(np.setdiff1d(all_items, clicked[u]), NEG_ITEMS, replace=False).tolist()
            for u in df.user_id]


def main(src, out):
    df = pd.read_csv(os.path.join(src, 'ratings.dat'), sep='::', engine='python',
                     names=['user_id', 'item_id', 'rating', 'time'])
    df = five_core(df)
    day = df.time // 86400
    df = df.assign(day=day - day.min())
    df = df[df.rating >= 4].sort_values(['time', 'user_id'], kind='mergesort')
    t1, t2 = int(df.day.max() * 0.8), int(df.day.max() * 0.9)
    train = df[df.day <= t1]
    seen = lambda d: d[d.user_id.isin(train.user_id) & d.item_id.isin(train.item_id)]
    parts = {'train': train, 'dev': seen(df[(df.day > t1) & (df.day <= t2)]), 'test': seen(df[df.day > t2])}

    all_df = pd.concat(parts.values())
    umap = {u: i + 1 for i, u in enumerate(sorted(all_df.user_id.unique()))}
    imap = {v: i + 1 for i, v in enumerate(sorted(all_df.item_id.unique()))}
    parts = {k: d.assign(user_id=d.user_id.map(umap), item_id=d.item_id.map(imap)) for k, d in parts.items()}
    all_df = pd.concat(parts.values())
    clicked = all_df.groupby('user_id').item_id.apply(np.array).to_dict()
    all_items = np.sort(all_df.item_id.unique())

    os.makedirs(out, exist_ok=True)
    for seed, k in enumerate(['train', 'dev', 'test']):
        d = parts[k][['user_id', 'item_id', 'time']].copy()
        if k != 'train':
            d['neg_items'] = negatives(d, all_items, clicked, seed)
        d.to_csv(os.path.join(out, k + '.csv'), sep='\t', index=False)
        print(f'{k}: {len(d)} 条, {d.user_id.nunique()} 用户, {d.item_id.nunique()} 物品')
    print(f'合计: {len(all_df)} 条, {len(umap)} 用户, {len(imap)} 物品')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

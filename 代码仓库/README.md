# 在 ReChorus 中复现 TSAPE

机器学习理论课期末大作业（小组编号 51）。

复现论文：Qi R, Zhang Y, Song C, Ge T. *Temporal-Series-Aware Adaptive Positional Encoding for Transformer-based Sequential Recommendation*. WWW 2026. [论文](https://dl.acm.org/doi/10.1145/3774904.3792333) · [作者代码（RecBole 版）](https://github.com/rongbo-qi/TSAPE_Rec)

TSAPE 将相邻行为的时间间隔当作一个序列，编码成位置表示，加到 SASRec 的输入上。本仓库基于 [ReChorus](https://github.com/THUwangcy/ReChorus)（提交 c164ec4）实现该方法，并与 GRU4Rec、SASRec、TiSASRec 比较。

## 相对 ReChorus 的改动

| 文件 | 内容 |
|---|---|
| `src/models/sequential/TSAPE.py` | 新增。TSAPE 模型及各项消融开关 |
| `src/main.py` | 增加一行 `torch.set_flush_denormal(True)`，避免 CPU 上训练越来越慢 |
| `tools/prepare_ml1m.py` | 新增。处理 MovieLens-1M |
| `run_timed.py`、`jobs_all.txt` | 新增。批量训练脚本和任务清单，中断后可继续 |
| `summary.py`、`aggregate.py` | 新增。汇总日志；合并随机种子 |
| `analyze.py`、`figs.py`、`timing.py` | 新增。重抽样区间、打乱间隔检验；画图；测训练速度 |

其余 `src/` 代码来自 ReChorus（MIT 许可，见 `LICENSE`）。

## 环境

Python 3.13、PyTorch 2.16、numpy、pandas、scipy、scikit-learn、tqdm、PyYAML；画图另需 matplotlib 和一种中文字体。`requirements.txt` 是 ReChorus 原有的版本要求。实验在 CPU 上完成，不需要显卡。

## 准备数据

- **Grocery**：从 ReChorus 仓库复制 `data/Grocery_and_Gourmet_Food/` 到本仓库的 `data/` 下。
- **MovieLens-1M**：从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载并解压，然后运行：

```bash
python tools/prepare_ml1m.py <ml-1m 文件夹> data/ML_1MTOPK
```

MovieLens 的使用条款不允许转发数据，因此仓库中不包含数据文件。

## 运行

```bash
cd src
# 论文设计
python main.py --model_name TSAPE --num_heads 1 --use_proj 0 --max_time 300 --lr 1e-3 --l2 1e-6 --early_stop 5 --num_workers 0 --path ../data/ --dataset ML_1MTOPK
# 改进版：对数缩放 + Xavier 初始化
python main.py --model_name TSAPE --num_heads 1 --use_proj 0 --max_time 300 --time_scale log --encoder_init xavier --lr 1e-3 --l2 1e-6 --early_stop 5 --num_workers 0 --path ../data/ --dataset ML_1MTOPK
# 精简版（推荐）：在改进版基础上去掉卷积和 SE
python main.py --model_name TSAPE --num_heads 1 --use_proj 0 --use_cnn 0 --use_se 0 --max_time 300 --time_scale log --encoder_init xavier --lr 1e-3 --l2 1e-6 --early_stop 5 --num_workers 0 --path ../data/ --dataset ML_1MTOPK
# 对比算法
python main.py --model_name SASRec --num_heads 1 --lr 1e-3 --l2 1e-6 --early_stop 5 --num_workers 0 --path ../data/ --dataset ML_1MTOPK
```

Grocery 使用 `--lr 1e-4`（GRU4Rec 为 `1e-3`），不需要 `--max_time` 和 `--early_stop`。

| 参数 | 含义 |
|---|---|
| `--max_time` | 时间间隔上限（秒），默认 1e8 |
| `--time_scale` | `linear`（论文）或 `log`（改进） |
| `--encoder_init` | `official`（作者代码）或 `xavier`（改进） |
| `--use_request_time` | 1：最后一个间隔使用当前请求时间（论文）；0：只用历史时间 |
| `--use_interval`、`--use_pos`、`--use_cnn`、`--use_se` | 设为 0 时去掉时间编码器、原始位置编码、卷积、SE。`--use_cnn 0 --use_se 0` 即精简版；`--use_pos 2` 为自适应融合 |
| `--use_proj` | 作者代码中论文未提到的输出线性层，本文实验均设为 0 |

运行全部补充实验并汇总（在仓库根目录）：

```bash
python run_timed.py jobs_all.txt 600 2   # 时限（分钟）、并行数
python summary.py && python aggregate.py
python analyze.py ML_1MTOPK && python analyze.py Grocery_and_Gourmet_Food
python figs.py
```

`jobs_all.txt` 不含最早一批种子 0 的实验，这部分用上面的 `main.py` 命令运行即可。

## 结果

测试集结果，3 个随机种子的均值（NDCG@10 附标准差）：

| 数据集 | 算法 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|
| Grocery | GRU4Rec | 0.3430 | 0.2429 | 0.4474 | 0.2766 ± 0.0002 |
| Grocery | SASRec | 0.3917 | 0.2952 | 0.4808 | 0.3240 ± 0.0011 |
| Grocery | TiSASRec | 0.3937 | 0.2939 | 0.4835 | 0.3230 ± 0.0011 |
| Grocery | TSAPE（论文设计） | 0.3882 | 0.2937 | 0.4774 | 0.3225 ± 0.0010 |
| Grocery | TSAPE（改进版） | 0.3926 | 0.2971 | 0.4801 | 0.3253 ± 0.0021 |
| Grocery | TSAPE（精简版） | 0.3926 | 0.2979 | 0.4809 | 0.3265 ± 0.0003 |
| MovieLens-1M | GRU4Rec | 0.5172 | 0.3764 | 0.6631 | 0.4237 ± 0.0047 |
| MovieLens-1M | SASRec | 0.5223 | 0.3818 | 0.6685 | 0.4293 ± 0.0032 |
| MovieLens-1M | TiSASRec | 0.5266 | 0.3851 | 0.6741 | 0.4329 ± 0.0026 |
| MovieLens-1M | TSAPE（论文设计） | 0.5289 | 0.3896 | 0.6818 | 0.4390 ± 0.0072 |
| MovieLens-1M | TSAPE（改进版） | 0.5431 | 0.4032 | 0.6846 | 0.4490 ± 0.0064 |
| MovieLens-1M | TSAPE（精简版） | 0.5469 | 0.4073 | 0.6871 | 0.4527 ± 0.0009 |

- MovieLens-1M：改进版比 SASRec 高 0.0197（95% 区间 [0.0130, 0.0267]）；不使用当前请求时间时，优势缩小到 0.0090 [0.0040, 0.0139]。
- Grocery：改进版与 SASRec 没有显著差异（+0.0013，[-0.0010, 0.0034]）。

改进版的消融实验（MovieLens-1M）：

| 版本 | 验证 NDCG@5 | 测试 NDCG@10 | 与完整版的差值 [95% 区间] |
|---|---|---|---|
| 改进版（完整） | 0.3903 | 0.4490 ± 0.0064 | — |
| 去掉原始位置编码（α=0） | 0.3853 | 0.4452 ± 0.0052 | -0.0038 [-0.0088, 0.0017] |
| 去掉卷积 | 0.3932 | 0.4485 ± 0.0044 | -0.0005 [-0.0063, 0.0047] |
| 去掉 SE | 0.3914 | 0.4527 ± 0.0020 | +0.0038 [-0.0016, 0.0090] |
| 去掉卷积和 SE | 0.3929 | 0.4527 ± 0.0009 | +0.0038 [-0.0014, 0.0084] |
| 去掉整个时间编码器 | 0.3743 | 0.4263 ± 0.0038 | -0.0227 [-0.0295, -0.0157] |

去掉整个时间编码器后结果明显下降；卷积和 SE 在本实验设置下没有观察到作用。

精简版与自适应融合：

| 数据集 | 版本 | 测试 NDCG@10 | 与改进版的差值 [95% 区间] |
|---|---|---|---|
| Grocery | 改进版 | 0.3253 ± 0.0021 | — |
| Grocery | 精简版 | 0.3265 ± 0.0003 | +0.0012 [-0.0009, 0.0033] |
| Grocery | 精简版 + 自适应融合 | 0.3256 ± 0.0015 | +0.0004 [-0.0017, 0.0025] |
| MovieLens-1M | 改进版 | 0.4490 ± 0.0064 | — |
| MovieLens-1M | 精简版 | 0.4527 ± 0.0009 | +0.0038 [-0.0014, 0.0084] |
| MovieLens-1M | 精简版 + 自适应融合 | 0.4484 ± 0.0062 | -0.0005 [-0.0056, 0.0043] |

精简版在两个数据集上精度都没有下降，同一环境下训练时间减少约 20%。自适应融合没有带来提升。

说明：Grocery 上自适应融合种子 1 的模型文件曾被覆盖，表中采用同种子重新训练的结果（0.3274，首次为 0.3284）。

`results/每次训练成绩.csv` 每行是一次训练；`results/全部有效结果.csv` 是全部运行（含学习率搜索和单独改动的实验）的原始指标；`results/analysis_*.json` 是重抽样区间和打乱间隔检验的结果。

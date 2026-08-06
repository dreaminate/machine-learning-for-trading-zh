# 公司特征（Chen-Pelger-Zhu 2020）

匿名化面板，包含约 120 万条“股票-月份”观测、46 个公司特征和前瞻收益，覆盖
1967-2016 年。数据来自 Chen、Pelger 与 Zhu（2020）论文 *Deep Learning in Asset
Pricing* 的复现档案。它适合需要标准、可复现 benchmark 的机器学习资产定价实验，
但匿名标的不能用于公司层面的经济解释。

## 数据集

- **来源**：GitHub 复现仓库（https://github.com/jasonzy121/Deep_Learning_Asset_Pricing），论文数据通过 Google Drive 发布。
- **覆盖区间**：1967 年 1 月至 2016 年 12 月，月度观测，约 120 万行。
- **特征**：46 个公司特征，包括会计比率、价格指标和多种动量定义；另含 178 个宏观指标与前瞻收益。
- **磁盘占用**：原始 CSV 约 1.1 GB，转换后的 parquet 约 500 MB。
- **访问方式**：公开，无需 API key。
- **标准字段**：`symbol`（匿名整数 id）、`timestamp`（月度 Date）、46 个公司特征列、`return` 与 `split`。

## 预定义数据划分

数据集自带与原论文一致、可重复的 train/valid/test 划分：

| 数据划分 | 区间 | 占比 |
| --- | --- | --- |
| 训练集（train） | 1967-1989 | 约 70% |
| 验证集（valid） | 1990-1999 | 约 15% |
| 测试集（test） | 2000-2016 | 约 15% |

## 下载

这是全书最大的免费数据集。脚本从作者的 Google Drive 目录下载约 1.5 GB 文件，其中
`RetChar.csv` 约 1.1 GB，随后将 CSV 转换为 parquet。实际耗时取决于带宽和磁盘速度；
脚本会逐文件打印进度。默认命令同时完成下载与转换，无需另行传入 `--convert`。

```bash
# 下载约 1.5 GB 文件夹并一次性转换为 parquet
uv run python data/equities/firm_characteristics/download.py

# 只检查磁盘已有内容，不重新拉取
uv run python data/equities/firm_characteristics/download.py --check

# 即使文件已存在也强制重新下载
uv run python data/equities/firm_characteristics/download.py --force

# 只重新运行 CSV -> parquet 转换（文件已下载）
uv run python data/equities/firm_characteristics/download.py --convert
```

它也会作为 `data/download_all.py` 的一部分自动获取。如果你想跳过它（例如网络计量收费或磁盘受限），传入 `--skip-firm-characteristics`。

`$ML4T_DATA_PATH/equities/firm_characteristics/` 下的输出布局：

```
firm_characteristics_all.parquet      # 完整面板
firm_characteristics_train.parquet    # 1967-1989
firm_characteristics_test.parquet     # 2000-2016
dl_asset_pricing/                     # 原始 CSV 与 NPZ 暂存目录
    RetChar.csv
    Macro.csv
    char/Char_{train,valid,test}.npz
    macro/macro_{train,valid,test}.npz
    RF/RF_{train,valid,test}_normalized_task_1.npz
```

保留暂存目录，是为了让需要 Chen-Pelger-Zhu 原始预划分 NPZ 数组的实验可以直接读取。

## 加载

```python
from data import load_firm_characteristics

df = load_firm_characteristics()                        # 完整面板
df = load_firm_characteristics(split="train")
df = load_firm_characteristics(split="test", include_macro=True)
```

如果标准 parquet 缺失，loader 会抛出 `DataNotFoundError`，并给出下载命令。

## 使用方

- 第 10-16 章：线性与非线性资产定价模型的标准 benchmark；
- `case_studies/us_firm_characteristics/`：Chen-Pelger-Zhu 复现流程，包括 CV、GBM、潜在因子与深度模型。

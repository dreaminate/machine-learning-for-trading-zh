<a id="firm-characteristics-chen-pelger-zhu-2020"></a>

# 公司特征（Chen-Pelger-Zhu 2020）

匿名面板数据，包含约 120 万条股票—月份观测、46 个公司特征及未来收益，覆盖 1967-2016 年。
数据来自 Chen、Pelger 和 Zhu（2020）的 *Deep Learning in Asset Pricing* 复现资料。
本书多处机器学习资产定价示例使用这一数据集；这些示例更重视标准、可复现的基准，
而非具体股票层面的解释。

<a id="dataset"></a>

## 数据集

- **来源**：GitHub 复现仓库
  （https://github.com/jasonzy121/Deep_Learning_Asset_Pricing），该仓库通过 Google Drive 提供已发表的数据集
- **覆盖区间**：1967-01 至 2016-12，月度观测，约 120 万行
- **特征**：46 个公司特征（会计比率、基于价格的指标、动量变体）、178 个宏观指标及未来收益
- **磁盘占用**：原始 CSV 约 1.1 GB；转换后的 parquet 约 500 MB
- **访问方式**：公开，无需 API 密钥
- **规范数据结构**：`symbol`（匿名整数标识）、`timestamp`（月度 Date）、46 个特征列、`ret`、`split`
- **身份标识的适用范围**：作者发布的每个张量内，`symbol` 保持一致。由于复现资料没有提供跨数据划分的映射，
  不同张量使用独立的数字命名空间，防止意外关联。

<a id="pre-defined-splits"></a>

## 预定义数据划分

数据集提供确定的 train/valid/test 划分，与作者发布的张量一致：

| 划分  | 时期      |
| ----- | --------- |
| train | 1967-1986 |
| valid | 1987-1991 |
| test  | 1992-2016 |

<a id="download"></a>

## 下载

这是本书最大的免费数据集：从作者的 Google Drive 文件夹下载约 1.5 GB 数据
（仅 RetChar.csv 就约 1.1 GB），随后将张量转换为 Parquet。张量转换会恢复扁平化 CSV
未保留的、持续一致的匿名公司标识。耗时取决于网络带宽和磁盘速度；运行时会打印各文件的进度。
一个命令即可完成下载和转换，无需单独执行 `--convert`。

```bash
# 下载约 1.5 GB 文件夹并一次性转换为 parquet
uv run python data/equities/firm_characteristics/download.py

# 只检查磁盘已有内容，不重新拉取
uv run python data/equities/firm_characteristics/download.py --check

# 即使文件已存在也强制重新下载
uv run python data/equities/firm_characteristics/download.py --force

# 仅重新执行张量到 Parquet 的转换（文件已下载）
uv run python data/equities/firm_characteristics/download.py --convert
```

它也会作为 `data/download_all.py` 的一部分自动获取。如果你想跳过它（例如网络计量收费或磁盘受限），传入 `--skip-firm-characteristics`。

`$ML4T_DATA_PATH/equities/firm_characteristics/` 下的输出布局：

```
firm_characteristics_all.parquet      # 完整面板
firm_characteristics_train.parquet    # 1967-1986
firm_characteristics_valid.parquet    # 1987-1991
firm_characteristics_test.parquet     # 1992-2016
dl_asset_pricing/                     # 原始 CSV 与 NPZ 暂存目录
    RetChar.csv
    Macro.csv
    char/Char_{train,valid,test}.npz
    macro/macro_{train,valid,test}.npz
    RF/RF_{train,valid,test}_normalized_task_1.npz
```

保留暂存目录，是为了让需要 Chen-Pelger-Zhu 原始预划分 NPZ 数组的实验可以直接读取。

<a id="loading"></a>

## 加载

```python
from data import load_firm_characteristics

df = load_firm_characteristics()                        # 完整面板
df = load_firm_characteristics(split="train")
df = load_firm_characteristics(split="test", include_macro=True)
```

如果标准 parquet 缺失，加载函数会抛出 `DataNotFoundError`，并给出下载命令。

<a id="consumers"></a>

## 使用方

- 第 10-16 章：线性与非线性资产定价模型的标准基准。
- `case_studies/us_firm_characteristics/`：Chen-Pelger-Zhu 复现流程
  （交叉验证、GBM、潜在因子、深度模型）。

<a id="databento-mbo-download-manual"></a>

# Databento MBO 手动下载

第 3 章使用 **NVDA** 一个交易周的 **Market-By-Order（MBO）** 逐笔数据，
来源为 NASDAQ TotalView-ITCH 数据流，即 Databento 数据集 `XNAS.ITCH`。

推荐获取方式是从 [Databento Download Center](https://databento.com/portal/downloads) 做 **一次性手动下载**，而不是使用 API 脚本。它更简单，成本最多几美元，而且文件会在 Download Center 中保留 30 天，方便需要时重新下载。

如果你更偏好 API 驱动工作流，也可以使用 [`mbo_download.py`](mbo_download.py)。文档末尾有说明。

---

<a id="what-you-need"></a>

## 你需要什么

- 一个 Databento 账号。新账号有 **125 美元免费额度**，足以覆盖该切片；预期成本**低于 10 美元**。
- 在 `$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/` 下约 **1 GB** 磁盘空间。

<a id="dataset-selection"></a>

## 数据集选择

| 配置项 | 取值 |
| --- | --- |
| 数据集 | `XNAS.ITCH` |
| Schema（数据格式） | `mbo`（Market by Order） |
| 标的 | `NVDA` |
| 标的编码方式 / `stype` | `raw_symbol` |
| 起始日期 | `2024-11-04` |
| 结束日期 | `2024-11-15`（包含当日） |
| 输出格式 | **Parquet**（`dbn.parquet`） |
| 压缩方式 | 不额外指定，使用默认值 |

这会生成 10 个文件，每个交易日一个（11 月 4-8 日与 11 月 11-15 日）。

<a id="steps"></a>

## 步骤

1. 登录 Databento，打开 **[Download Center](https://databento.com/portal/downloads)**。
2. 点击 **Get data**（或 **New job**），选择：
   - 数据集：`XNAS.ITCH`
   - Schema：`mbo`
   - 标的：`NVDA`，stype 选择 `raw_symbol`
   - 日期范围：`2024-11-04` 至 `2024-11-15`
   - 输出格式：**Parquet**
3. 提交前检查成本估算，应**低于 10 美元**。
4. 提交任务。处理完成后，文件会出现在 Download Center 中，通常需要几分钟。
5. 下载 10 个 `xnas-itch-YYYYMMDD.mbo.dbn.parquet` 文件。

<a id="where-to-put-the-files"></a>

## 文件放哪里

把下载文件直接放入：

```text
$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/
```

最终布局应如下：

```text
$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/
├── xnas-itch-20241104.mbo.dbn.parquet
├── xnas-itch-20241105.mbo.dbn.parquet
├── xnas-itch-20241106.mbo.dbn.parquet
├── xnas-itch-20241107.mbo.dbn.parquet
├── xnas-itch-20241108.mbo.dbn.parquet
├── xnas-itch-20241111.mbo.dbn.parquet
├── xnas-itch-20241112.mbo.dbn.parquet
├── xnas-itch-20241113.mbo.dbn.parquet
├── xnas-itch-20241114.mbo.dbn.parquet
└── xnas-itch-20241115.mbo.dbn.parquet
```

不需要重命名或后处理。加载函数使用 `*.parquet` 匹配文件，因此可直接保留 Databento 原始文件名。

<a id="verify"></a>

## 验证

从仓库根目录执行：

```bash
uv run python -c "
from data import load_mbo_data
files = load_mbo_data(symbols=['NVDA'], list_files=True)
print(f'{len(files)} file(s) found')
for f in files:
    print(' ', f.name)
"
```

应看到 10 个文件。可用下面的命令检查首个文件：

```bash
uv run python -c "
import polars as pl
from data import load_mbo_data
files = load_mbo_data(symbols=['NVDA'], list_files=True)
df = pl.read_parquet(files[0])
print(df.shape, list(df.columns))
"
```

预期字段包括 `ts_event`、`action`、`side`、`price`、`size`、`order_id`、`flags`、
`sequence`；单个交易日通常有 800-1,000 万行。

如果 Download Center 的 30 天保留期已过，重新提交相同任务即可，成本不变。

<a id="why-not-an-api-script-by-default"></a>

## 为什么默认不使用 API 脚本？

- 这是一次性切片，仅含 10 个交易日和 1 个标的。使用 Download Center 比配置 API 密钥并运行脚本更快。
- 文件会保留 30 天，部分失败时容易恢复，不需要重新计费。
- 环境中不需要 `DATABENTO_API_KEY`。

<a id="api-alternative"></a>

## API 替代方案

如果你已有 Databento API 密钥，并偏好自动化，[`mbo_download.py`](mbo_download.py) 脚本会以程序方式执行同一下载：

```bash
# 务必先估算成本
uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

# 按默认配置下载 NVDA 2024 年 11 月数据
uv run python data/equities/market/microstructure/mbo_download.py
```

脚本写入同一目标目录，生成加载函数可接受的文件。需要在 `.env` 中设置 `DATABENTO_API_KEY`。

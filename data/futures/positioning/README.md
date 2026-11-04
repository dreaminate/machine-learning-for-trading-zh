<a id="futures-positioning-cftc-commitment-of-traders"></a>

# 期货持仓：CFTC Commitment of Traders

CME、ICE 和 CBOT 期货的周度持仓快照，截面取自周二，于美国东部时间周五 15:30
发布，并按交易者类别拆分。数据免费且属于公有领域。第 4 章 NB10 用于构造市场情绪与
持仓特征，第 8、16 章将其作为期货策略输入。

<a id="dataset"></a>

## 数据集

| 报告类型 | 交易者类别 | 适用品种 |
| --- | --- | --- |
| TFF（Traders in Financial Futures） | 交易商、资产管理机构、杠杆资金 | 金融期货（ES、NQ、6E、ZN 等） |
| 分类持仓报告（Disaggregated） | 商业交易者、管理资金、掉期交易商 | 商品期货（CL、GC、ZC 等） |

品种映射和报告类型分派逻辑位于 `ml4t.data.cot` 库的
`ml4t.data.cot.PRODUCT_MAPPINGS`。本目录的下载脚本封装该库，并将每个品种的 parquet
写入本地数据目录。

<a id="download"></a>

## 下载

```bash
# 默认：PRODUCT_MAPPINGS 中的全部品种，2020 年至今
uv run python data/futures/positioning/cot_download.py

# 指定品种子集并扩大历史区间
uv run python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC --start-year 2010

# 覆盖输出根目录
uv run python data/futures/positioning/cot_download.py --data-path /tmp/ml4t-data
```

<a id="directory-layout"></a>

## 目录布局

```
$ML4T_DATA_PATH/futures/positioning/cot/
└── {PRODUCT}.parquet    # 每个品种代码对应一个 parquet，例如 ES.parquet
```

<a id="schema"></a>

## 数据结构（Schema）

具体字段随报告类型而变，但始终包含：

| 字段 | 说明 |
| --- | --- |
| `product` | 交易所品种代码，例如 ES、CL、GC |
| `report_type` | 生成该行数据的 CFTC 报告类型 |
| `report_date` | 周二快照日期 |
| `open_interest` | 总持仓量 |

按报告类型提供不同交易者类别的 long/short/net 字段：

- **金融期货（TFF）**：`dealer_long/short/net`、`asset_mgr_long/short/net`、`lev_money_long/short/net`；
- **商品期货（disaggregated）**：`commercial_long/short/net`、`managed_money_long/short/net`、`swap_long/short/net`。

<a id="loading"></a>

## 加载

```python
from data import load_cot, list_cot_products

# 本地可用的全部数据
df = load_cot()

# 子集 + 日期过滤
df = load_cot(products=["ES", "NQ"], start_date="2020-01-01", end_date="2024-12-31")

# 枚举已下载的品种
list_cot_products()  # -> ['CL', 'ES', 'GC', 'NQ', ...]
```

`load_cot()` 使用 `diagonal_relaxed` 方式拼接，因此金融期货与商品期货即使字段不同，
也能合并到同一个 DataFrame。

<a id="release-lag"></a>

## 发布滞后

CFTC 在美国东部时间周五 15:30 发布报告，而持仓截面对应同一周的**周二**，存在 3 天
发布滞后。对日频 K 线回测，标准的保守处理是从周二起增加 6 个日历日的可用性滞后。

<a id="consumers"></a>

## 使用方

- **第 4 章 NB 10**：持仓分析、z-score 与反向交易信号；
- **第 8 章**：`futures_features.py` 中的持仓特征族；
- **第 16 章**：使用 CoT 信号的期货策略。

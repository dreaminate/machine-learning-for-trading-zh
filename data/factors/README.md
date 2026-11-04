<a id="factor-data-fama-french-aqr"></a>

# 因子数据（Fama-French, AQR）

学术因子收益序列，用于第 16-20 章回测报告的因子归因，也作为第 10-14 章因子模型
的解释变量。两个数据源均免费，且都提供日频和月频数据。

<a id="fama-french-ken-french-data-library"></a>

## Fama-French（Ken French Data Library）

- **来源**：Ken French Data Library（https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html）。
- **覆盖区间**：日频与月频均从 1926 年 7 月至今。
- **因子**：FF3（Mkt-RF、SMB、HML、RF）、FF5（增加 RMW、CMA）、Momentum（MOM），以及发达市场 FF3、按规模与 B/M 排序的 25 个组合、按行业收益排序的 5 个组合。
- **磁盘占用**：总计约 1 MB。
- **运行时间**：通常少于 1 分钟，数据来自 Dartmouth 的小型 CSV 文件。
- **API 密钥**：不需要。
- **许可与署名**：因子序列按 Ken French 条款分发（https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html），注明来源后可免费用于学术和个人研究。发布时应引用 Fama 与 French（1993，2015）。

<a id="aqr-aqr-data-sets"></a>

## AQR（AQR Data Sets）

- **来源**：AQR Data Sets（https://www.aqr.com/Insights/Datasets）。
- **覆盖区间**：因序列而异；QMJ 从 1957 年开始，BAB 从 1931 年开始，HML-Devil 从 1926 年开始，VME 从 1972 年开始，century premia 可追溯到 19 世纪。
- **因子**：QMJ（Quality Minus Junk）、BAB（Betting Against Beta）、HML-Devil（价值因子的 devil 变体）、VME（Value/Momentum Everywhere）、century premia、credit premium、ESG frontier、TSMOM、6 个 QMJ 组合和 25 个 VME 组合。
- **磁盘占用**：约 12 MB。
- **运行时间**：约 1-2 分钟，用于下载 Excel 工作簿。
- **API 密钥**：不需要。
- **许可与署名**：AQR 允许用于个人研究，但须引用介绍该因子的 AQR Capital Management 白皮书。参见 https://www.aqr.com/Insights/Datasets，具体条款列在各数据集页面。

<a id="download"></a>

## 下载

```bash
# Fama-French 核心数据（ff3、ff5、mom，日频与月频）
uv run python data/factors/ff_download.py

# Fama-French Library 中的 70 多个数据集
uv run python data/factors/ff_download.py --all

# 单个 Fama-French 数据集
uv run python data/factors/ff_download.py --dataset ff5

# AQR 四组主要因子
uv run python data/factors/aqr_download.py
```

`$ML4T_DATA_PATH/factors/` 下的输出布局：

```
fama-french/
├── ff3_daily.parquet
├── ff3_monthly.parquet
├── ff5_daily.parquet
├── ff5_monthly.parquet
├── mom_daily.parquet
├── mom_monthly.parquet
├── ff3_developed_monthly.parquet
├── ind_5_monthly.parquet
├── port_size_monthly.parquet
└── bp_me_monthly.parquet
aqr/
├── qmj_factors.parquet          qmj_factors_daily.parquet      qmj_6_portfolios.parquet
├── bab_factors.parquet          bab_factors_daily.parquet
├── hml_devil.parquet            hml_devil_daily.parquet
├── vme_factors.parquet          vme_portfolios.parquet
├── century_premia.parquet       credit_premium.parquet
├── esg_frontier.parquet         tsmom.parquet
├── metadata.json
└── source/                      # 原始 Excel / CSV 压缩包
```

<a id="loading"></a>

## 加载

```python
from data import load_ff_factors, load_aqr_factors

# Fama-French
ff5 = load_ff_factors(dataset="ff5", frequency="daily")
ff3 = load_ff_factors(dataset="ff3", frequency="monthly")
mom = load_ff_factors(dataset="mom", frequency="monthly")
ff = load_ff_factors(
    dataset="ff5", frequency="daily",
    start_date="2010-01-01", end_date="2023-12-31",
)

# AQR
qmj = load_aqr_factors(dataset="qmj")
bab = load_aqr_factors(dataset="bab")
vme = load_aqr_factors(dataset="vme")
hml = load_aqr_factors(dataset="hml_devil")
```

数据结构：两个加载函数都返回标准 `timestamp` 字段和各因子的浮点数列；FF 文件包含
无风险利率 `RF`，AQR 文件包含按地区拆分的列。

<a id="consumers"></a>

## 使用方

### Fama-French

- **第 16 章**：`09_performance_reporting.py` 中的因子归因页面。
- **全部 9 个案例研究**：`*_strategy_analysis.py` 使用 FF5 生成因子归因报告，相关实现位于 `case_studies/utils/factor_attribution.py`。

### AQR

- **第 10 章**：因子族综述，重点参考 AQR QMJ 与 BAB。
- **第 14 章**：潜在因子模型使用 AQR 因子收益作为比较基准。

# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="vectorbt-pro-and-oss-on-current-case-study-strategies"></a>
#
# # 当前案例研究策略在 VectorBT Pro 和 OSS 上的表现
#
# 本 notebook 报告当前真实策略审计中的 VectorBT Pro 和 VectorBT OSS 记录。对于所固定的 VectorBT 版本支持相应资产和会计合约的情况，必需的比较使用 ETF、CME 期货、美元报价外汇和美国股票面板的目标序列。
#
# **学习目标**
#
# - 在受支持的真实数据任务上，将 VectorBT Pro 和 OSS 与 ML4T 进行比较。
# - 区分成交精度和账户价值使用的货币单位。
# - 理解为何 VectorBT OSS 不用于 CME 期货合约。
# - 解读仅针对引擎的运行时间证据，不将其视为普遍排名。
#
# **书中对应内容**：第16章第16.3节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""当前 VectorBT 一致性证据。"""

import json

import polars as pl
from IPython.display import display

from utils.paths import get_chapter_dir

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
ROUND_SECONDS = 3

# %%
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
FRAMEWORKS = ["vectorbt_pro", "vectorbt_oss"]
FRAMEWORK_NAMES = {
    key: f"{audit['frameworks'][key]['display_name']} {audit['frameworks'][key]['version']}"
    for key in FRAMEWORKS
}
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

# %% [markdown]
# <a id="1-required-comparisons"></a>
#
# ## 1. 必需的比较

# %% tags=["results"]
results = (
    pl.DataFrame(audit["real_strategy_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select(
        "strategy",
        "engine",
        "status",
        "fills",
        "valuations",
        "valuation_timestamps_match",
        "equity_gap",
        "equity_raw_gap",
        "terminal_gap",
        "terminal_raw_gap",
    )
    .sort("strategy", "engine")
)

assert results.height == 7
assert results.filter(pl.col("status") == "pass").height == 7
assert results["valuation_timestamps_match"].all()

display(results)

# %% [markdown]
# 两个 VectorBT 版本都参与 ETF、美元报价外汇和美国股票面板比较。VectorBT Pro 还为 CME 比较提供合约乘数和期货式杠杆。成交价格保留小数点后八位，数量保留小数点后五位，账户金额则要求四舍五入到分后相同。

# %% [markdown]
# <a id="2-unsupported-asset-models"></a>
#
# ## 2. 不受支持的资产模型

# %% tags=["results"]
unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select("strategy", "engine", "reason")
    .sort("strategy", "engine")
)
display(unsupported)

# %% [markdown]
# VectorBT OSS 不提供 CME 数据包所需的原生合约乘数和保证金账户模型。两个版本都不会用于模拟加密货币永续合约的资金费率和保证金核算。

# %% [markdown]
# <a id="3-engine-only-timing"></a>
#
# ## 3. 仅测量引擎运行时间
#
# 每条正确性比较通过的 VectorBT 记录都有对应的引擎运行时间。

# %% tags=["results"]
timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("vectorbt_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("vectorbt_div_ml4t"),
    )
    .select("strategy", "engine", "vectorbt_seconds", "ml4t_seconds", "vectorbt_div_ml4t")
)

assert timing.height == 7
display(timing)

# %% [markdown]
# 测量范围不包括数据加载、目标构建、适配器准备和结果提取。观测到的比率不能证明在其他数据集、策略机制或机器上也存在相同关系。

# %% [markdown]
# <a id="4-synthetic-stress-evidence"></a>
#
# ## 4. 合成压力测试证据

# %% tags=["results"]
stress = (
    pl.DataFrame(audit["synthetic_stress"]["records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"))
    .select("engine", "intents", "fills", "trades", "terminal_value", "status")
)
display(stress)

# %% [markdown]
# VectorBT Pro 和 OSS 都通过了与各自 ML4T 配置的生成压力测试比较。这证明固定目标订单方案在规模方面符合要求，但并未让它们支持原本排除的资产模型。

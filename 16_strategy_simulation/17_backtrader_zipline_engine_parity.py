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
# <a id="backtrader-and-zipline-on-current-case-study-strategies"></a>
#
# # 当前案例研究策略在 Backtrader 和 Zipline 上的表现
#
# 本 notebook 报告当前真实策略审计中的 Backtrader 和 Zipline Reloaded 记录。它不会根据 ML4T 的可配置性推断其他引擎支持哪些资产：只有外部引擎和冻结数据包都能够表达相同的原生合约时，才会纳入比较。
#
# **学习目标**
#
# - 在受支持的真实策略上，将 Backtrader 和 Zipline 与 ML4T 进行比较。
# - 在不降低成交比较精度的前提下，以金额单位比较账户价值。
# - 解读仅测量引擎运行时间的边界。
# - 将合成压力测试证据作为次级一致性结果。
#
# **书中对应内容**：第16章第16.3节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""当前 Backtrader 和 Zipline 的一致性证据。"""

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
FRAMEWORKS = ["backtrader", "zipline"]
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

assert results.height == 6
assert results.filter(pl.col("status") == "pass").height == 6
assert results["valuation_timestamps_match"].all()

display(results)

# %% [markdown]
# Backtrader 和 Zipline 都参与 ETF 和美国股票面板比较。Backtrader 还参与 CME 和美元报价外汇比较。成交流按价格小数点后八位、数量小数点后五位进行比较；账户价值则要求四舍五入到分后相同。Zipline 没有必需的 CME 或现货外汇记录，因为冻结输入无法映射到它的原生资产模型。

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
# 不会将任一引擎并不原生支持的加密货币永续合约资金费率功能算作其能力。不受支持的记录不计入通过率的分母。

# %% [markdown]
# <a id="3-engine-only-timing"></a>
#
# ## 3. 仅测量引擎运行时间
#
# 只保留正确性检查通过的记录的计时结果，且计时范围仅包括引擎调用。

# %% tags=["results"]
timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("external_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("external_div_ml4t"),
    )
    .select("strategy", "engine", "external_seconds", "ml4t_seconds", "external_div_ml4t")
)

assert timing.height == 6
display(timing)

# %% [markdown]
# 计时不包括数据和适配器准备过程。不要将这些比率推广到其他策略或机器上。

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
# 两种合成压力测试都通过了与各自 ML4T 配置的比较。它们的期末价值不同，是因为各配置复现了不同框架的约定。测试采用两两比较：ML4T 对 Backtrader，以及 ML4T 对 Zipline。该任务测试规模和事件约定；上方必需的比较记录则决定真实数据比较结果。

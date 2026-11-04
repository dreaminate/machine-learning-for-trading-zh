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
# <a id="lean-parity-on-current-case-study-strategies"></a>
#
# # 当前案例研究策略的 LEAN 一致性
#
# 本 notebook 从当前真实策略审计中单独提取 LEAN 的记录。它使用由原生 LEAN 引擎和匹配的 ML4T Backtest 配置生成并保留的结果。共享输入在引擎运行前冻结。
#
# **学习目标**
#
# - 判断哪些入选资产类别适合作为 LEAN 比较对象。
# - 从成交、估值和期末价值等方面解读 LEAN 一致性。
# - 解读在所测策略上仅针对 LEAN 引擎的运行时间。
# - 将合成压力测试证据与真实策略等价性证据分开。
#
# **书中对应内容**：第16章第16.3节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""当前的 LEAN 一致性证据。"""

import json

import polars as pl
from IPython.display import Markdown, display

from utils.paths import get_chapter_dir

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
ROUND_SECONDS = 3

# %% tags=["results"]
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
lean = audit["frameworks"]["lean"]
LEAN_NAME = f"{lean['display_name']} {lean['version']}"
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

# %% tags=["results"]
display(Markdown(f"**Pinned engine:** {LEAN_NAME} with ML4T profile `{lean['profile']}`"))

# %% [markdown]
# <a id="1-supported-real-strategies"></a>
#
# ## 1. 支持的真实策略
#
# ETF、加密货币永续合约、以美元报价的外汇和美国股票面板任务需要使用 LEAN。对于这个特定的冻结数据包，CME 任务不受支持：其中包含连续期货根合约价格，但缺少构建原生 LEAN 期货订阅所需的按日期排列的合约链和换月映射。

# %% tags=["results"]
lean_results = (
    pl.DataFrame(audit["real_strategy_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"))
    .select(
        "strategy",
        "status",
        "fills",
        "valuations",
        "valuation_timestamps_match",
        "equity_gap",
        "equity_raw_gap",
        "terminal_gap",
        "terminal_raw_gap",
        "negative_control_detected",
    )
)

assert lean_results.height == 4
assert lean_results["status"].to_list() == ["pass"] * 4
assert lean_results["valuation_timestamps_match"].all()
assert lean_results["negative_control_detected"].all()

display(lean_results)

# %% tags=["results"]
lean_unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"))
    .select("strategy", "reason")
)
display(lean_unsupported)

# %% [markdown]
# 表格报告每种受支持任务的完整成交和估值数量。LEAN 使用原生股票、加密货币期货和外汇证券。审计不会仅仅为了增加一条 LEAN 记录，就将连续 CME 根合约转换成另一种工具。

# %% [markdown]
# <a id="2-engine-only-timing"></a>
#
# ## 2. 仅测量引擎运行时间
#
# 计时器在调用引擎前立即启动，并在引擎返回时停止。运行一次预热和十次相互隔离进程的测量。输入加载、模型推断、目标构建、适配器准备、结果提取和报告生成均不在计时范围内。

# %% tags=["results"]
lean_timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("lean_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("lean_div_ml4t"),
    )
    .select("strategy", "lean_seconds", "ml4t_seconds", "lean_div_ml4t")
)
display(lean_timing)

# %% [markdown]
# 该计时结果仅适用于这些固定版本、数据包和引擎边界，不能据此对 LEAN 的整体性能作出普遍结论。

# %% [markdown]
# <a id="3-synthetic-stress-remains-diagnostic"></a>
#
# ## 3. 合成压力测试仍仅用于诊断

# %% tags=["results"]
lean_stress = (
    pl.DataFrame(audit["synthetic_stress"]["records"])
    .filter(pl.col("framework") == "lean")
    .select("intents", "fills", "trades", "terminal_value", "status")
)
display(lean_stress)

# %% [markdown]
# 保留的压力测试记录使用生成的输入，测试了规模以及经过校准的 LEAN 配置。上面的受支持任务才提供真实数据证据。

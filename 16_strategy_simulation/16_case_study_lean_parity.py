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
# <a id="real-strategy-cross-framework-audit"></a>
#
# # 真实策略跨框架审计
#
# 本 notebook 报告当前针对 ETF 配置、CME 期货、带资金费率的加密货币永续期货、外汇和广泛美国股票面板所进行的框架比较。每组必需比较中的各个引擎都会接收相同的、由内容哈希标识的市场数据，以及冻结的模型生成目标。不受支持的组合会明确披露，不会使用不同资产或会计模型来近似替代。
#
# 这项审计并未验证框架在普遍意义上彼此等价；它只使用真实历史输入测试共享的目标重放协议。比较双方都禁用了交易成本和头寸规则，因此该审计并未复现每项案例研究的完整生产结果。
#
# **学习目标**
#
# - 从成交、估值时间戳、权益和期末价值等方面解读一致性结果。
# - 区分受支持的比较与框架不提供的资产模型。
# - 解读仅针对引擎的计时结果，不将结论泛化到被测任务和机器之外。
# - 区分真实策略证据与合成约定测试和压力测试。
#
# **书中对应内容**：第16章第16.3节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""当前真实策略跨框架审计。"""

import json

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import Markdown, display

from utils.paths import get_chapter_dir
from utils.style import FIGSIZE, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
ROUND_SECONDS = 3

# %% tags=["results"]
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

assert audit["schema_version"] == 2
assert audit["scope"]["required_pairs"] == 17
assert audit["scope"]["unsupported_pairs"] == 8

FRAMEWORK_NAMES = {
    key: f"{value['display_name']} {value['version']}" for key, value in audit["frameworks"].items()
}
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

display(
    Markdown(
        f"**Evidence date:** {audit['audit_generated_at'][:10]}  \n"
        f"**Library evidence commit:** `{audit['library_commit'][:12]}`"
    )
)

# %% [markdown]
# <a id="1-what-is-compared"></a>
#
# ## 1. 比较什么
#
# 在任一引擎运行之前，模型拟合和目标构建就已完成。比较双方使用相同的冻结目标表，并通过输入数据包哈希进行标识。因此，此审计测试的是回测执行，而非两套建模流程是否碰巧产生相似信号。
#
# 要判定通过，必须满足以下所有条件：
#
# - 完整排序后的成交流在时间戳、资产、买卖方向、数量、价格和佣金方面完全匹配；
# - 两个引擎提供相同的估值时间戳集合；
# - 每个账户价值和期末价值四舍五入到分后相同；以及
# - 能够检测到负向对照：它将首笔成交价格改动成交记录精度下的一个单位。
#
# “精确”并不意味着浮点状态逐位完全相同。

# %% tags=["results"]
bundle_table = (
    pl.DataFrame(audit["real_strategy_records"])
    .select("case_study", "input_bundle_sha256")
    .unique()
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("input_bundle_sha256").str.slice(0, 12).alias("bundle_sha256_prefix"),
    )
    .select("strategy", "bundle_sha256_prefix")
    .sort("strategy")
)
display(bundle_table)

# %% [markdown]
# 数据包哈希覆盖已准备的市场数据、冻结目标、策略规格，以及案例研究所需的任何合约或资金费率输入。

# %% [markdown]
# <a id="2-current-correctness-result"></a>
#
# ## 2. 当前正确性结果

# %% tags=["results"]
results = (
    pl.DataFrame(audit["real_strategy_records"])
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
        "negative_control_detected",
    )
    .sort("strategy", "engine")
)

passing = results.filter(pl.col("status") == "pass").height
assert passing == audit["scope"]["required_pairs"] == 17
assert results["valuation_timestamps_match"].all()
assert results["negative_control_detected"].all()

display(results)

# %% tags=["results"]
display(
    Markdown(f"**Result:** {passing}/{results.height} required pairs pass the comparison contract.")
)

# %% [markdown]
# 成交价格保留八位小数，数量保留五位小数。账户价值以分为精度，因为它们代表货币余额。权益和期末价值的原始差距保留在审计资源中，因此读者可以区分完全一致的算术结果与金额比较单位上的一致性。外汇记录仅使用冻结目标流中的美元报价货币对，使每个必需引擎采用相同的原生美元估值基础。

# %% [markdown]
# <a id="3-unsupported-pairs"></a>
#
# ## 3. 不受支持的组合
#
# 只有当外部引擎和冻结输入都能表达该资产合约，且无需替换语义时，才要求进行比较。例如，当前 CME 数据包包含连续根合约序列，却没有带日期的合约链或换月映射，因此不能作为有效的 LEAN 或 Zipline 期货输入。

# %% tags=["results"]
unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select("strategy", "engine", "reason")
    .sort("strategy", "engine")
)
display(unsupported)

# %% [markdown]
# 这些记录不属于失败，也不计作通过。它们说明此审计在哪些情况下没有有效的比较对象。

# %% [markdown]
# <a id="4-engine-only-runtime"></a>
#
# ## 4. 仅测量引擎运行时间
#
# 只报告正确性比较通过的组合的运行时间。每行使用一次预热和十次经过测量且进程相互隔离的运行。计时范围仅包括引擎调用，不包括数据加载、模型推断、目标构建、适配器准备、结果提取、序列化和报告生成。

# %% tags=["results"]
performance = (
    pl.DataFrame(audit["performance_records"])
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .with_columns(
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("external_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("external_div_ml4t"),
    )
    .select(
        "strategy",
        "engine",
        "external_seconds",
        "ml4t_seconds",
        "external_div_ml4t",
    )
)
display(performance)

# %% tags=["results"]
plot_data = performance.to_pandas()
labels = [f"{row.strategy}\n{row.engine}" for row in plot_data.itertuples()]
y = list(range(len(plot_data)))
height = 0.36

# 图表高度随行数变化，宽度保持不变。每个刻度标签都占两行，因此审计数据一旦增长，固定预设高度就会让标签挤在一起：提交的产物包含17组正确性比较通过的记录。宽度仍按排版栏宽设置。
_fig_height = 0.32 * len(plot_data) + 0.9
fig, ax = plt.subplots(figsize=(FIGSIZE["single_tall"][0], _fig_height), layout="constrained")
ax.barh(
    [value + height / 2 for value in y], plot_data["external_seconds"], height, label="External"
)
ax.barh([value - height / 2 for value in y], plot_data["ml4t_seconds"], height, label="ML4T")
ax.set_yticks(y, labels)
ax.set_xscale("log")
ax.set_xlabel("Median engine-call seconds (log scale)")
ax.set_title("Measured runtime for correctness-passing pairs")
ax.legend()
ax.grid(axis="x", alpha=0.25)
# 图像替代文本根据数据框读取速度比较的方向，而不是预先断言哪方更快：各行的快慢胜负不同，因此若直接写出哪个引擎更快，换一台机器就可能不正确。
_ml4t_faster = int((plot_data["ml4t_seconds"] < plot_data["external_seconds"]).sum())
show_with_alt(
    fig,
    (
        "Paired horizontal bars on a logarithmic seconds axis, one pair per strategy and "
        "engine, with the external engine above and ML4T below in each pair. The axis is "
        "logarithmic so that runtimes of very different magnitude share one scale. Paired "
        "rather than grouped by engine so each comparison is between two bars measuring the "
        "same strategy."
    ),
)

# %% [markdown]
# 比率低于1表示该行的外部引擎更快；比率高于1表示 ML4T 更快。VectorBT 各任务的快慢方向并不相同。在本次运行中，Backtrader、Zipline 和 LEAN 的所有行比率都高于1。这些是特定日期、案例和机器上的测量结果，并非稳定的框架整体速度排名。

# %% [markdown]
# <a id="5-what-the-evidence-supports"></a>
#
# ## 5. 证据支持什么结论
#
# 在固定的引擎、配置和输入下，这些证据支持所列出的目标重放比较。它们不能说明不受支持的资产与框架组合，也不涉及协议中禁用的生产交易成本和头寸规则覆盖层。独立的合成场景和压力测试套件用于测试约定覆盖范围和规模，不能替代真实数据比较。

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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 公司行动：拆股与分红复权
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：说明未复权价格为何会错误反映拆股和现金分红前后的收益率，推导行业通用的
# 后复权方法，并以 Quandl WIKI 已复权序列为基准，检验
# `ml4t.data.adjustments.apply_corporate_actions` 的实现。
#
# **学习目标**：
#
# - 识别拆股与分红如何破坏原始价格序列的连续性。
# - 应用拆股与分红的后复权公式。
# - 使用 `apply_corporate_actions` 生成复权 OHLCV 面板。
# - 以可信参考序列检验复权价格。
# - 根据策略持有期选择合适的价格口径。
#
# **对应章节**：§2.3“数据采购尽调框架”中的公司行动处理，以及 §2.2 股票部分。
#
# **前置条件**：本地已有 Wiki Prices 美国股票 Parquet 数据，`load_us_equities` 会通过
# `ML4T_DATA_PATH` 定位；已安装 `ml4t-data`。

# %%
"""公司行动：对历史价格序列中的拆股与分红进行复权。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.data.adjustments import apply_corporate_actions

from data import load_us_equities

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ## 1. 为什么必须处理公司行动
#
# 公司行动会打断价格序列的连续性。若不进行正确复权：
#
# - **拆股**会表现为价格暴跌，例如 2:1 拆股在原始序列中看起来像 $-50\%$ 的收益率。
# - **分红**会使除息日价格下跌，从而扭曲收益率计算。
# - 基于未复权价格计算的 **ML 特征**会因此产生系统性错误。
#
# ### 公司行动类型
#
# | 类型 | 说明 | 对价格的影响 | 对持股数量的影响 |
# |------|-------------|-----------------|------------------|
# | 拆股 | 例如 2:1 拆股 | 减半 | 加倍 |
# | 反向拆股 | 例如 1:4 并股 | 增至四倍 | 降至四分之一 |
# | 现金分红 | 向股东支付现金 | 按分红金额下降 | 不变 |
# | 股票股利 | 增发股份给股东 | 按比例下降 | 增加 |

# %% [markdown]
# ## 2. 读取 Wiki Prices 面板
#
# Quandl WIKI 数据集同时提供原始价格、拆股与分红事件，以及预先计算的复权序列，
# 因而很适合研究公司行动。预先计算的复权列还可以作为本地实现的检验基准。

# %%
raw_wiki = load_us_equities()
print(f"Wiki Prices loaded: {len(raw_wiki):,} rows")

# %% [markdown]
# Apple 是一个清晰的示例：1980—2018 年间共发生四次拆股和 54 次现金分红。

# %%
dividend_col = "ex_dividend" if "ex_dividend" in raw_wiki.columns else "ex-dividend"
aapl = raw_wiki.filter(pl.col("symbol") == "AAPL").sort("timestamp")

print(f"AAPL records: {len(aapl):,}  ({aapl['timestamp'].min()} to {aapl['timestamp'].max()})")

# %% [markdown]
# AAPL 历史中的拆股事件。

# %%
splits = aapl.filter(pl.col("split_ratio") != 1.0)
splits.select(["timestamp", "close", "split_ratio", "adj_close"])

# %% [markdown]
# 54 次现金分红中的前十次。

# %%
dividends = aapl.filter(pl.col(dividend_col) > 0)
dividends.select(["timestamp", "close", dividend_col, "adj_close"]).head(10)

# %% [markdown]
# ## 3. 三种价格口径
#
# 1. **原始价格（未复权）**：交易所实际成交价格，适合订单执行仿真；公司行动发生日的
#    收益率会失真。
# 2. **拆股复权价格**：只处理拆股，适合分红影响可以忽略的短周期交易。
# 3. **总收益复权价格（拆股 + 分红）**：ML 特征、因子研究和长期回测的标准口径。
#
# 价格口径决定了收益率是否具有经济含义，还是主要反映会计处理造成的机械跳变。

# %% [markdown]
# ## 4. 原始价格与复权价格的累计收益
#
# 分别根据原始收盘价与复权收盘价计算累计收益，并在对数坐标下绘图。每次拆股都会在
# 原始价格序列中形成明显断点。

# %%
dates_arr = aapl["timestamp"].to_numpy()
raw_close = aapl["close"].to_numpy()
adj_close = aapl["adj_close"].to_numpy()
split_dates = splits["timestamp"].to_numpy()
split_ratios = splits["split_ratio"].to_numpy()

raw_returns = np.diff(raw_close) / raw_close[:-1]
adj_returns = np.diff(adj_close) / adj_close[:-1]
raw_cumret = np.cumprod(1 + raw_returns)
adj_cumret = np.cumprod(1 + adj_returns)

# %%
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(dates_arr[1:], adj_cumret, label="Adjusted prices (correct)", color="#1E3A5F", linewidth=2)
ax.plot(dates_arr[1:], raw_cumret, label="Raw prices (wrong)", color="#8B0000", linewidth=2)

for d, ratio in zip(split_dates, split_ratios, strict=False):
    ax.axvline(d, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    idx = np.searchsorted(dates_arr[1:], d)
    if idx < len(adj_cumret):
        ax.annotate(
            f"{int(ratio)}:1 split",
            xy=(d, adj_cumret[idx]),
            xytext=(10, 20),
            textcoords="offset points",
            fontsize=9,
            color="gray",
            arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5),
        )

ax.annotate(
    f"Raw: {raw_cumret[-1]:.0f}x\nAdjusted: {adj_cumret[-1]:.0f}x\n({adj_cumret[-1] / raw_cumret[-1]:.0f}x difference)",
    xy=(dates_arr[-1], (raw_cumret[-1] + adj_cumret[-1]) / 2),
    xytext=(-120, 0),
    textcoords="offset points",
    fontsize=11,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
    ha="right",
)
ax.annotate(
    "Each split looks like a crash\nin raw prices, causing\ncumulative returns to diverge",
    xy=(split_dates[2], raw_cumret[np.searchsorted(dates_arr[1:], split_dates[2])]),
    xytext=(50, -30),
    textcoords="offset points",
    fontsize=9,
    style="italic",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="gray"),
    arrowprops=dict(arrowstyle="->", color="gray"),
)

ax.set_ylabel("Cumulative return (start = 1)")
ax.set_xlabel("Date")
ax.set_title("Raw vs adjusted cumulative return — AAPL 1980–2018")
ax.legend(loc="upper left", fontsize=10)
ax.set_yscale("log")
ax.set_ylim(0.5, adj_cumret[-1] * 1.5)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}x" if x >= 1 else f"{x:.1f}x"))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# 保存图 2.3 所需数据，供图书脚本读取（Hard Rule 15）。
import polars as _pl

from utils.paths import get_chapter_dir as _get_chapter_dir

_ARTIFACTS_DIR = _get_chapter_dir(2) / "output" / "book_figure_artifacts"
_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
_pl.DataFrame(
    {
        "timestamp": dates_arr[1:],
        "adj_cumret": adj_cumret,
        "raw_cumret": raw_cumret,
    }
).write_parquet(_ARTIFACTS_DIR / "figure_2_3_corporate_actions_curves.parquet")
_pl.DataFrame(
    {
        "split_date": split_dates,
        "split_ratio": split_ratios,
    }
).write_parquet(_ARTIFACTS_DIR / "figure_2_3_corporate_actions_splits.parquet")
print(
    f"Persisted figure_2_3_corporate_actions: {len(adj_cumret)} dates, "
    f"{len(split_dates)} splits, final raw={raw_cumret[-1]:.1f}x adj={adj_cumret[-1]:.1f}x"
)

# %% [markdown]
# 定量比较两种口径：自 1980 年起买入并持有 AAPL，按总收益口径约为 $400\times$，
# 按原始价格口径却只有 $\sim 6\times$。原始序列没有计入全部分红现金流，也没有反映
# 四次拆股带来的持股数量变化。

# %%
print(f"Final cumulative return — raw prices:      {raw_cumret[-1]:.1f}x")
print(f"Final cumulative return — adjusted prices: {adj_cumret[-1]:.1f}x")
print(f"Ratio: {adj_cumret[-1] / raw_cumret[-1]:.0f}x difference")
print(
    f"Raw prices understate the cumulative return by {(adj_cumret[-1] / raw_cumret[-1] - 1) * 100:.0f}%"
)

# %% [markdown]
# ## 5. `apply_corporate_actions` API
#
# `ml4t.data.adjustments` 中的 `apply_corporate_actions` 实现了 Quandl 与多数主要
# 数据供应商采用的后复权方法。函数签名说明了输入数据应遵循的约定。

# %%
help(apply_corporate_actions)

# %% [markdown]
# 对 AAPL 应用复权。函数要求输入包含 `date` 列，并在原始 DataFrame 上增加 `adj_*` 列；
# 调用前后在标准字段 `timestamp` 与 `date` 之间转换。

# %%
adjusted = apply_corporate_actions(
    aapl.rename({"timestamp": "date"}),
    split_col="split_ratio",
    dividend_col=dividend_col,
    price_cols=["open", "high", "low", "close"],
    volume_col="volume",
).rename({"date": "timestamp"})

print("Adjusted columns:", [c for c in adjusted.columns if c.startswith("adj_")])

# %% [markdown]
# 在 IPO 日、三次拆股日以及数据集结束日进行并列比较。`our_adj_close` 来自本 notebook
# 对 `apply_corporate_actions` 的调用，`quandl_adj_close` 则是数据集自带的预计算复权序列。

# %%
from datetime import date as _date

example_dates = [
    _date(1980, 12, 12),
    _date(1987, 6, 16),
    _date(2000, 6, 21),
    _date(2014, 6, 9),
    _date(2018, 3, 27),
]

comparison = (
    adjusted.filter(pl.col("timestamp").is_in(example_dates))
    .select(
        pl.col("timestamp"),
        pl.col("close").alias("raw_close"),
        pl.col("adj_close").alias("our_adj_close"),
        pl.col("split_ratio"),
    )
    .join(
        aapl.select(
            pl.col("timestamp"),
            pl.col("adj_close").alias("quandl_adj_close"),
        ),
        on="timestamp",
    )
    .sort("timestamp")
)

comparison

# %% [markdown]
# ## 6. 与 Quandl 参考序列对照
#
# 逐行比较本地计算的复权收盘价与 Quandl 预计算结果。约 9,400 次反向迭代会累积少量
# 浮点误差；公开实现约定允许相对差异在 $5 \times 10^{-4}$ 左右。

# %%
our_adj = adjusted["adj_close"].to_numpy()
quandl_adj = aapl["adj_close"].to_numpy()
dates = adjusted["timestamp"].to_numpy()

absolute_diff = np.abs(our_adj - quandl_adj)
relative_diff = absolute_diff / quandl_adj * 100
tolerance_pct = 0.05  # 0.05%

print(f"Total comparisons:        {len(our_adj):,}")
print(f"Max absolute difference:  ${absolute_diff.max():.6f}")
print(f"Max relative difference:  {relative_diff.max():.4f}%")
print(f"Mean relative difference: {relative_diff.mean():.6f}%")
print(f"Median relative difference: {np.median(relative_diff):.6f}%")
print()
if np.allclose(our_adj, quandl_adj, rtol=tolerance_pct / 100):
    print(f"VALIDATION PASSED — within {tolerance_pct:.4f}% relative tolerance.")
else:
    n_out = int((relative_diff > tolerance_pct).sum())
    print(f"VALIDATION FAILED — {n_out} rows outside {tolerance_pct:.4f}% tolerance.")

# %% [markdown]
# 图形检查：两条序列在对数价格图上应基本重合，逐期相对差异应保持在容差线以下。

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

ax1 = axes[0]
ax1.plot(dates, our_adj, label="Our adjustment", alpha=0.85)
ax1.plot(dates, quandl_adj, label="Quandl adjustment", alpha=0.85, linestyle="--")
ax1.set_ylabel("Adjusted price ($)")
ax1.set_title("Local vs Quandl pre-calculated adjusted close")
ax1.set_yscale("log")
ax1.legend()

ax2 = axes[1]
ax2.plot(dates, relative_diff, color="#2E86AB", linewidth=1.2, alpha=0.9)
ax2.axhline(
    tolerance_pct,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Tolerance ({tolerance_pct:.4f}%)",
)
ax2.set_ylabel("Relative difference (%)")
ax2.set_xlabel("Date")
ax2.set_title("Relative difference between local and Quandl series")
ax2.set_ylim(0, max(relative_diff.max() * 1.1, tolerance_pct * 2))
ax2.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. 复权公式
#
# 行业通用方法是**后复权**：从最近日期的 `factor = 1` 开始向历史方向递推，每遇到一次
# 公司行动就更新复权因子。这样既保持后续价格不变，又按比例缩放历史价格。
#
# **拆股复权。** 若拆股比例为 $R$，则拆股日前一天及更早的全部价格都应除以 $R$：
#
# $$\text{factor}_{t-1} = \text{factor}_{t} \times \frac{1}{R_t}.$$
#
# **分红复权。** 在除息日 $t$，若前一日收盘价为 $P_{t-1}$、每股分红为 $D_t$，
# 则除息日前价格的乘数为
#
# $$m_t = \frac{P_{t-1} - D_t}{P_{t-1}} = 1 - \frac{D_t}{P_{t-1}}, \qquad
#   \text{factor}_{t-1} = \text{factor}_{t} \times m_t.$$
#
# **合并处理。** 任意日期 $d$ 的复权价格为
#
# $$P^{\text{adj}}_d = P^{\text{raw}}_d \cdot \text{factor}_d.$$
#
# 这套反向递推规则使复权序列计算的收益率等于持有股票并将分红再投资所得的总收益率。

# %% [markdown]
# ### 数值示例：拆股


# %%
def demonstrate_split_adjustment(
    price_before: float = 270.0, shares_before: int = 100, ratio: float = 3.0
) -> None:
    """打印拆股后复权的计算示例。"""
    value_before = price_before * shares_before
    price_after = price_before / ratio
    shares_after = shares_before * ratio
    value_after = price_after * shares_after

    print(
        f"Before {int(ratio)}:1 split — price ${price_before:.2f}, shares {shares_before:d}, value ${value_before:,.2f}"
    )
    print(
        f"After  {int(ratio)}:1 split — price ${price_after:.2f}, shares {int(shares_after):d}, value ${value_after:,.2f}"
    )
    print(
        f"Backward-adjusted historical price: ${price_before:.2f} / {ratio:.0f} = ${price_before / ratio:.2f}"
    )
    print(f"Adjusted series is now continuous: ${price_before / ratio:.2f} -> ${price_after:.2f}")


# %%
demonstrate_split_adjustment()

# %% [markdown]
# ### 数值示例：分红


# %%
def demonstrate_dividend_adjustment(price_before_ex: float = 100.0, dividend: float = 5.0) -> None:
    """打印分红后复权的计算示例。"""
    price_on_ex = price_before_ex - dividend
    raw_return = (price_on_ex - price_before_ex) / price_before_ex
    multiplier = price_on_ex / price_before_ex
    adjusted_before = price_before_ex * multiplier
    adj_return = (price_on_ex - adjusted_before) / adjusted_before

    print(
        f"Day before ex: ${price_before_ex:.2f}    Dividend: ${dividend:.2f}    Ex-date: ${price_on_ex:.2f}"
    )
    print(f"Raw return on ex-date:      {raw_return:.1%}")
    print(f"Backward multiplier: {price_on_ex:.2f} / {price_before_ex:.2f} = {multiplier:.4f}")
    print(
        f"Adjusted pre-ex price: ${price_before_ex:.2f} × {multiplier:.4f} = ${adjusted_before:.2f}"
    )
    print(f"Adjusted return on ex-date: {adj_return:.1%}")


# %%
demonstrate_dividend_adjustment()

# %% [markdown]
# 该约定相当于假设分红在除息日前一日收盘时全部再投资于该股票。真实市场中，除息日价格
# 变动并不一定恰好等于分红金额；复权只是构造连续总收益序列的*计算约定*，不是对实际
# 价格行为的描述。

# %% [markdown]
# ## 8. 对 ML 交易研究的实务含义
#
# | 用途 | 价格口径 | 原因 |
# |-------------------------------|---------------------------|--------|
# | 特征工程 | 总收益复权 | 收益率必须具有经济含义 |
# | 长周期回测 | 总收益复权 | 纳入分红现金流并消除拆股断点 |
# | 订单执行仿真 | 原始价格 | 与交易所实际成交价一致 |
# | 日内交易（< 1 天） | 拆股复权 | 高频尺度下分红影响可以忽略 |
# | 因子研究 | 总收益复权 | 学术研究的标准口径 |

# %% [markdown]
# ### 示例：分红对动量排序的影响
#
# 用五只 ETF 的轮动动量组合说明：当股息率差异较大时，只看价格收益的动量指标可能错误排列
# 横截面。下方数值是单期情景示例，并非实际测得的收益率。

# %%
universe = pl.DataFrame(
    {
        "symbol": ["SPY", "QQQ", "TLT", "GLD", "EFA"],
        "price_return": [0.10, 0.15, -0.02, 0.08, 0.07],
        "dividend_yield": [0.015, 0.005, 0.025, 0.00, 0.025],
    }
).with_columns(total_return=pl.col("price_return") + pl.col("dividend_yield"))

ranked = universe.with_columns(
    rank_price=pl.col("price_return").rank(descending=True, method="ordinal"),
    rank_total=pl.col("total_return").rank(descending=True, method="ordinal"),
).with_columns(rank_change=pl.col("rank_price") - pl.col("rank_total"))

ranked.select(
    [
        "symbol",
        "price_return",
        "dividend_yield",
        "total_return",
        "rank_price",
        "rank_total",
        "rank_change",
    ]
)

# %% [markdown]
# 分红现金流改变了五只 ETF 的排序：计入分红后，EFA 上升一位，GLD 下降一位。TLT 从
# 价格负收益转为小幅总收益，但仍排在末位。只使用价格收益的动量信号会漏掉这些排序变化；
# 在多年、多次决策中，这类误差会持续累积。

# %% [markdown]
# ## 9. 数据源复权约定
#
# 不同数据供应商采用不同的复权约定。下表汇总常见做法。接入新数据源时，必须先用已知的
# 拆股日或分红日检验，不能直接假设供应商的 `close` 列使用某一种口径。
#
# | 供应商 | `Close` 列 | `Adj Close` 列 |
# |--------------------|-----------------------|------------------------|
# | Quandl WIKI | 完全未复权 | 拆股与分红复权 |
# | Yahoo Finance | 可能已做拆股复权 | 拆股与分红复权 |
# | Bloomberg | 未复权 | 可配置 |
# | Binance（加密资产） | 未复权 | 不适用，无拆股 |
#
# Yahoo Finance 的具体行为会随接口而变化，包括网页、`yfinance` 库和 REST API。
# 接入新数据源时，稳妥做法是读取一个已知拆股日。AAPL 在 2014-06-09 的 7:1 拆股是常用
# 测试案例；检查拆股前价格是否已经除以拆股比例即可判断口径。

# %% [markdown]
# ## 要点
#
# 1. Wiki Prices 样本期 1980-12-12 至 2018-03-27 内，**AAPL 共发生 4 次拆股和 54 次
#    现金分红**。忽略这些事件会把 398.2 倍总收益算成 5.9 倍原始价格收益，相差约 68 倍，
#    即低估 6,701%。
# 2. **后复权是行业标准约定。** 本地 `apply_corporate_actions` 的计算结果与 Quandl
#    预计算序列的相对差异保持在 0.05% 容差内；最大差异为 0.0249%，主要来自约 9,400 行
#    反向递推中的浮点误差累积。
# 3. **价格口径必须与用途匹配**：ML 特征和长周期回测使用总收益复权价格，执行仿真使用
#    原始价格，短周期交易可使用拆股复权价格。
# 4. **供应商约定并不统一**。接入新数据源前，应始终用已知拆股日或分红日进行检验。
#
# **下一步**：`03_etfs_eda` 将分析轮动策略使用的 ETF 股票池。
# **对应章节**：§2.3 公司行动处理与 §2.2 股票部分。

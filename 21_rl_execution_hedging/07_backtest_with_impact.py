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
# <a id="market-impact-and-liquidity-in-backtests"></a>
#
# # 回测中的市场冲击与流动性
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 回测若对每笔交易收取固定基点数，实际计入的是价差成本，却将其称作交易总成本。
# 真实订单成本中更大的一部分来自订单本身对价格的影响，而这一影响取决于订单相对
# 于可吸收成交量的规模，并非订单的美元名义金额。同一订单对某个标的来说可能微不
# 足道，对另一个标的则相当于全天成交量。
#
# 本 Notebook 将这一差异量化，而非停留在争论。对流动性范围内选出的五只股票，
# 在真实日线 bar 上使用同一动量策略、同一美元规模的组合，并采用四种强度的平方根
# 冲击模型运行回测。随后在整个股票池的两个组别上重复实验，观察冲击成本有多频繁
# 地使原本盈利的回测变为亏损。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 计算标的的参与率，即订单规模相对于当日成交量的比例，并解释为何决定订单成本
#   的是参与率，而非订单的美元金额。
# - 在回测中应用平方根冲击定律，并说明为保证结果可信，哪些输入必须在评估期开始前
#   估计。
# - 仅根据形成期数据选择实验标的；即使后来发现某些标的不可用，也照实报告而不据此
#   改变选择。
# - 分别对流动性充足和稀薄的组别，衡量策略的账面收益在计入实际冲击成本后还剩多少。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.4 节，*应用一：最优交易执行*；以及第 21.8 节，*仿真与现实之间的差距*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_optimal_execution_ppo`，介绍实施差额及执行计划试图管理的市场冲击模型。
# - 通过 `data.load_us_equities` 读取的美国股票日线 bar。
# - `ml4t.backtest`，用于回测引擎、经纪商和市场冲击模型。

# %%
"""回测中的市场冲击与流动性：同一订单在不同流动性区间如何侵蚀收益。"""

import warnings
from datetime import datetime
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.broker import Broker
from ml4t.backtest.execution.impact import NoImpact, SquareRootImpact
from plotly.subplots import make_subplots

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# polars 会在此处因自身弃用提示重复发出 FutureWarning；这与本次运行无关。收敛、
# 溢出和值无效警告仍然显示，因为结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2016-12-31"
FORMATION_END_DATE = "2012-12-31"  # 选股或校准可使用数据的最后一天
EVALUATION_START_DATE = "2013-01-01"  # 所有报告回测的首日
LOOKBACK = 21  # 动量信号使用的交易日数，约一个交易月
BOOK_USD = 5_000_000  # 所有标的均固定采用的订单美元金额
IMPACT_COEFFICIENTS = [0.0, 0.1, 0.3, 0.6]  # 平方根冲击模型的强度
GROSS_MIN = 0.3  # 标的进入股票池所需超过的形成期毛收益
COHORT_SAMPLE = 60  # 每个流动性组抽取的标的数
MIN_FORMATION_OBS = 700  # 形成期内标的所需的最少交易日数
LIQUID_MAX_PARTICIPATION = 0.10  # 订单低于该日成交量占比时归入高流动性组
THIN_MIN_PARTICIPATION = 1.0  # 订单高于该日成交量占比时归入低流动性组
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# `BOOK_USD` 被有意设为固定值。若根据各标的分别调整订单规模，就会消除本例要衡量
# 的效应：核心问题正是同一笔订单在不同标的上的影响截然不同。
#
# 两个日期负责另一半的控制。所有用于决定实验纳入哪些标的的信息，以及冲击模型所需
# 的校准数据，均来自截至 `FORMATION_END_DATE` 的 bar。所有报告的数值均来自
# `EVALUATION_START_DATE` 当天或之后的 bar。若不做此划分，标的的选择就会部分取决于
# 它即将被评分的收益。

# %%
display(
    Markdown(f"""
- **Order**: {BOOK_USD:,.0f} USD, the same in every name.
- **Strategy**: long while {LOOKBACK}-session momentum is positive, flat otherwise.
- **Formation window**: {START_DATE} to {FORMATION_END_DATE}, used for selection and for
  each name's liquidity and volatility. A name needs {MIN_FORMATION_OBS} sessions in it.
- **Evaluation window**: {EVALUATION_START_DATE} to {END_DATE}. Every reported return comes
  from here.
- **Impact strengths**: coefficients {", ".join(f"{c:g}" for c in IMPACT_COEFFICIENTS)}, where
  zero switches the impact model off and each larger value is a stronger square-root
  charge. Commission and slippage are charged at every level, including zero, so the
  zero-impact run is a backtest with ordinary trading costs and no impact rather than a
  costless one.
- **Cohorts**: {COHORT_SAMPLE} names drawn from those whose order is under
  {LIQUID_MAX_PARTICIPATION:.0%} of daily volume, and {COHORT_SAMPLE} from those whose order
  is over {THIN_MIN_PARTICIPATION:.0%} of it.
""")
)

# %% [markdown]
# <a id="load-real-us-equity-data"></a>
#
# ## 加载真实美国股票数据
#
# 我们加载美国股票广泛股票池的日线 bar，并使用已进行拆股和分红**调整**的 OHLCV
# 序列，避免公司行动在动量信号中造成虚假跳变。成交额（价格 $\times$ 成交量）在
# 拆股前后保持不变，整个实验均以此作为流动性指标。


# %%
def load_adjusted_equities(start: str, end: str) -> pl.DataFrame:
    """加载美国股票日线数据，并以规范列名返回调整后的 OHLCV。"""
    raw = load_us_equities(start_date=start, end_date=end).sort(["symbol", "timestamp"])
    return raw.select(
        "symbol",
        "timestamp",
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
        pl.col("adj_volume").alias("volume"),
    ).drop_nulls()


# %%
prices = load_adjusted_equities(START_DATE, END_DATE)
formation_prices = prices.filter(pl.col("timestamp") <= pl.lit(FORMATION_END_DATE).str.to_date())
evaluation_prices = prices.filter(
    pl.col("timestamp") >= pl.lit(EVALUATION_START_DATE).str.to_date()
)
assert formation_prices["timestamp"].max() < evaluation_prices["timestamp"].min()
print(
    f"Loaded {prices.height:,} daily bars for {prices['symbol'].n_unique():,} symbols "
    f"({prices['timestamp'].min()} to {prices['timestamp'].max()})"
)

# %% [markdown]
# <a id="measure-liquidity-ex-ante"></a>
#
# ## 事前衡量流动性
#
# 为避免选股和冲击校准中的前视偏差，每只股票的流动性和波动率均仅使用截至
# `FORMATION_END_DATE` 的数据估计。报告的回测从 `EVALUATION_START_DATE` 开始。


# %%
def formation_statistics(prices: pl.DataFrame) -> pl.DataFrame:
    """仅使用形成期估计流动性和波动率。"""
    return (
        prices.with_columns(
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
            pl.col("close").pct_change().over("symbol").alias("daily_return"),
        )
        .group_by("symbol")
        .agg(
            pl.col("dollar_volume").median().alias("adv_usd"),
            pl.col("daily_return").std().alias("ex_ante_volatility"),
            pl.len().alias("formation_obs"),
        )
        .filter(pl.col("formation_obs") >= MIN_FORMATION_OBS)
    )


# %%
formation_stats = formation_statistics(formation_prices)
liquidity = formation_stats
traded = liquidity.filter(pl.col("adv_usd") > 0)
print(f"Symbols with a full formation window: {liquidity.height:,}")
print(
    f"Median daily dollar volume runs from ${traded['adv_usd'].min():,.0f} to "
    f"${traded['adv_usd'].max():,.0f}"
)
print(
    f"{liquidity.height - traded.height} of them trade on fewer than half their formation "
    "days, so their median dollar volume is zero"
)

# %% [markdown]
# <a id="scope-to-a-strategy-that-works-on-paper"></a>
#
# ## 限定为账面上有效的策略
#
# 本例要展示的是，市场冲击会如何影响在评估期前看似盈利的策略。我们先基于形成期
# 数据筛选标的，再仅使用之后的观测衡量收益侵蚀。候选标的的选择不使用任何评估期
# 结果。


# %%
def gross_momentum_return(prices: pl.DataFrame, lookback: int) -> pl.DataFrame:
    """按标的计算动量为正时做多的信号，并向量化计算其毛收益。"""
    scored = prices.with_columns(
        pl.col("close").pct_change().over("symbol").alias("ret"),
        (pl.col("close") / pl.col("close").shift(lookback).over("symbol") - 1).alias("momentum"),
    ).with_columns(
        (
            pl.when(pl.col("momentum") > 0).then(1.0).otherwise(0.0).shift(1).over("symbol")
            * pl.col("ret")
        ).alias("strategy_ret")
    )
    return scored.group_by("symbol").agg(
        ((1 + pl.col("strategy_ret").fill_null(0)).product() - 1).alias("gross_return"),
        pl.col("ret").count().alias("n_obs"),
    )


# %%
formation_gross = gross_momentum_return(formation_prices, LOOKBACK).filter(
    pl.col("n_obs") >= MIN_FORMATION_OBS
)
evaluation_coverage = evaluation_prices.group_by("symbol").agg(pl.len().alias("evaluation_obs"))
pool = (
    formation_gross.filter(pl.col("gross_return") > GROSS_MIN)
    .join(formation_stats, on="symbol")
    .sort("adv_usd")
)
coverage_audit = (
    pool.select("symbol")
    .join(evaluation_coverage, on="symbol", how="left")
    .with_columns(pl.col("evaluation_obs").fill_null(0))
)
evaluable_names = coverage_audit.filter(pl.col("evaluation_obs") >= LOOKBACK + 2).height
print(f"Gross-profitable names selected from formation data: {pool.height:,}")
print(
    f"Later evaluation availability: {evaluable_names:,}/{pool.height:,} have at least "
    f"{LOOKBACK + 2} observations; availability does not alter selection"
)

# %% [markdown]
# <a id="select-a-representative-liquidity-spectrum"></a>
#
# ## 选择具有代表性的流动性区间
#
# 从毛收益为正的标的中，依据事前成交额的分位数划分为五个流动性层级，每层选出
# 一只具有代表性的股票。每层选择毛收益**中位数**对应的标的，使其代表该层的
# 典型成员，而非表现最亮眼的成员。


# %%
def select_spectrum(pool: pl.DataFrame) -> pl.DataFrame:
    """在五个事前流动性分位区间中，各选出毛收益位于中位数的标的。"""
    tiers = [("mega", 0.99), ("large", 0.90), ("mid", 0.65), ("small", 0.30), ("micro", 0.08)]
    adv = pool["adv_usd"]
    rows = []
    for label, q in tiers:
        lo, hi = adv.quantile(max(0.0, q - 0.04)), adv.quantile(min(1.0, q + 0.04))
        bucket = pool.filter((pl.col("adv_usd") >= lo) & (pl.col("adv_usd") <= hi)).sort(
            "gross_return"
        )
        if bucket.height:
            pick = bucket[bucket.height // 2]
            rows.append(
                {
                    "tier": label,
                    "symbol": pick["symbol"][0],
                    "adv_usd": pick["adv_usd"][0],
                    "ex_ante_volatility": pick["ex_ante_volatility"][0],
                }
            )
    return pl.DataFrame(rows)


# %%
spectrum = select_spectrum(pool)
assert spectrum.height == 5, (
    f"select_spectrum produced {spectrum.height} tiers; expected 5 "
    "(mega/large/mid/small/micro) - a degenerate pool would silently drop a row."
)
spectrum = (
    spectrum.join(evaluation_coverage, on="symbol", how="left")
    .with_columns(
        pl.col("evaluation_obs").fill_null(0),
        (BOOK_USD / pl.col("adv_usd")).alias("order_participation"),
    )
    .sort("order_participation")
)
assert (spectrum["evaluation_obs"] >= LOOKBACK + 2).all(), (
    "A formation-selected spectrum name lacks enough later observations for evaluation"
)
spectrum

# %% [markdown]
# <a id="the-square-root-impact-model"></a>
#
# ## 平方根冲击模型
#
# 订单的暂时价格冲击遵循 Almgren-Chriss 平方根定律，其规模随参与率的平方根变化；
# 参与率是订单数量相对于日均成交量的比例：
#
# $$\text{impact} = c \cdot \sigma \cdot \sqrt{\frac{q}{\text{ADV}}} \cdot p$$
#
# 其中，$c$ 为冲击系数，$\sigma$ 为日波动率，$q$ 为订单数量，$\text{ADV}$ 为该
# bar 的成交量，$p$ 为价格。冲击随参与率上升，因此同一笔美元金额的订单在流动性
# 较差的股票上，成本远高于在流动性好的股票上。

# %% [markdown]
# <a id="define-the-momentum-strategy"></a>
#
# ## 定义动量策略
#
# 这是一个只做多的动量策略：`LOOKBACK` 日动量为正时满仓持有，否则持有现金。所有
# 股票均采用相同策略和相同美元规模的投资组合；不同股票之间变化的是流动性及形成期
# 波动率（冲击模型既使用各股票事前估计的 $\sigma$，也使用其 ADV）。


# %%
class MomentumStrategy(Strategy):
    """只做多的动量策略：LOOKBACK 日动量为正时满仓持有，否则空仓。"""

    def __init__(self, symbol: str, lookback: int = 21, min_trade_notional: float = 1_000.0):
        self.symbol = symbol
        self.lookback = lookback
        self.min_trade_notional = min_trade_notional
        self.price_history: list[float] = []

    def on_start(self, broker: Any) -> None:
        self.price_history = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker: Any) -> None:
        if self.symbol not in data:
            return

        price = data[self.symbol]["close"]
        self.price_history.append(price)
        if len(self.price_history) < self.lookback + 1:
            return

        momentum = (self.price_history[-1] / self.price_history[-self.lookback - 1]) - 1

        current_pos = broker.get_position(self.symbol)
        current_qty = current_pos.quantity if current_pos else 0
        account_value = broker.get_account_value()
        target_qty = (account_value / price) if (price > 0 and momentum > 0) else 0

        order_qty = target_qty - current_qty
        if abs(order_qty) * price > self.min_trade_notional:
            broker.submit_order(self.symbol, order_qty)


# %% [markdown]
# <a id="single-stock-backtest-runner"></a>
#
# ## 单只股票回测运行器
#
# 在一只股票上使用指定冲击模型运行动量策略。平方根模型采用评估期开始前确定的
# 波动率。


# %%
def run_backtest(
    stock_data: pl.DataFrame,
    symbol: str,
    impact_coef: float,
    book_usd: float,
    ex_ante_volatility: float,
) -> float:
    """在单只股票上以指定平方根冲击系数运行动量回测。"""
    impact_model = (
        NoImpact()
        if impact_coef == 0
        else SquareRootImpact(coefficient=impact_coef, volatility=ex_ante_volatility)
    )

    feed = DataFeed(prices_df=stock_data)
    engine_config = BacktestConfig(
        initial_cash=book_usd,
        commission_rate=0.001,  # 10 个基点
        slippage_rate=0.0005,  # 5 个基点
        execution_mode=ExecutionMode.NEXT_BAR,
    )
    engine = Engine(feed=feed, strategy=MomentumStrategy(symbol, LOOKBACK), config=engine_config)
    engine.broker = Broker.from_config(engine_config, market_impact_model=impact_model)
    return float(engine.run().equity.total_return)


# %% [markdown]
# <a id="run-the-spectrum-under-each-impact-level"></a>
#
# ## 在各冲击强度下回测流动性区间
#
# 对流动性区间中的每只股票，分别在无、低、中、高四种冲击强度下运行策略。失败会
# 被收集并重新抛出，不会静默地按零收益处理。


# %%
def run_spectrum(prices: pl.DataFrame, spectrum: pl.DataFrame, book_usd: float) -> pl.DataFrame:
    """回测流动性区间中的每组（股票、冲击系数）组合。"""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for tier_row in spectrum.iter_rows(named=True):
        symbol = tier_row["symbol"]
        stock_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
        for impact_coef in IMPACT_COEFFICIENTS:
            try:
                ret = run_backtest(
                    stock_data,
                    symbol,
                    impact_coef,
                    book_usd,
                    tier_row["ex_ante_volatility"],
                )
            except Exception as exc:  # noqa: BLE001 - 下方会收集错误并重新抛出
                errors.append(f"{symbol} (coef {impact_coef}): {exc}")
                continue
            rows.append(
                {
                    "tier": tier_row["tier"],
                    "symbol": symbol,
                    "adv_usd": tier_row["adv_usd"],
                    "order_participation": book_usd / tier_row["adv_usd"],
                    "ex_ante_volatility": tier_row["ex_ante_volatility"],
                    "impact_coef": impact_coef,
                    "total_return": ret,
                }
            )
    if errors:
        raise RuntimeError("Spectrum backtest failed:\n" + "\n".join(errors))
    return pl.DataFrame(rows)


# %%
spectrum_results = run_spectrum(evaluation_prices, spectrum, BOOK_USD)
spectrum_results

# %% [markdown]
# <a id="returns-and-erosion-across-the-spectrum"></a>
#
# ## 整个流动性区间的收益和侵蚀
#
# 按层级和冲击强度透视整个流动性区间的净收益，并计算最强冲击假设下的侵蚀量：
# 即无冲击收益减去高冲击收益。该侵蚀量纯粹来自冲击成本，因为两次运行之间唯一
# 改变的是冲击模型。


# %%
def spectrum_summary(spectrum_results: pl.DataFrame) -> pl.DataFrame:
    """返回各层级和冲击强度下的净收益，以及相对于无冲击基准的高冲击侵蚀量。"""
    max_coef = max(IMPACT_COEFFICIENTS)
    wide = spectrum_results.pivot(
        values="total_return", index=["tier", "symbol", "order_participation"], on="impact_coef"
    ).sort("order_participation")
    return wide.with_columns((pl.col("0.0") - pl.col(str(max_coef))).alias("erosion_high"))


# %%
summary = spectrum_summary(spectrum_results)
summary

# %% [markdown]
# <a id="how-often-is-impact-the-difference-between-a-profit-and-a-loss"></a>
#
# ## 市场冲击多频繁地让盈利变成亏损？
#
# 五只股票只是示例。它们要支持的结论关乎整个股票池，因此本实验会从形成期股票池
# 中抽取两个组别进行重复：一个组别的订单规模仅占当日成交量的一小部分，另一个
# 组别的订单规模超过一天成交量。每只股票会运行两次，一次不计冲击，一次采用最大
# 冲击系数；然后检查原本未计冲击时的盈利，在计入冲击成本后是否仍然盈利。两次
# 运行均支付相同佣金和滑点。


# %%
def flip_rate(
    prices: pl.DataFrame, candidates: pl.DataFrame, book_usd: float, n_sample: int
) -> dict:
    """仅根据形成期抽样，统计收益由正转负的比例，并报告后续数据损耗。"""
    take = min(n_sample, candidates.height)
    idx = sorted(rng.choice(candidates.height, size=take, replace=False).tolist())
    sample = candidates[idx]
    flips, n_valid, n_evaluable = 0, 0, 0
    returns: list[dict[str, Any]] = []
    high_coef = max(IMPACT_COEFFICIENTS)
    for row in sample.iter_rows(named=True):
        stock_data = prices.filter(pl.col("symbol") == row["symbol"]).sort("timestamp")
        if stock_data.height < LOOKBACK + 2:
            continue
        n_evaluable += 1
        no_impact = run_backtest(
            stock_data,
            row["symbol"],
            0.0,
            book_usd,
            row["ex_ante_volatility"],
        )
        high_impact = run_backtest(
            stock_data,
            row["symbol"],
            high_coef,
            book_usd,
            row["ex_ante_volatility"],
        )
        returns.append(
            {"symbol": row["symbol"], "no_impact": no_impact, "high_impact": high_impact}
        )
        if no_impact > 0:
            n_valid += 1
            flips += int(high_impact < 0)
    return {
        "sampled": take,
        "evaluable": n_evaluable,
        "attrition": take - n_evaluable,
        "n": n_valid,
        "flips": flips,
        "flip_rate": flips / n_valid if n_valid else float("nan"),
        "returns": pl.DataFrame(returns),
    }


# %%
pool_part = pool.with_columns((BOOK_USD / pl.col("adv_usd")).alias("order_participation"))
liquid_group = pool_part.filter(pl.col("order_participation") < LIQUID_MAX_PARTICIPATION)
thin_group = pool_part.filter(pl.col("order_participation") > THIN_MIN_PARTICIPATION)
assert not liquid_group.is_empty(), "liquid_group is empty after participation filter"
assert not thin_group.is_empty(), "thin_group is empty after participation filter"

liquid_flip = flip_rate(evaluation_prices, liquid_group, BOOK_USD, COHORT_SAMPLE)
thin_flip = flip_rate(evaluation_prices, thin_group, BOOK_USD, COHORT_SAMPLE)
display(
    Markdown(f"""
| Cohort | Sampled | Profitable without impact | Turned negative under impact | Share |
|---|---|---|---|---|
| Order under {LIQUID_MAX_PARTICIPATION:.0%} of daily volume | {liquid_flip["sampled"]} | {liquid_flip["n"]} | {liquid_flip["flips"]} | {liquid_flip["flip_rate"]:.0%} |
| Order over {THIN_MIN_PARTICIPATION:.0%} of daily volume | {thin_flip["sampled"]} | {thin_flip["n"]} | {thin_flip["flips"]} | {thin_flip["flip_rate"]:.0%} |

Names dropped for having too little data after {EVALUATION_START_DATE}:
{liquid_flip["attrition"]} of {liquid_flip["sampled"]} in the liquid cohort and
{thin_flip["attrition"]} of {thin_flip["sampled"]} in the thin one. That attrition is reported
after selection and does not feed back into it.
""")
)

# %% [markdown]
# <a id="the-whole-shift-not-only-the-sign-changes"></a>
#
# ### 展示整体变化，而非只有正负号翻转
#
# 只统计正负号变化会忽略大部分冲击成本的影响。下方每个点代表一只抽样股票：横轴
# 为关闭冲击模型时的收益，纵轴为采用最高冲击强度时的收益。两个轴均已包含佣金和
# 滑点，因此点与对角线之间的竖直距离仅代表市场冲击。位于对角线上的点未受冲击
# 成本影响；右下象限中的股票则由盈利转为亏损。

# %%
fig = go.Figure()
for label, result, color in [
    (f"Order under {LIQUID_MAX_PARTICIPATION:.0%} of daily volume", liquid_flip, COLORS["blue"]),
    (f"Order over {THIN_MIN_PARTICIPATION:.0%} of daily volume", thin_flip, COLORS["copper"]),
]:
    fig.add_trace(
        go.Scatter(
            x=(result["returns"]["no_impact"] * 100).to_list(),
            y=(result["returns"]["high_impact"] * 100).to_list(),
            mode="markers",
            name=label,
            marker=dict(color=color, size=7, opacity=0.75),
        )
    )
axis_span = [-100, 200]
fig.add_trace(
    go.Scatter(
        x=axis_span,
        y=axis_span,
        mode="lines",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
        name="no cost",
        hoverinfo="skip",
    )
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
fig.update_layout(
    title="Return with and without the impact charge, one point per sampled name",
    xaxis_title="Total return without impact (%)",
    yaxis_title="Total return under the strongest impact charge (%)",
    height=520,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "A scatter of one point per sampled name, its total return with the impact model switched off on the horizontal axis against its return under the strongest impact charge on the vertical, coloured by liquidity cohort. A dashed diagonal marks a charge of zero, and dotted lines mark zero on each axis.",
)

# %% [markdown]
# <a id="visualize-impact-across-the-liquidity-spectrum"></a>
#
# ## 可视化不同流动性区间中的冲击影响

# %% [markdown]
# <a id="net-return-vs-liquidity"></a>
#
# ### 净收益与流动性
#
# 左侧面板以订单参与率（对数尺度）为横轴，展示各股票的净收益，每种冲击强度对应
# 一条线。右侧面板展示高冲击造成的侵蚀量与参与率之间的关系。即使冲击模型相同，
# 横截面关系也不一定单调，因为每只股票的交易路径和换手率都不同。


# %%
IMPACT_STYLES = {
    0.0: dict(color=COLORS["blue"], dash="solid", symbol="circle", name="No Impact"),
    0.1: dict(color=COLORS["slate"], dash="dash", symbol="square", name="Low Impact"),
    0.3: dict(color=COLORS["amber"], dash="dot", symbol="diamond", name="Medium Impact"),
    0.6: dict(color=COLORS["negative"], dash="dashdot", symbol="x", name="High Impact"),
}


# %%
def add_impact_return_traces(fig: go.Figure, spectrum_results: pl.DataFrame) -> None:
    """按参与率顺序添加净收益轨迹。"""
    for impact_coef in sorted(spectrum_results["impact_coef"].unique().to_list()):
        subset = spectrum_results.filter(pl.col("impact_coef") == impact_coef).sort(
            "order_participation"
        )
        style = IMPACT_STYLES[impact_coef]
        fig.add_trace(
            go.Scatter(
                x=(subset["order_participation"] * 100).to_list(),
                y=(subset["total_return"] * 100).to_list(),
                mode="lines+markers",
                name=style["name"],
                line=dict(color=style["color"], dash=style["dash"], width=2),
                marker=dict(color=style["color"], symbol=style["symbol"], size=8),
                hovertemplate="Order: %{x:.1f}% of ADV<br>Net return: %{y:.1f}%",
            ),
            row=1,
            col=1,
        )


# %%
def add_erosion_trace(fig: go.Figure, summary: pl.DataFrame) -> None:
    """向右侧面板添加高冲击侵蚀轨迹。"""
    fig.add_trace(
        go.Scatter(
            x=(summary["order_participation"] * 100).to_list(),
            y=(summary["erosion_high"] * 100).to_list(),
            mode="lines+markers",
            line=dict(color=COLORS["negative"], width=2),
            marker=dict(color=COLORS["negative"], symbol="circle", size=8),
            showlegend=False,
            hovertemplate="Order: %{x:.1f}% of ADV<br>Erosion: %{y:.1f} pp",
        ),
        row=1,
        col=2,
    )


# %% [markdown]
# 两个横轴均为对数尺度。五只股票按日成交量分位数选出，其参与率相差数个数量级；
# 若使用线性轴，流动性较好的端点会挤在原点附近。


# %%
def plot_impact_spectrum(spectrum_results: pl.DataFrame, summary: pl.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Net Return vs Order Participation",
            "Impact Erosion vs Order Participation",
        ),
        horizontal_spacing=0.13,
    )
    add_impact_return_traces(fig, spectrum_results)
    add_erosion_trace(fig, summary)
    fig.update_xaxes(title_text="Order as % of Daily Volume (log)", type="log", row=1, col=1)
    fig.update_xaxes(title_text="Order as % of Daily Volume (log)", type="log", row=1, col=2)
    fig.update_yaxes(title_text="Net Total Return (%)", row=1, col=1)
    fig.update_yaxes(title_text="High-Impact Erosion (pp)", row=1, col=2)
    fig.add_hline(
        y=0,
        line=dict(color=COLORS["neutral"], width=1, dash="dot"),
        row=1,
        col=1,
    )
    fig.update_layout(
        title="Net return and impact erosion against order participation",
        height=420,
        width=1000,
    )
    return fig


# %%
fig = plot_impact_spectrum(spectrum_results, summary)
show_plotly_with_alt(
    fig,
    "Two panels against order participation on a logarithmic axis. Left: net total return for each of the five selected names, one line per impact coefficient, with a dotted line at zero return. Right: the return erosion at the strongest impact coefficient for the same five names.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论

# %%
most_liquid = summary.sort("order_participation").row(0, named=True)
thinnest = summary.sort("order_participation").row(-1, named=True)
high_coefficient = str(max(IMPACT_COEFFICIENTS))

display(
    Markdown(f"""
**A dollar order has no size until you say what it is trading.** The same
{BOOK_USD:,.0f} USD order is {most_liquid["order_participation"]:.1%} of a day's volume in
`{most_liquid["symbol"]}` and {thinnest["order_participation"]:.0%} of it in
`{thinnest["symbol"]}`. Run through the same strategy over the same period, the strongest
impact charge takes {most_liquid["erosion_high"] * 100:.1f} percentage points off the first
name's total return and {thinnest["erosion_high"] * 100:.1f} off the second. The strategy and
the order are identical; what differs is the volume available to absorb the order, along with
each name's own volatility and price path, which the impact model also reads.

**The charge decides the sign, not only the magnitude.** Of the {liquid_flip["n"]}
liquid-cohort names profitable with the impact model switched off, {liquid_flip["flips"]} are
unprofitable with it on ({liquid_flip["flip_rate"]:.0%}); of the {thin_flip["n"]} thin-cohort
names, {thin_flip["flips"]} are ({thin_flip["flip_rate"]:.0%}). A backtest that omits impact is
therefore not uniformly optimistic: how much it overstates depends on where the order is sent.
The two cohorts differ in more than participation - volatility, turnover and realised path vary
with them - so this measures the gap between the cohorts as constructed rather than isolating
liquidity as its cause.

**Calibrate the cost model before the period it is applied to.** Each name's liquidity and
volatility, and the screen that put it in the pool at all, come from bars ending
{FORMATION_END_DATE}; every return reported comes from bars starting
{EVALUATION_START_DATE}. Calibrating the impact model on the evaluation window would make the
charge depend on the volume that turned out to be there, which is the one thing a trader
placing the order does not know.

**This is what motivates an execution policy rather than a schedule.** The charge here is
applied to a strategy that trades a whole book in one order because its signal changed. A
policy that spreads the order over the session, and adjusts as the day's volume arrives, is
paying a smaller participation rate for the same position - which is the problem
`02_optimal_execution_ppo` and `04_crypto_execution_rl` take up.

### Known limitations

- The impact model is a square-root law with a coefficient set by hand at four levels, not
  estimated from executions. The comparison across those levels is a sensitivity analysis, and
  none of the four is a claim about what this order would actually have cost.
- The strategy holds one name at a time with the whole book, which is what makes the
  participation rate large enough to see. A diversified book of the same size would spread the
  same dollars over many names and face a different problem.
- Volatility in the impact model is a single formation-window number per name, so the charge
  does not rise in the periods when the market was actually harder to trade.
- The cohorts are drawn once at a fixed seed from names that cleared a formation screen. They
  describe those two groups of {COHORT_SAMPLE} names, not the universe.

**Next**: chapter 22 leaves market microstructure for the text side of the research process,
and builds a retrieval pipeline over filings.
""")
)

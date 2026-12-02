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
# <a id="detecting-price-jumps-in-intraday-returns"></a>
#
# # 日内收益的价格跳跃检测
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 日内已实现方差混合了两个不同过程：一是由小幅订单流创新持续到达所驱动的连续扩散分量，
# 二是由新闻、预定公告和大宗交易驱动的离散跳跃分量。本 Notebook 使用 AlgoSeek
# NASDAQ-100 分钟 bar 分离这两个分量：以双幂变差（Barndorff-Nielsen and
# Shephard, 2004）估计连续分量，并以 Lee–Mykland（2008）非参数检验确定单个跳跃的时间。
# 得到的日度特征包括跳跃次数、带符号的跳跃方差，以及跳跃方差占已实现方差的比例，可直接用于
# 第 7 章的标签条件逻辑和第 8 章的波动率状态特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 使用双幂变差将日度已实现方差分解为连续分量与跳跃分量；
# - 应用 Lee–Mykland 检验，以不泄露信息且考虑多重检验的临界值标记单个跳跃；
# - 量化跳跃在日内时间和整个交易年度中的集中程度；
# - 说明朴素的 |z|>k 阈值为何在低波动状态下过度检测、在高波动状态下检测不足；
# - 生成可直接用于下游特征工程的按标的、按日跳跃特征面板。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# 第 3.5 节“日内收益的价格跳跃检测”。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - AlgoSeek TAQ 分钟 bar 位于
#   `data/equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet`
#   （Hive 分区），通过 `load_nasdaq100_bars` 加载；
# - 配套内容：`13_algoseek_minute_bars_eda`，用于了解原始 bar 的微观结构字段结构。

# %%
"""在 AlgoSeek 分钟 bar 上实现 Lee–Mykland 跳跃检测。"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import norm

from data import load_nasdaq100_bars
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `SYMBOLS` 指定三个 NASDAQ-100 成分股。AlgoSeek 按当时使用的股票代码存储数据，因此 Meta 在 2020 年的日期对应
# 代码 "FB"；该公司于 2022 年改用 "META"，若在较早日期查询后来的代码，将不会返回数据。
#
# `BAR_MINUTES` 设置采样频率。跳跃检验要求 bar 足够短，使跳跃不会与周围的扩散过程平均在一起；同时也要足够长，避免
# 买卖价反弹主导收益。
#
# `LEE_MYKLAND_K` 是估计局部波动率所用窗口的 bar 数。检验要判断收益相对于*附近*波动率是否足够大，因此窗口既要足够
# 长以便估计波动率，也要足够短以保持局部性。
#
# `JUMP_ALPHA` 指定整个交易时段的目标显著性水平。如果对时段中的数十根 bar 分别按这个水平检验，即使没有跳跃，一个时段内至少误报一次的概率也会升高。下文使用针对整个时段校准的渐近阈值。第 3 节用模拟衡量窗口取 `LEE_MYKLAND_K` 时实际误报率与目标的差距。

# %% tags=["parameters"]
SYMBOLS = ["AMD", "AMZN", "FB"]
START_DATE = "2020-01-01"
END_DATE = "2020-12-31"
BAR_MINUTES = 5  # bar 采样频率，单位为分钟。
LEE_MYKLAND_K = 12  # 交易日内的局部波动率窗口；使用 5 分钟 bar 时约为 60 分钟。
JUMP_ALPHA = 0.01  # 每日跳跃检验的族级显著性水平。
NAIVE_Z_THRESHOLD = 4.0  # 对照规则：若 |return / rolling_std| > NAIVE_Z，则标记为跳跃。

# %%
OUTPUT_DIR = get_output_dir(3, "jump_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 双幂变差理论常数：若 Z ~ N(0,1)，则 E[|Z|] = sqrt(2/pi)。
MU1 = math.sqrt(2.0 / math.pi)
BARS_PER_DAY = (16 - 9.5) * 60 // BAR_MINUTES  # RTH 下 5 分钟 bar 理论上为 78 根。

# %% [markdown]
# <a id="1-load-minute-bars-and-compute-log-returns"></a>
#
# ## 1. 加载分钟 bar 并计算对数收益
#
# 我们将样本限制在美国东部时间 09:30–16:00 的常规交易时段，避免扩展时段的陈旧报价
# 干扰双幂变差与 Lee–Mykland 检验所依赖的扩散假设。对数收益按标的和交易日分别计算，
# 以免跨越隔夜缺口；隔夜缺口虽表现得像跳跃，但不是日内推断的研究对象。

# %%
bars = (
    load_nasdaq100_bars(
        frequency=f"{BAR_MINUTES}m",
        symbols=SYMBOLS,
        start_date=START_DATE,
        end_date=END_DATE,
        regular_hours=True,
    )
    .sort(["symbol", "timestamp"])
    .with_columns(date=pl.col("timestamp").dt.date())
)
per_symbol_days = bars.group_by("symbol").agg(n_days=pl.col("date").n_unique())
missing = [s for s in SYMBOLS if s not in set(per_symbol_days["symbol"].to_list())]
if missing:
    raise ValueError(
        f"load_nasdaq100_bars returned zero rows for {missing}; check the ticker "
        f"history (e.g. FB→META in mid-2022) against the date window."
    )
max_days = per_symbol_days["n_days"].max()
short = per_symbol_days.filter(pl.col("n_days") < 0.5 * max_days)
if short.height:
    raise ValueError(
        f"Coverage gap: {short.to_dicts()} cover <50% of the longest-symbol session "
        f"count ({max_days}); a window-shift bug may have left a ticker partially "
        f"unavailable in the requested range."
    )

returns = bars.with_columns(
    log_return=(pl.col("close").log() - pl.col("close").log().shift(1)).over(["symbol", "date"]),
).drop_nulls("log_return")

print(f"Bars loaded: {bars.height:,}  symbols: {returns['symbol'].n_unique()}")
print(f"Trading days: {returns['date'].n_unique():,}  bars/day target: {int(BARS_PER_DAY)}")

# %% [markdown]
# <a id="2-realized-variance-and-bipower-variation"></a>
#
# ## 2. 已实现方差与双幂变差
#
# 对交易日 $d$ 的 $n$ 个日内对数收益 $r_1, \dots, r_n$，已实现方差为
# $$\mathrm{RV}_d = \sum_{i=1}^{n} r_i^2,$$
# 它是总二次变差的一致估计量，包括连续分量和跳跃幅度的平方和。双幂变差为
# $$\mathrm{BV}_d = \mu_1^{-2} \sum_{i=2}^{n} |r_i| \, |r_{i-1}|, \qquad \mu_1 = \sqrt{2/\pi},$$
# 它对跳跃具有稳健性：单个较大的 $|r_i|$ 会乘以相邻的较小绝对收益，因此贡献可以忽略。
# 所以，$\max(\mathrm{RV}_d - \mathrm{BV}_d, 0)$ 可以估计交易日 $d$ 中由跳跃造成的方差。

# %%
daily = (
    returns.group_by(["symbol", "date"])
    .agg(
        rv=(pl.col("log_return") ** 2).sum(),
        bv=(pl.col("log_return").abs() * pl.col("log_return").abs().shift(1)).sum() / (MU1**2),
        n_bars=pl.len(),
    )
    .with_columns(
        jump_var=(pl.col("rv") - pl.col("bv")).clip(lower_bound=0.0),
        jump_share_rv=((pl.col("rv") - pl.col("bv")).clip(lower_bound=0.0) / pl.col("rv")).clip(
            0, 1
        ),
    )
)
print(f"Symbol-days: {daily.height:,}  symbols: {daily['symbol'].n_unique()}")

# %% [markdown]
# 跨标的和交易日的跳跃方差占比呈右偏分布：多数交易日几乎完全由扩散过程构成（RV ≈ BV，
# 因此跳跃占比接近零），而右侧厚尾对应阶段性跳跃日。ECDF 清楚展示了
# 这种集中：中位数交易日中跳跃方差占比很小，而最高十分位的交易日占比可能很高。

# %%
fig, ax = plt.subplots(figsize=(8, 4))
sym_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for sym, color in zip(SYMBOLS, sym_colors):
    shares = daily.filter(pl.col("symbol") == sym)["jump_share_rv"].sort().to_numpy()
    ecdf = np.arange(1, len(shares) + 1) / len(shares)
    ax.step(shares * 100, ecdf, where="post", label=sym, lw=1.6, color=color)
ax.axhline(0.5, color=COLORS["neutral"], ls="--", lw=0.8)
ax.set_xlabel("Jump share of realized variance (%)")
ax.set_ylabel("Cumulative fraction of symbol-days")
ax.set_title("Jump share of realized variance, by symbol")
ax.legend(title="Symbol")
show_with_alt(
    fig,
    "A cumulative distribution curve per symbol, stepping from zero to one, plotting the share of a symbol-day's realized variance attributed to jumps along the horizontal axis against the fraction of symbol-days at or below it, with a dashed horizontal line at the median.",
)

# %% [markdown]
# 年化后，BV 给出每个标的的连续波动率下限；跳跃方差占比则量化年度已实现方差中有多少来自
# 离散跳跃，而不是扩散过程。

# %%
annual_summary = (
    daily.group_by("symbol")
    .agg(
        rv_annual=pl.col("rv").sum(),
        bv_annual=pl.col("bv").sum(),
        jump_var_annual=pl.col("jump_var").sum(),
    )
    .with_columns(
        jump_share_annual=pl.col("jump_var_annual") / pl.col("rv_annual"),
        cont_vol_annual=(pl.col("bv_annual").sqrt()),
        rv_vol_annual=(pl.col("rv_annual").sqrt()),
    )
    .sort("symbol")
)
annual_summary

# %% [markdown]
# <a id="3-the-leemykland-jump-test"></a>
#
# ## 3. Lee–Mykland 跳跃检验
#
# Lee 与 Mykland（2008）提出的检验可将跳跃定位到具体 bar。对交易时段中的第 $i$ 根 bar
# （该时段共包含 $n$ 根 bar），其标准化统计量为
# $$L_i = \frac{r_i}{\hat\sigma_i}, \qquad
#   \hat\sigma_i^2 = \frac{1}{K-2}\sum_{j=i-K+2}^{i-1} |r_j|\,|r_{j-1}|,$$
# 其中，$\hat\sigma_i$ 是用同一交易时段内此前 $K$ 个收益构造的局部双幂波动率。
# 它能够适应缓慢变化的日内波动率状态，并对要检测的跳跃保持稳健。按交易时段构造窗口，
# 可以避免跨越隔夜缺口；隔夜缺口本身表现得像跳跃，会污染每天前 $K$ 根 bar 的局部波动率
# 分母。代价是每个交易时段的前 $K-1$ 根 bar 无法直接检验。
#
# 在第 $i$ 根 bar 无跳跃的原假设和连续扩散备择假设下，日内交易时段的
# $\max_i |L_i|$ 收敛到 Gumbel 分布。显著性水平 $\alpha$ 下的拒绝规则为
# $$|L_i| > S_n \beta^*(\alpha) + C_n, \qquad
#   C_n = \frac{(2\log n)^{1/2}}{\mu_1} - \frac{\log\pi + \log\log n}{2\mu_1 (2\log n)^{1/2}}, \;
#   S_n = \frac{1}{\mu_1 (2\log n)^{1/2}},$$
# 其中 $\beta^*(\alpha) = -\log(-\log(1-\alpha))$。多重检验负担由依赖 $n$ 的常数吸收，
# 而不是使用临时设置的 Bonferroni 校正。Lee 与 Mykland 建议 $K \approx \sqrt n$；对每天
# 78 根 5 分钟 bar，约为 9。这里使用 $K = 12$，窗口略为保守。
#
# Gumbel 极限假设局部波动率已知。取 $K = 12$ 时，估计只用到十个相邻收益绝对值的乘积，容易大幅低估波动率。这会使统计量的尾部比极限分布厚得多，被标记的 bar 也远多于 $\alpha$ 所暗示的数量。统计完真实数据中的标记数后，我们用模拟测量误报率。


# %%
def gumbel_threshold(n: int, alpha: float) -> float:
    """计算每个交易时段包含 n 根 bar、显著性水平为 alpha 时的 Lee–Mykland 临界值。"""
    c_n = (np.sqrt(2 * np.log(n)) / MU1) - (np.log(np.pi) + np.log(np.log(n))) / (
        2 * MU1 * np.sqrt(2 * np.log(n))
    )
    s_n = 1.0 / (MU1 * np.sqrt(2 * np.log(n)))
    beta_star = -np.log(-np.log(1 - alpha))
    return s_n * beta_star + c_n


def lee_mykland_jumps_session(rets: pl.DataFrame, k: int, threshold: float) -> pl.DataFrame:
    """按 (symbol, date) 应用 Lee–Mykland（2008）检验，使 K-2 个乘积项组成的
    滚动窗口只使用同一交易时段内的 bar。

    返回输入 DataFrame，并附加 L_stat、sigma_local、is_jump 三列。
    每个交易时段的前 K-1 根 bar 尚无足够的时段内历史，因此 sigma_local 为 NaN，
    is_jump=False。
    """
    sessions: list[pl.DataFrame] = []
    for (_sym, _date), session in rets.group_by(["symbol", "date"], maintain_order=True):
        r = session["log_return"].to_numpy()
        n_obs = r.shape[0]
        sigma_hat = np.full(n_obs, np.nan)
        if n_obs >= k:
            abs_r = np.abs(r)
            # 当 j = 1 .. n_obs-1 时，同一交易时段内的 pair_prod[j] = |r_{j}| * |r_{j-1}|。
            pair_prod = abs_r[1:] * abs_r[:-1]
            ps_cum = np.concatenate(([0.0], np.cumsum(pair_prod)))
            # 对 bar i（i >= k-1，索引从 0 开始），窗口使用 pair_prod[i-k+1 .. i-2]，
            # 即在 bar i-1 结束的 k-2 个项。首个可检验 bar 的索引为 k-1，因此每个交易时段
            # 恰有前 K-1 根 bar 的 sigma_local 为 NaN。
            idx = np.arange(k - 1, n_obs)
            sigma_sq = (ps_cum[idx - 1] - ps_cum[idx - k + 1]) / (k - 2)
            sigma_hat[idx] = np.sqrt(np.maximum(sigma_sq, 0.0))
        # sigma_local 为 NaN 时，L 也为 NaN，比较结果自然为 False，无需显式判断。
        L = r / sigma_hat
        sessions.append(
            session.with_columns(
                L_stat=pl.Series(L),
                sigma_local=pl.Series(sigma_hat),
                is_jump=pl.Series(np.abs(L) > threshold),
            )
        )
    return pl.concat(sessions)


# %% [markdown]
# 阈值取决于每个交易时段包含的 bar 数量，因为检验的 bar 越多，偶然出现大幅收益的机会也越多。这里根据交易时段长度的
# 中位数只计算一次阈值，使研究中的所有 bar 都使用相同阈值，避免 bar 略多的标的面临略严格的检验。

# %%
n_per_session = returns.group_by(["symbol", "date"]).len()["len"].to_numpy()
N_PER_SESSION = int(np.median(n_per_session))
threshold_used = gumbel_threshold(N_PER_SESSION, JUMP_ALPHA)
flagged = lee_mykland_jumps_session(returns, k=LEE_MYKLAND_K, threshold=threshold_used)
jumps = flagged.filter(pl.col("is_jump"))
print(f"Bars per session (median): {N_PER_SESSION}")
print(f"Lee–Mykland critical value at α={JUMP_ALPHA}: {threshold_used:.3f}")
print(f"Jumps flagged: {jumps.height:,} across {flagged['symbol'].n_unique()} symbols")
jumps_per_symbol_day = jumps.height / max(1, flagged.group_by(["symbol", "date"]).len().height)
print(f"Jumps per symbol-day: {jumps_per_symbol_day:.2f}")

# %% [markdown]
# <a id="how-often-the-test-fires-on-sessions-without-jumps"></a>
#
# ### 没有跳跃时，检验的误报率有多高？
#
# 拒绝阈值根据渐近分布校准。在给定窗口和交易时段长度下，它实际达到什么水平，需要用数据检验。下面用同一个函数、阈值和窗口，检验一批波动率恒定、收益服从高斯分布且没有跳跃的模拟交易时段。这里的每个标记都是误报；至少有一根 bar 被标记的时段占比就是实测的族错误率，可以与 `JUMP_ALPHA` 比较。

# %%
N_NULL_SESSIONS = 5_000
null_rng = np.random.default_rng(7)
null_returns = pl.DataFrame(
    {
        "symbol": "NULL",
        "date": np.repeat(np.arange(N_NULL_SESSIONS), N_PER_SESSION),
        "log_return": null_rng.standard_normal(N_NULL_SESSIONS * N_PER_SESSION),
    }
)
null_flags = (
    lee_mykland_jumps_session(null_returns, k=LEE_MYKLAND_K, threshold=threshold_used)
    .group_by("date")
    .agg(pl.col("is_jump").sum())["is_jump"]
    .to_numpy()
)
null_flags_per_session = float(null_flags.mean())
null_family_wise_rate = float((null_flags > 0).mean())
print(f"Jump-free sessions simulated: {N_NULL_SESSIONS:,} of {N_PER_SESSION} returns")
print(f"Flags per jump-free session: {null_flags_per_session:.2f}")
print(
    f"Jump-free sessions with at least one flag: {null_family_wise_rate:.1%} "
    f"(target α = {JUMP_ALPHA:.0%})"
)
print(
    f"Real-data jumps per symbol-day above the jump-free rate: "
    f"{jumps_per_symbol_day - null_flags_per_session:.2f} of {jumps_per_symbol_day:.2f}"
)

# %% [markdown]
# 在这个窗口下，无跳跃时段中至少被误报一次的比例高于目标 `JUMP_ALPHA`。要解读真实数据中的标记**次数**，则要用相同单位比较：从每只股票每个交易日的平均标记数中，减去模拟中每个无跳跃时段的平均标记数。差值表示超过模拟基准的标记数，不能直接当作真实跳跃次数。用同一规则比较标的、日期和日内时段仍有意义。延长窗口能减少误报，代价是每个交易时段开头有更多 bar 无法检验。

# %% [markdown]
# <a id="4-how-often-do-jumps-fire-and-how-big-are-they"></a>
#
# ## 4. 跳跃出现的频率与幅度
#
# 下面按股票和交易日统计被标记的 bar 数量。被标记 bar 的对数收益符号区分了向上和向下的价格变动。要判断预定新闻发布日是否出现更多标记，还需将这些计数与新闻日历对齐；本例没有做这项分组比较。

# %%
daily_jump_counts = (
    flagged.group_by(["symbol", "date"]).agg(
        jump_count=pl.col("is_jump").sum(),
        signed_jump_var=pl.when(pl.col("is_jump"))
        .then(pl.col("log_return") ** 2 * pl.col("log_return").sign())
        .otherwise(0.0)
        .sum(),
    )
).join(
    daily.select("symbol", "date", "rv", "bv", "jump_var", "jump_share_rv"), on=["symbol", "date"]
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sym_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for sym, color in zip(SYMBOLS, sym_colors):
    counts = daily_jump_counts.filter(pl.col("symbol") == sym)["jump_count"].to_numpy()
    axes[0].hist(counts, bins=range(0, int(counts.max()) + 2), alpha=0.5, label=sym, color=color)
axes[0].set_xlabel("Lee–Mykland jumps per day (count)")
axes[0].set_ylabel("Trading days")
axes[0].set_title("Lee-Mykland jumps detected per trading day")
axes[0].legend(title="Symbol")

# 每个交易时段的前几根 bar 在窗口填满前尚无局部波动率。
# 因此，这些收益标准化后为 NaN，并在此显式剔除。
all_z_raw = (flagged["log_return"] / flagged["sigma_local"]).to_numpy()
all_z = all_z_raw[np.isfinite(all_z_raw)]
filt = flagged.filter(~pl.col("is_jump"))
filt_z_raw = (filt["log_return"] / filt["sigma_local"]).to_numpy()
filt_z = filt_z_raw[np.isfinite(filt_z_raw)]
qs = np.linspace(0.001, 0.999, 200)
norm_q = norm.ppf(qs)
axes[1].scatter(
    norm_q, np.quantile(all_z, qs), s=10, alpha=0.7, label="All returns", color=COLORS["blue"]
)
axes[1].scatter(
    norm_q, np.quantile(filt_z, qs), s=10, alpha=0.7, label="Jump-filtered", color=COLORS["amber"]
)
axes[1].plot([-4, 4], [-4, 4], ls="--", lw=0.8, color=COLORS["neutral"])
axes[1].set_xlim(-4, 4)
axes[1].set_ylim(-8, 8)
axes[1].set_xlabel("Theoretical quantile, N(0,1) (std. dev.)")
axes[1].set_ylabel("Empirical quantile (std. dev.)")
axes[1].set_title("Standardized returns against the normal, with and without flagged jumps")
axes[1].legend()
show_with_alt(
    fig,
    "Two panels. The left is an overlaid histogram, one series per symbol, of how many jumps were detected per trading day. The right is a quantile-quantile plot of standardized returns against the standard normal, with one series for all returns and another for returns with flagged jumps removed, and a dashed forty-five degree reference line.",
)

# %% [markdown]
# <a id="5-jumps-cluster-in-time-of-day"></a>
#
# ## 5. 跳跃在日内时间上集中出现
#
# 开盘最初几分钟与收盘阶段集中了价格发现：隔夜发布的新闻会在开盘竞价中纳入价格，日末
# 再平衡资金流也会造成剧烈波动。由于在交易时段边界重置，每天前
# `LEE_MYKLAND_K - 1` 根 bar（约 55 分钟）无法检验，因此这里对“前 30 分钟”的检测能力
# 有限。我们报告可检验窗口内的比例，并观察检验可完整覆盖到的临近收盘时段是否出现跳跃率上升。

# %%
tod = flagged.filter(pl.col("is_jump")).with_columns(
    minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute()
)
tod_hist = tod.group_by("minute_of_day").len().sort("minute_of_day")
all_minutes = (
    flagged.with_columns(
        minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
        + pl.col("timestamp").dt.minute()
    )
    .group_by("minute_of_day")
    .len()
    .rename({"len": "all_bars"})
    .sort("minute_of_day")
)
tod_rate = tod_hist.join(all_minutes, on="minute_of_day", how="right").with_columns(
    rate_per_1k=pl.col("len").fill_null(0) / pl.col("all_bars") * 1000
)
share_first_30 = tod.filter(pl.col("minute_of_day") < 9 * 60 + 30 + 30).height / tod.height
share_last_30 = tod.filter(pl.col("minute_of_day") >= 16 * 60 - 30).height / tod.height
print(f"Share of jumps in first 30 min: {share_first_30:.1%}")
print(f"Share of jumps in last 30 min:  {share_last_30:.1%}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(
    tod_rate["minute_of_day"].to_numpy() / 60,
    tod_rate["rate_per_1k"].to_numpy(),
    width=BAR_MINUTES / 60.0,
    edgecolor="none",
    color=COLORS["blue"],
)
ax.set_xlabel("Hour of day (ET)")
ax.set_ylabel("Jumps per 1,000 bars")
ax.set_title("Jump rate by time of day")
ax.axvspan(9.5, 10.0, alpha=0.12, color=COLORS["neutral"])
ax.axvspan(15.5, 16.0, alpha=0.12, color=COLORS["neutral"])
show_with_alt(
    fig,
    "A chart of the rate at which jumps are detected against time of day across the trading session.",
)

# %% [markdown]
# <a id="6-variance-decomposition-over-the-year"></a>
#
# ## 6. 全年方差分解
#
# 将连续方差分量（双幂变差）与跳跃方差分量按时间堆叠后可以看到，跳跃贡献具有阶段性：
# 多数交易日的跳跃方差较小或为零，在财报、宏观经济数据发布和压力期附近则成簇出现。

# %%
fig, ax = plt.subplots(figsize=(11, 4))
focus = daily.filter(pl.col("symbol") == SYMBOLS[0]).sort("date").to_pandas()
ax.fill_between(
    focus["date"], 0, focus["bv"], alpha=0.7, color=COLORS["neutral"], label="Continuous (BV)"
)
ax.fill_between(
    focus["date"],
    focus["bv"],
    focus["bv"] + focus["jump_var"],
    alpha=0.85,
    color=COLORS["amber"],
    label="Jump variance (RV − BV)",
)
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Daily realized variance (sum of squared log returns)")
ax.set_title(f"{SYMBOLS[0]}: daily jump and diffusive variance over time")
ax.legend()
show_with_alt(
    fig,
    "Two series over time for one symbol: the daily variance attributed to jumps and the daily variance attributed to continuous diffusion, on the same axis.",
)

# %% [markdown]
# <a id="7-why-the-local-volatility-adjustment-matters"></a>
#
# ## 7. 为什么局部波动率调整很重要
#
# 简单规则在 $|r_i / \hat\sigma_d| > 4$ 时标记 bar，其中 $\hat\sigma_d$ 是单一日度波动率。
# 这种方法忽略日内波动率形态和缓慢变化的市场状态。与 Lee–Mykland 相比，它会在平静交易日
# 过度识别，因为日度 $\hat\sigma_d$ 较小，略高的 bar 也会超过固定的 $4\hat\sigma_d$ 阈值；
# 在高波动交易日又会识别不足，因为日度 $\hat\sigma_d$ 被待识别的大幅波动本身抬高，导致
# 较大的 bar 也无法超过 $4\hat\sigma_d$。

# %%
daily_sigma = returns.group_by(["symbol", "date"]).agg(daily_std=pl.col("log_return").std())
naive = (
    returns.join(daily_sigma, on=["symbol", "date"])
    .with_columns(naive_z=pl.col("log_return") / pl.col("daily_std"))
    .with_columns(naive_jump=pl.col("naive_z").abs() > NAIVE_Z_THRESHOLD)
)
comparison = (
    flagged.join(naive.select("symbol", "timestamp", "naive_jump"), on=["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        lm_jumps=pl.col("is_jump").sum(),
        naive_jumps=pl.col("naive_jump").sum(),
        both=(pl.col("is_jump") & pl.col("naive_jump")).sum(),
        lm_only=(pl.col("is_jump") & ~pl.col("naive_jump")).sum(),
        naive_only=(~pl.col("is_jump") & pl.col("naive_jump")).sum(),
    )
    .sort("symbol")
)

# %% [markdown]
# 将每个标的的标记结果分成三组：两种规则都判为跳跃的 bar；只有 Lee–Mykland 判为跳跃的 bar（朴素规则漏掉的 bar，
# 多发生在高波动日，此时被抬高的日度 $\hat\sigma_d$ 会掩盖真实跳跃）；以及只有朴素规则标记的 bar（平静日较小的日度
# $\hat\sigma_d$ 会使普通 bar 显得极端，导致误报）。任一方向上的分歧若很大，都说明固定阈值规则不能安全替代该检验。

# %%
syms = comparison["symbol"].to_list()
x = np.arange(len(syms))
w = 0.26
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - w, comparison["both"].to_numpy(), w, color=COLORS["blue"], label="Both agree")
ax.bar(x, comparison["lm_only"].to_numpy(), w, color=COLORS["amber"], label="Lee–Mykland only")
ax.bar(x + w, comparison["naive_only"].to_numpy(), w, color=COLORS["copper"], label="Naive only")
ax.set_xticks(x)
ax.set_xticklabels(syms)
ax.set_xlabel("Symbol")
ax.set_ylabel("Flagged bars (count)")
ax.set_title("Bars flagged by a fixed return threshold against Lee-Mykland")
ax.legend()
show_with_alt(
    fig,
    "A comparison of which bars two rules flag as jumps: a fixed return threshold and the Lee-Mykland test, showing where they agree and where each fires alone.",
)

# %% [markdown]
# <a id="8-materialize-the-jump-feature-panel"></a>
#
# ## 8. 生成跳跃特征面板
#
# 输出结果是按标的和交易日组织的数据框，包含下游章节直接使用的特征：跳跃次数、带符号的
# 跳跃方差，以及跳跃方差占总已实现方差的比例。这些特征可以直接连接到第 7 至 8 章的 bar 级
# 特征面板。

# %%
features = daily_jump_counts.select(
    "symbol",
    "date",
    "jump_count",
    "signed_jump_var",
    pl.col("jump_var").alias("jump_variance"),
    pl.col("jump_share_rv").alias("jump_share"),
    pl.col("rv").alias("rv_total"),
    pl.col("bv").alias("continuous_variance"),
).sort(["symbol", "date"])
features.write_parquet(OUTPUT_DIR / "daily_jump_features.parquet")
print(
    f"Wrote {features.height:,} rows to {display_path(OUTPUT_DIR / 'daily_jump_features.parquet')}"
)
features.head(10)

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 小结
#
# - 已实现方差会吸收跳跃，因此高估扩散风险。双幂变差提供对跳跃稳健的连续方差估计，两者之差可用来衡量跳跃贡献。
# - Lee–Mykland 检验能适应时变波动率，因此比固定阈值规则更适合跨市场状态比较。窗口取 12 根 bar 时，无跳跃时段至少被误报一次的比例远高于渐近阈值的目标 `JUMP_ALPHA`。这个比例衡量整段误报的概率；第 3 节在比较标记次数时，用的是无跳跃时段的平均标记数。
# - 在可检验的日内区间中，Lee–Mykland 跳跃率在临近收盘时明显上升。每个时段开头的 `LEE_MYKLAND_K - 1` 根 bar 无法直接检验。各窗口的占比见 §5。此处没有按预定新闻发布日分组；§6 的日度方差分解显示跳跃贡献有时集中出现，但没有与外部新闻日历对齐。
# - 上面写出的日度特征可用于第 7 章的跳跃条件标签与事件时间采样，以及第 8 章的波动率状态特征和特征分层。

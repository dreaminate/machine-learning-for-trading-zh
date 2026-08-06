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
# # 日内收益的价格跳跃检测
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 日内已实现方差混合了两个不同过程：一是由小幅订单流创新持续到达所驱动的连续扩散分量，
# 二是由新闻、预定公告和大宗交易驱动的离散跳跃分量。本 Notebook 使用 AlgoSeek
# NASDAQ-100 分钟 bar 分离这两个分量：以 bipower variation（Barndorff-Nielsen and
# Shephard, 2004）估计连续分量，并以 Lee–Mykland（2008）非参数检验确定单个跳跃的时间。
# 得到的日度特征包括 jump count、signed jump variance，以及 jump variance 占 realized
# variance 的比例，可直接用于第 7 章的标签条件逻辑和第 8 章的波动率 regime 特征。
#
# ## 学习目标
#
# - 使用 bipower variation 将日度 realized variance 分解为连续分量与跳跃分量；
# - 应用 Lee–Mykland 检验，以不泄露信息且考虑多重检验的临界值标记单个跳跃；
# - 量化跳跃在日内时间和整个交易年度中的集中程度；
# - 说明朴素的 $|z|>k$ 阈值为何在低波动状态下过度检测、在高波动状态下检测不足；
# - 生成可直接用于下游特征工程的按标的、按日 jump feature panel。
#
# ## 对应章节
#
# 第 3.5 节“日内收益的价格跳跃检测”。
#
# ## 前置条件
#
# - AlgoSeek TAQ 分钟 bar 位于
#   `data/equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet`
#   （Hive 分区），通过 `load_nasdaq100_bars` 加载；
# - 配套内容：`13_algoseek_minute_bars_eda`，用于了解原始 bar 的微观结构 schema。

# %%
"""在 AlgoSeek 分钟 bar 上实现 Lee–Mykland 跳跃检测。"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import math

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_nasdaq100_bars
from utils.paths import get_output_dir

# %% tags=["parameters"]
# AlgoSeek 保留历史 ticker。Meta 在 2020 年使用 FB，2022 年才改为 META；
# 因此在本日期窗口请求 META 会返回空数据。
SYMBOLS = ["AMD", "AMZN", "FB"]
START_DATE = "2020-01-01"
END_DATE = "2020-12-31"
BAR_MINUTES = 5  # Bar 频率，单位为分钟。
LEE_MYKLAND_K = 12  # 交易日内局部波动率窗口，5 分钟 bar 下约为 60 分钟。
JUMP_ALPHA = 0.01  # 每个 symbol-day 极值检验的名义显著性水平。
NAIVE_Z_THRESHOLD = 4.0  # 对照规则：|return / 当日标准差| > 4。

# %%
OUTPUT_DIR = get_output_dir(3, "jump_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Bipower variation 常数：若 Z~N(0,1)，则 E[|Z|]=sqrt(2/pi)。
MU1 = math.sqrt(2.0 / math.pi)
BARS_PER_DAY = (16 - 9.5) * 60 // BAR_MINUTES  # RTH 下 5 分钟 bar 理论上为 78 根。

# %% [markdown]
# ## 1. 加载分钟 bar 并计算对数收益
#
# 我们将样本限制在美国东部时间 09:30–16:00 的正常交易时段，避免扩展交易时段的陈旧报价
# 干扰 bipower variation 与 Lee–Mykland 检验所依赖的扩散假设。对数收益按 symbol-day
# 分别计算，以免跨越隔夜缺口；隔夜缺口表现得像跳跃，但不是日内推断的研究对象。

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
# ## 2. Realized variance 与 bipower variation
#
# 对交易日 $d$ 的 $n$ 个日内对数收益 $r_1, \dots, r_n$，realized variance 为
# $$\mathrm{RV}_d = \sum_{i=1}^{n} r_i^2,$$
# 它是总二次变差的一致估计量，包括连续分量和跳跃平方。Bipower variation 为
# $$\mathrm{BV}_d = \mu_1^{-2} \sum_{i=2}^{n} |r_i| \, |r_{i-1}|, \qquad \mu_1 = \sqrt{2/\pi},$$
# 它对跳跃具有稳健性：单个较大的 $|r_i|$ 会乘以相邻的较小收益，因此贡献可以忽略。
# 所以，$\max(\mathrm{RV}_d-\mathrm{BV}_d,0)$ 可以估计交易日 $d$ 中由跳跃造成的方差。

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
daily.describe()

# %% [markdown]
# 年化后，BV 给出每个标的的连续波动率下限；jump-variance share 则量化总年度已实现方差中，
# 有多少来自离散跳跃而不是扩散过程。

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
)
annual_summary

# %% [markdown]
# ## 3. Lee–Mykland 跳跃检验
#
# Lee and Mykland（2008）构造了一项可将跳跃定位到具体 bar 的检验。对一个包含 $n$ 根
# bar 的交易时段，其中第 $i$ 根 bar 的标准化统计量为
# $$L_i = \frac{r_i}{\hat\sigma_i}, \qquad
#   \hat\sigma_i^2 = \frac{1}{K-2}\sum_{j=i-K+2}^{i-1} |r_j|\,|r_{j-1}|,$$
# 其中，$\hat\sigma_i$ 是用同一交易时段内此前 $K$ 个收益构造的局部 bipower volatility。
# 它能够适应缓慢变化的日内波动率状态，并对要检测的跳跃保持稳健。按交易时段构造窗口，
# 可以避免跨越隔夜缺口；隔夜缺口本身表现得像跳跃，会污染每天前 $K$ 根 bar 的局部波动率
# 分母。代价是每个交易时段的前 $K-1$ 根 bar 无法直接检验。
#
# 在第 $i$ 根 bar 无跳跃的原假设和连续扩散备择假设下，日内交易时段的
# $\max_i |L_i|$ 收敛到 Gumbel 分布。显著性水平 $\alpha$ 下的拒绝规则为
# $$|L_i| > S_n \beta^*(\alpha) + C_n, \qquad
#   C_n = \frac{(2\log n)^{1/2}}{\mu_1} - \frac{\log\pi + \log\log n}{2\mu_1 (2\log n)^{1/2}}, \;
#   S_n = \frac{1}{\mu_1 (2\log n)^{1/2}},$$
# 其中 $\beta^*(\alpha)=-\log(-\log(1-\alpha))$。多重检验负担由依赖 $n$ 的常数吸收，
# 而不是使用临时设定的 Bonferroni 校正。Lee and Mykland 建议 $K \approx \sqrt n$；对每天
# 78 根 5 分钟 bar，约为 9。这里使用 $K=12$，窗口略为保守。


# %%
def gumbel_threshold(n: int, alpha: float) -> float:
    """计算每个 session 含 n 根 bar、显著性水平为 alpha 时的 Lee–Mykland 临界值。"""
    c_n = (np.sqrt(2 * np.log(n)) / MU1) - (np.log(np.pi) + np.log(np.log(n))) / (
        2 * MU1 * np.sqrt(2 * np.log(n))
    )
    s_n = 1.0 / (MU1 * np.sqrt(2 * np.log(n)))
    beta_star = -np.log(-np.log(1 - alpha))
    return s_n * beta_star + c_n


def lee_mykland_jumps_session(rets: pl.DataFrame, k: int, threshold: float) -> pl.DataFrame:
    """按 ``(symbol, date)`` 应用 Lee–Mykland（2008）检验，使 K-2 个乘积项组成的
    rolling window 只使用同一 session 内的 bar。

    返回输入 DataFrame，并附加 ``L_stat``、``sigma_local``、``is_jump`` 三列。
    每个 session 的前 K-1 根 bar 尚无足够 session 内历史，因此 ``sigma_local`` 为 NaN，
    ``is_jump=False``。
    """
    sessions: list[pl.DataFrame] = []
    for (_sym, _date), session in rets.group_by(["symbol", "date"], maintain_order=True):
        r = session["log_return"].to_numpy()
        n_obs = r.shape[0]
        sigma_hat = np.full(n_obs, np.nan)
        if n_obs >= k:
            abs_r = np.abs(r)
            # 同一 session 内，j=1..n_obs-1 时，pair_prod[j]=|r_j|*|r_{j-1}|
            pair_prod = abs_r[1:] * abs_r[:-1]
            ps_cum = np.concatenate(([0.0], np.cumsum(pair_prod)))
            # 对 bar i（i>=k-1，索引从 0 开始），窗口使用 pair_prod[i-k+1 .. i-2]，
            # 即在 bar i-1 结束的 k-2 个项。首个可检验 bar 的索引为 k-1，因此每个 session
            # 恰有前 K-1 根 bar 的 sigma_local 为 NaN。
            idx = np.arange(k - 1, n_obs)
            sigma_sq = (ps_cum[idx - 1] - ps_cum[idx - k + 1]) / (k - 2)
            sigma_hat[idx] = np.sqrt(np.maximum(sigma_sq, 0.0))
        # sigma_local 为 NaN 时，L 也为 NaN，比较结果自然为 False，无需显式 guard。
        L = r / sigma_hat
        sessions.append(
            session.with_columns(
                L_stat=pl.Series(L),
                sigma_local=pl.Series(sigma_hat),
                is_jump=pl.Series(np.abs(L) > threshold),
            )
        )
    return pl.concat(sessions)


# %%
# 多重检验常数取决于每个 session 的 bar 数；在全部 ``(symbol, date)`` group 上统一
# 计算一次，使每根 bar 都使用相同阈值。
n_per_session = returns.group_by(["symbol", "date"]).len()["len"].to_numpy()
N_PER_SESSION = int(np.median(n_per_session))
threshold_used = gumbel_threshold(N_PER_SESSION, JUMP_ALPHA)
flagged = lee_mykland_jumps_session(returns, k=LEE_MYKLAND_K, threshold=threshold_used)
jumps = flagged.filter(pl.col("is_jump"))
print(f"Bars per session (median): {N_PER_SESSION}")
print(f"Lee–Mykland critical value at α={JUMP_ALPHA}: {threshold_used:.3f}")
print(f"Jumps flagged: {jumps.height:,} across {flagged['symbol'].n_unique()} symbols")
print(
    f"Jumps per symbol-day: {jumps.height / max(1, flagged.group_by(['symbol', 'date']).len().height):.2f}"
)

# %% [markdown]
# ## 4. 跳跃出现的频率与幅度
#
# 每个 symbol-day 通常会出现少量检验拒绝；有预定新闻的交易日会明显更集中。底层对数收益
# 的带符号幅度可以区分向上意外与向下意外。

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
print(daily_jump_counts.describe())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for sym in SYMBOLS:
    counts = daily_jump_counts.filter(pl.col("symbol") == sym)["jump_count"].to_numpy()
    axes[0].hist(counts, bins=range(0, int(counts.max()) + 2), alpha=0.5, label=sym)
axes[0].set_xlabel("Lee–Mykland jumps per day")
axes[0].set_ylabel("Trading days")
axes[0].set_title("Daily jump-count distribution")
axes[0].legend()

# 标准化收益 Q-Q 图：比较全部观测与过滤 jump 后的观测。每个 session 的前
# LEE_MYKLAND_K-1 根 bar 尚无 session 内窗口，sigma_local 为 NaN，因此除法结果为 NaN；
# 此处显式过滤。
all_z_raw = (flagged["log_return"] / flagged["sigma_local"]).to_numpy()
all_z = all_z_raw[np.isfinite(all_z_raw)]
filt = flagged.filter(~pl.col("is_jump"))
filt_z_raw = (filt["log_return"] / filt["sigma_local"]).to_numpy()
filt_z = filt_z_raw[np.isfinite(filt_z_raw)]
qs = np.linspace(0.001, 0.999, 200)
from scipy.stats import norm  # noqa: PLC0415

norm_q = norm.ppf(qs)
axes[1].scatter(norm_q, np.quantile(all_z, qs), s=10, alpha=0.7, label="All returns")
axes[1].scatter(norm_q, np.quantile(filt_z, qs), s=10, alpha=0.7, label="Jump-filtered")
axes[1].plot([-4, 4], [-4, 4], "k--", lw=0.8)
axes[1].set_xlim(-4, 4)
axes[1].set_ylim(-8, 8)
axes[1].set_xlabel("Theoretical quantile (N(0,1))")
axes[1].set_ylabel("Empirical quantile")
axes[1].set_title("Standardized-return Q-Q: jumps cause the tail")
axes[1].legend()
fig.tight_layout()
fig.show()

# %% [markdown]
# ## 5. 跳跃在日内时间上集中出现
#
# 开盘最初几分钟与收盘阶段集中了价格发现：隔夜发布的新闻会在开盘竞价中纳入价格，日末
# 再平衡资金流也会造成剧烈波动。由于在交易时段边界重置，每天前
# `LEE_MYKLAND_K - 1` 根 bar（约 55 分钟）无法检验，因此这里对“前 30 分钟”的检测能力
# 有限。我们报告可检验窗口内的比例，并寻找检验能够完整观察到的收盘前上升。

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
)
ax.set_xlabel("Hour of day (ET)")
ax.set_ylabel("Jumps per 1,000 bars")
ax.set_title("Lee–Mykland jump rate by time of day")
ax.axvspan(9.5, 10.0, alpha=0.1, color="grey")
ax.axvspan(15.5, 16.0, alpha=0.1, color="grey")
fig.tight_layout()
fig.show()

# %% [markdown]
# ## 6. 全年方差分解
#
# 将连续方差分量（bipower）与跳跃方差分量按时间堆叠后可以看到，跳跃贡献具有阶段性：
# 多数交易日的跳跃方差较小或为零，在财报、宏观经济数据发布和压力期附近则成簇出现。

# %%
fig, ax = plt.subplots(figsize=(11, 4))
focus = daily.filter(pl.col("symbol") == SYMBOLS[0]).sort("date").to_pandas()
ax.fill_between(focus["date"], 0, focus["bv"], alpha=0.6, label="Continuous (BV)")
ax.fill_between(
    focus["date"],
    focus["bv"],
    focus["bv"] + focus["jump_var"],
    alpha=0.7,
    label="Jump variance (RV − BV)",
)
ax.set_xlabel("Date")
ax.set_ylabel("Daily realized variance (log returns)")
ax.set_title(f"{SYMBOLS[0]}: continuous and jump components of daily RV")
ax.legend()
fig.tight_layout()
fig.show()

# %% [markdown]
# ## 7. 为什么局部波动率调整很重要
#
# 简单规则在 $|r_i / \hat\sigma_d| > 4$ 时标记 bar，其中 $\hat\sigma_d$ 是单一日度波动率。
# 这种方法忽略日内波动率形态和缓慢 regime 变化。与 Lee-Mykland 相比，它会在平静交易日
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
)
comparison

# %% [markdown]
# ## 8. 输出 jump feature panel
#
# 输出结果是按标的、按日组织的数据框，包含下游章节直接使用的特征：jump count、signed
# jump variance，以及 jump variance 占总 realized variance 的比例。这些特征可以直接连接到
# 第 7 至 8 章的 bar 级特征面板。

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
print(f"Wrote {features.height:,} rows to {OUTPUT_DIR / 'daily_jump_features.parquet'}")
features.head(10)

# %% [markdown]
# ## 小结
#
# - 已实现方差会吸收跳跃，因此高估扩散风险；双幂变差提供对跳跃稳健的连续方差估计，
#   两者之差则度量跳跃贡献。
# - Lee-Mykland 检验在期望意义上每天触发经过多重检验校正的跳跃数量，并适应时变波动率，
#   因而比固定阈值规则更适合跨 regime 比较。
# - Lee-Mykland 跳跃率的日内分布，在可检验窗口内显示出明显的收盘前上升。每个交易时段
#   前 `LEE_MYKLAND_K - 1` 个 bar 不能直接检验；各窗口比例见 §5 的打印结果。本 Notebook
#   不对计划内新闻日作条件分析；§6 的日度方差分解显示跳跃贡献具有阶段性，但没有与外部
#   新闻日历对齐。
# - 上面写出的日度特征可接入第 7 章的 jump-conditional label 与事件时间采样，以及第 8 章的
#   波动率 regime 特征和特征分层。

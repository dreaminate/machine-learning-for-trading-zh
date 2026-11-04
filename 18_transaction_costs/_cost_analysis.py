"""第18章 notebook 和案例研究 costs.py 共用的交易成本分析。

提供：
- corwin_schultz_spread()：高低价点差估计器（Corwin & Schultz 2012）
- roll_spread()：序列协方差点差估计器（Roll 1984）
- compute_adv()：日均成交量的滚动平均值
- compute_adv_usd()：日均美元成交量的滚动平均值
- calibrate_sqrt_impact()：拟合 η，Impact = σ·η·√(Q/V)
- estimate_kyle_lambda()：线性价格冲击系数 ΔP = λQ
- estimate_capacity()：根据冲击系数和 alpha 估计最大 AUM
- breakeven_alpha()：根据换手率和成本计算所需毛 alpha
- get_fee_schedule()：编码后的交易所费率表

所有函数均作用于 Polars Series/DataFrames。
"""

from __future__ import annotations

import numpy as np
import polars as pl

# =============================================================================
# 点差估计
# =============================================================================


def corwin_schultz_spread(
    high: pl.Series | pl.Expr,
    low: pl.Series | pl.Expr,
    window: int = 1,
) -> pl.Series | pl.Expr:
    """Corwin-Schultz（2012）高低价点差估计器。

    根据日最高价和最低价估计买卖价差，依据是日最高价通常出现在卖价处，
    日最低价通常出现在买价处。

    两期估计器使用：
        β = E[ln(H/L)²]  连续两个单期对数区间平方和的期望
        γ = ln(H₂/L₂)²   其中 H₂、L₂ 分别为两期最高价和最低价
        α = (√2β - √β) / (3 - 2√2) - √(γ / (3 - 2√2))

    点差 S = 2(eᵅ - 1) / (1 + eᵅ)

    参数：
        high：最高价（Series 或 Expr）
        low：最低价（Series 或 Expr）
        window：用于计算 β 平均值的滚动窗口（默认1，表示原始估计器）

    返回值：
        以比例表示的估计点差（非基点）。负值会截断为0。
    """
    ln_hl = (high / low).log()
    ln_hl_sq = ln_hl**2

    # β：连续两个单期对数区间平方和的平均值。
    beta = ln_hl_sq + ln_hl_sq.shift(1)

    # γ：两期最高价与最低价对数区间的平方。
    high_2 = high.rolling_max(2)
    low_2 = low.rolling_min(2)
    gamma = (high_2 / low_2).log() ** 2

    if window > 1:
        beta = beta.rolling_mean(window)
        gamma = gamma.rolling_mean(window)

    # α 系数。
    denom = 3 - 2 * np.sqrt(2)  # ≈ 0.1716

    alpha = (((2 * beta).sqrt() - beta.sqrt()) / denom) - (gamma / denom).sqrt()

    # Spread = 2(eᵅ - 1) / (1 + eᵅ)
    exp_alpha = alpha.exp()
    spread = 2 * (exp_alpha - 1) / (1 + exp_alpha)

    # 将负值截断为零。
    return spread.clip(lower_bound=0)


def roll_spread(close: pl.Series | pl.Expr, window: int = 20) -> pl.Series | pl.Expr:
    """Roll（1984）序列协方差点差估计器。

    若买卖价反弹是收益序列相关性的主要来源，则：Spread = 2√(-Cov(Δpₜ, Δpₜ₋₁))

    仅当自协方差为负时有定义（有效市场条件）。

    参数：
        close：收盘价
        window：估计协方差的滚动窗口

    返回值：
        以比例表示的估计点差。cov > 0 时返回0。
    """
    ret = close.pct_change()
    ret_lag = ret.shift(1)

    # 滚动协方差：Cov(rₜ, rₜ₋₁)。
    # 使用公式：Cov(X,Y) = E[XY] - E[X]E[Y]
    cov = (ret * ret_lag).rolling_mean(window) - ret.rolling_mean(window) * ret_lag.rolling_mean(
        window
    )

    # 当 cov < 0 时，Spread = 2 * sqrt(-cov)；否则为0。
    neg_cov = (-cov).clip(lower_bound=0)
    return 2 * neg_cov.sqrt()


# =============================================================================
# 成交量与价格冲击
# =============================================================================


def compute_adv(volume: pl.Series | pl.Expr, window: int = 20) -> pl.Series | pl.Expr:
    """日均成交量（股/合约）的滚动平均值。"""
    return volume.rolling_mean(window)


def compute_adv_usd(
    volume: pl.Series | pl.Expr,
    close: pl.Series | pl.Expr,
    window: int = 20,
) -> pl.Series | pl.Expr:
    """日均美元成交量的滚动平均值。"""
    return (volume * close).rolling_mean(window)


def calibrate_sqrt_impact(
    returns: np.ndarray,
    volume: np.ndarray,
    sigma: np.ndarray,
    adv: np.ndarray,
    *,
    min_adv: float = 1e3,
) -> dict:
    """校准平方根价格冲击模型中的 η：|r| = σ · η · √(V/ADV)。

    使用 OLS 回归，以 √(V/ADV) 为自变量、|r|/σ 为因变量，估计 η。

    参数：
        returns：日收益
        volume：日成交量
        sigma：滚动波动率（频率与收益相同）
        adv：日均成交量
        min_adv：ADV 最低筛选阈值，避免除以接近零的数

    返回值：
        包含 eta、r_squared、std_err、n_obs 键的 dict
    """
    from sklearn.linear_model import LinearRegression

    # 筛选有效观测值。
    mask = (
        np.isfinite(returns)
        & np.isfinite(volume)
        & np.isfinite(sigma)
        & np.isfinite(adv)
        & (sigma > 0)
        & (adv > min_adv)
    )
    r = np.abs(returns[mask])
    s = sigma[mask]
    v = volume[mask]
    a = adv[mask]

    if len(r) < 30:
        return {"eta": np.nan, "r_squared": np.nan, "std_err": np.nan, "n_obs": len(r)}

    # y = |r| / σ,  x = √(V / ADV)
    y = r / s
    x = np.sqrt(v / a).reshape(-1, 1)

    reg = LinearRegression(fit_intercept=False)
    reg.fit(x, y)

    y_pred = reg.predict(x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    n = len(y)
    std_err = np.sqrt(ss_res / (n - 1)) / np.sqrt(np.sum(x**2)) if n > 1 else np.nan

    return {
        "eta": float(reg.coef_[0]),
        "r_squared": float(r_squared),
        "std_err": float(std_err),
        "n_obs": n,
    }


def estimate_kyle_lambda(
    price_changes: np.ndarray,
    signed_volume: np.ndarray,
) -> dict:
    """估计 Kyle lambda：ΔP = λ · Q + ε。

    使用 HuberRegressor 提高对离群值的稳健性。

    参数：
        price_changes：价格变化（ΔP）
        signed_volume：带符号订单流（Q，正值表示买方发起）

    返回值：
        包含 lambda_、r_squared、std_err、n_obs 键的 dict
    """
    from sklearn.linear_model import HuberRegressor

    mask = np.isfinite(price_changes) & np.isfinite(signed_volume) & (signed_volume != 0)
    dp = price_changes[mask]
    sv = signed_volume[mask].reshape(-1, 1)

    if len(dp) < 30:
        return {"lambda_": np.nan, "r_squared": np.nan, "std_err": np.nan, "n_obs": len(dp)}

    reg = HuberRegressor(fit_intercept=True)
    reg.fit(sv, dp)

    y_pred = reg.predict(sv)
    ss_res = np.sum((dp - y_pred) ** 2)
    ss_tot = np.sum((dp - dp.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    n = len(dp)
    std_err = (
        np.sqrt(ss_res / (n - 2)) / np.sqrt(np.sum((sv - sv.mean()) ** 2)) if n > 2 else np.nan
    )

    return {
        "lambda_": float(reg.coef_[0]),
        "r_squared": float(r_squared),
        "std_err": float(std_err),
        "n_obs": n,
    }


# =============================================================================
# 容量与盈亏平衡
# =============================================================================


def estimate_capacity(
    adv_usd: float,
    impact_coeff: float,
    gross_alpha_bps: float,
    turnover: float = 1.0,
    max_participation: float = 0.01,
) -> dict:
    """估计策略容量（最大 AUM）。

    当市场冲击吞噬毛 alpha 时，策略容量达到上限。
    最大 AUM 对应的净 alpha ≈ 0。

    使用：Impact_bps ≈ impact_coeff * 10_000 * √(trade_$ / ADV_$)
    其中 trade_$ = AUM * turnover * max_participation

    参数：
        adv_usd：该投资范围的日均美元成交量
        impact_coeff：平方根价格冲击模型中经校准的 η
        gross_alpha_bps：每次再平衡的预期毛 alpha（基点）
        turnover：每次再平衡的单边换手率（比例）
        max_participation：最大成交量参与率

    返回值：
        包含 max_aum_usd、breakeven_participation、impact_at_max_bps 的 dict
    """
    if impact_coeff <= 0 or gross_alpha_bps <= 0 or adv_usd <= 0:
        return {"max_aum_usd": 0.0, "breakeven_participation": 0.0, "impact_at_max_bps": 0.0}

    # 求解：gross_alpha_bps = impact_coeff * 10_000 * sqrt(participation)
    # => participation = (gross_alpha_bps / (impact_coeff * 10_000))²
    breakeven_participation = (gross_alpha_bps / (impact_coeff * 10_000)) ** 2
    breakeven_participation = min(breakeven_participation, max_participation)

    # AUM = participation * ADV / turnover
    max_aum = breakeven_participation * adv_usd / max(turnover, 1e-6)

    impact_at_max = impact_coeff * 10_000 * np.sqrt(breakeven_participation)

    return {
        "max_aum_usd": float(max_aum),
        "breakeven_participation": float(breakeven_participation),
        "impact_at_max_bps": float(impact_at_max),
    }


def breakeven_alpha(turnover: float, cost_bps: float) -> float:
    """扣除成本后达到盈亏平衡所需的毛 alpha（小数）。

    参数：
        turnover：单边年化换手率（例如，月度再平衡时为12）
        cost_bps：往返成本（基点）

    返回值：
        以小数表示的年度毛 alpha（例如，0.01 = 1%）
    """
    return turnover * cost_bps / 10_000


# =============================================================================
# 费率表
# =============================================================================

FEE_SCHEDULES = {
    "us_equities": {
        "name": "US Equities (IB Pro)",
        "commission_per_share": 0.005,
        "min_commission": 1.00,
        "sec_fee_per_million": 27.80,
        "finra_taf_per_share": 0.000166,
        "exchange_rebate_per_share": -0.002,  # 做市返佣
        "exchange_fee_per_share": 0.003,  # 吃单费用
        "notes": "IB Pro tiered pricing. SEC/FINRA fees on sells only.",
    },
    "etfs": {
        "name": "ETFs (IB Pro)",
        "commission_per_share": 0.005,
        "min_commission": 1.00,
        "sec_fee_per_million": 27.80,
        "notes": "Same as equities. Commission-free at some brokers.",
    },
    "crypto_perps": {
        "name": "Crypto Perpetuals (Binance)",
        "taker_bps": 4.0,
        "maker_bps": 2.0,
        "funding_rate_note": "8h funding rate (not a trading cost)",
        "notes": "Binance USDT-M futures. VIP tiers reduce fees.",
    },
    "cme_futures": {
        "name": "CME Futures",
        "commission_per_contract": 2.00,
        "exchange_fee_per_contract": 1.50,
        "nfa_fee_per_contract": 0.02,
        "clearing_fee_per_contract": 0.10,
        "notes": "CME Group all-in costs. Varies by product.",
    },
    "fx_spot": {
        "name": "FX Spot (OANDA-style)",
        "spread_bps_major": 1.5,
        "spread_bps_cross": 4.0,
        "commission_bps": 0.0,
        "swap_points_note": "Overnight roll cost varies by pair and direction",
        "notes": "Spread-only pricing. No separate commission.",
    },
    "sp500_options": {
        "name": "US Equity Options (IB Pro)",
        "commission_per_contract": 0.65,
        "min_commission": 1.00,
        "exchange_fee_per_contract": 0.30,
        "occ_fee_per_contract": 0.055,
        "notes": "Options Clearing Corporation + exchange fees.",
    },
}


def get_fee_schedule(asset_class: str) -> dict:
    """获取某资产类别的编码费率表。

    参数：
        asset_class：以下取值之一：'us_equities'、'etfs'、'crypto_perps'、
            'cme_futures'、'fx_spot'、'sp500_options'

    返回值：
        包含费用组成和备注的 Dict
    """
    if asset_class not in FEE_SCHEDULES:
        available = ", ".join(sorted(FEE_SCHEDULES.keys()))
        raise ValueError(f"Unknown asset class '{asset_class}'. Available: {available}")
    return FEE_SCHEDULES[asset_class]


def standardized_cost_per_100k(asset_class: str, price: float = 50.0) -> dict:
    """估算各资产类别中 $100K 交易的总成本。

    此结果可用于跨资产比较，并以基点返回成本明细。

    参数：
        asset_class：费率表键
        price：代表性单位价格（用于按股收费的费用）

    返回值：
        包含 commission_bps、exchange_bps、total_bps 的 dict
    """
    trade_usd = 100_000
    fees = get_fee_schedule(asset_class)

    if asset_class in ("us_equities", "etfs"):
        shares = trade_usd / price
        commission = max(shares * fees["commission_per_share"], fees["min_commission"])
        exchange = shares * fees.get("exchange_fee_per_share", 0.003)
        sec = (trade_usd / 1e6) * fees.get("sec_fee_per_million", 27.80)
        total = commission + exchange + sec
    elif asset_class == "crypto_perps":
        total = trade_usd * fees["taker_bps"] / 10_000
        commission = total
        exchange = 0
    elif asset_class == "cme_futures":
        # CME 代表性合约：不同产品组合的名义金额中位数约为 $75K
        # （例如 E-mini ES 约 $260K、玉米约 $23K、原油约 $70K、黄金约 $230K）
        contracts = trade_usd / 75_000
        per_contract = (
            fees["commission_per_contract"]
            + fees["exchange_fee_per_contract"]
            + fees["nfa_fee_per_contract"]
            + fees["clearing_fee_per_contract"]
        )
        total = contracts * per_contract
        commission = contracts * fees["commission_per_contract"]
        exchange = total - commission
    elif asset_class == "fx_spot":
        total = trade_usd * fees["spread_bps_major"] / 10_000
        commission = 0
        exchange = total
    elif asset_class == "sp500_options":
        # 假设 ATM 期权权利金为 $5，每份合约对应100股
        contracts = trade_usd / 500  # $5 * 100
        per_contract = (
            fees["commission_per_contract"]
            + fees["exchange_fee_per_contract"]
            + fees["occ_fee_per_contract"]
        )
        total = contracts * per_contract
        commission = contracts * fees["commission_per_contract"]
        exchange = total - commission
    else:
        return {"commission_bps": 0, "exchange_bps": 0, "total_bps": 0}

    total_bps = total / trade_usd * 10_000
    commission_bps = commission / trade_usd * 10_000
    exchange_bps = (total - commission) / trade_usd * 10_000

    return {
        "commission_bps": round(float(commission_bps), 2),
        "exchange_bps": round(float(exchange_bps), 2),
        "total_bps": round(float(total_bps), 2),
    }

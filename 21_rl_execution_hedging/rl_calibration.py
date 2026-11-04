# rl_calibration.py：使用真实数据校准强化学习环境中的市场参数
"""
强化学习环境的市场校准模块

本模块根据真实市场数据拟合金融模型，生成用于模拟的校准参数。强化学习环境应使用
这些参数，而非任意设定的数值。

支持的模型：
- GARCH(1,1)：波动聚类（股票和加密资产中最常见）
- 状态切换：用马尔可夫模型识别价差和深度所处的状态

数据来源：使用本书案例研究中的实际加密资产小时数据。

用法：
    from rl_calibration import CryptoMarketCalibrator

    calibrator = CryptoMarketCalibrator()
    params = calibrator.get_execution_env_params()

    # 在环境中使用：
    env = ExecutionEnv(**params)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

# ML4T 配置
from data import load_crypto_perps


@dataclass
class GARCHParams:
    """根据数据拟合得到的 GARCH(1,1) 参数。"""

    omega: float  # 常数项
    alpha: float  # ARCH 项（对冲击的反应）
    beta: float  # GARCH 项（持久性）
    mu: float  # 平均收益
    unconditional_vol: float  # 无条件波动率

    @property
    def persistence(self) -> float:
        """alpha 与 beta 之和（平稳过程应小于 1）。"""
        return self.alpha + self.beta


@dataclass
class RegimeParams:
    """根据数据拟合得到的状态切换参数。"""

    n_regimes: int
    transition_matrix: np.ndarray  # P(regime_t+1 | regime_t)
    regime_means: dict[str, np.ndarray]  # 各状态下的均值
    regime_stds: dict[str, np.ndarray]  # 各状态下的标准差


@dataclass
class ExecutionEnvParams:
    """ExecutionEnv 的校准参数。"""

    # GARCH 波动率模型
    garch: GARCHParams

    # 状态相关的市场微观结构
    regimes: RegimeParams

    # 价差参数（占价格的比例）
    spread_normal: float
    spread_stressed: float

    # 深度参数（以基础单位计）
    depth_normal: float
    depth_stressed: float

    # 冲击参数
    permanent_impact: float
    temporary_impact: float


class CryptoMarketCalibrator:
    """根据真实加密资产数据校准市场模拟参数。

    此类加载实际加密资产小时数据并拟合模型，为强化学习训练生成符合现实的模拟参数。

    参数
    ----------
    symbol : str, default="BTCUSDT"
        用于校准的加密资产代码

    示例
    -------
    >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
    >>> params = calibrator.get_execution_env_params()
    >>> print(f"GARCH alpha: {params.garch.alpha:.4f}")
    >>> print(f"GARCH beta: {params.garch.beta:.4f}")
    >>> print(f"Unconditional vol: {params.garch.unconditional_vol:.4f}")
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
    ):
        self.symbol = symbol
        self._df: pl.DataFrame | None = None
        self._returns: np.ndarray | None = None

    def load_data(self) -> pl.DataFrame:
        """通过规范加载器读取加密资产 OHLCV 数据。

        返回值
        -------
        pl.DataFrame
            指定资产的小时 OHLCV 数据
        """
        if self._df is not None:
            return self._df

        df = load_crypto_perps(frequency="1h", symbols=[self.symbol])

        if len(df) == 0:
            all_symbols = (
                load_crypto_perps(frequency="1h").select("symbol").unique().to_series().to_list()
            )
            raise ValueError(f"Symbol {self.symbol} not found. Available: {all_symbols[:10]}")

        # 按时间排序
        df = df.sort("timestamp")
        self._df = df

        return df

    def compute_returns(self) -> np.ndarray:
        """根据收盘价计算对数收益。

        返回值
        -------
        np.ndarray
            对数收益（小时数据按每年约 8760 小时年化）
        """
        if self._returns is not None:
            return self._returns

        df = self.load_data()
        close = df["close"].to_numpy()

        # 对数收益
        returns = np.diff(np.log(close))
        self._returns = returns

        return returns

    def fit_garch(self) -> GARCHParams:
        """根据收益拟合 GARCH(1,1) 模型。

        使用 arch 库进行估计。

        返回值
        -------
        GARCHParams
            拟合后的 GARCH 参数
        """
        try:
            from arch import arch_model
        except ImportError:
            # 回退至基于矩的估计
            return self._fit_garch_moments()

        returns = self.compute_returns()

        # 将收益缩放为百分比，以提高数值稳定性
        returns_pct = returns * 100

        # 拟合 GARCH(1,1)
        model = arch_model(
            returns_pct,
            vol="GARCH",
            p=1,
            q=1,
            mean="Constant",
            rescale=True,
        )

        try:
            result = model.fit(disp="off", show_warning=False)

            # 提取参数，并将无条件方差锚定到样本方差，使下游模拟器获得平稳且内部
            # 一致的 GARCH 系数。
            alpha = result.params["alpha[1]"]
            beta = result.params["beta[1]"]
            mu = result.params["mu"] / 100
            uncond_vol = np.std(returns)

            persistence = alpha + beta
            if not np.isfinite(persistence) or persistence >= 0.98:
                target_persistence = 0.98
                if persistence > 0:
                    scale_factor = target_persistence / persistence
                    alpha *= scale_factor
                    beta *= scale_factor
                else:
                    alpha = 0.05
                    beta = 0.93

            omega = max(uncond_vol**2 * (1 - alpha - beta), 1e-12)

        except Exception:
            # 若优化失败则回退至备用方法
            return self._fit_garch_moments()

        return GARCHParams(
            omega=omega,
            alpha=alpha,
            beta=beta,
            mu=mu,
            unconditional_vol=uncond_vol,
        )

    def _fit_garch_moments(self) -> GARCHParams:
        """基于矩的 GARCH 估计（备用方法）。

        使用平方收益的自相关估计参数。

        返回值
        -------
        GARCHParams
            估计得到的参数
        """
        returns = self.compute_returns()

        # 基本统计量
        mu = np.mean(returns)
        var = np.var(returns)
        vol = np.sqrt(var)

        # 用于 GARCH 估计的平方收益
        eps2 = (returns - mu) ** 2

        # 平方收益的自相关
        # rho_1 = Corr(eps2_t, eps2_{t-1}) ≈ alpha(1 + alpha*beta) / (1 - beta^2 - 2*alpha*beta)
        rho_1 = np.corrcoef(eps2[1:], eps2[:-1])[0, 1]

        # 典型的加密资产 GARCH 参数（使用 rho 缩放）
        # 正式估计失败时使用这些近似值
        alpha = min(0.1, max(0.02, rho_1 * 0.3))
        beta = 0.85
        omega = var * (1 - alpha - beta)

        return GARCHParams(
            omega=omega,
            alpha=alpha,
            beta=beta,
            mu=mu,
            unconditional_vol=vol,
        )

    def fit_regimes(
        self,
        n_regimes: int = 2,
        method: Literal["volatility", "hmm"] = "volatility",
    ) -> RegimeParams:
        """根据数据识别市场状态。

        参数
        ----------
        n_regimes : int, default=2
            状态数量（通常为 2：正常/承压）
        method : str, default="volatility"
            识别方法：
            - "volatility"：基于滚动波动率的简单阈值法
            - "hmm"：隐马尔可夫模型（需要 hmmlearn）

        返回值
        -------
        RegimeParams
            状态参数，包括转移概率
        """
        df = self.load_data()
        returns = self.compute_returns()

        # 滚动波动率（小时数据使用 24 小时窗口）
        window = 24
        rolling_vol = np.array(
            [np.std(returns[max(0, i - window) : i + 1]) for i in range(len(returns))]
        )

        if method == "volatility":
            # 基于简单阈值识别市场状态
            vol_threshold = np.percentile(rolling_vol, 75)
            regime = (rolling_vol > vol_threshold).astype(int)

            # 估计转移概率
            transitions = np.zeros((n_regimes, n_regimes))
            for t in range(1, len(regime)):
                transitions[regime[t - 1], regime[t]] += 1

            # 对各行进行归一化
            row_sums = transitions.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # 避免除以零
            transition_matrix = transitions / row_sums

            # 各状态的统计量
            regime_means = {
                "volatility": np.array(
                    [
                        np.mean(rolling_vol[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
                "returns": np.array(
                    [
                        np.mean(returns[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
            }
            regime_stds = {
                "volatility": np.array(
                    [
                        np.std(rolling_vol[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
                "returns": np.array(
                    [
                        np.std(returns[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
            }

        else:
            # 基于 HMM 的方法（需要 hmmlearn）
            try:
                from hmmlearn.hmm import GaussianHMM

                X = rolling_vol.reshape(-1, 1)
                model = GaussianHMM(n_components=n_regimes, n_iter=100)
                model.fit(X)
                regime = model.predict(X)
                transition_matrix = model.transmat_

                regime_means = {
                    "volatility": model.means_.flatten(),
                    "returns": np.array([np.mean(returns[regime == r]) for r in range(n_regimes)]),
                }
                regime_stds = {
                    "volatility": np.sqrt(model.covars_.flatten()),
                    "returns": np.array([np.std(returns[regime == r]) for r in range(n_regimes)]),
                }
            except ImportError:
                # 回退至波动率方法
                return self.fit_regimes(n_regimes, method="volatility")

        return RegimeParams(
            n_regimes=n_regimes,
            transition_matrix=transition_matrix,
            regime_means=regime_means,
            regime_stds=regime_stds,
        )

    def estimate_spread_depth(self) -> tuple[float, float, float, float]:
        """估计价差和深度参数。

        对于加密资产，使用最高价与最低价的区间作为价差代理指标，使用成交量作为深度
        代理指标。

        返回值
        -------
        tuple
            (正常状态价差、承压状态价差、正常状态深度、承压状态深度)
        """
        df = self.load_data()
        returns = self.compute_returns()

        # 使用高低价区间作为价差代理指标（跳过首个观测以与收益对齐）
        # 价差 ≈ (最高价 - 最低价) / 收盘价
        spread_proxy = ((df["high"] - df["low"]) / df["close"]).to_numpy()[1:]

        # 使用成交量作为深度代理指标（与收益对齐，跳过首个观测）
        volume = df["volume"].to_numpy()[1:]

        # 划分状态（简单规则：低波动率为正常，高波动率为承压）
        window = 24
        rolling_vol = np.array(
            [np.std(returns[max(0, i - window) : i + 1]) for i in range(len(returns))]
        )
        vol_threshold = np.percentile(rolling_vol, 75)
        is_stressed = rolling_vol > vol_threshold

        # 现在所有数组长度均相同（len(returns)）
        # 裁剪异常值而非删除，保留序列对齐
        spread_cap = np.percentile(spread_proxy, 99)
        spread_proxy = np.clip(spread_proxy, 0, spread_cap)

        # 各状态的统计量
        spread_normal = float(np.median(spread_proxy[~is_stressed]))
        spread_stressed = float(np.median(spread_proxy[is_stressed]))

        # 深度（按典型成交量归一化）
        depth_normal = float(np.median(volume[~is_stressed]))
        depth_stressed = float(np.median(volume[is_stressed]))

        return spread_normal, spread_stressed, depth_normal, depth_stressed

    def estimate_impact(self) -> tuple[float, float]:
        """估计市场冲击参数。

        使用 Amihud 非流动性比率作为冲击的代理指标。

        返回值
        -------
        tuple
            (永久冲击、暂时冲击)
        """
        df = self.load_data()
        returns = self.compute_returns()
        volume = df["volume"].to_numpy()[1:]  # 与收益对齐

        # Amihud 非流动性指标：|收益| / 成交额
        close = df["close"].to_numpy()[1:]
        dollar_volume = volume * close

        # 避免除以零
        dollar_volume = np.maximum(dollar_volume, 1)

        illiq = np.abs(returns) / dollar_volume
        median_illiq = np.median(illiq)

        # 缩放为较现实的冲击系数
        # 这些系数描述价格变动与交易规模之间的关系
        # 永久冲击：每单位成交量对应的价格变动比例
        # 暂时冲击：即时成交的额外成本
        permanent_impact = float(median_illiq * 1e6)  # 缩放到合理单位
        temporary_impact = float(permanent_impact * 0.1)  # 暂时冲击 < 永久冲击

        # 限制在合理范围内
        permanent_impact = min(0.5, max(0.01, permanent_impact))
        temporary_impact = min(0.1, max(0.001, temporary_impact))

        return permanent_impact, temporary_impact

    def get_execution_env_params(self) -> ExecutionEnvParams:
        """获取 ExecutionEnv 所需的全部校准参数。

        这是主要入口。调用此方法以获取根据真实市场数据校准的参数。

        返回值
        -------
        ExecutionEnvParams
            完整的校准参数集

        示例
        -------
        >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
        >>> params = calibrator.get_execution_env_params()
        >>> env = ExecutionEnv(
        ...     permanent_impact=params.permanent_impact,
        ...     temporary_impact=params.temporary_impact,
        ... )
        """
        garch = self.fit_garch()
        regimes = self.fit_regimes()
        spread_n, spread_s, depth_n, depth_s = self.estimate_spread_depth()
        perm_impact, temp_impact = self.estimate_impact()

        return ExecutionEnvParams(
            garch=garch,
            regimes=regimes,
            spread_normal=spread_n,
            spread_stressed=spread_s,
            depth_normal=depth_n,
            depth_stressed=depth_s,
            permanent_impact=perm_impact,
            temporary_impact=temp_impact,
        )

    def summary(self) -> str:
        """打印校准摘要。"""
        params = self.get_execution_env_params()

        lines = [
            f"=== Calibration Summary: {self.symbol} ===",
            "",
            "GARCH(1,1) Parameters:",
            f"  omega:              {params.garch.omega:.6f}",
            f"  alpha:              {params.garch.alpha:.4f}",
            f"  beta:               {params.garch.beta:.4f}",
            f"  persistence:        {params.garch.persistence:.4f}",
            f"  unconditional vol:  {params.garch.unconditional_vol:.4f} ({params.garch.unconditional_vol * np.sqrt(8760) * 100:.1f}% annual)",
            "",
            "Regime Parameters:",
            f"  P(stay in normal):  {params.regimes.transition_matrix[0, 0]:.3f}",
            f"  P(stay in stressed):{params.regimes.transition_matrix[1, 1]:.3f}",
            f"  vol (normal):       {params.regimes.regime_means['volatility'][0]:.4f}",
            f"  vol (stressed):     {params.regimes.regime_means['volatility'][1]:.4f}",
            "",
            "Spread/Depth:",
            f"  spread (normal):    {params.spread_normal:.4f} ({params.spread_normal * 100:.2f}%)",
            f"  spread (stressed):  {params.spread_stressed:.4f} ({params.spread_stressed * 100:.2f}%)",
            f"  depth (normal):     {params.depth_normal:,.0f}",
            f"  depth (stressed):   {params.depth_stressed:,.0f}",
            "",
            "Impact:",
            f"  permanent:          {params.permanent_impact:.4f}",
            f"  temporary:          {params.temporary_impact:.4f}",
        ]

        return "\n".join(lines)


# 用于快速校准的便捷函数
def get_calibrated_params(symbol: str = "BTCUSDT") -> ExecutionEnvParams:
    """快速获取校准参数。

    参数
    ----------
    symbol : str
        用于校准的加密资产代码

    返回值
    -------
    ExecutionEnvParams
        强化学习环境的校准参数
    """
    calibrator = CryptoMarketCalibrator(symbol)
    return calibrator.get_execution_env_params()


if __name__ == "__main__":
    # 校准示例
    print("Calibrating from BTCUSDT...")
    calibrator = CryptoMarketCalibrator("BTCUSDT")
    print(calibrator.summary())

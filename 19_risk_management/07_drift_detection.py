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
# <a id="feature-drift-detection-for-production-ml-strategies"></a>
#
# # 生产机器学习策略的特征漂移检测
# **Docker 镜像**：`ml4t`
#
# **目的**：通过真实 ETF 动量特征（按平静和压力市场窗口划分）以及真实的加密货币永续合约和溢价指数面板（跨市场状态），介绍 `ml4t.diagnostic.evaluation.drift` 工具集，包括 PSI、Wasserstein 距离、域分类器和统一的 `analyze_drift`；并将结果封装到 `ProductionDriftMonitor` 中，明确设置告警阈值。
#
# **学习目标**：
# 1. 计算总体稳定性指数（PSI），并解读各分箱的分解结果。
# 2. 比较 PSI 与 Wasserstein 距离的解读方式。
# 3. 将参考样本和测试样本堆叠后，使用域分类器检测多变量漂移。
# 4. 通过 `ProductionDriftMonitor.should_retrain()` 将各方法的漂移分数转换为告警级别和再训练建议。
#
# **教材对应内容**：第 19 章第 19.7 和 19.8 节。
#
# **前置要求**：了解第 8 章的特征工程和分布诊断，并安装 `ml4t-diagnostic`。
#
# 下文各节用于比较的告警阈值均在参数单元格中声明，并附有各阈值区间的含义。这些阈值只是常见经验规则：适当的边界取决于特征自身的分布，以及每次检测使用的观测数量。未经检验就照搬阈值，可能导致持续告警，也可能始终不告警。
#
# **数据**：真实 ETF 和加密货币特征面板。ETF 特征（动量、波动率、RSI、成交量比率）来自 `load_etfs`，并按日历窗口划分（平静期 2017 年与压力期 2020 年）。加密货币特征（溢价指数、1 小时波动率、成交量比率、24 小时动量）来自 `load_crypto_perps` 与 `load_crypto_premium` 的合并结果，并基于小时级数据比较选定的月度窗口。

# %%
"""使用 PSI、Wasserstein 距离和域分类器检测特征漂移。"""

import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

# ml4t-diagnostic 导入项
from ml4t.diagnostic.evaluation.drift import (
    DomainClassifierResult,
    DriftSummaryResult,
    PSIResult,
    WassersteinResult,
    analyze_drift,
    compute_psi,
    compute_wasserstein_distance,
)
from plotly.subplots import make_subplots
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from data import load_crypto_perps, load_crypto_premium, load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会为 CI 注入覆盖值
SEED = 42
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
DOMAIN_AUC_WARNING_THRESHOLD = 0.60
DOMAIN_AUC_CRITICAL_THRESHOLD = 0.70
DOMAIN_CV_TIME_BLOCKS = 20
LGB_DEVICE = "cpu"

# %% [markdown]
# 各项设置的作用：
#
# - `PSI_WARNING_THRESHOLD` 和 `PSI_CRITICAL_THRESHOLD` 分别是总体稳定性指数的告警阈值和严重阈值，用于判断单个特征的分布是否变化到需要关注或采取行动的程度。
# - `DOMAIN_AUC_WARNING_THRESHOLD` 和 `DOMAIN_AUC_CRITICAL_THRESHOLD` 是多变量检测使用的相同两级阈值。无漂移对应的分数是 0.5，因为无法区分两个样本的分类器恰好会得到这一分数。
# - `DOMAIN_CV_TIME_BLOCKS` 是域分类器交叉验证时划分的连续时间块数量。按时间块而非随机方式划分，可以避免相邻日期落入不同折；否则分类器可能记住某一时期，而不是检测漂移，从而区分两个样本。
# - `LGB_DEVICE` 是域分类器请求的 LightGBM 后端；每个已拟合的 booster 都会核对实际使用的设备是否与该设置一致。
#
# 这四个阈值都是常见经验规则。真正用于通知任何人之前，应先在已知是否发生漂移的时期校准这些阈值。

# %%
print(
    f"PSI       stable below {PSI_WARNING_THRESHOLD}, "
    f"warning to {PSI_CRITICAL_THRESHOLD}, critical above\n"
    f"Domain AUC no separation below {DOMAIN_AUC_WARNING_THRESHOLD}, "
    f"warning to {DOMAIN_AUC_CRITICAL_THRESHOLD}, critical above\n"
    f"Domain CV  {DOMAIN_CV_TIME_BLOCKS} contiguous time blocks"
)

# %% [markdown]
# 面向读者的标签和策略颜色放在 Papermill 参数单元格之外，因为它们是展示常量，而非实验控制项。

# %%
FEATURE_LABELS = {
    "momentum_20": "20-day momentum",
    "momentum_60": "60-day momentum",
    "volatility_20": "20-day volatility",
    "rsi_14": "14-day RSI",
    "volume_ratio": "Volume ratio",
    "premium_index_close": "Premium index",
    "volatility_1h": "1-hour volatility",
    "mom_24h": "24-hour momentum",
}

ALERT_RANK = {"OK": 0, "WARNING": 1, "CRITICAL": 2}
ALERT_COLORS = {
    "OK": COLORS["positive"],
    "WARNING": COLORS["amber"],
    "CRITICAL": COLORS["negative"],
}

# %% [markdown]
# 统一使用左闭区间策略辅助函数，使 PSI 和域 AUC 在等于阈值时的处理一致。


# %%
def policy_alert_level(
    value: float,
    warning_threshold: float,
    critical_threshold: float,
) -> str:
    """根据分数应用统一的左闭区间告警策略。"""
    if warning_threshold >= critical_threshold:
        raise ValueError("The warning threshold must be below the critical threshold")
    if value >= critical_threshold:
        return "CRITICAL"
    if value >= warning_threshold:
        return "WARNING"
    return "OK"


# %% [markdown]
# 生产监控器会根据 PSI 或域 AUC 中较严重的状态升级告警。


# %%
def combined_alert_level(
    psi_value: float,
    domain_auc: float,
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD,
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> str:
    """返回 PSI 或域 AUC 中较严重的告警级别。"""
    psi_level = policy_alert_level(
        psi_value,
        psi_warning_threshold,
        psi_critical_threshold,
    )
    auc_level = policy_alert_level(
        domain_auc,
        domain_auc_warning_threshold,
        domain_auc_critical_threshold,
    )
    return max((psi_level, auc_level), key=ALERT_RANK.__getitem__)


# %% [markdown]
# 再训练判断会统计指定回看期内任意位置的告警次数，而非要求告警连续出现。


# %%
def alert_count_condition(
    statuses: list[str],
    critical_required: int = 2,
    warning_required: int = 3,
) -> tuple[bool, str]:
    """根据给定回看期状态，评估任意 N 次告警计数条件。"""
    lookback = len(statuses)
    critical_count = statuses.count("CRITICAL")
    warning_count = statuses.count("WARNING")
    if critical_count >= critical_required:
        return (
            True,
            f"CRITICAL count in last {lookback} checks: {critical_count} "
            f"(requires {critical_required})",
        )
    if warning_count >= warning_required:
        return (
            True,
            f"WARNING count in last {lookback} checks: {warning_count} "
            f"(requires {warning_required})",
        )
    return False, f"Alert counts in last {lookback} checks are below the retraining thresholds"


# %% [markdown]
# 域分类器会明确声明所需的 LightGBM 后端，而不是使用安装环境碰巧提供的后端。若构建版本不支持所请求的树学习器，`fit()` 会报错；因此下方检查并非在捕捉静默回退：每项检查都会读取 booster 实际保留的设备设置，否则请求值若未生效便无从发现。

# %%
print(
    f"LightGBM {lgb.__version__} requested with device_type={LGB_DEVICE!r}; "
    "each fit below is checked against that value"
)

# %% [markdown]
# ---
#
# <a id="part-1-drift-types-and-scope"></a>
#
# ## 第 1 部分：漂移类型与范围
#
# <a id="covariate-drift-vs-concept-drift"></a>
#
# ### 协变量漂移与概念漂移
#
# **协变量漂移**：P(X) 发生变化，但 P(Y|X) 保持不变
# - 示例：波动率上升，但信号与收益之间的关系没有变化
# - 应对：检查模型表现，再考虑重新校准或再训练
#
# **概念漂移**：P(Y|X) 发生变化
# - 示例：动量因子不再有效（市场状态发生变化）
# - 解决方案：采用新的模型架构或特征集
#
# **先验漂移**：P(Y) 发生变化
# - 示例：市场从牛市转为熊市（收益分布发生变化）
# - 解决方案：采用能感知市场状态的模型
#
# 本笔记本只衡量**协变量漂移**。概念漂移需要标签或策略实际结果，而这里两者都未使用。因此，特征分布告警只是调查的提示，并不能证明信号与收益之间的关系已经失效。

# %% [markdown]
# 我们构建真实 ETF 特征面板，每行对应一个（标的、交易日），包含 20 日和 60 日动量、20 日收益波动率、14 日 RSI 以及 20 日成交量比率，然后按日历窗口划分。平静期与压力期的对比（2017 年与 2020 年）使这些指标用于真实的市场状态变化，而非人为构造的变化。

# %%
set_global_seeds(SEED)

# %% [markdown]
# 验证时，相对时间块会将窗口内同一时间戳的所有标的一并保留，避免域分类器的不同折之间发生行级泄漏。


# %%
def relative_time_blocks(frame: pd.DataFrame) -> np.ndarray:
    """将数据行分配到完整的相对时间块。"""
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    ranks = timestamps.rank(method="dense").to_numpy(dtype=np.int64) - 1
    n_timestamps = int(ranks.max()) + 1
    if n_timestamps < DOMAIN_CV_TIME_BLOCKS:
        raise ValueError("Too few distinct timestamps for blocked domain-classifier CV")
    return np.minimum(
        ranks * DOMAIN_CV_TIME_BLOCKS // n_timestamps,
        DOMAIN_CV_TIME_BLOCKS - 1,
    )


# %% [markdown]
# 拟合辅助函数执行五折分块交叉验证，并在最后使用全部行拟合一次。返回任何结果前，它都会核验 booster 实际保留的后端。


# %%
def fit_domain_model(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, lgb.LGBMClassifier, list[float], int]:
    """拟合分块验证折和最后的全行模型。"""
    X = pd.concat([reference[features], current[features]], ignore_index=True)
    y = np.concatenate(
        [np.zeros(len(reference), dtype=np.int8), np.ones(len(current), dtype=np.int8)]
    )
    groups = np.concatenate([relative_time_blocks(reference), relative_time_blocks(current)])
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=SEED,
        device_type=LGB_DEVICE,
        n_jobs=1,
        verbose=-1,
    )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=False)
    cv_scores = []
    for train_index, validation_index in splitter.split(X, y, groups):
        fold_model = clone(model).fit(X.iloc[train_index], y[train_index])
        fold_device = fold_model.booster_.params.get(
            "device_type", fold_model.booster_.params.get("device")
        )
        if fold_device != LGB_DEVICE:
            raise RuntimeError(
                f"A domain-classifier fold trained on {fold_device or 'unset'}, not {LGB_DEVICE}"
            )
        predictions = fold_model.predict_proba(X.iloc[validation_index])[:, 1]
        cv_scores.append(roc_auc_score(y[validation_index], predictions))
    model.fit(X, y)
    actual_device = model.booster_.params.get("device_type", model.booster_.params.get("device"))
    if actual_device != LGB_DEVICE:
        raise RuntimeError(
            f"LightGBM retained device {actual_device or 'unset'}, not the requested {LGB_DEVICE}"
        )
    print(
        f"Domain classifier: LightGBM backend={actual_device!r}, "
        f"{splitter.n_splits} blocked folds, n_jobs=1"
    )
    return X, model, cv_scores, splitter.n_splits


# %% [markdown]
# AUC 解读使用与生产监控器相同的警告和严重告警边界。


# %%
def domain_auc_interpretation(
    cv_auc: float,
    warning_threshold: float,
    critical_threshold: float,
) -> tuple[str, str]:
    """返回策略状态以及面向读者的 AUC 解读。"""
    alert_level = policy_alert_level(cv_auc, warning_threshold, critical_threshold)
    if alert_level == "CRITICAL":
        interpretation = (
            "Critical distribution-separation alert from out-of-fold AUC "
            f"({cv_auc:.4f} >= {critical_threshold:.4f})."
        )
    elif alert_level == "WARNING":
        interpretation = (
            "Warning distribution-separation alert from out-of-fold AUC "
            f"({warning_threshold:.4f} <= {cv_auc:.4f} < {critical_threshold:.4f})."
        )
    else:
        interpretation = (
            f"No policy-level separation detected from out-of-fold AUC "
            f"({cv_auc:.4f} < {warning_threshold:.4f})."
        )
    return alert_level, interpretation


# %% [markdown]
# 元数据会随结果一起记录分块交叉验证设计和已核验的后端。


# %%
def domain_result_metadata(
    alert_level: str,
    warning_threshold: float,
    critical_threshold: float,
    cv_folds: int,
) -> dict:
    """构建域分类器审计元数据。"""
    return {
        "auc_basis": "cross-validation mean",
        "alert_level": alert_level,
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "cv_folds": cv_folds,
        "cv_scheme": "stratified relative-time blocks",
        "cv_time_blocks": DOMAIN_CV_TIME_BLOCKS,
        "device": LGB_DEVICE,
        "lightgbm_version": lgb.__version__,
        "random_state": SEED,
    }


# %% [markdown]
# 结果构建器保留工具集的数据结构，使用留出折 AUC 作出策略判断，并仅用最后的全行拟合结果为特征排序。


# %%
def build_domain_classifier_result(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    model: lgb.LGBMClassifier,
    cv_scores: list[float],
    started: float,
    warning_threshold: float,
    critical_threshold: float,
    cv_folds: int,
) -> DomainClassifierResult:
    """汇总经过审计的域分类器结果。"""
    cv_auc = float(np.mean(cv_scores))
    importance = pl.DataFrame({"feature": features, "importance": model.feature_importances_}).sort(
        "importance", descending=True
    )
    importance = importance.with_columns(pl.arange(1, len(importance) + 1).alias("rank"))
    alert_level, interpretation = domain_auc_interpretation(
        cv_auc, warning_threshold, critical_threshold
    )
    return DomainClassifierResult(
        auc=cv_auc,
        drifted=alert_level != "OK",
        feature_importances=importance,
        threshold=warning_threshold,
        n_reference=len(reference),
        n_test=len(current),
        n_features=len(features),
        model_type=f"lightgbm-{LGB_DEVICE}",
        cv_auc_mean=cv_auc,
        cv_auc_std=float(np.std(cv_scores)),
        interpretation=interpretation,
        computation_time=time.perf_counter() - started,
        metadata=domain_result_metadata(
            alert_level, warning_threshold, critical_threshold, cv_folds
        ),
    )


# %% [markdown]
# 公共适配器会校验特征结构、运行拟合，并返回完整的 `DomainClassifierResult`；否则就会抛出异常。


# %%
def domain_classifier(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> DomainClassifierResult:
    """拟合分类器，并对完整留出相对时间块的交叉验证折进行评分。"""
    required = {"timestamp", *features}
    if not required.issubset(reference.columns) or not required.issubset(current.columns):
        raise ValueError("Both domains must contain timestamp and every requested feature")
    started = time.perf_counter()
    _, model, cv_scores, cv_folds = fit_domain_model(reference, current, features)
    return build_domain_classifier_result(
        reference,
        current,
        features,
        model,
        cv_scores,
        started,
        warning_threshold,
        critical_threshold,
        cv_folds,
    )


# %% [markdown]
# 汇总终结器会将经过校验的域分类结果附加到两种单变量方法上，同时不改变库的结果结构。


# %%
def finalize_drift_summary(
    summary: DriftSummaryResult,
    domain: DomainClassifierResult,
) -> DriftSummaryResult:
    """附加域分类结果，并完成统一漂移汇总。"""
    summary.domain_classifier_result = domain
    summary.methods_used.append("domain_classifier")
    summary.multivariate_methods.append("domain_classifier")
    summary.overall_drifted = summary.n_features_drifted > 0 or domain.drifted
    summary.computation_time += domain.computation_time
    summary.interpretation = (
        f"Drift detected in {summary.n_features_drifted}/{summary.n_features} features"
        if summary.overall_drifted
        else f"No drift detected across {summary.n_features} features"
    )
    return summary


# %% [markdown]
# 统一辅助函数要求两种单变量方法都成功完成，应用仅根据参考样本确定的 PSI 设置，并加入分块折外域分类器。单 CPU 线程和固定随机种子使拟合结果逐位可复现，因此接近任一阈值的 AUC 反映的是当前样本，而非计算误差；要进一步判断，应改用另一个时间窗口。


# %%
def checked_drift_analysis(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD,
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD,
) -> DriftSummaryResult:
    """运行所有漂移检测方法；若任一方法失败则报错，不返回降级的不完整结果。"""

    summary = analyze_drift(
        reference=reference,
        test=current,
        features=features,
        methods=["psi", "wasserstein"],
        consensus_threshold=1.0,
        psi_config={
            "psi_threshold_yellow": psi_warning_threshold,
            "psi_threshold_red": psi_critical_threshold,
        },
        wasserstein_config={"threshold_calibration": False},
    )
    if any(result.n_methods_run != 2 for result in summary.feature_results):
        raise RuntimeError("Drift analysis did not complete all requested methods")
    domain = domain_classifier(
        reference,
        current,
        features,
        warning_threshold=domain_auc_warning_threshold,
        critical_threshold=domain_auc_critical_threshold,
    )
    return finalize_drift_summary(summary, domain)


# %% [markdown]
# ETF 特征会在按标的排序后分别计算，因此每个滚动值只使用当前及之前的观测值。


# %%
def etf_feature_panel(prices: pl.DataFrame) -> pl.DataFrame:
    """按标的计算动量、波动率、RSI 和成交量比率特征。"""

    return (
        prices.sort(["symbol", "timestamp"])
        .with_columns(ret=pl.col("close").pct_change().over("symbol"))
        .with_columns(
            momentum_20=(pl.col("close") / pl.col("close").shift(20) - 1).over("symbol"),
            momentum_60=(pl.col("close") / pl.col("close").shift(60) - 1).over("symbol"),
            volatility_20=pl.col("ret").rolling_std(20).over("symbol"),
            volume_ratio=(pl.col("volume") / pl.col("volume").rolling_mean(20)).over("symbol"),
            _gain=pl.when(pl.col("ret") > 0).then(pl.col("ret")).otherwise(0.0),
            _loss=pl.when(pl.col("ret") < 0).then(-pl.col("ret")).otherwise(0.0),
        )
        .with_columns(
            _avg_gain=pl.col("_gain").rolling_mean(14).over("symbol"),
            _avg_loss=pl.col("_loss").rolling_mean(14).over("symbol"),
        )
        .with_columns(rsi_14=100 - 100 / (1 + pl.col("_avg_gain") / pl.col("_avg_loss")))
        .drop(["_gain", "_loss", "_avg_gain", "_avg_loss"])
    )


# %% [markdown]
# 完整特征面板只计算一次，然后在预先固定的教学窗口中重复使用。

# %%
ETF_FEATURES = ["momentum_20", "momentum_60", "volatility_20", "rsi_14", "volume_ratio"]
etf_panel = etf_feature_panel(load_etfs())

# %% [markdown]
# 选取窗口时会保留分块验证所需的时间戳，并且只在进入诊断步骤时转换为 pandas 格式。


# %%
def etf_window(start: str, end: str, cols: list[str] | None = None) -> pd.DataFrame:
    """按日期窗口截取 ETF 面板，并返回包含特征的 pandas 数据框。"""

    cols = cols or ETF_FEATURES
    return (
        etf_panel.filter(
            (pl.col("timestamp") >= pl.lit(start).str.to_date())
            & (pl.col("timestamp") < pl.lit(end).str.to_date())
        )
        .select("timestamp", *cols)
        .drop_nulls()
        .to_pandas()
    )


# %% [markdown]
# 固定的平静期和压力期窗口构成第一组真实数据比较。

# %%
# 平静期 2017 年基线与压力期 2020 年（COVID）漂移窗口
baseline_features = etf_window(
    "2017-01-01", "2018-01-01", ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
)
covariate_drift_features = etf_window(
    "2020-01-01", "2021-01-01", ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
)

print(f"Baseline (2017): {len(baseline_features):,} symbol-days")
print(f"Drift   (2020): {len(covariate_drift_features):,} symbol-days")

# %% [markdown]
# 比较 2017 年和 2020 年可以发现真实的协变量漂移：20 日收益波动率大致翻倍，动量分布变宽，而 RSI 和成交量比率则更接近 2017 年的分布。
# 后续各节将检验 PSI、Wasserstein 距离和域分类器能否一致地量化这一市场状态变化。

# %% [markdown]
# ---
#
# <a id="part-2-population-stability-index-psi"></a>
#
# ## 第 2 部分：总体稳定性指数（PSI）
#
# PSI 是检测分布变化的业界标准：
#
# $$PSI = \sum_{i=1}^{n} (p_i^{\text{actual}} - p_i^{\text{expected}}) \cdot \ln\left(\frac{p_i^{\text{actual}}}{p_i^{\text{expected}}}\right)$$
#
# <a id="reading-the-index"></a>
#
# ### 解读该指数
#
# PSI 接近零表示两个样本在每个分箱中所占的概率质量比例相同。随着概率质量在分箱之间移动，PSI 会增大；由于每个分箱的贡献等于其变化量乘以比例的对数，分箱完全清空或填满的贡献远大于轻微移动的分箱。笔记本使用的告警区间即为上面打印的参数。

# %%
# 计算每个特征的 PSI
features = ["momentum_20", "volatility_20", "rsi_14", "volume_ratio"]
psi_results = {}

for feature in features:
    result = compute_psi(
        reference=baseline_features[feature].values,
        test=covariate_drift_features[feature].values,
        n_bins=10,
        psi_threshold_yellow=PSI_WARNING_THRESHOLD,
        psi_threshold_red=PSI_CRITICAL_THRESHOLD,
    )
    psi_results[feature] = result

    alert_level = policy_alert_level(
        result.psi,
        PSI_WARNING_THRESHOLD,
        PSI_CRITICAL_THRESHOLD,
    )
    status = {
        "OK": "[OK] Stable",
        "WARNING": "[WARN] Warning",
        "CRITICAL": "[ALERT] Critical",
    }[alert_level]

    print(f"{feature:20} PSI={result.psi:.4f}  {status}")

# %% [markdown]
# PSI 检测出了这些 ETF 特征在 2017 年至 2020 年间真实发生的分布变化。变化幅度最大的特征应同时出现位置和离散程度的变化，因此下图会逐箱查看漂移最严重的特征。

# %% [markdown]
# 第一个 PSI 辅助函数为参考样本和当前样本生成分位数分箱一致的柱状图。


# %%
def psi_distribution_bars(result: PSIResult, bins: list[int]) -> tuple[go.Bar, go.Bar]:
    """构建分箱匹配的参考分布和当前分布柱状图。"""
    reference_bar = go.Bar(
        x=bins,
        y=result.reference_percents,
        name="Reference",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
    current_bar = go.Bar(
        x=bins,
        y=result.test_percents,
        name="Current",
        marker_color=COLORS["amber"],
        opacity=0.8,
    )
    return reference_bar, current_bar


# %% [markdown]
# 贡献度辅助函数会突出显示 PSI 贡献超过均等分摊基准的分箱。


# %%
def psi_contribution_bar(result: PSIResult, bins: list[int]) -> go.Bar:
    """构建各分箱 PSI 贡献柱状图。"""
    return go.Bar(
        x=bins,
        y=result.bin_psi,
        name="PSI Contribution",
        marker_color=[
            COLORS["negative"] if value > result.psi / len(bins) else COLORS["silver_muted"]
            for value in result.bin_psi
        ],
    )


# %% [markdown]
# 组合图将总体漂移幅度与贡献最大的分箱区分开来。


# %%
def plot_psi_breakdown(result: PSIResult, feature_name: str):
    """按分箱可视化 PSI 贡献。"""
    feature_label = FEATURE_LABELS.get(feature_name, feature_name)
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Distribution Comparison", "PSI Contribution by Bin")
    )
    bins = list(range(len(result.reference_percents)))
    reference_bar, current_bar = psi_distribution_bars(result, bins)
    fig.add_trace(reference_bar, row=1, col=1)
    fig.add_trace(current_bar, row=1, col=1)
    fig.add_trace(psi_contribution_bar(result, bins), row=1, col=2)
    fig.update_layout(
        title=f"Where {feature_label} moved between the two samples",
        barmode="group",
        showlegend=True,
        height=430,
    )
    fig.update_xaxes(title_text="Reference quantile bin", row=1, col=1)
    fig.update_yaxes(title_text="Share of observations", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title_text="Reference quantile bin", row=1, col=2)
    fig.update_yaxes(title_text="PSI contribution", rangemode="tozero", row=1, col=2)
    return fig


# %% [markdown]
# PSI 最高的特征应当表现为少数分箱集中推动告警，而非所有分箱都出现均匀的小幅偏差。这种模式通常说明值得调查市场状态变化，而不是常规抽样噪声。

# %%
# 可视化 PSI 最高的特征
worst_feature = max(psi_results, key=lambda x: psi_results[x].psi)
fig = plot_psi_breakdown(psi_results[worst_feature], worst_feature)
show_plotly_with_alt(
    fig,
    "Two panels: reference and current distributions as grouped bars per bin, and each bin's contribution to the total index. A small number of bins account for most of the total.",
)

# %% [markdown]
# 柱状图比较确认了分布发生变化的位置。在生产环境中，风险审查会在此检查这种漂移在经济上是否无害，或是否可能损害信号校准。

# %% [markdown]
# ---
#
# <a id="part-3-wasserstein-distance"></a>
#
# ## 第 3 部分：Wasserstein 距离
#
# Wasserstein 距离也称为 Earth Mover's Distance（EMD），用于衡量将一个分布转换为另一个分布所需的最小“功”：
#
# $$W_p(P, Q) = \left( \inf_{\gamma \in \Gamma(P,Q)} \int ||x-y||^p d\gamma(x,y) \right)^{1/p}$$
#
# <a id="advantages-over-psi"></a>
#
# ### 相较于 PSI 的优势
# - **连续**：无需分箱
# - **几何直观性**：保留特征的顺序信息
# - **稳健**：对离群值不那么敏感

# %%
# 计算每个特征的 Wasserstein 距离
wasserstein_results = {}

for feature in features:
    result = compute_wasserstein_distance(
        reference=baseline_features[feature].values,
        test=covariate_drift_features[feature].values,
        threshold_calibration=False,
    )
    wasserstein_results[feature] = result
    normalized_distance = result.distance / result.reference_stats["std"]

    # 使用 API 返回的漂移状态
    if not result.drifted:
        status = "[OK] No drift"
    else:
        status = "[ALERT] Drift detected"

    print(f"{feature:20} W={result.distance:.4f}  W/ref_sd={normalized_distance:.3f}  {status}")

# %% [markdown]
# Wasserstein 距离无需直方图分箱，提供一个考虑尺度的交叉检验。这里将其阈值有意设为参考样本标准差的一半，作为描述性标准。按行置换得到的 p 值会将存在自相关的标的-日期观测视为相互独立，从而夸大精确度。

# %% [markdown]
# 下一个辅助函数并排比较直方图和经验 CDF。整个分布发生移动时，CDF 的间距尤其有助于解释 Wasserstein 距离为何增大。


# %%
def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回排序后的取值及其经验 CDF。"""

    sorted_values = np.sort(values)
    cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    return sorted_values, cdf


# %% [markdown]
# 匹配直方图使用相同分箱边界，以便比较位置和离散程度的变化。


# %%
def wasserstein_histograms(reference: np.ndarray, current: np.ndarray) -> tuple[go.Histogram, ...]:
    """构建分箱匹配的概率密度直方图。"""
    lower = min(reference.min(), current.min())
    upper = max(reference.max(), current.max())
    bin_size = (upper - lower) / 50
    return (
        go.Histogram(
            x=reference,
            histnorm="probability density",
            xbins=dict(start=lower, end=upper, size=bin_size),
            name="Reference",
            marker_color=COLORS["blue"],
            opacity=0.55,
        ),
        go.Histogram(
            x=current,
            histnorm="probability density",
            xbins=dict(start=lower, end=upper, size=bin_size),
            name="Current",
            marker_color=COLORS["amber"],
            opacity=0.55,
        ),
    )


# %% [markdown]
# 经验 CDF 曲线展示累计分布从何处开始分离，而无需强制分箱。


# %%
def wasserstein_cdf_traces(reference: np.ndarray, current: np.ndarray) -> tuple[go.Scatter, ...]:
    """构建参考样本和当前样本的经验 CDF 曲线。"""
    ref_sorted, ref_cdf = empirical_cdf(reference)
    cur_sorted, cur_cdf = empirical_cdf(current)
    return (
        go.Scatter(
            x=ref_sorted,
            y=ref_cdf,
            name="Reference CDF",
            line=dict(color=COLORS["blue"], width=2),
        ),
        go.Scatter(
            x=cur_sorted,
            y=cur_cdf,
            name="Current CDF",
            line=dict(color=COLORS["amber"], width=2),
        ),
    )


# %% [markdown]
# 最后的对比在同一结论优先的标题下并列展示分布形状和累计分布。


# %%
def plot_wasserstein_comparison(
    reference: np.ndarray, current: np.ndarray, result: WassersteinResult, feature_name: str
):
    """通过直方图和 CDF 可视化 Wasserstein 距离。"""
    feature_label = FEATURE_LABELS.get(feature_name, feature_name)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Distribution comparison", "Empirical CDF comparison"),
    )
    for trace in wasserstein_histograms(reference, current):
        fig.add_trace(trace, row=1, col=1)
    for trace in wasserstein_cdf_traces(reference, current):
        fig.add_trace(trace, row=1, col=2)
    normalized_distance = result.distance / result.reference_stats["std"]
    fig.update_layout(
        title=f"How far {feature_label} would have to be moved to match",
        barmode="overlay",
        height=430,
        showlegend=True,
    )
    fig.update_xaxes(title_text=feature_label, row=1, col=1)
    fig.update_yaxes(title_text="Probability density", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(title_text=feature_label, row=1, col=2)
    fig.update_yaxes(title_text="Cumulative probability", range=[0, 1], row=1, col=2)
    return fig


# %% [markdown]
# 波动率是一个合适的示例，因为其中心位置和离散程度都发生了变化。如果密度图和 CDF 子图清晰分离，Wasserstein 信号反映的就是真实的市场状态变化。

# %%
# 可视化
fig = plot_wasserstein_comparison(
    baseline_features["volatility_20"].values,
    covariate_drift_features["volatility_20"].values,
    wasserstein_results["volatility_20"],
    "volatility_20",
)
show_plotly_with_alt(
    fig,
    "Two panels: overlaid histograms of the two samples, and their empirical cumulative distributions. The gap between the two curves is the distance the measure reports.",
)

# %% [markdown]
# 波动率比较说明了为什么读者容易直观理解运输距离：当前样本不只是噪声更大，在大部分取值范围内也整体向上移动。

# %% [markdown]
# ---
#
# <a id="part-4-domain-classifier-drift-detection"></a>
#
# ## 第 4 部分：域分类器漂移检测
#
# 训练分类器以区分参考数据和当前数据。如果分类器无法以高于随机猜测的水平将两者分开，那么在当前样本量下，检验无法拒绝“联合分布相同”这一原假设。以当前模型容量无法区分，并不能证明分布没有发生变化。
#
# <a id="how-it-works"></a>
#
# ### 工作原理
# 1. 将参考数据标为 0，当前数据标为 1。
# 2. 训练分类器（通常采用梯度提升）。
# 3. 衡量折外 AUC。无法区分两个样本的分类器会得到 0.5 分，这表示没有可见漂移。得分高于 0.5 越多，说明样本在某种特征组合上差异越大；因此，该检验能够发现单个特征指标看不到的漂移。

# %%
# 使用域分类器检测多变量漂移。数据框会保留真实特征名称。
result = domain_classifier(
    reference=baseline_features,
    current=covariate_drift_features,
    features=features,
)

domain_alert_level = policy_alert_level(
    result.auc,
    DOMAIN_AUC_WARNING_THRESHOLD,
    DOMAIN_AUC_CRITICAL_THRESHOLD,
)
print("Domain Classifier Results:")
print(f"  Cross-validated AUC: {result.auc:.4f} +/- {result.cv_auc_std:.4f}")
print(f"  Policy alert level: {domain_alert_level}")

domain_status = {
    "OK": "[OK] No policy-level separation (AUC < 0.60)",
    "WARNING": "[WARN] Distribution-separation warning (0.60 <= AUC < 0.70)",
    "CRITICAL": "[ALERT] Critical multivariate separation (AUC >= 0.70)",
}[domain_alert_level]
print(f"\n{domain_status}")

# %% [markdown]
# 域分类器通过判断完整特征向量是否看起来来自新的市场状态，来补充单变量指标。告警依据时间分块交叉验证得到的 AUC；最后对所有行进行的拟合仅用于特征重要性排序。这可以避免将训练集拟合效果或相邻标的-日期观测误当作未见数据上的区分证据。

# %% [markdown]
# 分类器的特征重要性会指出多变量信号来自哪里，有助于将笼统的漂移告警转化为风险团队可以具体调查的问题清单。


# %%
def plot_domain_classifier_results(result: DomainClassifierResult):
    """可视化域分类器漂移检测结果。"""

    # 特征重要性——来自 polars 数据框
    fi_df = result.feature_importances.sort("importance").with_columns(
        pl.col("feature").replace_strict(FEATURE_LABELS, default=pl.col("feature")).alias("label")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=fi_df["label"].to_list(),
            x=fi_df["importance"].to_list(),
            orientation="h",
            marker_color=COLORS["blue"],
        )
    )

    top_feature = fi_df.tail(1)["label"][0]
    alert_level = policy_alert_level(
        result.auc,
        DOMAIN_AUC_WARNING_THRESHOLD,
        DOMAIN_AUC_CRITICAL_THRESHOLD,
    )
    fig.update_layout(
        title=(
            "Which features let a classifier tell the two samples apart"
            "<br><sup>Split counts from the final all-row domain classifier</sup>"
        ),
        xaxis_title="LightGBM split count",
        yaxis_title="Feature",
        height=400,
        margin=dict(l=120),
    )

    return fig


# %% [markdown]
# 我们预期这里排名靠前的特征会与 PSI 和 Wasserstein 变化最大的特征部分重合，但不一定完全一致，因为分类器也会捕捉特征间的交互作用。

# %%
fig = plot_domain_classifier_results(result)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of split counts per feature from the domain classifier, showing which features it relied on to separate the two samples.",
)

# %% [markdown]
# 如果图中某个特征占主导地位，漂移响应可以从该信号入手。若重要性分布较为分散，则说明可能发生了更广泛的市场状态变化，通常需要更全面的审查。

# %% [markdown]
# ---
#
# <a id="part-5-unified-drift-analysis"></a>
#
# ## 第 5 部分：统一漂移分析
#
# `analyze_drift()` 函数会综合所有方法进行全面分析。

# %%
# 全面漂移分析
drift_summary = checked_drift_analysis(
    reference=baseline_features,
    current=covariate_drift_features,
    features=features,
)

print("=" * 60)
print("COMPREHENSIVE DRIFT ANALYSIS REPORT")
print("=" * 60)
print(f"\nOverall Drift Detected: {'[ALERT] YES' if drift_summary.overall_drifted else '[OK] NO'}")
print(f"Consensus Drifted Features: {drift_summary.drifted_features}")
print(f"Methods Used: {drift_summary.methods_used}")

print("\nPer-Feature Results:")
for fr in drift_summary.feature_results:
    status = "[ALERT]" if fr.drifted else "[OK]"
    psi_val = f"{fr.psi_result.psi:.4f}" if fr.psi_result else "N/A"
    print(f"  {fr.feature:20} PSI={psi_val:>8} {status}")

if drift_summary.domain_classifier_result:
    domain_result = drift_summary.domain_classifier_result
    domain_level = policy_alert_level(
        domain_result.auc,
        DOMAIN_AUC_WARNING_THRESHOLD,
        DOMAIN_AUC_CRITICAL_THRESHOLD,
    )
    print(f"\nDomain Classifier AUC: {domain_result.auc:.4f}")
    print(f"Policy alert level: {domain_level}")

# %% [markdown]
# 统一报告要求两种单变量方法都标记某个特征；多变量告警单独处理。这样可以避免依赖关系敏感的距离阈值悄悄推翻稳定的 PSI 结果。

# %% [markdown]
# ---
#
# <a id="part-6-case-study---etf-rotational-momentum"></a>
#
# ## 第 6 部分：案例研究——ETF 轮动动量
#
# 监控日度股票动量策略在不同季度的特征漂移。

# %% [markdown]
# <a id="a-real-drift-episode-quarter-by-quarter"></a>
#
# ### 真实漂移事件逐季演变
#
# 以 2019 年最后一个季度作为基线，代表普通市场。随后 2020 年的四个季度经历了崩盘、反弹和部分恢复，因此这一序列展示了漂移出现并部分逆转的过程，而非简单的前后对比。

# %%
QUARTER_WINDOWS = {
    "Q4_2019": ("2019-10-01", "2020-01-01"),
    "Q1_2020": ("2020-01-01", "2020-04-01"),
    "Q2_2020": ("2020-04-01", "2020-07-01"),
    "Q3_2020": ("2020-07-01", "2020-10-01"),
    "Q4_2020": ("2020-10-01", "2021-01-01"),
}

quarterly_data = {q: etf_window(s, e) for q, (s, e) in QUARTER_WINDOWS.items()}
quarters = ["Q1_2020", "Q2_2020", "Q3_2020", "Q4_2020"]

# %%
print("Quarterly datasets (real ETF features):")
for q, df in quarterly_data.items():
    print(f"  {q}: {len(df):,} symbol-days")

# %% [markdown]
# 这一序列使监控器能够观察真实的平静期到崩盘再到反弹的过程。2020 年 Q1 出现 COVID 波动率飙升，Q2 急剧反弹，Q3-Q4 则部分恢复正常。我们要检验监控体系能否捕捉这一转变，以及当分布仍与参考季度不同时，告警是否持续处于较高水平。

# %%
# 跟踪漂移随时间的变化
etf_features = ["momentum_20", "momentum_60", "volatility_20", "rsi_14", "volume_ratio"]
reference = quarterly_data["Q4_2019"]

drift_tracking = []

for quarter in quarters:
    current = quarterly_data[quarter]

    # 计算漂移指标
    summary = checked_drift_analysis(
        reference=reference,
        current=current,
        features=etf_features,
    )

    # 从特征结果中提取 PSI 值
    psi_values = [fr.psi_result.psi for fr in summary.feature_results if fr.psi_result]
    avg_psi = np.mean(psi_values) if psi_values else 0
    max_psi = max(psi_values) if psi_values else 0

    # 查找漂移最严重的特征
    most_drifted = None
    if psi_values:
        max_idx = np.argmax(psi_values)
        most_drifted = summary.feature_results[max_idx].feature

    drift_tracking.append(
        {
            "quarter": quarter,
            "has_drift": summary.overall_drifted,
            "avg_psi": avg_psi,
            "max_psi": max_psi,
            "domain_auc": summary.domain_classifier_result.auc
            if summary.domain_classifier_result
            else 0.5,
            "most_drifted": most_drifted,
        }
    )

# %%
drift_df = pd.DataFrame(drift_tracking)
drift_df["quarter_label"] = drift_df["quarter"].str.replace("_", " ")
drift_df["feature_label"] = drift_df["most_drifted"].map(FEATURE_LABELS)

# %% [markdown]
# 仪表板是交易团队会审阅的运行摘要。平均 PSI、折外域 AUC、排名靠前的特征以及告警序列可以显示环境是在偏离参考窗口，还是仅仅出现一次性异常。

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Average PSI Over Time",
        "Domain Classifier AUC",
        "Maximum feature PSI",
        "Drift Alert Timeline",
    ),
)

# 平均 PSI
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=drift_df["avg_psi"],
        mode="lines+markers",
        name="Avg PSI",
        marker=dict(size=10, color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
_ = fig.add_hline(
    y=PSI_WARNING_THRESHOLD, line_dash="dash", line_color=COLORS["amber"], row=1, col=1
)
_ = fig.add_hline(
    y=PSI_CRITICAL_THRESHOLD, line_dash="dash", line_color=COLORS["negative"], row=1, col=1
)

# %% [markdown]
# 相邻子图将相同的策略边界应用于多变量域分离。

# %%
# 域 AUC
colors = [
    ALERT_COLORS[
        policy_alert_level(
            auc,
            DOMAIN_AUC_WARNING_THRESHOLD,
            DOMAIN_AUC_CRITICAL_THRESHOLD,
        )
    ]
    for auc in drift_df["domain_auc"]
]
_ = fig.add_trace(
    go.Bar(
        x=drift_df["quarter_label"],
        y=drift_df["domain_auc"],
        marker_color=colors,
        name="Domain AUC",
    ),
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_WARNING_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["amber"],
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_CRITICAL_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["negative"],
    row=1,
    col=2,
)

# %%
# 漂移最严重的特征
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=drift_df["max_psi"],
        mode="lines+markers",
        name="Max PSI",
        customdata=drift_df["feature_label"],
        hovertemplate=("%{x}<br>Maximum PSI=%{y:.3f}<br>Feature=%{customdata}<extra></extra>"),
        line=dict(color=COLORS["copper"]),
        marker=dict(size=15, color=COLORS["copper"]),
    ),
    row=2,
    col=1,
)

# 告警时间线
alert_colors = [COLORS["positive"] if not d else COLORS["negative"] for d in drift_df["has_drift"]]
_ = fig.add_trace(
    go.Scatter(
        x=drift_df["quarter_label"],
        y=["Drift" if drift else "Stable" for drift in drift_df["has_drift"]],
        mode="markers+text",
        text=["Alert" if drift else "OK" for drift in drift_df["has_drift"]],
        textposition="top center",
        name="Drift Alert",
        marker=dict(size=30, color=alert_colors, symbol="circle"),
    ),
    row=2,
    col=2,
)

# %%
fig.update_layout(
    title="ETF drift peaks during the 2020 rebound and remains elevated at year-end",
    height=650,
    showlegend=False,
)
fig.update_xaxes(title_text="Quarter", row=1, col=1)
fig.update_yaxes(title_text="Mean PSI", rangemode="tozero", row=1, col=1)
fig.update_xaxes(title_text="Quarter", row=1, col=2)
fig.update_yaxes(title_text="Cross-validated AUC", range=[0, 1], row=1, col=2)
fig.update_xaxes(title_text="Quarter", row=2, col=1)
fig.update_yaxes(title_text="Maximum PSI", rangemode="tozero", row=2, col=1)
fig.update_xaxes(title_text="Quarter", row=2, col=2)
fig.update_yaxes(
    title_text="Alert state",
    categoryorder="array",
    categoryarray=["Stable", "Drift"],
    row=2,
    col=2,
)
show_plotly_with_alt(
    fig,
    "Four panels sharing a quarterly horizontal axis: mean PSI, cross-validated AUC from the domain classifier, maximum PSI, and the resulting alert state. Both PSI panels peak in the second quarter shown and fall back after it, the mean-PSI series staying above the two dashed thresholds drawn beneath it while the maximum-PSI panel carries no threshold lines at all. The AUC bars clear both of their dashed thresholds in each of the four quarters, and each of the four alert markers sits in the drift state.",
)

# %% [markdown]
# 仪表板将原始漂移表转化为告警升级时间线。指定回看期内出现多次告警时可触发风险审查，但再训练仍要求观测到模型表现恶化。

# %% [markdown]
# ---
#
# <a id="part-7-case-study---crypto-perpetual-premium-rapid-drift"></a>
#
# ## 第 7 部分：案例研究——加密货币永续合约溢价（快速漂移）
#
# 加密货币市场的状态变化很快。这里的每次比较都是根据小时级特征行构建的、选定的月度市场事件。本示例并未模拟按小时或按周运行的监控频率。

# %% [markdown]
# 特征构建器按标的和时间戳将小时级 OHLCV 与溢价指数合并，然后在不改变观测频率的前提下计算滚动输入。


# %%
def crypto_feature_panel() -> pl.DataFrame:
    """根据真实 OHLCV 和资金费率溢价数据计算加密货币永续合约特征。"""

    perp = load_crypto_perps()
    premium = load_crypto_premium().select("timestamp", "symbol", "premium_index_close")
    return (
        perp.sort(["symbol", "timestamp"])
        .with_columns(ret_1h=pl.col("close").pct_change().over("symbol"))
        .with_columns(
            volatility_1h=pl.col("ret_1h").rolling_std(24).over("symbol"),
            volume_ratio=(pl.col("volume") / pl.col("volume").rolling_mean(168)).over("symbol"),
            mom_24h=(pl.col("close") / pl.col("close").shift(24) - 1).over("symbol"),
        )
        .join(premium, on=["timestamp", "symbol"], how="left")
        .sort(["symbol", "timestamp"])
        .with_columns(pl.col("premium_index_close").forward_fill().over("symbol"))
    )


# %%
crypto_features = ["premium_index_close", "volatility_1h", "volume_ratio", "mom_24h"]
crypto_panel = crypto_feature_panel()

# %% [markdown]
# 窗口辅助函数会选取一个已声明的月度事件，并只返回特征完整的行。


# %%
def crypto_window(start: str, end: str) -> pd.DataFrame:
    """按日期时间窗口截取加密货币面板，并返回 pandas 特征数据框。"""

    return (
        crypto_panel.filter(
            (pl.col("timestamp") >= pl.lit(start).str.to_datetime(time_zone="UTC"))
            & (pl.col("timestamp") < pl.lit(end).str.to_datetime(time_zone="UTC"))
        )
        .select("timestamp", *crypto_features)
        .drop_nulls()
        .to_pandas()
    )


# %% [markdown]
# <a id="drift-that-arrives-in-days-rather-than-quarters"></a>
#
# ### 漂移在数日内出现，而非历经数个季度
#
# ETF 事件历经数个季度才逐步演变；加密货币则更快：以 2021 年初的一个普通月份作为基线，比较窗口依次覆盖第二个牛市月份、之后的反弹、某大型稳定币崩盘及其后续影响。若监控器按季度审查进行校准，它可能要等到中间窗口早已过去，才发现这一变化。

# %%
baseline_crypto = crypto_window("2021-01-01", "2021-02-01")
regimes = {
    "Apr 2021 (Bull market)": crypto_window("2021-04-01", "2021-05-01"),
    "Oct 2021 (Bull rally)": crypto_window("2021-10-01", "2021-11-01"),
    "May 2022 (LUNA crisis)": crypto_window("2022-05-01", "2022-06-01"),
    "Sep 2022 (Post-LUNA)": crypto_window("2022-09-01", "2022-10-01"),
}

print(f"Baseline (Jan 2021): {len(baseline_crypto):,} symbol-hours")
for label, df in regimes.items():
    print(f"  {label}: {len(df):,} symbol-hours")

# %% [markdown]
# 加密货币设置将 2021 年初的基线与之后的牛市、危机和危机后窗口进行比较。这些标签描述的是市场事件，并不表示任何窗口在统计上稳定；监控器必须根据数据判断这一点。

# %%
# 分析不同市场状态下的漂移
crypto_drift = []

for period, current in regimes.items():
    summary = checked_drift_analysis(
        reference=baseline_crypto,
        current=current,
        features=crypto_features,
    )

    # 按特征提取 PSI
    psi_by_feature = {
        fr.feature: fr.psi_result.psi for fr in summary.feature_results if fr.psi_result
    }

    crypto_drift.append(
        {
            "period": period,
            "has_drift": summary.overall_drifted,
            "domain_auc": summary.domain_classifier_result.auc
            if summary.domain_classifier_result
            else 0.5,
            **{f"psi_{f}": psi_by_feature.get(f, 0) for f in crypto_features},
        }
    )

crypto_drift_df = pd.DataFrame(crypto_drift)

# %% [markdown]
# 颜色刻度采用对数尺度。危机窗口的 PSI 值比告警阈值高出多个数量级；若使用线性尺度，这几个单元格会把所有警告级数值都压缩在底部，难以区分。

# %%
# 各特征和时期的 PSI 热力图
psi_matrix = crypto_drift_df[[f"psi_{f}" for f in crypto_features]].values
log_psi = np.log1p(psi_matrix)
period_labels = [period.split(" (")[0] for period in crypto_drift_df["period"]]
feature_labels = ["Premium index", "1-hour volatility", "Volume ratio", "24-hour momentum"]

fig = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "heatmap"}, {"type": "bar"}]],
    column_widths=[0.72, 0.28],
    subplot_titles=("Feature PSI by market window", "Multivariate separation"),
)
_ = fig.add_trace(
    go.Heatmap(
        z=log_psi.T,
        x=period_labels,
        y=feature_labels,
        colorscale=[
            [0.0, COLORS["bg_light"]],
            [0.35, COLORS["amber"]],
            [1.0, COLORS["negative"]],
        ],
        customdata=psi_matrix.T,
        hovertemplate="%{y}<br>%{x}<br>PSI=%{customdata:.3f}<extra></extra>",
        colorbar=dict(
            title="PSI",
            tickvals=np.log1p([0, 0.1, 0.25, 1, 5, 10]),
            ticktext=["0", "0.10", "0.25", "1", "5", "10"],
        ),
        zmin=0,
        zmax=np.log1p(10),
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 第二个子图汇总相同四个窗口的多变量分离程度。

# %%
_ = fig.add_trace(
    go.Bar(
        x=period_labels,
        y=crypto_drift_df["domain_auc"],
        marker_color=[
            ALERT_COLORS[
                policy_alert_level(
                    value,
                    DOMAIN_AUC_WARNING_THRESHOLD,
                    DOMAIN_AUC_CRITICAL_THRESHOLD,
                )
            ]
            for value in crypto_drift_df["domain_auc"]
        ],
        showlegend=False,
    ),
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_WARNING_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["amber"],
    row=1,
    col=2,
)
_ = fig.add_hline(
    y=DOMAIN_AUC_CRITICAL_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["negative"],
    row=1,
    col=2,
)

# %% [markdown]
# 共享的布局设置使两项诊断保持对齐，同时保留各自不同的尺度。

# %%
fig.update_layout(
    title="Premium-index drift dominates the crisis and post-crisis windows",
    height=520,
    margin=dict(l=150, r=40, b=90, t=100),
    showlegend=False,
)
fig.update_xaxes(title_text="Market window", tickangle=0, row=1, col=1)
fig.update_yaxes(title_text="Feature", row=1, col=1)
fig.update_xaxes(title_text="Market window", tickangle=-30, row=1, col=2)
fig.update_yaxes(title_text="Cross-validated AUC", range=[0, 1], row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels side by side over the same market windows. On the left a heatmap of PSI by crypto feature, with the two lower feature rows carrying the strongest colour and the bottom row strongest in the later windows; on the right the cross-validated domain AUC per window as bars against two dashed thresholds, the first bar between the two and the rest above both.",
)

# %% [markdown]
# 热力图便于观察不同特征的变化时序。我们无需抽象地询问是否存在漂移，而是可以直接看到哪些输入先发生变化、哪些输入同时变得不稳定。

# %% [markdown]
# ---
#
# <a id="part-8-production-monitoring-workflow"></a>
#
# ## 第 8 部分：生产监控工作流程
#
# 在生产流水线中实现漂移检测。


# %% [markdown]
# 生产部分将前面介绍的指标封装到监控对象中，并明确设置告警阈值。将配置与执行分开，使治理逻辑一目了然，也便于调整。


# %%
@dataclass
class DriftMonitorConfig:
    """生产环境漂移监控配置。"""

    feature_columns: list[str]
    psi_warning_threshold: float = PSI_WARNING_THRESHOLD
    psi_critical_threshold: float = PSI_CRITICAL_THRESHOLD
    domain_auc_warning_threshold: float = DOMAIN_AUC_WARNING_THRESHOLD
    domain_auc_critical_threshold: float = DOMAIN_AUC_CRITICAL_THRESHOLD
    min_samples_for_check: int = 100


# %% [markdown]
# 该监控器只保留必要的控制循环：与参考窗口比较、记录最重要的诊断信息，并判断近期告警模式是否足以触发再训练。


# %%
def summarize_drift_check(
    summary: DriftSummaryResult,
    config: DriftMonitorConfig,
    timestamp: str,
) -> dict:
    """从已完成的漂移分析中提取策略所需字段。"""

    psi_by_feature = {
        result.feature: result.psi_result.psi
        for result in summary.feature_results
        if result.psi_result
    }
    max_psi = max(psi_by_feature.values()) if psi_by_feature else 0
    domain_auc = summary.domain_classifier_result.auc if summary.domain_classifier_result else 0.5
    most_drifted = max(psi_by_feature, key=psi_by_feature.get) if psi_by_feature else None
    alert_level = combined_alert_level(
        max_psi,
        domain_auc,
        psi_warning_threshold=config.psi_warning_threshold,
        psi_critical_threshold=config.psi_critical_threshold,
        domain_auc_warning_threshold=config.domain_auc_warning_threshold,
        domain_auc_critical_threshold=config.domain_auc_critical_threshold,
    )
    return {
        "timestamp": timestamp,
        "status": alert_level,
        "max_psi": max_psi,
        "domain_auc": domain_auc,
        "most_drifted_feature": most_drifted,
        "psi_by_feature": psi_by_feature,
    }


# %% [markdown]
# 有状态监控器负责保存参考数据和告警历史；上方的辅助函数负责提取结果，因此控制循环方法保持简洁。


# %%
class ProductionDriftMonitor:
    """漂移监控控制循环的教学实现。"""

    def __init__(self, reference_df: pd.DataFrame, config: DriftMonitorConfig):
        self.reference_df = reference_df
        self.config = config
        self.drift_history = []

    def check_drift(self, current_df: pd.DataFrame, timestamp: str) -> dict:
        """检查是否存在漂移；若检测到漂移则返回告警。"""
        if len(current_df) < self.config.min_samples_for_check:
            return {"status": "insufficient_data", "samples": len(current_df)}
        summary = checked_drift_analysis(
            reference=self.reference_df,
            current=current_df,
            features=self.config.feature_columns,
            psi_warning_threshold=self.config.psi_warning_threshold,
            psi_critical_threshold=self.config.psi_critical_threshold,
            domain_auc_warning_threshold=self.config.domain_auc_warning_threshold,
            domain_auc_critical_threshold=self.config.domain_auc_critical_threshold,
        )
        result = summarize_drift_check(summary, self.config, timestamp)
        self.drift_history.append(result)
        return result

    def get_dashboard_data(self) -> pd.DataFrame:
        """获取漂移历史，供仪表板可视化。"""
        return pd.DataFrame(self.drift_history)

    def should_retrain(self, performance_degraded: bool, lookback: int = 5) -> tuple[bool, str]:
        """要求模型表现退化，且回看期内任意位置的告警次数达到要求。"""
        if not performance_degraded:
            return False, "No realized-performance degradation supplied"
        if len(self.drift_history) < lookback:
            return False, "Insufficient history"
        recent = self.drift_history[-lookback:]
        return alert_count_condition([record["status"] for record in recent])


# %%
# 使用示例
config = DriftMonitorConfig(
    feature_columns=crypto_features,
    psi_warning_threshold=PSI_WARNING_THRESHOLD,
    psi_critical_threshold=PSI_CRITICAL_THRESHOLD,
    domain_auc_warning_threshold=DOMAIN_AUC_WARNING_THRESHOLD,
    domain_auc_critical_threshold=DOMAIN_AUC_CRITICAL_THRESHOLD,
)

monitor = ProductionDriftMonitor(baseline_crypto, config)

# 将监控器应用于选定的事件窗口
print("Production Drift Monitoring Simulation:")
print("=" * 60)

for period, data in regimes.items():
    result = monitor.check_drift(data, period)

    status_emoji = (
        "[ALERT]"
        if result["status"] == "CRITICAL"
        else "[WARN]"
        if result["status"] == "WARNING"
        else "[OK]"
    )
    print(f"\n{status_emoji} {result['timestamp']}")
    print(f"   Status: {result['status']}")
    print(f"   Max PSI: {result['max_psi']:.4f}")
    print(f"   Domain AUC: {result['domain_auc']:.4f}")
    print(f"   Most Drifted: {result['most_drifted_feature']}")

# 检查是否需要再训练
should_retrain, reason = monitor.should_retrain(performance_degraded=False, lookback=4)
print(f"\n{'=' * 60}")
print(f"Retraining Recommendation: {'YES [RETRAIN]' if should_retrain else 'NO [OK]'}")
print(f"Reason: {reason}")

# %% [markdown]
# 本模拟展示的是运行决策规则，而非经过生产环境调优的阈值。最近 `lookback` 次检查中，无论出现在何处，只要有两次严重告警或三次警告，就满足告警计数条件。所选事件窗口并非连续日历时期；再训练仍要求有标签的模型表现已经恶化。

# %% [markdown]
# ---
#
# <a id="part-9-best-practices-and-recommendations"></a>
#
# ## 第 9 部分：最佳实践与建议
#
# <a id="when-to-use-each-method"></a>
#
# ### 各方法的适用场景
#
# | 方法 | 最适用于 | 局限 |
# |--------|----------|-------------|
# | **PSI** | 监管合规、快速检查 | 对分箱敏感，忽略顺序信息 |
# | **Wasserstein** | 连续特征、便于解释 | 每次只能分析一个特征 |
# | **域分类器** | 多变量漂移、复杂模式 | 需要更多数据，可解释性较低 |
#
# <a id="demonstration-workflow"></a>
#
# ### 演示工作流程
#
# 1. **定期审查**：将当前一个月的窗口与参考窗口进行比较。
# 2. **小时级数据行**：将行频率视为输入粒度，而非监控频率。
# 3. **警告或严重告警**：调查受影响的特征和运行状态。
# 4. **再训练决策**：要求回看期内的告警计数达到规定次数，并且模型表现发生退化。
#
# <a id="what-goes-wrong"></a>
#
# ### 常见问题
#
# 1. **每次告警都再训练。** 每次再训练都会使用更短、更新的窗口拟合模型，这会提高模型方差，并使下次告警更早到来。漂移告警是进一步检查的理由，而非立即重新拟合的理由。
# 2. **将特征漂移视为模型失效。** 输入发生变化并不意味着输入与结果之间的关系也发生变化。模型可以在从未见过的分布上保持完全正常，也可以在与训练数据完全相同的分布上失效——后者属于概念漂移，而这些指标都检测不到。
# 3. **在样本量不足以支撑指标时发出告警。** 只用几百行计算的 PSI 可能在相邻窗口间大幅波动，但背后并没有真实变化。告警阈值和窗口大小必须共同设定。
# 4. **监控输入，却不监控结果。** 只有当漂移导致模型表现退化时，它才有实际意义。监控器若从不将两者关联起来，就只是在报告天气。

# %% [markdown]
# <a id="drift-detection-quick-reference"></a>
#
# ### 漂移检测速查
#
# 两种指标的告警区间均由笔记本顶部打印的参数决定。
#
# **行动矩阵**
#
# | 漂移状态 | 模型表现 | 行动 |
# |-------------|-------------|--------|
# | 有漂移 | 正常 | 继续监控，不进行再训练 |
# | 有漂移 | 下降 | 应用回看期内任意 N 次告警的再训练规则 |
# | 无漂移 | 下降 | 检查是否存在概念漂移 |
# | 无漂移 | 正常 | 继续监控 |

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
etf_psi_rank = sorted(psi_results.items(), key=lambda item: item[1].psi, reverse=True)
peak_quarter = drift_df.loc[drift_df["avg_psi"].idxmax()]
crypto_psi_columns = [f"psi_{feature}" for feature in crypto_features]
crypto_peak_column = crypto_drift_df[crypto_psi_columns].max().idxmax()
crypto_peak_feature = crypto_peak_column.removeprefix("psi_")
crypto_peak_value = crypto_drift_df[crypto_peak_column].max()
critical_alerts = sum(record["status"] == "CRITICAL" for record in monitor.drift_history)
display(
    Markdown(
        f"Across the ETF features, **{etf_psi_rank[0][0]}** carries the largest PSI at "
        f"**{etf_psi_rank[0][1].psi:.2f}**. Mean PSI across the quarterly panel peaks in "
        f"**{peak_quarter['quarter_label']}** at **{peak_quarter['avg_psi']:.2f}**. On the crypto "
        f"panel the "
        f"largest single reading is **{crypto_peak_feature}** at **{crypto_peak_value:.2f}**. The "
        f"production monitor raised **{critical_alerts} critical alerts** over its history."
    )
)

# %% [markdown]
# 1. **用站得住脚的参考窗口衡量漂移。** 这里的每个数值都是比较结果，因此都会继承基线所包含的特征。若基线取自平静时期，普通波动也会看起来像漂移；若基线涵盖一场危机，下一场危机就会被吸收到参考分布中，检测结果将毫无变化。
#
# 2. **查看分箱层面的分解结果，而不只看指数。** PSI 是各分箱贡献的总和；均匀移动或某个分箱被清空，都可能得到相同的总值。通常只有后一种情况属于数据问题，也只有分解结果能将两者区分开来。
#
# 3. **除逐特征检查外，也要进行多变量检查。** 各特征可能都仍处于自己的历史范围内，但它们的联合分布已经发生变化——例如相关性失效，或出现过去从未有过的组合。用于区分两个样本的分类器可以发现这一点，而逐特征指数做不到。
#
# 4. **按时间块划分域分类器的交叉验证折，而不是随机划分。** 相邻行几乎相同，因此随机划分会让分类器记住不同时间段，即使并不存在漂移，也能获得高分。这正是检测漂移与检测自相关之间的区别。
#
# 5. **根据被监控市场的变化速度设置监控频率。** 这里的 ETF 事件历经数个季度，而加密货币事件只持续数日。若每月审查一次，监控器能发现前者，却要在后者已造成影响很久之后才获知。
#
# 6. **再训练前同时要求漂移和表现退化。** 仅有漂移是进一步调查的理由。只因漂移就再训练，每次都会缩短训练窗口，并使下次告警更容易出现；这会形成循环，而非控制机制。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 告警阈值采用的是常见经验规则。这里没有用已知漂移情况的时期校准这些阈值，因此它们体现的是经验规则的界限，而非这组数据所对应的界限。
# - 两个面板中的窗口都是围绕已知发生漂移的事件手工选择的。这适合展示各项指标的工作方式，却不适合估计普通情况下的告警频率；生产环境阈值必须根据普通情况进行设定。
# - 漂移检测没有与模型表现同时跟踪。再训练规则将表现退化作为第二个条件，而本笔记本提供的是该标志，并未实际衡量表现；因此这里只演示从漂移到表现再到决策的流程，没有真正闭合该流程。
# - PSI 取决于分箱方式。这里固定使用参考样本分位数分箱；若使用不同的分箱数量，每个报告值都会改变。
#
# **下一节**：`08_ml_exit_signals` 将构建双模型入场与退出架构，以替代 `02_exit_strategies` 中介绍的退出规则。
#
# **教材对应内容**：第 19 章第 19.7 和 19.8 节。

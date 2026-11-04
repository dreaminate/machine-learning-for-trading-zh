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

# %% [markdown] tags=[]
# <a id="conformal-prediction-for-gradient-boosting-models"></a>
#
# # 梯度提升模型的保形预测
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.5 节**：从解释扩展到不确定性与稳健性
#
# > **运行配置**：在 CPU 上使用 `ml4t`。LightGBM 模型采用固定线程数的确定性 CPU 设置。GPU 训练可能更快，但并行直方图累加即使使用固定种子也无法逐位复现。
#
#
# <a id="purpose"></a>
#
# ## 目的
# 本 Notebook 演示如何使用**保形预测（conformal prediction）**量化 GBM 的预测不确定性。还会检验金融观测存在时间依赖时，有限样本覆盖保证会在哪些方面减弱。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 从头为 GBM 回归实现切分保形预测（split conformal prediction）
# - 评估 ETF、加密资产和期货类别上的覆盖特性
# - 针对非平稳场景实现 CQR 和 ACI 扩展
# - 比较切分保形预测、QR、CQR 和 ACI 的区间表现
# - 将保形区间宽度用作仓位规模信号
#
# **预备条件**：需要来自 `case_studies/{etfs,crypto_perps_funding,cme_futures}/features/` 的特征数据集。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.5 节**：使用保形预测量化不确定性，结合 SHAP 漂移检测与保形反馈
# - **第 8 章**：特征工程（输入数据）
# - **第 19 章**：考虑不确定性的仓位规模
# - **相关内容**：`08_shap_analysis`（漂移检测）、`09_xai_limitations`（解释局限）

# %% [markdown] tags=[]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %% tags=[]
"""用于 GBM 的 Conformal Prediction：为金融预测构建预测区间。"""

import warnings

# lightgbm 必须在任何会导入 scikit-learn 的库（包括 ml4t.diagnostic）之前加载：
# 进程会使用最先加载的 OpenMP runtime；在 macOS ARM64 上，加载顺序错误会导致 LightGBM 后续的多线程拟合崩溃。
import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

# LightGBM 在带 eval_set 的数组上拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。仅屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

from utils.modeling import fold_temporal_frame, load_modeling_dataset, temporal_fold_index
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 = 全部标的
CONFORMAL_ALPHA = 0.10  # 预测区间覆盖率为 90%
SEED = 42
NUM_THREADS = 4
REFERENCE_INTERVAL_WIDTH = 0.20  # 固定的事前不确定性预算


# %% tags=[]
set_global_seeds(SEED)
CAL_FRACTION = 0.2  # 20% 校准集

# %% [markdown] tags=[]
# <a id="2-conformal-prediction-framework"></a>
#
# ## 2. 保形预测框架
#
# **切分保形预测（Split Conformal Prediction）**（Vovk et al., 2005; Lei et al., 2018）：
#
# 给定训练数据 $(X_1, Y_1), \ldots, (X_n, Y_n)$：
#
# 1. **切分**为正式训练集 $D_{\text{train}}$ 和校准集 $D_{\text{cal}}$
# 2. **训练**模型 $\hat{f}$，使用数据集 $D_{\text{train}}$
# 3. **计算**校准集 $(X_i, Y_i) \in D_{\text{cal}}$ 的残差 $R_i = |Y_i - \hat{f}(X_i)|$
# 4. **次序统计量**：$k = \min\{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil,
#    n_{\text{cal}}\}$，且 $\hat{q} = R_{(k)}$
# 5. **区间**：$C(X_{\text{new}}) = [\hat{f}(X_{\text{new}}) - \hat{q}, \hat{f}(X_{\text{new}}) + \hat{q}]$
#
# **保证**：对于可交换数据，$P(Y_{\text{new}} \in C(X_{\text{new}})) \geq 1 - \alpha$


# %% tags=[]
def embargo_steps_from_buffer(label_buffer: str, dates: np.ndarray) -> int:
    """将标签期限转换为观测日历上的决策时间步数。"""
    unit = label_buffer[-1].upper()
    value = int(label_buffer[:-1])
    unit_ns = {"D": 86_400_000_000_000, "H": 3_600_000_000_000}
    if unit not in unit_ns:
        raise ValueError(f"Unsupported label buffer: {label_buffer}")

    unique_dates = np.unique(dates.astype("datetime64[ns]"))
    median_step_ns = int(
        np.median(np.diff(unique_dates).astype("timedelta64[ns]").astype(np.int64))
    )
    return max(1, int(np.ceil(value * unit_ns[unit] / median_step_ns)))


# %% [markdown] tags=[]
# <a id="purged-calibration-split"></a>
#
# ### 清理后的校准集切分
#
# 校准集为训练时间戳去重后的最后 `CAL_FRACTION` 部分。其前面的观测会至少清理一个完整的标签期限，避免任何前瞻标签从正式训练集跨入校准集。按时间戳分组还能确保面板中的每个日期完整地位于边界的一侧。


# %% tags=[]
def chronological_calibration_masks(
    dates: np.ndarray, cal_frac: float, embargo_steps: int
) -> tuple[np.ndarray, np.ndarray, np.datetime64, np.datetime64]:
    """返回正式训练集和校准集的掩码，并在两者之间设置隔离期。"""
    normalized_dates = dates.astype("datetime64[ns]")
    unique_dates = np.unique(normalized_dates)
    n_cal_dates = max(1, int(np.ceil(len(unique_dates) * cal_frac)))
    cal_start_idx = len(unique_dates) - n_cal_dates
    proper_end_idx = cal_start_idx - embargo_steps - 1
    if proper_end_idx < 0:
        raise ValueError("Not enough timestamps for calibration after applying the embargo")

    proper_end = unique_dates[proper_end_idx]
    cal_start = unique_dates[cal_start_idx]
    return normalized_dates <= proper_end, normalized_dates >= cal_start, proper_end, cal_start


# %% [markdown] tags=[]
# <a id="exact-finite-sample-order-statistic"></a>
#
# ### 精确的有限样本次序统计量
#
# 保形修正会直接选择排序后的第 $k$ 个分数。若将有限样本比例传给会进行插值的分位数 API，则可能选到下一个排名。


# %% tags=[]
def conformal_order_statistic(scores: np.ndarray, alpha: float) -> float:
    """返回一基索引排名 k 对应的精确有限样本 conformal 分数。"""
    values = np.asarray(scores)
    if values.size == 0:
        raise ValueError("Conformal calibration requires at least one score")
    rank = min(int(np.ceil((values.size + 1) * (1 - alpha))), values.size)
    return float(np.partition(values, rank - 1)[rank - 1])


# %% [markdown] tags=[]
# <a id="split-conformal-estimator"></a>
#
# ### 切分保形估计器


# %% tags=[]
class ConformalRegressor:
    """为任意回归模型提供 split conformal prediction 封装。"""

    def __init__(self, model_factory, alpha: float = 0.10, cal_frac: float = 0.2):
        self.model_factory = model_factory
        self.alpha = alpha
        self.cal_frac = cal_frac
        self.model = None
        self.conformal_width = None
        self.calibration_residuals = None

    def fit(self, X, y, dates, label_buffer: str) -> "ConformalRegressor":
        self.embargo_steps = embargo_steps_from_buffer(label_buffer, dates)
        proper_mask, cal_mask, proper_end, cal_start = chronological_calibration_masks(
            dates, self.cal_frac, self.embargo_steps
        )
        X_proper, X_cal = X[proper_mask], X[cal_mask]
        y_proper, y_cal = y[proper_mask], y[cal_mask]
        self.model = self.model_factory()
        self.model.fit(X_proper, y_proper)
        y_cal_pred = self.model.predict(X_cal)
        residuals = np.abs(y_cal - y_cal_pred)
        self.calibration_residuals = residuals
        self.conformal_width = conformal_order_statistic(residuals, self.alpha)
        self.calibration_bounds = (proper_end, cal_start)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        y_pred = self.model.predict(X)
        lower = y_pred - self.conformal_width
        upper = y_pred + self.conformal_width
        return y_pred, lower, upper


# %% [markdown] tags=[]
# <a id="deterministic-lightgbm-parameters"></a>
#
# ### 确定性 LightGBM 参数

# %% tags=[]
from sklearn.base import BaseEstimator, RegressorMixin


def deterministic_lgb_parameters(objective: str, alpha: float | None = None) -> dict:
    """构建本 notebook 所有模型共用的固定 CPU 配置。"""
    params = {
        "objective": objective,
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "verbose": -1,
        "seed": SEED,
        "data_random_seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": NUM_THREADS,
        "device_type": "cpu",
    }
    if alpha is not None:
        params["alpha"] = alpha
    return params


# %% [markdown] tags=[]
# <a id="lightgbm-estimator-wrapper"></a>
#
# ### LightGBM 估计器封装


# %% tags=[]
class LGBWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, n_rounds=200):
        self.n_rounds = n_rounds
        self.model_ = None

    def fit(self, X, y):
        params = deterministic_lgb_parameters("regression")
        train_data = lgb.Dataset(X, label=y)
        self.model_ = lgb.train(params, train_data, num_boost_round=self.n_rounds)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# %% [markdown] tags=[]
# <a id="wrapper-factory"></a>
#
# ### 封装工厂


# %% tags=[]
def lgb_model_factory():
    return LGBWrapper(n_rounds=200)


# %% [markdown] tags=[]
# <a id="3-load-multi-asset-data"></a>
#
# ## 3. 加载多资产数据
#
# 我们比较三个资产类别上的保形覆盖率；它们的收益分布和信噪比各不相同。

# %% tags=[]
ASSET_CONFIGS = [
    ("etfs", "fwd_ret_21d", "ETF"),
    ("crypto_perps_funding", "fwd_ret_8h", "Crypto"),
    ("cme_futures", "fwd_ret_5d", "Futures"),
]


# %% [markdown] tags=[]
# <a id="resolve-canonical-modeling-inputs"></a>
#
# ### 解析标准模型输入
#
# 加载器会连接各案例研究的金融类、模型类和标签产物。之后计算横截面 IC 时，组合实体键会保留面板的所有维度，包括 CME 的 product 和 position。由于加载器生成的合并框架只将折 0 的时间列用作 schema 占位符，下文会删除这些列，再连接专为该折拟合的时间状态。


# %% tags=[]
def replace_temporal_state(mds, temporal, fold_id: int) -> pl.DataFrame:
    """将加载器中的 schema 占位列替换为某一折的时间状态。"""
    frame = mds.dataset
    if temporal is None:
        return frame
    fold_temporal = fold_temporal_frame(
        temporal, fold_id, temporal_keys=mds.temporal_keys, schema=frame.schema
    )
    if fold_temporal.is_empty():
        raise ValueError(f"Temporal artifact has no rows for fold {fold_id}")
    return frame.drop(mds.temporal_feature_names).join(
        fold_temporal, on=mds.temporal_keys, how="left"
    )


# %% [markdown] tags=[]
# <a id="checking-the-outer-purge"></a>
#
# ### 检查外层清理区
#
# 上方的校准集切分自行设置隔离期，因此该边界根据构造已完成清理。外层训练/验证边界则不然。它来自案例研究的标准切分，本 notebook 只使用它，因此“每个边界都包含标签期限隔离”的说法，是关于输入产物的主张，而非本 notebook 执行的操作。
#
# 值得对其进行检查，而非照搬原来的说法：若切分文件不再包含期限间隔，训练期的前瞻标签就可能在验证期内确定，但下方的所有覆盖率数字仍可能看似合理。检查会统计面板本身在两个边界之间的时间戳数量；当日历中存在缺口时，标签期限应以这些时间戳为单位表示。


# %% tags=[]
def outer_purge_steps(unique_dates: np.ndarray, train_end, val_start) -> int:
    """计算训练结束与验证开始之间严格位于两者之间的观测时间戳数量。"""
    return int(((unique_dates > train_end) & (unique_dates < val_start)).sum())


# %% [markdown] tags=[]
# <a id="fold-specific-arrays"></a>
#
# ### 各折专用数组
#
# 合并后的框架会在转换前排序，以便在确定性的 CPU 拟合中保持行顺序、特征顺序和完整时间戳组稳定。按日期而非行偏移量创建掩码，可确保一个面板时间戳完全落在边界的一侧：若在多资产面板上按行偏移量切分，同一个决策日期会被拆到训练和验证两侧，造成时间戳泄漏，而非只产生较短的间隔。


# %% tags=[]
def build_fold_arrays(mds, split: dict, temporal: pl.DataFrame | None) -> dict:
    """构建包含自身已学习时间状态的标准数据折。"""
    frame = replace_temporal_state(mds, temporal, int(split["fold"]))

    entity = pl.concat_str(
        [pl.col(col).cast(pl.String) for col in mds.entity_cols], separator="|"
    ).alias("__entity")
    frame = frame.filter(pl.col(mds.label_col).is_finite()).with_columns(entity)
    frame = frame.sort([mds.date_col, "__entity"])
    dates = frame[mds.date_col].to_numpy()
    train_start, train_end, val_start, val_end = (
        np.datetime64(split[key].to_datetime64())
        for key in ("train_start", "train_end", "val_start", "val_end")
    )
    embargo_steps = embargo_steps_from_buffer(mds.label_buffer, dates)
    purge_steps = outer_purge_steps(np.unique(dates.astype("datetime64[ns]")), train_end, val_start)
    if purge_steps < embargo_steps:
        raise ValueError(
            f"fold {int(split['fold'])}: {purge_steps} timestamp(s) lie between the training "
            f"end {train_end} and the validation start {val_start}, short of the "
            f"{embargo_steps} that a {mds.label_buffer} label horizon needs. A forward label "
            f"from training resolves inside validation, so the coverage below would be "
            f"measured on leaked outcomes."
        )
    train_mask = (dates >= train_start) & (dates <= train_end)
    val_mask = (dates >= val_start) & (dates <= val_end)
    X = frame.select(mds.feature_names).to_numpy()
    return {
        "fold": int(split["fold"]),
        "X_train": X[train_mask],
        "y_train": frame[mds.label_col].to_numpy()[train_mask],
        "dates_train": dates[train_mask],
        "X_val": X[val_mask],
        "y_val": frame[mds.label_col].to_numpy()[val_mask],
        "dates_val": dates[val_mask],
        "symbols_val": frame["__entity"].to_numpy()[val_mask],
        "embargo_steps": embargo_steps,
        "purge_steps": purge_steps,
    }


# %% [markdown] tags=[]
# 每项时间产物都必须包含请求的所有标准折 ID。此显式映射记录了切分记录与其学得的特征状态之间的来源关系。


# %% tags=[]
processed_datasets = {}

for cs_id, label, display_name in ASSET_CONFIGS:
    try:
        mds = load_modeling_dataset(cs_id, label, max_symbols=MAX_SYMBOLS)
        temporal = mds.temporal_by_fold
        requested_splits = mds.splits[:5]
        if temporal is not None:
            available_folds = set(
                temporal_fold_index(temporal, mds.date_col)["fold"].unique().to_list()
            )
            required_folds = {int(split["fold"]) for split in requested_splits}
            if not required_folds.issubset(available_folds):
                raise ValueError(
                    f"Missing temporal folds: {sorted(required_folds - available_folds)}"
                )

        fold_data = [build_fold_arrays(mds, split, temporal) for split in requested_splits]
        processed_datasets[display_name] = {
            "fold_data": fold_data,
            "feature_cols": mds.feature_names,
            "label_buffer": mds.label_buffer,
        }
        tightest = min(fold["purge_steps"] for fold in fold_data)
        print(
            f"  {display_name}: {len(fold_data)} fold-aware matrices "
            f"({len(mds.feature_names)} features; embargo={mds.label_buffer}); "
            f"tightest outer purge {tightest} step(s) against {fold_data[0]['embargo_steps']} "
            f"required"
        )
    except FileNotFoundError as missing:
        # 唯一可以接受的缺失情形：读者尚未构建此案例研究所需的输入。
        print(f"  {display_name}: skipped, inputs not built ({missing})")

if not processed_datasets:
    raise RuntimeError(
        "no asset class loaded - every one was skipped. A conformal interval needs a fitted "
        "model, so there is nothing below this cell to render."
    )
print(f"\nLoaded {len(processed_datasets)} asset classes")

# %% [markdown] tags=[]
# <a id="4-conformal-prediction-evaluation"></a>
#
# ## 4. 保形预测评估
#
# 我们使用各案例研究在留出集之前的标准 walk-forward 折。上方根据 `setup.yaml` 中配置的标签期限检查了每个外层训练/验证边界，而非假定其已包含该期限间隔；每个训练折内的校准切分也会在边界上应用相同的隔离期。声明的留出集不会用于模型拟合、校准、方法比较或结果解读。


# %% [markdown] tags=[]
# 每一折都在标准训练窗口中拟合模型，在该窗口内再次清理后执行校准，并在对应的验证日期上评估一次。


# %% tags=[]
def run_conformal_splits(
    fold_data: list[dict],
    label_buffer: str,
    alpha: float,
    n_splits: int,
) -> list[dict]:
    fold_results = []

    for fold in fold_data[:n_splits]:
        if len(fold["X_train"]) < 200 or len(fold["X_val"]) < 50:
            continue

        conformal = ConformalRegressor(lgb_model_factory, alpha=alpha)
        conformal.fit(fold["X_train"], fold["y_train"], fold["dates_train"], label_buffer)
        y_pred, lower, upper = conformal.predict(fold["X_val"])
        fold_results.append(
            {
                "y_true": fold["y_val"],
                "y_pred": y_pred,
                "dates": fold["dates_val"],
                "symbols": fold["symbols_val"],
                "lower": lower,
                "upper": upper,
                "half_width": conformal.conformal_width,
                "fold": fold["fold"],
                "embargo_steps": conformal.embargo_steps,
            }
        )
    return fold_results


# %% [markdown] tags=[]
# <a id="cross-sectional-information-coefficient"></a>
#
# ### 横截面信息系数


# %% tags=[]
def mean_cross_sectional_ic(dates, symbols, predictions, returns) -> float:
    """基于唯一的时间戳—实体键，计算逐日 Spearman IC 的均值。"""
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": predictions})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": returns})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% [markdown] tags=[]
# <a id="metric-aggregation"></a>
#
# ### 汇总指标


# %% tags=[]
def summarize_conformal_results(results: list[dict], alpha: float) -> dict | None:
    if not results:
        return None

    y_true_all = np.concatenate([r["y_true"] for r in results])
    y_pred_all = np.concatenate([r["y_pred"] for r in results])
    dates_all = np.concatenate([r["dates"] for r in results])
    symbols_all = np.concatenate([r["symbols"] for r in results])
    lower_all = np.concatenate([r["lower"] for r in results])
    upper_all = np.concatenate([r["upper"] for r in results])

    coverage = ((y_true_all >= lower_all) & (y_true_all <= upper_all)).mean()
    ic = mean_cross_sectional_ic(dates_all, symbols_all, y_pred_all, y_true_all)
    avg_width = np.mean(upper_all - lower_all)

    return {
        "coverage": coverage,
        "target_coverage": 1 - alpha,
        "coverage_error": abs(coverage - (1 - alpha)),
        "ic": ic,
        "avg_width": avg_width,
        "n_samples": len(y_true_all),
        "results": results,
    }


# %% [markdown] tags=[]
# <a id="conformal-evaluation-wrapper"></a>
#
# ### 保形评估封装


# %% tags=[]
def evaluate_conformal(
    fold_data: list[dict],
    label_buffer: str,
    alpha: float = 0.10,
    n_splits: int = 5,
) -> dict | None:
    results = run_conformal_splits(
        fold_data,
        label_buffer,
        alpha=alpha,
        n_splits=n_splits,
    )
    return summarize_conformal_results(results, alpha)


# %% tags=[]
all_metrics = {}

for asset_name, data in processed_datasets.items():
    metrics = evaluate_conformal(
        data["fold_data"],
        data["label_buffer"],
        alpha=CONFORMAL_ALPHA,
        n_splits=5,
    )
    if metrics:
        all_metrics[asset_name] = metrics

# %% tags=[]
eval_df = pl.DataFrame(
    [
        {
            "symbol": name,
            "coverage": round(m["coverage"], 3),
            "target": round(m["target_coverage"], 2),
            "coverage_error": round(m["coverage_error"], 3),
            "IC": round(m["ic"], 3),
            "interval_width": round(m["avg_width"], 5),
            "n_samples": m["n_samples"],
        }
        for name, m in all_metrics.items()
    ]
)
eval_df

# %% [markdown] tags=[]
# **解读**：即使完整保留时间戳组并使用与标签期限相同的隔离期，上表覆盖率也未达到名义目标：一个资产类别覆盖过度，其他类别则覆盖不足。有限样本保证假设校准残差与验证残差可交换；金融残差会随时间变化，因此 walk-forward 结果说明仍需检查实际覆盖率。应分别解读两列：覆盖率最接近目标的资产类别并非 IC 最高的类别，而且任何一列都不能推导另一列。

# %% [markdown] tags=[]
# <a id="5-coverage-visualization"></a>
#
# ## 5. 覆盖率可视化


# %% tags=[]
def label_coverage_bars(ax, bars, values) -> None:
    """将百分比标签放在覆盖率柱形上方。"""
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{value:.1%}",
            ha="center",
        )


assets = list(all_metrics.keys())
coverages = [all_metrics[a]["coverage"] for a in assets]
ics = [all_metrics[a]["ic"] for a in assets]


# %% [markdown] tags=[]
# 并列视图将校准与预测排序区分开来：实际覆盖率与名义目标比较，IC 则与无信息基线零值比较。


# %% tags=[]
if all_metrics:
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"])

    ax1 = axes[0]
    bars = ax1.bar(assets, coverages, color=COLORS["blue"])
    ax1.axhline(
        1 - CONFORMAL_ALPHA,
        linestyle="--",
        color=COLORS["amber"],
        linewidth=1.5,
    )
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_ylim(0, 1)
    format_pct_axis(ax1)
    add_message_title(
        ax1,
        "Empirical coverage by asset class",
        subtitle=f"Nominal target {1 - CONFORMAL_ALPHA:.0%}; purged walk-forward validation",
    )
    label_coverage_bars(ax1, bars, coverages)

    ax2 = axes[1]
    ax2.bar(assets, ics, color=COLORS["slate"])
    ax2.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
    ax2.set_ylabel("Mean daily Spearman IC")
    add_message_title(
        ax2,
        "Mean daily rank IC by asset class",
        subtitle="Cross-sectional IC on the same validation folds",
    )

    show_with_alt(
        fig,
        "Two bar panels stacked on a shared asset-class axis. Above: empirical coverage "
        "per asset class, each bar labelled, against a line at the nominal target. "
        "Below: mean daily Spearman IC for the same folds, against a line at zero.",
    )

# %% [markdown] tags=[]
# <a id="6-conformal-variants-split-cqr-and-adaptive"></a>
#
# ## 6. 保形预测变体：切分保形、CQR 与自适应方法
#
# | 方法 | 核心思路 | 优势 | 局限 |
# |--------|-----------|----------|------------|
# | **切分保形预测（Split Conformal）** | 校准绝对残差 | 数据可交换时提供有限样本覆盖保证 | 对称区间 |
# | **分位数回归（QR）** | 直接学习上下分位数 | 非对称区间 | 不提供有限样本保证 |
# | **保形化分位数回归（CQR）** | 分位数模型 + 保形校准 | 非对称且经过校准 | 需要两个模型和校准切分 |
# | **自适应保形推断（ACI）** | 在线更新失覆盖目标 | 跟踪市场状态变化 | 对在线更新超参数敏感 |

# %% [markdown] tags=[]
# 下文专门分析 ETF 验证折；图表标题、覆盖率表下的解读及要点总结均与之对应。因此这里明确指定资产类别，而不沿用最先加载的类别。

# %% tags=[]
COMPARISON_ASSET = "ETF"

if processed_datasets:
    if COMPARISON_ASSET not in processed_datasets:
        raise RuntimeError(
            f"the method comparison is written about {COMPARISON_ASSET} results, and only "
            f"{sorted(processed_datasets)} loaded. Build case_studies/etfs/ features, or change "
            f"COMPARISON_ASSET and the interpretation below together - the prose reads one "
            f"specific fold and does not transfer."
        )
    test_asset = COMPARISON_ASSET
    test_data = processed_datasets[test_asset]
    comparison_fold = test_data["fold_data"][0]

    X_tr = comparison_fold["X_train"]
    y_tr = comparison_fold["y_train"]
    dates_tr = comparison_fold["dates_train"]
    X_te = comparison_fold["X_val"]
    y_te = comparison_fold["y_val"]
    dates_te = comparison_fold["dates_val"]
    symbols_te = comparison_fold["symbols_val"]

    conformal = ConformalRegressor(lgb_model_factory, alpha=CONFORMAL_ALPHA)
    conformal.fit(X_tr, y_tr, dates_tr, test_data["label_buffer"])
    y_pred_conf, lower_conf, upper_conf = conformal.predict(X_te)

    coverage_conf = ((y_te >= lower_conf) & (y_te <= upper_conf)).mean()
    width_conf = np.mean(upper_conf - lower_conf)

# %% [markdown] tags=[]
# <a id="train-quantile-regression-models"></a>
#
# ### 训练分位数回归模型


# %% tags=[]
def train_quantile_model(X: np.ndarray, y: np.ndarray, alpha: float, n_rounds: int = 200):
    """拟合确定性的 CPU LightGBM 分位数模型。"""
    train_data = lgb.Dataset(X, label=y)
    return lgb.train(
        deterministic_lgb_parameters("quantile", alpha),
        train_data,
        num_boost_round=n_rounds,
    )


# %% [markdown] tags=[]
# 未校准基线在完整的外层训练窗口上拟合两个分位数。它不会接触验证折；该折用于方法比较，而非最终留出集估计。


# %% tags=[]
if processed_datasets:
    lower_q = CONFORMAL_ALPHA / 2
    upper_q = 1 - CONFORMAL_ALPHA / 2
    n_rounds = 200

    model_lower = train_quantile_model(X_tr, y_tr, lower_q, n_rounds)
    model_upper = train_quantile_model(X_tr, y_tr, upper_q, n_rounds)

    lower_qr = model_lower.predict(X_te)
    upper_qr = model_upper.predict(X_te)

    coverage_qr = ((y_te >= lower_qr) & (y_te <= upper_qr)).mean()
    width_qr = np.mean(upper_qr - lower_qr)

# %% [markdown] tags=[]
# <a id="conformalized-quantile-regression-cqr"></a>
#
# ### 保形化分位数回归（CQR）
#
# $$s_i = \max\left(\hat{q}_{\ell}(x_i) - y_i,\ y_i - \hat{q}_{u}(x_i)\right), \quad
# \hat{q}_{\mathrm{cqr}} = Q_{1-\alpha}(s)$$
#
# $$C_{\mathrm{CQR}}(x) = [\hat{q}_{\ell}(x) - \hat{q}_{\mathrm{cqr}},\ \hat{q}_{u}(x) + \hat{q}_{\mathrm{cqr}}]$$

# %% tags=[]
if processed_datasets:
    cqr_embargo_steps = embargo_steps_from_buffer(test_data["label_buffer"], dates_tr)
    proper_mask, cal_mask, cqr_train_end, cqr_cal_start = chronological_calibration_masks(
        dates_tr, CAL_FRACTION, cqr_embargo_steps
    )
    X_tr_q, y_tr_q = X_tr[proper_mask], y_tr[proper_mask]
    X_cal_q, y_cal_q = X_tr[cal_mask], y_tr[cal_mask]

    model_lower_cqr = train_quantile_model(X_tr_q, y_tr_q, lower_q, n_rounds)
    model_upper_cqr = train_quantile_model(X_tr_q, y_tr_q, upper_q, n_rounds)

    lower_cal = model_lower_cqr.predict(X_cal_q)
    upper_cal = model_upper_cqr.predict(X_cal_q)
    cqr_scores = np.maximum(lower_cal - y_cal_q, y_cal_q - upper_cal)

    cqr_qhat = conformal_order_statistic(cqr_scores, CONFORMAL_ALPHA)

# %% tags=[]
if processed_datasets:
    lower_cqr = model_lower_cqr.predict(X_te) - cqr_qhat
    upper_cqr = model_upper_cqr.predict(X_te) + cqr_qhat

    coverage_cqr = ((y_te >= lower_cqr) & (y_te <= upper_cqr)).mean()
    width_cqr = np.mean(upper_cqr - lower_cqr)


# %% [markdown] tags=[]
# <a id="adaptive-conformal-inference-aci"></a>
#
# ### 自适应保形推断（ACI）
#
# ACI 会在线更新实际失覆盖目标，并根据滚动残差缓冲区重新计算区间宽度。前瞻标签只有在完整预测期限过去后，才会进入该缓冲区。

# %% tags=[]
def compute_adaptive_intervals(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: np.ndarray,
    cal_scores: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.01,
    window: int = 250,
    label_horizon_steps: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = list(cal_scores[-window:])
    alpha_t = alpha
    alpha_path = np.empty_like(y_pred)
    lower = np.empty_like(y_pred)
    upper = np.empty_like(y_pred)
    normalized_dates = dates.astype("datetime64[ns]")

    unique_dates = np.unique(normalized_dates)
    for date_idx, timestamp in enumerate(unique_dates):
        if date_idx >= label_horizon_steps:
            matured_timestamp = unique_dates[date_idx - label_horizon_steps]
            matured_mask = normalized_dates == matured_timestamp
            misses = (y_true[matured_mask] < lower[matured_mask]) | (
                y_true[matured_mask] > upper[matured_mask]
            )
            alpha_t = float(np.clip(alpha_t + gamma * (alpha - misses.mean()), 0.01, 0.30))
            scores.extend(np.abs(y_true[matured_mask] - y_pred[matured_mask]))
            if len(scores) > window:
                scores = scores[-window:]

        date_mask = normalized_dates == timestamp
        q_t = conformal_order_statistic(np.asarray(scores), alpha_t)
        lower[date_mask] = y_pred[date_mask] - q_t
        upper[date_mask] = y_pred[date_mask] + q_t
        alpha_path[date_mask] = alpha_t

    return lower, upper, alpha_path


# %% tags=[]
if processed_datasets:
    lower_aci, upper_aci, alpha_path = compute_adaptive_intervals(
        y_pred_conf,
        y_te,
        dates_te,
        conformal.calibration_residuals,
        alpha=CONFORMAL_ALPHA,
        gamma=0.01,
        window=250,
        label_horizon_steps=conformal.embargo_steps,
    )
    coverage_aci = ((y_te >= lower_aci) & (y_te <= upper_aci)).mean()
    width_aci = np.mean(upper_aci - lower_aci)

# %% tags=[]
comparison_df = (
    pl.DataFrame(
        {
            "method": [
                "Split Conformal",
                "Quantile Regression",
                "Conformalized Quantile (CQR)",
                "Adaptive Conformal (ACI)",
                "Target",
            ],
            "coverage": [
                round(coverage_conf, 3),
                round(coverage_qr, 3),
                round(coverage_cqr, 3),
                round(coverage_aci, 3),
                round(1 - CONFORMAL_ALPHA, 2),
            ],
            "interval_width": [
                round(width_conf, 5),
                round(width_qr, 5),
                round(width_cqr, 5),
                round(width_aci, 5),
                None,
            ],
        }
    )
    if processed_datasets
    else pl.DataFrame()
)
comparison_df

# %% tags=[]
# 共享子样本中的可视化索引
if processed_datasets:
    unique_symbols, symbol_counts = np.unique(symbols_te, return_counts=True)
    display_symbol = unique_symbols[np.argmax(symbol_counts)]
    symbol_idx = np.flatnonzero(symbols_te == display_symbol)
    n_show = min(200, len(symbol_idx))
    idx = symbol_idx[-n_show:]
    x_dates = dates_te[idx]

# %% tags=[]
if processed_datasets:
    methods = [
        ("Split conformal", lower_conf, upper_conf, COLORS["slate"]),
        ("Quantile regression", lower_qr, upper_qr, COLORS["amber"]),
        ("Conformalized quantile", lower_cqr, upper_cqr, COLORS["neutral"]),
        ("Adaptive conformal", lower_aci, upper_aci, COLORS["blue"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"], sharex=True, sharey=True)
    for ax, (method, lower, upper, color) in zip(axes.flat, methods, strict=True):
        ax.fill_between(x_dates, 100 * lower[idx], 100 * upper[idx], alpha=0.18, color=color)
        ax.scatter(x_dates, 100 * y_te[idx], s=5, color=COLORS["blue"], zorder=3)
        add_message_title(ax, method, subtitle=f"{display_symbol}; final {n_show} validation dates")
        ax.set_ylabel("Forward return (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Validation date")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.suptitle(
        f"Prediction intervals through time, {test_asset}",
        x=0.01,
        ha="left",
    )
    show_with_alt(
        fig,
        "A two-by-two grid of panels sharing both axes, one per interval method. Each "
        "panel shades the method's prediction interval as a band across the final "
        "validation dates, with the realized forward returns overlaid as points.",
    )

# %% tags=[]
if processed_datasets:
    fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
    ax.plot(x_dates, alpha_path[idx], color=COLORS["slate"], linewidth=1.8)
    ax.axhline(CONFORMAL_ALPHA, color=COLORS["amber"], linestyle="--", linewidth=1.5)
    ax.set_xlabel("Validation date")
    ax.set_ylabel(r"Miscoverage target $\alpha_t$")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    add_message_title(
        ax,
        "Adaptive miscoverage target through time",
        subtitle=f"{display_symbol}; nominal miscoverage {CONFORMAL_ALPHA:.0%}",
    )
    show_with_alt(
        fig,
        "The adaptive miscoverage target against validation date, drawn against a dashed "
        "line at the nominal level, with the steps showing where an outcome matured.",
    )

# %% [markdown] tags=[]
# **解读**（经过清理的 2023 年 ETF 验证折），根据上表：
# - 切分保形预测的覆盖不足最严重，说明当后续残差市场状态急剧变化时，固定校准分位数可能失效。
# - 分位数回归得到的区间最窄，但仍覆盖不足；而且它本身不提供保形覆盖保证。
# - 四种方法中只有 CQR 达到了名义目标，因为它校准的是非对称分位数模型，而非一个对称宽度。
# - ACI 使用了四种方法中最宽的区间，但仍未达到目标，因为每次更新都必须等待前瞻结果确定。
# 在这里，区间宽度与覆盖率并不同步：区间最宽的方法并非最接近目标者，这正是比较要揭示的重点。

# %% [markdown] tags=[]
# <a id="7-position-sizing-application"></a>
#
# ## 7. 仓位规模应用
#
# 区间较宽表示不确定性较高，因此仓位应相应减小。固定的事前预算 `REFERENCE_INTERVAL_WIDTH` 用于确定缩放比例，避免各折依赖其他时期观测到的区间宽度：
#
# $$\text{Relative Exposure} = \frac{B}{\text{Interval Width}}$$


# %% [markdown] tags=[]
# 缩放函数仅依赖各折的校准宽度和固定预算。因此，改变其他折不会影响已展示的敞口。


# %% tags=[]
def fixed_budget_exposure(widths: list[float], budget: float) -> np.ndarray:
    """按照事前固定的不确定性预算缩放区间宽度。"""
    width_array = np.asarray(widths)
    if np.any(width_array <= 0):
        raise ValueError("Interval widths must be positive")
    return budget / width_array


# %% tags=[]
if all_metrics:
    example_metrics = list(all_metrics.values())[0]
    widths = [2 * r["half_width"] for r in example_metrics["results"]]
    position_sizes = fixed_budget_exposure(widths, REFERENCE_INTERVAL_WIDTH)

    sizing_df = pl.DataFrame(
        {
            "fold": list(range(len(widths))),
            "interval_width": [round(w, 5) for w in widths],
            "relative_exposure": [round(p, 2) for p in position_sizes],
        }
    )
else:
    sizing_df = pl.DataFrame()
sizing_df

# %% [markdown] tags=[]
# 区间较窄（置信度较高）时增加敞口；区间较宽（不确定性较高）时降低敞口。此处预算仅用于示例，并非估计得出的最优值。第 19 章将不确定性与收益预测、风险约束结合起来，形成完整的仓位规模规则。
#
# 静态切分保形预测的区间宽度在重新校准前保持不变。自适应保形方法则可在前瞻结果确定后更新残差缓冲区，在不使用尚不可用标签的前提下，调整后续区间宽度。第 12.5 节将该更新周期与基于 SHAP 的漂移监控联系起来。

# %% [markdown] tags=[]
# <a id="8-key-takeaways"></a>
#
# ## 8. 要点总结
#
# 1. **始终验证实际覆盖率**：经过清理的 walk-forward 折中，没有任何资产类别达到名义目标；其中一个覆盖过度，其余均覆盖不足。金融面板数据并不严格满足可交换性，因此理论保证不能取代按时间顺序进行的实证检查。
#
# 2. **自适应性可能比区间宽度更重要**：在 2023 年 ETF 验证折上，只有 CQR 达到目标；ACI 的区间在四种方法中最宽，却仍未达标，因为残差市场状态在其下方发生了变化。区间更宽不代表覆盖更好。
#
# 3. **封装方式应与估计器匹配**：切分保形预测和 ACI 可封装点预测模型，且无需假设误差分布。QR 和 CQR 则需要能够学习条件分位数的估计器。
#
# 4. **风险管理**：区间宽度可自然地作为仓位规模的不确定性信号。区间越宽，仓位自动缩小。第 19 章会将保形区间宽度纳入 Kelly 仓位管理。
#
# **下一步**：与保形不确定性互补的 SHAP 漂移检测见 `08_shap_analysis`；仓位规模方法见第 19 章。

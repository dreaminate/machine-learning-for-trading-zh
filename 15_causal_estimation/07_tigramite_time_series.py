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
# <a id="time-series-causal-discovery-with-pcmci"></a>
#
# # 使用 PCMCI 发现时间序列因果关系
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
# **章节参考**：PCMCI 理论和 ADIA Lab 的研究见第 15.6 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 展示**因果发现**：不预先指定 DAG，而是从时间序列数据中学习因果结构。我们将 PCMCI 与传统 Granger 因果检验进行比较，并展示如何在多资产金融时间序列中发现领先-滞后关系。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - LO1：应用 PCMCI 算法发现时间序列中的因果关系。
# - LO2：比较 Granger 因果检验的局限与 PCMCI 的优势。
# - LO3：解读带时间滞后的因果图。
# - LO4：通过 bootstrap 分析评估边的稳定性。
#
# <a id="methodology-reference"></a>
#
# ## 方法参考
# Runge 等（2019），“Detecting and quantifying causal associations in large
# nonlinear time series datasets”，发表于 Science Advances。
#
# <a id="key-concepts"></a>
#
# ## 关键概念
# 1. **因果发现**：从数据中推断 DAG，而非预先指定 DAG。
# 2. **PCMCI 算法**：PC 骨架 + 瞬时条件独立性检验。
# 3. **时间滞后**：因果关系可能存在延迟。
# 4. **稳定性分析**：通过 bootstrap 评估边的可靠性。
#
# **预备条件**：通过 [`01_library_overview`](01_library_overview.ipynb) 了解相关软件库；准备第 2 章数据流程生成的 ETF OHLCV 数据。

# %% [markdown]
# <a id="important-methodological-notes"></a>
#
# ## 重要方法说明
#
# <a id="multiple-testing-correction"></a>
#
# ### 多重检验校正
#
# PCMCI 将两种统计决策分开处理。`pc_alpha` 用于正则化 PC1 中的父节点选择，并不是对最终 MCI 检验进行的多重检验校正。本 notebook 让 Tigramite 选择 `pc_alpha`，并对 MCI 的 p 值明确应用 Benjamini-Hochberg 错误发现率校正。
#
# <a id="lag-selection"></a>
#
# ### 滞后阶数选择
#
# `MAX_LAG` 决定可以发现哪些延迟因果效应。根据金融市场每周响应窗口，我们预先设定五个交易日的范围。ACF 是描述序列相关性的证据，并不是排除变量间因果滞后的规则。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""使用 PCMCI 发现时间序列因果关系：在金融时间序列中识别领先-滞后因果关系。"""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, apply_ml4t_style, show_with_alt

# %% tags=["parameters"]
MAX_LAG = 5
ALPHA_LEVEL = 0.05
N_BOOTSTRAP = 100
N_SAMPLES = 500
SEED = 42
BLOCK_SIZE = 20  # Bootstrap 的区块长度（保留自相关）
STABILITY_THRESHOLD = 0.5  # 边至少要在这么多比例的 bootstrap 重采样中出现
# 成对比较会针对每一对变量检验从 1 到 GRANGER_MAX_LAG 的滞后阶数。
GRANGER_MAX_LAG = 3

set_global_seeds(SEED)
apply_ml4t_style()
plt.rcParams["axes.titleweight"] = "bold"

# %%
# 导入 Tigramite。
import tigramite
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

version = getattr(tigramite, "__version__", "unknown")
print(f"Tigramite version: {version}")

print(f"Bootstrap replications: {N_BOOTSTRAP}")

# %% [markdown]
# <a id="1-load-multi-asset-time-series"></a>
#
# ## 1. 加载多资产时间序列

# %%
import polars as pl

# %% [markdown]
# 仅使用真实数据。此处加载失败即为致命错误，因此 CI 或缺少 `ML4T_DATA_PATH` 的新读者环境都不能在真实数据标题下发布合成数值。

# %%
etf_tickers = ["SPY", "IEF", "GLD"]

etf_df = load_etfs(symbols=etf_tickers, start_date="2020-01-01", end_date="2024-06-01").select(
    ["symbol", "timestamp", "close"]
)
etf_wide = etf_df.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")

macro_data = load_macro(start_date="2020-01-01", end_date="2024-06-01")
vix_col = "vixcls" if "vixcls" in macro_data.columns else "VIXCLS"

vix_df = macro_data.select(["timestamp", vix_col]).rename(
    {"timestamp": "timestamp", vix_col: "VIX"}
)

etf_wide = etf_wide.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
vix_df = vix_df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
combined = etf_wide.join(vix_df, on="timestamp", how="inner").sort("timestamp")
prices = combined.to_pandas().set_index("timestamp")
returns = prices.pct_change().dropna().iloc[-N_SAMPLES:]
var_names = list(returns.columns)

print(f"Loaded returns: {returns.shape}, {var_names}")

# %% [markdown]
# <a id="2-inspect-serial-dependence-within-the-causal-horizon"></a>
#
# ## 2. 检查因果范围内的序列相关性
#
# 搜索范围仍为预先声明的五个交易日。即使某条序列自身的自相关快速下降，也不能排除其他序列产生延迟效应，因此 ACF 不会覆盖 `MAX_LAG`。

# %%


def compute_acf(series, max_lag=20):
    """计算直到 max_lag 阶的自相关函数。"""
    acf_values = []
    series = np.asarray(series)
    for lag in range(max_lag + 1):
        if lag == 0:
            acf_values.append(1.0)
        else:
            corr = np.corrcoef(series[lag:], series[:-lag])[0, 1]
            acf_values.append(corr)
    return acf_values


print("\n=== SERIAL-DEPENDENCE DIAGNOSTIC ===\n")

# 为每个变量计算 ACF。
acf_results = {}
for var in var_names:
    acf = compute_acf(returns[var].values, max_lag=10)
    acf_results[var] = acf

# 查找 ACF 降至 0.1 以下时对应的滞后阶数。
    decay_lag = next((i for i, a in enumerate(acf) if abs(a) < 0.1), 10)
    print(f"{var}: ACF decays to <0.1 at lag {decay_lag}")

print(f"\nPredeclared causal horizon: MAX_LAG = {MAX_LAG} trading days")
print("The ACF describes own-series persistence; it does not select the causal horizon.")

# %% [markdown]
# 图表显示日收益率的自身序列持续性有限。PCMCI 仍会检验完整的一周范围，因为跨序列效应可能在某条序列自身的 ACF 衰减后才出现。

# %%
_lags = np.arange(len(next(iter(acf_results.values()))))
_series_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]

fig, ax = plt.subplots(figsize=(9, 5))
for (var, acf), color in zip(acf_results.items(), _series_colors):
    ax.plot(_lags, acf, marker="o", markersize=4, linewidth=1.5, color=color, label=var)
ax.axhspan(-0.1, 0.1, color=COLORS["slate"], alpha=0.12, label="|ACF| < 0.1 band")
ax.axhline(0, color=COLORS["neutral"], linestyle="-", linewidth=0.8)
ax.axvline(
    MAX_LAG, color=COLORS["negative"], linestyle="--", linewidth=1.2, label=f"MAX_LAG = {MAX_LAG}"
)
ax.set_xlabel("Lag (trading days)")
ax.set_ylabel("Autocorrelation")
ax.set_title("Return autocorrelation by lag, against the causal search window")
ax.legend(loc="upper right", frameon=False, ncol=2)
show_with_alt(
    fig,
    "Line chart of autocorrelation against lag in trading days, one line per series, with a "
    "marker at each lag. A shaded horizontal band marks the region where the absolute "
    "autocorrelation is below one tenth, a horizontal line marks zero, and a dashed vertical "
    "line marks the maximum lag the causal search uses. Every series starts at one by "
    "definition at lag zero and drops inside the band by the first lag, where they all stay.",
)

# %% [markdown]
# <a id="3-prepare-data-for-tigramite"></a>
#
# ## 3. 为 Tigramite 准备数据

# %%
# 转换为 Tigramite 格式。
data_array = returns.values
dataframe = pp.DataFrame(data_array, var_names=var_names)

try:
    shape = dataframe.values.shape if hasattr(dataframe.values, "shape") else data_array.shape
except Exception:
    shape = data_array.shape
print(f"Tigramite dataframe shape: {shape}")
print(f"Variable names: {dataframe.var_names}")

# %% [markdown]
# <a id="4-pcmci-with-explicit-false-discovery-rate-control"></a>
#
# ## 4. 使用 PCMCI 并明确控制错误发现率
#
# `pc_alpha=None` 会让 Tigramite 选择 PC1 正则化参数。随后，`fdr_method="fdr_bh"` 会对已检验连边的最终 MCI p 值进行校正。因此返回的 `p_matrix` 中包含 BH 校正后的 p 值。

# %%
# 使用偏相关检验初始化 PCMCI。
parcorr = ParCorr(significance="analytic")
pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr, verbosity=1)

print("\nRunning PCMCI algorithm...")
print(f"Max lag: {MAX_LAG}")
print(f"Alpha level: {ALPHA_LEVEL}")
print("Multiple-testing policy: Benjamini-Hochberg FDR correction")

results = pcmci.run_pcmci(
    tau_max=MAX_LAG,
    pc_alpha=None,
    alpha_level=ALPHA_LEVEL,
    fdr_method="fdr_bh",
)

print("\nPCMCI completed!")

# %% [markdown]
# <a id="5-interpret-discovered-causal-graph"></a>
#
# ## 5. 解读发现的因果图
#
# 我们使用 `ALPHA_LEVEL` 对 Tigramite 经 BH 校正的 MCI p 值进行阈值筛选。

# %%
p_matrix = results["p_matrix"]

print("\n" + "=" * 60)
print("DISCOVERED CAUSAL LINKS (PCMCI, BH-FDR adjusted)")
print("=" * 60)

significant_links = []
n_vars = len(var_names)

# Tigramite 矩阵索引：p_matrix[source, target, lag]
# p_matrix[i, j, tau] 检验：滞后 tau 时刻的 source i 是否导致 target j？
for i in range(n_vars):  # 源变量
    for j in range(n_vars):  # 目标变量
        for tau in range(1, MAX_LAG + 1):
            if p_matrix[i, j, tau] < ALPHA_LEVEL:
                val = results["val_matrix"][i, j, tau]
                link = {
                    "from": var_names[i],
                    "to": var_names[j],
                    "lag": tau,
                    "strength": val,
                    "p_value": p_matrix[i, j, tau],
                }
                significant_links.append(link)
                print(
                    f"{var_names[i]}[t-{tau}] -> {var_names[j]}[t]  "
                    f"(strength={val:.3f}, p={p_matrix[i, j, tau]:.4f})"
                )

if not significant_links:
    print(f"No significant LAGGED causal links found at alpha = {ALPHA_LEVEL}")
else:
    print(f"\nTotal significant links: {len(significant_links)}")

# %% [markdown]
# <a id="6-bootstrap-stability-analysis"></a>
#
# ## 6. Bootstrap 稳定性分析
#
# 发现的边可能不稳定。我们使用区块 bootstrap，评估哪些边能在重复抽样中持续被发现。这对金融应用中的稳健性至关重要。


# %%
LAG_CONTEXT = 2 * MAX_LAG  # tigramite 对每个数据集执行的截断；见下方 docstring。


def block_bootstrap_blocks(values, block_size, rng, context=LAG_CONTEXT):
    """有放回地抽取区块，并附带滞后上下文，将各区块作为独立数据集堆叠。

    返回的区块是形状为 (blocks, context + block_size, variables) 的数组，而不是拼接成一个序列。若将区块拼接在一起，一个区块的最后一行就会紧挨着另一个区块的第一行，PCMCI 运行的每个滞后检验都会把这种相邻关系当成时间相邻：区块长度为 20、最大滞后为 5 时，每个接缝处四分之一的滞后样本对会连接并不连续的行。这些样本对并不具有依赖关系，因此这种污染会将每条边的估计都推向零假设方向——也就是图表所要支持的结论方向。作为独立数据集传入 `analysis_mode="multiple"` 后，tigramite 会汇总各区块，但不会跨区块构造样本对。

    每个数据集在区块之前都带有 `context` 行真实历史数据。若不提供这些数据，按此处默认值，tigramite 的 `2 * tau_max` 截断会删去每个 20 行区块开头的 10 行，也就是一半数据；重采样后只剩 250 个可用观测，而被评估稳定性的原始拟合使用了 490 个观测，这也会在图表中表现为不稳定。
    """
    n = len(values)
    n_blocks = n // block_size
    starts = rng.integers(context, n - block_size + 1, size=n_blocks)
    return np.stack([values[start - context : start + block_size] for start in starts])


print(f"\nBootstrap stability analysis (n={N_BOOTSTRAP}, block_size={BLOCK_SIZE})...")

boot_rng = np.random.default_rng(SEED)
edge_counts = defaultdict(int)
for b in range(N_BOOTSTRAP):
    boot_blocks = block_bootstrap_blocks(returns.values, BLOCK_SIZE, boot_rng)
    boot_df = pp.DataFrame(boot_blocks, var_names=var_names, analysis_mode="multiple")
    boot_pcmci = PCMCI(
        dataframe=boot_df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0
    )

    boot_results = boot_pcmci.run_pcmci(
        tau_max=MAX_LAG,
        pc_alpha=None,
        alpha_level=ALPHA_LEVEL,
        fdr_method="fdr_bh",
    )
    for i in range(n_vars):
        for j in range(n_vars):
            for tau in range(1, MAX_LAG + 1):
                if boot_results["p_matrix"][i, j, tau] < ALPHA_LEVEL:
                    edge_counts[(var_names[i], var_names[j], tau)] += 1

    if (b + 1) % 20 == 0:
        print(f"  Completed {b + 1}/{N_BOOTSTRAP} bootstraps...")

# %%
# 报告边的稳定性。
edge_stability = {edge: count / N_BOOTSTRAP for edge, count in edge_counts.items()}

print(f"\n--- Edge Stability (threshold: {STABILITY_THRESHOLD:.0%}) ---\n")
stable_edges = []
for edge, stability in sorted(edge_stability.items(), key=lambda x: -x[1]):
    source, target, lag = edge
    status = "STABLE" if stability >= STABILITY_THRESHOLD else "unstable"
    print(f"{source}[t-{lag}] -> {target}[t]: {stability:.0%} ({status})")
    if stability >= STABILITY_THRESHOLD:
        stable_edges.append(edge)

print(f"\nTotal edges: {len(edge_stability)}, Stable: {len(stable_edges)}")

# %% [markdown]
# 稳定性图将单次 PCMCI 拟合结果转化为对样本的判断。每根柱表示在区块 bootstrap 重采样中重新发现该边的比例，虚线表示 `STABILITY_THRESHOLD` 所设定的阈值。点估计发现、但重采样很少重新发现的边，反映的是这个特定样本的性质；若大多数重采样都能发现该边，说明再次检验时它仍然存在。

# %%
if edge_stability:
    _ranked = sorted(edge_stability.items(), key=lambda kv: kv[1], reverse=True)[:10]
    _labels = [f"{s}[t-{lag}] -> {t}" for (s, t, lag), _ in _ranked]
    _freqs = [v * 100 for _, v in _ranked]
    _bar_colors = [
        COLORS["amber"] if f >= STABILITY_THRESHOLD * 100 else COLORS["blue"] for f in _freqs
    ]

    fig, ax = plt.subplots(figsize=(9, max(3, 0.5 * len(_ranked) + 1.5)))
    ypos = np.arange(len(_ranked))
    ax.barh(ypos, _freqs, color=_bar_colors)
    ax.axvline(
        STABILITY_THRESHOLD * 100,
        color=COLORS["negative"],
        linestyle="--",
        linewidth=1.2,
        label=f"{STABILITY_THRESHOLD:.0%} robustness threshold",
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels(_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Share of block-bootstrap resamples recovering the edge (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Share of block-bootstrap resamples recovering each lagged edge")
    ax.legend(loc="lower right", frameon=False)
    show_with_alt(
        fig,
        "Horizontal bar chart of the ten lagged edges most often recovered, most frequent at "
        "the top, each bar the share of block-bootstrap resamples that found it on an axis "
        "running from zero to one hundred percent. A dashed vertical line marks the "
        "robustness threshold, and a bar reaching it is drawn in amber against blue for the "
        "rest.",
    )
else:
    print("No edges recovered in any bootstrap resample - the null is unanimous.")

# %% [markdown]
# <a id="7-balanced-interpretation-of-null-results"></a>
#
# ## 7. 平衡解读零结果
#
# 没有发现显著的滞后连边，并不能证明市场有效。

# %%
print("\n" + "=" * 60)
print("INTERPRETATION OF RESULTS")
print("=" * 60)

if len(significant_links) == 0:
    explanations = [
        "Market efficiency could remove lagged predictability, but this is not proof.",
        "Power may be insufficient: daily returns are noisy and weak links need longer samples.",
        "Effects may exist at intraday horizons and vanish in daily aggregation.",
        "Linear ParCorr may miss nonlinear or state-dependent relationships.",
        "Structural breaks may require rolling or regime-conditional analysis.",
    ]
    print("No significant lagged causal links detected at alpha=0.05.")
    print("\nPossible interpretations:")
    for i, item in enumerate(explanations, 1):
        print(f"  {i}. {item}")
    print("\nRecommendation: run lag, frequency, and sample-window sensitivity checks.")
else:
    print(f"Found {len(significant_links)} significant lagged links.")
    print(f"Stable across bootstraps: {len(stable_edges)}")
    print("Stable edges are higher-priority hypotheses for out-of-sample validation.")
    print("Unstable edges are weak evidence and should not drive trading decisions.")

# %% [markdown]
# <a id="8-comparison-with-granger-causality"></a>
#
# ## 8. 与 Granger 因果检验比较
#
# **Granger 因果检验的局限**：
# 1. 仅检验成对关系，忽略多变量混杂。
# 2. 假设关系是线性的。
# 3. 对滞后阶数选择敏感。
# 4. 共同原因可能导致检出伪关系。
#
# **PCMCI 的优势**：
# 1. 多变量分析，可对其他所有变量进行条件化。
# 2. 在因果充分性假设下，对筛选出的可观测父节点进行条件化。
# 3. 同时检验多个滞后阶数。
# 4. 对多变量 MCI 检验明确控制 FDR。
#
# PCMCI 可以减少由面板中已观测共同驱动因素导致的偏差，但不能消除隐藏混杂，因此发现的连边仍是假设，而非定论。

# %%
from scipy import stats as sp_stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.stats.multitest import multipletests


def simple_granger_test(X, Y, max_lag=5):
    """对每个滞后阶数执行 X 对 Y 的成对 Granger F 检验，并返回相应 p 值。"""
    n = len(X)
    results = []

    for lag in range(1, max_lag + 1):
        # 受限模型：Y_t ~ Y_{t-1}, ..., Y_{t-lag}
        Y_lags = np.column_stack([Y[lag - i - 1 : n - i - 1] for i in range(lag)])
        Y_target = Y[lag:]

        model_r = LinearRegression().fit(Y_lags, Y_target)
        mse_r = mean_squared_error(Y_target, model_r.predict(Y_lags))

        # 非受限模型：Y_t ~ Y_{t-1}, ..., Y_{t-lag}, X_{t-1}, ..., X_{t-lag}
        X_lags = np.column_stack([X[lag - i - 1 : n - i - 1] for i in range(lag)])
        XY_lags = np.column_stack([Y_lags, X_lags])

        model_u = LinearRegression().fit(XY_lags, Y_target)
        mse_u = mean_squared_error(Y_target, model_u.predict(XY_lags))

        df_denom = n - 3 * lag - 1
        f_stat = (mse_r - mse_u) / mse_u * df_denom / lag
        results.append(
            {
                "lag": lag,
                "f_stat": f_stat,
                "p_value": float(sp_stats.f.sf(f_stat, lag, df_denom)),
                "mse_reduction": (mse_r - mse_u) / mse_r,
            }
        )

    return results


# %% [markdown]
# 每一对变量和每一个滞后阶数都是一项独立检验，因此只有对 Granger 检验也像 PCMCI 一样进行校正，比较才公平。下方的 F 统计量各自带有 p 值，并对整个检验集合统一应用 Benjamini-Hochberg 校正。不经校正便报告各滞后阶数中最大的 F 统计量，正是本节所列的 Granger 滞后选择敏感性问题；这里实际演示了这一点。

# %%
print("\n" + "=" * 60)
print("GRANGER CAUSALITY (PAIRWISE) COMPARISON")
print("=" * 60)
print("Granger is pairwise: it conditions on the target's own past and on nothing else.")

pairs_to_test = [("SPY", "IEF"), ("IEF", "VIX"), ("SPY", "VIX")]

granger_rows = []
for x_name, y_name in pairs_to_test:
    if x_name in returns.columns and y_name in returns.columns:
        for row in simple_granger_test(
            returns[x_name].values, returns[y_name].values, max_lag=GRANGER_MAX_LAG
        ):
            granger_rows.append({"from": x_name, "to": y_name, **row})

if granger_rows:
    granger_df = pd.DataFrame(granger_rows)
    granger_df["p_adj_bh"] = multipletests(granger_df["p_value"], method="fdr_bh")[1]
    granger_df["reject_at_alpha"] = granger_df["p_adj_bh"] < ALPHA_LEVEL
    display(
        granger_df[["from", "to", "lag", "f_stat", "p_value", "p_adj_bh", "reject_at_alpha"]].round(
            4
        )
    )
    print(
        f"{int(granger_df['reject_at_alpha'].sum())} of {len(granger_df)} pairwise "
        f"lag-order tests survive BH correction at alpha = {ALPHA_LEVEL}."
    )

# %% [markdown]
# <a id="9-results-summary"></a>
#
# ## 9. 结果总结

# %%
print("\n" + "=" * 60)
print("CHAPTER 15 NOTEBOOK RESULTS: 07_tigramite_time_series.py")
print("=" * 60)

results_summary = {
    "n_samples": len(returns),
    "n_variables": len(var_names),
    "variable_names": var_names,
    "max_lag_tested": MAX_LAG,
    "alpha_level": ALPHA_LEVEL,
    "n_bootstrap": N_BOOTSTRAP,
    "stability_threshold": STABILITY_THRESHOLD,
}

results_summary["n_significant_links"] = len(significant_links)
results_summary["n_stable_edges"] = len(stable_edges)
results_summary["stable_edges"] = [f"{e[0]}[t-{e[2]}]->{e[1]}" for e in stable_edges]

for key, value in results_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    elif isinstance(value, list) and len(value) > 3:
        print(f"{key}: [{len(value)} items]")
    else:
        print(f"{key}: {value}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# <a id="what-the-evidence-supports"></a>
#
# ### 证据支持什么
#
# 1. **明确控制多重检验**：让 Tigramite 为父节点选择调节 `pc_alpha`，再使用经 BH-FDR 校正的 MCI p 值进行发现。
#
# 2. **预先设定因果范围**：根据每周响应窗口检验五个交易日；ACF 仅用于描述序列相关性。
#
# 3. **Bootstrap 稳定性**：值得报告的是在多数区块 bootstrap 重采样中重新发现的边；`STABILITY_THRESHOLD` 决定“多数”的起点。
#
# 4. **平衡解读**：零结果可能有多种解释，而不只是“市场有效”。
#
# <a id="practical-interpretation"></a>
#
# ### 实际解读
#
# - Granger 检验成对关系，PCMCI 则对面板中筛选出的变量进行条件化。
# - Bootstrap 稳定性可区分反复出现的边与样本特有的发现。
# - 发现的结构是统计证据，不是因果关系的证明。
# - 零结果可能源于检验功效不足、数据聚合、非线性或市场状态变化。

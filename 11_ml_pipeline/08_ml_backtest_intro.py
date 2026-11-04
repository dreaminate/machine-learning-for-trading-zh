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
# <a id="from-signals-to-returns-the-reality-check"></a>
#
# # 从信号到收益：现实检验
#
# **Docker 镜像**：`ml4t`
#
# **目的**：通过教学用的端到端回测，比较机器学习信号与 ETF 面板上的动量和等权基线。展示排序信号纳入换手率和交易成本后会产生什么影响。
#
# **学习目标**
#
# - 在标准 8 折 walk-forward CV 上训练 Ridge 和 Logistic 模型
# - 将信号转换为等权、仅做多的前 10 名投资组合
# - 计算毛收益/净收益 Sharpe、年化收益、波动率、回撤和换手率
# - 量化按单边 `COST_BPS` 收取的交易成本，如何拉开高换手率机器学习策略与低换手基线之间的差距
#
# **书中对应内容**：第 11.6 节：案例研究发现
# （章末综合讨论 IC 与净收益 Sharpe 的段落）。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - 通过 `data.load_etfs()` 获取 ETF 价格
# - `setup.yaml` evaluation 节中定义的标准 walk-forward 切分
#
# **注意**：这是为了教学而刻意简化的回测。*第 16 章*介绍包含适当执行建模、滑点和风险管理的生产回测；*第 17 章*介绍带换手约束的投资组合构建；*第 18 章*介绍交易成本建模。

# %% tags=[]
"""从信号到收益：现实检验——对排序信号进行扣除成本后的教学回测。"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
TOP_N = 10
COST_BPS = 10
MAX_SYMBOLS = 0
MAX_FOLDS = 0

# %% tags=[]
set_global_seeds(SEED)

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")

TRADING_DAYS_PER_YEAR = 252

# %% [markdown] tags=[]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 使用第 8 章特征、第 7 章标签、标准加载器提供的 ETF 价格，以及 `setup.yaml` evaluation 节中的标准 walk-forward CV 切分。

# %% tags=[]
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
labels = pl.read_parquet(CASE_DIR / "labels" / "fwd_ret_21d.parquet")

prices = (
    load_etfs()
    .sort("symbol", "timestamp")
    .with_columns(daily_ret=pl.col("close").pct_change().over("symbol"))
)

print(f"Features: {features.shape[0]:,} rows, {features['symbol'].n_unique()} assets")
print(f"Labels:   {labels.shape[0]:,} rows")

# %% tags=[]
# 合并特征与标签
data = features.join(labels, on=["timestamp", "symbol"], how="inner").drop_nulls(
    subset=["fwd_ret_21d"]
)

if MAX_SYMBOLS > 0:
    keep_assets = data["symbol"].unique().sort().head(MAX_SYMBOLS).to_list()
    data = data.filter(pl.col("symbol").is_in(keep_assets))
    prices = prices.filter(pl.col("symbol").is_in(keep_assets))

EXCLUDE = {"timestamp", "symbol", "regime", "fwd_ret_21d"}
feature_cols = [c for c in data.columns if c not in EXCLUDE and data[c].dtype.is_numeric()]
print(f"Combined: {data.shape[0]:,} rows, {len(feature_cols)} features")

# %% tags=[]
# 根据 setup.yaml 的 evaluation 节生成 walk-forward CV 切分
splits = generate_cv_splits(data, case_study_id="etfs", label_buffer="21D")
if MAX_FOLDS > 0:
    splits = splits[:MAX_FOLDS]
print(f"CV folds: {len(splits)}")

# %% [markdown] tags=[]
# <a id="walk-forward-prediction"></a>
#
# ## Walk-Forward 预测
#
# 切分来自案例 `setup.yaml` 的 `evaluation` 节；其中定义了八折，每折使用十年训练、下一年验证，并每年向前移动。`label_buffer="21D"` 会清理 21 日前瞻标签所需的 21 个交易时段，因此任何训练行的标签都不会在其对应验证窗口内确定。上方单元会打印本次运行实际使用的折数。
#
# 每折各训练一次 Ridge 和 Logistic，然后在整个验证窗口上进行预测。动量方法直接按 `ret_126d` 排序，不涉及训练。


# %% tags=[]
def rank_top_n(assets, scores, top_n):
    """按分数选择排名前 N 的标的，并返回等权字典。"""
    valid = ~np.isnan(scores)
    effective_n = min(top_n, int(valid.sum()))
    if effective_n == 0:
        return {}
    order = np.argsort(-np.where(valid, scores, -np.inf))
    selected = [assets[i] for i in order[:effective_n]]
    w = 1.0 / effective_n
    return {s: w for s in selected}


# %% [markdown] tags=[]
# Ridge 和 Logistic 在每一折都仅用该折的训练窗口拟合一次，并采用程序库默认的正则化强度。如何公平选择这些强度见 `04_nested_cv_hpo`；本 notebook 探讨的是信号投入交易后会发生什么。

# %% tags=[]
fold_models = []

for fold in splits:
    fold_num = fold["fold"]
    train_start = date.fromisoformat(str(fold["train_start"])[:10])
    train_end = date.fromisoformat(str(fold["train_end"])[:10])
    val_start = date.fromisoformat(str(fold["val_start"])[:10])
    val_end = date.fromisoformat(str(fold["val_end"])[:10])

    train = data.filter((pl.col("timestamp") >= train_start) & (pl.col("timestamp") <= train_end))
    val = data.filter((pl.col("timestamp") >= val_start) & (pl.col("timestamp") <= val_end))

    if len(train) == 0 or len(val) == 0:
        print(f"  Fold {fold_num}: skipped (no data)")
        continue

    X_train = np.nan_to_num(train.select(feature_cols).to_numpy(), nan=0.0)
    y_train = train["fwd_ret_21d"].to_numpy()

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)

    y_dir = (y_train > 0).astype(int)
    logit = LogisticRegression(C=1.0, max_iter=200, solver="lbfgs")
    logit.fit(X_train_s, y_dir)

    fold_models.append((fold_num, scaler, ridge, logit, val, len(train)))

train_summary = pl.DataFrame(
    {"Fold": [fm[0] for fm in fold_models], "Train rows": [fm[5] for fm in fold_models]}
)
train_summary

# %% [markdown] tags=[]
# <a id="signal-to-portfolio-conversion"></a>
#
# ### 将信号转换为投资组合
#
# 在验证窗口内的每个月底再平衡日，我们按各信号对标的排序，选取前 N 名组成等权做多组合。动量方法直接按 `ret_126d` 排序，不使用模型。

# %% tags=[]
all_predictions = []
all_weights = []

for fold_num, scaler, ridge, logit, val, _ in fold_models:
    val_dates = val.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
    reb_dates = []
    for i, d in enumerate(val_dates):
        if i + 1 < len(val_dates):
            if val_dates[i + 1].month != d.month:
                reb_dates.append(d)
    if val_dates:
        reb_dates.append(val_dates[-1])

    for reb_date in reb_dates:
        cs = val.filter(pl.col("timestamp") == reb_date)
        if len(cs) < TOP_N:
            continue

        assets = cs["symbol"].to_list()
        n_assets = len(assets)
        y_actual = cs["fwd_ret_21d"].to_numpy()
        mom_scores = cs["ret_126d"].to_numpy()

        X_val = np.nan_to_num(cs.select(feature_cols).to_numpy(), nan=0.0)
        X_val_s = scaler.transform(X_val)
        ridge_preds = ridge.predict(X_val_s)
        logit_probs = logit.predict_proba(X_val_s)[:, 1]

        all_weights.append((reb_date, "equal", {a: 1.0 / n_assets for a in assets}))
        all_weights.append((reb_date, "momentum", rank_top_n(assets, mom_scores, TOP_N)))
        all_weights.append((reb_date, "ridge", rank_top_n(assets, ridge_preds, TOP_N)))
        all_weights.append((reb_date, "logistic", rank_top_n(assets, logit_probs, TOP_N)))
        all_predictions.append((reb_date, assets, y_actual, mom_scores, ridge_preds, logit_probs))

print(f"Total: {len(all_weights)} weight snapshots across {len(fold_models)} folds")

# %% [markdown] tags=[]
# <a id="compute-portfolio-returns"></a>
#
# ## 计算投资组合收益
#
# 将权重向前填充到日频，并按 $r_{p,t} = \sum_i w_{i,t} \cdot r_{i,t}$ 计算每日投资组合收益。在每个再平衡日计算换手率。

# %% tags=[]
strategies = ["equal", "momentum", "ridge", "logistic"]

# 日收益矩阵（日期 × 资产）
daily_rets = (
    prices.select(["timestamp", "symbol", "daily_ret"])
    .pivot(on="symbol", index="timestamp", values="daily_ret")
    .sort("timestamp")
)

all_assets = [c for c in daily_rets.columns if c != "timestamp"]
dates_array = daily_rets["timestamp"].to_list()
ret_matrix = daily_rets.select(all_assets).to_numpy()
sym_to_idx = {s: i for i, s in enumerate(all_assets)}

# %% tags=[]
# 获取验证期边界
first_val = min(date.fromisoformat(str(s["val_start"])[:10]) for s in splits)
last_val = max(date.fromisoformat(str(s["val_end"])[:10]) for s in splits)

results = {}

for strat in strategies:
    strat_weights = [(d, w) for d, s, w in all_weights if s == strat]
    if not strat_weights:
        continue
    # CV 切分按时间由新到旧返回，而仿真按日期向前推进，因此这里将快照按时间顺序排序；
    # 若沿用原顺序，只会应用最近一折的权重。
    strat_weights.sort(key=lambda dw: dw[0])

    T = len(dates_array)
    N = len(all_assets)
    port_ret = np.full(T, np.nan)
    turnover_series = np.zeros(T)

    weight_snapshots = []
    for d, w_dict in strat_weights:
        w_arr = np.zeros(N)
        for sym, wt in w_dict.items():
            if sym in sym_to_idx:
                w_arr[sym_to_idx[sym]] = wt
        weight_snapshots.append((d, w_arr))

    current_w = np.zeros(N)
    snap_idx = 0

    for t, d in enumerate(dates_array):
        # 先计算沿用至收盘的权重所获收益，再进行再平衡：信号在该收盘时已知，
        # 因此信号对应的仓位从下一根 bar 开始产生收益。
        day_rets_row = ret_matrix[t]
        valid = ~np.isnan(day_rets_row)
        if current_w.sum() > 0 and valid.any():
            safe_rets = np.where(valid, day_rets_row, 0.0)
            port_ret[t] = np.dot(current_w, safe_rets)

        if snap_idx < len(weight_snapshots) and d >= weight_snapshots[snap_idx][0]:
            new_w = weight_snapshots[snap_idx][1]
            turnover_series[t] = np.sum(np.abs(new_w - current_w)) / 2.0
            current_w = new_w.copy()
            snap_idx += 1

    results[strat] = {"daily_ret": port_ret, "turnover": turnover_series}

# %% [markdown] tags=[]
# <a id="performance-summary"></a>
#
# ## 表现汇总
#
# 汇总各折所覆盖验证窗口内的年化 Sharpe（毛收益与扣除成本后）、收益、波动率、最大回撤和平均年化换手率。


# %% tags=[]
def max_drawdown(cum_returns):
    """根据累计收益序列计算最大回撤。"""
    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    return float(np.nanmin(dd))


# %% tags=[]
# 计算各策略在测试期内的年化指标
mask = np.array([first_val <= d <= last_val for d in dates_array])
dates_bt = [d for d, m in zip(dates_array, mask, strict=False) if m]

summary_rows = []
for strat in strategies:
    r = results[strat]["daily_ret"]
    to = results[strat]["turnover"]

    r_bt = r[mask]
    to_bt = to[mask]
    valid = ~np.isnan(r_bt)
    r_clean = r_bt[valid]

    if len(r_clean) == 0:
        continue

    ann_ret = float(np.mean(r_clean) * TRADING_DAYS_PER_YEAR)
    ann_vol = float(np.std(r_clean, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe_gross = ann_ret / ann_vol if ann_vol > 0 else 0.0

    # 换手率按单边计；乘以 2，使 COST_BPS 同时计入买入和卖出两侧
    # （买入 + 卖出），即每侧 COST_BPS 个基点。
    cost_per_day = to_bt * 2 * COST_BPS / 10_000
    r_net = r_bt - cost_per_day
    r_net_clean = r_net[valid]
    ann_ret_net = float(np.mean(r_net_clean) * TRADING_DAYS_PER_YEAR)
    sharpe_net = ann_ret_net / ann_vol if ann_vol > 0 else 0.0

    cum = np.cumprod(1 + r_clean)
    mdd = max_drawdown(cum)

    n_years = len(r_clean) / TRADING_DAYS_PER_YEAR
    ann_turnover = float(to_bt.sum() / n_years) if n_years > 0 else 0.0

    summary_rows.append(
        {
            "strategy": strat,
            "sharpe_gross": round(sharpe_gross, 2),
            "sharpe_net": round(sharpe_net, 2),
            "ann_return_pct": round(ann_ret * 100, 1),
            "ann_vol_pct": round(ann_vol * 100, 1),
            "max_dd_pct": round(mdd * 100, 1),
            "ann_turnover_pct": round(ann_turnover * 100, 0),
        }
    )

summary = pl.DataFrame(summary_rows)
summary

# %% [markdown] tags=[]
# <a id="equity-curves-and-turnover"></a>
#
# ## 净值曲线与换手率
#
# 两个面板展示验证窗口期间的情况：上方面板显示 1 美元的增长，实线为毛收益，同色虚线为策略扣除成本后的收益；下方面板显示每次月度再平衡的单边换手率。

# %% tags=[]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[3, 1], sharex=True)

colors = {
    "equal": COLORS["neutral"],
    "momentum": COLORS["blue"],
    "ridge": COLORS["amber"],
    "logistic": COLORS["copper"],
}
labels_map = {
    "equal": "Equal-Weight (1/N)",
    "momentum": "Momentum (ret_126d)",
    "ridge": "Ridge Regression",
    "logistic": "Logistic Regression",
}

for strat in strategies:
    r = results[strat]["daily_ret"][mask]
    to = results[strat]["turnover"][mask]
    valid = ~np.isnan(r)
    # 毛收益（实线）
    cum = np.cumprod(1 + np.where(valid, r, 0.0))
    lw = 1.0 if strat == "equal" else 1.5
    alpha = 0.5 if strat == "equal" else 1.0
    ax1.plot(dates_bt, cum, label=labels_map[strat], color=colors[strat], linewidth=lw, alpha=alpha)
    # 扣除成本后的收益（虚线，等权组合不绘制）
    if strat != "equal":
        cost_daily = to * 2 * COST_BPS / 10_000
        r_net = np.where(valid, r - cost_daily, 0.0)
        cum_net = np.cumprod(1 + r_net)
        ax1.plot(dates_bt, cum_net, color=colors[strat], linewidth=1.0, alpha=0.5, linestyle="--")

ax1.set_ylabel(r"Growth of \$1")
ax1.legend(loc="upper left", frameon=False, fontsize=8)
ax1.set_title(rf"Growth of \$1 by strategy, {first_val:%Y} to {last_val:%Y}")

# 月度换手率柱形图
for strat in ["momentum", "ridge", "logistic"]:
    to = results[strat]["turnover"][mask]
    reb_mask = to > 0
    reb_dates_plot = [d for d, m in zip(dates_bt, reb_mask, strict=False) if m]
    reb_to_plot = to[reb_mask] * 100
    ax2.bar(
        reb_dates_plot,
        reb_to_plot,
        width=15,
        alpha=0.5,
        label=labels_map[strat],
        color=colors[strat],
    )

ax2.set_ylabel("Turnover (%)")
ax2.set_xlabel("Date")
ax2.legend(loc="upper right", frameon=False, fontsize=8)

show_with_alt(
    fig,
    "Two panels on a shared date axis. Top: cumulative growth of one dollar, one solid line "
    "per strategy for gross returns, and for the three active strategies a dashed line of "
    "the same colour for that strategy net of cost. Equal weight is drawn gross only. "
    "Bottom: one-sided turnover as bars at each monthly rebalance, for those three.",
)

# %% [markdown] tags=[]
# <a id="ic-comparison"></a>
#
# ## IC 比较
#
# 显示每个再平衡日的横截面 IC，并使用十二次再平衡的滚动窗口进行平滑。IC 评估排序质量；上方的净值曲线评估持有该排序对应的投资组合所需的成本。

# %% tags=[]
# 每行对应一个再平衡日期和资产；每种信号各有一列预测结果。
panel_rows = []
for reb_date, assets, y_actual, mom_scores, ridge_preds, logit_probs in all_predictions:
    for j, sym in enumerate(assets):
        panel_rows.append(
            {
                "timestamp": reb_date,
                "symbol": sym,
                "fwd_ret": float(y_actual[j]),
                "momentum": float(mom_scores[j]),
                "ridge": float(ridge_preds[j]),
                "logistic": float(logit_probs[j]),
            }
        )

panel_df = pl.DataFrame(panel_rows)
ret_df = panel_df.select(["timestamp", "symbol", "fwd_ret"]).rename({"fwd_ret": "forward_return"})


def _ic_series(signal_col: str) -> pl.DataFrame:
    pred_df = panel_df.select(["timestamp", "symbol", signal_col]).rename(
        {signal_col: "prediction"}
    )
    return cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    ).select(["timestamp", pl.col("ic").alias(signal_col)])


ic_df = (
    _ic_series("momentum")
    .join(_ic_series("ridge"), on="timestamp", how="full", coalesce=True)
    .join(_ic_series("logistic"), on="timestamp", how="full", coalesce=True)
    .sort("timestamp")
)

for col in ["momentum", "ridge", "logistic"]:
    ic_df = ic_df.with_columns(pl.col(col).rolling_mean(12).alias(f"{col}_12m"))

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 4))

for col, color, label in [
    ("momentum_12m", COLORS["blue"], "Momentum"),
    ("ridge_12m", COLORS["amber"], "Ridge"),
    ("logistic_12m", COLORS["copper"], "Logistic"),
]:
    vals = ic_df[col].to_numpy()
    dates_ic = ic_df["timestamp"].to_list()
    ax.plot(dates_ic, vals, label=label, color=color)

ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_ylabel("Rolling 12-Month IC (Spearman)")
ax.set_xlabel("Date")
ax.set_title("Rolling 12-month cross-sectional IC by signal")
ax.legend(frameon=False)
show_with_alt(
    fig,
    "Rolling 12-month cross-sectional Spearman IC for momentum, Ridge and Logistic against "
    "the rebalance date, against a dashed line at zero.",
)

# 只有当某个日期的报价标的足够多、可以计算秩相关时，信号才有可评分的 IC；因此缩减规模的运行可能导致部分信号完全没有可定义的 IC。对此应报告缺失，而非填入数值。
_mean_ic = {col: ic_df[col].drop_nulls().mean() for col in ["momentum", "ridge", "logistic"]}
_scored = {name: float(value) for name, value in _mean_ic.items() if value is not None}
_unscored = [name for name, value in _mean_ic.items() if value is None]

# %% tags=["results"]
_metrics = {row["strategy"]: row for row in summary.iter_rows(named=True)}
_best_net = max(_metrics, key=lambda name: _metrics[name]["sharpe_net"])
_by_turnover = sorted(_metrics, key=lambda name: _metrics[name]["ann_turnover_pct"])
_drag = {name: _metrics[name]["sharpe_gross"] - _metrics[name]["sharpe_net"] for name in _metrics}
_lines = [
    (
        "- Mean cross-sectional IC: "
        + ", ".join(f"{name} {value:+.3f}" for name, value in _scored.items())
        + (f" (undefined for {', '.join(_unscored)})" if _unscored else "")
        if _scored
        else "- No signal has a defined cross-sectional IC in this run: no rebalance date "
        "carried enough symbols to rank."
    ),
    f"- Highest net Sharpe: **{_best_net}** at {_metrics[_best_net]['sharpe_net']:.2f}, "
    f"turning over {_metrics[_best_net]['ann_turnover_pct']:.0f}% a year.",
    "- Annual turnover, ascending: "
    + ", ".join(f"{name} {_metrics[name]['ann_turnover_pct']:.0f}%" for name in _by_turnover),
    f"- Sharpe given up to cost at {COST_BPS} bps per side, in the same order: "
    + ", ".join(f"{name} {_drag[name]:.2f}" for name in _by_turnover),
]
if _scored:
    _lines.insert(
        1,
        f"- Highest mean cross-sectional IC: **{max(_scored, key=lambda n: _scored[n])}**.",
    )
display(Markdown("\n".join(_lines)))

# %% [markdown] tags=[]
# **解读。** 上方两种排序指标基于不同内容，结果不必一致。平均 IC 衡量信号排列下个月收益的能力；净收益 Sharpe 衡量持有该排序所隐含的投资组合，并为调仓付费后还剩下多少收益。信号排序表现良好，最终收益仍可能不如完全没有信号的规则，因为每次再平衡都要为依据信号交易付费，而信号排序本身没有成本。
#
# 等权是一个有用的对照：它持有所有资产，每月只交易以恢复至 $1/N$ 权重所需的偏离部分，因此毛收益 Sharpe 与净收益 Sharpe 几乎相同。主动策略每月都重新挑选前 N 名，并为连续两个月名单之间的全部差异付费。年化收益的损失等于成本率乘以交易比例，因此收益拖累与换手率成正比。Sharpe 的拖累则是收益拖累除以策略自身波动率，因而排序方式不同：对交易量相同的两种策略而言，波动率较低的策略损失的 Sharpe 比率反而更大。
#
# IC 接近零或为负的信号，仍可能得到不错的净收益 Sharpe；排序质量并非唯一决定因素。从共同资产范围中选出仅做多的前 N 名组合，无论排序如何，都会承接该范围的大部分收益；而较低的实际波动率无需增加收益，也能提高比率。应将 IC 列和 Sharpe 列视为回答两个不同问题，而非同一分数的两种表达。
# 抑制换手的目标函数和交易约束是应对办法，第 17 和第 18 章将详细介绍。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **排序分数与投资组合结果是不同的测量值。** 平均 IC 表示信号排列横截面的能力；净收益 Sharpe 表示持有该排序所隐含的投资组合并扣除成本后能获得多少收益。上表显示，在相同的八折上，两种排序结果可能相差很大。
# 2. **交易过程造成了二者差异。** 成本按相邻权重向量之间的变化收取，因此单边成本固定时，策略所放弃的*收益*与交易量成正比。所放弃的 *Sharpe* 则是该收益损失除以策略自身波动率，所以交易量相同的两种策略中，波动较低者损失的 Sharpe 比率更大。等权组合每月只交易偏离 $1/N$ 的部分；每月重新选出前 N 名则需要交易投资组合中的大部分资产。
# 3. **将交易成本纳入目标函数。** 正则化控制的是系数大小，而非仓位变化，因此经过惩罚的拟合不一定是低换手拟合。换手率惩罚目标和交易约束（*第 17 和 18 章*）能确保在当前成本水平下，依据信号排序进行交易是值得的。
#
# **下一步**：*第 16 章*介绍具备适当执行建模的生产回测；*第 17 章*加入带换手约束的投资组合构建，*第 18 章*则进一步引入交易成本模型。

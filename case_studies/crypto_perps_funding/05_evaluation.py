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
# <a id="feature-evaluation---crypto-perpetuals-funding"></a>
#
# # 特征评估——加密货币永续合约资金费率
#
# 永续期货合约没有到期日，因此它不会在结算时向现货价格收敛，而是通过多空双方之间定期支付的现金款项——**资金费率**——向现货价格靠拢。在 Binance 上，该款项每八小时结算一次。前两个 notebook 构建的特征描述这笔费用有多高、合约价格偏离现货指数多远，以及二者的波动情况。本 notebook 要回答模型训练前应当首先检验的问题：逐个考察这些特征，它们是否能说明合约未来八小时的收益？
#
# 本 notebook 采用单变量筛查。每个特征单独评分，对多个特征同时搜索造成的多重检验进行校正，并为每个特征生成一条记录。此步骤有意不做特征选择：不会从模型 notebook 的训练数据中删除任何列。
#
# **读取** `features/financial.parquet`（notebook 03）、`features/model_based.parquet`（notebook 04）和 `labels/fwd_ret_8h.parquet`（notebook 02）。
# **写入** `evaluation/triage_ledger.parquet`，每个特征一行，记录其证据和判断；以及 `evaluation/ic_timeseries.parquet`，保存供登记表汇总的评分序列。
#
# **学习目标**：
# - 构建滚动前推评估允许使用的数据框，确保任何特征都不会在生成它的模型已经训练过的时段上评分，也不会将评分延伸至留待最终测试的时段。
# - 衡量某个特征在一个时点对永续合约进行横截面排序的能力，在每个时点重复计算，并汇总成带有合理误差区间的单个数值。
# - 逐个验证年份重新查看相同证据，区分持续有效的特征与只在某一阶段有效的特征。
# - 对 40 个评分的显著性作校正，因为实际查看了 40 个评分，并说明这种校正带来的代价。
# - 为每个特征记录判断及其依据，采用第 20 章策略综合分析可读取的格式。
#
# **书中参考**：第 7 章第 7.3 节（特征与标签的单变量评估）和第 7.4 节（搜索计数与多重检验）。
#
# **前置条件**：[`02_labels`](02_labels.ipynb)、[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb)。

# %%
"""在规范验证折上评估加密货币价格、资金费率和时序特征。"""

from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from scipy.stats import norm, spearmanr

from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# 案例研究中已确定的所有设置都从 `config/setup.yaml` 读取，而非在此重新输入，因此本 notebook 不会筛查与前后 notebook 不同的标签、留出边界或冗余阈值。
#
# 本 notebook 自有四项设置，各自决定一项处理规则：
#
# - **最小横截面为 10 个永续合约。**秩相关根据一个时点同时报价的合约计算。投资范围有 19 个合约，若仅用少数合约计算秩相关，结果大多是噪声，因此若某结算时点可用配对数少于 10，就不计评分，而不是记录一个较差的分数。第 2 节会展示这一规则触发的频率。
# - **最少评分数为 20 个结算时点。**特征需要足够长的评分序列才能计算平均值，才会在登记表中占一行。
# - **HAC 带宽为一个资金费率日。**第 4 节会在使用处说明。
# - **平均评分的探索阈值。**下方与其他边界设置一起打印，并在第 8 节说明用途。

# %%
CASE_STUDY_ID = "crypto_perps_funding"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as _f:
    setup_config = yaml.safe_load(_f)
PRIMARY_LABEL = setup_config["labels"]["primary"]
BAR_HOURS = setup_config["features"]["bar_hours"]
REDUNDANCY_CUT = setup_config["features"]["redundancy_cut"]
FAMILY_REGISTER = families_from_config(setup_config)

JOIN_COLS = ["timestamp", "symbol"]
MIN_CROSS_SECTION = min(10, MAX_SYMBOLS) if MAX_SYMBOLS else 10
MIN_IC_PERIODS = 20
HAC_MAXLAGS = 24 // BAR_HOURS
IC_THRESHOLD = 0.005
N_QUANTILES = 5

print(f"screening label {PRIMARY_LABEL} on {BAR_HOURS}-hour settlement bars")
print(f"minimum cross-section {MIN_CROSS_SECTION}, minimum score count {MIN_IC_PERIODS}")
print(f"HAC bandwidth {HAC_MAXLAGS} settlements, exploration threshold {IC_THRESHOLD}")
print(f"redundancy threshold {REDUNDANCY_CUT} and {N_QUANTILES} groups per settlement")

# %% [markdown]
# <a id="1-the-frame-this-notebook-is-allowed-to-score-on"></a>
#
# ## 1. 本 notebook 允许评分的数据框
#
# 本案例研究采用**滚动前推交叉验证**训练：历史数据划分为多个折，每折用一段时间训练，并在紧随其后的区间测试；随后沿历史向前重复这一安排。交叉验证折不会延伸到样本末尾：最后一段历史是**留出集**，仅供后续多个 notebook 对完整策略进行一次最终评估。
#
# 由此产生两项约束，共同确定哪些行可以评分。
#
# 第一，notebook 04 的五项特征本身是模型输出：波动率模型和市场状态模型按滚动前推重估计划拟合，并从每次估计时点向前运行。因此，这五列在每个结算时点只有一个值，该值由严格早于该时点的数据估计出的参数生成，不受之后哪个折对它进行测试的影响。每行仍只纳入一次，由其落入的验证窗口决定。
#
# 第二，在时点 `t` 评分的特征，要与 `t` 之后八小时实现的收益比较。如果读取在留出集内才确定的收益，就会在诊断中消耗留出集。`load_modeling_dataset` 通过 `generate_cv_splits` 生成交叉验证折，使最后一个验证区间在留出集开始前一个标签预测期结束；下方检查会对此进行核验。

# %%
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)
financial = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
financial_cols = [name for name in financial.columns if name not in JOIN_COLS]
temporal_cols = mds.temporal_feature_names

assert set(mds.feature_names) == set(financial_cols) | set(temporal_cols)
# 模型生成列在每个结算时点只有一个值，因此加载器只需将其连接到面板一次，不需要按折替换数据框。若此处值不是 None，就说明产物仍带有 fold 列，下方所有数值都会取决于读取它的折。
assert mds.temporal_by_fold is None, (
    "the loader found a fold-keyed model-based artifact, so notebook 04 still writes a fold column"
)

base_frame = mds.dataset.select([*JOIN_COLS, *financial_cols, *temporal_cols, mds.label_col])

validation_frames = []
for split in mds.splits:
    frame = base_frame.filter(
        pl.col("timestamp").is_between(split["val_start"], split["val_end"], closed="both")
    ).with_columns(pl.lit(split["fold"]).alias("cv_fold"))
    validation_frames.append(frame)

eval_panel = pl.concat(validation_frames).sort(["timestamp", "symbol"])
# `generate_cv_splits` 将验证窗口首尾相接地排列，因此拼接它们不会重复纳入某个结算时点。下方会进行检查而非直接假定：若存在重复行，后续每个相关系数都会将该结算时点重复计权。
assert eval_panel.select(JOIN_COLS).is_duplicated().sum() == 0
assert eval_panel.columns == [*JOIN_COLS, *financial_cols, *temporal_cols, mds.label_col, "cv_fold"]

holdout_start = (
    pl.Series([load_evaluation_config(CASE_STUDY_ID)["holdout_start"]])
    .str.to_datetime()
    .dt.replace_time_zone("UTC")[0]
)
assert eval_panel["timestamp"].max() + timedelta(hours=BAR_HOURS) < holdout_start

print(f"{len(financial_cols)} features from notebook 03, {len(temporal_cols)} from notebook 04")
print(f"{len(eval_panel):,} rows, {eval_panel['symbol'].n_unique()} perpetuals")
print(f"{eval_panel['timestamp'].n_unique():,} settlements over {len(mds.splits)} validation folds")
for split in mds.splits:
    print(f"  fold {split['fold']}: {split['val_start']:%Y-%m-%d} to {split['val_end']:%Y-%m-%d}")
print(
    f"last settlement scored {eval_panel['timestamp'].max():%Y-%m-%d %H:%M}, "
    f"holdout opens {holdout_start:%Y-%m-%d %H:%M}"
)

# %% [markdown]
# <a id="2-what-is-actually-in-the-panel"></a>
#
# ## 2. 面板中实际包含什么
#
# 下方每个数值都取决于每次结算时并列报价的合约数，因此应先查看这一点。本面板是**非平衡面板**：永续合约从交易所上市日期开始进入面板，此前没有历史数据。19 个合约中有 3 个是在两个验证年份期间才上市的。

# %%
universe = (
    eval_panel.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first settlement"),
        pl.col("timestamp").max().alias("last settlement"),
        pl.len().alias("settlements"),
    )
    .with_columns(
        (pl.col("settlements") / eval_panel["timestamp"].n_unique()).alias("share of window")
    )
    .sort("first settlement", "symbol")
)
display(universe)

# %% [markdown]
# 上市日期并非全部原因。notebook 03 只在其 39 个特征全部完整时才输出一行，因此只要任一窗口仍在预热，该合约就不会进入面板；其中最长窗口覆盖 90 个结算周期。其影响并非均匀分布：横截面有两段较长时期少于 10 个合约，下方所有评分都会完全跳过这些结算时点。

# %%
cross_section = (
    eval_panel.group_by("timestamp", "cv_fold").agg(pl.len().alias("perpetuals")).sort("timestamp")
)
thin = cross_section.filter(pl.col("perpetuals") < MIN_CROSS_SECTION)

fig, ax = plt.subplots(figsize=(10, 4), layout="tight")
ax.fill_between(
    cross_section["timestamp"].to_list(),
    cross_section["perpetuals"].to_list(),
    color=COLORS["slate"],
    alpha=0.55,
    linewidth=0,
)
ax.axhline(
    MIN_CROSS_SECTION,
    color=COLORS["amber"],
    linewidth=1.4,
    label=f"minimum cross-section ({MIN_CROSS_SECTION})",
)
ax.set(xlabel="Settlement (UTC)", ylabel="Perpetuals with a complete feature row", ylim=(0, None))
ax.legend(frameon=False, fontsize=7, loc="lower right")
add_message_title(
    ax,
    "The cross-section thins twice below the minimum this notebook ranks on",
    subtitle="Contracts quoted at each settlement of the two validation folds",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Filled area of contracts quoted per settlement across both validation folds, with a "
    "horizontal line at the minimum cross-section. Two runs of about a month fall below it.",
)

print(f"{thin.height} of {cross_section.height} settlements carry fewer than {MIN_CROSS_SECTION}")
print(f"smallest cross-section: {cross_section['perpetuals'].min()} perpetuals")

# %% [markdown]
# <a id="3-can-each-feature-be-trusted-and-can-it-be-ranked"></a>
#
# ## 3. 特征数据是否可信，是否能够排序？
#
# 这是两个不同的问题，本 notebook 会分别处理。
#
# **该列是否可用？**覆盖率是特征有值的行所占比例；若覆盖率低于 90%，或整列只有一个取值，就会判定失败并停止运行。陈旧度，即同一合约中与上一行取值相同的行所占比例，只报告而不作强制要求：手续费档位和拟合出的波动率参数本就应持续一段时间，因此重复值是正确现象，而非数据流陈旧。
#
# **该列能否对合约进行横截面排序？**下方的评分是在单次结算时点对报价合约计算的相关性。若某列对该时点的所有合约取值相同，就不包含排序信息，因此无法计算相关性，无论它本身可能包含多少信息。此处会识别这类列，而非等到下游失败后才发现；这些列仍保留在训练数据框中。

# %%
quality_rows = []
ordered = eval_panel.sort(["symbol", "timestamp"])
for feature in mds.feature_names:
    unchanged = ordered.select(
        (pl.col(feature) == pl.col(feature).shift(1).over("symbol")).sum()
    ).item()
    varying_dates = (
        eval_panel.group_by("timestamp")
        .agg(pl.col(feature).drop_nulls().n_unique().alias("n_unique"))
        .filter(pl.col("n_unique") >= 2)
        .height
    )
    quality_rows.append(
        {
            "feature": feature,
            "source": "temporal" if feature in temporal_cols else "financial",
            "coverage": 1 - eval_panel[feature].null_count() / len(eval_panel),
            "staleness": unchanged / max(len(eval_panel) - eval_panel["symbol"].n_unique(), 1),
            "overall_unique": eval_panel[feature].drop_nulls().n_unique(),
            "varying_date_fraction": varying_dates / eval_panel["timestamp"].n_unique(),
        }
    )

quality = pl.DataFrame(quality_rows).with_columns(
    ((pl.col("coverage") >= 0.90) & (pl.col("overall_unique") >= 2)).alias("quality_pass"),
    (pl.col("varying_date_fraction") > 0).alias("cross_sectionally_identifiable"),
)
assert quality.filter(~pl.col("quality_pass")).is_empty()
display(
    quality.group_by("source").agg(
        pl.len().alias("features"),
        pl.col("coverage").min().alias("minimum coverage"),
        pl.col("staleness").max().alias("maximum staleness"),
        pl.col("cross_sectionally_identifiable").sum().alias("rankable"),
    )
)

# %% [markdown]
# 无法进行横截面排序的列都是市场级状态：当天的结算时段和投资范围内的资金费率离散程度，按定义每次结算只有一个数值；notebook 04 的两个状态概率也在全市场上拟合，而非逐个合约拟合。它们用于提供信号解读所需的条件，因此保留在训练数据框中；只是没有可报告的横截面评分。

# %%
not_rankable = quality.filter(~pl.col("cross_sectionally_identifiable"))["feature"].to_list()
print(f"cannot be ranked across contracts: {', '.join(not_rankable)}")

# %% [markdown]
# <a id="4-the-score-how-well-does-a-feature-rank-the-next-eight-hours"></a>
#
# ## 4. 评分：特征能否为接下来八小时排序？
#
# 每次结算时，分别按特征值和之后实现的收益为合约排序，再计算这两组排序的 Spearman 相关系数，即**信息系数**。它有意定义为结算时点内的指标：检验特征能否*在当前时点*选出表现更好的合约，而不是检验它是否随市场整体变化。对每次结算重复计算，就得到一个评分序列；特征的主评分是该序列的平均值。
#
# 对序列取平均只是问题的一半。平均值有标准误，而常用公式假设各结算时点相互独立。这里有两个因素会影响这一假设，而且方向相反。相邻标签不会重叠，因为 `fwd_ret_8h` 恰好跨越一个结算区间，因此不存在多日标签带来的虚假持续性。不过资金费率每天结算三次，多个特征也基于这一周期构建，所以预计在一个资金费率日的尺度上存在依赖性。下方使用 **Newey-West** 标准误，根据序列中实际存在的相关性扩大或缩小误差区间；带宽为一个资金费率日。

# %%
rankable = quality.filter(pl.col("cross_sectionally_identifiable"))["feature"].to_list()
partitions = eval_panel.partition_by("timestamp", as_dict=True, maintain_order=True)
ic_results = {}
ic_timeseries = {}

for feature in rankable:
    observations = []
    for key, group in partitions.items():
        values = group.select(feature, mds.label_col, "cv_fold").drop_nulls()
        if len(values) < MIN_CROSS_SECTION or values[feature].n_unique() < 2:
            continue
        ic, _ = spearmanr(values[feature].to_numpy(), values[mds.label_col].to_numpy())
        if np.isfinite(ic):
            timestamp = key[0] if isinstance(key, tuple) else key
            observations.append(
                {
                    "timestamp": timestamp,
                    "cv_fold": values["cv_fold"][0],
                    "ic": ic,
                    "n_obs": len(values),
                }
            )
    if len(observations) >= MIN_IC_PERIODS:
        series = pl.DataFrame(observations).sort("timestamp")
        ic_results[feature] = compute_ic_hac_stats(series["ic"].to_numpy(), maxlags=HAC_MAXLAGS)
        ic_timeseries[feature] = series

scored_lengths = [series.height for series in ic_timeseries.values()]
print(f"{len(ic_results)} of {len(mds.feature_names)} features carry a score")
print(f"  {len(mds.feature_names) - len(rankable)} cannot be ranked across contracts")
print(f"  {len(rankable) - len(ic_results)} were rankable but had too few scored settlements")
print(
    f"scored settlements per feature: {min(scored_lengths):,} to {max(scored_lengths):,} "
    f"of {eval_panel['timestamp'].n_unique():,}"
)

# %% [markdown]
# <a id="is-the-score-the-same-in-both-validation-years"></a>
#
# ### 两个验证年份中的评分是否一致？
#
# 上方的平均值合并了两个折。只在一个年份有效、另一个年份无效的特征，与两个年份都有效的特征可能得到相同平均值，只有逐折查看才能区分。两个折不足以形成有意义的分布，因此这里只报告各折平均值的符号是否与该特征整体方向一致：两个年份都一致、仅一个一致，或都不一致。应与特征*自身的*整体方向比较，而非只看是否高于零：若某特征稳定地反向排列合约，它与稳定地正向排序同样稳定；只要模型允许反向交易，它也同样可用。

# %%
fold_stats = {}
for feature, series in ic_timeseries.items():
    per_fold = series.group_by("cv_fold").agg(pl.col("ic").mean()).sort("cv_fold")
    fold_ics = per_fold["ic"].to_list()
    overall_sign = np.sign(ic_results[feature]["mean_ic"])
    fold_stats[feature] = {
        "sign_consistency": float(np.mean([np.sign(value) == overall_sign for value in fold_ics])),
    }

stable_count = sum(stats["sign_consistency"] == 1.0 for stats in fold_stats.values())
print(f"same score sign in both validation folds: {stable_count} of {len(fold_stats)}")

# %% [markdown]
# <a id="the-score-series-before-it-is-reduced"></a>
#
# ### 汇总前的评分序列
#
# 从此处开始的所有数值都是对上方同一评分序列的标量汇总，因此先将序列绘出。序列中能看到两种模式，而下游汇总都无法显示：评分只在某一阶段出现、前后都为零；以及评分在两个验证年份之间改变符号。阴影带是平均值周围的 Newey-West 区间，由下方显著性检验使用的同一调用生成，因此图中区间和检验采用同一带宽。
#
# 曲线会在评分序列中断处断开，即第 2 节识别的两个区间以及两个折之间的连接处。若跨过缺口连线，就会让人误以为 notebook 为跳过的结算时点计算了评分。

# %%
LEADING_FOR_SERIES = 3
ROLLING_BARS = 90  # 每天三次结算，90 个周期为 30 天
eval_summary_ordering = sorted(ic_results, key=lambda name: -abs(ic_results[name]["mean_ic"]))
series_features = eval_summary_ordering[:LEADING_FOR_SERIES]


def contiguous_segments(series: pl.DataFrame) -> list[pl.DataFrame]:
    """在评分序列跳过至少一个结算时点的位置进行拆分。"""
    marked = series.sort("timestamp").with_columns(
        (pl.col("timestamp").diff() > timedelta(hours=BAR_HOURS))
        .fill_null(False)
        .cum_sum()
        .alias("_segment")
    )
    return [part.drop("_segment") for part in marked.partition_by("_segment", maintain_order=True)]


fig, axes = plt.subplots(
    len(series_features), 1, figsize=(10, 7), sharex=True, sharey=True, layout="tight"
)
for ax, feature in zip(axes, series_features, strict=True):
    stats = ic_results[feature]
    half_width = 1.96 * stats["hac_se"]
    for index, segment in enumerate(contiguous_segments(ic_timeseries[feature])):
        stamps = segment["timestamp"].to_list()
        ax.plot(stamps, segment["ic"].to_list(), color=COLORS["slate"], linewidth=0.4, alpha=0.5)
        ax.plot(
            stamps,
            segment["ic"].rolling_mean(ROLLING_BARS, min_samples=ROLLING_BARS).to_list(),
            color=COLORS["blue"],
            linewidth=1.3,
            label=f"{ROLLING_BARS}-settlement mean" if index == 0 else "_nolegend_",
        )
    ax.axhline(stats["mean_ic"], color=COLORS["amber"], linewidth=1.0, label="average")
    ax.axhspan(
        stats["mean_ic"] - half_width,
        stats["mean_ic"] + half_width,
        color=COLORS["amber"],
        alpha=0.25,
        lw=0,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_ylabel(feature, fontsize=7)
axes[0].legend(frameon=False, fontsize=6, ncols=2, loc="upper left")
axes[-1].set_xlabel("Settlement (UTC)")
add_message_title(
    axes[0],
    "The score at one settlement swings far wider than the average it makes",
    subtitle="The three features with the largest average; amber band is the Newey-West interval",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Three stacked panels, one per feature, each showing the per-settlement score in grey, a "
    "rolling mean in blue, and a narrow amber band around the average near zero.",
)

# %% [markdown]
# <a id="fold-by-fold"></a>
#
# ### 逐折比较
#
# 将同一证据按年份拆分。每个特征在每个验证年份各有一个点，并以菱形标出合并平均值；这样两个年份的评分分别落在零两侧的特征就会显现出来，而不会被平均值掩盖。

# %%
FOLD_FEATURES_SHOWN = 12
fold_features = [name for name in eval_summary_ordering if name in fold_stats][:FOLD_FEATURES_SHOWN]
fig, ax = plt.subplots(figsize=(10, 6), layout="tight")
for row, feature in enumerate(reversed(fold_features)):
    per_fold = (
        ic_timeseries[feature].group_by("cv_fold").agg(pl.col("ic").mean()).sort("cv_fold")["ic"]
    ).to_list()
    ax.scatter(
        per_fold,
        [row] * len(per_fold),
        color=COLORS["slate"],
        s=34,
        zorder=3,
        label="validation year" if row == 0 else "_nolegend_",
    )
    ax.scatter(
        [ic_results[feature]["mean_ic"]],
        [row],
        color=COLORS["amber"],
        marker="D",
        s=44,
        zorder=4,
        label="pooled average" if row == 0 else "_nolegend_",
    )
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_yticks(range(len(fold_features)))
ax.set_yticklabels(list(reversed(fold_features)), fontsize=7)
ax.set_xlabel("Average score within a validation year")
ax.legend(frameon=False, fontsize=7, loc="lower left")
add_message_title(
    ax,
    "The strongest features keep their sign in both validation years",
    subtitle=f"The {FOLD_FEATURES_SHOWN} features with the largest average, one point per year",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Horizontal strip plot of per-year average scores for the twelve strongest features, with a "
    "diamond marking each feature's pooled average. All points sit left of zero.",
)

# %% [markdown]
# <a id="5-paying-for-the-search"></a>
#
# ## 5. 搜索带来的代价
#
# 本次评分了 40 个特征，因此即使完全由偶然造成，其中最弱的特征也可能有约两次通过 5% 显著性检验。**Benjamini-Hochberg** 程序用于控制这一风险：它不逐个询问单个特征在不存在关系时是否罕见，而是控制所有被判为显著的结果中错误发现所占比例，并根据所属特征集合的大小调整每项检验。此处搜索集合是主标签上的 40 个特征，也是本次检查的全部候选项。
#
# 下方朴素方法和 Newey-West 方法的计数，分别根据各自的 t 统计量计算；二者都不是从另一种方法的 p 值推导出来的。

# %%
feature_names = list(ic_results)
hac_p_values = [ic_results[name]["p_value"] for name in feature_names]
naive_p_values = [2 * norm.sf(abs(ic_results[name]["naive_t_stat"])) for name in feature_names]
fdr_result = benjamini_hochberg_fdr(hac_p_values, alpha=0.05, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if name in temporal_cols else "financial" for name in feature_names],
        "mean_ic": [ic_results[name]["mean_ic"] for name in feature_names],
        "hac_t": [ic_results[name]["t_stat"] for name in feature_names],
        "hac_p": hac_p_values,
        "naive_t": [ic_results[name]["naive_t_stat"] for name in feature_names],
        "naive_p": naive_p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
    }
).sort(pl.col("mean_ic").abs(), descending=True)

n_naive = sum(value < 0.05 for value in naive_p_values)
n_hac = sum(value < 0.05 for value in hac_p_values)
n_fdr = int(fdr_result["n_rejected"])
leading = eval_summary.row(0, named=True)
print(f"significant at 5%: naive {n_naive}, Newey-West {n_hac}, after BH correction {n_fdr}")
print(f"largest average score: {leading['mean_ic']:.3f} on {leading['feature']}")

# %% [markdown]
# <a id="sign-first-then-magnitude"></a>
#
# ### 先看方向，再看幅度
#
# 下图按评分幅度排序，因此容易忽略这些评分的符号始终相同。所有最强特征的评分都为**负**：溢价高、资金费率高或价格波动最剧烈的合约，未来八小时的收益反而*更低*。这符合拥挤假设的预测：溢价较高说明多头正在为持有已经热门的仓位付费。这也意味着基于这些特征构建的模型必须允许做空；若只按评分幅度排序，就会完全掩盖这一点。

# %%
top_ic = eval_summary.head(20).sort("mean_ic")
fig, ax = plt.subplots(figsize=(10, 7), layout="tight")
bar_colors = [COLORS["blue"] if value else COLORS["amber"] for value in top_ic["fdr_sig"]]
ax.barh(top_ic["feature"].to_list(), top_ic["mean_ic"].to_list(), color=bar_colors)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set(xlabel="Average score across the validation folds", ylabel="Feature")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS["blue"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["amber"]),
]
ax.legend(
    handles,
    ["clears the correction", "does not clear it"],
    frameon=False,
    fontsize=7,
    loc="upper left",
)
add_message_title(ax, "Every one of the twenty strongest features scores negative")
fig.tight_layout()
show_with_alt(
    fig,
    "Horizontal bars of the twenty largest average scores, all extending left of zero, coloured "
    "by whether the feature clears the multiple-testing correction.",
)

# %% [markdown]
# <a id="what-the-correction-for-dependence-costs-or-pays"></a>
#
# ### 依赖性校正带来的代价或收益
#
# 将两种 t 统计量相互作图，可看出 Newey-West 标准误对每个特征的影响。对角线上的点不受影响。本象限中位于对角线下方的点，其显著性经校正后*更高*而非更低：评分序列在资金费率周期上存在负相关，因此把结算时点视为独立观测，会低估平均值的精度，而非高估。变化幅度较小，这符合标签窗口互不重叠时的预期。

# %%
limit = 1.1 * max(eval_summary["naive_t"].abs().max(), eval_summary["hac_t"].abs().max())
fig, ax = plt.subplots(figsize=(7, 7), layout="tight")
ax.scatter(
    eval_summary["naive_t"].to_list(),
    eval_summary["hac_t"].to_list(),
    color=[COLORS["blue"] if value else COLORS["amber"] for value in eval_summary["fdr_sig"]],
    alpha=0.8,
)
ax.plot([-limit, limit], [-limit, limit], color=COLORS["neutral"], linestyle="--")
ax.set(
    xlabel="t-statistic treating settlements as independent",
    ylabel="t-statistic corrected for dependence",
    xlim=(-limit, limit),
    ylim=(-limit, limit),
)
ax.set_aspect("equal", adjustable="box")
add_message_title(ax, "Correcting for funding-cycle dependence strengthens the strongest")
fig.tight_layout()
show_with_alt(
    fig,
    "Scatter of corrected against uncorrected t-statistics with a diagonal reference line. The "
    "largest negative points sit slightly below the diagonal.",
)

# %% [markdown] tags=["results"]
# **44** 个特征中有 **40** 个可以评分；其余 4 个在每次结算时对整个横截面取同一个值，无法排序。两个验证年份共 **2,189** 个结算时点中，每个评分最多使用 **2,003** 个，因为有 **186** 个时点的报价合约少于 10 个。40 个可评分特征中有 **30** 个通过 Benjamini-Hochberg 校正，**34** 个在两个验证年份保持相同符号。平均评分最大的是 `price_vol_7d`，数值为 **-0.041**。

# %% [markdown]
# <a id="6-is-the-relationship-shaped-like-a-ranking"></a>
#
# ## 6. 这种关系是否呈现为排序？
#
# 无论效应集中在极端值还是均匀分布在中间，秩相关看起来都一样；但对一端做多、另一端做空的策略来说，两者差别很大。因此，每次结算时按特征将合约分成五个等量组，再对各组收益跨结算时点取平均。
#
# 分组边界仅由该结算时点正在报价的合约确定，不受其他因素影响；因此，该诊断与配套评分回答相同的问题：根据当前可见的信息，排名最高的一组是否胜过排名最低的一组？
#
# 有两类结算时点会被排除；为了让分组画像和评分含义一致，二者必须排除相同的时点。第一类是横截面低于最低门槛的时点，与第 4 节相同，这样分组画像和评分使用的就是同一组结算时点，而非大致相同的两个集合。第二类是特征不同取值的数量少于分组数，因而无法分成五组。手续费档位等只有两个取值的特征，每个结算时点都属于这种情况：取值相同的合约秩也相同，会进入同一组，五组最终会合并为两组。这类特征不会生成分组画像，也不会得到 `monotonicity` 值。
#
# 每组收益分两步取平均：先计算单次结算内该组各合约的平均收益，再对各结算时点取平均。因此，有 19 个合约报价的结算时点与只有 10 个合约报价的结算时点权重相同。这对应每次结算都再平衡的组合实际获得的收益，也与配套评分使用相同的样本权重。若将所有合约-结算观测一次性汇总平均，横截面更宽的结算时点就会占更大权重，但结果不会显示这种变化：仍会画出五根柱，也仍会得到 `monotonicity` 值。
#
# 每组同时绘制平均值和中位数。平均值表示持有该组内所有合约的组合收益；中位数表示典型合约的表现。八小时加密货币收益具有厚尾，因此二者可能方向相反；若出现这种情况，秩评分更接近中位数，因为二者都忽略极端值的幅度，而平均值恰恰会受到该幅度影响。写入登记表的 `monotonicity` 列根据平均收益计算，这是本案例研究与其他八个案例研究共用的约定。
#
# 此图按评分选择特征，并跳过评分序列与已绘制特征完全相同的项。四个溢价特征在每次结算时都会给合约生成相同排序，若全部绘制就会重复四次同一张图。第 7 节会进一步讨论这一点。

# %%
FEATURES_SHAPED = 6


shape_features: list[str] = []
quantile_profiles = {}
monotonicity = {}
too_coarse: list[str] = []
for candidate in eval_summary.filter(pl.col("fdr_sig"))["feature"].to_list():
    if any(
        ic_timeseries[candidate].height == ic_timeseries[chosen].height
        and np.allclose(ic_timeseries[candidate]["ic"], ic_timeseries[chosen]["ic"])
        for chosen in shape_features
    ):
        continue
    profile = quantile_profile(
        eval_panel,
        candidate,
        mds.label_col,
        date_col="timestamp",
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None:
        too_coarse.append(candidate)
        continue
    shape_features.append(candidate)
    quantile_profiles[candidate] = {
        "mean": profile.means,
        "median": profile.medians,
        "settlements": (profile.periods_used, profile.periods_available),
    }
    monotonicity[candidate] = profile.monotonicity
    if len(shape_features) == FEATURES_SHAPED:
        break

print(f"profiles built for {len(shape_features)} features with distinct score series")
for feature in shape_features:
    used, available = quantile_profiles[feature]["settlements"]
    print(f"  {feature}: {used:,} of {available:,} settlements split {N_QUANTILES} ways")
if too_coarse:
    print(f"too few distinct values to split at any settlement: {', '.join(too_coarse)}")

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, layout="tight")
for ax, feature in zip(axes.flat, shape_features, strict=False):
    profile = quantile_profiles[feature]
    bins = range(1, len(profile["mean"]) + 1)
    ax.bar(bins, profile["mean"], color=COLORS["blue"], label="group average")
    ax.plot(
        bins,
        profile["median"],
        color=COLORS["amber"],
        marker="o",
        markersize=3,
        label="group median",
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
    ax.set_title(feature, fontsize=9)
    ax.set_ylabel("Forward eight-hour return")
for ax in axes[-1]:
    ax.set_xlabel("Group, lowest to highest within a settlement")
axes.flat[0].legend(frameon=False, fontsize=7)
for ax in axes.flat[len(shape_features) :]:
    ax.set_visible(False)
fig.suptitle(
    "Where the average and the median disagree, the score follows the median",
    x=0.06,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
show_with_alt(
    fig,
    "Six small panels, one per feature, each with five bars for the group average return and an "
    "amber line for the group median across the same five groups.",
)

# %% [markdown]
# <a id="7-which-features-are-the-same-evidence-twice"></a>
#
# ## 7. 哪些特征重复表达了相同证据？
#
# 40 个评分不等于 40 份独立证据。若多个特征基于相同输入和重叠窗口构建，它们就会同步变化；线性模型同时使用它们时，无法区分各自的贡献。下方的成对秩相关在约 200 个结算时点的样本上计算；这一数量足以排列特征对，也能以较低成本遍历所有特征对。判断一对特征是否冗余的阈值与 notebook 03 绘制冗余树时使用的阈值相同，并从配置读取而非重复输入。
#
# 每个特征还属于一个**特征系列**，即在同一假设下基于同一输入构建的一组特征。系列登记表位于 `config/setup.yaml`，notebook 03 会根据它分配系列，因此本 notebook 也读取同一登记表，而不重复声明。notebook 04 生成的两个系列在此处补充，因为它们由模型输出，而非直接根据价格和资金费率数据构建。

# %%
families = dict(assign_families(financial_cols, FAMILY_REGISTER))
families.update(
    {name: "temporal_volatility" for name in temporal_cols if name.startswith("garch_")}
)
families.update({name: "temporal_regime" for name in temporal_cols if name.startswith("hmm_")})
assert set(families) == set(mds.feature_names)
display(
    pl.DataFrame({"feature": list(families), "family": list(families.values())})
    .group_by("family")
    .agg(pl.len().alias("features"))
    .sort("family")
)

# %%
sample_dates = (
    eval_panel["timestamp"]
    .unique()
    .sort()
    .gather_every(max(1, eval_panel["timestamp"].n_unique() // 200))
)
# 使用 `implode`：polars 已将 `is_in` 接收同一数据类型的 Series 视为含义不明确，无法区分“此值是否属于该集合”和逐元素比较。将 Series 收拢后即可明确表示前一种意图。已验证筛选出的行与原写法相同。
correlation_sample = eval_panel.filter(pl.col("timestamp").is_in(sample_dates.implode()))
high_corr_pairs = []
for left_idx, left in enumerate(rankable):
    for right in rankable[left_idx + 1 :]:
        pair = correlation_sample.select(left, right).drop_nulls()
        if len(pair) < MIN_IC_PERIODS:
            continue
        correlation = float(spearmanr(pair[left].to_numpy(), pair[right].to_numpy()).statistic)
        if np.isfinite(correlation) and abs(correlation) > REDUNDANCY_CUT:
            high_corr_pairs.append((left, right, correlation))

high_corr_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
print(f"{len(high_corr_pairs)} pairs correlate above {REDUNDANCY_CUT:.2f} in absolute value")
print(f"measured on {len(sample_dates)} sampled settlements")

# %%
pair_plot = high_corr_pairs[:20][::-1]
pair_labels = [f"{left} / {right}" for left, right, _ in pair_plot]
pair_values = [value for _, _, value in pair_plot]
fig, ax = plt.subplots(figsize=(11, 8), layout="tight")
ax.barh(
    pair_labels,
    pair_values,
    color=[COLORS["blue"] if value >= 0 else COLORS["amber"] for value in pair_values],
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.axvline(REDUNDANCY_CUT, color=COLORS["amber"], linewidth=1.0, linestyle="--")
ax.axvline(-REDUNDANCY_CUT, color=COLORS["amber"], linewidth=1.0, linestyle="--")
ax.set(xlabel="Rank correlation over sampled settlements", ylabel="Feature pair", xlim=(-1, 1))
add_message_title(
    ax,
    "The strongest pairs are near-duplicates, not merely related",
    subtitle="Dashed lines mark the redundancy threshold the case study declares",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Horizontal bars of the twenty most strongly correlated feature pairs, all positive and "
    "close to one, with dashed lines at the declared redundancy threshold.",
)

# %% [markdown]
# 将结算时点合并后计算成对相关性，会低估最明显的重复情况。四个溢价特征——原始水平、横截面排名、相对横截面中位数的偏差、横截面 z-score——在每个结算时点内，都是同一个量的严格递增函数。因此它们会产生完全相同的合约排序、每个结算时点也得到相同评分，彼此只对应一份证据；但由于映射关系在不同结算时点之间会变化，合并样本后的相关性仍可能低于 1。第 5 节的搜索计数将它们算作四项，这种处理在保守方向上是合理的。

# %%
identical_groups: dict[str, list[str]] = {}
for feature in eval_summary_ordering:
    for representative, members in identical_groups.items():
        if ic_timeseries[feature].height == ic_timeseries[representative].height and np.allclose(
            ic_timeseries[feature]["ic"], ic_timeseries[representative]["ic"]
        ):
            members.append(feature)
            break
    else:
        identical_groups[feature] = [feature]
display(
    pl.DataFrame(
        [
            {"features carrying one ordering": ", ".join(members), "count": len(members)}
            for members in identical_groups.values()
            if len(members) > 1
        ]
    )
)

# %% [markdown]
# <a id="8-the-ledger"></a>
#
# ## 8. 评估登记表
#
# 每个特征都会得到一项判断及其依据，并写入 `evaluation/triage_ledger.parquet`。第 20 章会一次性读取九个案例研究的该文件，并据此构建比较结果。
#
# 规则有两种途径得到 `PROCEED`，各自回答不同问题。第一种是**确认**途径：特征通过了针对搜索规模的多重检验校正，因此其评分不太可能只是查看 40 个特征后偶然得到的结果。第二种是**探索**途径：特征在两个验证年份保持相同符号，且其平均评分的绝对值达到 notebook 开头打印的探索阈值。该阈值是判断而非推断。设置它是为了避免在横截面较小、几乎没有特征能通过显著性校正时，下一个阶段无特征可供建模。阈值约比此处最强评分低一个数量级，又比无法与零区分的评分高一个数量级。通过这一途径晋级的特征尚未得到确认；登记表的 `note` 列会记录触发了哪种途径，以便读者区分二者。
#
# `REVISE` 并非拒绝该特征，而是表示它没有自身的单变量证据。对于条件变量而言，这是预期结果，因为其作用是改变其他特征的解读方式。
#
# 书中规则定义的第三种结果是 `STOP`，用于无法信任其列数据的特征。本登记表中不会出现该结果，因为第 3 节的完整性检查会直接报错，不会将这类列传到此处。
#
# 这三种结果都不会筛除特征。模型 notebook 会使用全部 44 个特征训练。若在此处执行特征选择，就会依据模型随后用于评分的同一批验证年份选择特征，从而使验证结果失去意义。


# %%
def assign_triage(feature: str, quality_row: dict, result: dict | None) -> tuple[str, str]:
    """应用书中的分流规则，同时保持模型输入约定不变。"""
    if not quality_row["quality_pass"]:
        return "STOP", "quality_failure"
    if result is None:
        return "REVISE", "conditioning_not_cross_sectional"
    is_fdr = bool(fdr_lookup[feature]["fdr_sig"])
    stable = fold_stats[feature]["sign_consistency"] == 1.0
    above_threshold = abs(result["mean_ic"]) >= IC_THRESHOLD
    if is_fdr:
        return "PROCEED", "fdr_significant"
    if stable and above_threshold:
        return "PROCEED", "stable_above_threshold"
    return "REVISE", "weak_univariate"


# %%
fdr_lookup = {row["feature"]: row for row in eval_summary.to_dicts()}
ledger_rows = []
for feature in mds.feature_names:
    quality_row = quality.filter(pl.col("feature") == feature).row(0, named=True)
    result = ic_results.get(feature)
    decision, note = assign_triage(feature, quality_row, result)
    ledger_rows.append(
        {
            "feature": feature,
            "family": families[feature],
            "source": quality_row["source"],
            "mean_ic": None if result is None else result["mean_ic"],
            "hac_t": None if result is None else result["t_stat"],
            "fdr_p": None if result is None else fdr_lookup[feature]["fdr_p"],
            "sign_consistency": None if result is None else fold_stats[feature]["sign_consistency"],
            "monotonicity": monotonicity.get(feature),
            "coverage": quality_row["coverage"],
            "staleness": quality_row["staleness"],
            "decision": decision,
            "note": note,
        }
    )

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
display(triage_ledger.group_by("decision", "note").len().sort("decision", "note"))

# %%
ic_ts_all = pl.concat(
    [
        series.with_columns(pl.lit(feature).alias("feature"))
        for feature, series in ic_timeseries.items()
    ]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
print(f"triage ledger: {len(triage_ledger)} features")
print(f"score series: {len(ic_ts_all):,} feature-settlements")

# %% [markdown] tags=["results"]
# 登记表中有 **32** 个特征为 `PROCEED`，**12** 个为 `REVISE`。其中 **30** 个通过搜索规模校正后晋级，另外 **2** 个通过探索途径晋级；需要修订的 12 个特征中，有 **4** 个是无法计算横截面评分的市场级特征。**45** 对特征的绝对相关系数高于 **0.70**，另有 **4** 个溢价特征产生完全相同的合约排序，因此 44 列所包含的独立证据远少于 44 份。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **按策略实际使用方式评估特征。**策略在每个结算时点对合约进行横截面排序，因此评分是在每个时点计算合约间相关性，再对结算时点取平均。分组画像和冗余检查等后续诊断也采用相同方式，这样它们回答的是同一个问题，而非三个碰巧一致的问题。
# 2. **根据交叉验证折而非日历时间构建评估数据框。**若某个特征本身按折拟合，那么一行只在测试它的那一折中属于样本外数据；若在所有折中都使用某一折的特征列，就会悄悄让模型在自己的训练数据上评分。
# 3. **误差区间是估计的一部分。**计算评分序列的平均值很容易；真正的问题是结算时点是否足够独立，能否按这种方式取平均。应根据序列中实际存在的依赖性回答，而非假设其不存在。
# 4. **按搜索规模校正，并说明搜索了多少项。**若不说明尝试过多少个候选项，就无法解读显著性结论；多个特征可能只是同一排序的不同表示，因此评分特征数不等于实际搜索的独立候选数。
# 5. **筛查不等于选择。**登记表只记录证据。在训练矩阵中根据验证结果筛选特征、再用同一批验证年份评估模型，正是此处将筛查与选择分开的目的所在。
#
# **已知局限**
#
# - 单变量筛查无法识别交互效应。若某个特征只在一种状态下有效，或只与其他特征组合时有效，它在此处的评分可能接近零，但仍有用。第 11 章和第 12 章会作出关键判断。
# - 两折足以区分“两个年份都有效”和“只在一个年份有效”，却不足以形成分布。只有两个数值的四分位距毫无意义。
# - 评分只在至少有 10 个合约报价的结算时点计算，因此排除了两段约一个月的时期。这些时期发生的情况不会体现在此处任何数值中。
# - 本 notebook 不判断特征是否可交易。此处的评分还必须经受成本、仓位规模和换手率的检验，才可能带来收益；这些问题由回测 notebook 处理。
#
# **下一步**：[`06_linear`](06_linear.ipynb) 将在包含全部 44 列的数据框上拟合第一批模型。

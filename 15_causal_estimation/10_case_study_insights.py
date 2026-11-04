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
# <a id="case-study-insights-causal-estimation"></a>
#
# # 案例研究洞察：因果估计
#
# **Docker 镜像**：`ml4t`
#
# **目的**：比较九个案例研究中登记的正交化处理效应，同时避免将单位不同的效应强行排成名次。
#
# **学习目标**
#
# - 结合 HAC 不确定性和区块置换反驳检验来解读 DML 效应。
# - 比较朴素 OLS 系数与正交化估计值。
# - 区分多个标签和真正不同的预测期限。
# - 将因果证据解读为识别诊断，而非交易信号。
#
# **教材参考**：第 15.6 节和第 15.7 节。
#
# **预备条件**：每个案例研究都具有完整的 `run_log/registry.db`，且至少一个案例登记过因果运行结果。如果某个注册表的 `causal_runs` 表为空，notebook 会报告该案例尚未运行因果阶段，而不会因此失败；若所有注册表都为空，notebook 就会停止，因为没有可比较的内容。本 notebook 只读取这些注册表，不会修改它们。

# %%
"""案例研究洞察：对已登记的 DML 结果进行因果估计分析。"""

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    DATASET_META,
    PRIMARY_LABELS,
    SHORT_NAMES,
    registry_path,
)
from utils.paths import registry_readonly_uri
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
SIG_T = 1.96

# %% [markdown]
# <a id="1-registry-contract"></a>
#
# ## 1. 注册表约定
#
# 每个案例研究对每个已登记标签恰好贡献一行。加载器以不可变只读模式打开 SQLite，检查完整性，并拒绝重复标签。执行证据固定了用于发布的九个注册表哈希值。

# %%
TREATMENT_LABELS = {
    "etfs": "Momentum (skip-recent 6m/1m)",
    "crypto_perps_funding": "Premium z-score (14d)",
    "cme_futures": "Carry (%)",
    "fx_pairs": "FX momentum (skip-recent)",
    "us_equities_panel": "12-1 momentum",
    "us_firm_characteristics": "12-2 momentum",
    "sp500_equity_option_analytics": "IV-RV spread",
    "nasdaq100_microstructure": "Signed volume share",
    "sp500_options": "Variance risk premium (21d)",
}

CASE_ORDER = {case_study: rank for rank, case_study in enumerate(CASE_STUDY_IDS)}

# %% [markdown]
# 加载器会从单个注册表中按标签返回当前因果结果行。重新拟合不会覆盖被替代的行，而是新增一行，并通过 `supersedes_hash` 指向旧行，因此注册表会保留历史记录；查询必须排除所有已被替代的哈希值，才能得到每个标签一行。注册表缺失、完整性检查失败，或某个标签仍有两行有效记录，都会导致 notebook 停止，因为这些情况都意味着注册表损坏。注册表完整但没有因果结果行则是另一种情况：该案例尚未运行因果阶段，加载器会返回空数据框，供下方章节指出这一情况，而不会让 notebook 失败。
#
# 案例研究代码通过三个条件决定读者应解析哪一行。“未被替代”只是其中之一；当前行还必须带有当前身份版本，并符合所需的执行等级。本 notebook 将注册表作为文件读取，只实现“未被替代”这一条件，因此也会接受使用较旧身份版本或预览等级写入的行。就目前的注册表而言，两套规则会选出相同的行。权威逻辑位于 `case_studies/utils/registry/store.py` 中的 `current_causal_identities`；需要完整规则的读者应调用它，而不是复制下方查询。
#
# 连接为只读；是否也可设为不可变，由 `registry_readonly_uri` 决定。`immutable=1` 向 SQLite 声明文件在连接打开期间不会发生变化，因此 SQLite 可以跳过锁定，也不必打开预写日志。
# 正在被批量扫描写入的案例目录并不满足这一条件；在这里使用该标记还会造成双重错误：下方的完整性检查和查询使用同一连接，因此检查会认证 WAL 之前的主数据库文件，随后查询读到的也会是刚被检查批准的同一份过期快照。
# 对于下载后的产物包，该保证成立，因为其目录树保持不可写；此时正是该标记使 WAL 读取器能够打开文件。


# %%
def _load_causal_runs(case_study: str) -> pl.DataFrame:
    """从案例研究注册表中按标签加载当前因果结果行。"""
    db_path = registry_path(case_study).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Missing registry for {case_study}: {db_path}")

    with sqlite3.connect(registry_readonly_uri(db_path), uri=True) as connection:
        connection.row_factory = sqlite3.Row
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Registry integrity failed for {case_study}: {integrity}")
        rows = connection.execute(
            "SELECT causal_hash, label, treatment, confounders_json, n_folds, "
            "embargo, n_obs, dml_effect, dml_se_hac, p_value_hac, naive_effect, "
            "confounding_bias_pct, refutation_p, created_at FROM causal_runs "
            "WHERE causal_hash NOT IN ("
            "  SELECT supersedes_hash FROM causal_runs WHERE supersedes_hash IS NOT NULL"
            ") ORDER BY label"
        ).fetchall()

    if not rows:
        return pl.DataFrame()
    frame = pl.DataFrame([dict(row) for row in rows], infer_schema_length=None)
    duplicates = frame.group_by("label").len().filter(pl.col("len") != 1)
    if not duplicates.is_empty():
        raise RuntimeError(
            f"Ambiguous causal labels for {case_study}, two rows neither of which is "
            f"superseded: {duplicates}"
        )
    return frame


# %% [markdown]
# 数据增强会补充展示用元数据，并直接从每条登记记录推导 HAC 统计量、置信区间、混杂因素数量和反驳检验分类。


# %%
def _enrich_causal(frame: pl.DataFrame, case_study: str) -> pl.DataFrame:
    """添加展示用元数据和推导得到的不确定性字段。"""
    return frame.with_columns(
        case_study=pl.lit(case_study),
        case_order=pl.lit(CASE_ORDER[case_study]),
        short_name=pl.lit(SHORT_NAMES[case_study]),
        frequency=pl.lit(DATASET_META[case_study]["frequency"]),
        primary_label=pl.lit(PRIMARY_LABELS[case_study]),
        treatment_label=pl.lit(TREATMENT_LABELS[case_study]),
        n_confounders=pl.col("confounders_json").map_elements(
            lambda value: len(json.loads(value or "[]")), return_dtype=pl.Int64
        ),
        t_hac=pl.when(pl.col("dml_se_hac") > 0)
        .then(pl.col("dml_effect") / pl.col("dml_se_hac"))
        .otherwise(None),
        ci_lo=pl.col("dml_effect") - SIG_T * pl.col("dml_se_hac"),
        ci_hi=pl.col("dml_effect") + SIG_T * pl.col("dml_se_hac"),
        refutation_class=pl.col("refutation_p").map_elements(
            lambda value: None if value is None else ("Passes" if value < 0.05 else "Fails"),
            return_dtype=pl.Utf8,
        ),
    )


# %% [markdown]
# 一次加载所有注册表可以明确展示覆盖情况。已登记因果结果的案例研究必须在其主标签下恰好有一行；下方每张图和每句话所用的分母都是成功加载的案例研究数量，而不是仓库中存在的案例研究总数。两种数量会并列打印，避免将只覆盖部分案例的图误读为完整结果。

# %%
all_frames = []
missing_causal = []
for case_study in CASE_STUDY_IDS:
    raw_frame = _load_causal_runs(case_study)
    if raw_frame.is_empty():
        missing_causal.append(case_study)
        continue
    case_frame = _enrich_causal(raw_frame, case_study)
    primary_count = case_frame.filter(pl.col("label") == PRIMARY_LABELS[case_study]).height
    if primary_count != 1:
        raise RuntimeError(
            f"Expected one primary row for {case_study}/{PRIMARY_LABELS[case_study]}, "
            f"found {primary_count}"
        )
    all_frames.append(case_frame)

if not all_frames:
    raise RuntimeError("No case study has registered a causal run; nothing to compare")

all_causal = pl.concat(all_frames, how="diagonal_relaxed")
primary_df = all_causal.filter(pl.col("label") == pl.col("primary_label")).sort("case_order")
n_expected = primary_df.height
print(f"Causal coverage: {n_expected} of {len(CASE_STUDY_IDS)} case studies")
if missing_causal:
    print(
        "No causal row registered yet, so absent from every chart and count below: "
        + ", ".join(SHORT_NAMES[case_study] for case_study in missing_causal)
    )

# %%
coverage_df = primary_df.select(
    "short_name",
    "frequency",
    "label",
    "causal_hash",
    "treatment",
    "n_confounders",
    "n_obs",
).rename({"label": "primary_label"})
coverage_df

# %% [markdown]
# 该表既检查覆盖情况，也是数据来源追踪界面：它展示每个面板选用的因果哈希、处理变量、样本量和主标签。

# %% [markdown]
# <a id="2-primary-label-effects-and-hac-uncertainty"></a>
#
# ## 2. 主标签效应与 HAC 不确定性
#
# 不同面板的效应单位不同，因此表格以各自的原生单位报告效应和置信区间，而图表比较无量纲的 HAC 统计量。实心标记表示区间在常用的双侧阈值下不包含零。

# %%
forest_df = primary_df.sort("t_hac")
forest_y = np.arange(forest_df.height)
forest_effect = forest_df["dml_effect"].to_numpy()
forest_t = forest_df["t_hac"].to_numpy()
forest_significant = np.abs(forest_t) > SIG_T
n_sig = int(forest_significant.sum())
n_pos_sig = int(((forest_effect > 0) & forest_significant).sum())
n_neg_sig = int(((forest_effect < 0) & forest_significant).sum())

# %%
forest_df.select(
    "short_name",
    "label",
    "dml_effect",
    "ci_lo",
    "ci_hi",
    "t_hac",
    "p_value_hac",
    "refutation_p",
)

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.hlines(
    forest_y,
    0,
    forest_t,
    color=COLORS["neutral"],
    linewidth=1.0,
)
ax.scatter(
    forest_t[forest_significant],
    forest_y[forest_significant],
    s=65,
    color=COLORS["blue"],
    label=f"|t| > {SIG_T:g}",
    zorder=3,
)
ax.scatter(
    forest_t[~forest_significant],
    forest_y[~forest_significant],
    s=65,
    facecolor=COLORS["bg_light"],
    edgecolor=COLORS["blue"],
    label=f"|t| <= {SIG_T:g}",
    zorder=3,
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.axvline(SIG_T, color=COLORS["amber"], linewidth=0.8, linestyle=":")
ax.axvline(-SIG_T, color=COLORS["amber"], linewidth=0.8, linestyle=":")
ax.set_yticks(forest_y, forest_df["short_name"].to_list())
ax.set_xlabel("HAC t-statistic (dimensionless)")
add_message_title(ax, "HAC t-statistic of each case study's primary effect")
ax.legend(frameon=False, loc="best")
show_with_alt(
    fig,
    "Forest plot with one row per case study, largest t-statistic at the top, plotting the "
    "Driscoll-Kraay t-statistic of that panel's primary DML effect as a stem running from "
    "zero to a marker. A dashed vertical line marks zero and two dotted lines mark the plus "
    "and minus significance threshold; a marker is filled or open according to whether the "
    "t-statistic clears it, and a legend says which is which.",
)

# %%
sig_names = forest_df.filter(pl.col("t_hac").abs() > SIG_T)["short_name"].to_list()
display(
    Markdown(
        f"The HAC interval excludes zero for **{n_sig} of {n_expected}** panels "
        f"({n_pos_sig} positive and {n_neg_sig} negative): "
        f"**{', '.join(sig_names) if sig_names else 'none'}**. The other panels remain "
        "compatible with a zero orthogonalized effect at this threshold."
    )
)

# %% [markdown]
# <a id="3-naive-ols-versus-orthogonalized-effects"></a>
#
# ## 3. 朴素 OLS 与正交化效应的比较
#
# 混杂偏差按以下公式计算：
#
# $$
# \text{Bias\%}=
# \frac{\hat{\theta}_{\text{naive}}-\hat{\theta}_{\text{DML}}}
# {|\hat{\theta}_{\text{DML}}|}\times 100.
# $$
#
# 该指标的符号表示方向，不能用于按幅度排序。系数符号反转会改变定性解读，因此会单独报告。

# %%
bias_df = primary_df.filter(pl.col("confounding_bias_pct").is_not_null()).sort(
    pl.col("confounding_bias_pct").abs()
)
bias_values = bias_df["confounding_bias_pct"].to_numpy()
bias_y = np.arange(bias_df.height)
median_abs_bias = float(bias_df["confounding_bias_pct"].abs().median())
n_large_bias = int((bias_df["confounding_bias_pct"].abs() > 50).sum())
max_bias_row = bias_df.sort(pl.col("confounding_bias_pct").abs(), descending=True).row(
    0, named=True
)
reversal_df = primary_df.filter(
    (pl.col("naive_effect") * pl.col("dml_effect") < 0) & pl.col("naive_effect").is_not_null()
)

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.8))
bias_colors = [COLORS["copper"] if value > 0 else COLORS["blue"] for value in bias_values]
ax.barh(bias_y, bias_values, color=bias_colors, alpha=0.85, height=0.6)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
for boundary in (-50, 50):
    ax.axvline(boundary, color=COLORS["neutral"], linewidth=0.7, linestyle=":")
ax.set_yticks(bias_y, bias_df["short_name"].to_list())
ax.set_xlabel("Signed confounding bias (%)")
add_message_title(
    ax,
    "Signed confounding bias of the naive estimate on each primary-label panel",
    subtitle="Positive means the naive estimate is the larger one",
)
ax.legend(
    handles=[
        Patch(color=COLORS["copper"], label="Naive estimate is greater"),
        Patch(color=COLORS["blue"], label="Naive estimate is smaller"),
    ],
    frameon=False,
    loc="best",
)
show_with_alt(
    fig,
    "Horizontal bar chart with one bar per case study, ordered by absolute size, giving the "
    "signed confounding bias of the naive estimate as a percentage of the adjusted one. A "
    "solid line marks zero and "
    "dotted lines mark plus and minus fifty percent; bars are coloured by whether the naive "
    "estimate is the larger or the smaller of the two, and a legend says which.",
)

# %%
reversal_df.select(
    "short_name",
    "treatment_label",
    pl.col("naive_effect").alias("naive"),
    pl.col("dml_effect").alias("dml"),
    "t_hac",
    "refutation_p",
).sort("short_name")

# %%
reversal_names = reversal_df["short_name"].to_list()
display(
    Markdown(
        f"The median absolute bias is **{median_abs_bias:.1f} percent** and "
        f"**{n_large_bias} of {n_expected}** panels exceed half. The largest absolute bias "
        f"is **{abs(max_bias_row['confounding_bias_pct']):.1f}%** on "
        f"**{max_bias_row['short_name']}**. Naive and DML signs disagree on "
        f"**{reversal_df.height}** panels: **{', '.join(reversal_names) or 'none'}**."
    )
)

# %% [markdown]
# <a id="4-parametric-and-permutation-evidence"></a>
#
# ## 4. 参数检验与置换检验的证据
#
# HAC 区间和区块置换反驳检验回答的是不同问题。交叉表将两种判断分开呈现，而不会将它们合并为一个通过或失败结果。
#
# **反驳检验列继承了什么。**`refutation_p` 是从每个注册表中读取的，而非在此重新计算，因此其可靠性取决于写入它的运行；数据来源标记会说明这些行的读取时间。
#
# 用原始效应进行比较的区块置换，在计算上容易偏向“passed”。置换处理变量也会使其脱离控制变量，因此安慰剂估计量会除以大得多的残差方差；无论是否存在可检出的效应，安慰剂效应都会更小。`04_dml_crypto_regime` 会打印控制变量未能解释的处理变量方差比例——不到十分之一；将该 notebook 中的比较改为 t 统计量后，置换检验的 p 值从下限移到了零假设分布的中间。相同校正已纳入这些注册表所用的共享运行器 `case_studies/utils/causal.py`，下方各行也已通过校正后的运行器重新拟合。但当前工作树尚未包含这项校正：这里的运行器仍收集各安慰剂的效应并直接比较，因此从当前代码树重新生成注册表，会复现重新拟合前读取的那列结果，而不是下方显示的结果。
#
# 比较 t 统计量可以抵消这种单向偏差，但不能使检验得到校准。在 12 个合成面板中，真实效应固定为零，AR(1) 混杂因素具有很强的持续性且能强烈预测处理变量，每个面板各抽取 40 次安慰剂样本：在常见的 5% 水平下，原始效应比较在 12 个面板中的 11 个上拒绝置换零假设，t 统计量比较则在 5 个上拒绝；此外，12 个观测 t 统计量中有 11 个为负，而真实效应为零。下方的 `Passes` 表示拒绝零假设，因此这些面板会将真实效应恰为零的情况标成 `Passes`。
#
# 另一个标签也不能说明更多。`Fails` 只表示观测统计量无法与置换分布区分；这既可能是样本量不足，也可能是估计无偏。无论哪种情况，该列报告的都是估计值与其自身置换零假设分布之间的距离，而有偏估计同样可能远离该分布。

# %%
HAC_SIG = "HAC clears"
HAC_NOT = "HAC overlaps zero"
TIER_ORDER = ["Passes", "Fails"]
ref_df = primary_df.filter(pl.col("refutation_class").is_not_null()).with_columns(
    hac_class=pl.when(pl.col("p_value_hac") < 0.05).then(pl.lit(HAC_SIG)).otherwise(pl.lit(HAC_NOT))
)
cross_tab = (
    ref_df.group_by(["hac_class", "refutation_class"])
    .agg(
        panels=pl.col("short_name").str.join(", "),
        n=pl.len(),
        ref_p_min=pl.col("refutation_p").min(),
        ref_p_max=pl.col("refutation_p").max(),
    )
    .sort(["hac_class", "refutation_class"])
)
cross_tab

# %%
sig_order = [HAC_SIG, HAC_NOT]
counts = {
    (hac, ref): ref_df.filter(
        (pl.col("hac_class") == hac) & (pl.col("refutation_class") == ref)
    ).height
    for hac in sig_order
    for ref in TIER_ORDER
}
panels = {
    (hac, ref): ref_df.filter((pl.col("hac_class") == hac) & (pl.col("refutation_class") == ref))[
        "short_name"
    ].to_list()
    for hac in sig_order
    for ref in TIER_ORDER
}
matrix = np.array([[counts[(hac, ref)] for ref in TIER_ORDER] for hac in sig_order])

# %%
heatmap = LinearSegmentedColormap.from_list(
    "ml4t_count", [COLORS["silver"], COLORS["amber_light"], COLORS["blue"]]
)
fig, ax = plt.subplots(figsize=(8.5, 4.5))
image = ax.imshow(matrix, cmap=heatmap, aspect="auto", vmin=0)
for row_index, hac in enumerate(sig_order):
    for column_index, refutation in enumerate(TIER_ORDER):
        count = matrix[row_index, column_index]
        names = panels[(hac, refutation)]
        label = f"{count}\n" + "\n".join(names) if names else "0"
        color = COLORS["silver"] if count == matrix.max() and count > 0 else COLORS["blue"]
        ax.text(column_index, row_index, label, ha="center", va="center", color=color)
ax.set_xticks(range(len(TIER_ORDER)), [f"Refutation {value.lower()}" for value in TIER_ORDER])
ax.set_yticks(range(len(sig_order)), sig_order)
add_message_title(ax, "Panels by HAC significance against refutation outcome")
fig.colorbar(image, ax=ax, label="Panels")
show_with_alt(
    fig,
    "Heatmap crossing HAC significance on the vertical axis with the refutation outcome on "
    "the horizontal one. Each cell is shaded by how many panels fall in it and prints that "
    "count above the names of the panels themselves, so a cell holding none reads zero.",
)

# %%
both_clear = panels[(HAC_SIG, "Passes")]
hac_only = panels[(HAC_SIG, "Fails")]
refutation_only = panels[(HAC_NOT, "Passes")]
neither = panels[(HAC_NOT, "Fails")]
display(
    Markdown(
        f"Both tracks clear their threshold for **{len(both_clear)}** panels "
        f"(**{', '.join(both_clear) or 'none'}**). HAC alone clears for "
        f"**{', '.join(hac_only) or 'none'}**; refutation alone clears for "
        f"**{', '.join(refutation_only) or 'none'}**; neither clears for "
        f"**{', '.join(neither) or 'none'}**."
    )
)

# %% [markdown]
# 反驳检验通过表示观测效应在登记的区块置换零假设分布下较为罕见，但这并不能消除无混杂假设。对于 SP500 Options，即使检验通过也不能消除这一假设，因为处理变量和结果变量都取决于隐含波动率曲面。

# %% [markdown]
# <a id="5-multiple-labels-versus-multiple-horizons"></a>
#
# ## 5. 多个标签与多个预测期限
#
# 两个标签可能对应相同的预测期限，因此标签数量不等于预测期限数量。下方映射会将每个已登记标签转换为交易日单位；遇到未知标签时会报错，而不会悄然将其从图表中删除。

# %%
HORIZON_DAYS: dict[str, float] = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_risk_adj_5d": 5.0,
    "fwd_ret_dh_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_dh_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_1m_win": 21.0,
    "ret_to_expiry": 21.0,
}

# %%
horizon_df = all_causal.with_columns(
    horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64)
)
unknown_labels = horizon_df.filter(pl.col("horizon_days").is_null())["label"].unique().to_list()
if unknown_labels:
    raise RuntimeError(f"Unmapped causal labels: {unknown_labels}")

horizon_coverage = (
    horizon_df.group_by(["case_order", "short_name"])
    .agg(n_labels=pl.len(), n_horizons=pl.col("horizon_days").n_unique())
    .sort("case_order")
)
multi_horizon_names = horizon_coverage.filter(pl.col("n_horizons") >= 2)["short_name"].to_list()
same_horizon_multi = horizon_coverage.filter(
    (pl.col("n_labels") >= 2) & (pl.col("n_horizons") == 1)
)["short_name"].to_list()
horizon_coverage

# %%
plot_horizon = horizon_df.filter(pl.col("short_name").is_in(multi_horizon_names))
n_panels = len(multi_horizon_names)
n_columns = 2
n_rows = int(np.ceil(n_panels / n_columns))
if n_panels == 0:
# 加载哪些案例研究由注册表决定，而非固定常量；因此所有已加载案例都登记同一预测期限是可能出现的状态，此时 plt.subplots(0, 2) 会报错。
    print("No loaded case study registers more than one horizon; nothing to plot here.")
else:
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(10, 3.5 * n_rows), squeeze=False)
    for index, short_name in enumerate(multi_horizon_names):
        ax = axes.flat[index]
        panel = plot_horizon.filter(pl.col("short_name") == short_name).sort("horizon_days")
        x = panel["horizon_days"].to_numpy()
        effect = panel["dml_effect"].to_numpy()
        lo = panel["ci_lo"].to_numpy()
        hi = panel["ci_hi"].to_numpy()
        ax.fill_between(x, lo, hi, color=COLORS["amber"], alpha=0.2)
        ax.plot(x, effect, marker="o", color=COLORS["blue"], linewidth=1.5)
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
        ax.set_xscale("log")
        ax.set_title(short_name)
        ax.set_xlabel("Horizon (trading days, log scale)")
        ax.set_ylabel("DML effect (panel units)")
    for index in range(n_panels, n_rows * n_columns):
        axes.flat[index].set_visible(False)
# 不显式设置 y：受约束布局会自行安排总标题；若设为 y=1.01，标题就会压到各子图标题上，渲染结果显示它会穿过“CME Futures”。
    fig.suptitle("DML effect against label horizon, for panels with more than one")
    show_with_alt(
        fig,
        "A grid of small panels, one per case study that registers more than one label "
        "horizon. Each plots the DML effect against the horizon in trading days on a "
        "logarithmic axis, as a line with a marker at every horizon, inside a shaded band "
        "for the confidence interval, with a dashed horizontal line at zero.",
    )

# %%
horizon_df.sort(["case_order", "horizon_days", "label"]).select(
    "short_name",
    "label",
    "horizon_days",
    "dml_effect",
    "t_hac",
    "refutation_p",
)

# %%
display(
    Markdown(
        f"**{n_panels}** panels contain multiple distinct horizons: "
        f"**{', '.join(multi_horizon_names) or 'none'}**. Multiple labels share one "
        f"horizon on **{len(same_horizon_multi)}** panels: "
        f"**{', '.join(same_horizon_multi) or 'none'}**. Keeping those categories separate "
        "prevents a risk-adjusted label from being misread as a longer forecast horizon."
    )
)

# %% [markdown]
# <a id="6-takeaways"></a>
#
# ## 6. 要点
#
# 下方摘要由图表使用的同一批数据框生成，因此注册表更新时，显示的解读也会与数值同步变化。

# %%
takeaway_text = f"""
- **Coverage is explicit.** The notebook loaded one primary row for **{n_expected}** of the
  **{len(CASE_STUDY_IDS)}** case studies and rejected ambiguous labels. Every count below
  divides by the first number. Absent, because no causal row is registered for them yet:
  **{", ".join(SHORT_NAMES[case_study] for case_study in missing_causal) or "none"}**.
- **HAC evidence is selective.** **{n_sig} of {n_expected}** primary effects have
  Driscoll-Kraay intervals that exclude zero: **{", ".join(sig_names) or "none"}**.
- **Orthogonalization is material.** Median absolute confounding bias is
  **{median_abs_bias:.1f}%**; naive and DML signs differ on **{reversal_df.height}** panels.
- **The two uncertainty tracks are complementary.** HAC and refutation both clear their
  threshold on **{len(both_clear)}** panels: **{", ".join(both_clear) or "none"}**.
- **Labels are not horizons.** **{n_panels}** panels have multiple distinct horizons,
  while **{len(same_horizon_multi)}** have multiple labels at one horizon.

These DML estimates diagnose identification assumptions. They do not enter the backtest
stack as predictions. Chapter 16 evaluates trading rules; Chapter 20 may use causal
evidence only after the registry-consumer hold is released.

**Book**: Sections 15.6 and 15.7.
"""
display(Markdown(takeaway_text))

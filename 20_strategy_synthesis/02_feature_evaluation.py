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
# <a id="feature-evaluation-across-case-studies"></a>
#
# # 跨案例研究的特征评估
#
# **Docker 镜像**：`ml4t`
#
# 每个案例研究都会对候选特征集合进行一次受 FDR 控制的筛选（第 7 章 §7.3 设定筛选门槛，§7.4 设定 FDR 控制），
# 将每个特征归类为 PROCEED、REVISE 或 STOP。本笔记本并列读取这九份台账，考察在流程其余部分运行后，
# 特征层面的留存能否预测策略层面的留存。
#
# 重点在于向前关联。§03（信号质量）和 §04（从信号到策略）会基于本笔记本呈现的结果继续分析。
#
# **教材对应内容**：第 20 章第 20.2 节。
#
# **前置要求**：先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。每个案例研究的
# `case_studies/{cs}/evaluation/triage_ledger.parquet` 都必须存在（由各案例研究自己的 `05_evaluation` 笔记本重新生成）。

# %%
"""第 20 章特征评估——跨案例研究筛选台账比较。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

from case_studies.utils.analytics import CASE_STUDY_IDS, SHORT_NAMES, load_triage_ledger
from case_studies.utils.strategy_analysis import rank_one
from utils.paths import REPO_ROOT, get_chapter_dir
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
MAX_CASE_STUDIES = 0  # 0 = 全部可用案例
# 台账中的 `fdr_p` 与 Benjamini-Hochberg 阈值比较。台账存储的是调整后的 p 值，而不是显著性标记，
# 因此阈值在此处设定并只应用一次。
FDR_ALPHA = 0.05

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS

# %% [markdown]
# <a id="1-load-triage-ledgers"></a>
#
# ## 1. 加载筛选台账
#
# 每份案例研究台账的结构相同：每个候选特征一行，包含 IC 矩估计、经过 HAC 调整的 t 统计量、
# Benjamini-Hochberg 调整后的 p 值（`fdr_p`）、各折符号一致性、单调性、覆盖率、
# {PROCEED、REVISE、STOP} 三类决策，以及说明决策原因的 `note`。
#
# 这些台账是生成产物，并非仓库内容。没有台账，本笔记本便无从比较；因此缺少台账时会停止运行，
# 而不是在声称涵盖九个案例研究的标题下生成空表。


# %%
ledgers = {cs: load_triage_ledger(cs) for cs in CS_LIST}
available = [cs for cs, df in ledgers.items() if df is not None]
missing = [cs for cs in CS_LIST if cs not in available]
print(f"Loaded {len(available)}/{len(CS_LIST)} ledgers")
if missing:
    raise FileNotFoundError(
        f"No triage ledger for {missing}. Each is written by that case study's "
        "`05_evaluation` notebook to case_studies/{cs}/evaluation/"
        "triage_ledger.parquet; run those first."
    )

# `fdr_sig` 在此处推导而非读取：台账存储的是调整后的 p 值，若存储布尔值，就会把某个 alpha 固定在产物中。
panel = pl.concat(
    [
        df.select(
            "feature",
            "decision",
            "note",
            "case_study",
            fdr_sig=pl.col("fdr_p") < FDR_ALPHA,
        )
        for df in ledgers.values()
        if df is not None
    ],
    how="vertical_relaxed",
)

# %% [markdown]
# <a id="2-two-routes-to-proceed"></a>
#
# ## 2. 两条通往 PROCEED 的路径
#
# 一个特征可通过两条相互独立的路径之一获得 PROCEED，路径记录在台账的 `note` 中：要么它在上方设定的水平下通过
# Benjamini-Hochberg（`fdr_significant`），要么它的 IC 高于该案例研究自己的效应量下限，且在足够多的折中符号保持一致
# （`stable_and_above_threshold`），即使没有通过 BH。效应量下限按案例研究分别设定，平均 IC 的绝对值介于 0.003 至 0.01，
# 因而第二条路径针对各自市场校准，而非所有市场共用。设置第二条路径，是因为在当前样本量下，对数十个相关候选特征进行 BH 检验
# 是一种较粗略的工具；仅凭效应量和稳定性，某个特征也可能值得继续保留。
#
# 因此，PROCEED 是两条路径的并集，而不是第一条路径的更严格子集。一个案例研究中，获得 PROCEED 的特征可能多于 FDR 显著特征，
# 所以下面将三项计数并列展示，而不是堆叠起来——堆叠会错误地暗示两者存在实际并不存在的包含关系。

# %%
funnel = (
    panel.group_by("case_study")
    .agg(
        n_candidate=pl.len(),
        n_fdr_sig=pl.col("fdr_sig").sum(),
        n_proceed=(pl.col("decision") == "PROCEED").sum(),
        n_proceed_by_fdr=((pl.col("decision") == "PROCEED") & pl.col("fdr_sig")).sum(),
    )
    .with_columns(
        n_proceed_by_stability=pl.col("n_proceed") - pl.col("n_proceed_by_fdr"),
        pct_fdr_sig=(pl.col("n_fdr_sig") / pl.col("n_candidate") * 100).round(1),
        pct_proceed=(pl.col("n_proceed") / pl.col("n_candidate") * 100).round(1),
        cs_short=pl.col("case_study").replace(SHORT_NAMES),
    )
    .sort("pct_proceed", descending=True)
)
funnel.select(
    "cs_short",
    "n_candidate",
    "n_fdr_sig",
    "n_proceed",
    "n_proceed_by_fdr",
    "n_proceed_by_stability",
    "pct_fdr_sig",
    "pct_proceed",
)

# %%
fig, ax = plt.subplots(figsize=(9, 5))
y = np.arange(funnel.height)
height = 0.26
series = [
    ("n_candidate", "candidates", COLORS["silver_muted"]),
    ("n_fdr_sig", f"clears BH-FDR at {FDR_ALPHA:.2f}", COLORS["blue_light"]),
    ("n_proceed", "PROCEED", COLORS["blue"]),
]
for offset, (col, label, color) in zip((-height, 0.0, height), series):
    ax.barh(
        y + offset,
        funnel[col].to_numpy(),
        height=height,
        color=color,
        label=label,
        edgecolor=COLORS["neutral"],
        linewidth=0.4,
    )
ax.set_yticks(y)
ax.set_yticklabels(funnel["cs_short"].to_numpy())
ax.invert_yaxis()
ax.set_xlabel("Number of features")
ax.set_title("Candidate features, FDR-significant, and PROCEED, by case study")
ax.legend(loc="lower right", frameon=False)
show_with_alt(
    fig,
    "Grouped horizontal bars per case study giving the candidate feature count, "
    "the number clearing Benjamini-Hochberg, and the number reaching PROCEED. "
    "The PROCEED bar exceeds the FDR-significant bar in most case studies, "
    "because the stability route to PROCEED does not require BH significance.",
)

# %% [markdown]
# 九个案例研究采用相同的筛选结构，但两列指标的可比程度不同。此处根据每份台账存储的 p 值，统一按一个 `FDR_ALPHA` 重新计算
# BH-FDR 占比，因此各案例处于共同尺度上。PROCEED 占比直接取自各自台账的决策，而这些决策采用了各案例研究自己的效应量下限
# 和符号一致性最低要求，因此彼此并不处于同一尺度。下方摘要由上表计算而来，并非手工录入，所以台账重新生成时摘要不会与其脱节。

# %% tags=["results"]
_f = funnel.sort("pct_fdr_sig", descending=True)
_none = _f.filter(pl.col("n_fdr_sig") == 0)["cs_short"].to_list()
_top = _f.row(0, named=True)
_pr = funnel.sort("pct_proceed", descending=True)
_hi, _lo = _pr.row(0, named=True), _pr.row(-1, named=True)
_stab = funnel["n_proceed_by_stability"].sum()
_total_proceed = funnel["n_proceed"].sum()
display(
    Markdown(
        f"Across {funnel.height} case studies, the share of candidate features "
        f"clearing BH-FDR at {FDR_ALPHA:.2f} runs from "
        f"{_f['pct_fdr_sig'].min():.1f} to {_top['pct_fdr_sig']:.1f} percent "
        f"({_top['cs_short']} highest). "
        + (
            f"{len(_none)} clear it for none of their candidates: {', '.join(_none)}. "
            if _none
            else ""
        )
        + f"PROCEED rates run from {_lo['pct_proceed']:.1f} percent "
        f"({_lo['cs_short']}, {_lo['n_proceed']} of {_lo['n_candidate']}) to "
        f"{_hi['pct_proceed']:.1f} percent ({_hi['cs_short']}, "
        f"{_hi['n_proceed']} of {_hi['n_candidate']}). "
        f"Of {_total_proceed} PROCEED decisions in total, {_stab} "
        "were reached on effect size and fold stability without clearing BH, "
        "which is why the PROCEED bars are not contained inside the FDR bars."
    )
)

# %% [markdown]
# 一个案例研究即使没有任何留存特征，仍可能训练出可用模型。单变量 IC 检验的是单个特征能否独立预测；模型则基于所有特征联合拟合，
# 可以利用任何单列都不具备的信息组合。两种度量本来就在回答不同问题，因此这里的零值本身不足以证明市场不可预测。

# %% [markdown]
# <a id="3-forward-link-feature-survival-vs-strategy-survival"></a>
#
# ## 3. 前向关联：特征留存与策略留存
#
# 将各案例研究的 PROCEED 比例与 §01 中所选配置的验证集 Sharpe 和留出集 Sharpe 配对。筛选台账位于所有模型和回测之前，
# 因此这是目前最直接的检验，用于判断更多留存特征能否带来更强的策略。
#
# 这项检验的证据较弱。只有已登记回测的案例研究才有 Sharpe 数值，而且 §01 报告称，多个注册表仍在重建过程中，目前为空。
# 因此，下方配对仅基于少数几个数据点，数量太少，无法据此声称两者存在任何方向的关系。之所以展示，是因为在这样小的样本下
# 看不到关系本身也值得观察，并不表示这个问题已经有了定论。

# %%
mq = pl.read_parquet(OUTPUT_DIR / "measurement_quality.parquet")
forward = (
    funnel.select(["case_study", "cs_short", "pct_proceed"])
    .join(
        mq.select(
            pl.col("cs_id").alias("case_study"),
            "rank1_val_sharpe",
            "holdout_sharpe",
        ),
        on="case_study",
        how="left",
    )
    .sort("pct_proceed", descending=True)
)
forward

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, ycol, ylabel in zip(
    axes,
    ["rank1_val_sharpe", "holdout_sharpe"],
    ["Carrier validation Sharpe", "Carrier holdout Sharpe"],
):
    pts = forward.filter(pl.col(ycol).is_not_null()).to_pandas()
    ax.scatter(
        pts["pct_proceed"],
        pts[ycol],
        color=COLORS["blue"],
        s=40,
        edgecolor=COLORS["neutral"],
        linewidth=0.5,
    )
    for _, row in pts.iterrows():
        ax.annotate(
            row["cs_short"],
            (row["pct_proceed"], row[ycol]),
            fontsize=8,
            xytext=(4, 3),
            textcoords="offset points",
        )
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.7)
    ax.set_xlabel("% candidate features in PROCEED")
    ax.set_ylabel(ylabel)
fig.suptitle("Feature survival against strategy Sharpe, by case study")
show_with_alt(
    fig,
    "Two scatter panels plotting each case study's percentage of PROCEED "
    "features against its validation Sharpe on the left and its holdout Sharpe "
    "on the right, points labelled by case study. Only case studies with "
    "registered backtests appear, and they are too few to show a trend.",
)

# %% tags=["results"]
_paired = forward.filter(pl.col("holdout_sharpe").is_not_null())
_absent = forward.filter(pl.col("holdout_sharpe").is_null())["cs_short"].to_list()
# 使用 rank_one，而非仅按一个键排序：下方句子会点名此处选中的案例研究，
# 因此若留出集 Sharpe 并列，仅排序一个键就会让连接结果中恰好先出现的行被发布。
_best = (
    rank_one(_paired, by="holdout_sharpe", name="cs_short").row(0, named=True)
    if _paired.height
    else None
)
display(
    Markdown(
        f"{_paired.height} of {forward.height} case studies carry a holdout "
        "Sharpe; the rest have no registered backtests"
        + (f" ({', '.join(_absent)})" if _absent else "")
        + ". "
        + (
            f"Among those that do, the highest holdout Sharpe is "
            f"{_best['holdout_sharpe']:+.2f} ({_best['cs_short']}, "
            f"{_best['pct_proceed']:.1f} percent PROCEED). "
            if _best
            else ""
        )
        + "With this many points, no ordering of PROCEED rate against holdout "
        "Sharpe is distinguishable from chance, and none is claimed here."
    )
)

# %% [markdown]
# 留存特征的数量无法说明这些特征相对于所交易市场摩擦的大小，也无法说明它们如何转化为仓位。§03 和 §04 衡量的正是这两个问题，
# 各案例研究之间的差异也会在这些方面真正显现。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# - 九个案例研究采用相同的筛选结构，但参数并不完全相同。这里将 BH-FDR 列统一按一个 alpha 重新设定阈值，因此可以跨市场比较；
#   PROCEED 列采用各案例研究自己的效应量下限，其范围相差 3 倍。因此，PROCEED 比例的差异同时包含市场差异和下限差异，
#   不能单独归因于其中一项。
# - PROCEED 是两条路径的并集：BH 显著性，以及效应量加逐折稳定性。若把它理解成比 BH 显著性更严格的筛选，
#   就会颠倒两者关系，并夸大筛选的严格程度。
# - 单变量 IC 和联合预测回答的是不同问题。即使一个案例研究没有任何单个特征通过 BH，仍可能训练出可用模型；
#   这是两种检验的性质，并非关于市场的证据。
# - 此处无法确定特征留存能否预测策略留存。目前有留出回测的案例研究太少，无法区分这种关系；本笔记本明确指出这一点，
#   而不是从五个数据点中读出趋势。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 各案例研究通过自己的 `05_evaluation` 笔记本重新生成台账，且这些台账不纳入本仓库版本控制。重新运行后，这里的数值会变化；
#   本笔记本没有固定到某一代台账。
# - BH-FDR 将候选特征集合视为一组检验，但候选项之间高度相关——收益窗口重叠、波动率指标彼此相关——所以独立检验的有效数量
#   小于行数，调整结果也较保守。这也是设置 PROCEED 稳定性路径的原因之一。
# - 前向关联对每个案例研究只比较一个所选配置，而不是配置分布，因此会受到 §01 在 `measurement_quality.parquet` 中说明的
#   选择不确定性影响。

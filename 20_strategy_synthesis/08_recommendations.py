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
# <a id="strategy-recommendations"></a>
#
# # 策略建议
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本作出最终判断：哪些案例研究通过了从信号检测到留出集验证的完整流程，哪些未通过——原因是什么？
#
# 此处每项门槛结果和指标都由 NB01–NB05 生成的数据推导；唯一硬编码的内容是 HTM 成本阶梯图（它复现了
# htm_cost_sensitivity.parquet）和 S&P 500 期权的成本处理。
#
# **学习目标**：
# - 追踪九个案例研究通过各流程门槛时的阶段留存漏斗
# - 将失败归类为信号、实现和证据质量问题
# - 识别能够预测流程存续情况的结构性特征
#
# **教材对应内容**：第 20 章第 20.9 节（首轮研究之后的下一步）；其中图 20.18 即为本节的留存漏斗
#
# **前置要求**：运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。本笔记本读取的留出集行来自各案例研究自己的留出集笔记本，而非本章。

# %%
"""第 20 章 NB06——根据流程数据得出最终建议。"""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import FancyBboxPatch, Patch

from utils.paths import get_chapter_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %%
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}
NASDAQ_ID = "nasdaq100_microstructure"

# %% [markdown]
# <a id="1-load-pipeline-data"></a>
#
# ## 1. 加载流程数据
#
# 所有数据都来自 NB01（综合汇总）；下方读取的 `holdout_results.parquet` 也由它写入。
# 除数据本身所示之外，我们不作其他假设。

# %%
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

# 基于注册表的留出集结果（比综合汇总 JSON 更新）
holdout_df = pl.read_parquet(OUTPUT_DIR / "holdout_results.parquet")
holdout_map = {row["cs_id"]: row for row in holdout_df.iter_rows(named=True)}

print(f"Loaded synthesis for {len(synthesis)} case studies")
print(f"Holdout results for {holdout_df.height} case studies")

missing_holdout = sorted(set(synthesis) - set(holdout_map))
if missing_holdout:
    print(
        "\nNo holdout row for: "
        + ", ".join(DISPLAY_NAMES.get(cs, cs) for cs in missing_holdout)
        + "\nEach is classified below as lacking holdout evidence rather than as having failed "
        "a gate. The two are different conclusions and the table keeps them apart."
    )

# %% [markdown]
# <a id="2-stage-attrition-funnel"></a>
#
# ## 2. 阶段留存漏斗
#
# 这是本分析的核心。从 9 个案例研究开始，追踪每个案例通过各流程门槛后的留存情况，并在每个阶段点明哪些案例退出及其原因。
#
# 这些门槛是累积的：案例研究必须通过此前的所有门槛，才计入下一阶段。NB01 的漏斗（见 `01_aggregate_synthesis` 中的“阶段留存漏斗”）
# 报告的是相同门槛的*独立*阶段计数——适合查看哪个门槛筛除最多案例，但不能说明哪些案例最终一路存续。因此，NB01 的独立阶段计数可能高于此处的累积计数。

# %%
# 根据流程证据构建留存数据
stages = []

# 门槛 0：所有案例研究均从此开始
all_cs = list(synthesis.keys())
stages.append(("Start", set(all_cs)))

# 门槛 1：IC 为正（最佳模型家族的 IC > 0）
positive_ic = set()
for cs, data in synthesis.items():
    models = data["pipeline_summary"]["models"]
    best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
    if best_ic > 0:
        positive_ic.add(cs)
stages.append(("Positive IC", positive_ic))

# %% [markdown]
# **门槛 2——验证集 Sharpe 为正。** 此门槛读取所选配置的验证集 ML Sharpe，而非风险阶段的基线 Sharpe。对于风险阶段不适用的案例，
# 后者为 null——包括持有到期的 sp500_options、向量化的 us_firm_characteristics 路径，以及尚未进行集成成本和风险评估的 nasdaq——
# 因此若读取它们，就会在一个并不适用的阶段将这些案例筛除。

# %%
positive_val_sharpe = set()
for cs in positive_ic:
    bt = synthesis[cs]["pipeline_summary"].get("backtest", {})
    val_sr = bt.get("ml_sharpe")
    # 验证集门槛适用于所有案例研究；仅当所选配置的 Sharpe 确实非正时才剔除
    # （FX Pairs 的验证集 Sharpe 为 −0.004）。
    if val_sr is None or val_sr > 0:
        positive_val_sharpe.add(cs)
stages.append(("Val Sharpe > 0", positive_val_sharpe))

# %% [markdown]
# **门槛 3——交易成本。** 在案例研究的实际成本水平下，净 Sharpe 必须仍为正。成本阶段不适用的案例会直接通过，而不会被筛除：
# sp500_options 使用 §18.8 中期权专用的买卖价差核算，而非基点成本扫描。只有在适用阶段出现确实为负的结果时，门槛才会剔除该案例。

# %%
cost_surviving = set()
for cs in positive_val_sharpe:
    costs = synthesis[cs]["pipeline_summary"]["costs"]
    if costs.get("not_applicable_reason"):
        cost_surviving.add(cs)
        continue
    net_sr = costs.get("net_sharpe_at_actual")
    if costs.get("survives_costs") and net_sr is not None and net_sr > 0:
        cost_surviving.add(cs)
stages.append(("Cost Survival", cost_surviving))

# 门槛 4：留出集门槛（留出集 Sharpe > 0）
holdout_passing = set()
for cs in cost_surviving:
    ho = holdout_map.get(cs, {})
    ho_sharpe = ho.get("holdout_sharpe")
    if ho_sharpe is not None and ho_sharpe > 0:
        holdout_passing.add(cs)
stages.append(("Holdout SR > 0", holdout_passing))

# %% [markdown]
# **门槛 5——风险覆盖后仍有优势，且不确定性证据支持面向部署的分类。** 与成本门槛一样，风险阶段不适用的案例会直接通过，而不会被筛除：
# sp500_options 因持有到期的到期结构而不适用；us_firm_characteristics 则因其向量化路径已移除组合级风险覆盖而不适用。

# %%
all_gates_pass = set()
for cs in holdout_passing:
    if cs == NASDAQ_ID:
        # 固定配置的点估计为正，但经过修正的验证集和留出集区间都跨过零。广泛成本和风险网格也推迟到 v3.1，
        # 因此它无法通过证据门槛。
        continue
    risk = synthesis[cs]["pipeline_summary"].get("risk", {})
    if risk.get("not_applicable_reason"):
        all_gates_pass.add(cs)
        continue
    managed_sr = risk.get("managed_sharpe")
    if managed_sr is not None and managed_sr > 0:
        all_gates_pass.add(cs)
stages.append(("Evidence ready", all_gates_pass))

# 打印留存漏斗
print("=== Stage Attrition Funnel ===\n")
for i, (name, passing) in enumerate(stages):
    dropped = stages[i - 1][1] - passing if i > 0 else set()
    dropped_names = [DISPLAY_NAMES.get(c, c) for c in sorted(dropped)]
    n = len(passing)
    bar = "█" * n + "░" * (9 - n)
    drop_str = f"  dropped: {', '.join(dropped_names)}" if dropped_names else ""
    print(f"  {name:20s} {bar} {n}/9{drop_str}")

# %% [markdown]
# <a id="stage-attrition-waterfall"></a>
#
# ### 阶段留存瀑布图
#
# 这是第 20 章最重要的一张图。它展示流程的累积存续率，并列出每个退出的案例。

# %%
stage_names = [s[0] for s in stages]
stage_counts = [len(s[1]) for s in stages]

fig, ax = plt.subplots(figsize=(12, 6))

# 瀑布图柱条
colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(stage_names)))
bars = ax.bar(
    range(len(stage_names)), stage_counts, color=colors, edgecolor="white", linewidth=1.5, width=0.7
)

# 标注数量和退出案例
for i, (bar, count) in enumerate(zip(bars, stage_counts, strict=False)):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        str(count),
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=14,
    )

    if i > 0:
        dropped = stages[i - 1][1] - stages[i][1]
        if dropped:
            dropped_names = [DISPLAY_NAMES.get(c, c) for c in sorted(dropped)]
            delta = stage_counts[i - 1] - count
            # 显示退出案例标注
            ax.annotate(
                f"−{delta}: {', '.join(dropped_names)}",
                xy=(i - 0.5, (stage_counts[i - 1] + count) / 2),
                fontsize=7.5,
                color=COLORS["negative"],
                ha="center",
                va="center",
                style="italic",
            )

ax.set_xticks(range(len(stage_names)))
ax.set_xticklabels(stage_names, rotation=30, ha="right", fontsize=10)
ax.set_ylabel("Case Studies Remaining")
ax.set_ylim(0, 10.5)
ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.5)
add_message_title(
    ax,
    "Case studies remaining after each of the five gates",
    subtitle="Each bar is annotated with the count; the drop between bars names who left",
)
show_with_alt(
    fig,
    "A bar per pipeline gate, left to right in pipeline order, each labelled with the number "
    "of case studies still passing at that point. The bars step down from left to right and "
    "never recover, and the gap between consecutive bars carries an italic note naming the "
    "case studies dropped there.",
)

# %% [markdown]
# 瀑布图统计九个案例研究通过每个累积门槛后的留存数量，并列出各阶段退出的案例。五个门槛按流程顺序对同一策略提出不同问题：
# 预测的信息系数是否为正、所选配置的验证集 Sharpe 是否为正、策略能否经受其成本机制、留出集 Sharpe 是否为正，以及该留出集背后的证据是否足以支持行动。

# %% [markdown]
# <a id="3-exclusion-taxonomy"></a>
#
# ## 3. 排除原因分类
#
# 每个未能通过流程的案例研究至少对应一种排除原因。我们将其归入三个上层类别，并且**根据数据**分类，而非使用硬编码标签。


# %%
def classify_exclusions():
    """将各案例研究的流程失败归类为排除原因。"""
    # 根据数据分配排除原因
    exclusions: dict[str, list[dict]] = defaultdict(list)

    for cs, data in synthesis.items():
        display = DISPLAY_NAMES.get(cs, cs)
        models = data["pipeline_summary"]["models"]
        costs = data["pipeline_summary"]["costs"]
        risk = data["pipeline_summary"].get("risk", {})
        ho = holdout_map.get(cs, {})

        best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
        ho_sharpe = ho.get("holdout_sharpe")
        ho_ic = ho.get("holdout_ic")
        net_sr = costs.get("net_sharpe_at_actual")
        survives = costs.get("survives_costs", False)
        managed_sr = risk.get("managed_sharpe")
        worst_dd = risk.get("worst_drawdown_pct", 0)

        # 信号无效
        if best_ic <= 0:
            exclusions["No detectable signal"].append(
                {"cs": display, "detail": f"Best IC = {best_ic:.4f}"}
            )
        elif net_sr is not None and net_sr <= 0 and survives is False:
            exclusions["Insufficient edge after costs"].append(
                {"cs": display, "detail": f"IC = {best_ic:.4f} but net SR = {net_sr:.2f}"}
            )
        elif (
            best_ic > 0
            and net_sr is not None
            and net_sr > 0
            and ho_sharpe is not None
            and ho_sharpe <= 0
        ):
            # 有信号且验证集 Sharpe 为正，但留出集表现崩塌
            pass  # 将在下方由 holdout_collapse 捕获

        # 留出集表现崩塌
        if ho_sharpe is not None and ho_sharpe <= 0 and cs in positive_val_sharpe:
            exclusions["Holdout collapse"].append(
                {"cs": display, "detail": f"Val SR → Holdout SR = {ho_sharpe:.2f}"}
            )
        elif ho_sharpe is None and cs in positive_val_sharpe:
            exclusions["Holdout not available"].append(
                {"cs": display, "detail": "Degenerate or missing holdout predictions"}
            )

        # 实现不可行
        if cs == "sp500_options":
            exclusions["Net-negative under realistic costs"].append(
                {
                    "cs": display,
                    "detail": "HTM cost cascade max Sharpe = -0.28 at 20% half-spread fraction; net Sharpe negative across the full cascade (-0.47 at 50%, -0.72 at 100%)",
                }
            )

        if abs(worst_dd) > 50:
            exclusions["Unacceptable drawdown"].append(
                {"cs": display, "detail": f"Max DD = {worst_dd:.0f}%"}
            )

        # 留出集区间跨过零，说明该窗口无法区分此策略与毫无优势的策略；这不等同于未通过某个门槛。此处直接读取结果行，
        # 因此会列出实际符合条件的案例，而不是预先固定名单。
        if not ho:
            exclusions["No holdout evidence"].append(
                {"cs": display, "detail": "No holdout row in the registry"}
            )
        elif (
            ho.get("holdout_sharpe_ci_lo") is not None
            and ho.get("holdout_sharpe_ci_hi") is not None
            and ho["holdout_sharpe_ci_lo"] < 0 < ho["holdout_sharpe_ci_hi"]
        ):
            exclusions["Statistically unresolved"].append(
                {
                    "cs": display,
                    "detail": (
                        f"Holdout Sharpe {ho['holdout_sharpe']:+.3f}, interval "
                        f"[{ho['holdout_sharpe_ci_lo']:+.3f}, "
                        f"{ho['holdout_sharpe_ci_hi']:+.3f}] spans zero"
                    ),
                }
            )
    return exclusions


# %%
exclusions = classify_exclusions()

# 归入上层类别
BUCKETS = {
    "Signal Invalidity": [
        "No detectable signal",
        "Insufficient edge after costs",
        "Positive IC but no stable Sharpe",
        "Cadence-horizon mismatch",
    ],
    "Implementation Infeasibility": [
        "Net-negative under realistic costs",
        "Unacceptable drawdown",
    ],
    "Evidence-Quality Failure": [
        "Holdout collapse",
        "Holdout not available",
        "Unreproducible model",
        "Statistically unresolved",
    ],
}

print("=== Exclusion Taxonomy ===\n")
for bucket, types in BUCKETS.items():
    active_types = [(t, exclusions[t]) for t in types if exclusions[t]]
    if not active_types:
        continue
    print(f"  {bucket}")
    for excl_type, cases in active_types:
        print(f"    • {excl_type}")
        for case in cases:
            print(f"      – {case['cs']}: {case['detail']}")
    print()

# %% [markdown]
# 三类划分让这套分类更容易记忆和应用：
#
# - **信号无效**表示预测问题本身不成立——再好的实现也无济于事。
# - **实现不可行**表示信号存在，但成本、回撤等实际约束阻止了部署。
# - **证据质量问题**表示结果不可信——要么留出集否定了信号，要么评估基础设施存在缺口。
#
# 这套分类用于诊断案例研究*为何*失败，而非给它打分。不同失效模式对应第二轮研究中的不同应对方式。

# %% [markdown]
# <a id="4-pipeline-evidence-summary"></a>
#
# ## 4. 流程证据汇总
#
# 对每个案例研究，我们报告流程各门槛产生的事实证据——验证集 IC 为正、通过成本扫描、留出集 Sharpe 为正、风险管理后的 Sharpe 为正，
# 以及留出集衰减低于 50%。这些是观察结果，而非部署类别标签；希望以不同方式权衡证据的读者，可以在此查看所有数值。


# %%
def build_evidence_profile():
    """汇总各案例研究在流程门槛中的事实证据。

    报告五项门槛布尔值（IC 为正、通过成本、留出集 Sharpe 为正、风险管理后 Sharpe 为正、留出集衰减 < 50%）及其底层数值。
    不指定任何类别化的“结果”标签，只将证据作为观察结果报告。
    """
    rows = []
    for cs, data in synthesis.items():
        display = DISPLAY_NAMES.get(cs, cs)
        models = data["pipeline_summary"]["models"]
        costs = data["pipeline_summary"]["costs"]
        risk = data["pipeline_summary"].get("risk", {})
        ho = holdout_map.get(cs, {})

        best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
        ho_sharpe = ho.get("holdout_sharpe")
        net_sr = costs.get("net_sharpe_at_actual")
        managed_sr = risk.get("managed_sharpe")

        positive_ic = best_ic > 0
        cost_na = bool(costs.get("not_applicable_reason"))
        risk_na = bool(risk.get("not_applicable_reason"))
        survives_costs = bool(costs.get("survives_costs", False))
        positive_holdout = ho_sharpe is not None and ho_sharpe > 0
        positive_managed = managed_sr is not None and managed_sr > 0

        backtest = data["pipeline_summary"].get("backtest", {})
        val_sharpe = backtest.get("ml_sharpe") or 0
        if val_sharpe > 0 and ho_sharpe is not None:
            holdout_decay = (val_sharpe - ho_sharpe) / val_sharpe
        else:
            holdout_decay = None
        modest_decay = holdout_decay is not None and holdout_decay < 0.50
        evidence_resolved = cs != NASDAQ_ID

        # 门槛统计分别记录通过数与适用数。不适用的阶段不计入分子或分母，也不算作失败，因此不会惩罚某案例研究的规范策略从未运行的阶段。
        gate_flags = [
            (True, positive_ic),
            (not cost_na, survives_costs),
            (True, positive_holdout),
            (not risk_na, positive_managed),
            (True, modest_decay),
            (True, evidence_resolved),
        ]
        gates_passed = sum(1 for appl, passed in gate_flags if appl and passed)
        gates_applicable = sum(1 for appl, _ in gate_flags if appl)

        cs_exclusions = []
        for excl_type, cases in exclusions.items():
            for case in cases:
                if case["cs"] == display:
                    cs_exclusions.append(excl_type)

        rows.append(
            {
                "case_study": display,
                "gates_passed": gates_passed,
                "gates_applicable": gates_applicable,
                "positive_ic": positive_ic,
                "survives_costs": survives_costs,
                "positive_holdout": positive_holdout,
                "positive_managed": positive_managed,
                "modest_decay": modest_decay,
                "evidence_resolved": evidence_resolved,
                "best_ic": round(best_ic, 4),
                "holdout_sharpe": round(ho_sharpe, 2) if ho_sharpe is not None else None,
                "net_sharpe": round(net_sr, 2) if net_sr is not None else None,
                "managed_sharpe": round(managed_sr, 2) if managed_sr is not None else None,
                "holdout_decay": round(holdout_decay, 2) if holdout_decay is not None else None,
                "exclusions": "; ".join(cs_exclusions) if cs_exclusions else "—",
                "top_family": ho.get("family", "—") if ho else "—",
            }
        )
    return pl.DataFrame(rows).sort(["gates_passed", "best_ic"], descending=[True, True])


# %%
evidence_df = build_evidence_profile()


def _fmt(v, spec=".2f"):
    return format(v, spec) if v is not None else "n/a"


print("=== Pipeline Evidence Summary ===\n")
print(
    f"{'Case Study':22s} {'Gates':>6s}  {'Best IC':>8s}  {'HO SR':>7s}  {'Net SR':>7s}  {'Mgd SR':>7s}  {'Decay':>6s}  Exclusions"
)
print("─" * 110)
for row in evidence_df.iter_rows(named=True):
    gates = f"{row['gates_passed']}/{row['gates_applicable']}"
    ic = f"{row['best_ic']:+.4f}"
    decay = f"{row['holdout_decay']:.0%}" if row["holdout_decay"] is not None else "n/a"
    print(
        f"{row['case_study']:22s} {gates:>6s}  {ic:>8s}  "
        f"{_fmt(row['holdout_sharpe']):>7s}  {_fmt(row['net_sharpe']):>7s}  "
        f"{_fmt(row['managed_sharpe']):>7s}  {decay:>6s}  {row['exclusions']}"
    )

# 以表格形式显示
evidence_df.select(
    "case_study",
    "gates_passed",
    "top_family",
    "best_ic",
    "holdout_sharpe",
    "net_sharpe",
    "managed_sharpe",
    "holdout_decay",
    "exclusions",
)

# %% [markdown]
# <a id="5-structural-features-and-gate-passage"></a>
#
# ## 5. 结构性特征与门槛通过情况
#
# 留存漏斗显示案例研究在哪个门槛被筛除。本节考察：哪些结构性特征与通过所有流程门槛相关？

# %%
# 为每个案例研究构建结构性特征
structural_rows = []
for cs, data in synthesis.items():
    meta = data["meta"]
    models = data["pipeline_summary"]["models"]
    costs = data["pipeline_summary"]["costs"]
    ho = holdout_map.get(cs, {})

    best_ic = max((m.get("ic_mean") or 0) for m in models.values()) if models else 0
    ho_sharpe = ho.get("holdout_sharpe")

    passes_all_gates = (
        ho_sharpe is not None
        and ho_sharpe > 0
        and costs.get("survives_costs", False)
        and cs != "sp500_options"  # 已知证据问题：价差超过信号优势
        and cs != NASDAQ_ID  # 固定配置的区间跨过零；宽范围网格推迟
    )

    structural_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "asset_class": meta.get("asset_class", "unknown"),
            "frequency": meta.get("frequency", "unknown"),
            "universe_size": meta.get("universe_size", 0),
            "best_val_ic": best_ic,
            "holdout_sharpe": ho_sharpe,
            "passes_all_gates": passes_all_gates,
            "top_family": ho.get("family", "unknown") if ho else "unknown",
            "cost_bps": costs.get("actual_bps", 0),
        }
    )

struct_df = pl.DataFrame(structural_rows)

# %%
# 分析：哪些结构性特征与通过门槛相关？
full_pass = struct_df.filter(pl.col("passes_all_gates"))
gate_miss = struct_df.filter(~pl.col("passes_all_gates"))

print("=== Structural Analysis: Full-Gate Pass vs Gate Miss ===\n")
print(f"All gates pass ({full_pass.height}): {', '.join(full_pass['case_study'].to_list())}")
print(f"At least one miss ({gate_miss.height}): {', '.join(gate_miss['case_study'].to_list())}")

if full_pass.height > 0 and gate_miss.height > 0:
    pass_ic = full_pass["best_val_ic"].mean()
    miss_ic = gate_miss["best_val_ic"].mean()
    print(f"\nMean validation IC — full pass: {pass_ic:.4f}, gate miss: {miss_ic:.4f}")

    # 频率分布
    print("\nFrequency distribution:")
    for freq in struct_df["frequency"].unique().sort().to_list():
        n_pass = full_pass.filter(pl.col("frequency") == freq).height
        n_miss = gate_miss.filter(pl.col("frequency") == freq).height
        print(f"  {freq:12s}: {n_pass} full-pass, {n_miss} gate-miss")

    # 领先模型家族分布
    print("\nRank-1 model family:")
    for fam in struct_df["top_family"].unique().sort().to_list():
        n_pass = full_pass.filter(pl.col("top_family") == fam).height
        n_miss = gate_miss.filter(pl.col("top_family") == fam).height
        total = n_pass + n_miss
        if total > 0:
            print(f"  {fam:18s}: {n_pass}/{total} full-pass ({100 * n_pass / total:.0f}%)")

# %% [markdown]
# 该比较将九个案例研究分成通过所有门槛和至少错过一个门槛两组，并从三个方面报告这种划分：两组各自的验证集 IC 均值，
# 以及按调仓频率和所选模型家族拆分的通过数与未通过数。分组只有两类，因此案例所属组只能说明它在哪处未通过，不能说明它走到了哪一步；
# 案例退出的具体门槛见上方瀑布图。这三个视角考察的是：通过所有门槛是否与信号强度、市场结构特征或模型选择相关。
#
# 若某案例研究的留出集置信区间跨过零，上方排除表会在点估计旁打印该区间。如此宽的区间说明留出窗口无法区分该策略与毫无优势的策略；
# 这与已经证明该策略表现不佳是两回事。

# %% [markdown]
# <a id="6-evidence-snapshot"></a>
#
# ## 6. 证据快照
#
# 汇总各案例研究在流程末端的数值，按通过门槛数降序排列，再按最佳 IC 排序。

# %%
print("=== Evidence Snapshot ===\n")
print(
    f"{'Case Study':25s} {'Gates':>6s} {'Top Family':12s} {'Managed SR':>10s} {'Net SR':>10s} {'HO SR':>10s}  Primary Exclusion"
)
print("─" * 110)

for row in evidence_df.iter_rows(named=True):
    ho_str = f"{row['holdout_sharpe']:.2f}" if row["holdout_sharpe"] is not None else "n/a"
    net_str = f"{row['net_sharpe']:.2f}" if row["net_sharpe"] is not None else "n/a"
    managed_str = f"{row['managed_sharpe']:.2f}" if row["managed_sharpe"] is not None else "n/a"
    gates = f"{row['gates_passed']}/{row['gates_applicable']}"
    excl = row["exclusions"][:40] if row["exclusions"] != "—" else "—"
    print(
        f"{row['case_study']:25s} {gates:>6s} {row['top_family']:12s} {managed_str:>10s} {net_str:>10s} {ho_str:>10s}  {excl}"
    )

# %% [markdown]
# <a id="7-ensembles-a-chapter-end-note"></a>
#
# ## 7. 集成方法：章末说明
#
# 一个自然的后续问题是：对每个案例研究，将排名前三的配置等权混合，是否能以略微降低峰值 Sharpe 为代价，提高跨折稳定性？
# 该实验在本笔记本之外进行（使用逐折收益序列，而非本轮多数案例的注册表为所选配置保存的逐折 Sharpe 汇总）。研究结果记录在本章正文中。
#
# 该结果尚未登记，因为本轮并未将集成方法与单模型所选配置进行评分比较。它列在本节末尾的“下一轮”清单中。
#
# 本次发布中，NASDAQ-100 是有限范围内的例外：其集成方法在留出集评分前就已固定，用于应对验证不确定区间重叠带来的风险分散需求。
# 修正后的线性模型留出结果只能作为比较对象，不能用于重新选择所选配置，也不能将集成方法描述为事后补救。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **漏斗本身就是结论**：流程从 9 个案例研究开始，逐步缩小通过各门槛的案例集合。每道门槛筛除案例的原因都不同。
#
# 2. **信号是必要条件，但并非充分条件**：信息系数为正，说明预测问题具有一定结构。后续门槛会分别独立检验，这种结构能否经受成本、
#    留出窗口和证据质量检查。
#
# 3. **成本会拉平优势差异**：策略必须通过的成本门槛由其交易的工具决定，而非信号强度。该门槛检验的是优势与成本之比，而不只是 IC。
#
# 4. **失效模式各不相同**：排除原因分类识别出三种结构性失效：信号无效、实现不可行和证据质量问题。每一种都需要不同的第二轮应对方式。
#
# 5. **证据质量不等同于标题中的 Sharpe**：风险管理后的 Sharpe 要结合其成本环境和后续留出集结果一并解读。上方证据快照为每个案例研究列出这三项，
#    因此 Sharpe 若伴随无法承受的成本阶梯或留出集反转，会以组合信息而非单个数字的形式呈现。
#
# 6. **流程比任何单一模型更重要**：从数据到留出集的完整过程，决定了案例研究能产生什么证据。因此，上方分别报告预测排名（第 11–15 章）
#    和通过门槛数（第 16–20 章）。
#
# <a id="what-comes-next"></a>
#
# ## 后续工作
#
# 这九个案例研究使用了公开的低频市场数据和基础模型配置。上方漏斗报告了流程在各道门槛上的结果。本章的主张在于方法论：
# 实务人员应运行这样的流程，判断候选策略是否有效；本章并未提供一组可直接部署的策略。
#
# 下一轮可在同一工作流中继续处理：
#
# - **标签细化**：期限选择、缩尾处理，以及分类相对于回归的设定方式，都是 `model_analysis` 笔记本按案例比较的标签维度。
#   下一轮可以沿这些维度系统搜索标签。
# - **特征工程**：各案例研究共用通用金融特征。领域专属特征（NQ100 的订单流、CME 的套利收益动态、加密货币的资金费率结构）
#   是下一步可加入并用相同筛选与留出协议检验的内容。
# - **模型调优**：本轮有意采用较小的超参数网格。下一轮可对通过留出集门槛的模型家族投入更大的搜索预算，进行有针对性的调优。
# - **集成构建**：`model_analysis` 笔记本报告各案例研究中模型家族之间的预测相关性；简单平均集成可用于在保持平均 IC 不变时降低方差。
# - **策略设计**：本轮只测试了基础多空策略和少量配置方法。行业约束、市场状态条件化、动态仓位规模和多期限混合，
#   都是同一流程可以评估的其他方向。
#
# 这套工作流的价值在于其可复现、可审计，并能应用于新数据、新市场和新假设，而不在于任何一行所选配置的具体数值。

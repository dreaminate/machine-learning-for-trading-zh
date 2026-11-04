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
# <a id="cross-case-study-feature-evaluation-summary"></a>
#
# # 跨案例特征评估摘要
#
# **第 8 章：特征工程**
# **对应正文**：第 8.6 节 - 组合特征并控制搜索
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 是跨案例研究的特征清单与展示层：它汇总全部 9 类资产中各案例工程化生成的特征，
# 以及注册表中每个案例最强的 IC。它展示：
# - **特征数量与家族**：每个案例的特征空间有多大
# - **各案例的最佳 IC**（来自模型注册表）：按资产类别比较最强特征家族的预测力
# - **跨资产模式**：哪些特征家族可以泛化，哪些具有资产特异性
#
# HAC 调整后的显著性和 BH-FDR 筛选后保留的特征数量，由各案例上游的 `13_model_analysis.py` 计算；
# 本 notebook 只读取并展示这些结果，不会重新计算。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 比较不同资产类别的特征预测力
# 2. 查看各案例注册表中的最佳 IC 与特征空间规模
# 3. 识别可泛化特征家族与资产特有家族
# 4. 理解资产池规模（breadth）与 IC 幅度的关系
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 各案例的特征 notebook 必须已生成 `data/features/financial.parquet`
# - 如果案例的 `features/` 目录存在但还没有面板，则显示为 "awaiting"。
#   如果当前工作副本根本没有连接到该案例，就无法判断它与空目录的区别；此时会停止，
#   而不会只根据当前可见的案例报告统计范围。

# %%
"""跨案例特征评估摘要。"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots

from utils.paths import display_path, get_case_study_dir
from utils.style import (  # 导入 utils.style 会注册 ml4t Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 规模参数；Papermill 在测试时覆盖，读者看到生产值
START_DATE = None  # 使用完整数据集

# %% [markdown]
# <a id="load-feature-data"></a>
#
# ## 加载特征数据
#
# 扫描所有案例的 `data/features/` 目录，查找特征工程 notebook 生成的
# `financial.parquet`。通过检查 schema 统计特征，并进行跨案例比较。

# %%
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto Perps",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firm Chars",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# 标识字段，不属于特征
_ID_COLS = {"timestamp", "symbol", "product", "stock_id", "instrument_id", "date", "asset"}


def resolve_feature_panel(case_study_id: str) -> tuple[str, Path]:
    """定位案例研究的工程化特征面板，并说明其状态。

    案例研究会将特征写入 ``<case_dir>/features/``（命名约定文档将其列在 ``data/features/`` 下，
    但当前案例布局直接写入 ``features/``）。工作树通过符号链接接入该目录，因此目录不存在与目录为空是两种不同情况：

    ``readable``     面板在磁盘上，可供扫描。
    ``awaiting``     ``features/`` 目录存在，但尚无 ``financial.parquet``，因此案例尚未发布特征面板。
    ``unreachable``  ``features/`` 目录不存在，因此当前工作副本未接入该案例，无法判断其是否有面板。
    """
    case_dir = get_case_study_dir(case_study_id)
    features_dir = case_dir / "features"
    panel_path = features_dir / "financial.parquet"
    if panel_path.exists():
        return "readable", panel_path
    if features_dir.exists():
        return "awaiting", panel_path
    return "unreachable", panel_path


def refuse_a_partial_view(unreachable: list[tuple[str, Path]], n_case_studies: int) -> None:
    """当案例研究对当前工作副本不可见时抛错，不将其误当作空案例。

    pytest 设置的 ML4T_OUTPUT_DIR 会将所有案例研究重定向到一个临时目录，该目录确实可能为空。不设置它时，
    案例会解析到规范存储位置；由于所有案例都已接入，缺少 ``features/`` 目录反映的是当前工作副本的限制，
    而不是案例研究本身的状态。本 notebook 报告的所有数字——计数、范围以及哪些家族前缀看似通用——
    都只基于当前可见的案例，因此在视图不完整时发布结果会隐瞒错误的分母。
    """
    if not unreachable or os.environ.get("ML4T_OUTPUT_DIR"):
        return
    missing = "\n".join(
        f"  {DISPLAY_NAMES.get(cs, cs)}: no features/ at {display_path(path.parent)}"
        for cs, path in unreachable
    )
    raise RuntimeError(
        f"{len(unreachable)} of {n_case_studies} case studies are not wired into this "
        f"checkout, so their feature panels cannot be read and cannot be distinguished "
        f"from case studies that engineered none:\n{missing}\n"
        "Re-run from a checkout that links every case study's features/ directory."
    )


def load_feature_info(features_path: Path) -> dict:
    """通过检查 financial.parquet 的 schema 加载特征摘要。"""
    schema = pl.scan_parquet(features_path).collect_schema()
    feature_names = [c for c in schema.names() if c not in _ID_COLS]
    n_features = len(feature_names)

    # 按前缀将特征归入家族，例如 `mom_`、`vol_`、`carry_`
    family_counts: dict[str, int] = {}
    for name in feature_names:
        parts = name.split("_")
        family = parts[0] if len(parts) > 1 else "other"
        family_counts[family] = family_counts.get(family, 0) + 1

    return {
        "n_features": n_features,
        "feature_names": feature_names,
        "family_counts": family_counts,
    }


# %%
# 加载全部特征信息
all_results: dict[str, dict] = {}
evaluated: dict[str, dict] = {}
awaiting: list[str] = []
unreachable: list[tuple[str, Path]] = []

for cs in CASE_STUDIES:
    state, panel_path = resolve_feature_panel(cs)
    if state == "readable":
        result = load_feature_info(panel_path)
        all_results[cs] = result
        evaluated[cs] = result
    elif state == "awaiting":
        awaiting.append(cs)
    else:
        unreachable.append((cs, panel_path))

refuse_a_partial_view(unreachable, len(CASE_STUDIES))

print(f"Case studies with features: {len(evaluated)}/{len(CASE_STUDIES)}")
if evaluated:
    print(f"  Available: {', '.join(DISPLAY_NAMES[cs] for cs in evaluated)}")
if awaiting:
    print(f"  Awaiting features: {', '.join(DISPLAY_NAMES.get(cs, cs) for cs in awaiting)}")
if unreachable:
    print(
        "  Not visible in this checkout: "
        f"{', '.join(DISPLAY_NAMES.get(cs, cs) for cs, _ in unreachable)}"
    )

# %% [markdown]
# <a id="feature-inventory-summary"></a>
#
# ## 特征清单汇总
#
# 每个案例研究构建了多少个特征和特征家族，其中最大的家族有哪些？（多重检验后保留的特征数量由各案例上游的
# `13_model_analysis.py` 生成；这里汇总的是特征空间。）

# %%
if evaluated:
    summary_rows = []
    for cs, result in evaluated.items():
        summary_rows.append(
            {
                "case_study": DISPLAY_NAMES[cs],
                "n_features": result["n_features"],
                "n_families": len(result["family_counts"]),
                "top_families": ", ".join(
                    f"{k}({v})"
                    for k, v in sorted(result["family_counts"].items(), key=lambda x: -x[1])[:5]
                ),
            }
        )

    summary_df = pl.DataFrame(summary_rows)
    display(summary_df)
else:
    print("No feature data available yet. Run case study feature notebooks first.")

# %% [markdown]
# <a id="feature-count-comparison"></a>
#
# ## 特征数量比较
#
# 不同案例的特征集规模有何差异？特征越多，信号空间越丰富，
# 但多重检验负担也越大。

# %%
if evaluated:
    cs_names = [DISPLAY_NAMES[cs] for cs in evaluated]
    n_features = [evaluated[cs]["n_features"] for cs in evaluated]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cs_names,
            y=n_features,
            marker_color=COLORS["blue"],
            text=[str(n) for n in n_features],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Engineered financial features per case study",
        xaxis_title="Case study",
        yaxis_title="Number of features",
        height=450,
    )
    print(
        f"feature counts range from {min(n_features)} to {max(n_features)} "
        f"across {len(n_features)} of {len(CASE_STUDIES)} case studies"
    )
    show_plotly_with_alt(
        fig,
        (
            "A bar chart of the number of engineered financial features in each case "
            "study, with the case studies along the horizontal axis and the count on the "
            "vertical axis. Each bar is annotated with its exact count above it. The bars "
            "are of broadly similar height: the tallest belongs to the futures case study "
            "and the shortest to the crypto perpetuals one, with the rest clustered "
            "between them. No case study has a feature space dramatically larger or "
            "smaller than the others."
        ),
    )
else:
    print("No feature data available.")

# %% [markdown]
# <a id="feature-family-distribution"></a>
#
# ## 特征家族分布
#
# 我们按名称前缀（第一个下划线前的词元）将特征分为*家族*：`mom_21` 和 `mom_63` 都计作 `mom`。
# 这是一种粗略、机械的观察方式：在九个差异很大的市场中会得到约一百个前缀，但这会夸大不同想法的数量。
# 有两个因素会使前缀数偏多：每种资产类别都会贡献只在该类别出现的专用指标（期权的 `skew`/`term`/`iv`、
# 微观结构的 `kyle`/`depth`、加密资产的 `funding`/`premium`、期货期限结构）；此外，命名不一致也会拆分一些共享概念
#（同一种 Bollinger %B 被分别命名为 `bb` 和 `bollinger`；`r12`/`r36`/`past` 都表示动量窗口）。
# 因此，y 轴表示的是前缀，而不是分类体系。
#
# 这张图真正适合展示的是跨资产模式。热图适合呈现*反复出现*的前缀——动量、波动率和收益几乎在所有案例中都会出现；
# 因此热图保留这些前缀（至少用于两个案例，覆盖案例最多的排在顶部），而只在单一市场出现的长尾前缀则汇总到配套的
# 条形图中，统计每种资产类别增加了多少专用指标。

# %%
if evaluated:
    cs_list = list(evaluated)

        # 收集所有案例中的特征家族名称
    all_families: set[str] = set()
    for cs in cs_list:
        all_families.update(evaluated[cs]["family_counts"].keys())

    if all_families:
        # 广度表示该家族出现于多少个案例；若广度相同，则以特征总数打破平局，
        # 使数量最多的家族排在热图上方。
        breadth = {
            fam: sum(1 for cs in cs_list if evaluated[cs]["family_counts"].get(fam, 0) > 0)
            for fam in all_families
        }
        total_count = {
            fam: sum(evaluated[cs]["family_counts"].get(fam, 0) for cs in cs_list)
            for fam in all_families
        }
        # 按升序排列：Plotly 会把 y 轴第一项放在底部，因此广度最大、特征最多的家族最终位于顶部。
        recurring = sorted(
            (f for f in all_families if breadth[f] >= 2),
            key=lambda f: (breadth[f], total_count[f], f),
        )
        singletons = [f for f in all_families if breadth[f] == 1]

        # 资产特有家族只属于一个案例；统计这类家族。
        singleton_counts = [
            sum(1 for f in singletons if evaluated[cs]["family_counts"].get(f, 0) > 0)
            for cs in cs_list
        ]

        heatmap_data = [
            [(evaluated[cs]["family_counts"].get(fam, 0) or float("nan")) for cs in cs_list]
            for fam in recurring
        ]

        # 统一的“other”类别可能远高于真实家族，使色阶变平；将颜色上限缩尾到第 90 百分位，以保持渐变可读。
        # 打印的计数仍然准确。
        _flat = [v for row in heatmap_data for v in row if not np.isnan(v)]
        zmax_cap = float(np.nanpercentile(_flat, 90)) if _flat else None

        cs_labels = [DISPLAY_NAMES[cs] for cs in cs_list]
        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.82, 0.18],
            vertical_spacing=0.09,
            subplot_titles=(
                f"{len(recurring)} prefixes recur across two or more asset classes",
                "Feature prefixes appearing in only one case study",
            ),
        )
        fig.add_trace(
            go.Heatmap(
                z=heatmap_data,
                x=cs_labels,
                y=recurring,
                colorscale=[[0.0, COLORS["silver_muted"]], [1.0, COLORS["blue"]]],
                zmax=zmax_cap,
                zmin=0,
                text=[
                    [f"{int(v)}" if not np.isnan(v) else "" for v in row] for row in heatmap_data
                ],
                texttemplate="%{text}",
                textfont={"size": 9},
                colorbar={"title": "Features", "len": 0.82, "y": 1.0, "yanchor": "top"},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=cs_labels,
                y=singleton_counts,
                marker_color=COLORS["amber"],
                text=singleton_counts,
                textposition="outside",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_yaxes(title_text="Feature prefix", row=1, col=1)
        fig.update_xaxes(title_text="Case study", row=2, col=1)
        fig.update_yaxes(title_text="Specialized", row=2, col=1)
        # 明确标题层级：顶部为醒目的主标题，两个面板标题使用较小字号和正文颜色
        #（模板默认会将子图标题设得更大、更蓝，与主标题的层级相反）。
        fig.update_annotations(font={"size": 13, "color": COLORS["slate"]})
        fig.update_layout(
            title={
                "text": "Feature families by case study, ordered by how many share each",
                "font": {"size": 19},
            },
            height=max(500, len(recurring) * 26 + 280),
            width=max(700, len(cs_list) * 90 + 260),
        )
        show_plotly_with_alt(
            fig,
            (
                "Two stacked panels sharing a case-study axis along the bottom. The upper panel "
                "is a heatmap of feature prefix against case study, one row per prefix, with "
                "each filled cell annotated by how many features that case study has under "
                "that prefix and shaded darker for larger counts; empty cells are blank rather "
                "than zero. Rows are ordered so the prefixes shared by the most case studies "
                "sit at the top: volatility, return, momentum, Sharpe and a residual catch "
                "prefix appear across several columns, while implied-volatility and "
                "variance-premium prefixes appear only in the two options-bearing case "
                "studies, and several prefixes near the bottom appear in one or two columns "
                "only. The lower panel is a bar chart in amber counting the prefixes that "
                "appear in one case study alone, annotated with its count; each of the "
                "seven has some, with the equity ETF and futures studies carrying the most."
            ),
        )
    else:
        print("No family-level data available.")
else:
    print("No feature data available.")

# %% [markdown]
# <a id="representative-features-across-case-studies"></a>
#
# ## 各案例的代表性特征
#
# 从每个案例的特征空间中按 schema 顺序展示前几个特征名，以说明工程化的输入内容。
# 这是一份清单，而不是 IC 排名（各特征的 IC 在每个案例的评估 notebook 中计算）。

# %%
if evaluated:
    top_features_all = []
    for cs in evaluated:
        # 展示每个案例最前面的 5 个特征名
        for feat_name in evaluated[cs]["feature_names"][:5]:
            top_features_all.append(
                {
                    "case_study": DISPLAY_NAMES[cs],
                    "feature": feat_name,
                }
            )

    if top_features_all:
        top_df = pl.DataFrame(top_features_all)
        display(top_df)
else:
    print("No feature data available.")

# %% [markdown]
# <a id="breadth-vs-ic-the-fundamental-law-perspective"></a>
#
# ## 广度与 IC：主动管理基本定律视角
#
# 主动管理基本定律指出：
#
# $$IR \approx IC \times \sqrt{BR}$$
#
# 其中 $BR$ 是独立赌注的数量，大致可用资产池规模表示。下方单元格通过两个对比案例演示这条定律，让计算过程清晰可见，
# 而不是直接声称结论：比较资产池较宽但 IC 较小的情况，与资产池较窄但 IC 大三倍的情况。请查看哪种情况的信息比率
# 更高，以及高出多少。

# %%
# 实际计算正文所述的两个对比案例，而不是只引用示例数值。
LAW_EXAMPLES = [
    ("wide universe, small IC", 0.01, 3000),
    ("narrow universe, larger IC", 0.03, 20),
]
print("IR = IC * sqrt(BR)")
for _label, _ic, _br in LAW_EXAMPLES:
    print(f"  {_label:<28} IC {_ic:.2f}, BR {_br:>5,}  ->  IR {_ic * np.sqrt(_br):.2f}")

# %%
from case_studies.utils.analytics import DATASET_META, load_best_ic_per_family
from case_studies.utils.paired_metrics import _retired_prediction_hashes

if evaluated:
# 此调用省略了 `exclude_prediction_hashes`。`load_best_ic_per_family` 自身的
# docstring 说明，通常需要传入该参数来排除已退休预测版本，并指出“已退休的一代正是覆盖率很高的记录类型”。
# 它使用的覆盖率门槛是对候选总体取最大值，因此某个已被替代的预测版本若覆盖了每个决策日，就会越过门槛，
# 并凭 IC 夺得第一。2026-09-18 的测量显示，九个案例中有三个由已退休预测集排名第一：cme_futures（0.0443，
# 当前版本为 0.0430）、fx_pairs（0.0150，对比 0.0149），以及 us_equities_panel；后者还改变了报告的配置，
# gbm/leaves_63_huber 为 0.0343，而 gbm/leaves_63_mae 为 0.0311。下方估算的信息比率使用了这些结果，
# 因此这三个案例的估算结果都偏离了相同幅度。
    #
    # 退休范围按（训练运行、检查点）展开，而不是直接使用记录的哈希，因为预测身份包含其数据划分，而退休记录对应验证集总体；
    # `_retired_prediction_hashes` 是 `populate_paired_metrics` 和 `20_strategy_synthesis/01_aggregate_synthesis` 共用的辅助函数，
    # 因此三处按构造保持一致，而不是靠人工检查对齐。
    _retired = frozenset().union(*(_retired_prediction_hashes(cs) for cs in CASE_STUDIES))
    print(f"Excluding {len(_retired):,} retired prediction identities from the IC comparison")
    best_ic_df = load_best_ic_per_family(exclude_prediction_hashes=_retired)

    if not best_ic_df.is_empty():
        # 获取各案例跨全部家族的最佳 IC
        best_per_cs = (
            best_ic_df.sort("ic_mean", descending=True, nulls_last=True)
            .group_by("case_study")
            .first()
            .select("case_study", "ic_mean")
        )

        breadth_data = []
        for row in best_per_cs.iter_rows(named=True):
            cs = row["case_study"]
            meta = DATASET_META.get(cs, {})
            n_entities = meta.get("entities", 0)
            ic = abs(row["ic_mean"]) if row["ic_mean"] is not None else 0.0
            if n_entities == 0 or ic == 0.0:
                continue
            ir_estimate = ic * np.sqrt(n_entities)
            breadth_data.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "universe_size": n_entities,
                    "best_abs_ic": round(ic, 4),
                    "estimated_ir": round(ir_estimate, 2),
                }
            )

        if breadth_data:
            breadth_df = pl.DataFrame(breadth_data).sort("estimated_ir", descending=True)
            display(breadth_df)
        else:
            print("No IC data available from registry.")
    else:
        print("No model IC data in registry yet.")
else:
    print("No feature data available.")

# %%
# 展示资产池广度与 IC
if evaluated and "breadth_data" in dir() and breadth_data:
    # 只有 sizemode="area" 才会让标记面积与数值成正比。Plotly 默认把 `size` 解释为直径，
    # 因此若直接传入比率，标记面积会按其平方缩放，并以平方倍夸大案例之间的差异。
    MAX_MARKER_DIAMETER = 60
    _irs = [brow["estimated_ir"] for brow in breadth_data]
    _sizeref = 2.0 * max(_irs) / (MAX_MARKER_DIAMETER**2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[brow["universe_size"] for brow in breadth_data],
            y=[brow["best_abs_ic"] for brow in breadth_data],
            mode="markers+text",
            text=[brow["case_study"] for brow in breadth_data],
            textposition="top center",
            marker=dict(
                size=_irs,
                sizemode="area",
                sizeref=_sizeref,
                sizemin=4,
                color=COLORS["blue"],
                opacity=0.75,
                line=dict(width=1, color=COLORS["slate"]),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Best model |IC| against universe size, marker area by estimated IR",
        xaxis_title="Universe size (number of instruments, log scale)",
        yaxis_title="Best model |IC|",
        xaxis_type="log",
        height=450,
    )
    show_plotly_with_alt(
        fig,
        (
            "A scatter plot of a case study's best model absolute information coefficient "
            "against the size of its instrument universe, with the horizontal axis on a "
            "logarithmic scale from about twenty instruments to several thousand. Each "
            "case study is one labelled marker whose area encodes its estimated "
            "information ratio, so a larger circle means a higher ratio. The markers do "
            "not line up along any trend: the highest coefficient belongs to a case study "
            "with about a hundred instruments, and two of the largest universes sit at "
            "middling and low coefficients. Marker area tells a different story from "
            "vertical position, with much the largest circles at the right-hand end of the "
            "axis, where the universes are widest."
        ),
    )

# %% [markdown]
# 应分别解读图中的两种编码，因为它们表达的信息不同。
#
# 垂直位置表示每个独立赌注的信息系数，它不会随着资产池规模增大而上升。图中最高的系数来自一个约有 100 个金融工具的
# 案例，而两个规模最大的资产池对应的系数都远低于它。这里没有证据支持“金融工具越多，信号越好”。
#
# 标记面积表示估算的信息比率，最大的圆位于横轴右端。这正是本节开头所述定律的体现：信息比率等于一个系数乘以广度
# 的平方根，因此资产池宽 100 倍时，即使系数小 10 倍，也能得到相同的信息比率。资产池较宽的案例可以用单个信号较弱
# 换取具有竞争力的信息比率。
#
# 将其视为结果时需注意两点。估算比率是将定律应用于图中的系数所得，而不是回测中实测的数量，因此标记面积与位置之间的
# 关系部分来自算术推导，而非经验测量。此外，定律中的广度指的是*独立*赌注；三千只同涨同跌的股票所提供的独立赌注
# 远少于三千个，而应用这条定律时最常被忽略的正是这一修正。

# %% [markdown]
# <a id="what-the-panels-above-show"></a>
#
# ## 上述图表说明什么
#
# 本 notebook 汇总各案例的 `data/features/financial.parquet` 文件及模型注册表中已有的内容。实质性结论——哪些特征家族
# 对哪些标签和期限具有预测内容、HAC 与 BH-FDR 后有多少特征保留下来，以及资产池广度如何与 IC 幅度相互作用——
# 都由各案例的评估 notebook 生成（每个案例中的 `13_model_analysis.py`）。本摘要 notebook 只负责跨案例清单与展示，
# 本身不计算 IC，也不执行多重检验校正。
#
# **下一步**：查看 `09_model_based_features/case_study_temporal_summary`，了解时间与模型特征的配套视图。
# **正文**：第 8.6 节讨论特征组合与搜索空间控制，以避免数据挖掘偏差。

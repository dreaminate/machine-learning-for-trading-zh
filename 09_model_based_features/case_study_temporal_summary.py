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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="cross-case-study-temporal-feature-inventory"></a>
#
# # 跨案例研究的时序特征清单
#
# **Chapter 9 | Section 9.7**
#
# **Docker 镜像**：`ml4t`
#
# 九个案例研究都运行了基于模型的特征阶段，每个案例都会写入一个产物：`features/model_based.parquet`。
# 本 Notebook 读取这些产物的**结构**，因此它能够集中报告九个市场中有哪些列，以及这些列叫什么。
#
# 明确这一边界正是本 Notebook 的目的。列名不等于拟合出的模型，列数也不等于贡献。任何这些特征是否具有
# 预测能力，都应在各案例研究的模型阶段中，依据结果登记表并在留出折上进行评估；此处的清单无法替代该评估。
# 清单能够回答的问题更有限，但仍值得探究：哪些市场得到了哪些类型的特征、是否遵循了本章确立的命名约定，
# 以及哪些阶段没有产生任何结果。
#
# **学习目标**
#
# - 不加载特征阶段的输出，而是读取其结构，并了解这会限制你能得出的结论。
# - 比较九个市场中出现了哪些基于模型的特征类别，并了解各市场覆盖程度不同的具体原因。
# - 识别命名约定检查与模型清单之间的区别；对列名进行子串匹配，实际得到的是前者。
#
# **书中对应内容**
#
# 第 9 章第 9.7 节（小结）。
#
# **前置条件**
#
# 每个案例研究的基于模型的特征阶段都必须运行过，并写入 `features/model_based.parquet`。该产物由流水线
# 运行生成，不会保存在代码库中，因此在全新检出中，本 Notebook 会报告空清单。这是正确结果；下方表格会
# 标出缺少产物的案例研究，而不会暗示这些特征不存在。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""读取产物结构，汇总各案例研究的时序特征清单。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display

from utils.paths import get_case_study_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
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
SAMPLE_NAMES = 8

# %%
DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto perpetuals",
    "nasdaq100_microstructure": "Nasdaq-100 microstructure",
    "sp500_equity_option_analytics": "S&P 500 equity and options",
    "us_firm_characteristics": "US firm characteristics",
    "fx_pairs": "FX pairs",
    "cme_futures": "CME futures",
    "sp500_options": "S&P 500 options",
    "us_equities_panel": "US equities panel",
}

IDENTIFIER_COLUMNS = {
    "timestamp",
    "date",
    "symbol",
    "product",
    "asset",
    "stock_id",
    "instrument_id",
}

# 本章涉及的每类基于模型的特征所应包含的名称标记。若列名包含某类特征对应的标记，就将该列归入该类。
FAMILY_TOKENS = {
    "garch": "conditional volatility",
    "hmm": "hidden Markov states",
    "regime": "regime indicators",
    "kalman": "filtered state",
    "arima": "autoregressive forecasts",
    "ffd": "fractional differencing",
    "spectral": "frequency decomposition",
    "bayesian": "posterior summaries",
    "har": "multi-horizon volatility",
    "hurst": "roughness",
}

# %% [markdown]
# <a id="reading-nine-schemas"></a>
#
# ## 读取九个结构
#
# `pl.scan_parquet(...).collect_schema()` 读取文件尾部信息，并返回列名和类型，而不读取任何数据行。对于
# 涉及九个市场、行数可达数百万的产物，这决定了 Notebook 能否顺利打开；而对清单来说，这些信息也已足够。
#
# 所有计数都排除标识列。时间戳和标的代码用于索引特征，本身不是特征；若保留它们，就会把两个实际未构造的
# 特征计入每个案例研究。


# %%
def inventory_one(case_study: str) -> dict:
    """返回某个案例研究的基于模型特征产物中的列名，或返回一行说明产物缺失。"""
    artifact = get_case_study_dir(case_study) / "features" / "model_based.parquet"
    if not artifact.exists():
        return {"case_study": case_study, "present": False, "columns": []}

    names = pl.scan_parquet(artifact).collect_schema().names()
    return {
        "case_study": case_study,
        "present": True,
        "columns": [name for name in names if name not in IDENTIFIER_COLUMNS],
    }


inventory = [inventory_one(case_study) for case_study in CASE_STUDIES]
present = [entry for entry in inventory if entry["present"]]
absent = [entry["case_study"] for entry in inventory if not entry["present"]]

print(f"Case studies with a model-based artifact: {len(present)} of {len(CASE_STUDIES)}")
if absent:
    print("Absent: " + ", ".join(DISPLAY_NAMES[case_study] for case_study in absent))
    print("An absent artifact means that stage has not run in this checkout, nothing more.")

# %% [markdown]
# <a id="what-each-market-built"></a>
#
# ## 各市场构造了哪些特征
#
# 下表统计每个案例研究的列数，并根据列名包含的标记将各列归入相应类别。判断表格含义时，必须考虑这种
# 分类方式的两个特点。
#
# 这是一项**名称检查**，不是模型检测。某个案例研究可能拟合了隐 Markov model，却把输出命名为
# `state_probability`；这张表就无法识别它。仍然进行此项检查，是因为确立命名约定正是为了让下游读者
# 无须打开生成该列的 Notebook，就能判断列的含义；缺少标记则说明没有遵循约定。
#
# 一列也可能被**重复计数**，因为同时包含 `regime` 和 `hmm` 的列名会匹配两个标记。因此，各类别的计数
# 相加后可能大于总列数；表格同时报告两者，让这一差异清晰可见，而不对其进行人为调整。

# %%
family_rows = []
for entry in present:
    columns = [name.lower() for name in entry["columns"]]
    row = {
        "case study": DISPLAY_NAMES[entry["case_study"]],
        "columns": len(columns),
        "columns matching no family": sum(
            1 for name in columns if not any(token in name for token in FAMILY_TOKENS)
        ),
    }
    for token in FAMILY_TOKENS:
        row[token] = sum(1 for name in columns if token in name)
    family_rows.append(row)

family_rows.sort(key=lambda row: row["columns"], reverse=True)

if family_rows:
    families = pl.DataFrame(family_rows)
    display(families)
    print(
        f"Families present in at least one case study: {sum(1 for token in FAMILY_TOKENS if families[token].sum() > 0)} of {len(FAMILY_TOKENS)}"
    )
else:
    print("No artifact to inventory. Run the case study model-based feature stages first.")

# %% [markdown]
# 值得关注的是未匹配任何类别标记的列数。如果这一数值很高，可能是该市场的基于模型特征确实属于其他类型，
# 也可能是某个已包含的特征类别使用了不同的词。单凭此表无法区分这两种情况；读者可以在 Notebook 末尾查看
# 列名样例：若某个名称是本章已说明类别的缩写，则属于第二种情况；若代表陌生的量，则属于第一种情况。

# %%
if family_rows:
    figure = go.Figure(
        go.Bar(
            x=[row["case study"] for row in family_rows],
            y=[row["columns"] for row in family_rows],
            marker_color=COLORS["blue"],
            text=[str(row["columns"]) for row in family_rows],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Model-based columns per market, counted from the schema",
        yaxis_title="Columns",
        xaxis_tickangle=-40,
    )
    show_plotly_with_alt(
        figure,
        "A bar chart of the number of model-based feature columns each case study produced, "
        "ordered from most to fewest, with the count printed above each bar.",
    )

# %% [markdown]
# <a id="the-same-counts-by-family"></a>
#
# ## 按类别展示相同计数
#
# 分组图展示命名覆盖情况：九个市场中，有多少市场包含名称带有各类别标记的列。
# 它展示了构建过哪些内容、如何命名，却不能支持读者容易得出的两项结论。某个类别只出现在
# 一个市场中，并不说明它是特定资产专属的：其他市场可能使用了不同名称，或出于研究范围
# 而非适用性的原因没有构建它。同样，某个类别出现在所有市场中，也不说明它具有普适性，
# 因为这里没有任何信息证明它在其中哪个市场里预测到了什么。

# %%
if family_rows:
    # ml4t_palette 的长度受调色板本身限制，因此这里循环使用颜色，而不是按索引取色。
    palette = ml4t_palette(len(family_rows), categorical=True)
    figure = go.Figure()
    for position, row in enumerate(family_rows):
        color = palette[position % len(palette)]
        figure.add_trace(
            go.Bar(
                name=row["case study"],
                x=list(FAMILY_TOKENS),
                y=[row[token] for token in FAMILY_TOKENS],
                marker_color=color,
            )
        )
    figure.update_layout(
        title="Which families of model-based feature reached which market",
        yaxis_title="Columns",
        barmode="group",
        xaxis_tickangle=-40,
    )
    show_plotly_with_alt(
        figure,
        "A grouped bar chart with one group per model family and one bar per case study inside "
        "it, showing how many columns each market contributed to each family. Most groups are "
        "occupied by a few markets rather than all of them, and three families - bayesian, "
        "har and hurst - carry no bars at all.",
    )

# %% [markdown]
# <a id="a-sample-of-the-names-themselves"></a>
#
# ## 部分列名样例
#
# 上方的计数没有展示列的具体含义；此处可以进一步判断未匹配的列。每行将一个列名与其匹配的类别对应起来，
# 因此未匹配任何类别的列，要么是标记列表中未收录的缩写，要么代表十类特征以外的量。样例按结构顺序列出
# 每个产物的前 `SAMPLE_NAMES` 列；这就是阶段写入列的顺序，也大致对应 Notebook 构造这些列的顺序。
#
# 为 `FAMILY_TOKENS` 添加此表发现的缩写，是显而易见的下一步，但也需要谨慎：若不断扩充标记列表，直到
# 所有列都能匹配，这项检查就不再是在检查命名约定，而会变成对现有列名的简单记录。

# %%
if present:
    display(
        pl.DataFrame(
            [
                {
                    "case study": DISPLAY_NAMES[entry["case_study"]],
                    "column": name,
                    "families its name matches": ", ".join(
                        token for token in FAMILY_TOKENS if token in name.lower()
                    )
                    or "none",
                }
                for entry in present
                for name in entry["columns"][:SAMPLE_NAMES]
            ]
        )
    )

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# 1. **读取结构适合编制清单，却不适合支撑结论。** 读取九个 Parquet 文件的尾部信息几乎没有成本，就能
#    知道哪些列存在；但无法说明任何列的价值。各案例研究模型阶段与结果登记表的比较才能回答这一问题。
# 2. **对列名进行子串匹配，是对命名约定的检查。** 它能找到命名与含义一致的类别，却会漏掉命名不符合约定
#    的类别；因此表中的零既可能表示某类特征不存在，也可能表示它使用了其他名称。查看列名样例可以判断
#    具体情况；若扩充标记列表直到没有未匹配项，检查本身就失去了意义。
# 3. **覆盖不均反映了实际构造和命名的内容，并不说明某种方法是否适合某个市场。** 某个市场的结构中缺少
#    某类特征，可能是它确实不存在、使用了其他名称，或不在该案例研究的范围内；仅凭结构无法区分。判断某项
#    技术是否适用于某个市场，需要依据该案例研究自身的评估结果，而不是这张表。
# 4. **产物缺失只说明当前检出状态。** 这些文件由流水线运行生成，不会提交到代码库；因此空清单意味着
#    相关阶段尚未运行。避免将其误读为特征不存在，正是本 Notebook 的设计目的。
#
# **下一章**：第 10 章将同样的原则应用于文本特征；此处拟合的对象是嵌入模型，关键约束是模型的训练时点。

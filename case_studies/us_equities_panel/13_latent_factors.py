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
# <a id="us-equities-panel-finding-the-few-things-three-thousand-stocks-have-in-common"></a>
#
# # 美国股票面板：发现三千只股票共同呈现的少数模式
#
# 到目前为止，每个模型都根据个股自身的特征预测该股收益。但股票并非彼此独立地变动：宽基股票面板每天的大部分共同变化来自整个面板一起经历的一种变动，其余部分则来自作用于相互重叠股票群体的少数其他变动。**潜在因子**就是这种共同变动之一：它不是人为计算出来的一列，而是从收益共同变化的方式中提取出的模式；每只股票都有一个**载荷**，表示该模式对它的影响程度。
#
# 本节拟合两种提取因子的方式，二者的差异正是要说明的要点：
#
# - [`13a_pca`](13a_pca.ipynb) 只根据收益面板提取因子。主成分分析寻找能够解释最大共同变异的股票组合，不需要预先知道股票的任何信息。随后，在训练窗口内为每只股票拟合一个载荷数值，并将其用于之后的日期。
# - [`13b_ipca`](13b_ipca.ipynb) 则根据股票的*特征*来确定载荷。工具变量主成分分析将股票载荷建模为可观测特征的函数，因此特征相同的两只股票载荷相同，特征发生变化的股票其载荷也随之变化。
#
# **为何需要第二种方法。** 附着在某只股票上的载荷无法说明从未见过的股票，也不会随该股票自身变化。在股票不断进入、退出市场，且公司规模和价值十年间不断变化的面板中，这是实际限制，而非技术细节；根据特征条件化载荷可以消除这一限制。其代价是更强的假设：特征与载荷的关系保持稳定，并且对所有股票都相同。
#
# **本笔记本不运行模型。** 它是两个执行笔记本的索引：列出它们，读取已发布结果，并检查两个模型是否都已完整运行。哪种模型更有价值属于预测问题，由 [`15_model_analysis`](15_model_analysis.ipynb) 回答。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 用收益面板而非算法来解释什么是潜在因子和载荷。
# - 说明附着于股票的载荷与根据股票特征条件化的载荷有什么区别，并指出哪种情形只有第二种方法能够处理。
# - 说明采用特征条件化方法要额外假设什么，以及在什么情况下这一假设值得警惕。
# - 阅读已发布的潜在因子结果表，并区分完整与不完整结果。
#
# **教材对应内容**：第 13 章。
#
# **先修要求**：[`13a_pca`](13a_pca.ipynb) 和 [`13b_ipca`](13b_ipca.ipynb) 已发布本索引要读取的结果。
#
# **写出内容**：无。本笔记本只读取。

# %%
"""潜在因子执行笔记本的参考索引。"""

import os
from pathlib import Path

import polars as pl

from case_studies.research import Study, open_study

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE = "experiments"

# %% [markdown]
# <a id="what-the-two-notebooks-published"></a>
#
# ## 两个笔记本发布了什么
#
# 每个标签、每个因子模型各占一行。表中有两项需要检查。
#
# **每个标签都必须同时有两个模型的结果。** 若某标签只有 PCA 行而没有 IPCA 行，说明第二个笔记本尚未在该标签上完成；此时 [`15_model_analysis`](15_model_analysis.ipynb) 的比较就会测量标签间的差异，而非因子模型间的差异。
#
# **参与比较的各行 `cv_identity` 必须相同。** 它记录结果所依据的走步式设计。若两行的值不同，它们就是在不同的时间窗口上测量的，排序就不构成比较。
#
# 规范执行会读取已发布的研究数据；预览执行会读取隔离工作区中的数据。

# %%
if EXECUTION_TIER == "canonical":
    # 使用不带工作区的 `Study.open`，而不是 `open_study`：本笔记本不写入任何内容，
    # 这是以只读方式打开已发布研究的调用。`open_study` 会以重新生成模式打开。
    study = Study.open(CASE_STUDY_ID)
elif EXECUTION_TIER == "preview":
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

latent_results = (
    study.predictions.table(include_preview=EXECUTION_TIER == "preview")
    .filter(
        (pl.col("family") == "latent_factors")
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == EXECUTION_TIER)
        & pl.col("complete")
    )
    .select(
        "label",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
        "cv_identity",
        "training_hash",
        "prediction_hash",
    )
    .sort("label", "config_name", "checkpoint_kind", "checkpoint_value")
)
# 本笔记本只索引 `13a_pca` 和 `13b_ipca` 登记的内容，自身不计算结果，因此必须在
# 它们之后运行。除此之外没有机制强制这一顺序：筛选会返回空数据框而非报错，
# 该数据框是笔记本唯一的结果；渲染结果时若唯一结果单元格为空白，
# 看起来就与正常运行无异。空结果与下方正文预期的部分缺失不同——
# “若上方缺少某行，请运行生成它的笔记本”这句话
# 意味着已有部分结果但缺少某项；若完全没有行，说明根本没有拟合任何
# 潜在因子模型。
if latent_results.is_empty():
    raise ValueError(
        "no latent_factors predictions are registered for this execution tier: run "
        "13a_pca and 13b_ipca first. This notebook only indexes what they publish."
    )
latent_results

# %% [markdown]
# <a id="what-happens-next"></a>
#
# ## 后续步骤
#
# 若上表缺少某行，就运行生成该行的笔记本——执行笔记本会复用已有身份，不会重新拟合，因此重跑成本低且安全。
#
# [`15_model_analysis`](15_model_analysis.ipynb) 会将这些结果与其他模型族的结果放在一起，比较它们对横截面的排序能力。
# [`16_backtest`](16_backtest.ipynb) 会对所有结果进行回测。本索引不作任何选择；本案例研究也没有调节因子数量，每个模型的预设都声明了一个因子。搜索不同因子数会构成另一项实验。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **两种模型用不同信息回答同一个问题。** PCA 只观察收益如何共同变动；IPCA 还会读取每只股票的特征。两者的任何差异，反映的都是在该面板上、并假定特征与载荷的关系在股票间和时间上保持不变时，特征信息的价值。
#
# **因子模型是一种压缩，而压缩必然会舍弃信息。** 少数因子概括三千只股票的面板，因此个股特有的信息按构造就不在预测中。这是取舍而非缺陷：个股特有信息由此前的模型处理。
#
# **已知局限。** 因子数量是预先声明的，而非通过搜索确定，因此这里不能说明声明的数量就是正确的，只能说明该数量带来了什么。两个模型都只在训练窗口上拟合，在已被反复查看的验证折上评分。潜在因子本身没有名称：它只是收益中的一个方向；将其解释为某个经济故事，超出了本笔记本所支持的范围。

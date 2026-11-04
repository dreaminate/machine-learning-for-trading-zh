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
# <a id="firm-characteristics-what-the-latent-factor-family-is-and-who-publishes-what"></a>
#
# # 公司特征：潜在因子模型家族是什么，以及各自由哪个笔记本产出
#
# 前面的三个笔记本直接根据特征预测收益。潜在因子模型家族从另一种假设出发：它认为横截面由少数共同因子驱动，并把特征视为关于**公司对这些因子的暴露程度**的证据，而不是关于收益本身的证据。模型估计的是从特征映射到因子暴露的函数；所有公司、所有月份共用这一映射，因此它是在整个面板上拟合，而非逐个横截面拟合。
#
# 这里的因子是许多公司收益共同变动的一条收益序列。它被称为潜在因子，是因为它不可观测：面板中没有任何一列直接记录它；因子收益与暴露一起估计，而不是先测出因子、再对其做回归。于是，某家公司某月的收益等于其因子暴露乘以当月因子收益，再加上剩余部分。
#
# **“因子数量很少”是这类模型的主张，也可能是错误的主张。** 认为少数因子驱动 2,500 家公司，等于认为横截面的独立结构远少于其宽度所暗示的程度；模型的统计优势恰恰来自这一约束：因子只有少数几个时，参数数量足够少，能在这种形状的面板上估计。如果该约束不成立，收益就会落在残差中，而这个家族的每个成员都会逊于从未施加该约束的直接预测器。这一比较应当与线性、提升树和表格模型家族进行，而不是在本家族内部进行，因此各家族会在 [`10_model_analysis`](10_model_analysis.ipynb) 中汇合，而不是在此处。
#
# 因此，因子数量是每个模型成员显式声明的参数，而不是从数据中读出来的；下面四个笔记本都会在拟合前各自声明该参数。
#
# 此处列出这个家族的四个成员，它们是**两组配对模型，而非同一条轴上的四个点**：
#
# | 笔记本 | 模型 | 假设 |
# |---|---|---|
# | [`08a_ipca`](08a_ipca.ipynb) | 工具变量主成分分析 | 暴露是特征的**线性**函数 |
# | [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) | 条件自编码器 | 结构相同，但映射由**神经网络**表示 |
# | [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) | 随机贴现因子 | 不做两阶段拆分：直接为横截面定价 |
# | [`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) | 监督自编码器 | 不做两阶段拆分：直接预测收益，只保留瓶颈层 |
#
# 第一组只在一个函数的形式上不同，因此值得将两者对照阅读。第二组分别从相反方向打破两阶段结构：一个用于定价，一个用于预测。尤其是 `08d`，它是该家族自己的对照模型：保留低维瓶颈，但不再作因子解释；因此，它没有达到的部分便体现了因子结构本身的价值。
#
# **普通 PCA 不在这些模型之列**，而且这是有意声明的排除项，并非遗漏。PCA 找出最能解释收益面板方差的方向，这一过程完全不涉及特征；同时它要求一家公司在整个样本中保持相同身份。本次发布使用的匿名标识只在各自张量区块内保持一致，因此无法满足第二项要求。`config/training/{label}.yaml` 因而没有声明 `pca`，并以 IPCA 作为按特征排序的线性基准。
#
# **学习目标**
#
# - 说明该模型家族提出了哪些直接预测器没有提出的主张。
# - 将分散在多个笔记本中的模型成员作为一个已声明的总体来阅读。
# - 检查现有笔记本是否覆盖了已声明的模型选项。
#
# **书中对应内容**：第 14 章第 14.5 至 14.7 节（高级条件因子模型、条件自编码器，以及随机贴现因子和监督自编码器）。
#
# **前置内容**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_evaluation`](04_evaluation.ipynb).
#
# **写入内容**：无。此笔记本不拟合模型，也不读取留出集。它引用的四个笔记本各自发布自己的预测总体；这些模型与其他家族的比较则在 [`10_model_analysis`](10_model_analysis.ipynb) 中进行。

# %%
"""美国公司特征潜在因子模型族的索引与覆盖检查。"""

import ast
from pathlib import Path

import polars as pl

from case_studies.research import declared_labels, load_model_configs, open_study
from utils.paths import REPO_ROOT

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-the-declared-menu"></a>
#
# ## 1. 已声明的模型选项
#
# `config/training/{label}.yaml` 会列出每个标签对应的家族成员；每个已声明标签都声明了相同的四个成员。四个执行笔记本共同负责产出这一总体。

# %%
declared_labels(study, "latent_factors")

# %%
menu = load_model_configs(study, "latent_factors")
menu

# %% [markdown]
# <a id="2-which-notebook-claims-which-member"></a>
#
# ## 2. 各笔记本认领了哪些成员
#
# 模型选项说明必须产出什么，但没有说明由谁产出。该家族分散在四个笔记本中，每个笔记本都以自己的总体名称发布一个模型，因此两者之间的对应关系保存在各笔记本中，此处会重新读取，而不是另行重复声明。
#
# **模型选项中已声明、却没有任何笔记本认领的成员不会产出任何内容，其他检查也发现不了这一问题**：每个执行笔记本只会把自己覆盖的标签与自身声明的行核对，因此没有一个笔记本能发现从未被任何笔记本请求的模型。本单元格正是为此而设。
#
# 下方的 `NOTEBOOK_DIR` 指向代码仓库，而非 `get_case_study_dir`。该辅助函数回答的是“这个案例从哪里读取数据、又把数据写到哪里”；`ML4T_OUTPUT_DIR` 会将该位置重定向到隔离根目录。对标签、特征和运行日志而言，这样做是正确的；但此处不适用：这些笔记本是源代码，应当位于源代码所在位置。重定向后，glob 找不到任何笔记本，于是会把每个已声明成员都报告为无人认领。

# %%
NOTEBOOK_DIR = REPO_ROOT / "case_studies" / "us_firm_characteristics"


def claimed_model(path: Path) -> str:
    """返回潜在因子执行笔记本所发布的模型。

    读取笔记本自身的 `MODEL_NAME` 绑定，而不使用此处维护的列表。列表会对同一事实作第二次声明，并引入此单元格旨在发现的错误：笔记本改变后，列表仍会与自身保持一致。
    """
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MODEL_NAME" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{path.name} binds no MODEL_NAME")


notebooks = sorted(NOTEBOOK_DIR.glob("08[a-z]_*.py"))
if not notebooks:
    raise RuntimeError(f"no latent-factor execution notebooks under {NOTEBOOK_DIR}")
claims = pl.DataFrame(
    {
        "notebook": [path.stem for path in notebooks],
        "config_name": [claimed_model(path) for path in notebooks],
    }
).sort("config_name")
claims

# %%
declared_models = set(menu.get_column("config_name"))
claimed = claims.get_column("config_name").to_list()
if len(claimed) != len(set(claimed)):
    raise RuntimeError(f"two notebooks claim the same latent-factor model: {sorted(claimed)}")
if set(claimed) != declared_models:
    raise RuntimeError(
        "the latent-factor notebooks do not cover the declared menu; "
        f"unclaimed {sorted(declared_models - set(claimed))}, "
        f"undeclared {sorted(set(claimed) - declared_models)}"
    )
print(f"{len(declared_models)} declared members, each claimed by exactly one notebook")

# %% [markdown]
# <a id="3-what-each-one-costs-to-publish"></a>
#
# ## 3. 发布每个模型需要多少计算
#
# 一个成员贡献的预测集数量等于其标签数乘以检查点数；检查点由估计器的训练方式决定，而不是由共享设置指定。IPCA 运行交替最小二乘直到收敛，每个折保留一个状态；两个自编码器按照声明的轮数预算训练，并按声明的间隔保存；随机贴现因子分阶段训练，并在声明的累计轮数列表处保存。每个笔记本都会在拟合前展示自己的数量。
#
# 因此，该家族不能发布一个共同的总体。总体是不可变的预测身份列表，而四个成员由四个笔记本在不同时间拟合；若共用一个名称，先运行的笔记本要么阻止其他笔记本运行，要么发布一份缺少其他成员的快照。

# %%
labels = declared_labels(study, "latent_factors")
pl.DataFrame(
    {
        "config_name": sorted(declared_models),
        "labels": [len(labels)] * len(declared_models),
        "population": [
            f"us_firm_characteristics-{name}-validation-v1" for name in sorted(declared_models)
        ],
    }
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 阅读要点
#
# **分散在多个笔记本中的模型家族需要在某处检查覆盖情况，这里就是检查的位置。** 每个执行笔记本都能确认自己拟合了所声明的全部标签，却无法发现选项中存在一个没有对应笔记本的第五个成员。第 2 节的检查会从各笔记本的源代码中读取其认领的模型，而不使用此处维护的列表，因此，只在选项中添加成员而不添加笔记本会导致检查失败，添加一个与其他笔记本重复的模型也同样会失败。
#
# **四个成员并非一条阶梯。** 它们分为两组，值得关注的比较包括组内比较：第一组比较线性映射与网络映射，第二组比较定价与预测；还包括 `08b` 与 `08d` 的跨组比较，两者共用网络和瓶颈层，唯一差别是是否施加因子结构。将四者排成单一名次会掩盖所有这些比较。
#
# **这里不会比较结果，这是有意的安排。** 四个预测总体之间，以及它们与线性、提升树和表格模型家族之间的比较，应在 [`10_model_analysis`](10_model_analysis.ipynb) 中进行，并使用完整总体和明确的筛选规则。在这里比较会基于子集，而且会早于 [`09_causal_dml`](09_causal_dml.ipynb) 的运行。

# %% [markdown]
# **下一步**：[`08a_ipca`](08a_ipca.ipynb) 会发布线性成员，建议先读它，因为后续三个模型都可以根据相对它作出的变化来理解。

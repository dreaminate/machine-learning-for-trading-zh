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
# <a id="etfs-what-the-latent-factor-family-is-and-who-publishes-what"></a>
#
# # ETF：潜在因子模型系列是什么，以及各 notebook 发布什么
#
# 前面的三个建模 notebook 都直接根据特征行预测收益。 [`06_linear`](06_linear.ipynb) 为每一列分配系数，
# [`07_gbm`](07_gbm.ipynb) 根据这些列进行分裂，[`08_tabular_dl`](08_tabular_dl.ipynb) 在隐藏层中混合这些列；
# 它们的区别仅在于可拟合函数的形式。
#
# 潜在因子模型系列从另一处出发。它假设一百只基金沿着少数几个共同方向一起变动，并将特征视为基金**对这些方向
# 的暴露程度**的证据，而非基金收益的证据。它估计的是从特征到暴露的映射，并由所有基金和所有日期共享，因此在整个
# 面板上拟合，而非一次只拟合一个横截面。
#
# 这里声明了五个成员，它们是**一个基线加两组配对模型，而非同一条轴上的五个点**：
#
# | notebook | 模型 | 假设 |
# |---|---|---|
# | [`11a_pca`](11a_pca.ipynb) | 主成分 | 只使用收益面板；不读取特征 |
# | [`11b_ipca`](11b_ipca.ipynb) | 工具变量 PCA | 暴露是特征的**线性**函数 |
# | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 条件自编码器 | 结构相同，但映射由**神经网络**实现 |
# | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 随机贴现因子 | 不作两阶段拆分：直接为横截面定价 |
# | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 监督式自编码器 | 不作两阶段拆分：直接预测收益，只保留瓶颈层 |
#
# `11a` 是比较基准，而不是一个阶梯位置：它不以任何条件变量为条件，因此其余四个条件模型超过它的部分，就是加入
# 条件信息所带来的收益。这里可以使用它，仅因为 ETF 在整个样本期内代表同一只基金，正如 [`11a_pca`](11a_pca.ipynb)
# 所说明的那样——如果面板中的成员不断进入和退出，就无法使用该模型，运行器会拒绝执行。
#
# 第一组配对模型只在一个函数的形式上有所不同，因此值得相互比较。第二组则从两个相反方向打破两阶段结构——一个
# 直接定价，一个直接预测——而 `11e` 是唯一完全不采用该系列核心假设拟合的成员：它保留低维瓶颈层，但不作因子解释。
# 它与 `11c` 并非受控比较，因为两者没有共用网络。
#
# **学习目标**
#
# - 说明该模型系列提出了什么、而直接预测模型没有提出什么。
# - 将分散在多个 notebook 中的模型成员作为一个已声明模型群体来理解。
# - 检查现有 notebook 是否覆盖已声明的菜单。
# - 说明为何共用一个菜单的五个成员不能共用一个模型群体。
#
# **书中参考**：第 14 章第 14.5 至 14.7 节（连接经济学与统计学、条件自编码器、随机贴现因子和监督式自编码器）。
# 第 13 章第 13.3 节介绍 `11a` 发布的收益面板 PCA。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折。
#
# **写入内容**：无。本 notebook 不拟合模型、不登记运行，也不打开留出集。它所指向的五个 notebook 都位于研究边界上，
# 并且各自发布独立的模型群体；第 3 节会从源码中读取这些信息，而不是在此处直接声明。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型系列进行比较。

# %%
"""ETF 潜在因子模型系列的索引与覆盖检查。"""

import ast
import re
from pathlib import Path

import polars as pl
import yaml

from case_studies.research import declared_labels, load_model_configs, open_study
from utils.paths import REPO_ROOT

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-the-declared-menu"></a>
#
# ## 1. 已声明的菜单
#
# `config/training/{label}.yaml` 列出该模型系列在每个标签下的成员，每个已声明标签都包含相同的五个成员。五个执行
# notebook 共同负责拟合并发布这一模型群体。

# %%
declared_labels(study, "latent_factors")

# %%
menu = load_model_configs(study, "latent_factors")
menu

# %% [markdown]
# <a id="2-which-notebook-claims-which-member"></a>
#
# ## 2. 各 notebook 声明负责哪个成员
#
# 菜单说明需要产出什么，但不说明由谁产出。该模型系列分散在五个 notebook 中，每个 notebook 都以自己的模型群体名称
# 发布一个模型，因此二者之间的对应关系保存在各 notebook 中，并在这里读取，而非重新声明。
#
# **若菜单声明了某个成员，却没有 notebook 负责，它就不会发布任何内容，也没有其他检查能发现它**：每个执行 notebook
# 都会将其覆盖的标签与自身声明的行核对，因此没有任何一个能发现从未被 notebook 请求的模型。本单元就是用于检查这种情况。

# %%
# 查找仓库，而不是调用 `get_case_study_dir`。该辅助函数回答“本案例研究从哪里读写数据”，而 `ML4T_OUTPUT_DIR` 会将其
# 重定向到一个隔离根目录——这对标签、特征和运行日志是正确的，但不适用于这里：notebook 属于源码，存放在源码所在位置；
# 如果被重定向，下面的 glob 就找不到任何 notebook，并会报告所有已声明成员都无人负责。
NOTEBOOK_DIR = REPO_ROOT / "case_studies" / "etfs"


def claimed_model(path: Path) -> str:
    """返回潜在因子执行 notebook 发布的模型。

    从 notebook 自身的 `MODEL_NAME` 绑定中读取，而不是使用保存在这里的列表。列表会成为对同一事实的第二次声明，也会
    引入本单元要发现的那类错误：notebook 发生更改后，列表仍会与自身保持一致。
    """
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MODEL_NAME" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{path.name} binds no MODEL_NAME")


notebooks = sorted(NOTEBOOK_DIR.glob("11[a-z]_*.py"))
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
# ## 3. 发布每个模型的成本
#
# 一个成员贡献的预测集数量等于它的标签数乘以检查点数；检查点取决于估计器的训练方式，而非一个共享设置。PCA 和 IPCA
# 会求解至收敛，每折只有一个状态；两种自编码器按声明的训练轮次预算训练，并按声明的间隔保存；随机贴现因子分阶段训练，
# 并在声明的累计轮次列表处保存。
#
# 下方的训练安排从每个估计器自身的配置中读取，因此它就是声明本身，而非其副本。权威计数是每个 notebook 已解析计划中的
# `checkpoints` 列；该值由这些配置字段推导，并在 notebook 开始拟合前打印。

# %%
CONFIG_DIR = REPO_ROOT / "case_studies" / "config"
SCHEDULE_KEYS = ("n_epochs", "checkpoint_interval", "checkpoint_epochs")


def declared_schedule(name: str) -> str:
    """概括估计器配置中声明的检查点安排。"""
    config = yaml.safe_load((CONFIG_DIR / name / f"{name}.yaml").read_text())
    declared = {key: config[key] for key in SCHEDULE_KEYS if key in config}
    return ", ".join(f"{key}={value}" for key, value in declared.items()) or "none declared"


labels = declared_labels(study, "latent_factors")
notebook_for = dict(zip(claims.get_column("config_name"), claims.get_column("notebook")))


def publishes_population(tree: ast.Module) -> bool:
    """判断 notebook 是否调用 `run_model_population`，从而发布模型群体。

    和上面的 `claimed_model` 一样，这里从解析后的源码中遍历判断，而不是按文本模式匹配：这五个 notebook 中有四个在
    注释掉的“运行自定义配置”代码块中包含该调用，因此对文本作子串检查，会把一个实际没有执行该调用的 notebook 判断为是。
    今天得到正确分类，只是因为恰好有一个 notebook 没有那段注释。
    """
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_model_population"
        for node in ast.walk(tree)
    )


def published_population(source: str, tree: ast.Module, name: str) -> str:
    """从 notebook 中读取某个成员所发布的模型群体名称。

    若在此处拼接 `etfs-{name}-validation-v1`，就会为每个已声明成员都生成一个模型群体名称，包括其 notebook 根本没有
    发布模型群体的成员——读者会在登记表中查找这个名称，却找不到。这里改为从生成默认名称的赋值语句中读取。
    """
    if not publishes_population(tree):
        return "none - publishes no population"
    default = re.search(r'population_name = POPULATION_NAME or f"([^"]+)"', source)
    if default is None:
        raise ValueError(f"{notebook_for[name]}.py publishes a population under no readable name")
    return default.group(1).replace("{MODEL_NAME}", name)


def label_coverage(tree: ast.Module) -> str:
    """成员所在 notebook 拟合了多少个已声明标签。

    迁移后的 notebook 会解析已声明菜单，如果缺少其声明的标签就会报错，因此会拟合所有这些标签。未发布模型群体的
    notebook 则使用另一种运行器，只接受一个主标签和一个变体上限；因此它拟合的标签数并非菜单所列，报告时应如实描述，
    而不是给出一个数字。目前没有成员走这条路径；保留这个分支，是因为分类结果从源码读取，而不是在此处声明。
    """
    return str(len(labels)) if publishes_population(tree) else "primary only"


members = sorted(declared_models)
sources = {name: (NOTEBOOK_DIR / f"{notebook_for[name]}.py").read_text() for name in members}
trees = {name: ast.parse(source) for name, source in sources.items()}
pl.DataFrame(
    {
        "config_name": members,
        "labels": [label_coverage(trees[name]) for name in members],
        "schedule declared": [declared_schedule(name) for name in members],
        "population": [published_population(sources[name], trees[name], name) for name in members],
    }
)

# %% [markdown]
# 这就是该模型系列无法发布一个共同模型群体的原因。模型群体是预测身份的不可变列表，而五个成员由五个 notebook 在不同
# 时间拟合；若共用一个名称，先运行的 notebook 要么阻止其他 notebook 发布，要么会先发布一个缺少其他成员的快照。

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 观察要点
#
# **分散在多个 notebook 中的模型系列必须有一个地方检查覆盖情况，这里就是那个地方。**每个执行 notebook 都能判断自己
# 是否拟合了所声明的每个标签；但没有一个能发现菜单中有第六个成员却没有 notebook 负责。第 2 节的检查会从各 notebook
# 源码读取负责关系，而不是从这里维护的列表中读取，因此只在菜单中增加成员而未增加 notebook 会检查失败，增加一个重复声明
# 其他模型的 notebook 也会检查失败。
#
# **五个成员不是一个排名序列。**它们包括一个基线和两组配对模型，值得关注的是每一对内部的比较——第一对比较线性映射
# 与网络映射，第二对比较定价与预测。每个模型还都要与不以任何内容为条件的 `11a` 比较。把五个模型排成一个总顺序会
# 掩盖所有这些信息。
#
# **`11c` 和 `11e` 看起来像第三组配对模型，但并不是。**两者都是神经网络，其中一个施加因子结构，另一个则不施加；
# 但它们在深度、宽度、正则化和学习率上也有差异，因此结果差别无法归因于结构本身。本段就是为了避免把它们误读为受控比较。
#
# **这里不比较模型结果，这是有意为之。**[`13_model_analysis`](13_model_analysis.ipynb) 会在完整模型群体和明确选择规则
# 的基础上，比较五个模型群体彼此之间以及它们与线性、提升和表格模型系列之间的表现。如果在这里进行比较，就会早于
# [`12_causal_dml`](12_causal_dml.ipynb) 的运行；而根据验证集回测 Sharpe 进行选择的步骤位于
# [`14_backtest`](14_backtest.ipynb)，不是依据前面展示的任何排序。

# %% [markdown]
# **下一步**：[`11a_pca`](11a_pca.ipynb) 发布无条件基线，应先阅读它，因为后续四个模型都可用它们新增的内容来描述。

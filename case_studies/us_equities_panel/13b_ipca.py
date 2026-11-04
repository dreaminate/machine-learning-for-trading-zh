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
# <a id="us-equities-panel-loadings-that-depend-on-what-a-stock-is"></a>
#
# # 美国股票面板：让载荷取决于股票本身
#
# [`13a_pca`](13a_pca.ipynb) 为每只股票的每个共同变动拟合了一个**载荷**——表示该股票受到这一变动影响程度的数值——并将其固定在该股票上。由此直接带来两项限制，都不是技术细节。
#
# **按个股拟合的数值，无法代表从未见过的股票。** 在一个三十年间不断有股票上市、退市的面板中，这会排除股票池中相当一部分股票。
#
# **按个股拟合的数值，也不会随股票本身变化。** 一家公司十年前规模小、估值低，如今规模大、估值高，但整个训练窗口都沿用当时拟合出的载荷。
#
# **工具变量主成分分析改为将载荷建模为股票可观测特征的函数。** 它不再为每只股票单独拟合数值，而是拟合一套在整个面板共享的“特征→载荷”映射。这样，即使某只股票从未出现，也能根据其特征计算载荷；若股票特征发生变化，载荷也会随之变化，而无需重新拟合。
#
# **这种做法以一个假设为代价。** 特征到载荷的映射对所有股票相同，并且在训练窗口内保持不变，因此该方法假设股票特征与其收益变动方式之间的关系稳定且普遍适用。若这一点不成立——例如某个特征在一个十年和另一个十年代表不同含义——那么基于特征条件化的载荷会产生错误，而无条件化的载荷不会受到同样影响。
#
# **所有参数都只用训练行拟合**，包括特征到载荷的映射；理由与 [`13a_pca`](13a_pca.ipynb) 相同：若用全样本估计该关系，估计时就会部分使用之后要预测的收益。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说出按个股拟合载荷的两项局限，并说明为何在成员和公司特征都会变化的面板上，两者都构成问题。
# - 解释载荷作为特征函数与固定在某只股票上的数值有何区别。
# - 说明特征条件化模型为此需要作出什么假设，并描述一种令人担忧的情形。
# - 解释为什么必须在训练窗口内估计该映射。
#
# **教材对应内容**：第 13 章。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，
# [`02_labels`](02_labels.ipynb) 已写出标签，且 [`05_evaluation`](05_evaluation.ipynb) 已确定走步式折。
#
# **写出内容**：每个标签写出一条训练运行和一套完整的验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并按标签冻结在独立名称下。[`13_latent_factors`](13_latent_factors.ipynb) 为这些结果编制索引，[`15_model_analysis`](15_model_analysis.ipynb) 会将其与其他模型族比较，[`16_backtest`](16_backtest.ipynb) 会回测每个结果。**选择在后续笔记本中进行，而非本笔记本。**

# %%
"""通过共享研究接口生成 IPCA 的验证预测。"""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
    candidate_set_supersedes,
    open_study,
    plan_models,
    run_model_population,
    supersedes_for_run,
)
from utils.modeling import ConfigError, load_configs
from utils.paths import get_case_study_dir
from utils.style import FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
LABELS = []
OVERRIDES = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_FOLD_IDS = []
PREVIEW_N_FACTORS = 0
PREVIEW_MAX_ITER = 0

# %% [markdown]
# <a id="1-which-labels-and-how-many-factors"></a>
#
# ## 1. 选择哪些标签，以及使用多少因子
#
# 本次运行可传入哪些设置？各设置的作用如下：
#
# - **`LABELS`** 为空时，会拟合训练菜单 `config/training/{label}.yaml` 中声明了潜在因子模型的每个标签；在本案例中只有主标签。指定子集时则只拟合这些标签。
# - **因子数**是提取的共同变动数量。它从 `case_studies/config/ipca/ipca.yaml` 中的预设读取，而不在此处设置，因此修改和查看都只有一个位置。因子数是声明值，不会通过搜索选择；这一设计有后果：因子太少会迫使彼此不同的共同变动挤在同一方向上，因子太多则会让后面的因子拟合不会在样本外重复的噪声。本案例研究不调节该数量，因此这里的结果不能证明声明的数量是正确的，只能说明该数量带来了什么。
# - **`OVERRIDES`** 用于修改解析后的模型参数。覆盖参数会改变训练身份，因此覆盖参数的运行会在已发布记录旁登记，而不会替换原记录。
# - **`EXECUTION_TIER`** 可设为 `canonical` 或 `preview`。规范运行会在每折上对完整面板进行拟合；预览运行必须声明缩减，且缩减会写入结果身份，因此不能与规范结果比较，也不能用于留出期决策。
# - **`PREVIEW_FOLD_IDS`** 和 **`PREVIEW_MAX_SYMBOLS`** 是预览运行可声明的缩减项。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
# 这里说的“已发布标签”是指菜单声明了潜在因子模型的标签，并非案例研究声明的所有标签；
# 两者并不相同：`config/training/{label}.yaml` 只在
# 主标签上声明了 `latent_factors`，因此规范运行只拟合该标签，发布的总体也恰好
# 只包含已声明的内容。若此处读取更宽泛的标签列表，所有规范运行都会缩小自己的范围，
# 并在下方守卫处失去发布总体的资格。


def declares_latent_factors(label: str) -> bool:
    # 若某标签菜单中没有该模型族，`load_configs` 会抛出异常，而不是返回空列表；
    # 因此应从异常读取该模型族缺失的信息。
    try:
        return bool(load_configs(CASE_STUDY_ID, label, family="latent_factors"))
    except ConfigError:
        return False


published_labels = [
    label
    for label in [setup["labels"]["primary"], *setup["labels"].get("variants", [])]
    if declares_latent_factors(label)
]
if not published_labels:
    raise ValueError("no label in this case study declares a latent_factors model")
selected_labels = list(LABELS) if LABELS else published_labels
unknown_labels = sorted(set(selected_labels) - set(published_labels))
if unknown_labels:
    raise ValueError(f"Unknown labels: {unknown_labels}")
if len(selected_labels) != len(set(selected_labels)):
    raise ValueError("LABELS contains duplicates")

declared_factors = set()
for label in selected_labels:
    configured = {
        config["config_name"]: config
        for config in load_configs(CASE_STUDY_ID, label, family="latent_factors")
    }
    if "ipca" not in configured:
        raise ValueError(f"IPCA is not configured for {label}")
    declared_factors.add(int(configured["ipca"]["params"]["n_factors"]))
# 只声明一次，并从预设读取，而不在此重复声明。若在此另行写入因子数，就会增加第二个
# 声明，它可能与预设不一致，且预设也就失去了决定参数的作用。
if len(declared_factors) != 1:
    raise ValueError(f"the selected labels declare different factor counts: {declared_factors}")
N_FACTORS = declared_factors.pop()

label_menu = pl.DataFrame(
    {
        "label": published_labels,
        "selected": [label in selected_labels for label in published_labels],
        "n_factors": [N_FACTORS] * len(published_labels),
    }
)
label_menu

# %% [markdown]
# 若缩小了标签范围或覆盖了参数，得到的预测就会不同于规范名称所代表的预测。若仍以该名称发布，就会导致同一名称在不同时点指代不同的成员集合。因此，下方守卫要求这类运行指定自己的总体名称；出于同样原因，第 6 节的冻结集合名称也不会发布给它。

# %%
is_published_population = (
    EXECUTION_TIER == "canonical" and selected_labels == published_labels and not OVERRIDES
)
if EXECUTION_TIER == "canonical" and not is_published_population and not POPULATION_NAME:
    raise ValueError(
        "this run narrows the declared labels or overrides a parameter, so it cannot publish the "
        "canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 两个执行层级都会通过 `open_study` 解析研究对象。该函数就地读取标签和特征，只将写入重定向到其他位置，因此预览运行与规范运行评分所用的输入相同，也无法覆盖规范结果。预览运行必须指定写入工作区；规范运行则让 `WORKSPACE` 保持为空，并在案例研究自身的路径中重新生成产物。

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_FOLD_IDS:
    preview_reductions["folds"] = [int(fold) for fold in PREVIEW_FOLD_IDS]
if PREVIEW_N_FACTORS:
    preview_reductions["n_factors"] = int(PREVIEW_N_FACTORS)
if PREVIEW_MAX_ITER:
    preview_reductions["max_iter"] = int(PREVIEW_MAX_ITER)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 每个标签对应一个请求。**请求**是绑定到某个标签和执行层级的声明，并已解析其覆盖参数；请求本身不包含数据，因此在加载任何数据之前就可以检查下表。
#
# 不同标签分别建立请求，而不是共享一次拟合，因为标签决定哪些行可评分以及预测周期。拟合一次再用不同方式评分，会让每个标签共用一个估计结果，其中可能包含只有某个标签能够看到的行。此处只有 `fwd_ret_1d` 声明了潜在因子模型，因此本次运行只创建一个请求。

# %%
requests = tuple(
    study.model(
        family="latent_factors",
        label=label,
        config_name="ipca",
        # 预设提供因子数；若此处传入其他值，就会覆盖预设值，这正是
        # OVERRIDES 的用途，也正是此类运行不能发布的原因。
        overrides=dict(OVERRIDES),
        execution_tier=EXECUTION_TIER,
        preview_reductions=preview_reductions,
        notebook="13b_ipca",
    )
    for label in selected_labels
)

request_table = pl.DataFrame(
    {
        "family": [request.family for request in requests],
        "label": [request.label for request in requests],
        "config_name": [request.config_name for request in requests],
        "overrides": [str(request.overrides) for request in requests],
        "execution_tier": [request.execution_tier.value for request in requests],
        "preview_reductions": [str(request.preview_reductions) for request in requests],
    }
)
request_table

# %% [markdown]
# <a id="3-planning-then-fitting"></a>
#
# ## 3. 先规划，再拟合
#
# **规划会在任何拟合开始前解析全部身份标识**，并将其清单写成总体；运行必须将所有成员全部填满。这样，成员不全的运行会明确表现为失败，而不是一次规模较小的实验。
#
# 规划器会在拟合前解析每个标签对应的训练身份和检查点身份，并首先写下规范检查点总体。IPCA 拟合本身是迭代的：因子和特征映射交替估计，直到它们不再变化。每折都会记录是否收敛；这说明估计是否稳定，而不说明找到的映射是否有用。
#
# 之后，每折只用该折训练期的数据拟合 IPCA。运行器会验证收敛状态，保存拟合后的因子状态，并在接受缓存结果前，依据这些产物重建每个已登记的预测集。

# %%
plan = plan_models(study, requests=requests)

planned_population = pl.DataFrame(
    {
        "label": [member.label for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)
planned_population

# %% [markdown]
# `run_model_population` 接收计划，先写入总体，再拟合所有成员，最后检查实际产出是否与声明一致。两个执行层级共用这次调用：规范运行会登记一个不可变总体，供后续笔记本绑定；预览运行的声明会先经核验，再随其工作区一起丢弃，因此此处无需让其他笔记本按执行层级分支决定发布什么。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替代的总体哈希。总体是一组预测身份；任何训练身份变化——包括预设变化和菜单变化——都会在同一名称下产生不同总体，注册表会要求说明它替代的是哪个快照，否则拒绝写入。留空适用于首次运行和读者的干净克隆；`supersedes_for_run` 会在提供已声明的哈希会遭拒的情况下将其省略。

# %%
population_name = POPULATION_NAME or "us-equities-ipca-checkpoints-v1"
execution, official_population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

print(f"population {official_population.name}: {len(official_population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-was-actually-fitted"></a>
#
# ## 4. 实际拟合的内容
#
# 下表列出完整解析后的规格，包括上文没有重申的默认值：因子数、特征数、折数和交叉验证身份。读者据此核对结果；训练哈希也依据此规格计算。因此，哈希相同的两行是在相同声明下拟合的，哈希不同的两行则不是。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    resolved_rows.append(
        {
            "label": spec["label"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
            "n_factors": computation["model"]["n_factors"],
            "max_iter": computation["model"]["params"]["max_iter"],
            "fold_workers": computation["runtime"]["fold_workers"],
            "training_hash": run.training.hash,
        }
    )

resolved_table = pl.DataFrame(resolved_rows).sort("label")
resolved_table

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 结果
#
# 每个标签各占一行，包含一套完整的验证预测，并保留生成它的训练运行哈希和预测内容哈希，因此每行都能追溯到确切的拟合状态。
#
# 覆盖率按精确值而非近似值检查：因子模型会为载荷覆盖的每个股票-日期重构预测，因此若有缺失，说明某只股票或某个交易日无法被重构，而不是舍入误差。

# %% tags=["results"]
catalog_columns = [
    "family",
    "config_name",
    "label",
    "split",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "ic_mean",
    "training_hash",
    "prediction_hash",
]
catalog_rows = execution.catalog_rows.select(
    column for column in catalog_columns if column in execution.catalog_rows.columns
).sort("label", "checkpoint_value", "prediction_hash")
catalog_rows

# %%
coverage_rows = []
for run in execution.runs:
    if not run.training.complete:
        raise RuntimeError(f"Incomplete training result: {run.training.hash}")
    for prediction in run.predictions:
        coverage = prediction.coverage()
        if not prediction.complete or coverage is None or coverage["status"] != "complete":
            raise RuntimeError(f"Incomplete prediction result: {prediction.hash}")
        coverage_rows.append(
            {
                "label": run.training.spec()["label"],
                "training_hash": run.training.hash,
                "prediction_hash": prediction.hash,
                "coverage_status": coverage["status"],
                "expected_rows": coverage["n_expected"],
                "actual_rows": coverage["n_actual"],
                "training_artifacts": len(run.training.artifacts()),
                "prediction_artifacts": len(prediction.artifacts()),
            }
        )

coverage_table = pl.DataFrame(coverage_rows).sort("label", "prediction_hash")
coverage_table

# %%
execution_diagnostics = pl.DataFrame(execution.diagnostics)
execution_diagnostics

# %% [markdown]
# <a id="how-the-ranking-held-across-the-walk-forward-folds"></a>
#
# ### 走步式折间的排序表现
#
# 上方的主要信息系数是跨折平均值，但平均值并不能说明各折是否一致。每折代表市场的不同一年，报价股票集合也不同；因此因子模型可能只在部分折上能较好地排列横截面，而在其他折上表现很差，最终仍得到看起来不错的均值。
#
# 逐折数值从注册表读取，而非从原始预测值重新计算：每折的信息系数会和预测集一起登记，因此查询即可读取，无需加载七百万行数据框。此处载荷是个股特征的函数，而不是按个股独立拟合；因此应优先检查横截面与训练窗口差异较大的折。

# %%
fold_rows = []
for run in execution.runs:
    run_label = run.training.spec()["label"]
    for prediction in run.predictions:
        fold_rows.append(prediction.folds().with_columns(label=pl.lit(run_label)))
folds_frame = pl.concat(fold_rows, how="vertical_relaxed").sort("label", "fold_id")

fold_labels = folds_frame.get_column("label").unique(maintain_order=True).to_list()
# `ml4t_palette` 会返回指定数量的颜色列表，因此只调用一次，再按索引取用。
palette = ml4t_palette(len(fold_labels), categorical=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for index, fold_label in enumerate(fold_labels):
    series = folds_frame.filter(pl.col("label") == fold_label)
    ax.plot(
        series.get_column("fold_id"),
        series.get_column("ic"),
        marker="o",
        markersize=4,
        lw=1.4,
        color=palette[index],
        label=fold_label,
    )
zero_line(ax)
ax.set_xlabel("Walk-forward fold")
ax.set_ylabel("Mean validation IC")
ax.legend(fontsize=8, frameon=False)
add_message_title(
    ax,
    "Mean validation IC by walk-forward fold",
    subtitle="One line per declared label, over the folds the evaluation stage established",
)
# 替代文本应统计落在零值以上的折数，而不是预先断言：该数量是图表中的事实；
# 若曲线并不稳定却将其描述为稳定，就会被数据推翻。
_signs = (
    folds_frame.group_by("label").agg(above=(pl.col("ic") > 0).sum(), total=pl.len()).sort("label")
)
_sign_text = " and ".join(
    f"{row['above']} of {row['total']} for {row['label']}" for row in _signs.iter_rows(named=True)
)
show_with_alt(
    fig,
    "A line chart of mean validation information coefficient against walk-forward fold, one line "
    "per declared label, with a dashed line at zero. Counted from the underlying frame, the folds "
    f"whose information coefficient is above zero are {_sign_text}.",
)

# %% [markdown]
# <a id="6-naming-the-sets-the-later-notebooks-open"></a>
#
# ## 6. 命名后续笔记本要读取的集合
#
# 每个标签冻结一个具名集合，供后续笔记本读取。只有未缩小范围的规范运行会发布集合；一个名称不能先后指代不同的成员集合，因此覆盖参数、缩小标签范围或使用预览层级运行时，运行仍会保留其记录，但不会发布任何名称。
#
# 每个标签有两个名称，和其他模型笔记本发布的名称一致：**完整集合**由 [`16_backtest`](16_backtest.ipynb) 逐成员回测；**有界诊断集合**供 [`15_model_analysis`](15_model_analysis.ipynb) 读取原始预测值。本模型族只声明一个配置，且每个配置只拟合一次、不生成多个检查点，因此两个名称所指的都是同一个成员，诊断集合无需再缩小。两个名称仍会同时发布，以便下游用统一方式打开所有模型族；注册表只存储一套集合，并将两个名称都绑定到它。

# %% tags=["results"]
set_rows = []
if is_published_population:
    for selected_label in selected_labels:
        label_name = selected_label.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == selected_label)
        full_set_name = f"us-equities-{label_name}-ipca-v1"
        full_set = study.predictions.freeze(
            label_rows,
            name=full_set_name,
            supersedes=candidate_set_supersedes(
                study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
            ),
        )
        diagnostic_set_name = f"us-equities-{label_name}-ipca-diagnostics-v1"
        diagnostic_set = study.predictions.freeze(
            label_rows,
            name=diagnostic_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=diagnostic_set_name,
                declared=SUPERSEDES_SETS.get(diagnostic_set_name, ""),
            ),
        )
        set_rows.extend(
            [
                {
                    "role": "backtest population",
                    "set_name": full_set.name,
                    "members": len(full_set.members),
                },
                {
                    "role": "bounded diagnostics",
                    "set_name": diagnostic_set.name,
                    "members": len(diagnostic_set.members),
                },
            ]
        )
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# `15_model_analysis` 会按标签重新读取两个名称：完整集合用于确认运行填满了承诺的所有成员，诊断集合则用于读取原始预测值。`16_backtest` 会将完整集合目录中的每一行直接交给共享回测运行器。这里的指标和回测指标都不负责选择配置或检查点；选择依据是 `16_backtest` 中的验证集回测夏普比率。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **应将本模型与 [`13a_pca`](13a_pca.ipynb) 对照，而不是单独看。** 两者从同一面板、相同折中提取相同数量的因子，区别仅在于载荷是按股票拟合，还是根据股票特征计算。因此，二者比较所衡量的只有这一差异。
#
# **特征信息决定了模型表现，因此声明了哪些特征很重要。** 特征集中没有的变量无法影响载荷；若某个特征存在但数据陈旧，也会错误地影响载荷。在本案例研究中，该模型对第 03 阶段选择计算哪些特征最为敏感。
#
# **收敛检查不等于效果检查。** 拟合过程在因子和特征映射之间交替迭代，直到二者不再变化；若某折始终未收敛，运行器会拒绝该折的结果，而不会将其报告。因此，这里看到的结果都已收敛，但这只说明估计稳定，并不说明找到的映射正确。
#
# **已知局限。** 因子数是预先声明的，而非通过搜索确定。特征到载荷的映射假设在所有股票间都相同，并在训练窗口内保持固定；这是整个方法依赖的假设，本笔记本没有检验它。到案例研究运行至本笔记本时，这里的每个数值都已经基于验证折被反复查看过。

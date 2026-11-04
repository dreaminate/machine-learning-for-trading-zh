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
# <a id="us-equities-panel-a-different-question---does-momentum-cause-the-return-or-predict-it"></a>
#
# # 美国股票面板：动量收益是导致收益，还是仅能预测收益？
#
# 此前每本笔记本都在回答预测问题：根据今天已知的股票信息，之后会有怎样的收益？若模型能很好地回答这个问题，它就发现了一种关联；交易只需要关联。但若要据此采取其他行动，仅有这种关联还不够。
#
# 本笔记本提出另一个问题：**处理变量会改变结果，还是有其他因素同时推动二者？** 此处的处理变量是 `past_ret_12m_skip`——剔除最近一个月后的过去一年收益，即标准动量指标；结果变量是未来收益。动量能预测收益，这一点在此前的面板分析中一直成立。它是否*导致*收益则是另一项主张；两者的区别很重要，因为预测关系可能只是某个同时影响两个变量的因素所造成的表象。
#
# **这种共同影响因素称为混杂变量**，本案例研究声明了三项：近期波动率、非流动性排名和成交量比率。这些因素都有可能同时影响股票过去一年的收益和下一期收益；若不处理它们，其影响就会被归到动量上。
#
# **双重机器学习可以在不假设关系形式的情况下移除这些影响。** 它分两步进行。第一步，用两个模型分别根据混杂变量预测结果变量、预测处理变量——它们称为**辅助模型**，因为我们并不关心其预测值；拟合它们是为了将其影响扣除。第二步，根据两个模型的残差估计处理效应：将混杂变量未能解释的结果部分，对混杂变量未能解释的处理部分作回归。这样，在估计效应前，混杂变量能够解释的部分就已从两侧移除。
#
# **“双重”正是机器学习在此适用的原因。** 灵活模型拟合混杂变量时会产生误差，这些误差会留在模型未能解释的部分中。对两侧都做残差化，再根据两条残差序列估计处理效应，能在一阶上抵消这种泄漏；若只对一侧残差化、另一侧仍使用原始值进行回归，则无法做到这一点。
#
# **辅助模型采用走步式拟合并设置禁运期**，与本案例研究中的预测模型相同。若混杂变量模型在全样本上拟合，就会移除一部分从未来学到的信息，之后估计的处理效应也会继承这部分信息。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明针对同一对变量提出预测主张和因果主张有何区别，以及回测需要哪一种。
# - 说明什么是混杂变量，以及遗漏混杂变量会如何影响效应估计。
# - 描述双重机器学习的两个步骤，以及每次残差化各自移除了什么。
# - 说明辅助模型为何必须采用走步式拟合，以及全样本拟合会泄漏什么。
# - 列出该估计依赖的三个假设，并说明为何小 p 值无法证明其中任何一个。
# - 解释置换反驳检验能够排除什么、不能排除什么。
#
# **教材对应内容**：第 15 章第 15.6 节（跨数据集因果证据）。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，且 [`02_labels`](02_labels.ipynb) 已写出结果标签。
#
# **写出内容**：在 `run_log/registry.db` 中写入一项因果结果。[`15_model_analysis`](15_model_analysis.ipynb) 会在独立部分读取它。该结果不会与预测分数并列，也不会进入预测集，因为它回答的是不同问题，且不是一个排序指标。

# %%
"""通过共享研究接口估计已配置的因果效应。"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import causal_supersedes, open_study
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="what-this-estimate-rests-on-and-what-it-cannot-establish"></a>
#
# ## 该估计依赖什么，又不能证明什么
#
# 因果主张依赖三个假设，而它们都无法仅凭数据检验：
#
# - **不存在未观测混杂变量。** 所有同时影响处理变量和结果变量的因素都在声明列表中。若遗漏其中一个，它的影响仍会被归到动量上，而输出不会指出这一点。
# - **重叠性。** 对实际出现的每种混杂变量取值组合，都能找到覆盖处理变量取值范围的股票。若某些组合下没有这样的覆盖，相关位置的效应只能外推，而非由数据估计。
# - **不存在干扰。** 一只股票的处理不会改变另一只股票的结果。在同一个市场运行的横截面策略中，这是三个假设里最难让人信服的一个：资金流入动量股票，恰好可能是某只股票的过去收益影响另一只股票未来收益的渠道。
#
# **另外还计算了两项有时会被误当作上述假设检验的指标。** 不确定性区间根据序列相关性作了校正，因为重叠的未来收益不是独立观测；未校正的区间会过窄。另一个是**反驳检验**：在每只股票内部按区块置换处理变量并重新估计，检查破坏处理变量真实时间关系后出现同等规模效应的频率。置换区块而非单行，是为了保留检验所针对的序列相关性；逐行置换会破坏这种相关性，产生一个看似反驳、实则不成立的 p 值。
#
# **这两项都检验估计器，而非假设。** 小 p 值说明在置换零假设下，该效应不太可能出现；它不能说明是否遗漏了混杂变量。反驳检验同样做不到，因为遗漏变量也没有进入置换过程。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = ""
CONFIG_NAME = "dml"
NUISANCE_OVERRIDES = {}
EXECUTION_TIER = "canonical"
# 工作区为空时，本次运行会将结果写入案例研究自身的存储位置，这是规范
# 生产运行所需的方式。若指定其他值，无论执行层级如何，运行结果都会写入
# 指定位置，这也可用于全规模演练，同时不会影响已发布的
# 结果。
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_MAX_SAMPLES = 0
PREVIEW_N_FOLDS = 0
PREVIEW_N_PLACEBO = 0
SUPERSEDES_CAUSAL: str = ""

# %% [markdown]
# <a id="configure-the-estimand-and-execution"></a>
#
# ## 配置估计目标与执行方式
#
# 处理变量和完整混杂变量列表都在 `config/setup.yaml` 中定义；结果变量是此处选择的标签。`CONFIG_NAME` 选择一个已发布的 DML 配置。`NUISANCE_OVERRIDES` 用于修改经过验证的 `HistGradientBoostingRegressor` 参数，而无需重复写入其余默认值。
#
# 规范执行使用完整的留出期前数据总体。若要进行缩减版流程检查，必须将 `EXECUTION_TIER = 'preview'`，并至少声明一项缩减。预览缩减会成为不可变身份的一部分，因此不能用于规范比较或结论。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

published_configs = load_configs(CASE_STUDY_ID, label, family="causal_dml")
published_names = [str(config["config_name"]) for config in published_configs]
if CONFIG_NAME not in published_names:
    raise ValueError(f"Unknown DML configuration: {CONFIG_NAME!r}")

causal_config = setup.get("causal") or {}
treatment = causal_config.get("treatment")
confounders = list(causal_config.get("confounders") or [])
if not treatment:
    raise ValueError("config/setup.yaml must declare causal.treatment")
if not confounders:
    raise ValueError("config/setup.yaml must declare at least one causal.confounder")

config_menu = pl.DataFrame(
    {
        "config_name": published_names,
        "selected": [name == CONFIG_NAME for name in published_names],
        "treatment": [str(treatment)] * len(published_names),
        "outcome": [label] * len(published_names),
    }
)
config_menu

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_MAX_SAMPLES:
    preview_reductions["max_samples"] = int(PREVIEW_MAX_SAMPLES)
if PREVIEW_N_FOLDS:
    preview_reductions["n_folds"] = int(PREVIEW_N_FOLDS)
if PREVIEW_N_PLACEBO:
    preview_reductions["n_placebo"] = int(PREVIEW_N_PLACEBO)

# 两个执行层级都通过 `open_study` 解析研究对象。它会就地读取标签和特征，
# 只重定向写入，因此预览运行与规范运行使用相同输入，也无法覆盖
# 规范结果。
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if preview_reductions:
        raise ValueError("Canonical execution cannot declare preview reductions")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if not preview_reductions:
        raise ValueError("Preview execution requires at least one declared reduction")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError("EXECUTION_TIER must be 'canonical' or 'preview'")

request = study.causal(
    method="dml",
    label=label,
    config_name=CONFIG_NAME,
    overrides={"nuisance_params": dict(NUISANCE_OVERRIDES)} if NUISANCE_OVERRIDES else {},
    execution_tier=EXECUTION_TIER,
    preview_reductions=preview_reductions,
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, label, labels=[label], execution_tier=EXECUTION_TIER
    ),
)
resolved = request.resolve()

# %% [markdown]
# <a id="inspect-the-resolved-request"></a>
#
# ## 检查解析后的请求
#
# 若最终产物中缺少处理变量或任何已配置的混杂变量，解析阶段会在拟合前失败。下表列出本次运行实际要估计的内容：解析出的处理变量和混杂变量列表、用于估计的数据总体与时间设计、辅助估计器及其拟合参数，以及为全部内容生成的身份哈希。

# %% tags=["results"]
spec = resolved.spec
computation = spec["computation"]
feature_artifacts = computation["feature_artifacts"]
artifact_names = (
    sorted(feature_artifacts)
    if isinstance(feature_artifacts, dict)
    else [str(item) for item in feature_artifacts]
)
resolved_table = pl.DataFrame(
    [
        {
            "config_name": spec["config_name"],
            "label": spec["label"],
            "treatment": computation["estimand"]["treatment"],
            "confounders": computation["estimand"]["confounders"],
            "nuisance_estimator": computation["model"]["class"].rsplit(".", 1)[-1],
            "nuisance_params": computation["model"]["nuisance_params"],
            "feature_artifacts": artifact_names,
            "features": len(computation["feature_names"]),
            "analysis_rows": computation["analysis_population"]["n_rows"],
            "decision_times": computation["analysis_population"]["n_timestamps"],
            "folds": computation["cv"]["n_folds"],
            "placebos": computation["refutation"]["n_placebo"],
            "execution_tier": spec["execution_tier"],
            "causal_hash": resolved.identity,
        }
    ]
)
resolved_table

# %% [markdown]
# <a id="execute-and-validate-the-result"></a>
#
# ## 执行并验证结果
#
# 只有效应估计和 HAC 标准误都有限，结果才会登记；因此，下表中的行表示有效估计，而非仅仅尝试过一次。
#
# 其中两列正是该方法要比较的内容。**`naive_effect`** 是带截距、未移除任何因素时，用未来收益对动量作回归得到的斜率；它使用第二阶段完全相同的行，因此两项估计来自同一组样本。**`confounding_bias_pct`** 是二者的差，即 `naive_effect` 减去 `dml_effect`，再除以调整后效应绝对值并转成百分比。它衡量三项已声明混杂变量解释了多少效应，相对于移除这些影响后仍剩下多少。数值较大表示这些混杂变量影响显著，但不能说明是否还遗漏了第四项混杂变量。

# %%
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"Incomplete causal result: {result.hash}")
if result.hash != resolved.identity:
    raise RuntimeError("Causal result identity differs from the resolved request")
if result.execution_tier != EXECUTION_TIER:
    raise RuntimeError("Causal result execution tier differs from the request")

# %% tags=["results"]
result_table = pl.DataFrame(
    [
        {
            "causal_hash": result.hash,
            "observations": result.metrics["n_obs"],
            "dml_effect": result.metrics["dml_effect"],
            "hac_standard_error": result.metrics["dml_se_hac"],
            "hac_p_value": result.metrics["p_value_hac"],
            "naive_effect": result.metrics["naive_effect"],
            "confounding_bias_pct": result.metrics["confounding_bias_pct"],
            "refutation_p_value": result.metrics["refutation_p"],
            "complete": result.complete,
            "execution_tier": result.execution_tier,
        }
    ]
)
result_table

# %% [markdown]
# <a id="what-the-permuted-treatments-produced"></a>
#
# ### 置换处理变量后得到的结果
#
# 上方的反驳检验 p 值是从下方分布中读取的一个数。每次抽样都会重新进行完整估计，并在每只股票内部按区块置换处理变量；因此，这些抽样结果展示了在处理变量真实时间关系被破坏、其他内容——混杂变量、折和辅助模型——均保持不变时，估计器会得到什么结果。
#
# **图中是 HAC t 统计量，而非效应值。** 置换处理变量会使它与控制变量脱离，因此第一阶段无法再预测处理变量，其残差保留了几乎全部方差；该方差是第二阶段效应估计的分母。在效应值尺度上，每个安慰剂结果都除以比观测效应更大的分母，因此安慰剂分布会比它所代表的零假设分布更窄，而且总是朝着让反驳检验看起来通过的方向偏移。将每次抽样的效应除以其自身标准误即可抵消这一影响。
#
# 应观察的是观测 t 统计量相对于抽样分布主体的位置。若它远在尾部，就说明该大小的统计量并非这种构造本身经常产生；若落在分布主体内，则说明构造本身可以产生这样的结果。不要把分布宽度理解为估计精度：无论样本大小如何，t 统计量的置换分布都接近单位尺度；这是置换检验应有的校准，不代表该因果估计有多精确。

# %% tags=["results"]
# 置换抽样按 t 统计量读取，这也是上方 p 值所用的尺度。若改看效应值尺度，
# 置换分布就不是表面上所代表的零假设分布：
# 置换后的处理变量不再能由混杂变量预测，因此其残差保留了几乎全部方差，
# 第二阶段会除以更大的数值，所有安慰剂效应都会被
# 拉向零，不论真实效应是否存在。用每次抽样各自的标准误作除数
# 可以消除这一问题；这也是下方计数能够与旁边 p 值
# 对照的原因。
placebo_t_stats = [float(value) for value in result.metrics.get("placebo_t_stats") or []]
if not placebo_t_stats:
    raise RuntimeError(
        "the causal result registered no placebo t-statistics, so the refutation p-value "
        "above has nothing behind it on the scale it was computed on"
    )
observed_t = float(result.metrics["dml_effect"]) / float(result.metrics["dml_se_hac"])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(placebo_t_stats, bins=25, color=COLORS["recede"], edgecolor="none")
ax.axvline(observed_t, color=COLORS["blue"], lw=1.6)
ax.set_xlabel("HAC t-statistic")
ax.set_ylabel("Permuted draws")
add_message_title(
    ax,
    "t-statistic estimated from block-permuted treatments",
    subtitle="Block-permuted refits, with the observed t-statistic marked",
)
# 替代文本应统计并报告实际情况，而非预先断言。观测效应是否极端是核心
# 问题，因此应根据抽样结果读取，而不是预先描述。
_more_extreme = sum(abs(value) >= abs(observed_t) for value in placebo_t_stats)
show_with_alt(
    fig,
    "A histogram of the HAC t-statistic estimated from block-permuted treatments, with a vertical "
    "line at the t-statistic estimated from the real one. Counted from the draws, "
    f"{_more_extreme} of {len(placebo_t_stats)} permutations produced a t-statistic at least as "
    "large in absolute value as the observed one.",
)

# %% [markdown]
# <a id="downstream-handoff"></a>
#
# ## 下游交接
#
# [`15_model_analysis`](15_model_analysis.ipynb) 会在预测结果之外单独读取这项结果，因为它回答的是不同的问题，不能与预测分数并列排序。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **估计效果取决于混杂变量列表，而列表是研究者的判断。** 此处声明三项变量，是因为它们都可能同时影响股票过去一年的收益和下一期收益。若遗漏了研究者未曾想到的第四项变量，其影响就会被混入动量的效应估计中，而本笔记本的所有诊断仍可能通过。
#
# **因果估计不是交易信号。** 它不是股票横截面的排名，也不生成预测，因此无法据此回测。这就是为什么它会单独登记，并在 [`15_model_analysis`](15_model_analysis.ipynb) 中单独读取，而不是与预测结果并列。
#
# **有意义的结果未必是较大的因果效应。** 控制混杂变量后，预测关系仍然存在，因果估计却接近零，这两种结果都提供信息：前者说明动量包含三项混杂变量之外的信息；后者说明预测关联可能由这些混杂变量解释。
#
# **已知局限。** 上述三个假设都没有通过此处的任何计算得到验证；在单一市场中，资金流入动量股票可能在股票之间传递影响，因此无干扰假设确实值得怀疑。估计仅使用开发样本。此外，一个处理变量、一个结果变量和一组混杂变量只构成一种规格；本笔记本没有探查更换其中任何一项合理设定后估计会如何变化。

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
# <a id="what-the-fitted-models-can-and-cannot-tell-you-about-funding"></a>
#
# # 拟合模型能告诉你、以及不能告诉你的资金费率信息
#
# 第 06 至第 11 个 notebook 分别拟合了一个模型系列并发布验证预测。本 notebook 会将它们合并分析，询问这些结果说明了什么——同样重要的是，它们不能说明什么。
#
# **此处使用三种指标，均不用于选择模型。**
#
# **信息系数**是每次结算时预测与随后实现收益之间的秩相关，再对各结算时点取平均。它衡量模型是否正确排列了永续合约，但不衡量合约之间的距离：若模型排序完全正确、最高与最低只差一个基点，其评分与二者相差一个百分点时相同。
#
# **AUC** 用于两个方向标签，而非收益标签。它表示随机选取一对合约时，模型评分较高的合约随后上涨、评分较低的合约随后未上涨的概率。随机猜测的 AUC 为 0.5。它同样衡量排序，因此不反映概率校准：只要排序正确，即使模型给出的概率都接近 0.5，也可能得到较高 AUC。
#
# **Log loss** 会将概率作为概率本身来评估。与犹豫相比，它会更严厉地惩罚对错误方向的过度自信。因此，模型可能因排序更好而提高 AUC，同时因变得过度自信而使 log loss 恶化。
#
# **为什么这些指标都不用于选择策略。**它们都孤立测量信号在已评分结算时点的表现，未涉及仓位规模、持有永续合约所需资金或交易成本。IC 最高的模型可能在计入资金费率和换手后输给排名更低的模型；在本案例研究中，还可能因永续合约特有的原因而落后：结算时由持仓者支付资金费率，因此频繁反转的信号会反复支付资金费率。故模型选择在 [`13_backtest`](13_backtest.ipynb) 及之后进行，依据验证回测 Sharpe。此处数值用于理解拟合结果。
#
# **每个检查点都保留为一行。**深度学习模型系列每 25 个 epoch 保存一次权重，因此每个配置会以八个可评分模型的形式进入此处，而非只保留一个模型。它们不会按配置折叠为最佳检查点：查看结果后再为每个模型系列挑选最佳 epoch 并比较，属于事后选择；验证集上胜出的 epoch 并非读者可以预先指定的检查点。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明 IC、AUC 和 log loss 各自衡量什么，并举例说明某个模型可能在一项指标上表现好、在另一项上表现差。
# - 解释为何排序指标不能决定交易配置，以及永续合约资金费率如何特别加大这一差距。
# - 阅读保留全部检查点的分布图，并说明按模型系列只保留最佳值为何会偏袒保存次数较多的系列。
# - 说明为何因果估计应与这些表格并列报告，而非纳入其中。
#
# **书中参考：**第 11 至第 19 章，模型比较与诊断。
#
# **前置条件：**[`06_linear`](06_linear.ipynb) 至 [`10_dl_tcn`](10_dl_tcn.ipynb) 的规范输出均已完整生成，以及 [`11_causal_dml`](11_causal_dml.ipynb) 的因果结果。
#
# **写入内容：**不向登记表写入任何内容。本 notebook 只读模型 notebook 已发布的结果；下方每张表都描述已有记录，此处不作任何会传播到其他环节的决策。

# %%
import os

import plotly.express as px
import polars as pl
from IPython.display import Markdown

from case_studies.crypto_perps_funding.research_workflow import (
    OFFICIAL_POPULATION,
    open_study,
    plan_official_models,
)
from case_studies.research import CausalResult, OfficialPopulation, superseded_members
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")

# %% [markdown]
# <a id="1-assemble-the-complete-predictive-catalog"></a>
#
# ## 1. 汇总完整预测目录
#
# 对不完整目录进行诊断比不做诊断更糟，因为结果表面上看起来相同。若某个模型系列缺少检查点，下方所有跨系列比较都会悄然变成对不同模型集合的比较，而结果表不会说明这一点。因此，先汇总并检查目录完整性，否则不开始分析。

# %% tags=["results"]
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
catalog = study.predictions.table(include_preview=EXECUTION_TIER == "preview").filter(
    (pl.col("identity_status") == "current")
    & (pl.col("execution_tier") == EXECUTION_TIER)
    & (pl.col("split") == "validation")
    & pl.col("complete")
)
# `identity_status` 表示某行写入时使用的 schema 版本，而非其生成方当前发布的代次。模型 notebook 重新拟合后，会将被替代的代次保留在登记表中；这些行仍然完整，且该列尚未更新，因此上方筛选条件会将已退役预测集带入分析。模型集合沿革才是判定依据，`superseded_members` 会读取该信息，使分析目录与冻结模型集合描述同一组模型，而非两组。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))

if catalog.is_empty() or catalog["prediction_hash"].n_unique() != catalog.height:
    raise RuntimeError("the canonical model catalog is empty or has duplicate identities")

# %% [markdown]
# 规范分析还会重建完整请求模型集合。哈希必须完全一致；若检查点缺失、多出或解析结果不同，都会在诊断开始前触发阻断错误。

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    population = OfficialPopulation.one(study, name=OFFICIAL_POPULATION)
    population.require_complete()
    declared_hashes = set(plan_official_models(study).expected_prediction_hashes)
    frozen_hashes = set(population.members)
    if frozen_hashes != declared_hashes:
        raise RuntimeError("the frozen model population differs from the declared requests")
    if set(catalog["prediction_hash"]) != frozen_hashes:
        raise RuntimeError("the canonical model catalog differs from the declared population")

# %% tags=["results"]
catalog.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "ic_mean",
    "auc_roc",
    "log_loss",
).sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="2-diagnostic-summaries"></a>
#
# ## 2. 诊断汇总
#
# 下方表格描述已登记的验证预测，不会合并检查点标识，也不会通过取交集去掉缺失键。所有不完整行都已在分析开始前拒绝。
#
# 这两项处理都很重要。**不合并检查点**意味着深度学习配置以八个已评分模型的形式出现，而非事后选出的一个数值；这里展示的是每个系列的分布，而非排行榜。**不对键取交集**意味着每行都在其自身交叉验证折声明的结算时点上评分，而非只保留各系列恰好共有的结算时点。取交集会让数值表面上更可比，却悄然改变各项指标的评估样本；而在 symbol 于样本期间上市或退市的非平衡永续合约面板中，交集可能远小于任何单个系列的覆盖范围。
#
# 应将这些表格视为对已拟合模型的描述。某个系列在此处评分较差，仍可能在回测中胜出；评分较好的系列也可能因信号频繁反转而支付资金费率，最终在回测中落败。

# %% tags=["results"]
diagnostics = catalog.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "n_folds",
    "ic_mean",
    "ic_std",
    "auc_roc",
    "log_loss",
).sort("label", "family", "config_name", "checkpoint_value")
diagnostics

# %% [markdown]
# 下方分布图保留所有检查点。配置检查点较多的系列会显示更多点，而不会在折叠后的排行榜中获得额外权重。

# %% tags=["results"]
ic_points = catalog.filter(pl.col("ic_mean").is_not_null()).sort(
    "label", "family", "config_name", "checkpoint_value"
)
fig = px.strip(
    ic_points,
    x="ic_mean",
    y="label",
    color="family",
    hover_data=["config_name", "checkpoint_kind", "checkpoint_value"],
    title="Validation IC for every complete model checkpoint",
    labels={"ic_mean": "Mean validation rank IC", "label": "Prediction target"},
    color_discrete_sequence=ml4t_palette(5, categorical=True),
)
fig.add_vline(x=0, line_width=1, line_color=COLORS["neutral"])
fig.update_layout(legend_title_text="Model family")
show_plotly_with_alt(
    fig,
    "Horizontal strip plot with one point per complete model checkpoint, grouped by prediction "
    "target and colored by model family. A vertical zero line separates positive and negative "
    "validation rank correlations.",
)

# %% [markdown]
# <a id="the-causal-estimate-reported-beside-the-diagnostics-and-not-among-them"></a>
#
# ## 因果估计与诊断结果并列报告，而非纳入其中
#
# [`11_causal_dml`](11_causal_dml.ipynb) 中的双重机器学习估计回答的问题与上述所有指标不同。那些指标询问模型对未参与训练的永续合约排序有多准确；此处则是在混杂变量保持不变时，改变处理变量会如何影响收益——这是关于干预的主张，而非排序能力。
#
# 两者不能相互推导。高 IC 模型找到了有预测能力的因素，但它可能是因果效应、效应的代理变量，或完全没有因果含义的规律。效应估计即使幅度大且识别充分，也未必有良好的预测能力，因为资金费率的大部分变化并非由处理变量造成。将二者放在同一张表中会诱使读者进行错误换算，因此因果估计单独报告，并附带其自身的不确定性。
#
# `refutation_p` 是安慰剂检验，而非显著性检验：它询问干扰处理变量后，出现如此大估计值的频率。按约定，该值可以为空；若运行无法得出判断，就会报告为尚无判断。

# %% tags=["results"]
causal = CausalResult.one(study, label="fwd_ret_8h", execution_tier=EXECUTION_TIER)
if not causal.complete:
    raise RuntimeError("causal result is incomplete")
causal_summary = pl.DataFrame(
    {
        "causal_hash": [causal.hash],
        "n_obs": [causal.metrics["n_obs"]],
        "effect": [causal.metrics["dml_effect"]],
        "hac_standard_error": [causal.metrics["dml_se_hac"]],
        "refutation_p": [causal.metrics["refutation_p"]],
    }
)
causal_summary

# %% tags=["results"]
# 按 `case_studies/utils/causal.py` 中的约定，`refutation_p` 可以为空，因此缺失时应报告为无值，而非尝试格式化。若某次运行的反证没有产生经验 p 值，其结果较弱；明确说明这一点比省略整句话或导致页面渲染失败更有用。
#
# `refutation_n_successful` 是实际用于计算 p 值的分母，并非请求的置换次数：`empirical_permutation_p` 会丢弃第二阶段返回 NaN 的安慰剂结果。该列随一次迁移加入，因此在列产生前写入的行会保留 None；此时 `CausalResult.open` 不会发布 `refutation_class`，也不会仅根据 p 值分类。本次运行读取的就是这类旧行。
_refutation = causal.metrics["refutation_p"]
_n_successful = causal.metrics["refutation_n_successful"]
_refutation_class = causal.metrics["refutation_class"]
_n_placebo = causal.spec["computation"]["refutation"]["n_placebo"]
_floor = 1.0 / (_n_placebo + 1)
if _refutation is None:
    _refutation_text = "No temporal refutation p-value was registered for this estimate."
elif _refutation <= _floor:
    # 即使相应列缺失，下限公式也固定了分母。p 值为 (1 + 超越次数) / (1 + 成功次数)，分子至少为 1，且成功次数不超过请求次数；因此只有所有请求的安慰剂都成功、且没有一个极端程度达到观测效应时，p <= 1/(请求次数 + 1) 才可能成立。所以此分支可以直接说明请求数和超越次数，无需从记录中读取二者。
    #
    # 这个下限并不能证明整体置换分布的尾部概率不超过 1/(n+1)。该性质针对所有置换；此处只抽取了其中 n 个，样本中没有超越值只能约束样本，不能约束总体。
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, the smallest value "
        f"{_n_placebo} permutations can produce: every placebo fit succeeded and none was "
        f"as extreme as the observed effect. This is the Monte Carlo estimate sitting at "
        f"its resolution floor of 1/{_n_placebo + 1}, not a bound on the permutation tail "
        f"probability itself - resolving that finer needs more permutations, not a smaller "
        f"reported number."
    )
    # p 值达到下限，并不等于可以据此拒绝原假设。置换次数少于 20 时，下限本身高于 5%；因此该运行一方面达到了置换次数允许的最极端结果，另一方面却完全没有能力拒绝原假设。必须明确说出这一判断，不能只留下句子中听起来令人安心的部分。
    if _refutation_class == "Underpowered":
        _refutation_text += (
            f" Even so, the registered verdict is **Underpowered**: with {_n_placebo} "
            "permutations the floor is above 5 %, so no outcome of this test could have "
            "rejected."
        )
elif _n_successful is None:
    # p 值高于下限时，分母就很重要，但此处无法还原；因此不会声称置换次数，也不会发布通过/未通过判断。登记表正是出于这一原因而未提供判断。
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, a Monte Carlo estimate "
        f"over at most the {_n_placebo} requested permutations. How many of them actually "
        "produced a second-stage fit is not registered for this run, so the effective "
        "sample behind the estimate - and with it whether the draws could have rejected at "
        "all - cannot be read back, and no pass/fail verdict is published."
    )
else:
    _refutation_text = (
        f"The temporal refutation p-value is **{_refutation:.3f}**, a Monte Carlo estimate "
        f"over the **{_n_successful}** of {_n_placebo} requested permutations whose second "
        f"stage produced a fit, and no finer than that sample supports. The registered "
        f"verdict is **{_refutation_class}**"
        + (
            " - too few successful draws to reject at 5 % whatever the data showed. "
            if _refutation_class == "Underpowered"
            else ". "
        )
    )

_effect = causal.metrics["dml_effect"]
_se = causal.metrics["dml_se_hac"]
_t = _effect / _se if _se else float("nan")
# 区块长度和带宽由不同规则决定，而读者需要评估的比值依赖于后者。带宽并非 statsmodels 的默认值：`HAC` 和 `hac-groupsum` 都要求显式提供 `maxlags`，且没有默认值。若未传入 `hac_maxlags`，本仓库会在 `case_studies/utils/causal.py` 的 `manual_dml_timeseries` 中采用决策时点数的立方根规则，再将结果提升到 `horizon - 1`（`run_dml_analysis` 只发出警告并转发）。实际带宽没有登记——`causal_runs` 未存储 `hac_maxlags` 或 `n_periods`——因此 notebook 说明规则，而不报告无法从记录中读取的数值。
#
# 说明文字由两个窗口长度决定，而非由 `block_size_basis` 决定。仅凭 basis 字符串无法区分这些情况：`block_size = max(horizon_steps, treatment_window_steps or 1)`，且 basis 根据相等关系解析。因此，`label_horizon` 既可能表示未声明处理窗口，也可能表示处理窗口短于结果预测期；`treatment_window` 则还包括二者相等、且带宽已覆盖区块至一个滞后以内的情况。只有 `treatment_window_steps > label_horizon_steps` 时，才适用下方的说明。
_refutation_spec = causal.spec["computation"]["refutation"]
_block = _refutation_spec["block_size"]
_window_steps = _refutation_spec["treatment_window_steps"]
_horizon_steps = _refutation_spec["label_horizon_steps"]
_n_timestamps = causal.spec["computation"]["analysis_population"]["n_timestamps"]
if _window_steps is not None and _window_steps > _horizon_steps:
    _bandwidth_text = (
        f"One caveat on the ratio: the placebo block spans **{_block}** bars of treatment "
        "persistence, and the standard error behind this ratio is not sized by the same "
        "quantity. Its HAC bandwidth is `max(label horizon - 1, cube root of the "
        f"decision-time count)`, whose horizon term is {_horizon_steps - 1} on this run. "
        "Neither term refers to the treatment, so whether the bandwidth happens to reach "
        "across the block is incidental, and its realized value is not registered. "
        "`causal_runs` stores no `hac_maxlags`, and the count the cube root is taken over is "
        "not the one in the spec: the bandwidth counts decision times that survive "
        "cross-fitting, while the registered "
        f"`analysis_population.n_timestamps` of {_n_timestamps} counts the whole analysis "
        "frame, including the first walk-forward block, which yields no out-of-fold "
        "residuals. Nor does "
        "the mismatch settle which way the standard error would move under a bandwidth that "
        "did span the block: a HAC estimate is not monotonic in its bandwidth, because the "
        "autocovariances a longer one admits can carry either sign, and the treatment's "
        "construction window is an argument for the block rather than a derivation of the "
        "right bandwidth. Read the ratio as provisional until the estimate is recomputed "
        "across a range of defensible bandwidths. "
    )
else:
    _bandwidth_text = (
        f"The placebo block spans **{_block}** bars, sized by the label horizon, which is at "
        "least as long as any construction window declared for the treatment"
        + (" - none is declared here. " if _window_steps is None else f" ({_window_steps}). ")
        + "So the block does not exceed the label horizon, and the standard error's "
        "bandwidth covers it to within a lag rather than falling short of it. "
    )
Markdown(
    f"The registered DML estimate is **{_effect:+.4g}** with "
    f"a HAC standard error of **{_se:.4g}**, a ratio of **{_t:.2f}**. {_refutation_text} "
    "Read the two together: the placebo test asks whether the estimation procedure "
    "manufactures this effect out of permuted treatment, and the standard error asks "
    "whether the effect is separable from zero at all. Surviving the first while failing "
    "the second is not evidence of a causal effect. "
    f"{_bandwidth_text}"
    "This result describes the declared causal estimand and does not rank predictive models "
    "or trading strategies."
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **解释结果前先检查数据完整性。**若诊断目录缺少某个系列的检查点，其结果表面上与完整目录完全相同。因此完整性检查应作为阻断错误，而非警告。
# - **这三种指标描述预测表现，不作模型选择。**IC 和 AUC 衡量排序，但分别不反映幅度和概率校准；log loss 会评估概率值，变化方向可能与 AUC 相反。模型选择依据是 [`13_backtest`](13_backtest.ipynb) 中的验证回测 Sharpe。
# - **永续合约的排序与 Sharpe 之间存在特定差异来源。**结算时由持仓者支付资金费率，因此频繁反转的信号会重复支付资金费率。排序指标无法体现这一点，因为它本身不持有任何仓位。
# - **每个检查点都保留一行，因此检查点越多，展示的点越多，而非权重越大。**若按配置只保留最佳结果，就会偏袒保存检查点较多的模型系列，并把多次抽样中的最大值当成单个模型的分数报告。
# - **因果估计与这些表格并列报告，不能换算为表中指标。**高 IC 可能来自因果效应、效应代理变量，也可能是没有因果含义的规律；识别充分的效应未必能预测，因为资金费率的大部分变化不是由处理变量造成的。将二者放在一张表中会诱使读者进行它们都不支持的计算。
# - **此处的所有结论都以最终特征、标签、投资范围和验证期为条件**；因果估计还以其声明的观测混杂因素假设为条件。本案例研究的历史只支持两个验证折，下方所有比较也都基于这两个折。

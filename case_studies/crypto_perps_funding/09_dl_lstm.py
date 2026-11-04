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
# <a id="does-the-premiums-path-carry-more-than-its-summaries"></a>
#
# # 溢价的变化路径是否比汇总特征包含更多信息？
#
# [`06_linear`](06_linear.ipynb) 拟合的设计矩阵主要包含对同一经济量的多种测量方式——**溢价**，即永续合约价格与现货价格的差额，也是资金费率的计算依据。其中特征包括对溢价近期*变化路径*的人工汇总：六种预测期的变化、四个窗口的波动率、两个窗口的 z-score、三个窗口的分位位置。每一列都将一段历史压缩为一个数值，而压缩方式是人为选择的。
#
# 序列模型不会直接接受已有的汇总方式。它会将每项特征最近 60 个结算时点按顺序组成窗口，并自行学习如何汇总。因此，本 notebook 和 [`10_dl_tcn`](10_dl_tcn.ipynb) 要检验的问题具体且可回答：**在本案例研究中，学习得到的路径表示是否优于人工构建的表示？**这并非泛泛地问“神经网络是否有用”；设计矩阵已经包含大量路径信息，序列模型需要证明自己优于这些特征，而非一个朴素基线。
#
# 此处针对同一请求拟合两种架构：
#
# - **NLinear** 是基线，设计得非常简单。它从窗口的每个值中减去该窗口的最后一个值，对剩余部分应用一次线性映射，再将减去的值加回来。它没有循环结构、门控或非线性。设置它是为了确保“LSTM 表现更好”意味着它优于读取相同顺序窗口的最简单模型；在金融时间序列上，许多已发表的架构都无法超过这一基线。
# - **LSTM** 是循环模型，包含两层、64 维隐藏状态和 0.1 的 dropout。它逐个结算时点处理窗口并向前传递状态，因此原则上可以表示窗口前段与后段之间的交互，而 NLinear 做不到。
#
# 两者遵循相同请求约定：特征顺序、交叉验证折、缺失观测处理策略和检查点计划都相同。**这正是将它们放在一个 notebook 中运行的原因。**若二者在后续回测中表现不同，差异就来自模型架构，因为没有其他因素发生变化。
#
# <a id="the-grid-is-8-hourly-and-gaps-in-it-are-real"></a>
#
# ## 网格按 8 小时排列，其中的缺口确实存在
#
# 永续合约每 8 小时结算一次资金费率，本案例研究的观测网格就是这一结算频率。因此，回看长度 60 表示**60 次结算，约 20 天**，而不是 60 天，也不是文件中恰好相邻的 60 行。
#
# 这一差别在此十分重要。永续合约可能被下架、暂停交易或新近上市，交易所的历史数据也有缺口。若把窗口定义为相邻的 60 个*数据行*，跨越两天中断的窗口就会不知不觉跨过缺口，让模型把不连续变化当作正常的一步。下方每个请求的解析策略都是 `exclude_windows_crossing_missing_expected_periods`：若窗口跨过预期应有、但数据中缺失的结算时点，就**直接剔除，不作插补**。合约表中的 eligible-row 计数表示按此规则筛选后保留下来的窗口数量，因此小于面板行数。
#
# <a id="a-checkpoint-is-a-model-not-a-progress-marker"></a>
#
# ## 检查点是一个模型，而非进度标记
#
# 每个配置训练 100 个 epoch，每 5 个 epoch 保存一次状态，因此会生成 20 个检查点；**每个检查点都是独立的预测标识**，供之后的回测选择。提前停止不是中止训练的规则，而是生成一组检查点供后续选择。因此模型集合会在首次拟合前冻结：即使某个检查点训练后表现不佳，它仍保留在已声明的模型集合中，不会悄悄从评估计数中消失。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 解释为什么在不规则观测网格上运行序列模型必须声明数据频率，以及按相邻行构建窗口会造成什么问题。
# - 在拟合前读取已解析的序列请求，并说明运行实际采用的回看长度、缺口策略和合格行数。
# - 说明检查点计划的作用，以及为什么每个检查点都要单独登记为预测集，而非只登记最后一个或最佳检查点。
# - 理解与序列模型遵循相同数据约定的线性基线才是正确比较对象；序列模型优于横截面模型并不等于优于这一基线。
#
# **书中参考：**第 19 章，时间序列循环神经网络。
#
# **前置条件：**[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折。规范运行使用 CUDA；持续集成中的缩减运行不使用 CUDA。
#
# **写入内容：**每个配置写入一次训练运行，每个检查点写入一套完整验证预测，保存到 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并归入命名模型集合。该集合由 [`13_backtest`](13_backtest.ipynb) 读取，并依据验证回测 Sharpe 进行选择。**选择在该步骤进行，而非此处。**本 notebook 不进行任何排序。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    REGRESSION_LABELS,
    declared_contracts,
    freeze_official_model_population,
    model_request_catalog,
    open_study,
    plan_model_catalog,
    plan_specs,
    run_model_plan,
)
from case_studies.research import population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
SUPERSEDES_POPULATION: str = "1b444ce334d4"
# 本次运行（若有）要替代的本 notebook 检查点模型集合代次。它与上方的 `SUPERSEDES_POPULATION` 不同，后者对应案例级官方模型集合；两者是独立声明，重新拟合时可以更新其中一个，而不改变另一个。
SUPERSEDES_MODEL_POPULATION: str = "f3168d150e27"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABELS = REGRESSION_LABELS
PREVIEW_REDUCTIONS = {}
OVERRIDES = {"device": "cuda"}

# %% [markdown]
# <a id="1-resolve-the-sequence-and-checkpoint-identities"></a>
#
# ## 1. 解析序列请求与检查点标识
#
# 此单元不执行拟合。`model_request_catalog` 会读取本案例研究为回归标签声明的配置，并返回解析后的请求；后续计划再将请求绑定到磁盘数据，并为每项请求计算标识。先查看解析后的计划，运行才可审计：若回看长度、缺口策略或合格行数不符合预期，可在拟合前发现，而非结束后才发现。
#
# `config_prefix=("nlinear", "lstm")` 将本 notebook 限定为上文讨论的两种架构。`config/training/fwd_ret_8h.yaml` 中同时声明的 TCN 则由 [`10_dl_tcn`](10_dl_tcn.ipynb) 按相同数据约定拟合。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
official_population = (
    freeze_official_model_population(
        study,
        supersedes=population_supersedes(
            study,
            name="crypto-validation-predictions-v1",
            declared=SUPERSEDES_POPULATION,
        ),
    )
    if EXECUTION_TIER == "canonical"
    else None
)
requests = model_request_catalog("deep_learning", labels=LABELS, config_prefix=("nlinear", "lstm"))
requests

# %% [markdown]
# 下表声明了本次运行将执行的内容。`gap_policy` 和 `lookback` 从冻结规格中读取，而非从配置文件重复抄写，因此表格不会与拟合实际使用的值发生偏离。`eligible_rows` 是通过缺口规则筛选后保留的窗口终点数量，即模型实际拟合所用的有效样本；它总是少于整个面板的行数，也是描述序列模型实际看到多少数据时应报告的数量。

# %% tags=["results"]
plan = plan_model_catalog(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides=OVERRIDES,
    preview_reductions=PREVIEW_REDUCTIONS,
)
# 序列窗口是否合格由已解析的缺口策略和回看长度决定，因此从冻结规格中读取二者，而不在此重复声明配置文件。
resolved_preprocessing = [spec["computation"]["preprocessing"] for spec in plan_specs(plan)]
contracts = declared_contracts(plan).with_columns(
    pl.Series("gap_policy", [step["gap_policy"] for step in resolved_preprocessing]),
    pl.Series("lookback", [step["lookback"] for step in resolved_preprocessing]),
)
contracts.select(
    "label",
    "config_name",
    "gap_policy",
    "lookback",
    "checkpoint_value",
    "eligible_rows",
    "training_hash",
)

# %% [markdown]
# 在首次拟合前会记录案例级的完整模型集合，因此某个成员之后即使训练失败，也不会从已声明集合中悄然消失。本 notebook 生成其中一个切片，而该切片必须属于完整声明范围。

# %% tags=["results"]
if official_population is not None:
    outside = set(plan.expected_prediction_hashes) - set(official_population.members)
    if outside:
        raise RuntimeError(
            f"{len(outside)} declared checkpoints lie outside the official model population"
        )

# %% [markdown]
# <a id="2-execute-the-declared-population"></a>
#
# ## 2. 执行已声明的模型集合
#
# adapter 会在每个折上拟合每个配置，每五个 epoch 保存一次检查点，并为每个检查点登记一套完整验证预测。拟合状态会附带摘要持久化；只有摘要匹配时才复用缓存状态，因此恢复运行时不会悄然继续使用已因代码变更而失效的状态。
#
# 下方的完整性检查至关重要。预测集只有覆盖该折所有合格验证键时才算 `complete`；只覆盖大部分键的预测集并非只是表现稍差，而是使用了不同样本。将其与完整预测集比较，相当于比较两个在不同数据上测得的结果。运行会报错，而不会发布包含不完整预测集的模型集合。

# %% tags=["results"]
execution = run_model_plan(
    plan,
    supersedes=population_supersedes(
        study,
        name="crypto-lstm-validation-predictions-v1",
        declared=SUPERSEDES_MODEL_POPULATION,
    ),
    population_name="crypto-lstm-validation-predictions-v1"
    if EXECUTION_TIER == "canonical"
    else None,
)
catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if (
    catalog.height != len(plan.expected_prediction_hashes)
    or catalog.filter(~pl.col("complete")).height
):
    raise RuntimeError("sequence baseline and LSTM checkpoint population is incomplete")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "complete",
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **资格由声明的结算频率决定，而非由行是否相邻决定。**60-bar 窗口表示 60 个预期的 8 小时结算周期。若窗口跨过数据中缺失的结算时点，就会被丢弃；因此 `eligible_rows` 小于面板行数，描述样本规模时应报告该数，而非面板高度。
# - **线性基线才是有意义的比较对象。**NLinear 使用相同窗口、相同顺序和相同数据约定，而且完全没有循环结构。若 LSTM 未能胜过它，就无法证明循环结构为这批数据带来了收益。
# - **每个检查点都是一个模型。**每个配置有 20 个检查点，各自登记为独立预测标识；之后在 [`13_backtest`](13_backtest.ipynb) 中依据验证回测 Sharpe 选择。若把最佳检查点的分数报告为单个模型的表现，就等于把 20 次抽样中的最大值当成一次测量。
# - **历史较短、折数较少。**本案例研究可用的永续合约资金费率历史仅支持两个验证折；两层 LSTM 配合 64 维隐藏状态，其容量远超两个 8 小时面板折所能识别的程度。dropout 和检查点集合承担了更长历史本可降低的过拟合风险。
# - **固定回看长度是一项建模假设，而非中性的默认值。**60 次结算约为 20 天。按构造，这些模型看不到该窗口之前发生的任何依赖关系，无论它们试图捕捉的资金费率周期实际有多长。

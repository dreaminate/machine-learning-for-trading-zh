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
# <a id="cme-futures-model-analysis"></a>
#
# # CME 期货：模型分析
#
# 此笔记本读取由 `06_linear` 至 `10b_stochastic_discount_factor` 生成的完整正式模型种群。每一行都保留模型族、配置、标签、检查点、折约定、训练身份和预测身份。空标签不会被分配给另一个期限，多个检查点也不会折叠成单个模型标签。
#
# IC 衡量一个配置在某个决策日期是否正确排列横截面中的品种。它不负责筛选：此处的每一行都会进入 `13_backtest` 中的等权验证回测，由 Sharpe 进行选择，而检查点本身也是被选内容的一部分。
#
# 这里需要准确说明 `ic_mean` 和 `ic_t` 的含义，因为很容易混淆这两种读数。两者都是**跨折**计算的：`ic_mean` 对每一折的横截面 IC 取平均值，`ic_t` 则用相同五个数值的*标准误*去除它；该标准误等于这些数值的离散程度除以有效数值个数的平方根，而不是离散程度本身。下表中的 `ic_std` 表示离散程度，因此要根据这两列复算 `ic_t`，还需要乘上 `sqrt(n_folds_ic)` 因子。
#
# 注册表还会计算按日组成的序列读数及其 HAC 标准误；后者是推断统计量，但预测读取器不会展示它，因此它没有出现在下表中。相反，表中保留了 `ic_n_days`：它统计产生了有效 IC 的验证日期数量。如果某个配置的预测在部分日期近乎常数，那么其 `ic_mean` 的计算日期就会更少。只看 `ic_mean` 而不看 `ic_n_days`，就会把覆盖不完整造成的假象读成领先表现。

# %% [markdown]
# <a id="what-an-information-coefficient-measures-and-what-it-cannot"></a>
#
# ## 信息系数衡量什么，以及它无法衡量什么
#
# 下表中的所有内容都建立在 IC 之上，因此阅读之前有必要准确说明这个数值究竟是什么。
#
# 在一个决策日期，会有一组品种、每个品种的预测收益，以及它们之后实际取得的收益。IC 是这两组数值之间的秩相关，刻意只回答一个狭窄的问题：模型是否把它们**排对了顺序**？它不回答预测幅度是否接近实际值，也无法回答这一点——只要排序一致，一个把所有收益都预测为真实值百分之一的模型，得分与正确预测收益水平的模型完全相同。
#
# 对于这种策略，IC 的问题范围狭窄正是其意义所在。`13_backtest` 中的回测等权持有排名最高的品种，并做空排名最低的品种，因此排序就是全部输入；建仓前，预测幅度就已被丢弃。若某项诊断奖励预测水平准确，测量的就是策略从未使用过的内容。
#
# **IC 按每个决策日期分别计算，再求平均，绝不合并计算。** 若将每个品种—日期观察合并为一个相关系数，整个市场共同变动的时期就可能伪装成区分品种的能力：如果把不同日期的横截面堆叠起来，那么在所有品种都上涨的一天，即使模型随机排列品种，其预测与结果仍可能表现出一致性。在每个日期内部计算相关性、然后再取平均，会从构造上去除共同变动，因为共同变动对该日的每个品种都相同。
#
# <a id="why-a-good-ic-is-a-small-number"></a>
#
# ### 为什么良好的 IC 数值不大
#
# 有预测背景的读者可能会觉得这些数值令人失望。对于月度期限的股票或期货，0.03 到 0.05 的 IC 已是实际可用的信号；若能持续达到 0.10，则相当出色。这不是在为弱结果辩解，而是说明：当能够预测一个绝大部分由噪声主导的量时，结果通常就是如此。优势来自于在大量品种和日期上持续施加小幅倾斜，而不是每次都准确预测某一个品种；这种做法的算术结果由 `13_backtest` 衡量，而本笔记本不衡量。
#
# <a id="why-the-ranking-diagnostic-selects-nothing"></a>
#
# ### 为什么排序诊断不负责筛选
#
# IC 较高并不意味着策略可以交易，这正是本笔记本标题所指的边界。一个配置可以很好地排列横截面，却仍然亏钱：如果它的排序在相邻决策时点之间频繁变化，由此产生的换手成本会超过倾斜带来的收益；如果其预测能力完全体现在流动性最低的品种上，就无法按回测假设的价格建仓。IC 看不出这两种情况，因为 IC 不涉及持有任何头寸。
#
# 因此，这里的内容都不用于决策。目录中的每个完整行都会进入等权验证回测，由 Sharpe 决定筛选结果，而检查点也是被筛选的内容之一。读者可以在此形成预期；更有用的是，之后观察回测在哪些地方与预期不一致——在整个案例研究中，一个排序很好、回测却很差的配置最有信息价值，因为两者之间的差距正好反映了换手和可交易性。

# %%
"""分析完整的 CME 期货模型目录和因果结果目录。"""

import json

import numpy as np
import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    CASE_STUDY,
    MODEL_POPULATION_NAMES,
    official_prediction_catalog,
    open_study,
    product_universe_table,
)
from case_studies.research import CausalResult, require_declared_menu_coverage
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="complete-prediction-catalog"></a>
#
# ## 完整预测目录
#
# 六份官方种群快照都在模型运行前创建。全部打开并调用 `require_complete`，意味着某个配置或检查点即使运行失败，也不会因为另一行恰好完成而从本分析中消失。

# %%
if EXECUTION_TIER == "preview" and WORKSPACE is None:
    raise ValueError("preview execution requires WORKSPACE")
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
universe = product_universe_table()
universe

# %% [markdown]
# 正式分析读取六份已发布的种群快照，这正是要在模型运行前冻结快照的全部意义。预览运行没有已发布的种群可供读取：它只在自己的工作区中执行缩减后的重跑，其各行也被有意排除在所有正式种群之外。因此，预览运行会读取自己完整的验证预测；同时跳过下文与已声明菜单的比较，因为预览按设计只拟合指定子集，若进行比较，每个被省略的配置都会导致比较失败。

# %%
if EXECUTION_TIER == "canonical":
    catalog = official_prediction_catalog(study, MODEL_POPULATION_NAMES)
else:
    catalog = (
        study.predictions.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("split") == "validation")
            & pl.col("complete")
        )
        .sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")
    )
    if catalog.is_empty():
        raise RuntimeError("preview execution registered no complete validation predictions")


def _feature_count(spec_json: str) -> int:
    spec = json.loads(spec_json)
    computation = spec.get("computation", spec)
    return len(computation.get("feature_names") or [])


analysis = catalog.with_columns(
    pl.col("spec_json").map_elements(_feature_count, return_dtype=pl.Int64).alias("feature_count")
).select(
    "family",
    "config_name",
    "label",
    "checkpoint_kind",
    "checkpoint_value",
    "feature_count",
    "ic_mean",
    "ic_t",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
)

# %% [markdown]
# <a id="every-declared-model-is-here"></a>
#
# ### 所有已声明的模型都在这里
#
# 每个执行笔记本都会检查自己请求的内容是否全部生成，因此它们都看不到任何笔记本从未请求的配置——一个无人认领的菜单项不会发布任何内容，而所有完整性检查仍会通过。所有模型族只在这里重新汇集，因此也只有这里能够进行这项检查。`require_declared_menu_coverage` 会将 `(family, label, config_name)` 与训练菜单进行比较，并在任一方向不一致时抛出错误：种群遗漏了已声明的模型，或种群中存在菜单未声明的模型。
#
# 它会返回已知被排除的各行，因此本笔记本缺少什么会明确显示出来，而不是要求读者盲目信任。`causal_dml` 不参与这项比较——它不属于预测模型族，决定这一点的是适配器注册表，而不是这里的某个列表。

# %%
if EXECUTION_TIER == "canonical":
    excluded = require_declared_menu_coverage(analysis, case_study=CASE_STUDY)
else:
    excluded = analysis.clear()
excluded

# %% tags=["results"]
analysis.sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="interpretation-boundaries"></a>
#
# ## 解释边界
#
# 该表依据已声明的滚动前推协议比较排序诊断。筛选之前，回测引擎会提供投资组合收益、交易成本、合约规模和展期执行结果。
#
# 有必要将这一区别作为规则而不是注意事项来说明：**本笔记本中的每个数值都是预测的属性，而每个能够决定任何事情的数值都是投资组合的属性。** 预测没有规模、持有期、融资或执行价格。这些因素会在 `13_backtest` 中纳入，并可能彻底改变下表的排序——因此，这里的排行榜只是对回测结果的假设，而不是回测预览。
#
# 保形加权方法之后若用作配置器，会按时间顺序使用先前的验证观测进行校准。它使用校准窗口尺度和有限样本高阶统计量，不会在评估折上拟合尺度，也不会在校准前合并所有折。

# %% [markdown]
# <a id="causal-diagnostics"></a>
#
# ## 因果诊断
#
# 双重机器学习回答的是与预测不同的问题。处理效应以已配置的混杂因素为条件，HAC 不确定性按决策时点顺序计算。协方差估计量失败，不会因此被重新标记为 HAC。共享运行器必须返回有限的 HAC 标准误，结果才算完整。
#
# **下方的 `refutation_p` 列并不能证明这些效应通过了安慰剂检验。**
# 反证会在每个品种内按连续区块进行置换，共享运行器按 `max(label_buffer, treatment_window)` 确定区块长度。本例 `causal.treatment_window` 为 1，因此区块长度由标签缓冲区决定；已登记的行对 `fwd_ret_21d` 使用 21 个周期的区块，对 `fwd_ret_5d` 使用 5 个周期的区块。这两个长度都不是 `carry_pct` 的属性；下方代码会根据本案例的特征面板测量 carry_pct 的持续性：在品种内汇总自相关，汇总前先分别对每个品种去均值，避免品种间的水平差异被误当成品种内持续性；每个品种—交易时段一行，因为区块按交易时段计数。
#
# **这两个区块在持续性曲线中所处的位置相差很大，因此这个担忧主要影响其中一个标签。** 应将区块长度与对应滞后阶的自相关比较，而不是与半衰期比较：自相关衰减比 AR(1) 半衰期所暗示的更慢——若 AR(1) 的滞后 1 阶自相关等于该值，那么滞后 5 阶时会降至 0.38，滞后 21 阶时会降至 0.02；但面板在这两个滞后阶的自相关分别为 0.52 和 0.14——所以半衰期只是持续性的下界，不是区块长度的衡量标准。对 `fwd_ret_5d` 使用的 5 个交易时段区块，其自相关仍为 0.52，因此该区块没有保留真实的序列依赖；安慰剂是比真实情况更弱的对手，`fwd_ret_5d` 的经验 p 值会向零偏移，但本笔记本没有量化偏移幅度。对 `fwd_ret_21d` 使用的 21 个交易时段区块，自相关为 0.14，到滞后 63 阶时已无法与零区分，因此该区块覆盖了大部分序列依赖，对应的担忧也较弱。
#
# **该列现在报告的数值已不同，变化原因值得说明。** `fwd_ret_5d` 曾为 0.0396，`fwd_ret_21d` 曾为 0.0099；后者等于 1/101，是 100 次抽样所能报告的最小值。反证现在比较 HAC t 统计量，而不是原始效应，因为置换后的处理变量无法由控制变量预测，其残差保留了几乎全部方差；该方差又是第二阶段效应的分母，因此每个安慰剂效应都除以了比观测效应更大的分母。修正后，在同一拟合结果上，`fwd_ret_5d` 的值变为 0.5545，`fwd_ret_21d` 变为 0.2673，两者均为 `Fails`。上文的区块长度论证涉及另一项未经修正的分布收窄，主要影响 `fwd_ret_5d`；无论如何，这一影响已不再体现在这两个数值中。请看 DML 点估计及其 HAC 标准误。这里保留反证列仅供完整记录，它不提供证据。

# %%
# 面板每个合约持仓占一行，因此同一品种—交易时段最多会出现三行，且 carry_pct 值相同。若不先去重便按行计算滞后，每个交易时段需要跨越约 2.78 行，报告出的持续性曲线也会按这一倍数拉长。反证置换的区块按交易时段计数；run_dml_analysis 要求每个品种内的时间戳严格递增，因此两者比较时必须统一使用交易时段这一尺度。
carry = (
    pl.read_parquet(get_case_study_dir(CASE_STUDY) / "features" / "financial.parquet")
    .select(["product", "timestamp", "carry_pct"])
    .drop_nulls()
    .unique(subset=["product", "timestamp"])
    .sort(["product", "timestamp"])
)
autocorr = []
for lag in (1, 5, 21, 63):
    paired = (
        carry.with_columns(pl.col("carry_pct").shift(lag).over("product").alias("lagged"))
        .drop_nulls()
        .with_columns(
            (pl.col("carry_pct") - pl.col("carry_pct").mean().over("product")).alias("x"),
            (pl.col("lagged") - pl.col("lagged").mean().over("product")).alias("y"),
        )
    )
    rho = (paired["x"] * paired["y"]).sum() / (
        ((paired["x"] ** 2).sum() * (paired["y"] ** 2).sum()) ** 0.5
    )
    autocorr.append({"lag": lag, "autocorrelation": rho, "n_pairs": paired.height})
carry_persistence = pl.DataFrame(autocorr)
half_life = np.log(0.5) / np.log(carry_persistence["autocorrelation"][0])
print(
    f"carry_pct within-product pooled autocorrelation, "
    f"AR(1) half-life {half_life:.1f} sessions from lag 1"
)
carry_persistence

# %%
causal_rows = []
for label in ALL_LABELS:
    result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
    if not result.complete:
        raise RuntimeError(f"causal result for {label} is incomplete")
    causal_rows.append({"label": label, "causal_hash": result.hash, **result.metrics})
causal = pl.DataFrame(causal_rows).sort("label")

# %% tags=["results"]
causal

# %% [markdown]
# <a id="what-proceeds-to-backtesting"></a>
#
# ## 纳入回测的内容
#
# 所有完整的预测行都会进入下一步。下一个笔记本会将选中的 Polars 行直接传给共享回测调用，发布按品种键索引的决策，并记录合约、展期、价格和预测的溯源关系。验证回测 Sharpe 是配置选择统计量，预测检查点也纳入配置身份。

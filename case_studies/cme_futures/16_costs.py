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
# <a id="cme-futures-transaction-cost-sensitivity"></a>
#
# # CME 期货：交易成本敏感性
#
# 本笔记本只对一个配置定价：即本案例研究最终采用的配置。它从信号、配置和风险覆盖结果的不可变并集中解析该配置，并保留其风险覆盖，不将其清除。随后，本笔记本对这个固定配置应用已声明的全包成本网格，佣金和滑点各占网格数值的一半。
#
# 只生成一条曲线，而不是每个期限各一条。所选配置只对应一个标签，因此另一个标签不会生成成本记录；这是预期状态，并非运行缺失。
#
# 成本敏感性分析不是筛选阶段，其记录不进入最终候选池。整个成本网格中，合约乘数、最小变动价位、保证金率、近月合约持仓、展期调整和品种身份均保持不变。

# %% [markdown]
# <a id="why-a-strategy-is-priced-rather-than-costed"></a>
#
# ## 为什么要对策略做成本定价，而不是直接扣除成本
#
# 此前的每个回测都假定交易没有成本。这并非此处要修正的疏漏，而是让此前的比较具有意义的唯一方式。若在筛选时加入某项成本假设，就会悄悄选出最适合*该假设*的策略；由于无人能预先知道真实成本，最终选出的配置就会是针对猜测调出来的。先在无摩擦条件下筛选，再做成本定价，可以把这两项决定分开并清楚呈现。
#
# 因此，本笔记本不会假装“策略扣除成本后能赚多少？”只有一个答案，而是提出一个更有用的问题：**成本达到什么水平时，策略优势会消失？** 扫描成本网格是为了找到这一盈亏平衡点；读者可以将它与自己实际承担的成本比较，而不是只看某个单独的净 Sharpe。
#
# <a id="what-the-number-covers"></a>
#
# ### 网格数值包含什么
#
# 网格中的每个数值都表示每笔交易的全包成本，单位为基点，并在佣金与滑点之间平均分配。两者并不相同，而且只有佣金可以提前确定：
#
# - **佣金**是经纪商和交易所收取的费用。它是公开数值；对流动性好的期货合约而言，金额较小，而且与策略如何交易无关。
# - **滑点**是触发决策的价格与实际成交价格之间的差额。它取决于订单规模相对于市场可用深度的大小、建仓速度，以及交易是在索取还是提供流动性。滑点占成本较大的一部分，也远不如佣金可预测，因此需要扫描不同数值，而不能直接假定一个值。
#
# 两项成本各占一半只是约定，并非测量结果，应明确指出这一点。此处不会分别估计佣金和滑点，因此这种拆分不会改变结果：回测扣除的是总成本。拆分的作用是让读者把网格数值理解为全包成本，并与自己的全包成本比较，而不是误把它当作佣金再额外加上滑点，造成重复计算。
#
# 对 30 种品种使用统一费率是有意作出的简化。若读者要据此估算真实持仓，应了解它会在哪些品种上产生偏差。该品种范围内的市场深度相差几个数量级——股指期货可以承接足以让畜牧或木材期货移动数个最小价位的交易规模——因此统一费率会低估流动性差的品种成本，并高估流动性好的品种成本。此处采用统一费率是合理的，因为另一种方案是建立逐品种模型，而模型假设本身将比测量结果发挥更大作用。
#
# <a id="why-turnover-is-what-the-cost-multiplies"></a>
#
# ### 为什么成本乘以换手，而不是持仓
#
# 成本按交易单位计收，而不是按持仓单位计收，因此某个网格成本值会造成多大影响，完全取决于策略的调仓幅度。如果两个配置的毛收益相同，但其中一个频繁交易，它们在成本曲线上的位置就可能相差很大。
#
# 除了报告盈亏平衡点，本阶段还有第二个用途。如果信号优势在现实成本下仍然存在，说明其排序足够稳定，昨天的大部分持仓今天仍然保留；若信号在几个基点的成本下就失效，则它的毛收益来自频繁交易。前者是策略，后者只是数据假象；毛 Sharpe 无法区分两者。
#
# <a id="why-the-risk-overlay-is-carried-rather-than-cleared"></a>
#
# ### 为什么保留风险覆盖，而不是清除
#
# 对所选配置做成本定价时，会保留其风险覆盖，因为覆盖会改变持仓，也就改变了实际交易内容。若先对裸信号定价、之后再添加风险覆盖，定价的就是无人实际运行的策略。此处保留覆盖尤其重要：覆盖会在波动较大时缩小持仓规模，也会恰好在滑点最严重的时期降低换手。移除覆盖会朝着美化策略表现的方向错误估计成本。

# %%
"""对固定的 CME 期货配置执行交易成本敏感性分析。"""

import json

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    open_study,
    product_universe_table,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import supersedes_for_run
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import get_cost_grid_bps

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 成本种群以其名称为键保持不可变，因此若本次运行的成员发生变化，就必须说明它将退役哪一代。任何上游变更都会改变回测身份和成员——例如修正标签、变更核算字段，或在注册表重置后重跑；若未说明替代对象，`OfficialPopulation.create` 会拒绝在已有名称下写入不同的成员列表。此处以字面量声明该参数，使按当前提交版本运行笔记本时会重新计算已有记录中的种群。首次创建快照时留空。
COST_POPULATION = "cme_futures-cost-validation-v1"
SUPERSEDES_COST_POPULATION: str = ""

# %% [markdown]
# <a id="fixed-inputs"></a>
#
# ## 固定输入
#
# 这里只对一个配置定价，其所属标签由下方的共享选择器确定。`PREVIEW_LABELS` 仍会接受校验，而不会被忽略：即使此处不会遍历该集合，预览运行若指定了案例研究未声明的标签，也应立即停止。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %%
cost_grid = get_cost_grid_bps("cme_futures")
if not cost_grid:
    raise ValueError("the configured cost grid is empty")

# 此处定价的是本案例研究最终报告的配置，由共享选择器解析一次，而不是在这里重新排序。`resolve_solvent_carrier` 会调用
# `resolve_canonical_rank1_lineage`，该函数会联合排序信号、配置和风险覆盖阶段的结果，在完全相同的时间戳支持集上重新排列保形候选项，并应用 LABEL_RESTRICTIONS、UNIVERSE_RESTRICTIONS 和 CARRIER_PINS。旁边的普通 Sharpe 排序不会执行这些步骤；若两种排序结果不同，本笔记本就会给案例章节没有报告的策略定价，而 `19_strategy_analysis` 找不到所选配置对应的成本记录。若某配置的权益曾降至零，该函数也会拒绝它，因为此后计算 Sharpe 所用的余额已不存在。
#
# 若按标签循环、基于风险覆盖前的配置结果运行成本网格，就会在两个方面定价错误的对象：实际只有一个策略，而不是每个标签一个；并且风险管理前的阶段保留的是覆盖前的获胜配置，而非最终实际采用的配置。
carrier = resolve_solvent_carrier("cme_futures")
strategy = json.loads(carrier["spec_json"])["strategy"]
selected_label = carrier["label"]
prediction_hash = carrier["val_prediction_hash"]
print(
    f"Pricing the canonical validation rank-1: {carrier['val_backtest_hash']} "
    f"({carrier['family']}/{carrier['config_name']}) on {selected_label}, "
    f"from the {carrier['val_stage']} stage, validation Sharpe {carrier['val_sharpe']:.3f}, "
    f"max drawdown {carrier['max_drawdown']:.3f}."
)
print(
    f"  It carries {'a' if strategy.get('risk') else 'no'} risk overlay, and that block "
    "travels with it below rather than being cleared."
)

request_rows = []
for total_cost_bps in cost_grid:
    request_rows.append(
        {
            "request_name": f"{carrier['val_backtest_hash']}-cost-{total_cost_bps:g}",
            "prediction_hash": prediction_hash,
            "label": selected_label,
            "signal": strategy["signal"],
            "allocation": strategy.get("allocation"),
# 保留覆盖，不予清除。此处定价的是风险管理阶段选出的配置；若在此移除覆盖，就会变成对无人选择的策略定价。
            "risk": strategy.get("risk"),
            "costs": {
                "commission_bps": total_cost_bps / 2,
                "slippage_bps": total_cost_bps / 2,
            },
            "chapter": "ch18",
        }
    )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "costs")

# %% [markdown]
# <a id="execute-the-declared-grid"></a>
#
# ## 执行已声明的网格
#
# 执行前会保存预期身份的快照。输入为空、某个网格成员失败、旁路文件缺失或系谱不完整，都会使笔记本失败，而不是报告一个缩小后的种群。
#
# 这一要求的重要之处在于：要失败，而不是报告缩小后的种群。即使成本曲线缺少一个点，仍然可以绘制；绘图还可能显示曲线在实际上并未弯折的地方发生弯折。因此，读者用来读取盈亏平衡点的那个输出，恰恰可能掩盖运行不完整的问题。这个问题不值得给出部分答案。
#
# 结果会像基线扫描一样写入命名种群；重跑时通过上方的 `SUPERSEDES_COST_POPULATION` 指定要退役的版本。本章会引用成本曲线，因此即使数值发生变化，也必须能恢复用于计算引用数值的回测集合。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=COST_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=COST_POPULATION,
        declared=SUPERSEDES_COST_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

# %% [markdown]
# `source` 表示每个成员是由本次运行计算，还是因为相同身份已被记录而直接从注册表读取。若扫描已登记，重跑的所有成员都会标为 `reused`，并在几秒内完成；没有这一列，就无法分辨它是重用了记录，还是重新计算了每一行。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `19_strategy_analysis` 可以解读成本曲线，但这些回测不参与配置筛选。
#
# <a id="reading-the-curve"></a>
#
# ## 解读成本曲线
#
# 本笔记本应关注的量是净 Sharpe 降至零时的成本水平，而不是某个特定成本水平下的净 Sharpe。盈亏平衡点是策略的属性；每位读者实际支付的数值则取决于其经纪商、交易规模和执行方式，只有读者本人知道。
#
# 解读时要区分两种情况。如果策略的盈亏平衡点远高于任何合理成本，它确实能抵御交易摩擦。如果盈亏平衡点仅略高于合理成本范围，就不能称其为“有利润但空间很窄”；这意味着策略结果取决于无人能确定的假设，应当如实说明，而不是引用无摩擦条件下的数值并附上一条脚注。
#
# 本阶段无法告诉读者市场开始明显感受到交易规模后的实际成本。此处每个数值都与换手呈线性关系：持仓翻倍，成本也翻倍。订单相对于可用深度变大后，真实滑点的增长会更快，因此这条曲线给出的规模成本下界；对大额交易者而言，曲线穿过零点的位置过于乐观。本案例研究没有测量市场冲击；若把盈亏平衡点当作策略容量上限，就是把它解读成了数据中并不存在的内容。

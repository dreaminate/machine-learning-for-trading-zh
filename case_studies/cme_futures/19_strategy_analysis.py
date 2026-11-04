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
# <a id="cme-futures-strategy-analysis"></a>
#
# # CME 期货：策略分析
#
# 前四个笔记本各自生成并登记了一组完整的验证回测：覆盖所有模型配置和检查点的等权信号基线、应用于信号短名单的其他配置器、交易成本网格，以及持仓风险覆盖。本笔记本会读取这些已登记结果，并从中确定一个案例研究配置。
#
# 案例研究配置由模型配置（模型族、设置和预测所来自的训练检查点）以及应用于它的信号、持仓规模和风险规则共同构成。最终选择的是信号、配置和风险覆盖各阶段中验证 Sharpe 最高的配置。成本敏感性回测是在已选配置上改变摩擦成本假设，因此它们用于描述该配置，而不是与之竞争，也不属于候选池。
#
# 两个收益期限会放在一起比较并选择。期限本身是配置的一部分，因此会从获胜行中读取，而不是事先固定。
#
# 留出期是一个更晚的日期范围，此前所有笔记本都没有使用过它。该期间只对选定配置评估一次，而且结果可能与验证结果不同。这种差异应作为结果报告，而不是据此重新选择。
#
# 前置要求：`13_backtest`、`14_portfolio_management`、`15_risk_management` 和 `16_costs`。

# %%
"""选择并描述一个 CME 期货案例研究配置。"""

import plotly.express as px
import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    final_selection_candidate_set,
    final_validation_candidate_set,
    final_validation_results,
    open_study,
    product_universe_table,
    selection_catalog,
)
from case_studies.research import OfficialPopulation, Result
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from case_studies.utils.uncertainty import ENTIRE_REGISTRY
from utils.style import COLORS

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 本笔记本冻结的逐标签候选集也以名称为键保持不可变，理由与上述种群相同：若名称已存在而成员列表发生变化，`CandidateSet.create` 会拒绝写入。此前没有参数传入该函数，因此任何成员变动的运行——扩大扫描范围必然会造成这种变化——都会在拟合完成后的冻结步骤停止，且没有参数可以处理这种情况。
#
# 每个名称都映射到本次运行要退役的版本。`"live"` 会沿用系谱并查询当前版本，因此不会过期；若直接指定最新版本，只有在下次发布之前才有效，因为 `create` 只接受当前版本。该声明会经由 `candidate_set_supersedes` 解析，而不是直接传入；因此，读者从无版本可替代、通常甚至没有 `candidate_sets` 表的干净副本运行时，会发布第一代，而不会遭到拒绝。成员未变的重跑不会读取该参数：候选集哈希由成员及其约定计算，现有名称绑定会返回已有结果。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-pre-overlay-fwd_ret_5d-v1": "live",
    "cme_futures-pre-overlay-fwd_ret_21d-v1": "live",
    "cme_futures-final-validation-fwd_ret_5d-v1": "live",
    "cme_futures-final-validation-fwd_ret_21d-v1": "live",
    "cme_futures-final-selection-v1": "live",
}

# %% [markdown]
# <a id="the-pool-the-configuration-is-selected-from"></a>
#
# ## 配置从哪个候选池中选出
#
# 每个逐标签候选池都会打开三个阶段的种群；若有任何成员缺失、不完整或是在预览身份下生成，流程就会失败。将两个期限合并为一个不可变集合，可以准确记录比较了哪些结果；之后即可使用相同成员重复该选择，而不依赖注册表当时存有的内容。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %% [markdown]
# 只有正式候选池才会作为不可变集合发布。预览运行不会发布候选集——候选集不能包含预览成员——因此其候选池由自己的缩减运行结果构成，下方的 `candidate_set_hash` 列为 null。无论哪种情况，下游流程（包括排序规则）都相同；区别仅在于之后能否按名称重新打开该候选池。

# %%
if EXECUTION_TIER == "canonical":
    per_label = {
        label: final_validation_candidate_set(
            study, label=label, supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
        )
        for label in labels
    }
    per_label_results = {
        label: tuple(Result.open(study, value) for value in pool_set.members)
        for label, pool_set in per_label.items()
    }
    candidates = final_selection_candidate_set(study, supersedes_by_set=SUPERSEDES_CANDIDATE_SETS)
    pool_results = tuple(Result.open(study, value) for value in candidates.members)
    pool_identity = candidates.hash
    per_label_identity = {label: pool_set.hash for label, pool_set in per_label.items()}
else:
    per_label_results = {
        label: final_validation_results(study, label=label, execution_tier=EXECUTION_TIER)
        for label in labels
    }
    pool_results = tuple(result for results in per_label_results.values() for result in results)
    pool_identity = None
    per_label_identity = dict.fromkeys(labels)
pool = selection_catalog(study, (result.hash for result in pool_results))
pool_size = pl.DataFrame(
    [
        {
            "label": label,
            "candidates": len(results),
            "candidate_set_hash": per_label_identity[label],
        }
        for label, results in per_label_results.items()
    ],
    schema={"label": pl.String, "candidates": pl.Int64, "candidate_set_hash": pl.String},
).sort("label")

# %% [markdown]
# <a id="the-selection-correction-and-the-paired-comparisons"></a>
#
# ## 选择校正与配对比较
#
# 本笔记本报告的统计量来自注册表中的两张表，而不是在此处重新计算：`cohort_metrics` 保存各个队列领先者的 deflated Sharpe，`backtest_paired_metrics` 保存已登记收益序列之间的 bootstrap 比较。截至 2026-08-31，这两张表在此处都为空，因此 README 早期版本引用的去偏数值没有实际计算结果支撑。原因不是计算错误，而是本笔记本从未调用相关计算；`etfs`、`fx_pairs` 和 `us_firm_characteristics` 都会调用。
#
# `compute_and_register` 会刷新整张表，而不是只刷新一行，因此不会报告过时的领先者。`populate_paired_metrics` 会按比较类型各写入一行，包括 `val_rank1_self`：将所选配置的验证收益序列与其自身的留出重放进行比较。这是验证到留出问题的配对形式，也是诚实回答该问题的唯一方式。比较两个点估计并不是同一个问题：留出窗口较短，因此差异包含点估计本身未显示的抽样误差。
#
# 此处先解析所选配置，而不是等到更后面，因为 `populate_paired_metrics` 需要它。若省略该配置，流程不会失败，而会退回到按原始 Sharpe 对注册表排序；在此注册表上，原始排序会选出 `latent_factors`/`sdf` 的 `fwd_ret_21d` 配置，而正式解析器选出的是 `gbm`/`leaves_31_mse` 的 `fwd_ret_5d` 配置。这样一来，配对行就会比较章节没有报告的策略，却放在声称描述已报告策略的标题下。这与下文留出查询中记录的分歧相同，只是发生在另一张表中。
#
# `replace_all=True` 会将该调用作为快照整体替换，而不是插入。注册操作按成对键执行 upsert，因此无法移除前一次选择写入的行；若不先清除，按原始 Sharpe 选出的键值对就会与所选配置的键值对并存。
#
# `prediction_hashes` 会将队列范围限制在本笔记本自己的候选池内。在当前注册表中，它不会改变结果——队列本来就是该候选池的严格子集，因为注册表是从空状态重建的，不含任何已退役版本。这是注册表当前状态带来的性质，而不是该调用本身的保证：若不传此参数，注册表中遗留的已替代版本会扩大 K，甚至可能直接成为队列领先者；本笔记本发布的去偏值也会基于候选池之外的版本计算。偶然正确不等于正确。

# %%
carrier = resolve_solvent_carrier("cme_futures")
cohort_counts = compute_and_register(
    "cme_futures",
    prediction_hashes=pool.get_column("prediction_hash").unique().to_list(),
    verbose=False,
)
# 上面的队列调用限定在已报告的候选池中，而此处不会限定：配对项从每个已登记预测集中选择。此范围是明确写出的，而不是默认值；若要缩小范围，应作为另一项决定单独处理。
paired_rows = populate_paired_metrics(
    "cme_futures",
    carrier=carrier,
    replace_all=True,
    prediction_hashes=ENTIRE_REGISTRY,
    verbose=False,
)
print(f"cohort_metrics: {sum(cohort_counts[k] for k in ('family', 'stagelabel', 'label'))} rows")
print(f"backtest_paired_metrics: {sum(1 for r in paired_rows if 'skip' not in r)} pairs")

# %% tags=["results"]
pool_size

# %% [markdown]
# <a id="what-each-selection-stage-contributed"></a>
#
# ## 各筛选阶段的贡献
#
# 三个阶段依次运行，每个阶段只处理前一阶段留下的候选项。基线阶段保留所有配置和检查点，并采用等权。配置阶段处理该阶段中表现最强的不同配置；风险覆盖阶段则按每个期限处理迄今为止的最强结果。因此，后续阶段的候选数远少于第一阶段；模型固定后，同一阶段内结果的分散程度显示了持仓规模和风险规则对结果的影响。
#
# **不能跨阶段比较中位数。** 每个阶段都基于前一阶段留下的候选项运行，而这些候选项正是按表中报告的同一个验证 Sharpe 选出的；因此，候选池通过对正在汇总的数值进行筛选，从 496 缩减到 60，再缩减到 14。对 `fwd_ret_21d` 而言，中位数沿这个不断缩小的候选池从 -0.392 上升至 0.192，再升至 1.010；这几乎完全是筛选的结果，而非持仓规模方法或风险规则的作用。各阶段能够支持的是行内比较：14 个风险覆盖共享同一个模型、信号和持仓规模规则，但结果仍从 0.322 跨到 1.274；这一范围由持仓风险规则单独造成。

# %%
stage_summary = (
    pool.group_by("label", "stage")
    .agg(
        pl.len().alias("candidates"),
        pl.col("sharpe").min().alias("min_sharpe"),
        pl.col("sharpe").median().alias("median_sharpe"),
        pl.col("sharpe").max().alias("max_sharpe"),
    )
    .sort("label", "stage")
)

# %% tags=["results"]
stage_summary

# %% tags=["results"]
fig = px.strip(
    pool.to_pandas(),
    x="stage",
    y="sharpe",
    color="label",
    stripmode="overlay",
    category_orders={"stage": ["signal", "allocation", "risk_overlay"]},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"]],
    labels={"stage": "Selection stage", "sharpe": "Validation Sharpe", "label": "Return horizon"},
)
fig.update_layout(
    title="Validation Sharpe by selection stage and return horizon",
    height=420,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.show()

# %% [markdown]
# <a id="the-selected-configuration"></a>
#
# ## 选中的配置
#
# 配置由共享解析器 `resolve_solvent_carrier` 选出，而不是直接按此候选池中的 Sharpe 列排序。此处两者结果并不一致：按该列排序会选出 `latent_factors`/`sdf` 的 `fwd_ret_21d` 配置，Sharpe 为 1.274；解析器则选出 `gbm`/`leaves_31_mse` 的 `fwd_ret_5d` 配置，其原始 Sharpe 为 1.236，在所有候选项共同覆盖的 1,270 个交易时段上比较后变为 1.294。同一注册表中却选出不同的模型族和期限。
#
# 应优先使用解析器，原因就在于它会重新排序。若各配置的回测覆盖区间不同，就不能直接比较它们各自在可用历史上计算的 Sharpe；直接按原始列排序，会悄悄偏袒窗口最有利的候选项。若所选配置已无偿付能力，解析器也会拒绝它，而不是报告该配置。
#
# 这不仅关系到排序是否正确。`17_holdout_predictions` 和 `18_holdout_backtest` 也通过相同方式解析配置，因此若本笔记本另设一套选择规则，就会让 `select_holdout_self_backtest` 查找一个这两个笔记本从未运行过的配置的留出重放。查询结果会是 `None`，而本笔记本会报告尚未生成留出结果，即使该结果实际已在注册表中。
#
# 无论如何，预测检查点都是身份的一部分：同一训练模型在不同检查点对应两种不同配置；若留出集只按训练模型匹配，可能会落到与所选配置不同的检查点。

# %%
selected = next(
    (result for result in pool_results if result.hash == carrier["val_backtest_hash"]), None
)
if selected is None:
    raise RuntimeError(
        f"the resolved configuration {carrier['val_backtest_hash']} ({carrier['family']}/"
        f"{carrier['config_name']}, {carrier['label']}, stage {carrier['val_stage']}) is not in "
        "this notebook's pool. The pool and the shared resolver are reading the same registry, so "
        "they disagree about which stages are selected from, and the holdout notebooks followed "
        "the resolver."
    )
selected_row = pool.filter(pl.col("backtest_hash") == selected.hash)
selected_label = selected_row.item(0, "label")
selected_strategy = selected.spec()["strategy"]

# %% tags=["results"]
selected_row

# %% tags=["results"]
pl.DataFrame(
    [
        {
            "candidate_set_hash": pool_identity,
            "candidates_compared": len(pool_results),
            "label": selected_label,
            "signal": str(selected_strategy["signal"]),
            "allocation": str(selected_strategy.get("allocation")),
            "risk": str(selected_strategy.get("risk")),
        }
    ]
)

# %% [markdown]
# <a id="what-friction-costs-this-configuration"></a>
#
# ## 交易摩擦会给该配置带来什么成本
#
# 成本网格作用于本案例研究最终采用的唯一配置——即上方选出的同一配置；该配置跨标签解析，并保留风险覆盖进行定价。模型、持仓规模、风险规则和合约规格均固定，只改变全包成本假设。佣金和滑点各占报告成本的一半。只生成一条曲线，而不是每个期限各一条：因为只有一个策略，所选配置不对应的标签不会产生任何成本记录。

# %%
if EXECUTION_TIER == "canonical":
    cost_population = OfficialPopulation.one(study, name="cme_futures-cost-validation-v1")
    cost_members = list(cost_population.require_complete())
else:
    cost_members = (
        study.backtests.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "cost_sensitivity")
            & pl.col("complete")
        )
        .get_column("backtest_hash")
        .to_list()
    )
cost_curve = (
    study.backtests.table(include_preview=True)
    .filter(pl.col("backtest_hash").is_in(cost_members) & (pl.col("label") == selected_label))
    .with_columns(
        (
            pl.col("spec_json")
            .str.json_path_match("$.decision_artifact.parameters.costs.commission_bps")
            .cast(pl.Float64)
            + pl.col("spec_json")
            .str.json_path_match("$.decision_artifact.parameters.costs.slippage_bps")
            .cast(pl.Float64)
        ).alias("total_cost_bps")
    )
    .select("total_cost_bps", "sharpe", "total_return", "num_trades", "backtest_hash")
    .sort("total_cost_bps")
)
if cost_curve.is_empty():
    raise RuntimeError(f"the cost population contains no member for {selected_label!r}")
# `json_path_match` 若在文档中找不到路径，会返回 null 而非抛出异常；null + null 仍为 null。因此，从错误位置读取网格值会得到一个行数完整、但成本轴全为空的数据框。上方的非空检查仍会通过，下面的曲线却没有可绘制的数据。此处应拒绝这种结果。
if cost_curve.get_column("total_cost_bps").null_count():
    raise RuntimeError(
        "cost members record no all-in cost at "
        "$.decision_artifact.parameters.costs; the cost curve has no axis"
    )

# %% tags=["results"]
cost_curve

# %% tags=["results"]
fig = px.line(
    cost_curve.to_pandas(),
    x="total_cost_bps",
    y="sharpe",
    markers=True,
    labels={"total_cost_bps": "All-in cost (bps per trade)", "sharpe": "Validation Sharpe"},
    color_discrete_sequence=[COLORS["copper"]],
)
fig.update_layout(
    title="Validation Sharpe across the all-in transaction-cost grid",
    height=380,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.show()

# %% [markdown]
# <a id="the-holdout"></a>
#
# ## 留出集
#
# 留出集只评估一个配置：验证回测选出的配置。它是在基线、持仓规模、配置和风险管理阶段中验证回测 Sharpe 最高的配置，并且在任何留出工件生成前就已固定。
#
# 留出集之所以不会变成搜索维度，靠的是选择规则的方向，而不是一道门禁。排序只读取验证行；下方的留出记录通过匹配所选策略规格来查找，绝不会挑选留出回测得分最高者。因此，留出数值不会改变此处报告的配置。
#
# 留出集并非只能使用一次。若发现留出结果有误，就删除并重新生成；真正会让数值无法解释的，是在该窗口上评估多个配置后再报告最优者，而选择规则禁止的正是这种做法。留出笔记本负责生成记录，本笔记本负责读取；若留出笔记本尚未运行，表格就为空，上方的验证结果仍独立成立。

# %% tags=["results"]
# `select_holdout_self_backtest` 是所有策略分析笔记本共用的解析器。它接收本笔记本已经作出的选择，并查找一个留出回测：该回测使用相同的策略规格、配置和检查点，且其训练运行自身的交叉验证声明了留出折。若不存在这样的运行，它返回 None；若存在两个，则抛出错误，而不自行择一。
#
# 此处刻意调用共享解析器，而不是重新推导系谱。并列的第二套实现可能在编写时所依据的注册表上与第一套一致，却在下一份注册表上发生偏离；若这一查找出现偏差，留出数值就会被归到错误配置名下。
holdout_backtest_hash = select_holdout_self_backtest("cme_futures", selected.hash)
print(
    f"Selected validation backtest: {selected.hash}  ({selected_label})\n"
    f"Holdout replay: {holdout_backtest_hash or 'not produced yet'}"
)

# %% tags=["results"]
if holdout_backtest_hash is None:
    comparison = pl.DataFrame()
else:
    evaluated = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash") == holdout_backtest_hash
    )
    comparison = pl.concat(
        [
            selected_row.select("label", "sharpe", "max_drawdown", "num_trades").with_columns(
                pl.lit("validation").alias("split")
            ),
            evaluated.select("label", "sharpe", "max_drawdown", "num_trades").with_columns(
                pl.lit("holdout").alias("split")
            ),
        ]
    ).select("split", "label", "sharpe", "max_drawdown", "num_trades")
comparison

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
# <a id="us-equities-panel-from-a-ranking-to-a-book-at-equal-weight"></a>
#
# # 美国股票面板：从股票排序到等权组合
#
# 此前的所有笔记本都产生了**预测**：每个股票-交易日对应一个数值，表示模型预计该股票的相对排名。到此为止，还没有任何模型实际持有仓位。本笔记本将排名转化为投资组合，也是本案例研究首次用资金收益而非相关性来衡量结果。
#
# **这里有意采用最简单的规则。** 每个再平衡日，按模型预测值对股票排序，做多排名前 *k* 只、做空排名后 *k* 只，并为每个仓位投入相同金额。不按置信度调整权重、不进行风险目标管理，也不添加叠加策略——这些内容留给后续两本笔记本，并分别与此处的结果比较。
#
# **等权是合适的基准，而非弱基准。** 仓位规则可能美化或掩盖排名能力，因此用复杂的配置器衡量模型会混淆两种因素。等权引入的额外设定最少：其他条件都相同，这里的模型差异就是排名差异。它也最难被偶然击败，因此 [`17_portfolio_management`](17_portfolio_management.ipynb) 中的比较才有意义。
#
# **每个模型总体中的每个成员都会回测，而非只回测入围名单。** 即使模型的信息系数较低，也仍会运行，因为排序准确率和策略表现是两个不同问题：模型可能能很好地排列横截面，却频繁换手到收益全被换手成本消耗；也可能排序能力一般，却能持有有效的投资组合。回测前先按排序指标筛选模型，就是用第一个问题的答案替代第二个问题的答案。
#
# **真正的模型选择从这里开始。** 此前每本笔记本都说“选择在 `16_backtest` 中进行”。本笔记本生成用于选择的验证集回测；实际选择由后续策略笔记本在此处冻结的总体中完成。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 描述如何将横截面排序转化为多空组合，并列出每次再平衡必须作出的决策。
# - 说明为何最简单的仓位规则适合作为基准，以及使用复杂配置器进行比较会混淆什么。
# - 说明为何要回测整个模型总体，而不是只回测按排序能力挑出的短名单。
# - 阅读不同模型和 top-*k* 组合上的验证夏普比率，并说明每个维度改变了什么。
#
# **教材对应内容**：第 16 章第 16.4 至 16.8 节。
#
# **先修要求**：模型笔记本——[`06_linear`](06_linear.ipynb) 至 [`13b_ipca`](13b_ipca.ipynb)——已冻结下方列出的具名预测集，且 [`15_model_analysis`](15_model_analysis.ipynb) 已确认每个集合完整。
#
# **写出内容**：每个预测集成员和 top-*k* 组合写出一项验证回测，存放在 `run_log/registry.db` 中，并按标签冻结为一个具名基准集合。 [`17_portfolio_management`](17_portfolio_management.ipynb) 会调整此处胜出模型的仓位配置；[`18_risk_management`](18_risk_management.ipynb) 会叠加风险控制；[`19_costs`](19_costs.ipynb) 会计入交易成本。

# %%
"""生成完整的美国股票等权验证基准。"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    CandidateSet,
    OfficialPopulation,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    run_backtests,
)
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.sweep_config import get_entry_schemes_for
from utils.style import COLORS, add_message_title, show_with_alt, zero_line

# %% [markdown]
# <a id="which-prediction-sets-enter-the-pool"></a>
#
# ### 哪些预测集进入候选池
#
# 每个模型笔记本都会按标签和模型族将结果冻结在一个名称下；下方列表就是本基准要排序的候选池。列表中缺少某个名称，表示对应模型族不会参与竞争；因此该列表声明了策略链可以从哪些结果中进行选择。
#
# **周频实验有意不在候选池中。** [`12_dl_weekly`](12_dl_weekly.ipynb) 在周五网格上拟合 `fwd_ret_5d`，其标签名称与下方日频模型相同。若将它们放在一起排序，比较的就是不同决策日期集合上的结果——一个每天评分，另一个约五天才评分一次——并会将日期集合差异误读为模型差异。周频实验仍会运行并登记，但不会作为此处的候选。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PREDICTION_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-v1",
    "us-equities-fwd-ret-5d-linear-v1",
    "us-equities-fwd-ret-21d-linear-v1",
    "us-equities-fwd-ret-1d-gbm-v1",
    "us-equities-fwd-ret-5d-gbm-v1",
    "us-equities-fwd-ret-21d-gbm-v1",
    "us-equities-fwd-ret-1d-tabular-dl-v1",
    "us-equities-fwd-ret-1d-nlinear-v1",
    "us-equities-fwd-ret-1d-lstm-v1",
    "us-equities-fwd-ret-1d-pca-v1",
    "us-equities-fwd-ret-1d-ipca-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# WORKSPACE 为空表示本次运行会将结果写入案例研究自身的存储位置，这是规范
# 生产运行所需的方式。任何其他值都会将写入重定向到指定位置，无论执行层级如何；
# 这也使得全规模演练能够与已发布结果进行比较，
# 而不会对其造成影响。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_FAMILIES = []
PREVIEW_CONFIG_NAMES = []
PREVIEW_MAX_PREDICTIONS = 0
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="2-every-model-no-shortlist"></a>
#
# ## 2. 回测所有模型，不设短名单
#
# 上方的具名集合会被打开并检查成员完整性，每个成员都会继续进入回测。两个执行层级都通过 `open_study` 解析研究对象；它就地读取标签和特征，只将写入重定向到其他位置，因此预览运行与规范运行评分所用的输入相同，也无法覆盖规范结果。
#
# 此处不会根据预测指标筛选模型，原因见前言：模型即使能很好地排列横截面，仍可能换手过高，以至于收益被完全消耗；排序能力一般的模型也可能持有表现良好的投资组合。设计要避免的，正是用第一个问题的答案决定第二个问题。

# %%
preview_filters = bool(PREVIEW_LABELS or PREVIEW_FAMILIES or PREVIEW_CONFIG_NAMES)
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if preview_filters or PREVIEW_MAX_PREDICTIONS or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not PREDICTION_SET_NAMES or len(PREDICTION_SET_NAMES) != len(set(PREDICTION_SET_NAMES)):
        raise ValueError("Canonical execution requires unique named prediction sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if not preview_filters or PREVIEW_MAX_PREDICTIONS < 1 or MAX_SYMBOLS < 1:
        raise ValueError(
            "Preview execution requires a catalog filter, prediction limit, and symbol limit"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-rows-can-be-backtested-at-all"></a>
#
# ## 3. 哪些行有资格进入回测
#
# 只有在验证集上完成评分、覆盖完整，且执行层级与本次运行相符的预测行才符合资格。任何一项不满足都不意味着候选模型较弱；这样的行会改变总体所代表的含义，因此运行会直接拒绝，而不会悄然将其删除。

# %%
prediction_catalog = study.predictions.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    prediction_sets = tuple(CandidateSet.one(study, name=name) for name in PREDICTION_SET_NAMES)
    if any(result_set.member_kind != "prediction" for result_set in prediction_sets):
        raise ValueError("Every declared input set must contain predictions")
    prediction_members = tuple(
        member for result_set in prediction_sets for member in result_set.members
    )
    if len(prediction_members) != len(set(prediction_members)):
        raise ValueError("Declared prediction sets overlap")
    predictions = prediction_catalog.filter(pl.col("prediction_hash").is_in(prediction_members))
    if predictions.height != len(prediction_members):
        raise ValueError("The prediction catalog does not contain every declared member")
else:
    predictions = prediction_catalog.filter(pl.col("execution_tier") == "preview")
    if PREVIEW_LABELS:
        predictions = predictions.filter(pl.col("label").is_in(PREVIEW_LABELS))
    if PREVIEW_FAMILIES:
        predictions = predictions.filter(pl.col("family").is_in(PREVIEW_FAMILIES))
    if PREVIEW_CONFIG_NAMES:
        predictions = predictions.filter(pl.col("config_name").is_in(PREVIEW_CONFIG_NAMES))
    predictions = predictions.sort("prediction_hash").head(PREVIEW_MAX_PREDICTIONS)

ineligible = predictions.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("complete")
)
if predictions.is_empty() or not ineligible.is_empty():
    raise ValueError(
        "The baseline requires complete validation predictions from one execution tier"
    )

# %% [markdown]
# 选中的行会列出进入基准回测的模型族、配置、标签、检查点，以及确切结果身份标识。

# %% tags=["results"]
prediction_population = predictions.select(
    "family",
    "config_name",
    "label",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
).sort("label", "family", "config_name", "checkpoint_value", "prediction_hash")
prediction_population

# %% [markdown]
# <a id="4-planning-the-backtests-before-running-any"></a>
#
# ## 4. 先规划所有回测，再开始运行
#
# 每个预测行与每个已声明的 top-*k* 组合都会构成一项计划回测，并且所有身份标识都会在首项回测开始前写下。这样，结果不足的运行会明确显示为失败，而不是规模较小的实验；中断后也能通过补跑缺失项来恢复。
#
# **top-*k* 网格是策略决策，而非调参旋钮。** 每侧持有 20 只与每侧持有 50 只属于不同策略，集中度和换手率都不同；因此两种策略都应回测，而不是预先选定一种。
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指定本次运行要替代的那一代结果。总体和候选集都不可变，因此重跑若包含不同成员，就必须说明要替代哪个快照，否则注册表会拒绝写入。两者默认都留空，适用于首次运行和读者的干净克隆；`population_supersedes` 和 `candidate_set_supersedes` 会在声明值将遭拒的情况下将其省略。

# %%
backtest_config = get_backtest_config(CASE_STUDY_ID)
planned_requests = []
plan_rows = []


def plan_baseline_member(label, prices, scheme, prediction_row):
    selected_prediction = predictions.filter(
        pl.col("prediction_hash") == prediction_row["prediction_hash"]
    )
    signal = {key: value for key, value in scheme.items() if key != "name"}
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        prices=prices,
        chapter="ch16",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One prediction and signal request must plan one backtest")
    expected_hash = plan.expected_hashes[0]
    request = {
        "label": label,
        "prediction_hash": prediction_row["prediction_hash"],
        "selection": selected_prediction,
        "signal_name": scheme["name"],
        "signal": signal,
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "family": prediction_row["family"],
        "config_name": prediction_row["config_name"],
        "checkpoint_kind": prediction_row["checkpoint_kind"],
        "checkpoint_value": prediction_row["checkpoint_value"],
        "signal": scheme["name"],
        "prediction_hash": prediction_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
for label in predictions.get_column("label").unique().sort().to_list():
    label_predictions = predictions.filter(pl.col("label") == label)
    prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        label,
        split="validation",
        max_symbols=MAX_SYMBOLS,
    )
    n_assets = prices.get_column("symbol").n_unique()
    schemes = get_entry_schemes_for(
        CASE_STUDY_ID,
        label,
        n_assets,
        long_short=backtest_config.long_short,
    )
    if not schemes or any(scheme["method"] != "equal_weight_top_k" for scheme in schemes):
        raise ValueError(f"{label} does not declare only equal-weight baseline schemes")
    for prediction_row in label_predictions.iter_rows(named=True):
        for scheme in schemes:
            request, row = plan_baseline_member(label, prices, scheme, prediction_row)
            planned_requests.append(request)
            plan_rows.append(row)
    del prices

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "family", "config_name", "checkpoint_value", "signal", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The baseline plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-baseline-v1"
    official_population = OfficialPopulation.create(
        study,
        name=population_name,
        supersedes=population_supersedes(
            study, name=population_name, declared=SUPERSEDES_POPULATION
        ),
        member_kind="backtest",
        members=tuple(planned_population.get_column("backtest_hash")),
    )

planned_population

# %% [markdown]
# <a id="5-running-them"></a>
#
# ## 5. 执行回测
#
# 每项计划回测都彼此独立，因此一项失败只会损失该成员，其余结果仍可用；声明的成员清单保持不变，重跑时只需补上缺失项。

# %%
execution_rows = []
failure_rows = []


def execute_baseline_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        prices=prices,
        chapter="ch16",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Baseline execution changed its planned identity")
    return {
        "label": request["label"],
        "prediction_hash": request["prediction_hash"],
        "signal": request["signal_name"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in predictions.get_column("label").unique().sort().to_list():
    prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        label,
        split="validation",
        max_symbols=MAX_SYMBOLS,
    )
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            execution_rows.append(execute_baseline_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "prediction_hash": request["prediction_hash"],
                    "signal": request["signal_name"],
                    "backtest_hash": request["expected_hash"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    del prices

# %% tags=["results"]
execution_diagnostics = pl.DataFrame(
    execution_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "signal": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "signal": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Baseline population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-baseline-sets"></a>
#
# ## 6. 命名基准集合
#
# 每个标签冻结一个具名集合，供后续笔记本读取。只有未缩小范围的规范运行会发布集合，因为一个名称不能先后指代不同的成员集合。
#
# **冻结也是可比性检查。** 此处没有预先声明哪些结果可比，因此 `CandidateSet.create` 要求所有协议字段在成员间完全相同：若两行是在不同的折上计算夏普比率，就不是同一对象的两种排序；这一检查会拒绝将它们冻结在同一集合中。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "signal").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The baseline catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-baseline-v1"
        result_set = study.backtests.freeze(
            completed.filter(pl.col("label") == label),
            name=result_set_name,
            supersedes=candidate_set_supersedes(
                study, name=result_set_name, declared=SUPERSEDES_SETS.get(result_set_name, "")
            ),
        )
        set_rows.append(
            {"label": label, "set_name": result_set.name, "members": len(result_set.members)}
        )

compatible_sets = pl.DataFrame(
    set_rows,
    schema={"label": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="7-what-came-out"></a>
#
# ## 7. 结果
#
# 每行对应一个模型、检查点和 top-*k* 组合。应分别沿两个维度读取结果：固定 top-*k* 向下比较不同模型，反映该模型排序的价值；固定模型横向比较不同 top-*k*，反映集中度对结果的影响。
#
# **这里的结果均为交易成本前的毛收益。** 每个数值都是投资组合在扣除换手成本前的收益。在三千只股票的面板上每日再平衡，这是一项刻意保留的大额成本；[`19_costs`](19_costs.ipynb) 会将其补回。

# %% tags=["results"]
groups = completed.select("label", "family").unique().sort("label", "family").rows(named=True)
fig, ax = plt.subplots(figsize=(9, 5))
for position, group in enumerate(groups):
    values = completed.filter(
        (pl.col("label") == group["label"]) & (pl.col("family") == group["family"])
    ).get_column("sharpe")
    jitter = (values.arg_sort().to_numpy() % 9 - 4) / 40
    ax.scatter(
        position + jitter,
        values.to_numpy(),
        alpha=0.45,
        s=18,
        color=COLORS["blue"],
        edgecolors="none",
    )
zero_line(ax)
ax.set_xticks(
    range(len(groups)),
    [f"{group['label']}\n{group['family']}" for group in groups],
)
ax.set_xlim(-0.5, len(groups) - 0.5)
ax.set_ylabel("Validation Sharpe")
add_message_title(
    ax,
    "Validation Sharpe of the equal-weight backtests, by label and family",
    subtitle="One point per complete equal-weight validation backtest, gross of costs",
)
show_with_alt(
    fig,
    "A strip plot with one column per label and model family. Each point is one complete "
    "equal-weight validation backtest, placed at its Sharpe ratio on the vertical axis and "
    "spread horizontally within its column so overlapping points stay visible. A dashed "
    "horizontal reference line marks zero.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **排序和策略不是一回事；二者的差异在这里显现。** 每个模型都按排列横截面的能力评分；实际收益则取决于排名以及排名变化的频率，因为每次变化都会产生交易。模型可能排序很好，却过度换手到收益都被换手成本消耗；此前的笔记本无法揭示这一点。
#
# **等权让比较聚焦于模型。** 除预测值外，此处不根据数据估计任何东西，因此两行之间的差异就反映了两种排序的差异。后续增加的每项仓位规则都必须证明自己在此基础上有所改进。
#
# **top-*k* 是策略维度，而不是调参维度。** 每侧持有 20 只与每侧持有 50 只属于不同策略，集中度、换手率和容量都不同；因此两种策略都要回测，而非预先选定一种。
#
# **此处的结果全部是毛收益。** 尚未扣除佣金、价差或空头借券成本。在覆盖三千只股票、每日再平衡的多空组合上，这种遗漏很大；[`19_costs`](19_costs.ipynb) 会将成本补回。在此之前，页面上的任何数字都不是实际可获得的收益。
#
# **已知局限。** 案例研究运行至本笔记本时，验证折已被反复查看，因此验证夏普比率属于选择统计量，而非未来表现估计；留出期只会在最后打开一次，用于检验验证结果选出的策略，这是此处唯一直接反映表现而非选择的环节。组合按固定时间表再平衡且没有容量约束，因此无论个股成交量是否足以承接目标仓位，都会按规则所示规模建立仓位。
#
# **后续**：[`17_portfolio_management`](17_portfolio_management.ipynb) 保留这些名称，并调整它们之间的资金分配方式。

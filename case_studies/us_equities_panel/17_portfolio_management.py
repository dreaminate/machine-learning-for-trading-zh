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
# <a id="us-equities-panel-the-same-names-sized-differently"></a>
#
# # 美国股票面板：相同股票，仓位不同
#
# [`16_backtest`](16_backtest.ipynb) 为每个仓位投入相同金额。这是最简单的规则，但它隐含了一项值得说清的假设：模型排第一的股票与排第五十的股票应得到相同资本配置；波动平静的股票与剧烈波动的股票也一样。
#
# 本笔记本保留相同的股票，只改变资金分配方式。模型、检查点、再平衡日期和持有的股票都保持不变；变化的只有每只股票得到多少资金。本案例在 `config/setup.yaml` 声明的每种仓位配置规则都会应用，它们从三个不同角度回答这一问题：
#
# - **依据预测值配置。** `score_weighted` 会为模型更有信心的股票分配更多资本，因此它使用预测值的幅度，而不仅是排序。`conformal_weighted` 依据预测的不确定性，而非预测值大小：按预测区间宽度的倒数为股票配置资金，因此模型越不确定的股票分配越少。取倒数前，会将区间宽度下限设为当日横截面第 1 百分位数，以免某只置信度异常高的股票占满整个多空一侧；这一处理只使用当日区间，不会读取之后日期的数据。该区间正是 [`15_model_analysis`](15_model_analysis.ipynb) 检查过校准情况的区间，因此那里的检查在此处很重要。
# - **依据个股自身波动率配置。** `inverse_vol` 会降低高波动股票的资金配置，使每个仓位贡献相近的变动幅度，而不是投入相同金额。此处实现的 `risk_parity` 采用相同思路，但对波动率使用更大的指数，从而近似实现风险贡献均衡，而无需估计股票间的共同变动。
# - **依据股票间的共同变动配置。** `mvo_ledoit_wolf` 和 `hrp` 会读取协方差矩阵，因此只有它们能识别始终共同变动的两只股票实质上是同一笔押注、却被重复持有。这是以上规则都看不到的性质，也需要估计。这两种方法需要先积累历史数据才能作出配置，而且所需历史长度由各自配置声明，而不是预先假定。
#
# **此处不再运行等权，因为等权回测已经完成。** 它是所有结果所依据的基准，每一行都会与之比较；[`16_backtest`](16_backtest.ipynb) 已运行等权策略。
#
# **先筛出短名单，本身就是一次重要决策。** 若对整个模型总体的每个成员都应用每种仓位配置规则，已有的大网格还要乘以 7。因此，此处只保留每个不同模型配置中验证夏普比率最高的成员；这意味着仓位配置规则只在等权已经偏好的策略上比较。若某种规则能挽救被等权埋没的模型，本设计就无法发现。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说出等权组合对各仓位作出的假设，以及每类配置规则会用什么取代该假设。
# - 说明读取协方差矩阵的配置规则能看到什么、逐股票配置规则看不到什么；它又需要什么信息，以及哪些已声明规则会读取协方差矩阵。
# - 解释为何每种配置规则要单独声明回看窗口，而不是共用一个；共用窗口会如何悄然影响历史需求较少的规则。
# - 说明按基准夏普比率筛出的短名单，会使本次比较无法发现什么。
#
# **教材对应内容**：第 17 章第 17.2 至 17.8 节。
#
# **先修要求**：[`16_backtest`](16_backtest.ipynb) 已冻结本笔记本所读取的等权基准集合。
#
# **写出内容**：每个入围配置与仓位配置规则的组合写出一项验证回测，存放在 `run_log/registry.db` 中，并按标签冻结为一个具名配置集合。 [`18_risk_management`](18_risk_management.ipynb) 接着读取这些集合。

# %%
"""生成美国股票仓位配置阶段的验证总体。"""

import json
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
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.notebook_contracts import degenerate_prediction_hashes
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_n_predictions,
    top_n_cap,
)
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# WORKSPACE 为空时，本次运行会将结果写入案例研究自身的存储位置，这是规范
# 生产执行所需的方式。任何其他值都会在指定位置写入结果，不论执行层级；
# 这也使得可以在全规模下进行演练，并与已发布结果比较，
# 同时不会对已发布结果造成影响。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_BASELINE_ROWS = 0
PREVIEW_MAX_ALLOCATORS = 0
MAX_SYMBOLS = 0
# None 表示使用 `setup.yaml` 声明的持仓数量上限；整数值会覆盖它。本处显式声明此参数，是因为
# papermill 只会绑定参数单元中已存在的名称；若向未声明 TOP_N_PREDICTIONS 的笔记本传入该参数，
# 它会继续使用已声明的宽度并以退出码 0 结束。
TOP_N_PREDICTIONS = None

# %% [markdown]
# <a id="2-the-baseline-this-notebook-varies"></a>
#
# ## 2. 本笔记本要调整的基准
#
# 等权基准集合会先打开并检查完整性。下文只改变这些基准的一项内容；若此处缺少数据，就会悄然缩小仓位配置规则的比较范围。

# %% [markdown]
# 两个执行层级都会通过 `open_study` 解析研究对象。该函数就地读取标签和特征，只将写入重定向到其他位置，因此预览运行与规范运行评分所用的输入相同，也无法覆盖规范结果。

# %%
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS or PREVIEW_MAX_ALLOCATORS or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not BASELINE_SET_NAMES or len(BASELINE_SET_NAMES) != len(set(BASELINE_SET_NAMES)):
        raise ValueError("Canonical execution requires unique named baseline sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if (
        not PREVIEW_LABELS
        or PREVIEW_MAX_BASELINE_ROWS < 1
        or PREVIEW_MAX_ALLOCATORS < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, allocator, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-baseline-rows-can-be-re-sized"></a>
#
# ## 3. 哪些基准行可以重新配置仓位
#
# 行必须完整、属于验证集，并且由本次运行的执行层级产生。任何一项不满足，运行都会拒绝该行而非将其删除；因此，下方短名单所依据的总体与声明一致。

# %%
backtest_catalog = study.backtests.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    baseline_sets = tuple(CandidateSet.one(study, name=name) for name in BASELINE_SET_NAMES)
    if any(result_set.member_kind != "backtest" for result_set in baseline_sets):
        raise ValueError("Every declared baseline set must contain backtests")
    baseline_members = tuple(
        member for result_set in baseline_sets for member in result_set.members
    )
    if len(baseline_members) != len(set(baseline_members)):
        raise ValueError("Declared baseline sets overlap")
    baseline = backtest_catalog.filter(pl.col("backtest_hash").is_in(baseline_members))
    if baseline.height != len(baseline_members):
        raise ValueError("The backtest catalog does not contain every baseline member")
else:
    baseline = (
        backtest_catalog.filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "signal")
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_BASELINE_ROWS)
    )

ineligible = baseline.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | (pl.col("stage") != "signal")
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if baseline.is_empty() or not ineligible.is_empty():
    raise ValueError("Allocation requires complete finite equal-weight validation rows")

# %% [markdown]
# <a id="3b-the-rows-that-rank-but-do-not-forecast"></a>
#
# ## 3b. 只会排序、却没有预测能力的行
#
# 若某个正则化线性模型在一折中将所有系数都压到零，就会在该折对所有股票预测同一个常数。回测仍会运行：常数分数无法产生排序，因此 top-*k* 规则会按平分时的顺序选中某些股票，组合便变成缓慢变化的买入并持有策略。此处这种组合的夏普比率看起来很不错，因为它只交易了 5,761 次，而非 121,521 次，几乎没有支付那些主导真实候选结果的成本。
#
# **这是剔除，不是拒绝。** 上方这些行是基准总体中的合法成员，生成它们的网格本身没有退化过滤——这与 `nasdaq100_microstructure/14_backtest` 在使用时补上的检查存在同一缺口。需要避免的是让这些行进入排行榜：`selectable_validation_candidates` 在解析承载集合时已经会拒绝它们；若此处不剔除，仓位配置比较与承载集合会对哪些配置存在产生不同认定。

# %%
degenerate = degenerate_prediction_hashes(study.root)
excluded = baseline.filter(pl.col("prediction_hash").is_in(degenerate))
baseline = baseline.filter(~pl.col("prediction_hash").is_in(degenerate))
if baseline.is_empty():
    raise ValueError("Every baseline row is a constant-prediction set")
print(
    f"{excluded.height} of {excluded.height + baseline.height} baseline rows excluded as "
    f"constant-prediction sets, leaving {baseline.height}"
)
excluded.select("label", "family", "config_name", "prediction_hash", "sharpe", "max_drawdown")

# %% [markdown]
# <a id="4-the-shortlist-and-what-it-costs"></a>
#
# ## 4. 短名单，以及这样做的代价
#
# 每个不同模型配置只保留一行，按等权基准夏普比率选出。若不作短名单筛选，就必须将每种仓位配置规则应用于整个模型总体的每个成员，使原本很大的网格再乘以仓位配置规则数量。
#
# **这样做会让某类结果无法被发现，这一点必须明确。** 仓位配置规则只在等权已经排在前面的策略上比较。若某种配置规则的价值恰好是挽救一个被等权埋没的模型，本设计就无法发现它；因此，下方结果不能作为其不存在价值的证据。

# %% tags=["results"]
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
top_n = TOP_N_PREDICTIONS
label_cap = top_n_cap(top_n)
checkpoints_per_config = get_checkpoints_per_config(CASE_STUDY_ID)
if checkpoints_per_config != 1:
    raise ValueError(
        "backtest.sweep.checkpoints_per_config is "
        f"{checkpoints_per_config}; this notebook advances one checkpoint per "
        "model configuration"
    )
shortlist_parts = []
for label in baseline.get_column("label").unique().sort().to_list():
    ranked = baseline.filter(pl.col("label") == label).sort(
        "sharpe", "backtest_hash", descending=[True, False]
    )
    per_label = ranked.unique(
        subset=["family", "config_name"],
        keep="first",
        maintain_order=True,
    )
    # `top_n` 为 0 会返回所有配置，正如 `top_n_predictions.signal` 在 `setup.yaml` 中的设置所用语义。
    # 若直接将该值传给 `.head`，含义正好相反，空短名单会在下方触发错误
    # “the equal-weight baseline produced no allocation survivors”，
    # 从而将调用方声明的宽度错误地归咎于基准。
    if label_cap is not None:
        per_label = per_label.head(label_cap)
    shortlist_parts.append(per_label)
shortlist = pl.concat(shortlist_parts).sort("label", "sharpe", descending=[False, True])
if shortlist.is_empty():
    raise RuntimeError("The equal-weight baseline produced no allocation survivors")

shortlist.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "prediction_hash",
    "backtest_hash",
    "sharpe",
)

# %% [markdown]
# <a id="5-planning-one-backtest-per-allocator"></a>
#
# ## 5. 为每种仓位配置规则规划一次回测
#
# 每个入围配置都会与每种已声明的仓位配置规则交叉组合，并在首项回测开始前写下所有身份标识。
#
# **每种规则所需的历史长度都单独声明，而不共用一个长度。** 读取协方差矩阵的方法必须先积累足够多的行情数据，才能估计矩阵；不同方法所需长度不同。此处均值-方差方法声明了比其他方法更长的窗口，因为若观测太少，收缩处理会将估计矩阵完全拉回目标，结果就会在另一个名称下变成近似等权。每种仓位配置规则都声明自己所需的历史长度，并在该长度下进行测量。
#
# `SUPERSEDES_POPULATION` 和 `SUPERSEDES_SETS` 指定本次运行要替代的那一代结果。总体和候选集都不可变，因此重跑若包含不同成员，就必须说明要替代哪个快照，否则注册表会拒绝写入。两者默认都留空，适用于首次运行和读者的干净克隆；`population_supersedes` 和 `candidate_set_supersedes` 会在声明值将遭拒的情况下将其省略。

# %% [markdown]
# **价格数据按标签和预热长度缓存，而非每个标签只缓存一份。** 每种仓位配置规则在能够作出决策前需要的历史长度不同：只读取预测值的规则不需要历史，个股波动率规则需要一个波动率窗口，估计协方差矩阵的规则则需要更长的回看窗口；传给某个成员的价格数据框摘要会纳入该成员的身份。因此，必须给成员传入符合其预热期的价格数据框；缓存键能确保这一点，同时只载入每种不同的数据框一次。

# %%
_price_cache: dict[tuple[str, int], object] = {}


def prices_for(label, warmup_periods):
    key = (str(label), int(warmup_periods))
    if key not in _price_cache:
        _price_cache[key] = load_backtest_prices_for(
            CASE_STUDY_ID,
            label,
            split="validation",
            max_symbols=MAX_SYMBOLS,
            warmup_periods=int(warmup_periods),
        )
    return _price_cache[key]


allocators = [
    config for config in get_allocators(CASE_STUDY_ID) if config["method"] != "equal_weight"
]
if EXECUTION_TIER == "preview":
    allocators = allocators[:PREVIEW_MAX_ALLOCATORS]
if not allocators or any(config["method"] == "equal_weight" for config in allocators):
    raise ValueError("Allocation requires at least one non-baseline sizing method")

prediction_catalog = study.predictions.table(include_preview=True)
backtest_config = get_backtest_config(CASE_STUDY_ID)
planned_requests = []
plan_rows = []


# %%
def plan_allocation_member(label, prices, allocation, baseline_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == baseline_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A baseline survivor must resolve one prediction catalog row")
    baseline_spec = json.loads(baseline_row["spec_json"])
    signal = dict(baseline_spec["strategy"]["signal"])
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        prices=prices,
        chapter="ch17",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One allocation request must plan one backtest")
    expected_hash = plan.expected_hashes[0]
    request = {
        "label": label,
        "selection": selected_prediction,
        "signal": signal,
        "allocation": allocation,
        "prediction_hash": baseline_row["prediction_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "family": baseline_row["family"],
        "config_name": baseline_row["config_name"],
        "checkpoint_kind": baseline_row["checkpoint_kind"],
        "checkpoint_value": baseline_row["checkpoint_value"],
        "allocation": allocation["method"],
        "prediction_hash": baseline_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
for label in shortlist.get_column("label").unique().sort().to_list():
    for baseline_row in shortlist.filter(pl.col("label") == label).iter_rows(named=True):
        for allocation in allocators:
            prices = prices_for(
                label, strategy_warmup_periods({"strategy": {"allocation": allocation}})
            )
            request, row = plan_allocation_member(label, prices, allocation, baseline_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "family", "config_name", "checkpoint_value", "allocation", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The allocation plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-allocation-v1"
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
# <a id="6-running-them"></a>
#
# ## 6. 执行回测
#
# 每项计划回测都彼此独立，因此一项失败只会损失该配置下的这一项仓位配置结果，其余仍可用；声明的成员清单保持不变，重跑时只需补上缺失项。

# %%
execution_rows = []
failure_rows = []


def execute_allocation_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        prices=prices,
        chapter="ch17",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Allocation execution changed its planned identity")
    return {
        "label": request["label"],
        "prediction_hash": request["prediction_hash"],
        "allocation": request["allocation"]["method"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in shortlist.get_column("label").unique().sort().to_list():
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            prices = prices_for(
                label,
                strategy_warmup_periods({"strategy": {"allocation": request["allocation"]}}),
            )
            execution_rows.append(execute_allocation_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "prediction_hash": request["prediction_hash"],
                    "allocation": request["allocation"]["method"],
                    "backtest_hash": request["expected_hash"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

# %% tags=["results"]
execution_diagnostics = pl.DataFrame(
    execution_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "allocation": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "prediction_hash": pl.String,
        "allocation": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Allocation population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="7-naming-the-allocation-sets"></a>
#
# ## 7. 命名仓位配置集合
#
# 每个标签冻结一个集合，仅由未缩小范围的规范运行发布，原因见 [`16_backtest`](16_backtest.ipynb)。
#
# **冻结也是可比性检查。** 此处没有预先声明哪些结果可比，因此 `CandidateSet.create` 要求所有成员的协议字段完全相同：若两行是在不同的折上计算夏普比率，它们就不是同一对象的两种排序；该检查会拒绝将它们冻结在同一集合中。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "allocation").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The allocation catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-allocation-v1"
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
# <a id="8-what-came-out"></a>
#
# ## 8. 结果
#
# 每种仓位配置规则都与其对应的等权基准行进行比较，比较条件一致：模型、检查点、股票和日期都相同，只改变资金分配方式。
#
# **差异较小本身也是结果。** 在宽横截面上，等权是强基准，恰恰因为它不依赖任何可能出错的估计；读取协方差矩阵的配置器必须先将其估计得足够准确，才能胜过等权。若差异较小，说明此处估计的价值不足以抵消其误差，而非仓位配置无关紧要。
#
# **结果尚未扣除成本。** 各配置器的交易量不同，换手率成本会在 [`19_costs`](19_costs.ipynb) 中计入；因此此处看起来更好的仓位配置，扣除成本后不一定仍然占优。

# %% tags=["results"]
allocation_results = planned_population.select("label", "allocation", "backtest_hash").join(
    completed.select("backtest_hash", "sharpe"),
    on="backtest_hash",
    how="inner",
    validate="1:1",
)
if allocation_results.height != planned_population.height:
    raise RuntimeError("The plotted allocation population differs from the planned population")

fig, ax = plt.subplots(figsize=(10, 5))
allocator_order = allocation_results.get_column("allocation").unique().sort().to_list()
labels = allocation_results.get_column("label").unique().sort().to_list()
# `ml4t_palette` 会返回指定数量的颜色列表，因此只调用一次，再按索引取用。
palette = ml4t_palette(len(labels), categorical=True)
for index, label in enumerate(labels):
    label_rows = allocation_results.filter(pl.col("label") == label)
    positions = [allocator_order.index(name) for name in label_rows.get_column("allocation")]
    # 每个标签使用固定的小偏移，使同一仓位配置规则下的三个点仍可分别计数，而不至于
    # 重叠在一起；横向位置本身没有含义。
    offset = (index - (len(labels) - 1) / 2) * 0.14
    ax.scatter(
        [position + offset for position in positions],
        label_rows["sharpe"],
        alpha=0.6,
        s=22,
        color=palette[index],
        edgecolors="none",
        label=label,
    )
zero_line(ax)
ax.set_xticks(range(len(allocator_order)), allocator_order, rotation=25, ha="right")
ax.set_xlim(-0.5, len(allocator_order) - 0.5)
ax.set_ylabel("Validation Sharpe")
add_message_title(
    ax,
    "Validation Sharpe by allocator, for the shortlisted configurations",
    subtitle="One point per shortlisted configuration and allocator, coloured by label",
)
ax.legend(fontsize=8, frameon=False)
# 替代文本应统计并报告实际情况，而非预先断言：有多少配置规则在任意位置超过零，是图表中的事实；
# 若图中未超过零的配置被描述为击败基准，
# 就会被数据推翻。
_above = allocation_results.group_by("allocation").agg(best=pl.col("sharpe").max())
_n_positive = int((_above.get_column("best") > 0).sum())
show_with_alt(
    fig,
    "A scatter plot with one column per allocator and a dashed line at zero. Each point is one "
    "shortlisted configuration re-sized by that allocator, placed at its validation Sharpe, with "
    "the three labels offset slightly from one another and coloured separately. Counted from the "
    f"underlying frame, {_n_positive} of {_above.height} allocators reach a positive Sharpe on at "
    "least one configuration.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **此处每一行与其基准结果恰好只差一项内容。** 模型相同、检查点相同、股票相同、日期相同，只改变资金分配方式；因此结果差异可以归因于仓位配置规则。
#
# **在宽横截面上很难胜过等权，原因在于估计。** 读取协方差矩阵的配置器需要从有限窗口中估计矩阵；相比小规模股票池，三千只股票的横截面中，每个参数可用的观测要少得多。若某项配置在此未能胜过等权，并不能说明仓位配置无关紧要；这说明它所需的估计不够准确，无法抵偿估计误差。
#
# **短名单限制了本设计能够发现什么。** 配置器只在等权已经排在前面的策略上比较，因此无法发现能挽救被等权埋没模型的配置规则。
#
# **这里仍是成本前结果，而且配置器的换手率各不相同。** 更激进地重新配置仓位会带来更多交易，因此一旦 [`19_costs`](19_costs.ipynb) 计入成本，此处得到的排序可能改变。
#
# **已知局限。** 读取协方差矩阵的配置器对回看窗口较敏感，而此处每种配置器只声明一个窗口、没有扫描多个窗口，因此无法区分配置器方法本身与窗口选择的影响。到此笔记本运行时，验证折已被反复查看。
#
# **后续**：[`18_risk_management`](18_risk_management.ipynb) 会添加规则，使组合能在下一次再平衡前平仓。

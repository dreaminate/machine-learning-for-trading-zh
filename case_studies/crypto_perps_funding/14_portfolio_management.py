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
# <a id="crypto-perpetuals-six-ways-to-size-a-position-the-ranking-already-chose"></a>
#
# # 加密货币永续合约：对排序已选出的仓位进行配置的六种方法
#
# [`13_backtest`](13_backtest.ipynb) 为每个仓位赋予相同权重。这样做正是为了不额外引入信息，因此两个基准结果之间的差异只来自排序。本 notebook 保持排序和入场规则不变，只改变一件事：每个入选仓位获得多少资金。
#
# `config/setup.yaml` 声明了六种替代方案，它们读取三类不同输入。一种读取模型自身的评分，因此模型越确信的合约获得的资金越多。四种读取收益历史——每个合约自身的波动率，或合约之间的协方差——使各仓位贡献相近的风险，而非相近的资金金额。还有一种读取模型过去在该合约上的预测不确定性。
#
# **本阶段有意缩小范围。**它只对基准阶段筛选出的保留项运行，而非对所有配置运行：对于等权时已亏损的排序，继续研究其仓位配置并不是值得回答的问题；同时，搜索中每增加一个配置，都更容易因运气而得到更高结果。下文会说明决定哪些基准可以晋级的筛选漏斗，但这个 notebook 不负责作出该选择。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 从已完成的基准阶段中选取排名靠前的模型配置，按不同配置计数而非不同预测集计数，并说明二者为何不同。
# - 说明每种已声明的仓位配置器读取什么，以及哪些配置器需要收益历史才能计算权重。
# - 运行一个仓位配置变体，使其相对自身基准只在一个字段上不同，并解读配对差异，而非比较两个阶段的领先者。
# - 识别配置器实际交易的日期集合与对照结果不同时的情形，并说明为什么此时比较不是配对比较。
#
# **书中参考**：第 17 章（投资组合构建）。
#
# **前置条件**：[`13_backtest`](13_backtest.ipynb) 已为每个已声明预测集登记完整的 `stage='signal'` 基准结果。
#
# **写入内容**：每个保留的预测集、入场规则和配置器对应一条 `stage='allocation'` 回测记录；每个标签对应一个候选集，其中同时包含基准结果和仓位配置结果。[`15_risk_management`](15_risk_management.ipynb) 与 [`16_costs`](16_costs.ipynb) 会读取这些结果。

# %%
"""在加密货币永续合约基准的保留项上运行已声明的仓位配置网格。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
)
from case_studies.research import (
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.registry.queries import resolve_best_predictions
from case_studies.utils.sweep_config import (
    get_allocator_lookback,
    get_allocators,
    get_entry_schemes_for,
    get_top_n_predictions,
)
from utils.artifact_specs import load_setup_config
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"
# None 表示使用 `setup.yaml` 声明的数量；整数值会覆盖该数量。此参数必须在此处声明，因为 papermill 只会绑定参数单元中已有的名称——若运行时向未声明该参数的 notebook 传入 `TOP_N_PREDICTIONS`，它仍会按已声明数量遍历并以状态码 0 退出。
TOP_N_PREDICTIONS = None
# 保持为空，不作更改。登记表已为 stage-04 留出集重建而重置，因此下方每个名称都发布为第一代，没有需要替代的代次。只有重跑改变了既有名称的成员时才需要声明：拒绝信息会打印名称和哈希；应通过共享解析器处理，而不是直接照填，因为读者的干净克隆中没有可供替代的代次。
SUPERSEDES: dict[str, str] = {}
# 每个仓位配置模型集合的沿袭信息，以模型集合自身名称为键。上方的 `SUPERSEDES` 以标签为键，覆盖末尾冻结的每标签一个集合；本阶段则为每个（标签、方案、配置器）声明一个集合，因此单个标签键无法标识这些集合。若某个名称的成员未变，对应条目会被忽略，所以可以一次传入当前所有代次，无需逐次等到被拒绝后再查找。
# 保持为空，不作更改。登记表已为 stage-04 留出集重建而重置，因此下方每个名称都发布为第一代，没有需要替代的代次。只有重跑改变了既有名称的成员时才需要声明：拒绝信息会打印名称和哈希；应通过共享解析器处理，而不是直接照填，因为读者的干净克隆中没有可供替代的代次。
SUPERSEDES_ALLOCATION: dict[str, str] = {}

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
setup = load_setup_config("crypto_perps_funding")
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行自身结果的写入及回读位置：规范运行使用已发布的案例目录，预览运行则使用隔离的预览目录。两个运行档位下 `study.root` 都指向已发布目录，因此预览运行若从中读取，就是在读取他人的登记表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
n_assets = int(setup["universe"]["n_assets"])
# 规范运行会发布筛选漏斗中的具名模型池；预览运行只读取和写入自己的结果，不为这些结果命名。两种运行执行相同网格——运行档位只决定声明哪些内容，不决定计算哪些内容。
#
# 条件只取决于运行档位。过去这里还包含 `and not WORKSPACE`，导致带工作区的规范运行被当作预览运行，读取隔离登记表，并进入下方分支；该分支会从此工作区从未持有的预览回测中重新构建信号成员。工作区决定结果写在哪里，而不改变结果本身：无论哪种情况，候选集都属于规范数据；`CandidateSet.create` 会拒绝预览成员，而从规范登记表初始化的工作区包含的正是规范分支打开的冻结模型池。
CANONICAL_RUN = EXECUTION_TIER == "canonical"

# %% [markdown]
# <a id="1-which-baselines-advance"></a>
#
# ## 1. 哪些基准可以晋级
#
# 筛选漏斗按顺序推进：每个阶段只在上一阶段的保留项上运行，并依据**验证集回测 Sharpe**选择保留项，而不是依据信息系数；信息系数衡量模型对合约的排序是否正确，并不说明交易该排序的策略扣除成本和资金费率后能赚多少。
#
# `config/setup.yaml` 在 `backtest.sweep.top_n_predictions` 下设置每个阶段的筛选宽度。基准阶段遍历全部配置，仓位配置阶段只使用排名前十。这里需要明确的是**十个什么**：十个不同的 `(family, config_name)` 配对，而不是十个预测集。提升模型在每个检查点会贡献一个预测集，因此若按预测集计数，一个配置就可能用自身的十个读数占满整个候选名单，挤掉案例研究中的其他模型。随后，`checkpoints_per_config` 指定每个晋级配置带入多少个检查点；这里是一个，即基准阶段评分最高的检查点，因为检查点属于配置本身，而不是本阶段要重新调优的参数。
#
# 本案例研究使用的实现是 `resolve_best_predictions`，但并非只有这一种实现：九个案例研究中有五个调用它，另四个则分别重述了相同规则——`cme_futures` 在 `research_workflow.shortlist_signal_configurations` 中实现，`fx_pairs` 在其仓位配置 notebook 内定义了一个函数，`sp500_options` 和 `us_equities_panel` 则直接对排序后的数据框处理。它们对规则的理解一致——按验证集 Sharpe 排名、每个 `(family, config_name)` 保留最佳行、取已声明宽度——但排序所用的数据池不同，数据池不足该宽度时的处理也不同。没有任何内容比较这四种实现；因此，不运行 notebook 就推断哪些配置会晋级，必然要选其中一种，也会误述其他实现（ml4t/agent-workspace#1204）。
#
# **筛选针对一个模型集合，而不是整个登记表。**`13_backtest` 将每个标签交给下游的基准冻结为 `crypto-signal-{label}`；只有这个集合中的内容可以晋级。若不通过该集合限定范围，排序会读取登记表中的所有信号回测，其中包括修正后重跑时已退役的遍历结果：这些行不可变，其预测仍然有效，因此无法通过预测侧的筛选排除；此时对配置取 `MAX(sharpe)`，可能会依据当前已无结果承载的数值给配置排名。该集合的成员是回测标识，应通过 `backtest_hashes` 传入。

# %%
if CANONICAL_RUN:
    signal_members = {
        label: set(CandidateSet.one(study, name=f"crypto-signal-{label}").members)
        for label in labels
    }
else:
    # 预览运行没有可打开的冻结集合，因为候选集属于规范数据。对应的替代项是 13_backtest 在此工作区中写入的信号回测。
    preview_signal = study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "signal")
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == "preview")
        & pl.col("label").is_in(labels)
    )
    if preview_signal.is_empty():
        raise RuntimeError(
            "no preview signal backtests in this workspace; 13_backtest has to run in the "
            "same workspace before this notebook"
        )
    signal_members = {
        label: set(
            preview_signal.filter(pl.col("label") == label).get_column("backtest_hash").to_list()
        )
        for label in labels
    }

if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions("crypto_perps_funding", "allocation")
top_n = TOP_N_PREDICTIONS
# 使用 `vertical_relaxed`，因为若某标签的保留项全是最终检查点模型，`checkpoint_value` 的类型为 Null；若某标签晋级的是编号检查点上的提升模型，该列则为 Int64。两者是同一列、含义相同；严格拼接会拒绝这两种类型，而且只有同时处理多个标签时才会拒绝。
survivors = pl.concat(
    [
        resolve_best_predictions(
            "crypto_perps_funding",
            label,
            split="validation",
            stage="signal",
            top_n=top_n,
            checkpoints_per_config=1,
            # 本次运行所写入的登记表；预览运行时，这里指预览登记表。两个运行档位下 `study.root` 都是已发布的案例目录，因此传入它会让预览运行向规范登记表查询从未写入其中的回测。
            case_dir=study.storage_root(study.execution_tier),
            backtest_hashes=signal_members[label],
        )
        for label in labels
    ],
    how="vertical_relaxed",
)
if survivors.is_empty():
    raise RuntimeError("no baseline survivors: run 13_backtest before this notebook")

# %% [markdown]
# 每个晋级配置一行。`sharpe` 是该配置晋级所依据的基准评分；将它列出，是为了让读者能结合候选名单所属的模型集合来理解，而非孤立地查看。

# %% tags=["results"]
catalog = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("prediction_hash").is_in(survivors.get_column("prediction_hash").implode())
)
if catalog.height != survivors.height:
    raise RuntimeError("a surviving prediction is absent from the prediction catalog")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a surviving prediction set is incomplete")

survivors.select("label", "family", "config_name", "checkpoint_value", "sharpe").sort(
    "label", "sharpe", descending=[False, True]
)

# %% [markdown]
# <a id="2-what-each-allocator-reads"></a>
#
# ## 2. 每种仓位配置器读取什么
#
# 六种配置器都接收入场规则选出的同一组仓位，只决定各仓位的规模。它们的差异在于为此读取什么信息。
#
# - **`score_weighted`** 是唯一读取预测值的配置器。权重与模型评分成正比，因此排序结果会转化为不同的仓位规模，而不再是等权仓位。
# - **`inverse_vol`** 按每个合约自身近期收益波动率的倒数分配权重。波动幅度加倍的合约获得一半资金，使各仓位贡献相近的风险。它逐个查看合约，不考虑合约之间如何共同变动。
# - **`risk_parity`** 使各仓位对整个投资组合波动率的贡献相等，因此需要合约间的协方差，而非仅使用协方差矩阵的对角线。在一组大多同涨同跌的永续期货中，它与 `inverse_vol` 的差异正是相关性所反映的部分。
# - **`hrp`** 即层次风险平价，根据合约间相关程度将合约分组，在组之间分配资金，再在每组内部继续分配。它不会对协方差矩阵求逆，因此估计值嘈杂时仍可使用。
# - **`mvo_ledoit_wolf`** 会对协方差矩阵求逆：它执行均值—方差优化，但使用的协方差向更简单的结构化估计收缩了一部分。这个收缩就是**收缩估计**；之所以需要它，是因为根据几百次观测估计出的 19×19 协方差矩阵含有足够多的噪声，直接据此优化会让组合集中在样本中恰好看起来相关性最低的某一对合约上。
# - **`conformal_weighted`** 读取模型过去的预测误差。它对每个合约计算模型在该合约上的历史绝对误差分位数，并在该分位数较大时分配较少资金。这是以保形分位数代替波动率估计的逆不确定性仓位配置；这里不会将其作为区间使用：每个时间戳、每一侧的权重均按 `1/width` 归一化，因此对所有合约共同的因子会相互抵消，只有合约之间的差异会影响投资组合。
#
# 四种读取收益历史的配置器共用同一个窗口，因此它们之间的差异来自方法本身，而非所用历史长度不同。

# %%
allocators = get_allocators("crypto_perps_funding")
lookback = get_allocator_lookback("crypto_perps_funding")
bar_hours = int(setup["features"]["bar_hours"])
print(
    f"Rolling window for the moment-based allocators: {lookback} bars of "
    f"{bar_hours}-hourly prices, about {lookback * bar_hours / 24:.0f} days of history before "
    "the first decision each can weight."
)
pl.DataFrame(
    [
        {
            "allocator": allocator["method"],
            "reads": "prediction score"
            if allocator["method"] == "score_weighted"
            else "prediction error history"
            if allocator["method"] == "conformal_weighted"
            else "return history",
            "warmup_bars": strategy_warmup_periods({"allocation": allocator}),
        }
        for allocator in allocators
    ]
)

# %% [markdown]
# <a id="what-an-allocator-that-calibrates-costs-and-what-it-does-not"></a>
#
# ### 校准型配置器要付出什么代价，哪些配置器不必付出
#
# `conformal_weighted` 需要先有残差才能计算仓位规模，而只有残差所衡量的收益已经实现后，该残差才可使用。因此，在某个决策时点计算的宽度，会使用该时点之前至少已过去一个标签预测期的该合约历史误差：
#
# - 包括更早的折，以及当前折中已经积累的历史误差。这需要付出**预热期**的代价：验证区间开头的几个决策时点尚无宽度，配置器在这些时点不会持仓。在本案例研究的 8 小时网格上，预热期为三个决策时点。
#
# 若只用完整的较早折进行校准，代价会大得多：最早一折没有更早的折，因此配置器会在第一整年都不交易。需要记住这一点，因为这样的数字容易造成误读。**策略未参与的时期仍会被计入其观测期。**某天没有持仓时，记录的收益恰好为零，因此整年空仓的组合与全年每天都交易的组合会报告相同的期间数量；所有基于该数量计算的汇总指标都会将二者视作可比。若某策略在 2022 年完全不交易，它就可能仅仅因为避开亏损年份而获得本阶段最高 Sharpe。
#
# 因此，第 4 节会从已登记的收益序列中测量每项结果实际**交易**了哪些折，并且只在交易折集合相同的结果之间配对。这项检验针对的并非某一种配置器：无论出于何种原因，只要某项结果只覆盖部分区间，它采用的样本就与覆盖全部区间的结果不同；对二者作差会把样本差异错误归因于仓位配置。
#
# <a id="3-running-the-grid"></a>
#
# ## 3. 运行网格
#
# 入场规则沿用基准阶段确认在 19 个合约的投资范围内可行的规则，不作更改，因为同时改变仓位配置和标的选择会让二者都无法单独评估。对于每个保留的预测集、每种可行的入场规则和每个配置器，`run_backtests` 都会解析出一个策略；它相对对应基准只在 `allocation` 字段上不同。
#
# 对每个标签和预热期只加载一次价格。基于矩估计的配置器需要在首次决策前读取滚动价格窗口，另外两种则不需要，因此每个标签会有两个价格数据框，而不是一个；这些数据框与边界自行加载的完全相同，传入它们只会减少读取次数，不会改变其他内容。

# %%
warmups = sorted({strategy_warmup_periods({"allocation": item}) for item in allocators})
prices_by_key = {
    (label, warmup): load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    for label in labels
    for warmup in warmups
}
schemes_by_label = {
    label: get_entry_schemes_for("crypto_perps_funding", label, n_assets=n_assets, long_short=True)
    for label in labels
}

# %%
allocations = []
for label in labels:
    label_rows = catalog.filter(pl.col("label") == label)
    for scheme in schemes_by_label[label]:
        signal = {key: value for key, value in scheme.items() if key != "name"}
        for allocator in allocators:
            warmup = strategy_warmup_periods({"allocation": allocator})
            allocation_population = (
                f"crypto-allocation-{label}-{scheme['name']}-"
                f"{allocator['method']}-{POPULATION_SUFFIX}"
            )
            execution = run_backtests(
                study,
                predictions=label_rows,
                signal=signal,
                allocation=allocator,
                prices=prices_by_key[(label, warmup)],
                chapter="ch17",
                population_name=allocation_population if CANONICAL_RUN else None,
                # 先解析，而非直接传入。下方声明属于已提交的源码，在读者的干净克隆中并不适用：登记表没有可供替代的代次，而 `create` 会拒绝声称要替代现有代次的第一版。
                supersedes=population_supersedes(
                    study,
                    name=allocation_population,
                    declared=SUPERSEDES_ALLOCATION.get(allocation_population),
                )
                if CANONICAL_RUN
                else None,
            )
            allocations.append((label, scheme["name"], allocator["method"], execution))
            print(
                f"{label} / {scheme['name']} / {allocator['method']}: "
                f"{len(execution.results)} backtests registered\n"
                f"  this execution: {execution.disclosure()}"
            )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 从登记表回读，每种配置器一行。`traded_folds` 列出每项结果实际持仓交易过的验证折；其值将在下方从已登记的收益序列中推导，而非根据配置器名称推测。折编号用于标识而非排序——滚动前推划分会在构建折时为其编号——因此此列表按时间从早到晚排列。

# %%
# 结果行已明确限定：冻结信号集合准入的基准结果，以及本次运行刚登记的仓位配置回测。若改为从登记表读取 `stage IN (signal, allocation)`，两个阶段所有已退役的代次都会重新混入网格；被替代的结果不属于候选项。
allocation_hashes = {
    result.hash for _, _, _, execution in allocations for result in execution.results
}
in_play = set().union(*signal_members.values()) | allocation_hashes
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(list(in_play))
)
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the backtest catalog contains incomplete members")

entry_rule = (
    pl.col("signal_method")
    + pl.when(pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k").is_not_null())
    .then(pl.lit("_top") + pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k"))
    .otherwise(pl.lit(""))
).alias("entry_rule")
keyed = results.with_columns(
    entry_rule,
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
)

# %% [markdown]
# 预测集为每个决策标明所属的折，而结果持仓的日期记录在已登记的收益序列中——策略空仓的日期收益恰好为零。求二者交集即可知道每项结果交易过哪些折；两项结果只有这一属性相同时，才可以作差。此处按日期排列窗口，因为折编号并不按日期先后排列。


# %%
def fold_windows(label: str) -> pl.DataFrame:
    """返回某标签每个验证折的首个和最后一个决策日期。

    如 13_backtest 已确认的那样，同一标签的所有配置都预测相同的键，因此一个预测集就包含了它们共用的折日历。
    """
    reference = catalog.filter(pl.col("label") == label).sort("prediction_hash")
    return (
        Result.open(study, reference.item(0, "prediction_hash"), include_preview=not CANONICAL_RUN)
        .load()
        .group_by("fold")
        .agg(
            fold_start=pl.col("timestamp").min().dt.date(),
            fold_end=pl.col("timestamp").max().dt.date(),
        )
        .sort("fold_start")
    )


# %%
def traded_folds(backtest_hash: str, windows: pl.DataFrame) -> tuple[int, ...]:
    """返回一项已登记结果实际持仓交易过的验证折。"""
    returns = pl.read_parquet(
        STORAGE_ROOT / "run_log" / "backtest" / backtest_hash / "daily_returns.parquet"
    )
    column = next(name for name in returns.columns if name != "timestamp")
    active = returns.filter(pl.col(column) != 0).select(pl.col("timestamp").dt.date().alias("day"))
    if active.is_empty():
        return ()
    return tuple(
        int(row["fold"])
        for row in windows.iter_rows(named=True)
        if active.filter(pl.col("day").is_between(row["fold_start"], row["fold_end"])).height
    )


# %%
windows_by_label = {label: fold_windows(label) for label in labels}
keyed = keyed.with_columns(
    pl.Series(
        "traded_folds",
        [
            "+".join(
                str(fold)
                for fold in traded_folds(row["backtest_hash"], windows_by_label[row["label"]])
            )
            for row in keyed.iter_rows(named=True)
        ],
    )
)

# %% tags=["results"]
allocation_grid = (
    keyed.filter(pl.col("stage") == "allocation")
    .group_by("allocator")
    .agg(
        backtests=pl.len(),
        labels=pl.col("label").n_unique(),
        median_sharpe=pl.col("sharpe").median(),
        above_zero=(pl.col("sharpe") > 0).sum(),
        traded_folds=pl.col("traded_folds").unique().sort().str.join(", "),
        median_turnover=pl.col("avg_turnover").median(),
    )
    .sort("allocator")
)
allocation_grid

# %% [markdown]
# <a id="the-paired-difference-one-field-at-a-time"></a>
#
# ### 每次只改一个字段的配对差异
#
# 跨阶段比较各自的领先者，不能证明仓位配置有所帮助：仓位配置阶段的领先者与基准阶段的领先者可能是不同模型、不同检查点，因此它们的差异既包含搜索的影响，也包含仓位配置的影响。下方的连接会将每项仓位配置结果与基于**同一预测集和同一入场规则**构建的基准配对，因此只有配置器这一字段不同，并据此报告差异。
#
# 只有配对双方交易过相同的折，才会纳入比较。这会排除保形配置器对应的行；无论其他结果因何原因只交易了部分区间，也同样会被排除。检验依据的是结果实际做了什么，而非由哪种配置器生成。

# %% tags=["results"]
baseline = keyed.filter(pl.col("stage") == "signal").select(
    "prediction_hash",
    "entry_rule",
    pl.col("sharpe").alias("baseline_sharpe"),
    pl.col("traded_folds").alias("baseline_traded_folds"),
)
allocation = keyed.filter(pl.col("stage") == "allocation")
paired = (
    allocation.join(baseline, on=["prediction_hash", "entry_rule"], how="inner")
    .filter(pl.col("traded_folds") == pl.col("baseline_traded_folds"))
    .with_columns((pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_change"))
)
unpaired = (
    allocation.join(baseline, on=["prediction_hash", "entry_rule"], how="inner")
    .filter(pl.col("traded_folds") != pl.col("baseline_traded_folds"))
    .group_by("allocator")
    .agg(left_unpaired=pl.len(), traded_folds=pl.col("traded_folds").unique().sort().str.join(", "))
    .sort("allocator")
)
print(f"{paired.height} paired comparisons")
print(unpaired)

paired.group_by("allocator").agg(
    pairs=pl.len(),
    median_change=pl.col("sharpe_change").median(),
    improved=(pl.col("sharpe_change") > 0).sum(),
    best_change=pl.col("sharpe_change").max(),
    worst_change=pl.col("sharpe_change").min(),
).sort("allocator")

# %% [markdown]
# 每种配置器对应一个分布，覆盖全部配对结果。零线代表等权基准：零线以上的点表示该配置的仓位配置有所改善。与分布中的任意单个点相比，分布中位于零线上方的比例更有参考价值。

# %%
order = sorted(set(paired.get_column("allocator")))
fig = go.Figure()
for allocator in order:
    panel = paired.filter(pl.col("allocator") == allocator)
    fig.add_trace(
        go.Box(
            y=panel.get_column("sharpe_change").to_list(),
            name=allocator,
            marker_color=COLORS["blue"],
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
            marker={"size": 3, "opacity": 0.5},
            showlegend=False,
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    title={
        "text": "Change in validation Sharpe from the equal-weight baseline"
        "<br><sup>One point per prediction set and entry rule; the pair differs only in the "
        "allocator</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Allocator",
    yaxis_title="Sharpe minus its own equal-weight baseline",
    height=520,
    width=1000,
)
show_plotly_with_alt(
    fig,
    "Box plots with every pair overlaid as a point, one box per allocator, of the change in "
    "annualized validation Sharpe against the equal-weight baseline built on the same prediction "
    "set and entry rule. A dashed horizontal line marks zero, meaning no change from equal "
    "weight. Every allocator's distribution straddles that line, and the boxes overlap one "
    "another, so no allocator separates from equal weight or from the others.",
)

# %% [markdown]
# <a id="5-the-candidate-set-each-label-hands-on"></a>
#
# ## 5. 每个标签交给下游的候选集
#
# 接下来的两个阶段会从基准结果和仓位配置结果中**共同**进行选择，这是筛选漏斗规定的方式：风险管理阶段要回答的是，某种覆盖规则能否改善截至目前找到的最高 Sharpe 配置；而等权配置仍有资格成为该配置。每个标签对应一个同时包含这两个阶段结果的候选集。
#
# **候选集只接纳交易过所有验证折的结果**；这项排除并非为了整齐，而是有实际作用。下游按验证集 Sharpe 选择；一个折上的 Sharpe 并不是两个折上 Sharpe 的较大或较小版本，而是对不同期间的测量。因此，某策略若缺席了其他策略交易过、且表现不佳的一折，并不代表它是更强的候选项，而是无法直接比较；若接纳该策略，配置选择就会取决于每个候选项碰巧经历了哪个期间。
#
# 对 `conformal_weighted` 而言，这是结构性限制而非偶发现象：其区间需要用更早的折进行校准，因此永远无法交易最早的一折；在两折划分中，这就是一半的期间。结果仍会登记，并显示在上方的网格中；但它们不会参与把暴露时间误当成能力的选择过程。
#
# 候选集由其成员确定，因此重跑若准入的结果相同，就会返回已存在的集合。若重跑准入了不同结果——因为上游得到修正，或准入规则发生变化——就会形成第二代，并必须在 `SUPERSEDES` 中注明要替代的代次。这并非形式要求：`15_risk_management` 和 `19_strategy_analysis` 都按名称解析该集合；同一名称若同时存在两个有效代次，它们就无法确定某项结果来自哪次比较。集合变化时抛出的错误会给出应传入的前序哈希。

# %%
admitted_by_label: dict[str, list[str]] = {}
for label in labels:
    label_rows = keyed.filter(pl.col("label") == label)
    # 按日期顺序列出该标签声明的每一折，而不是取观测到的最常见值；后者会把大多数结果碰巧达到的范围定义为完整暴露区间。
    full = "+".join(str(fold) for fold in windows_by_label[label].get_column("fold").to_list())
    admitted = label_rows.filter(pl.col("traded_folds") == full)
    excluded = label_rows.height - admitted.height
    set_name = f"crypto-signal-allocation-{label}"
    if CANONICAL_RUN:
        members = study.backtests.freeze(
            results.filter(
                pl.col("backtest_hash").is_in(admitted.get_column("backtest_hash").implode())
            ),
            name=set_name,
            # 同时支持以标签和完整集合名称为键；拒绝信息打印的是完整集合名称。最直观的做法是将报错中的名称直接填回去，但过去这样无法解决问题。与上方仓位配置沿袭信息采用同一解析方式。
            supersedes=candidate_set_supersedes(
                study, name=set_name, declared=SUPERSEDES.get(set_name) or SUPERSEDES.get(label)
            ),
        )
        admitted_by_label[label] = list(members.members)
        print(
            f"{members.name}: {len(members.members)} members traded folds {full}; "
            f"{excluded} excluded for trading fewer"
        )
    else:
        admitted_by_label[label] = admitted.get_column("backtest_hash").to_list()
        print(
            f"{set_name} (preview): {len(admitted_by_label[label])} members traded folds "
            f"{full}; {excluded} excluded for trading fewer, not frozen"
        )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 观察要点
#
# **仓位配置规则只能重新分配排序已选出的仓位。**六种方法都不会改变持有哪些合约，只改变每个合约持有多少。因此，本阶段能带来的提升上限由入场规则决定；若排序选错了合约，再怎么调整仓位也无法将其变成好策略。这就是筛选漏斗先筛选、再配置仓位，而不同时搜索二者的原因。
#
# **配对差异是解读阶段增量的唯一可靠方式。**上方每条仓位配置结果都有一条基准结果与之对应，二者基于相同预测集、相同检查点、相同入场规则、相同成本和相同资金费率；两项数值之差才是配置器带来的差异。本阶段最高 Sharpe 与上一阶段最高 Sharpe 之差则不是：它们属于两个不同配置，二者差异的大部分来自产生它们的搜索过程。
#
# **看起来相似的两种配置器，实际需要估计的内容并不相同。**`inverse_vol` 每个合约只需估计一个数值；`risk_parity`、`hrp` 和 `mvo_ledoit_wolf` 则需要用同一窗口估计完整协方差矩阵。配置器从固定历史中估计的参数越多，其权重中由噪声决定的部分就越多；对于只有 19 个合约、几百条观测的场景，这一点不容忽视。这也是 `mvo_ledoit_wolf` 使用收缩估计、`hrp` 使用聚类的原因：二者都是让同一批数据只需估计较少的数值。
#
# **不成对的结果会被报告，而不是悄悄丢弃。**交易折少于其基准的结果仍然有效，也会像其他结果一样登记；但它不能与在该结果空仓期间仍持仓的基准相比较。正确做法是将这类结果排除在配对数据框之外，同时保留在网格表中；计数旁打印的数据框会标明涉及的配置器，以及这些行实际交易过哪些折。现在所有配置器都会在每一折完成校准，因此该数据框预期为空——这说明防护措施正常工作，并非删除它的理由。
#
# **观测数量不等于暴露数量。**空仓日仍会登记零收益，因此交易过某一折的结果与缺席该折的结果，其期间数量及基于期间数量的任何检查都完全相同。这样的差异会被比较过程掩盖，而非呈现出来；要发现它，必须查看收益序列，而不是汇总行。
#
# **已知局限。**所有基于矩估计的配置器使用相同长度的滚动窗口，因此本 notebook 无法说明其中某一种是否更适合使用不同长度的历史；这会成为另一个搜索维度，并扩大筛选漏斗本要缩小的搜索范围。成本采用统一的已声明费率；仓位配置会直接影响成本，因为资金分配得越均匀的配置器，每次再平衡时会换手更多；[`16_costs`](16_costs.ipynb) 会在筛选漏斗末尾改变这一假设。所有数值均基于验证折测量。
#
# **下一步**：[`15_risk_management`](15_risk_management.ipynb) 固定保留的配置，检验仓位层面的控制措施能否改善它。随后 [`16_costs`](16_costs.ipynb) 会为胜出项计入成本；这是筛选漏斗中唯一不作选择的阶段。

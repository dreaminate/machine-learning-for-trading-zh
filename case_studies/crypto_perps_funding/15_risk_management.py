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
# <a id="crypto-perpetuals-fourteen-ways-to-leave-a-position-early"></a>
#
# # 加密货币永续合约：14 种提前退出仓位的方法
#
# 前两个阶段决定了持有哪些合约以及各持有多少，但都没有决定何时停止持有。此前每个仓位都会一直保留到入场规则不再选中该合约；在每 8 小时再平衡一次的情况下，仓位可能只跨过一个资金费率间隔，也可能持续多个间隔。本 notebook 每次加入一条规则，在入场规则原本会退出之前平掉仓位。
#
# `config/setup.yaml` 声明了三类规则。**止损**在仓位相对入场价格下跌固定比例时退出。**移动止损**在价格相对持仓期间的最高价下跌固定比例时退出，因此退出价位会随价格上升，但不会下降。**时间退出**则不论价格表现如何，都在固定数量的 bar 后平仓。
#
# **覆盖规则能做什么、不能做什么。**它不会新增仓位，因此无法改善排序；它所能做的只是削减排序已选出仓位的左尾风险，并为此付出两种代价：退出本身是一笔交易，会产生佣金和滑点；提前平仓后，仓位也不再收取或支付资金费率。对永续期货而言，第二项代价绝不是可以忽略的小数，因为资金费率正是持有任何套息策略仓位的原因。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 区分仓位层面与投资组合层面的控制，并说明单策略组合能够表达其中哪一种。
# - 运行覆盖规则，使其相对自身无覆盖规则的结果只在一个字段上不同，并解读配对差异。
# - 说明为什么在某个数据划分上校准、又在同一划分上筛选的阈值不具备入选资格，即使这种校准看起来像是数据属性而非收益属性。
# - 识别资金费率类工具提前退出时要付出的两种不同代价。
#
# **书中参考**：第 19 章（风险管理）。
#
# **前置条件**：[`14_portfolio_management`](14_portfolio_management.ipynb) 已为每个标签冻结候选集。
#
# **写入内容**：每个标签和已声明控制规则对应一条 `stage='risk_overlay'` 回测记录；每个标签对应一个覆盖三个阶段的候选集，最终配置由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 从中选出。

# %%
"""在加密货币永续合约的保留配置上运行已声明的风险覆盖网格。"""

import json

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    allocation_pool,
    selected_allocation_results,
)
from case_studies.research import (
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.strategy_analysis import rank_returns_on_common_support
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import periods_per_year_from_setup
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v2"
# 保持为空，不作更改。登记表已为 stage-04 留出集重建而重置，因此下方每个名称都发布为第一代，没有需要替代的代次。只有重跑改变了既有名称的成员时才需要声明：拒绝信息会打印名称和哈希；应通过共享解析器处理，而不是直接照填，因为读者的干净克隆中没有可供替代的代次。
SUPERSEDES: dict[str, str] = {}
# 每个标签中覆盖网格要处理多少个上游配置。`None` 表示读取 `backtest.sweep.top_n_predictions.risk_overlay`；本案例研究将其声明为 1，原因见下文。直到 2026-09-20，这个 1 还是 `selected_allocation_result` 中的字面值，因此无法读取已声明的宽度，也无法启动更宽范围的分析。若运行范围超过已声明宽度，则每个上游配置和控制规则会各自发布一个模型集合，而不是每个标签和控制规则发布一个，因为此时成员列表不再只由标签决定。
TOP_N_COMBOS = None

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行自身结果的写入及回读位置：规范运行使用已发布的案例目录，预览运行则使用隔离的预览目录。两个运行档位下 `study.root` 都指向已发布目录，因此预览运行若从中读取，就是在读取他人的登记表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
# 规范运行会读取筛选漏斗中冻结的模型集合，并发布自身结果；预览运行只读取和写入自己生成的结果。运行档位决定这一点，工作区则不决定：指定工作区的规范运行只是将整套计算写到其他位置，因此仍读取规范档位的行，并发布到所指向的登记表。过去这里还检查 `WORKSPACE`，导致此类运行被当作自身的预览运行——它看不到自己的第 14 阶段刚写入的规范仓位配置结果，并因“此工作区中没有已交易的预览基准或仓位配置回测……”而停止。
CANONICAL_RUN = EXECUTION_TIER == "canonical"
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions("crypto_perps_funding", "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")

# %% [markdown]
# <a id="1-what-the-overlay-is-applied-to"></a>
#
# ## 1. 覆盖规则作用于哪些对象
#
# 筛选漏斗按 `backtest.sweep.top_n_predictions.risk_overlay` 将排名第一的配置交给本阶段。这里有意只取一个：覆盖规则会在相同验证折上进行第二轮搜索；若将 14 种控制规则应用于 10 个配置，就相当于对一年的数据进行 140 次读取。要回答的问题是某项控制能否改善案例研究此前已经选出的配置，而不是网格中哪种控制看起来最好。
#
# 本阶段读取仓位配置候选集。成本分析 [`16_costs`](16_costs.ipynb) 位于本阶段之后，而非与本阶段并列：成本敏感性分析要评估通过整个筛选漏斗的配置，因此读取的是本 notebook 末尾冻结的集合，而非此处读取的集合。

# %%
chosen_by_label = {
    label: selected_allocation_results(
        study, label=label, canonical=CANONICAL_RUN, top_n=TOP_N_COMBOS
    )
    for label in labels
}
chosen_pairs = [(label, chosen) for label, results in chosen_by_label.items() for chosen in results]
chosen_hashes = [chosen.hash for _, chosen in chosen_pairs]
# 记录每个胜出项的来源模型池。保留此列表，是因为下方配对差异要与同一代次的无保护结果比较，而不是与登记表中恰好归在该标签下的任何结果比较。
allocation_pool_hashes = [
    member
    for label in labels
    for member in allocation_pool(study, label=label, canonical=CANONICAL_RUN)
]

# %% [markdown]
# 每个标签一行：列出每种覆盖规则的对照配置，以及计算配对差异所依据的无覆盖规则数值。

# %% tags=["results"]
backtests = study.backtests.table(include_preview=not CANONICAL_RUN)
baseline = backtests.filter(pl.col("backtest_hash").is_in(chosen_hashes)).select(
    "label",
    "stage",
    "family",
    "config_name",
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    "sharpe",
    "max_drawdown",
    "num_trades",
    "backtest_hash",
)
if baseline.height != len(chosen_hashes):
    raise RuntimeError("a selected result is absent from the backtest catalog")
baseline.drop("backtest_hash").sort("label")

# %% [markdown]
# <a id="2-the-declared-controls"></a>
#
# ## 2. 已声明的控制规则
#
# 14 条仓位层面规则：4 个止损、7 个移动止损和 3 个时间退出。**仓位层面**的控制读取单个仓位自身的价格路径，并针对该仓位作出决定。**投资组合层面**的控制读取整个组合——回撤、已实现波动率或市场状态估计——并一次性缩放或暂停全部仓位。`config/setup.yaml` 没有为本案例研究声明投资组合层面控制；下方单元会报告这一事实，而非自行假设。一个每 8 小时再平衡、包含 19 个合约的多空组合不存在独立于各仓位之外的市场状态，因此此处的投资组合控制只会是触发更慢的仓位控制副本。
#
# <a id="why-no-calibrated-threshold-is-in-the-grid"></a>
#
# ### 为什么网格中没有校准阈值
#
# 一种看似诱人的第 15 类规则，是直接从数据中读取阈值——例如最大不利变动的第 10 百分位数，使止损位于价格实际转向的位置。但网格中没有这种规则；有必要准确说明原因，因为这种校准看起来似乎无害。
#
# 阈值若依据验证集价格拟合，之后又依据验证集 Sharpe 选择覆盖规则，那么阈值就成了搜索的一部分，而非搜索的输入。得到的 Sharpe 衡量的不是控制规则本身，而是控制规则对被评分的同一年份拟合得有多好。`config/setup.yaml` 固定声明网格，正是为了将搜索宽度明确为案例研究的一项属性，而不是允许 notebook 在运行过程中扩大搜索范围。

# %%
position_controls = get_position_risk_controls("crypto_perps_funding")
portfolio_controls = get_portfolio_risk_controls("crypto_perps_funding")
if not position_controls:
    raise RuntimeError("crypto_perps_funding declares no backtest.sweep.risk_controls.position")
print(
    f"{len(position_controls)} position-level controls, "
    f"{len(portfolio_controls)} portfolio-level controls"
)
pl.DataFrame(
    [
        {
            "control": control["name"],
            "type": control["type"],
            "reads": "price against entry"
            if control["type"] == "stop_loss"
            else "price against running best"
            if control["type"] == "trailing_stop"
            else "bars held",
            "setting": control.get("threshold", control.get("bars")),
        }
        for control in position_controls
    ]
)

# %% [markdown]
# <a id="3-running-the-grid"></a>
#
# ## 3. 运行网格
#
# 对每个标签，都会从已登记的规格中回读胜出配置自身的策略，并为每种控制规则重新运行一次；只增加 `risk` 字段，不作其他更改。价格数据包含仓位配置阶段提供给配置器的相同预热历史，因此基于矩估计的配置器仍根据同一段历史计算权重。
#
# 控制规则嵌套在引擎读取的 `position_rules` 键下。若像 `setup.yaml` 中声明的那样以扁平映射传入控制规则，就不会安装任何规则，回测仍会运行无保护组合，而且不会报错：该映射仍会写入 `strategy.risk`，使规格哈希不同，并以控制规则的名称登记为一项不同结果。


# %%
def as_risk_spec(control: dict) -> dict:
    """将已声明的控制规则转换为引擎读取的结构。"""
    setting = (
        {"bars": control["bars"]}
        if control["type"] == "time_exit"
        else {"threshold": control["threshold"]}
    )
    return {
        "name": control["name"],
        "position_rules": [{"type": control["type"], **setting}],
    }


# %%
overlays = []
for label, chosen in chosen_pairs:
    strategy = chosen.spec()["strategy"]
    allocation = strategy.get("allocation")
    warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    predictions = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
        pl.col("prediction_hash") == chosen.spec()["backtest_config"]["metadata"]["prediction_hash"]
    )
    if predictions.height != 1:
        raise RuntimeError(f"{label}: the selected prediction set is not uniquely resolvable")
    for control in position_controls:
        execution = run_backtests(
            study,
            predictions=predictions,
            signal=strategy["signal"],
            allocation=allocation,
            risk=as_risk_spec(control),
            prices=prices,
            chapter="ch19",
            population_name=(
                (
                    risk_population := (
                        f"crypto-risk-{label}-{control['name']}-{POPULATION_SUFFIX}"
                        if TOP_N_COMBOS == 1
                        else f"crypto-risk-{label}-{chosen.hash[:12]}-{control['name']}"
                        f"-{POPULATION_SUFFIX}"
                    )
                )
                if CANONICAL_RUN
                else None
            ),
            # 目前没有为这些名称声明替代代次；即便如此仍进行解析，才能确保将来加入声明时，无论在干净克隆还是当前登记表上调用都正确。
            supersedes=population_supersedes(
                study, name=risk_population, declared=SUPERSEDES.get(risk_population)
            )
            if CANONICAL_RUN
            else None,
        )
        overlays.extend(result.hash for result in execution.results)
        print(
            f"{label} / {control['name']}: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 从登记表回读，并从每个已登记规格中还原控制规则。`traded_folds` 的推导方式与 [`14_portfolio_management`](14_portfolio_management.ipynb) 相同：依据已登记的收益序列，而非控制规则名称。否则，完全平仓且从未重新入场的控制规则会看起来像是可比较且 Sharpe 更高的结果。


# %%
def fold_windows(prediction_hash: str) -> pl.DataFrame:
    """按日期顺序返回每个验证折的首个和最后一个决策日期。"""
    return (
        Result.open(study, prediction_hash, include_preview=not CANONICAL_RUN)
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
# 每个标签一条记录，覆盖该标签提供的所有上游配置。已声明宽度为每个标签一个配置时，窗口就是该配置自身的窗口；宽度更大时，同一标签的两个配置在同一折中可能具有不同的决策日期——序列模型需要预热期，而其树模型同类不需要。因此，一折的窗口范围取所有准入配置覆盖范围的最早开始日至最晚结束日，下方的 `traded_folds` 用于检查结果是否在该区间内任何时点持有仓位。
windows_by_label = {
    label: pl.concat(
        [
            fold_windows(chosen.spec()["backtest_config"]["metadata"]["prediction_hash"])
            for chosen in results_for_label
        ]
    )
    .group_by("fold")
    .agg(fold_start=pl.col("fold_start").min(), fold_end=pl.col("fold_end").max())
    .sort("fold_start")
    for label, results_for_label in chosen_by_label.items()
}
# 通过哈希列出前序候选集的成员及本次运行自身的覆盖结果。若改为从登记表读取 `stage IN (signal, allocation, risk_overlay)`，三个阶段所有已退役代次都会重新混入网格；而被替代的结果不属于候选项。这样一来，下方冻结的最终集合就会包含当前比较中没有产生的结果。
in_play = list(set(chosen_hashes) | set(allocation_pool_hashes) | set(overlays))
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(in_play)
)
# 若某条 risk_overlay 记录的规格中没有仓位规则，它实际运行时就没有应用其登记名称所指的控制规则。引擎读取 `strategy.risk.position_rules`，该字段缺失时不会安装规则；但控制名称仍写入 `strategy.risk`，并使结果生成不同哈希。因此，这类记录实际上报告的是无保护组合，却使用了某个覆盖规则的名称。本 notebook 替代的那一代登记了 56 条此类记录。
overlay_without_rule = results.filter(
    (pl.col("stage") == "risk_overlay")
    & pl.col("spec_json").str.json_path_match("$.strategy.risk.position_rules[0].type").is_null()
)
if overlay_without_rule.height:
    print(
        f"excluding {overlay_without_rule.height} risk_overlay rows that registered no position "
        "rule: they measure the unprotected book"
    )
    results = results.filter(
        ~pl.col("backtest_hash").is_in(overlay_without_rule.get_column("backtest_hash").implode())
    )
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the backtest catalog contains incomplete members")
keyed = results.with_columns(
    pl.col("spec_json").str.json_path_match("$.strategy.risk.name").alias("control"),
    pl.col("spec_json")
    .str.json_path_match("$.strategy.risk.position_rules[0].type")
    .alias("control_type"),
    pl.Series(
        "traded_folds",
        [
            "+".join(
                str(fold)
                for fold in traded_folds(row["backtest_hash"], windows_by_label[row["label"]])
            )
            for row in results.iter_rows(named=True)
        ],
    ),
)

# %% [markdown]
# 每个标签和控制规则一行。`sharpe_change` 和 `drawdown_change` 均相对于该标签的无覆盖规则结果计算，这是本阶段唯一支持的比较方式：覆盖规则行与基准行仅在 `risk` 字段上不同。
#
# 最后这一点必须强制执行，而不能想当然。若只按标签将覆盖规则结果与基准连接，只要标签相同就会配成一对；但登记表会保留曾运行过的所有代次，因此以已被替代基准为对照的覆盖规则结果，会被报告为相对于当前基准的差异，数值看起来也很正常。下方连接键是去除控制规则后的完整规格，准确表达配对差异所声称的内容。`chapter` 和 `preset_path` 也会从规格中删除：前者会因覆盖规则在后续章节运行而变化，后者是运行机器上的目录，两者都不属于策略本身。


# %%
def baseline_key(spec_json: str) -> str:
    """返回覆盖规则结果与其对照结果共有的策略规格。"""
    spec = json.loads(spec_json)
    spec.pop("chapter", None)
    metadata = spec.get("backtest_config", {}).get("metadata", {})
    metadata.pop("chapter", None)
    metadata.pop("preset_path", None)
    spec.get("strategy", {}).pop("risk", None)
    return json.dumps(spec, sort_keys=True)


# %% tags=["results"]
keyed = keyed.with_columns(
    pl.col("spec_json").map_elements(baseline_key, return_dtype=pl.String).alias("baseline_key")
)
no_overlay = keyed.filter(pl.col("backtest_hash").is_in(chosen_hashes)).select(
    "baseline_key",
    pl.col("sharpe").alias("baseline_sharpe"),
    pl.col("max_drawdown").alias("baseline_drawdown"),
    pl.col("num_trades").alias("baseline_trades"),
    pl.col("traded_folds").alias("baseline_traded_folds"),
    pl.col("backtest_hash").alias("baseline_backtest_hash"),
)
if no_overlay.get_column("baseline_key").n_unique() != no_overlay.height:
    raise RuntimeError("two selected baselines share one specification")
overlay = (
    keyed.filter(pl.col("stage") == "risk_overlay")
    .join(no_overlay, on="baseline_key", how="inner")
    .with_columns(
        (pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_change"),
        (pl.col("max_drawdown") - pl.col("baseline_drawdown")).alias("drawdown_change"),
        (pl.col("num_trades") - pl.col("baseline_trades")).alias("extra_trades"),
    )
)
# 比较每条覆盖规则结果；每对结果都基于双方均定价的时段读取。
#
# 之前的做法只保留 `traded_folds` 与基准相同的覆盖规则结果，方向是对的，检验的问题却错了。正确要求是配对差异基于同一个样本；而该筛选器要求覆盖规则的暴露与基准相同，只要控制规则发挥作用，这二者就会不同。这里 14 项规则属于止损、移动止损和时间退出：控制规则触发后会平仓，之后该仓位不会再持有至本折结束。因此，筛选器恰好删除了本阶段要评估的控制规则，并且首先删除触发最严格的那些。它在已发布运行中一条也没触发——56 条中 56 条都被认为可比较——所以查看输出永远无法发现这个问题。
#
# 两个 Sharpe 都由 `rank_returns_on_common_support` 在两条已登记收益序列的交集上计算。控制规则使组合空仓的时段会以 `sessions_flattened` 列在结果旁，而不会成为删除该行的理由。该计数直接读取收益数据——基准记录了收益、覆盖规则恰好记录零收益的时段——而非比较行数：回测会为运行期间的每个时段定价，因此空仓时段的收益是零，不是缺失行；提前退出的覆盖规则仍保留与基准相同的日期。若通过缺失行计数，会把所有控制规则的暴露都报告为零。
PERIODS_PER_YEAR = int(periods_per_year_from_setup("crypto_perps_funding"))


def paired_on_common_support(overlay_hash: str, baseline_hash: str) -> dict[str, float]:
    """在双方均定价的时段上计算各自的 Sharpe，并统计控制规则让组合空仓的时段。

    两个计数回答不同问题。``shared_sessions`` 是计算两个 Sharpe 所使用的共同样本；``sessions_flattened`` 表示暴露，即基准记录了收益而覆盖规则恰好记录零收益的时段，这就是控制规则触发后对组合的影响。

    后者不是用前者减去其他数值所得。回测会为运行期间的每个时段定价，空仓时段的收益会记为零而非省略；因此，提前退出的覆盖规则与其基准保留相同的行，二者样本范围相等。若把缺失行理解为控制规则已触发，就会将这里所有控制规则的暴露报告为零。
    """
    frames = {
        result_hash: pl.read_parquet(
            STORAGE_ROOT / "run_log" / "backtest" / result_hash / "daily_returns.parquet"
        )
        for result_hash in (overlay_hash, baseline_hash)
    }
    ranked = rank_returns_on_common_support(frames, periods_per_year=PERIODS_PER_YEAR)
    by_hash = {row["backtest_hash"]: row for row in ranked.iter_rows(named=True)}
    shared = int(ranked.get_column("n_periods")[0])

    def _returns(frame: pl.DataFrame) -> pl.DataFrame:
        column = next(name for name in frame.columns if name != "timestamp")
        return frame.select("timestamp", pl.col(column).alias("value"))

    paired = _returns(frames[overlay_hash]).join(
        _returns(frames[baseline_hash]), on="timestamp", how="inner", suffix="_baseline"
    )
    flattened = paired.filter((pl.col("value") == 0.0) & (pl.col("value_baseline") != 0.0)).height
    return {
        "backtest_hash": overlay_hash,
        "paired_sharpe": float(by_hash[overlay_hash]["sharpe"]),
        "paired_baseline_sharpe": float(by_hash[baseline_hash]["sharpe"]),
        "shared_sessions": shared,
        "sessions_flattened": int(flattened),
    }


comparable = overlay.join(
    pl.DataFrame(
        [
            paired_on_common_support(row["backtest_hash"], row["baseline_backtest_hash"])
            for row in overlay.iter_rows(named=True)
        ]
    ),
    on="backtest_hash",
    how="inner",
).with_columns((pl.col("paired_sharpe") - pl.col("paired_baseline_sharpe")).alias("sharpe_change"))
if comparable.height != overlay.height:
    raise RuntimeError("an overlay lost its pair on the common-support join")
flattening = comparable.filter(pl.col("sessions_flattened") > 0)
print(
    f"{comparable.height} overlay results, each compared to its baseline on the sessions both "
    f"priced; {flattening.height} took the book flat on at least one session their baseline "
    "was exposed on"
)
if comparable.filter(pl.col("control_type").is_null()).height:
    raise RuntimeError(
        "an overlay result registered no control type: the rule never reached the engine"
    )
inert = comparable.filter(
    (pl.col("sharpe_change") == 0.0)
    & (pl.col("drawdown_change") == 0.0)
    & (pl.col("extra_trades") == 0.0)
)
if inert.height == comparable.height:
    raise RuntimeError(
        "every control left the book identical in Sharpe, drawdown and trade count. The tightest "
        "declared stop is 3% and the shortest time exit is 10 bars, against a baseline that draws "
        "down tens of percent, so a control that binds on nothing is not a result about risk "
        "management - it is a control the engine never installed."
    )
print(f"{inert.height} of {comparable.height} controls left the book untouched")
comparable.select(
    "label",
    "control",
    "control_type",
    "sharpe",
    "sharpe_change",
    "max_drawdown",
    "drawdown_change",
    "extra_trades",
    "shared_sessions",
    "sessions_flattened",
).sort("label", "sharpe_change", descending=[False, True])

# %% [markdown]
# 覆盖规则在两条相互制衡的轴上进行比较。有效的控制规则会落在右上方：回撤更小，Sharpe 不变差。要观察的是点簇相对于原点的位置，而非其中某个单独点——14 种控制规则在一年的验证数据上总会产生一个最佳项，无论它们是否真正有效。

# %%
fig = go.Figure()
palette = {
    "stop_loss": COLORS["blue"],
    "trailing_stop": COLORS["amber"],
    "time_exit": COLORS["copper"],
}
for control_type in sorted(set(comparable.get_column("control_type"))):
    panel = comparable.filter(pl.col("control_type") == control_type)
    fig.add_trace(
        go.Scatter(
            x=panel.get_column("drawdown_change").to_list(),
            y=panel.get_column("sharpe_change").to_list(),
            mode="markers",
            name=control_type,
            text=panel.get_column("control").to_list(),
            marker={"size": 9, "color": palette.get(control_type, COLORS["slate"]), "opacity": 0.7},
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    title={
        "text": "What each overlay changed, against its own no-overlay result"
        "<br><sup>One point per label and control; the origin is no overlay</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Change in maximum drawdown",
    yaxis_title="Change in annualized validation Sharpe",
    height=520,
    width=1000,
)
show_plotly_with_alt(
    fig,
    "Scatter plot of the change in annualized validation Sharpe against the change in maximum "
    "drawdown, one point per label and declared risk control coloured by control type, with "
    "dashed lines through the origin marking the no-overlay result. Points spread on both sides of the horizontal line, "
    "so the controls do not separate from no overlay on Sharpe.",
)

# %% [markdown]
# <a id="5-the-set-the-final-choice-is-made-from"></a>
#
# ## 5. 最终选择所依据的集合
#
# 每个标签有一个覆盖三个阶段的候选集：等权基准、仓位配置结果和风险覆盖结果。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会从中选择一个配置，因此覆盖规则结果不会仅仅因为属于覆盖规则阶段而获得入选资格；若某标签下没有任何控制规则带来改善，就选择原有配置。
#
# 此处沿用上一阶段的相同准入规则，原因也相同：未交易所有验证折的结果基于不同期间测量，不能与完整交易的结果比较。本阶段用该规则捕获的失效情形与仓位配置阶段不同——止损若过紧，可能提前平掉所有仓位并空过剩余区间；若没有这项准入规则，它仅基于实际交易期间计算的 Sharpe 仍会参与最终选择。
#
# `SUPERSEDES` 用于指定本次运行要替代的各集合代次；冻结集合时必须明确指定，不能隐式替代。`19_strategy_analysis` 按名称解析这四个集合；若同一名称存在两个有效代次，就无法判断某项结果来自哪次比较。它默认为空，因为首次运行无内容可替代，且成员未变的集合会直接返回现有版本，不查询该值。只有重跑准入了不同成员时才传入该参数；此时错误信息会给出应提供的前序哈希。

# %%
for label in labels:
    label_rows = keyed.filter(pl.col("label") == label)
    full = "+".join(str(fold) for fold in windows_by_label[label].get_column("fold").to_list())
    admitted = label_rows.filter(pl.col("traded_folds") == full)
    excluded = label_rows.height - admitted.height
    set_name = f"crypto-final-validation-{label}"
    if CANONICAL_RUN:
        members = study.backtests.freeze(
            results.filter(
                pl.col("backtest_hash").is_in(admitted.get_column("backtest_hash").implode())
            ),
            name=set_name,
            # 同时支持以标签和完整集合名称为键；拒绝信息打印的是完整集合名称。最直观的做法是将报错中的名称直接填回去，但过去这样无法解决问题。先解析而非直接传入：读者的干净克隆中没有可供替代的代次，而 `create` 会拒绝声称要替代现有代次的第一版。
            supersedes=candidate_set_supersedes(
                study, name=set_name, declared=SUPERSEDES.get(set_name) or SUPERSEDES.get(label)
            ),
        )
        print(
            f"{members.name}: {len(members.members)} members traded folds {full}; "
            f"{excluded} excluded for trading fewer"
        )
    else:
        print(
            f"{set_name} (preview): {admitted.height} members traded folds {full}; "
            f"{excluded} excluded for trading fewer, not frozen"
        )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 观察要点
#
# **覆盖规则会构成第二轮搜索，因此筛选漏斗要先缩小范围。**对一个配置运行 14 种控制规则，相当于对同一验证年份进行 14 次读取。若本阶段使用仓位配置阶段最初处理的 10 个配置，网格中的最高 Sharpe 就会是 140 次尝试中的最大值；无论控制规则是否有效，这个最大值与真实水平之间的差距都会随尝试次数增加。
#
# **在收取资金费率的工具上，止损要付出双重代价。**退出是一笔交易，因此要按已声明费率支付佣金和滑点。平仓后，该仓位也不再结算资金费率；而对永续期货而言，这笔现金流是策略持仓的主要收益来源之一。控制规则即便改善了价格路径，却放弃了套息收益，也不一定带来整体改善。
#
# **回撤与 Sharpe 不会同步变动。**控制规则可以减少最严重的峰谷跌幅，却仍降低 Sharpe，因为它在削减下跌的同时也会去掉之后的恢复。上图将二者放在不同坐标轴上，而不合并成一个数值，因为哪项指标更重要取决于投资目标，而非数据本身。
#
# **校准阈值就是拟合参数。**若从之后用于评估覆盖规则的同一批价格中读取止损位，该阈值就成了搜索的一部分。声明网格是为了将搜索宽度固定在配置中，而不是在 notebook 运行时再选择；若在此拟合阈值，本阶段会最先失去这一属性。
#
# **已知局限。**所有控制规则都统一应用于全部 19 个合约，因此本 notebook 无法说明按合约自身波动率调整的止损是否更好——那是另一个参数，而拟合它正是上一点所述的问题。本案例研究没有声明任何投资组合层面的控制规则，因此整类市场状态控制都未在此测试。所有数值均基于验证折和已声明的成本费率测量。
#
# **下一步**：[`16_costs`](16_costs.ipynb) 会为本阶段选出的胜出项计入成本；随后 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 从本 notebook 冻结的集合中选出一个配置，并报告其表现。

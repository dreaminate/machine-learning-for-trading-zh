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
# <a id="etf-allocation-how-much-is-the-signal-and-how-much-is-the-weighting"></a>
#
# # ETF 资产配置：收益有多少来自信号，有多少来自加权方式
#
# [`14_backtest`](14_backtest.ipynb) 只用一种方式交易每个预测集：按预测分数选出排名前 k 的基金，并等权持有。该规则作出了一个决策——持有**哪些**基金——但没有
# 决定另一个问题，即每只基金持有**多少**。本 notebook 会在相同预测上以六种不同方式作出第二个决策，并衡量其价值。
#
# 之所以提出这个问题，是因为两个决策的影响大小并不明显可比。加权方案只能在信号已经选出的基金之间重新分配资金，无法投资排名未选中的基金。因此，问题不是更好的配置器
# 是否有帮助，而是它带来的帮助能否与模型系列之间的差异相提并论，还是会小一个数量级。
#
# **集中度会与配置器一起搜索，因为二者会相互影响。**选择 Top-5 时，配置器发挥的空间很小，各方案结果趋同；选择 Top-20 时，篮子中基金的波动率确有差异，各方案也会
# 拉开差距。只看其中一个维度，会把这种交互影响归因于当时改变的那个维度。
#
# **学习目标**
#
# - 说明组合配置器能改变、不能改变基于排名构建的策略中的哪些内容。
# - 在同一组预测上比较等权、分数加权、逆波动率、风险平价、均值-方差和层次风险平价。
# - 将配置器之间的差异与预测来源之间的差异进行对照，而非只看配置器自身的表现尺度。
# - 说明为何集中度和配置器必须共同搜索。
#
# **书中参考**：第 17 章第 17.2 至 17.8 节。
#
# **前置条件**：[`14_backtest`](14_backtest.ipynb) 的信号阶段结果决定本次搜索的起始预测集。
#
# **写入内容**：在 `stage='allocation'` 下，为每个预测集、集中度和配置器组合向 `backtest_runs` 写入一行。
# [`16_risk_management`](16_risk_management.ipynb) 会在此处的领先组合上叠加风险规则，随后 [`17_costs`](17_costs.ipynb) 会评估两者胜出组合的成本。

# %%
"""针对 ETF 领先预测搜索组合配置器与集中度。"""

import json
import time
import warnings

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    strategy_view,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# None 表示使用所有当前有效的预测集；整数值用于限制候选清单的长度。
TOP_N_PREDICTIONS = None
# 尽管下方不会读取这两个名称，此处仍保留绑定，以便测试框架强制使用预览层级并提供工作区——`tests/pm_helpers.py` 中的
# `_declares_tier_and_workspace` 会专门查找这一对变量。若没有它们，规范分支会在原地重新生成内容，而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-which-predictions-the-sweep-starts-from"></a>
#
# ## 1. 搜索的起始预测集
#
# 后续使用的预测集是**按信号阶段 Sharpe** 排出的领先配置，而非按信息系数排序。这是案例研究声明的选择规则；[`14_backtest`](14_backtest.ipynb) 展示了两种排名
# 会产生分歧：在整个横截面上与收益相关性较高的排序，不等于其前端值得持有的排序。
#
# `checkpoints_per_config` 限制单个配置最多有多少个检查点进入后续阶段。如果没有此限制，某个模型系列可能会因一个网络保存了八个检查点，就让八个几乎相同的变体
# 填满候选清单；下方的配置器比较就几乎完全基于同一个预测。

# %%
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
if not LABEL:
    LABEL = bt_config.primary_label
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

# %% [markdown]
# **排名所依据的模型群体。**模型 notebook 重新拟合后，会在同一模型群体名称下发布新一代，而被替代的代次仍保留在登记表中：它仍完整，模式版本未变，并且保留着此前
# 搜索为其登记的回测结果。如果将两代都纳入排名，发布者已退役的身份可能会挤掉当前有效身份的名额；这并非单纯的报告错误——后续每个阶段都会基于退役行继续构建。
# `split_unpublished_members` 会读取模型群体沿革，之后的所有读取都限定在筛选后仍有效的成员上。
#
# 它保留当前模型群体列出的成员，而不只是排除已退役的成员。二者的差别是从未被任何群体列出的身份：没人将这些身份退役，因此排除集合仍会放行它们。

# %%
LIVE_PREDICTIONS = (
    split_unpublished_members(
        open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None),
        load_prediction_index(CASE_STUDY_ID, label=LABEL, split="validation"),
    )
    .live["prediction_hash"]
    .to_list()
)
if not LIVE_PREDICTIONS:
    raise RuntimeError(
        f"no live prediction sets for {CASE_STUDY_ID}/{LABEL}/validation; run 14_backtest first"
    )
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")

# %%
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
    prediction_hashes=set(LIVE_PREDICTIONS),
)
if top_preds.is_empty():
    raise RuntimeError(
        "no signal-stage backtests are registered, so there is nothing to advance; "
        "run 14_backtest first"
    )
print(f"{len(top_preds)} prediction sets advance, ranked by equal-weight top-k Sharpe:")
top_preds.select("source", "sharpe")

# %% [markdown]
# <a id="2-the-sweep"></a>
#
# ## 2. 搜索
#
# 每个进入本阶段的预测，都会与每个集中度和每个配置器组合。与信号阶段一样，这里是对单次 `run_backtest` 调用进行编排：配置器包含在策略规格中，因此会纳入回测哈希，
# 登记表中已有的组合不会重复计算。

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩减价格面板；在运行规格声明该缩减之前，它不会纳入 `backtest_hash`：对相同预测的缩减运行和完整运行会得到相同哈希，因此第二次运行会直接读取
# 第一次的结果，缩减并未生效（ml4t/agent-workspace#911）。在任何哈希生成前于此处声明，可为缩减运行赋予独立身份；`run_backtest` 会根据声明检查面板并将预测范围缩小到该面板，
# 因此搜索实际排序的横截面与此声明一致，上方的 `n_assets` 也描述同一集合。完整运行不声明缩减，其行为与之前逐字节相同。
# 缩减运行属于预览运行。规范层级会拒绝该参数，以防缩窄后的结果进入本书数值所来自的登记表，也避免两者进入同一登记表相互排名：`resolve_best_predictions` 会在某个预测的
# 所有回测结果中取 MAX(sharpe)，而只在少数标的上得到的 Sharpe 可能让某配置超过在整个面板上得到的 Sharpe。`us_equities_panel` 第 16 至 19 章已按这种方式拒绝该参数；
# `canonically_refused_parameters` 会从源码读取此拒绝规则，因此规范测试夹具路径会删除该参数，而不会将一个会在 notebook 第一个单元报错的配置传进来。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)

print(f"Prices: {len(prices):,} rows, {n_assets} tradeable funds")
print(f"Concentration grid: top_k in {TOP_K_VALUES}")
print(f"Allocators ({len(ALLOC_CONFIGS)}): {', '.join(a['method'] for a in ALLOC_CONFIGS)}")
print(
    f"Grid: {len(top_preds)} predictions x {len(TOP_K_VALUES)} concentrations x "
    f"{len(ALLOC_CONFIGS)} allocators = {n_total} backtests"
)

# %% [markdown]
# 均值-方差优化是唯一成本不由网格规模限制的配置器：它在每次再平衡时都会求协方差矩阵的逆，篮子较宽时这一步会占用搜索的大部分时间。循环会测量首次拟合所需时间，
# 估算剩余部分；如果预计总耗时超出预算，就从网格后续部分移除该配置器，并明确报告这一情况，因为如果配置器悄悄缺席下方比较，会被误解为它参与搜索但表现不佳。

# %% [markdown]
# 读者需要同时了解两项事实：本次运行前该**阶段**已有哪些结果，以及**本次执行**实际完成了什么。`run_backtest` 通过同一调用返回缓存结果或新拟合结果，因此如果不区分二者，
# 热启动重跑就会在瞬间报告搜索完成——一个看似正确、实则错误的数字；而如果只报告本次计算的内容，同一次重跑又会看起来像一个空阶段。

# %%
BUDGET_SECONDS = 3600
MVO_METHODS = ("mvo", "mvo_ledoit_wolf")

n_done = 0
served = 0
failures = []
skip_mvo = False
sweep_start = time.monotonic()
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation")
print(f"Allocation-stage backtests already registered: {len(registered_before):,}")

for top_k in TOP_K_VALUES:
    print(f"\n--- top_k = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for alloc in ALLOC_CONFIGS:
            alloc_name = alloc["method"]
            if skip_mvo and alloc_name in MVO_METHODS:
                continue
            n_done += 1

            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
                label=LABEL,
            )

            started = time.monotonic()
            try:
                result = run_backtest(
                    CASE_STUDY_ID,
                    pred_hash,
                    spec,
                    prices=prices,
                    predictions=predictions,
                    label=LABEL,
                    register=True,
                    initial_cash=bt_config.initial_cash,
                    calendar=bt_config.calendar,
                )
            except Exception as error:
                failures.append(
                    {
                        "top_k": top_k,
                        "source": source,
                        "allocator": alloc_name,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            elapsed = time.monotonic() - started
            if result.backtest_hash in registered_before:
                served += 1

            if alloc_name in MVO_METHODS and not skip_mvo:
                remaining = len(top_preds) * len(TOP_K_VALUES) - 1
                projected = (time.monotonic() - sweep_start) + elapsed * remaining
                if projected > BUDGET_SECONDS:
                    skip_mvo = True
                    print(
                        f"    dropping {alloc_name} from the rest of the grid: "
                        f"projected {projected / 60:.0f} minutes against a "
                        f"{BUDGET_SECONDS / 60:.0f} minute budget"
                    )

            print(
                f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                f"Sharpe={result.metrics.get('sharpe', 0):+.3f}"
            )

print(
    f"\nSweep complete in {(time.monotonic() - sweep_start) / 60:.1f} minutes: "
    f"{reuse_disclosure(n_done - served - len(failures), served, len(failures))}"
)

# 本次搜索实际推进的预测集范围比“所有当前有效预测”更窄。资产配置阶段也保留了此前搜索的行；本次未推进的当前有效预测仍可能有历史资产配置行。若将它们纳入报告，
# 当前搜索从未处理的预测就会影响预测来源差异、集中度表和领先配置。
ADVANCED_PREDICTIONS = top_preds["prediction_hash"].to_list()

# 在网格运行中途被移除的配置器只在部分单元格中有结果，因此其均值是在比完整配置器更容易的子集上计算的。比较二者会把截断误当成方法本身的属性。
INCOMPLETE_ALLOCATORS = sorted(MVO_METHODS) if skip_mvo else []
if INCOMPLETE_ALLOCATORS:
    print(
        f"Excluded from the allocator comparison, incomplete grid: "
        f"{', '.join(INCOMPLETE_ALLOCATORS)}"
    )
if failures:
    failure_frame = pl.DataFrame(failures)
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
else:
    print("no backtest raised")

# %% [markdown]
# <a id="3-what-the-allocator-bought"></a>
#
# ## 3. 配置器带来了什么
#
# 从这里开始，本 notebook 查询登记表，而非刚刚运行的搜索，因此表格描述的是整个已登记资产配置阶段，而不仅是本次会话碰巧计算的部分。
#
# 比较范围限定为本 notebook 的标签和已推进的预测集。这两个限制都很重要：登记表会累积本案例研究搜索过的所有标签，以及候选清单不同的早期搜索结果；若把这些行混在一起，
# 就会基于一个从未作为整体相互比较过的模型群体来排列配置器。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
alloc_comparison = explorer.compare_allocators(
    label=LABEL,
    prediction_hashes=ADVANCED_PREDICTIONS,
)
if INCOMPLETE_ALLOCATORS:
    alloc_comparison = alloc_comparison.filter(~pl.col("allocator").is_in(INCOMPLETE_ALLOCATORS))
if alloc_comparison.is_empty():
    raise RuntimeError("the allocation stage registered no comparable rows")

# %% [markdown]
# <a id="against-what-the-allocator-changed-and-what-the-prediction-changed"></a>
#
# ### 对比配置器和预测各自带来的变化
#
# 柱状图显示各配置器的平均 Sharpe。它单独只能说明哪种加权方案的平均表现最好，这只是问题较次要的一面。下方打印的数值才是解读它所需的对照：一方面是不同配置器之间的
# 差异，另一方面是这些配置器所应用的预测集之间的差异。如果后者更大，说明由哪个模型生成排序，比如何为排序加权影响更大；任何配置器都无法挽救一个本身不含信息的预测。

# %% tags=["results"]
alloc_comparison

# %%
ordered = alloc_comparison.sort("avg_sharpe")
fig = go.Figure(
    go.Bar(
        x=ordered["avg_sharpe"].to_list(),
        y=ordered["allocator"].to_list(),
        orientation="h",
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_xaxes(title_text="Mean Sharpe ratio across the allocation sweep")
fig.update_yaxes(title_text="Allocator")
fig.update_layout(
    title="Mean Sharpe by weighting scheme",
    height=380,
    width=800,
    # 左侧边距显式设置，因为配置器名称是 y 轴刻度标签，最长的几个此前会超出画布：渲染出的 PNG 上显示为 "ormal_weighted" 和
#    "score_weighted"。Plotly 会在排布标签之前就确定默认边距。
    margin=dict(t=90, l=150),
)
_span = ordered["avg_sharpe"]
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of mean Sharpe by weighting scheme, one bar per allocator, over the "
    "allocation backtests for the prediction sets this sweep advanced, ordered by that mean, "
    "with a dashed line at zero.",
)

# %% [markdown]
# 本标签下整个资产配置阶段的结果；集中度和加权方案均从各行自身保存的规格中读回。它们不是登记表的列，而是参与计算回测哈希的内容，因此从规格中读取就是读取运行身份所依据的
# 同一份声明，而非其第二个副本。
#
# 这里需要两个读取器，因为没有一个能同时提供两部分信息。`resolve_best_backtest_runs` 返回已保存的规格，但会移除模型信息；`BacktestExplorer.best` 返回模型信息，
# 但会丢弃规格。二者共有 `backtest_hash`，因此以此字段连接。


# %%
def _strategy_field(spec_json: str, section: str, field: str):
    """从已登记的回测规格中读取一个已声明字段。"""
    return strategy_view(json.loads(spec_json)).get(section, {}).get(field)


specs = resolve_best_backtest_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="allocation",
    top_n=100000,
    prediction_hashes=set(ADVANCED_PREDICTIONS),
)
if specs.is_empty():
    raise RuntimeError("the allocation stage registered no rows for this label")
allocation_rows = (
    specs.with_columns(
        pl.Series(
            "allocator",
            [_strategy_field(spec, "allocation", "method") for spec in specs["spec_json"]],
        ),
        pl.Series(
            "top_k",
            [_strategy_field(spec, "signal", "top_k") for spec in specs["spec_json"]],
            dtype=pl.Int64,
        ),
    )
    .drop("spec_json", "sharpe")
    .join(
        explorer.best(
            stage="allocation",
            top_n=100000,
            label=LABEL,
            prediction_hashes=ADVANCED_PREDICTIONS,
        ).select("backtest_hash", "source", "sharpe"),
        on="backtest_hash",
        how="inner",
    )
)
# 在此处统一排除，而非让每个读取器分别排除。由于中途只运行了部分网格的配置器，其平均值是在较容易的子集上计算的，因此已从上方配置器比较中排除。若只在集中度表中
# 过滤，其部分行仍会影响下方的预测来源差异——而该差异会与过滤后的数据框计算出的范围相比较——还可能出现在最后的领先组合中。
if INCOMPLETE_ALLOCATORS:
    allocation_rows = allocation_rows.filter(~pl.col("allocator").is_in(INCOMPLETE_ALLOCATORS))
if allocation_rows.is_empty():
    raise RuntimeError("no allocation row carries both a stored specification and a source")

# %% [markdown]
# 在差异对比下方，同一批行会以另一种方式交叉排列：每个集中度一行，每个配置器一列。篮子较小时，加权方案几乎没有可重新分配的内容，因此集中度最高时各列应趋于一致，
# 随着篮子扩大，各列应逐渐分开；若没有这种情况，说明配置器响应的并非持仓之间的差异程度。

# %% tags=["results"]
by_source = allocation_rows.group_by("source").agg(pl.col("sharpe").mean().alias("avg_sharpe"))
allocator_span = _span.max() - _span.min()
source_span = by_source["avg_sharpe"].max() - by_source["avg_sharpe"].min()
print(f"spread in mean Sharpe across {ordered.height} allocators:         {allocator_span:.3f}")
print(f"spread in mean Sharpe across {by_source.height} prediction sources: {source_span:.3f}")
print(
    "the prediction moved performance more than the allocator did"
    if source_span > allocator_span
    else "the allocator moved performance more than the prediction did"
)

concentration = (
    allocation_rows.drop_nulls(["top_k", "allocator"])
    .group_by("top_k", "allocator")
    .agg(pl.col("sharpe").mean().alias("avg_sharpe"))
    .sort("top_k", "allocator")
)
if concentration.is_empty():
    raise RuntimeError("no allocation row declares both a concentration and an allocator")
print("\nMean Sharpe by concentration and allocator:")
print(concentration.pivot(on="allocator", index="top_k", values="avg_sharpe"))

# %% [markdown]
# <a id="the-leading-combinations"></a>
#
# ### 领先组合

# %% tags=["results"]
# 先在整个已推进的资产配置阶段排序，再限定为网格已完成的配置器——这样中途截断的配置器就不会凭借已经完成的较容易子集登上榜首。先获取完整的深度排名、再截取前十，
# 而不是先请求前十再过滤；后一种做法只要前十中包含被排除行，返回结果就会少于十行。
#
# 连接后会重新排序，因为半连接不保证顺序：它会按连接结果生成的任意顺序返回匹配的左侧行。因此，对未排序结果调用 `head(10)`，得到的只是十个符合条件的行，
# 而非排名前十的行。
_leaders = explorer.best(
    stage="allocation", top_n=100000, label=LABEL, prediction_hashes=ADVANCED_PREDICTIONS
)
if INCOMPLETE_ALLOCATORS:
    _leaders = _leaders.join(
        allocation_rows.select("backtest_hash"), on="backtest_hash", how="semi"
    ).sort("sharpe", descending=True, nulls_last=True)
_leaders.head(10).select("source", "signal_method", "sharpe", "cagr", "max_drawdown")

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 观察要点
#
# **配置器无法选择资产。**这里每种方案都对同一个预测排名选出的同一 Top-k 篮子进行加权，并按同一日历再平衡。上方比较中的两行之间，差别完全来自信号已选定基金之间
# 的资金分配方式，因此配置器的价值上限取决于篮子中基金的差异程度。
#
# **集中度是在配置器发挥作用之前作出的组合决策。**持有 5 只而非 20 只基金，会改变篮子中的基金、实际使用的排名信息量，以及任何加权方案改变结果的空间。因此这里会对
# 集中度进行搜索，而非将其固定，因为“配置器是否重要”的答案会随集中度而变化。
#
# **均值-方差是唯一成本随篮子规模增长的方案。**从滚动窗口估计协方差矩阵并求其逆，会占用大量搜索时间；矩阵中的估计误差也解释了为何该方法的理论优势经常未能
# 体现。上方的预算检查是运行保障，而非对该方法的评价。
#
# **已知局限。**这里所有 Sharpe 都未反映不同方案之间的交易成本差异：在稳定篮子内调整权重的方案，交易次数会多于不调整的方案，而本阶段不会向其收取额外成本。
# [`17_costs`](17_costs.ipynb) 会对这项成本进行评估。波动率窗口是预先声明而非经调优得到的。此外，所有结果都在验证折上测量；不会查看留出集。

# %% [markdown]
# **下一步**：[`16_risk_management`](16_risk_management.ipynb) 会在此处的领先组合上叠加仓位和组合风险规则；随后 [`17_costs`](17_costs.ipynb) 会根据测量结果偏好的方案进行成本网格搜索。

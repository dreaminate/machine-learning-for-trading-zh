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
# <a id="us-firm-characteristics-allocator-sweep"></a>
#
# # 美国公司特征：配置器扫描
#
# **第 17 章——投资组合构建**
#
# 回测笔记本对每只入选股票等权配置。这是一种选择，而非没有选择：其依据是模型在入选集合中的排序噪声过大，不适合据此分配仓位，因此等权做法舍弃了模型自身的排序信息。本笔记本通过三种方式确定仓位规模并比较收益，检验这一理由。
#
# **配置器**将入选股票集合转换为权重。本案例声明了两种配置器。**分数加权**根据模型自身预测分数确定每个仓位的规模，因此模型越有把握的股票获得的资金越多。**共形加权**根据区间而非点估计确定仓位规模：它在模型未拟合的数据上校准每项预测误差分布的宽度，并减少对预测可靠性较低股票的资金配置。当某股票分数较高、区间也较宽时，两种方法会产生不同结果。
#
# 扫描会将这些配置器与回测笔记本已扫描的集中度水平交叉组合，因此每个单元格内的比较都固定集中度，不会将其与仓位定规模规则混为一谈。
#
# 第 1–2 节将资产配置回测写入注册表。第 3 节为只读：通过 `BacktestExplorer` 查询注册表，可重复运行而不必重新执行扫描。
#
# **教材对应：**第 17 章第 17.2–17.8 节
#
# **前置条件：**第 16 章回测笔记本已运行；其登记的基准结果决定哪些预测进入本阶段。

# %%
"""美国公司特征：投资组合配置器扫描。"""

import time
from collections import Counter

import polars as pl

from case_studies.research import open_study, reuse_disclosure
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    backtest_dir,
    load_existing_backtest_hashes,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_PREDICTIONS = None
# 尽管下文不会读取，这两个名称仍保留在此：测试框架会据此强制使用预览模式并提供工作区。`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会精确查找这一对名称。缺少它们时，标准分支会原地重新生成；这需要 CI 检出中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前，先打开研究。在预览等级下，打开研究会激活工作区，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；之后每次调用 `get_case_study_dir` 都会据此解析路径。若先构建 `CASE_DIR`、候选索引或 `BacktestExplorer`，它们会指向已发布的注册表，而本笔记本却会写入预览注册表，两者将无法对接。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

# %% [markdown]
# <a id="1-which-predictions-advance"></a>
#
# ## 1. 哪些预测进入本阶段
#
# 扫描只使用等权基准中排名最高的预测，而非全部预测，因为扫描规模会按乘法增长：每项进入下一阶段的预测都会与集中度网格中的每个水平组合，再与配置器菜单中的每种方法组合。这种选择本身就是过拟合的来源之一，策略分析笔记本需要对其校正；因此这里将它明确记录为一个步骤，而非视为中性操作。

# %%
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
)
print(f"Top {len(top_preds)} prediction sources by equal-weight baseline Sharpe:")
print(top_preds.select(["source", "sharpe"]))

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩小价格面板；在运行规格声明这一点之前，该缩减并未纳入 `backtest_hash`：使用相同预测进行的缩减运行和全量运行会得到相同哈希，因此第二次运行会直接复用第一次的结果，缩减没有带来任何收益（ml4t/agent-workspace#911）。在计算哈希之前于此处声明该参数后，缩减运行会拥有自己的身份；`run_backtest` 会检查价格面板是否符合声明，并将预测限制到该股票池，因此扫描实际排序的横截面与声明一致，上方的 `n_assets` 也描述同一股票集合。全量运行不声明缩减，并与此前字节级相同。
# 缩减运行属于预览运行。标准等级会拒绝它，以免缩减结果进入生成教材数值的注册表，也避免两种总体进入同一注册表相互排序：`resolve_best_predictions` 会对某条预测对应的所有回测取 MAX(sharpe)，若少数股票上的 Sharpe 超过全量面板的结果，就会使该配置领先。`us_equities_panel` 16–19 已采用这种方式拒绝该参数；`canonically_refused_parameters` 会从源码读取拒绝规则，因此标准测试夹具会删除该参数名称，而不是传给一个会在首个单元格报错的笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
print(f"Prices: {len(prices):,} rows, {n_assets} assets")

# %% [markdown]
# <a id="2-allocation-sweep"></a>
#
# ## 2. 资产配置扫描
#
# 网格中的每个单元格由一个预测、一个集中度和一个配置器组成，并通过基准使用的同一个 `run_backtest()` 执行。资产配置设置会写入策略规格，因此规格哈希会将这些运行与等权基准区分开，而不会覆盖基准结果；两阶段的结果也能并列查看。
#
# 下方会打印集中度网格及其对应的股票池。数值较小时，资金集中于模型排名最高的股票；数值较大时，资金会分散到排名较低的股票。因此，该网格体现了确信程度与分散化之间的权衡。
#
# 声明的菜单包括分数加权和共形加权。其他案例扫描的四种配置器此处没有启用，原因有两种；`setup.yaml` 中的 `execution:` 区块上方说明了这两点。
#
# 层次风险平价和均值–方差优化会使用滚动窗口估计持仓股票的相关矩阵或协方差矩阵。此处窗口为 12 个月，因此矩阵秩最多为 11；多空组合的持仓数是集中度水平的两倍——下方网格最窄处为 10 只，最宽处为 100 只。因此，这两种方法仅在最窄网格点上可识别，在其余三个点上不可识别。收缩估计不会改变这一点：案例中的回看期也被用作 MVO 窗口，因此同样只有 12 个观测。
#
# 反波动率加权和风险平价加权不需要矩阵。它们分别根据每项资产的滚动标准差确定权重；虽然 12 个观测估计出的数值会有噪声，但仍可进行估计。此处不启用它们是出于选择，而非无法识别：本案例的资产配置阶段只保留等权基准，以及两种完全不需要回看期的替代方法。
#
# 回测哈希涵盖完整策略规格，因此若相同规格的单元格已登记，就会从注册表读取，而不重新计算。下方摘要分别报告两件事：阶段中包含什么，这是读者需要的信息，无论本次执行是冷启动还是复用，数值都相同；本次执行实际做了什么，这是维护者需要的信息。若只报告一个数字，两者就无法区分；一次复用运行可能会在页面上声称执行了八十次实际上并未运行的回测。
#
# 三类执行计数相加后应等于尝试的单元格数。`n_done` 统计尝试次数，因此失败项必须从已计算数中扣除，否则会被重复报告——既算作已计算，也算作失败。
#
# 复用计数基于扫描开始前已经完整、且磁盘上已有收益文件的哈希；这是 `run_backtest` 从注册表读取结果前检查的两个条件。只查看已登记哈希并不等价：若某行没有收益文件，它会重新计算；若仍计作复用，就会低估实际工作量。
#
# `run_backtest` 会在调用内部补齐配置器默认值——例如，共形规格会在此处加入校准版本和最小校准数量——因此，根据本笔记本持有的规格构造出的哈希并非实际登记的哈希。该集合因此以运行器返回的哈希为键。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
print(f"TOP_K grid: {TOP_K_VALUES} (universe: {n_assets} assets)")

ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
ADVANCED_HASHES = top_preds["prediction_hash"].to_list()

n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)
print(
    f"Total backtests: {len(top_preds)} preds x {len(TOP_K_VALUES)} top_k x "
    f"{len(ALLOC_CONFIGS)} allocs = {n_total}"
)

# %%
n_done = 0
n_failed = 0
n_reused = 0
failures: Counter[str] = Counter()
reusable_before = {
    _hash
    for _hash in load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation")
    if (backtest_dir(CASE_STUDY_ID, _hash) / "daily_returns.parquet").exists()
}
sweep_start = time.monotonic()

for top_k in TOP_K_VALUES:
    print(f"\n--- TOP_K = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]

        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for alloc in ALLOC_CONFIGS:
            alloc_name = alloc["method"]
            n_done += 1

            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                label=LABEL,
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
            )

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

                if result.backtest_hash in reusable_before:
                    n_reused += 1
                print(
                    f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                    f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
                )
            except Exception as error:
                n_failed += 1
                failures[f"{type(error).__name__}: {error}"] += 1
                print(
                    f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                    f"FAILED - {type(error).__name__}: {error}"
                )

stage_total = len(load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation"))
print(f"\nAllocation stage: {stage_total} backtests registered.")
print(
    f"This execution: {reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}, "
    f"over {n_done} cells attempted in "
    f"{(time.monotonic() - sweep_start) / 60:.1f} minutes."
)
for reason, count in failures.most_common():
    print(f"  {count:>4} x {reason[:150]}")

# %% [markdown]
# <a id="3-allocation-analysis"></a>
#
# ## 3. 资产配置分析
#
# 本节为**只读**：通过 `BacktestExplorer` 查询注册表，可重复运行而不必重新执行扫描。
#
# 本次扫描要回答的问题是：根据模型自身分数确定仓位规模，是否比对每只入选股票等权配置收益更高？答案为否有两种可能，含义不同。若配置器结果接近基准，说明入选集合内部的排序没有提供太多超出成员身份的信息，等权是合适的默认选择。若配置器结果远低于基准，则表示按分数定规模会主动将资金集中到排序中噪声最大的部分。

# %% [markdown]
# 下方所有查询都限制为此标签，以及第 1 节选出的十个预测。注册表会不断累积结果：第 16 章的扫描为每个预测在每个集中度下都登记了基准；本案例声明了三个标签；本节重跑时只会读取已有结果，不会新增结果。若不加限制，表格描述的将是全部累积结果，而非本次扫描；即使产生某结果的扫描已被取代，它仍会继续显示。
#
# `best` 不会返回配置器或集中度——而这正是本笔记本要改变的两个维度。二者都在回测规格中，因此从规格中读回并按 `backtest_hash` 连接。两个阶段一次性读取，因为等权基准也需要这两列。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

grid = (
    explorer.specs(["signal", "allocation"])
    .with_columns(
        allocator=pl.col("spec_json").str.json_path_match("$.strategy.allocation.method"),
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64),
    )
    .drop("spec_json")
)

# %% [markdown]
# 下方所有表格都基于两个数据框。基准结果同时限制为本次扫描使用的集中度和进入本阶段的预测，因此每次等权运行都对应一对资产配置运行，而不是第 16 章整个扫描中的某一项。
#
# 下方基准行标签统一使用同一种写法，因为图表标题会与它比较；若出现两个副本，它们可能会对基准行的名称产生分歧。

# %%
EQUAL_WEIGHT_LABEL = "equal_weight (ch16 baseline)"

# %%
alloc_runs = explorer.best(
    stage="allocation", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES
).join(grid.filter(pl.col("stage") == "allocation").drop("stage"), on="backtest_hash", how="inner")
baseline_runs = (
    explorer.best(stage="signal", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES)
    .join(grid.filter(pl.col("stage") == "signal").drop("stage"), on="backtest_hash", how="inner")
    .filter(pl.col("names_per_side").is_in(TOP_K_VALUES))
    .with_columns(allocator=pl.lit(EQUAL_WEIGHT_LABEL))
)
every_run = pl.concat([baseline_runs, alloc_runs], how="vertical_relaxed")

# %% [markdown]
# <a id="how-many-paths-went-bankrupt"></a>
#
# ### 有多少回测路径破产
#
# 多空组合一个周期内的亏损可能超过本金。多头腿的亏损不会超过其投入成本，但集中做空遭遇轧空时，损失可能超过账户持有的资金。引擎不会触发保证金追缴，因此净值会继续穿过零点复利计算，之后每个周期都在负余额上运算，从而反转盈亏方向。`max_drawdown` 比完全亏损还差，正是这种情况：谷值为负，相对峰值的比例会低于 -1。
#
# 先报告破产数量，再报告均值，因为把破产路径纳入平均值，得不到任何实际运行的表现。统计涵盖基准和两种配置器，因此后续比较的是实际测得的破产率，而非测量值与预期值；并按集中度分别报告，因为读者选择的正是集中度。这里会打印所有行，而非使用 Polars 默认的十行：没有破产路径的集中度水平与出现破产路径的水平同样是答案的一部分，省略它们会让完整网格看起来像是尚未打印。

# %% tags=["results"]
insolvency = (
    every_run.group_by("allocator", "names_per_side")
    .agg(runs=pl.len(), insolvent=(pl.col("max_drawdown") <= -1.0).sum())
    .sort("names_per_side", "allocator")
)
with pl.Config(tbl_rows=insolvency.height):
    print(insolvency)

# %% [markdown]
# <a id="by-allocator"></a>
#
# ### 按配置器分组
#
# 对每个配置器，将所有集中度和预测的 Sharpe 求平均，每个配置器对应一行；此外，还会对相同预测在相同集中度下的等权基准结果求平均。等权不是配置器，其规格中没有资产配置区块，因此此处将它与配置器结果一并平均，而不是从配置器表中读取；使用的运行恰好就是上方计数所覆盖的那些运行。
#
# 这里关注的是平均值：单个高值只能说明哪个组合恰好排名最高，而平均值则说明该定规模规则在整个网格中是否有帮助。若行间差异相对于任一行内部的跨度很小，就不能据此证明某条规则优于另一条。
#
# **下方每项统计都只基于净值未归零的运行计算**，资不抵债的运行数量会单独列出，而不会混入统计。净值穿过零点后，后续时段都在负余额上运算：所有盈亏的符号都会反转，因此收益序列不再具有通常的收益含义，其均值、标准差及二者之比也都不再是名称所声称的量。回撤最明显——它是相对于负谷值计算的无界比率，会主导与之求平均的结果；但 Sharpe 同样失去意义，根据它给配置器排序，就是按它们从未实现过的运算结果排序。
#
# 将所有运行都纳入平均，再在表格下方披露破产数量也不行：附注不会让上方的数值变得有意义；读者若遵循计算方法而非注意事项，就会复现错误排序。无法测量的运行应计数，而不是纳入平均。
#
# 因此，首先应读取 `insolvent` 列。若某配置器的均值仅基于少数幸存路径计算，它就无法与所有路径都存活的配置器进行公平比较；这两个计数会说明这一点。

# %% tags=["results"]
SOLVENT = pl.col("max_drawdown") > -1.0
allocator_comparison = (
    every_run.group_by("allocator")
    .agg(
        n=pl.len(),
        insolvent=(~SOLVENT).sum(),
        avg_sharpe=pl.col("sharpe").filter(SOLVENT).mean(),
        best_sharpe=pl.col("sharpe").filter(SOLVENT).max(),
        avg_max_dd=pl.col("max_drawdown").filter(SOLVENT).mean(),
    )
    # 若某配置器的所有运行都已资不抵债，就没有可用于排序的平均值；否则 Polars 会将其空值排在首位，使比较结果由唯一一个完全没有测量值的行决定。
    .sort("avg_sharpe", descending=True, nulls_last=True)
)
print(allocator_comparison)

# %%
import matplotlib.pyplot as plt

# 只绘制有平均值的配置器。若某配置器的运行全部资不抵债，此处对应空值；没有长度的柱形与数值为零的柱形无法区分。
plottable = allocator_comparison.filter(pl.col("avg_sharpe").is_not_null())
unplotted = allocator_comparison.height - plottable.height
if unplotted:
    print(f"{unplotted} allocator(s) had no solvent run and are absent from the chart")

if not plottable.is_empty():
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(
        plottable["allocator"].to_list(),
        plottable["avg_sharpe"].to_list(),
        color=COLORS["blue"],
    )
    # barh 从下向上填充；若不反转 y 轴，数据框中的降序到图上就会变成升序，使图表与上方表格相矛盾。
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe, averaged over concentration and prediction")
    # 标题从数据框推导而来，而非预先断言，因此不会与其描述的排序相冲突。数据框已排序，领先者就是第一行。
    leader = plottable["allocator"][0]
    add_message_title(
        ax,
        (
            f"{leader} averages highest across the grid"
            if leader != EQUAL_WEIGHT_LABEL
            else "Neither sizing rule averages above equal weighting across the grid"
        ),
        subtitle=(
            "Solvent validation runs only, averaged over concentration and prediction, "
            "net of the declared commission and slippage"
        ),
    )
    show_with_alt(
        fig,
        "Horizontal bar chart of average validation Sharpe over the solvent runs, for "
        "each way of sizing the selected names, longest bar at the top. The bars are "
        "read against the table above it, which carries the same averages beside the "
        "count of runs that went insolvent and are therefore not in them.",
    )

# %% [markdown]
# <a id="the-upper-tail-of-the-allocation-grid"></a>
#
# ### 资产配置网格的上尾
#
# 列出净值未归零的回测中，资产配置阶段 Sharpe 最高的十项，以及每项对应的集中度和配置器。应结合上表阅读，而非单独解读：这只是网格分布的上尾，因此首行是 80 次抽样中的最大值，会受到尝试次数的抬高。此处值得关注的是，某个配置器或某种集中度是否占据整个上尾（这可能形成模式），还是上尾结果较为混杂（这说明网格没有找到可靠排序）。
#
# 这里排除资不抵债的回测，原因与均值计算中排除它们相同；这项排除是保护措施，并不能校正此表。净值穿过零点后，盈亏方向会反转，因此其 Sharpe 是对已经亏光的组合进行算术运算，可能出现在任意位置，包括排名首位。此类结果是否会进入前十取决于具体运行；而上尾中只需混入一项，就会造成最大影响。因此无论过滤器是否会剔除结果，始终应用过滤。网格先排序、后过滤；只要有十项未破产运行，仍会显示十行。

# %% tags=["results"]
top10 = (
    explorer.best(stage="allocation", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES)
    .join(
        grid.filter(pl.col("stage") == "allocation").drop("stage"),
        on="backtest_hash",
        how="left",
    )
    .filter(SOLVENT)
    .head(10)
)
print(top10.select("source", "allocator", "names_per_side", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够证明什么，不能证明什么
#
# 本次扫描回答一个范围明确的问题：固定预测和集中度后，根据模型分数或共形区间确定仓位规模，是否比等权配置收益更高？在比较意义上，这项分析是公平的，因为每种配置器处理的入选股票和集中度都相同。
#
# 但从另一个意义上说，它并不独立；这一点会延续到后续阶段。进入本阶段的预测是在等权基准上排名最高的预测，因此本阶段继承了该筛选，并在其上又加入自己的网格。这两个数量都会纳入策略分析笔记本用于校正的试验次数，而从上表读取 Sharpe 时看不到其中任何一个数量。
#
# 此处 Sharpe 已扣除 `setup.yaml` 声明的佣金和滑点，并按每次调仓的换手计算。尚未检验的是这一成本假设是否合适。此阶段比上一阶段更需要考虑这一点，因为不同配置器的交易量不同：每月重新调整所有仓位的规则，比只改变持仓股票的规则换手更多；因此成本假设过低，会特别抬高更活跃规则的表现。只在单一成本水平下比较无法揭示这一点。
#
# **接下来：**[`13_risk_management`](13_risk_management.ipynb) 会尝试提前退出持仓。成本笔记本会在其后运行，使用本案例最终报告的单个配置——共同依据基准、本次网格和风险阶段进行筛选——并观察随着费用提高，该配置的 Sharpe 衰减速度。

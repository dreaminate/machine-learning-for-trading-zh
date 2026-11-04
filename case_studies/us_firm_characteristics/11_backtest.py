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
# <a id="us-firm-characteristics-backtest-and-equal-weight-baseline"></a>
#
# # 美国公司特征：回测与等权基准
#
# **第 16 章——策略模拟**
#
# 美国公司特征案例是横截面预测的学术基准：由异常特征描述的美国股票宽幅月度面板。在此之前的每个模型笔记本都将验证集预测写入运行日志。本笔记本将这些预测集分别转换为多空、等权策略——每种建仓方案对应一个策略——并登记各自收益。此处不会读取封存的留出集。
#
# **建仓方案**说明如何将排序转为持仓：做多排名前 *k* 只股票，做空排名后 *k* 只股票，两边等权。对同一组预测扫描多个 *k* 值，可以将模型的排序能力与基于该排序的组合需要集中到何种程度才能盈利区分开来。
#
# 分三步进行：
#
# 1. **流程检验**——检查随机排序经过相同代码路径时不会产生收益，确保后续的正向结果不是引擎造成的假象。
# 2. **参数扫描**——将每个预测集与每种建仓方案组合。
# 3. **基准结果面**——读回扫描登记的结果。
#
# 第 1–2 节会写入注册表。第 3 节为只读：通过 `BacktestExplorer` 查询注册表，可重复运行而不必重新执行扫描。
#
# **教材对应：**第 16 章第 16.4–16.8 节
#
# **前置条件：**已完成本案例第 11–15 章所述的模型训练。

# %%
"""第 16 章：美国公司特征的回测与等权基准。"""

import time
from collections import Counter
from itertools import cycle

import polars as pl

from utils.style import COLORS, add_message_title, apply_ml4t_style, show_with_alt

apply_ml4t_style()

from case_studies.research import open_study, reuse_disclosure
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import (
    normalize_prediction_columns,
    run_backtest,
    run_plumbing_test,
)
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
)
from case_studies.utils.sweep_config import get_entry_schemes_for, get_top_n_predictions
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
SPLIT = "validation"
TOP_K = 20
# 只会缩小价格面板，不会影响其他内容。向量化回测以预测数据框中的 weight x y_true 计算收益，因此股票池与损益均来自预测，而非这些价格；价格面板只提供调仓日历，无论其中有哪些股票，日历都是相同的 110 个
# 月末。根据本笔记本的实测：300 只股票与全量 3,708 只股票相比，对一个含 8 个预测的扫描中全部 32 次回测，Sharpe、CAGR 和回撤都逐位相同；耗时为 21 秒对 19 秒。保留此参数是因为整组笔记本都共享它，但它不会减少本笔记本的运行量。
# TOP_N_PREDICTIONS 才是能减少运行量的参数。
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 即使已有完整的 backtest_hash，设为 True 仍会重新回测。
TOP_N_PREDICTIONS = None
# 无优势信号的 Sharpe 与零值偏离多远时，流程检验才会将其判为引擎故障而非抽样噪声。整组笔记本使用 1.5。
PLUMBING_SHARPE_TOLERANCE = 1.5
# 尽管下文不会读取，这两个名称仍保留在此：测试框架会据此强制使用预览模式并提供工作区。`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会精确查找这一对名称。缺少它们时，标准分支会原地重新生成；这需要 CI 检出中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前，先打开研究。在预览等级下，打开研究会激活工作区，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；之后每次调用 `get_case_study_dir` 都会据此解析路径。若先构建 `CASE_DIR`、预测索引或 `BacktestExplorer`，它们会指向已发布的注册表，而扫描却写入预览注册表，两者将无法对接。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 设置与流程检验
#
# 回测引擎可能会制造出策略从未赚到的收益——例如按策略无法成交的价格成交、根据已包含结果信息的列进行排序，或将策略从未持有过的仓位进行复利计算。这些问题都不会以报错形式出现，而会表现为一个很好的 Sharpe。
#
# 区分这些问题的方法，是让不含信息的信号经过同一代码路径。验证集实际价格保持不变，模型分数替换为带固定随机种子的随机排序，结果再经过模型预测将使用的同一向量化回测。随机排序没有优势，因此它若有收益，收益就来自引擎。
#
# 结果不会恰好为零。即使没有优势，有限月份样本算出的 Sharpe 也会在零值附近波动，因此要与容忍范围比较，而非要求等于零；容忍范围会与结果一同打印。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")

if not LABEL:
    LABEL = bt_config.primary_label

print(f"""=== Protocol Term Sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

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

pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=LABEL,
    split=SPLIT,
)
if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{LABEL}/{SPLIT}"
    raise RuntimeError(msg)

plumbing_predictions = normalize_prediction_columns(
    read_predictions(CASE_STUDY_ID, pred_index["prediction_hash"][0])
)

# %%
strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    label=LABEL,
    signal={
        "method": "score_weighted_top_k",
        "top_k": TOP_K,
        "long_short": bt_config.long_short,
    },
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        predictions=plumbing_predictions,
        label=LABEL,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "PASS" if abs(random_sharpe) < PLUMBING_SHARPE_TOLERANCE else "FAIL"
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]")
    print(f"Tolerance: |Sharpe| < {PLUMBING_SHARPE_TOLERANCE}")

    if status == "FAIL":
        print("WARNING: Random signal produces non-trivial Sharpe - investigate pipeline")
except ValueError as e:
    if "zero variance" in str(e).lower():
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)")
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-parametric-sweep"></a>
#
# ## 2. 参数扫描
#
# 使用与单次回测**相同的 `run_backtest()` 函数**，扫描所有预测集与建仓方案的组合。扫描只负责编排，不另写一套实现。
#
# 下方会按家族打印预测索引，因此扫描前即可看到要扫描的结果面。因果 DML 估计的是处理效应，记录在单独的注册表中，不会产生交易预测；因此它按设计不在此处，而非有所遗漏。本笔记本只评估主标签；其他标签需要分别运行，并非该结果面的隐藏维度。

# %%
if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

n_predictions = len(pred_index)
print(f"Predictions to sweep: {n_predictions}")
print(pred_index.group_by("family").len().sort("family"))
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
if ic_min is not None:
    print(f"  IC range: {ic_min:.4f} to {ic_max:.4f}")
else:
    print("  IC range: not yet computed")

# %%
entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
n_schemes = len(entry_schemes)

print(f"\nEntry schemes ({n_schemes}):")
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})")

total_backtests = n_predictions * n_schemes
print(
    f"\nTotal grid: {n_predictions} predictions x {n_schemes} schemes = {total_backtests} backtests"
)

# 如果网格没有任何方案，这是配置错误，而非结果；问题发生时也不会有提示：`get_entry_schemes_for` 会丢弃横截面无法实现的每个已声明 k，并返回空列表。因此，下方扫描会在零秒内结束，报告零次失败，而之后每节读取的都是本次运行从未写入的注册表。应在此处拒绝执行，此时解释问题的数值仍然可见；不要等到后续单元格首次读取空结果时再触发异常（ml4t/agent-workspace#1075）。
if n_schemes == 0:
    raise RuntimeError(
        f"No entry scheme in backtest.sweep.top_k_grid[{LABEL!r}] is feasible on "
        f"{n_assets} assets. A scheme needs k < n_assets, because k == n_assets is the "
        f"whole universe and that is the equal-weight benchmark rather than a "
        f"prediction-based portfolio; long-short additionally needs 2k <= n_assets so the "
        f"two legs stay disjoint. Widen the universe (MAX_SYMBOLS) or declare a smaller k."
    )

# %%
results = []
failures: Counter[str] = Counter()
t0 = time.time()
failed = 0
skipped = 0
completed_attempts = 0
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
print(f"Existing equal-weight baseline hashes in registry: {len(existing_hashes):,}")

for pred_row in pred_index.iter_rows(named=True):
    pred_hash = pred_row["prediction_hash"]
    source = pred_row["source"]
    ic_mean = pred_row["ic_mean"]

    pending_schemes = []

    for scheme in entry_schemes:
        signal = {
            "method": scheme["method"],
            "top_k": scheme.get("top_k", 20),
            "long_short": bt_config.long_short,
        }
        signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
        spec = build_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            prices=prices,
            traded_universe=TRADED_UNIVERSE,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
            chapter="ch16",
            # 该标签声明的步长属于回测身份，只有通过 `label=` 才会写入规格。若未传入，下面的哈希不会与任何运行登记的哈希相同，注册表中的所有基准行都会被视为缺失，扫描便会全部重新计算（ml4t/agent-workspace#1028）。
            label=LABEL,
            signal=signal,
        )
        backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        if backtest_hash in existing_hashes:
            skipped += 1
            completed_attempts += 1
            if completed_attempts % 20 == 0 or completed_attempts == total_backtests:
                elapsed = time.time() - t0
                rate = completed_attempts / elapsed if elapsed > 0 else 0
                print(
                    f"  [{completed_attempts}/{total_backtests}] {elapsed:.0f}s "
                    f"({rate:.1f} bt/s) | failed: {failed}"
                )
            continue
        pending_schemes.append((scheme, spec))

    if not pending_schemes:
        continue

    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))

    for scheme, spec in pending_schemes:
        try:
            result = run_backtest(
                CASE_STUDY_ID,
                pred_hash,
                spec,
                prices=prices,
                predictions=predictions,
                label=LABEL,
                register=True,
                force_rebacktest=FORCE_REBACKTEST,
                initial_cash=bt_config.initial_cash,
                calendar=bt_config.calendar,
            )

            results.append(
                {
                    "prediction_hash": pred_hash,
                    "source": source,
                    "ic_mean": ic_mean,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "backtest_hash": result.backtest_hash,
                    "sharpe": result.metrics["sharpe"],
                    "total_return": result.metrics["total_return"],
                    "max_drawdown": result.metrics["max_drawdown"],
                    "cagr": result.metrics.get("cagr", 0.0),
                    "volatility": result.metrics.get("volatility", 0.0),
                    "num_trades": result.metrics.get("num_trades", 0),
                    "error": None,
                }
            )
            if result.backtest_hash:
                existing_hashes.add(result.backtest_hash)
        except Exception as error:
            # 回测若抛出异常也会被记录，而不会丢失。下方会保留并统计每种原因：否则，即便扫描中的回测全部失败，它仍会打印完成信息和失败数；第 3 节随后读取扫描从未写入的注册表，笔记本也没有说明失败原因。
            failed += 1
            failures[f"{type(error).__name__}: {error}"] += 1
            results.append(
                {
                    "prediction_hash": pred_hash,
                    "source": source,
                    "ic_mean": ic_mean,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "backtest_hash": None,
                    "sharpe": None,
                    "total_return": None,
                    "max_drawdown": None,
                    "cagr": None,
                    "volatility": None,
                    "num_trades": None,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

        completed_attempts += 1
        if completed_attempts % 20 == 0 or completed_attempts == total_backtests:
            elapsed = time.time() - t0
            rate = completed_attempts / elapsed if elapsed > 0 else 0
            print(
                f"  [{completed_attempts}/{total_backtests}] {elapsed:.0f}s "
                f"({rate:.1f} bt/s) | failed: {failed}"
            )

elapsed = time.time() - t0
print(f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(len(results), skipped, failed)}")
for reason, count in failures.most_common():
    print(f"  {count:>5} x {reason[:150]}")

# %% [markdown]
# <a id="3-equal-weight-baseline-evaluation"></a>
#
# ## 3. 等权基准评估
#
# 本节为**只读**：通过 `BacktestExplorer` 查询注册表，不依赖刚刚执行过扫描。你可以随时重新运行本节，以分析已有结果。
#
# 扫描可以回答两个问题：预测能否转化为正的验证集 Sharpe；模型预测排序与结果之间的秩相关，与基于该排序构建的组合收益之间有多大对应关系。
#
# 第二个问题值得关注，但必须在同一家族*内部*询问，而非将所有家族放在一起。各家族在两个指标轴上的水平不同，仅凭这种差异汇总数据就可能产生正相关，无论任何单个家族内部的 IC 和 Sharpe 是否同步变化。因此，下方散点图按家族着色：汇总后的点云与着色后的分组可能传达相反结论，只有按颜色分组才能回答所提出的问题。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="the-upper-tail-of-the-surface"></a>
#
# ### 结果面的上尾
#
# 每个配置最多占两个名额后，列出净值未归零的十个最强回测，以及生成它们的模型和每侧交易的股票数量。这并不只是 Sharpe 最高的十项：某配置后续检查点的结果往往与最佳检查点相近；若不设名额上限，它们会一同进入并占满表格。应将其视为结果分布的上尾，而非筛选结果：它们是数百次扫描中较大的抽样值，最大值会因尝试次数而向上偏。下方的 Deflated Sharpe Ratio 会对这种偏差作初步校正，策略分析笔记本会正面处理筛选问题。这里的结果已扣除 `setup.yaml` 声明的佣金和滑点，并按每次调仓的换手计算；尚未应用组合构建、其他成本假设或风险叠加层。接下来的三个笔记本会依次加入这些内容。

# %% tags=["results"]
# 多空组合一个周期内的亏损可能超过本金：多头腿的最大亏损为 -100%，而空头腿的亏损没有上限；集中做空遇到轧空时，成本可能超过账户持有的资金。引擎不会触发保证金追缴，因此净值会继续穿过零点复利计算，之后每个周期都在负余额上进行运算——这会反转盈亏方向，使报告的 Sharpe 失去意义，而不只是表现不佳。`max_drawdown` 达到 -100% 就表示这种情况：谷值达到或跌破零点，因此相对峰值的比例达到 -1。边界值也算作破产——净值恰好为零后便不再产生收益——这是第 12 章分配阶段采用的约定。
all_runs = explorer.best(stage="signal", top_n=9999)
ruined = all_runs.filter(pl.col("max_drawdown") <= -1.0)
print(f"runs whose equity reached zero or went negative: {ruined.height} of {all_runs.height}")
if ruined.height:
    print(
        "their reported Sharpe ranges "
        f"{ruined['sharpe'].min():.2f} to {ruined['sharpe'].max():.2f}, computed on periods "
        "with no capital left to earn a return"
    )

# 单个模型配置最多占据这么多个名额。每个配置会在每个检查点发布一组预测，而这些检查点的结果彼此相近；若只按 Sharpe 排序，它们会同时进入前列，使最强配置占满表格，读者看到的就成了某个模型的检查点，而不是扫描中承诺展示的最佳结果。设置此上限前，`gbm/leaves_7_mse` 占据了十个名额中的八个，两个配置合计占满全部十个名额，其他家族完全没有出现。
MAX_SLOTS_PER_CONFIG = 2

# 仅在净值未归零的回测中排序。净值归零的路径仍会计算 Sharpe，而且在负余额上计算出的 Sharpe 可能超过所有保住本金的策略——若将它们全部纳入排序，表格可能会把其中一个列为最佳。`all_runs` 已按 Sharpe 降序排列，因此按每个来源累计计数，保留每个配置的前几个结果并丢弃其余项。下方图表也以相同方式筛除资不抵债的运行；它们展示所有运行的分布，因此不在图表中应用名额上限。
top = (
    all_runs.filter(pl.col("max_drawdown") > -1.0)
    .with_columns(slot=pl.int_range(pl.len()).over("source"))
    .filter(pl.col("slot") < MAX_SLOTS_PER_CONFIG)
    .drop("slot")
    .head(10)
)

# `best` 报告 `signal.method`，而本次扫描中所有建仓方案的该字符串都相同。因此单看此表无法区分每侧 5 只股票和每侧 50 只股票的组合——而持仓集中度正是扫描所要改变的维度。集中度保存在同一规格的另一个键中，此处将其连接回来。
concentration = (
    explorer.specs("signal")
    .drop("stage")
    .with_columns(
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64)
    )
    .drop("spec_json")
)

top = top.join(concentration, on="backtest_hash", how="left")
print(top.select("source", "names_per_side", "sharpe", "cagr", "max_drawdown"))
_families = top["family"].n_unique()
_other_best = all_runs.filter(
    (pl.col("max_drawdown") > -1.0) & (pl.col("family") != top["family"][0])
)["sharpe"].max()
print(
    f"At most {MAX_SLOTS_PER_CONFIG} slots per configuration: "
    f"{top['source'].n_unique()} configurations, {_families} "
    f"{'family' if _families == 1 else 'families'}."
)
# 名额上限区分了排序表中看似相同的两种情况：一个配置的检查点占满表格，是相似结果重复排名造成的假象；一个家族占满表格，则可能是真实发现。我们可以核查而非断言是哪种情况：将领先家族之外的最佳未破产回测与表中最弱的一项并列打印。
print(
    f"{top['family'][0]} fills the table on merit - its weakest entry here is "
    f"{top['sharpe'].min():.3f} and the best solvent run of any other family is "
    f"{_other_best:.3f}."
)

# %% [markdown]
# <a id="by-model-family"></a>
#
# ### 按模型家族
#
# 按家族分组回答的是与上表不同的问题：不再问哪个单独配置排名最高，而是问某家族的策略整体是否值得交易。若某家族的 Sharpe 最大值很高但中位数接近零，说明它只抽中了一个幸运结果；若中位数显著高于零，才说明该家族产生了信号。扫描规模会抬高最大值，却不会同样抬高中位数。
#
# 所有行都固定使用同一标签，因此此处区分家族的是模型及其检查点，而非模型拟合的目标。
#
# Sharpe 列按净值未归零的运行计算；`insolvent` 统计净值归零的家族运行数，`unknown` 统计未记录回撤的运行数，这些运行不纳入统计，但也不会被称为失败。解读表格时这三项都不可缺少：若把破产运行纳入，统计结果会失去意义；若丢弃它们却不计数，就会只根据幸存运行评价家族，使大多数运行都归零的家族仅凭少数幸存者展示 Sharpe。阅读中位数时，应结合旁边的计数理解。

# %% tags=["results"]
families = explorer.compare_families(stage="signal", exclude_insolvent=True)
print(families)
print(
    f"Sharpe statistics are computed over solvent runs only; `insolvent` and `unknown` "
    f"count the rest. Across all families, {ruined.height:,} of {all_runs.height:,} "
    f"registered signal-stage runs reached zero or went past it."
)

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 只展示净值未归零的回测。破产路径仍会有 Sharpe 和 IC，但将它们画出来，会把没有意义的数值放进供读者据以得出结论的分布中。
all_signal = explorer.best(stage="signal", top_n=9999).filter(pl.col("max_drawdown") > -1.0)
if not all_signal.is_empty():
    axes[0].hist(all_signal["sharpe"].to_numpy(), bins=30, color=COLORS["blue"], edgecolor="white")
    axes[0].axvline(0, color=COLORS["amber"], linestyle="--", linewidth=1)
    axes[0].set_xlabel("Validation Sharpe ratio")
    axes[0].set_ylabel("Strategies")
    add_message_title(
        axes[0],
        "Almost every baseline earned a positive validation Sharpe",
        subtitle="Net of the declared commission and slippage; no allocation or risk overlay",
    )

    # 从未计算过 IC 的预测在此坐标轴上没有位置。若将其填为零，就会把它放在一个并不属于它的数值上，使一列未测量预测堆在原点，并压平已测量预测所显示的关系。应将它们剔除并报告数量。
    scored = all_signal.filter(pl.col("ic_mean").is_not_null())
    unscored = all_signal.height - scored.height
    # 按家族着色，因为本面板要回答排序能力与组合收益是否同步变化，而家族正是区分比较组别的依据。没有颜色区分的点云无法回答这个问题。
    # 使用循环取色而非按索引取色：否则，上游新增的第五个家族会悄无声息地从图中消失。
    palette = cycle([COLORS["amber"], COLORS["blue"], COLORS["copper"], COLORS["slate"]])
    for colour, (family,) in zip(palette, sorted(scored.select("family").unique().rows())):
        group = scored.filter(pl.col("family") == family)
        axes[1].scatter(
            group["ic_mean"].to_numpy(),
            group["sharpe"].to_numpy(),
            alpha=0.5,
            s=20,
            color=colour,
            label=family,
        )
    axes[1].axhline(0, color=COLORS["recede"], linestyle="--", linewidth=1)
    axes[1].set_xlabel("Prediction IC (mean across validation months)")
    axes[1].set_ylabel("Validation Sharpe ratio")
    axes[1].legend(frameon=False, fontsize=8)
    add_message_title(
        axes[1],
        "Higher IC does not mean higher Sharpe inside a family",
        subtitle="One point per prediction set and entry scheme, coloured by model family",
    )
    print(
        f"Strategies plotted: {scored.height:,} | dropped for no computed IC: {unscored:,} "
        f"| excluded as insolvent: {ruined.height:,}"
    )

# 不调用 tight_layout()：仓库范围内的 matplotlibrc 将 `figure.constrained_layout.use: True` 设为默认值；在此基础上调用 tight_layout() 会使 matplotlib 切换布局引擎，并在图下方的 stderr 区块中输出提示。参见 ml4t/agent-workspace#1106。
show_with_alt(
    fig,
    "Two panels over the solvent baseline backtests: on the left a histogram of validation Sharpe "
    "with a dashed line at zero, on the right one point per prediction set and entry scheme "
    "placing validation Sharpe against mean prediction IC, coloured by model family.",
)

# %% [markdown]
# <a id="deflated-sharpe-ratio"></a>
#
# ### Deflated Sharpe Ratio（校正后 Sharpe 比率）
#
# **Deflated Sharpe Ratio** 衡量的是：已知为找到某个观察到的 Sharpe 尝试过多少种策略后，该 Sharpe 有多令人意外。若针对同一个验证期尝试足够多的配置，那么即使其中没有任何策略具备优势，最大 Sharpe 也会很高，因此不能单独将原始数值视为证据。
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right]$$
#
# $\hat{SR}$ 是观察到的 Sharpe，$T$ 是用于计算它的收益观测数。$SR^*$ 是校正所使用的基准：在完全没有优势时，*N 次独立尝试中的最佳结果*预期可达到的 Sharpe；该数值随试验次数增加。$\hat{\gamma}_3$ 和 $\hat{\gamma}_4$ 分别为收益的偏度和峰度，它们位于分母中，是因为从非对称或厚尾收益估计出的 Sharpe，比从正态收益中估计出的相同数值精度更低。$\Phi$ 为标准正态分布的累积分布函数，因此结果可解读为概率。
#
# 此处只能计算每个策略层面的部分。$SR^*$ 取决于整条流程总共运行多少次试验；由于分配、成本和风险变体的三个笔记本尚未运行，试验总数还未知。本单元格报告原始 Sharpe 及其策略层面不确定性；校正值、有效试验数和回测过拟合概率，会在试验数量确定后由策略分析笔记本统一计算。

# %%
from case_studies.utils.backtest_loaders import print_stage_dsr_summary

print_stage_dsr_summary(explorer, top_n=20, head=10)

# %% [markdown]
# <a id="sharpe-progression-preview"></a>
#
# ### Sharpe 变化预览
#
# 注册表为每个预测在每个阶段各记录一行，因此若某项预测已经经过分配、成本和风险叠加层，就能看到每个阶段对其 Sharpe 的影响。在流程的当前节点，变化记录中只有等权基准，这正是预期呈现的内容：后续阶段尚未执行，本笔记本会如实展示这一点，而不会暗示它们已经运行。

# %%
if not top.is_empty():
    best_pred = top["prediction_hash"][0]
    prog = explorer.progression(best_pred)
    if not prog.is_empty():
        print(f"\nSharpe progression for the highest-Sharpe prediction ({top['source'][0]}):")
        print(prog.select("stage", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够证明什么，不能证明什么
#
# 流程检验是此处唯一能够独立成立的结论。不含信息的排序经过了模型预测所使用的同一代码路径，其 Sharpe 已与相应容忍范围一同打印。这一检验使我们可以将后续 Sharpe 解读为来自预测本身，而非回测引擎。
#
# 其他内容都是一个结果面，而非最终结果。每个预测集都按每种集中度进行了交易，结果也已登记，供后续笔记本读取。这个结果面有两个值得记住的性质。首先，它是一个样本群组：数百个配置针对同一验证期进行了尝试，因此其中最大 Sharpe 是许多抽样值的最大值，会因尝试次数而向上偏。其次，它是特定意义上的基准——已扣除声明的佣金和滑点，但所有仓位仍为等权，只测试了一种成本假设，也没有应用风险叠加层。接下来的三个笔记本会分别放宽其中一项。
#
# 校正第一项偏差需要完整的研究漏斗——只有最后一个阶段运行后，试验次数才会确定——因此此处只计算单个策略的 Deflated Sharpe Ratio，群组层面的统计值留空。策略分析笔记本会在最后统一计算这些统计值。
#
# **接下来：**投资组合管理笔记本会研究，与等权相比，在选中的股票间进行资金分配会带来什么变化。

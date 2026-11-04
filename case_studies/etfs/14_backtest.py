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
# <a id="etf-rotation-from-a-predicted-ranking-to-a-traded-strategy"></a>
#
# # ETF 轮动：从预测排名到交易策略
#
# 到 [`13_model_analysis`](13_model_analysis.ipynb) 为止，衡量的都是模型对横截面**排序**的能力。此前没有衡量将排序转化为持仓之后会发生什么。
# 这是不同的问题，本 notebook 将开始回答第二个问题。
#
# 排序相关性说明排名靠前的基金往往跑赢排名靠后的基金。策略必须选出一定数量的基金，持有至下次再平衡，并支付买入和卖出成本。两个模型即使信息系数相同，
# 也可能产生截然不同的 Sharpe 比率，因为 IC 是整个横截面的平均值，而 Top-k 规则只持有排名前端的基金。因此，预测分数之间的相对位置与它们同实际结果的相关性
# 同样重要。
#
# **本 notebook 会对已登记的整个模型群体进行回测**，而非对某个选定模型回测。每个验证集预测都会与每种已声明的入场方案组合，并分别以自己的哈希登记。
# **它不进行选择。**选择依据是最佳验证集回测 Sharpe，待搜索结果全部生成后才会执行选择。
#
# **学习目标**
#
# - 说明为何在解读真实信号的回测结果之前，必须先用不包含信息的信号检查回测引擎。
# - 将搜索执行为对单一回测调用的编排，而非另建一条代码路径。
# - 阅读预测 IC 与回测 Sharpe 的关系，并说明二者相关性较弱时，对依据 IC 进行选择意味着什么。
# - 将 Deflated Sharpe Ratio 解读为搜索所付出的代价。
#
# **书中参考**：第 16 章第 16.4 至 16.8 节。
#
# **前置条件**：建模 notebook [`06_linear`](06_linear.ipynb) 至 [`12_causal_dml`](12_causal_dml.ipynb) 提供本 notebook 搜索的预测集；
# [`13_model_analysis`](13_model_analysis.ipynb) 展示交易前的预测表现。
#
# **写入内容**：每个预测集和入场方案组合会在 `stage='signal'` 下向 `backtest_runs` 写入一行，并写入由此计算的逐折和分组指标。
# [`15_portfolio_management`](15_portfolio_management.ipynb) 会将这里的领先配置带入资产配置阶段。

# %%
"""使用所有已声明入场方案，对已登记的 ETF 预测群体进行回测。"""

import time

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    print_stage_dsr_summary,
)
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
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
SPLIT = "validation"
# 0 表示从 setup.yaml 的 backtest.sweep.top_k_grid 中选择最小的可行 k。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False
# None 表示使用所有当前有效的预测集；整数值用于限制候选清单的长度。
TOP_N_PREDICTIONS = None
# 尽管下方不会读取这两个名称，此处仍保留绑定，以便测试框架强制使用预览层级并提供工作区——`tests/pm_helpers.py` 中的
# `_declares_tier_and_workspace` 会专门查找这一对变量。若没有它们，规范分支会在原地重新生成内容，而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-the-protocol-and-a-test-of-the-engine"></a>
#
# ## 1. 执行协议与引擎测试
#
# 首先打开研究，然后才能读取登记表。在预览层级下打开研究会激活工作区，并在整个进程范围内重设 `ML4T_OUTPUT_DIR`；之后每个
# `get_case_study_dir` 调用都会基于该目录解析。如果在此之前构造目录、explorer 或候选索引，它们会指向已发布登记表，而搜索会写入预览登记表，
# 两者就无法匹配：搜索找不到已登记结果，所有按另一根目录的哈希读取数据的调用都会返回空。先打开研究可确保整个 notebook 使用同一个根目录。
#
# 下方的执行条款汇总了完整的运行模型：策略使用哪个交易日历、多久再平衡一次、单边成本是多少，以及是否允许做空。这些设置都不在这里选择，而是在
# `config/setup.yaml` 中声明后读回，因此读者可以查看本 notebook 后续 Sharpe 比率的计算条件。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")
if not LABEL:
    LABEL = bt_config.primary_label

print(f"""=== Protocol term sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence_for(LABEL)}
  Initial cash:  {bt_config.initial_cash:,.0f}
  Share type:    {bt_config.share_type}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

# %% [markdown]
# <a id="a-signal-that-knows-nothing"></a>
#
# ### 不包含信息的信号
#
# 在交易任何真实预测之前，先用一个**随机**信号运行引擎。随机排序不包含关于未来收益的信息，因此正确接线的回测应当得到无法与零区分的 Sharpe 比率。
# 如果结果明显非零，就说明引擎从信号之外的因素中产生了利润——例如价格序列提前读了一根 bar、收益连接到了错误日期，或成本模型从未生效——下方所有结果都会受此影响。
#
# 这里的阈值有意设置得较宽松。对于该标签的决策频率，在这么长的验证窗口内再平衡次数很少，随机策略的 Sharpe 本身就有较大的抽样噪声，
# 因此严格阈值可能仅因偶然波动而失败。此检查旨在捕捉的是流程错误，其 Sharpe 会远超该噪声范围，而不只是略微偏离零。

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩减价格面板；在运行规格声明该缩减之前，它不会纳入 `backtest_hash`：对相同预测的缩减运行和完整运行会得到相同哈希，
# 因此第二次运行会直接读取第一次的结果，缩减并未生效（ml4t/agent-workspace#911）。在任何哈希生成前于此处声明，可为缩减运行赋予独立身份；
# `run_backtest` 会根据声明检查面板并将预测范围缩小到该面板，因此搜索实际排序的横截面与此声明一致，上方的 `n_assets` 也描述同一集合。完整运行不声明缩减，
# 其行为与之前逐字节相同。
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
if TOP_K == 0:
    _feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
    if not _feasible_top_k:
        raise ValueError(
            f"top_k_grid for {LABEL!r} in {CASE_STUDY_ID} has no value < "
            f"n_assets={n_assets}; declare a feasible k in setup.yaml"
        )
    TOP_K = _feasible_top_k[0]
print(f"Prices: {len(prices):,} rows, {n_assets} tradeable funds; plumbing-test TOP_K={TOP_K}")

# %%
PLUMBING_SHARPE_LIMIT = 1.5

strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    signal={
        "method": "score_weighted_top_k",
        "top_k": TOP_K,
        "long_short": bt_config.long_short,
    },
    label=LABEL,
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
except ValueError as error:
    if "zero variance" not in str(error).lower():
        raise
    # 缩减运行可能使基金数量过少，以至于 Top-k 轮动无法移动；这是缩减本身的性质，而非引擎问题。说明这一点不等于测试通过。
    print(f"Plumbing test could not run: {error}")
    random_sharpe = None

if random_sharpe is not None:
    print(f"Random-signal Sharpe: {random_sharpe:+.3f} (limit {PLUMBING_SHARPE_LIMIT})")
    if abs(random_sharpe) >= PLUMBING_SHARPE_LIMIT:
        raise RuntimeError(
            f"a random signal earned Sharpe {random_sharpe:+.3f}, outside the "
            f"{PLUMBING_SHARPE_LIMIT} limit; the engine is producing return from something "
            "other than the signal and every backtest below would inherit it"
        )

# %% [markdown]
# <a id="2-the-sweep"></a>
#
# ## 2. 搜索
#
# 每个已登记的验证集预测都会与每种已声明的入场方案组合。这些方案的差别仅在于规则持有多少只基金，这是本阶段唯一改变的组合构造选择；其余部分——交易日历、成本和再平衡规则——
# 都保持相同，因此两行之间 Sharpe 的差异应归因于预测或持仓集中度，而非执行模型。
#
# **搜索是编排流程，而非第二条代码路径。**每个组合都会调用同一个 `run_backtest`，因此此处登记的结果与读者直接调用它得到的计算相同。每个结果都根据预测身份
# 和序列化规格计算哈希；因此，登记表中已有的组合会跳过而不重复计算，中断的搜索也能从停止处继续。
#
# **该索引是什么，又不是什么。**`load_prediction_index` 会返回此标签和拆分下的每个已登记预测集。这就是预测目录，但目录不记录沿革：模型 notebook 重新拟合时，
# 会在同一模型群体名称下发布第二代，第一代的行仍留在原处——保持完整，模式版本未变，并且在此表中无法与替代它们的新行区分。两代都搜索不会报错，而是分别回测、
# 将退役身份与当前身份排名，并把获胜者带入后续每个阶段。
#
# `split_unpublished_members` 会查询模型群体沿革，而非目录；被排除的行会直接打印，而非只显示计数，以便读者了解哪些配置退出了搜索及其原因。
#
# 它检查的是成员归属，而非是否退役；两者的差别在于从未被任何模型群体列出的行。实验性拟合没人让其退役，因此按退役情况筛选时会放行，随后它可能超过已发布身份，
# 并进入下游每个阶段。该登记表的统计为：682 个验证集预测，134 个已被替代，498 个已发布——另有 50 个在排除逻辑看来仍有效，但没有列入任何模型群体。若登记表
# 未声明任何模型群体（例如测试夹具，或在该机制引入前创建的研究），则无法检查成员归属，此时会用排除拆分替代，而非将所有候选项都缩减为零。

# %%
pred_index = load_prediction_index(CASE_STUDY_ID, label=LABEL, split=SPLIT)
if pred_index.is_empty():
    raise RuntimeError(f"no predictions registered for {CASE_STUDY_ID}/{LABEL}/{SPLIT}")

candidates = split_unpublished_members(study, pred_index)
pred_index = candidates.live
if pred_index.is_empty():
    raise RuntimeError(
        f"no registered prediction set for {CASE_STUDY_ID}/{LABEL}/{SPLIT} is listed by a "
        "current population, so there is nothing published to sweep"
    )
print(f"Registered prediction sets: {candidates.live.height + candidates.retired.height:,}")
if candidates.retired.is_empty():
    print("Not published by any current population: none")
else:
    print(f"Not published by any current population: {candidates.retired.height:,}")
    print(
        candidates.retired.group_by("family", "config_name")
        .agg(n=pl.len(), ic_max=pl.col("ic_mean").max())
        .sort("n", descending=True)
    )

if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

# 下方所有读取都限定在此模型群体内。此前搜索登记的退役回测仍保留在登记表中，因此若读取时未指定群体，即使本次搜索跳过了这些行，读者仍会将其纳入报告。
LIVE_PREDICTIONS = pred_index["prediction_hash"].to_list()

entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
n_predictions, n_schemes = len(pred_index), len(entry_schemes)
total_backtests = n_predictions * n_schemes

ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
print(f"Prediction sets to sweep: {n_predictions}")
print(
    f"  IC range: {ic_min:+.4f} to {ic_max:+.4f}"
    if ic_min is not None
    else "  IC range: not yet computed"
)
print(f"Entry schemes ({n_schemes}):")
for scheme in entry_schemes:
    print(f"  {scheme['name']}: {scheme['method']} (top_k={scheme.get('top_k', '-')})")
print(f"Grid: {n_predictions} x {n_schemes} = {total_backtests} backtests")

# 没有入场方案的网格并非空搜索，而是无法执行的搜索；下方循环会立即结束并报告“计算 0 个、缓存返回 0 个、失败 0 个”，看起来与所有结果早已登记的重跑完全相同。
# 之后每个下游 notebook 都会因结果缺失而失败，错误位置与根本原因相隔数个阶段。
#
# `get_entry_schemes_for` 会丢弃大于或等于交易标的总数的集中度，因为持有 k 只基金中的全部 k 只，得到的是等权基准，而非排名策略。因此，如果缩减后的标的总数小于
# 最小的已声明 k，就会一次移除所有方案；在缩减运行中不参考 `backtest.sweep.top_k_grid` 设置标的数量上限，就会发生这种情况。
#
# 上方的可行性检查只会在 `TOP_K` 保持为 0 时触发，因此如果运行时为管道测试指定了集中度，就会跳过该检查，直到此处才发现没有可搜索的方案。此处的检查针对搜索本身，
# 无论如何都会执行。
if not entry_schemes:
    raise RuntimeError(
        f"no entry scheme is feasible for {CASE_STUDY_ID}/{LABEL}: every concentration declared "
        f"in backtest.sweep.top_k_grid is at or above the {n_assets} funds this run trades, so "
        "each of them would hold the whole universe rather than a ranked selection. Raise the "
        "symbol cap above the smallest declared concentration, or declare a smaller one."
    )

# %% [markdown]
# 回测若引发异常，会记录异常原因，而非只记录失败数量。否则，所有行都失败的搜索只会报告一个数值，却没有失败原因，这与只有一行失败的搜索无法区分。
#
# 汇总会分别统计**实际计算**的结果和**从登记表返回**的结果。重跑时会发现所有组合都已登记，并立即从缓存返回；若将其报告为已完成的搜索，会产生一个看似正确、
# 实则错误的数字，而且 notebook 每重跑一次，错误就会扩大。因此，循环开始前会对已登记哈希做快照，并根据该快照对每个结果分类，而非根据调用是否很快来判断。

# %%
results = []
failures = []
skipped = 0
served = 0
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
existing_hashes = set(registered_before)
print(f"Signal-stage backtests already registered: {len(registered_before):,}")

started = time.time()
completed = 0
for i, pred_row in enumerate(pred_index.iter_rows(named=True)):
    pred_hash = pred_row["prediction_hash"]

    pending = []
    for j, scheme in enumerate(entry_schemes):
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
            signal=signal,
            label=LABEL,
        )
        already = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        if already in existing_hashes and not FORCE_REBACKTEST:
            skipped += 1
            continue
        # 网格位置随待处理任务一起保存，而非之后从循环变量读取：内层循环会先完整执行并生成此清单，因此它最后的值会被错误地报告为该批次所有方案的位置。
        pending.append((i * n_schemes + j + 1, scheme, spec))

    if not pending:
        continue

    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))
    for position, scheme, spec in pending:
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
        except Exception as error:
            failures.append(
                {
                    "prediction_hash": pred_hash,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue

        results.append(
            {
                "prediction_hash": pred_hash,
                "source": pred_row["source"],
                "ic_mean": pred_row["ic_mean"],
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
            }
        )
        if result.backtest_hash in registered_before:
            served += 1
        if result.backtest_hash:
            existing_hashes.add(result.backtest_hash)
        completed += 1
        if completed % 50 == 0:
            elapsed = time.time() - started
            print(
                f"  [{position}/{total_backtests}] {elapsed:.0f}s "
                f"({completed / elapsed:.1f} bt/s) | failed: {len(failures)}"
            )

elapsed = time.time() - started
print(
    f"\nSweep complete in {elapsed:.0f}s: "
    f"{reuse_disclosure(len(results) - served, served + skipped, len(failures))}"
)

# %%
if failures:
    failure_frame = pl.DataFrame(failures)
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
    print(failure_frame.head(10))
else:
    print("every backtest in the grid either ran or was already registered")

# %% [markdown]
# <a id="3-reading-the-sweep"></a>
#
# ## 3. 阅读搜索结果
#
# 从这里开始，本 notebook **只读**：通过 `BacktestExplorer` 查询登记表，而非读取刚刚生成的列表。下方内容不依赖本次会话是否运行了搜索，因此，无论读者打开的是
# 已填充登记表，还是刚刚填充了登记表，看到的表格都相同；中断后恢复运行也会报告整个模型群体，而非仅报告本次恰好计算的部分。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="the-leading-configurations"></a>
#
# ### 领先配置
#
# 根据验证窗口上的 Sharpe 排序，并扣除执行条款中声明的成本。`source` 列表示该行交易的是哪个模型系列和配置的预测，`signal_method` 表示入场方案；因此，如果同一
# 模型系列在不同方案下出现多次，就能看出集中度选择对结果的影响。

# %% [markdown]
# 第二张表按模型系列对整个阶段分组。它回答的是依据预测质量得出的排序，是否延续到了依据交易表现得出的排序。需要关注的不只是均值，还有分散程度：如果同一模型系列中
# 各配置结果差异很大，那么领先 Sharpe 可能更多取决于具体选了哪个配置，而非其所属的模型系列。

# %% tags=["results"]
top = explorer.best(stage="signal", top_n=10, prediction_hashes=LIVE_PREDICTIONS)
print("Leading signal-stage backtests:")
print(top.select("source", "signal_method", "sharpe", "cagr", "max_drawdown"))
print("\nBy model family:")
print(explorer.compare_families(stage="signal", prediction_hashes=LIVE_PREDICTIONS))

# %% [markdown]
# <a id="does-a-better-ranking-make-a-better-strategy"></a>
#
# ### 排名更好是否意味着策略更好？
#
# 左面板显示搜索中所有 Sharpe 的分布，并以零为参照线。右面板将每个回测 Sharpe 与其交易的预测集 IC 放在一起比较。如果二者紧密正相关，说明 IC 足以作为选择标准；
# 若关系分散，则说明 IC 不足以选择，且两个 IC 相同的配置可能有截然不同的交易表现。

# %%
all_signal = explorer.best(stage="signal", top_n=100000, prediction_hashes=LIVE_PREDICTIONS)
if all_signal.is_empty():
    raise RuntimeError("no signal-stage backtests are registered, so there is nothing to read")

sharpes = all_signal["sharpe"].drop_nulls()
paired = all_signal.select("ic_mean", "sharpe").drop_nulls()

fig = go.Figure(
    go.Histogram(x=sharpes.to_list(), nbinsx=30, marker_color=COLORS["blue"], showlegend=False)
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_xaxes(title_text="Sharpe ratio over the validation window, net of costs")
fig.update_yaxes(title_text="Backtests")
fig.update_layout(
    title="Where the sweep's Sharpe ratios fall",
    height=380,
    width=800,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig,
    "Histogram of the net Sharpe ratio of every signal-stage backtest in the sweep, with a dashed "
    f"line at zero. Counted from the frame: {sharpes.len()} backtests, Sharpe from "
    f"{sharpes.min():+.2f} to {sharpes.max():+.2f}, median {sharpes.median():+.2f}, "
    f"{(sharpes > 0).sum()} above zero.",
)

# %%
rank_corr = (
    paired.select(pl.corr("ic_mean", "sharpe", method="spearman")).item()
    if paired.height > 2
    else None
)
fig = go.Figure(
    go.Scatter(
        x=paired["ic_mean"].to_list(),
        y=paired["sharpe"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["blue"], size=6, opacity=0.4),
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_xaxes(title_text="Validation information coefficient of the prediction set")
fig.update_yaxes(title_text="Sharpe ratio of the backtest that traded it")
fig.update_layout(
    title="A better ranking does not settle how the strategy trades",
    height=440,
    width=800,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig,
    "Scatter of each signal-stage backtest's net Sharpe ratio against the information coefficient "
    "of the prediction set it traded, with dashed lines at zero on both axes. Counted from the "
    f"frame: {paired.height} backtests, IC from {paired['ic_mean'].min():+.3f} to "
    f"{paired['ic_mean'].max():+.3f}, Sharpe from {paired['sharpe'].min():+.2f} to "
    f"{paired['sharpe'].max():+.2f}, rank correlation between the two "
    + ("not computed" if rank_corr is None else f"{rank_corr:+.2f}")
    + ".",
)

# %% tags=["results"]
print(f"backtests with both an IC and a Sharpe: {paired.height}")
print(
    "rank correlation between prediction IC and backtest Sharpe: "
    + ("not computed" if rank_corr is None else f"{rank_corr:+.3f}")
)

# %% [markdown]
# **Top-k 规则只会持有排名前端的基金。**信息系数对整个横截面取平均，因此模型正确排列中间部分和正确排列顶部部分会得到同样评价——但只有后者会进入投资组合。两个预测集即使
# IC 相同，其排名前几位基金与其他基金的差距、头部基金更替频率也可能不同，因此再平衡后保留下来的排名优势及换手成本也会不同。这就是上方散点图中结果分散的原因，
# 也是为何模型选择依据回测 Sharpe，而非 IC。

# %% [markdown]
# <a id="the-price-of-having-searched"></a>
#
# ### 搜索的代价
#
# 即使所有配置都没有技能，这种规模的搜索也会产生一个领先 Sharpe，原因与多个抽样中的最大值高于其均值相同。Deflated Sharpe Ratio（DSR）会进一步提出问题：
# 已尝试这么多变体，并且这些收益并非正态分布，那么领先者的 Sharpe 真正高于基准的概率是多少？
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}
# {\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right]$$
#
# $SR^*$ 是 $K$ 个相互独立、无技能变体中的领先者预期能够达到的 Sharpe，
# 因此它会随搜索规模增大而上升。低频调仓产生的收益观测少于日频策略，因此 $T$ 较小、修正项也相应更大：与更高频的策略相比，该投资范围需要为搜索付出更多代价。

# %% tags=["results"]
print_stage_dsr_summary(explorer, top_n=20, head=10, prediction_hashes=LIVE_PREDICTIONS)

# %% [markdown]
# <a id="where-the-leading-prediction-goes-next"></a>
#
# ### 领先预测下一步会进入哪里
#
# 后续阶段会依次加入组合构建、成本和风险覆盖层，并针对同一个预测分别登记回测结果。跟踪一个预测经过这些阶段的表现，是案例研究其余部分衡量价值从何处增加、又在何处
# 消耗的方式。此时只有信号阶段；[`15_portfolio_management`](
# 15_portfolio_management.ipynb)、[`17_costs`](17_costs.ipynb) 和 [`16_risk_management`](16_risk_management.ipynb) 运行后，下方的表格会逐步填充。

# %%
best_prediction = top["prediction_hash"][0]
progression = explorer.progression(best_prediction)
print(f"Sharpe progression for {top['source'][0]}:")
progression.select("stage", "sharpe", "cagr", "max_drawdown") if not progression.is_empty() else (
    print("no stages registered for this prediction yet")
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 观察要点
#
# **先检查了引擎，之后才信任它。**随机信号得到接近零的 Sharpe 并不是关于 ETF 投资范围的结果；这是后续所有结果反映 ETF 投资范围，而非错误连接的前提。
# 每次执行本 notebook 都会进行这项检查，而非只检查一次，因为它要防范的是之后发生的变更。
#
# **这里没有做任何选择。**每个已登记预测集都进行了回测，包括验证 IC 无法让人期待其表现的预测集；这些结果均连同哈希保存在登记表中。这样，后续阶段的选择就是
# 在已知模型群体上依据明确规则作出的决定，而非从恰好运行过的模型中挑选。
#
# **Deflated Sharpe 不是对领先者应用的筛选器，而是对搜索过程的描述。**变体数量变化时，它也会改变，因此回答的是“在这么多变体中找到这个领先者是否值得”，而非
# “这个策略是否可靠”。读者在更小的网格上运行同一策略会得到不同的 Deflated Sharpe，两者都正确。
#
# **已知局限。**成本使用声明的单边佣金和滑点，而非经测量的市场冲击模型，因此持有较少基金的方案与持有较多基金的方案，尽管仓位更大，单笔交易仍按相同费率收费。价格
# 使用本案例研究已物化的数据，不包含借券成本，也没有容量限制。此外，本 notebook 中的每个 Sharpe 都来自验证折；案例研究进行到这里时，这些验证折已被反复查看，
# 而本 notebook 不会查看留出集。

# %% [markdown]
# **下一步**：[`15_portfolio_management`](15_portfolio_management.ipynb) 会将领先配置带入资产配置阶段，并分析该 Sharpe 有多少来自预测本身，多少来自交易时采用的等权配置。

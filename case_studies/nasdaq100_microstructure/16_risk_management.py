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
# <a id="nasdaq-100-microstructure-risk-controls"></a>
#
# # NASDAQ-100 微观结构：风险控制
#
# **第 19 章——风险管理**
#
# 本笔记本通过 ml4t-backtest 引擎测试排名靠前的配置阶段组合中的**头寸级风险控制**。网格搜索三类规则：
# 止损、追踪止损（包括基于 MAE 校准的变体）和定时退出。每条规则只退出单个头寸，不会停止其余组合的交易，因此一只股票退出后，策略仍继续交易。
#
# **此处同时运行两种时钟，下方所有阈值都以较快的时钟为单位。** 策略每十五分钟作出一次*决策*——
# `decision.cadence_by_label` 在 `config/setup.yaml` 中设置，也就是 `fwd_ret_15m` 衡量的期限。
# 引擎每分钟*监控*一次：`config/backtest/base.yaml` 声明 `calendar.data_frequency: 1m`，
# 经纪商每处理一根价格 bar 就递增一次头寸的 `bars_held`。风险规则按监控时钟评估，而非决策时钟；
# 这正是这些控制可以表达信号本身没有表达的信息的原因。若止损只能在下次调仓时触发，它就会恰好在策略本来要重新评估该头寸时才触发。
#
# 组合级熔断器（最大回撤熔断、每日亏损限额）在第 19 章 §19.8 中作为治理工具处理，不会在此作为可选超参数进行搜索。
# 它们永久停止交易的语义会导致排名中出现 Sharpe 标准差为零的异常结果——参见引擎库中的
# `MaxDrawdownLimit` / `DailyLossLimit` 类（仍可用于治理），以及 §19.8 示例笔记本。
#
# 第 1—2 节生成风险覆盖回测并写入注册表。第 3 节通过 `BacktestExplorer` 查询注册表进行分析。
#
# **学习目标：**
# 1. 在引擎回测环境中应用头寸级控制（止损、追踪止损、定时退出）
# 2. 衡量每种风险覆盖规则如何改变权益曲线和回撤特征
# 3. 找出能够改善风险调整后收益、又不会过度缩短市场持仓时间的阈值
#
# **书籍对应内容：**第 19 章第 19.3—19.6 节
#
# **前置要求：**第 17 章配置器网格搜索已完成，结果存放在 `registry.db`。

# %%
"""NASDAQ-100 微观结构：风险控制。"""

import json
import time

import polars as pl

from case_studies.research import open_study
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
# 0 表示使用全部控制项；正数则分别限制头寸级和组合级控制项的数量。
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None
# 虽然下方代码不会读取这两个名称，仍须在此绑定：测试框架会据此强制使用预览层级并提供工作区——
# `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会检查这一对参数。
# 若未声明，规范分支会在原位置重新生成产物，而 CI 检出目录没有生成产物所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前先打开 study。打开操作会激活一个根目录，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；
# 此后所有 `get_case_study_dir`、预测读取和注册表写入都根据该变量解析。若在此行之前绑定 `CASE_DIR`，
# 它会指向已发布的注册表，而本笔记本会写入工作区，二者互不相通：网格搜索找不到任何已注册结果，
# 所有使用另一根目录下哈希的读取也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label

from case_studies.utils.backtest_loaders import VECTORIZED_CASE_STUDIES

IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
MODE_LABEL = "vectorized" if IS_VECTORIZED else "engine"
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}, mode: {MODE_LABEL}")
if excluded_families(CASE_STUDY_ID):
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-the-allocation-stage-combinations"></a>
#
# ## 1. 加载配置阶段组合
#
# 下方风险覆盖规则应用于配置阶段得分最高的回测。这些回测作为固定基线，因此各行之间唯一变化的是风险覆盖规则。
#
# 这里明确说明基线，而非默认读者知道：此阶段唯一的结果生产者是 `15_portfolio_management`，
# 它注册的每行都在全股票池上使用 `equal_weight_top_k`，并在每个决策时点调仓。
# 它并非槽位机制——该笔记本有意移除了槽位，使配置器比较基于朴素的逐 bar 基线。
# 因此，此处是在案例研究中换手率最高的配置上测量风险规则；提前退出会在这种配置下造成最大的成本，也提供最大的保护。
#
# 本笔记本要说明的是头寸级风险覆盖的运行机制——止损、追踪止损和定时退出分别如何改变结果分布。
# 本笔记本不选择配置，底层结果的高低也不是讨论重点：比较的是同一基线上的两种覆盖规则，而不是与流水线其他环节比较。

# %%
top_combos = resolve_best_backtest_runs(
    CASE_STUDY_ID, LABEL, split="validation", stage="allocation", top_n=TOP_N_COMBOS
)

if top_combos.is_empty():
    msg = "No allocation-stage results found. Run the portfolio management notebook first."
    raise RuntimeError(msg)

for row in top_combos.iter_rows(named=True):
    spec = json.loads(row["spec_json"])
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
    print(f"  Sharpe={row['sharpe']:.3f}  alloc={alloc}  bt_hash={row['backtest_hash'][:8]}")

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)

# `MAX_SYMBOLS` 会缩小价格面板，但该缩减没有传入 `backtest_hash`，因此同一预测上的缩减运行与完整运行哈希相同，第二次运行会复用第一次运行的结果
# （ml4t/agent-workspace#911）。`14_backtest` 和 `15_portfolio_management` 会将交易股票池写入所构建的规格，
# 从而为缩减运行建立独立身份；本笔记本则通过 `ensure_backtest_spec` 继续使用每个保留配置的规格，而该函数没有接收股票池参数的接口，
# 因此无法在此为缩减运行构造独立身份。
# 规范层级拒绝缩减运行，以免缩窄后的结果进入书中指标所用的注册表，也避免两者在同一注册表中相互排名：
# 本笔记本使用 `register=True` 注册结果，而 `resolve_best_backtest_runs` 会按某一阶段的所有回测取 Sharpe 最高值；
# 在 12 只股票上取得的 Sharpe 会排在全股票池结果之前。
# CI 会通过上方参数单元配置预览层级和工作区，因此缩减任务不会受影响。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )

# %% [markdown]
# <a id="mae-calibrated-trailing-stops"></a>
#
# ### 基于 MAE 校准的追踪止损
#
# `setup.yaml` 声明的阈值是取整值，在任何测量之前就已选定。应由价格路径本身的性质来确定阈值：
# **最大不利偏移（MAE）**是持有期限内达到的最大回撤。止损若设在该分布主体之内，可能会平掉本来能够恢复的头寸；若放在尾部之外，则完全不会触发。
#
# `calibrate_trailing_stops` 会将 MAE 的百分位数——10、20、40-bar 期限上的第 10 和第 25 百分位——转换成
# `trailing_mae_p10_h20` 等阈值；下方单元会将这些阈值**添加**到已声明网格中，而不是替换它。
# 随后两组阈值都会参与搜索，从而能够在同一基线上比较取整值和校准值，而不是直接断言其中一组更好。
#
# 最大有利偏移是对应的镜像量——同一持有期限内的最大未实现收益。了解它有价值，因为止盈规则可据此校准。
# 但它不用于本笔记本：校准只读取不利方向。
#
# 对向量化路径，以及加载框架中没有 `close` 列的情况，会跳过此项校准，因为偏移量描述的是头寸从入场到退出的价格路径，而这两种情况都无法读取该路径。

# %%
_position_grid = get_position_risk_controls(CASE_STUDY_ID)
if not IS_VECTORIZED and "close" in prices.columns:
    calibrated = calibrate_trailing_stops(prices)
    if calibrated:
        existing_thresholds = {rc.get("threshold", 0) for rc in _position_grid}
        new_calibrated = [c for c in calibrated if c["threshold"] not in existing_thresholds]
        position_controls = _position_grid + new_calibrated
        print(f"MAE/MFE calibration added {len(new_calibrated)} thresholds")
    else:
        position_controls = _position_grid
        print("MAE/MFE calibration returned no results; using standard grid")
else:
    position_controls = _position_grid
    print("Skipping MAE/MFE calibration (no close column in prices)")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    print(f"Risk variants limited to {MAX_RISK_VARIANTS} each")

# %% [markdown]
# <a id="2-risk-overlay-sweep"></a>
#
# ## 2. 风险覆盖网格搜索
#
# 对每个排名靠前的组合，先运行一项基线（不应用风险规则），再针对每种头寸级风险控制变体运行一次回测：
#
# 本案例为多空组合——`get_backtest_config("nasdaq100_microstructure").long_short` 为 `True`——因此下方每条规则都有多空两侧，引擎会同时处理二者。
#
# - **止损**——在亏损方向上，将一个固定百分比的阈值放在头寸基准价格之外；当 bar 的价格范围触及阈值时退出：
#   多头的阈值低于基准价，由 bar 最低价触发；空头的阈值高于基准价，由 bar 最高价触发。
#   默认基准价是成交价；若 `stop_level_basis` 指定，则采用信号价格。触发按 bar 内价格范围判断，而非只看收盘价，
#   因此 bar 即使先刺穿阈值后又恢复，仍会退出。它衡量的是相对于基准价的绝对亏损，不考虑头寸此前的表现：
#   多头即使先上涨 4% 后又全部回吐，只要没有低于基准价，止损就不会触发。
# - **追踪止损**——当价格从*入场以来*达到的最佳水平回撤超过阈值时退出：多头参考最高价，空头参考最低价。
#   它与止损使用同一工具，但参考点会移动，因此会将未实现收益转化为底线，也能捕捉前述上涨 4% 后的回吐。
#   默认水位是上一根 bar，这由 `TrailStopTiming` 决定。声明网格的范围是 1%—20%，宽于止损网格的 3%—15%；
#   因为它衡量的是从高水位回撤，而非相对于入场价的亏损，二者尺度不同。
# - **定时退出**——经过固定数量的监控 bar 后平仓；在本案例的一分钟数据流中，这些 bar 就是分钟。
#   声明网格为 10、20、40 分钟，并有意覆盖决策频率。
#   定时退出是持有时长的上限，不会延长持有：策略仍继续调仓，被移出目标名单的标的无论是否达到上限都会平仓。
#   因此，三种规则中只有 `time_exit_10` 会约束所有应用它的头寸——它会在该头寸所对应的十五分钟收益尚未结算前五分钟就退出。
#   另外两种规则只会约束那些信号本来会继续持有过一个或多个决策时点的头寸。
#
# 每条规则一次只退出一个头寸；策略会继续持有其他所有头寸，并在下次调仓时买入新标的。
# 每次触发退出都相当于信号没有要求的一笔往返交易，因此无论它是否避免了真实损失，都要支付价差和冲击成本。
# 网格中每一行都在做这项权衡，这就是为什么降低回撤的规则仍可能损害 Sharpe。

# %% [markdown]
# <a id="run-a-single-risk-overlay-backtest"></a>
#
# ### 运行单次风险覆盖回测
#
# 辅助函数将头寸级风险规则（止损、追踪止损或定时退出）应用于基线规格，并运行回测。


# %%
def run_risk_backtest(rc, base_spec, pred_hash, predictions, combo_weights, level="position"):
    """运行一次风险覆盖回测；成功时返回 True。"""
    spec_risk = clone_backtest_spec(base_spec)
    spec_risk["chapter"] = "ch19"

    if level == "position":
        rule_key = "bars" if rc["type"] == "time_exit" else "threshold"
        spec_risk["strategy"]["risk"] = {
            "name": rc["name"],
            "position_rules": [{"type": rc["type"], rule_key: rc[rule_key]}],
        }
    else:
        spec_risk["strategy"]["risk"] = {
            "name": rc["name"],
            "portfolio_limits": [{"type": rc["type"], "threshold": rc["threshold"]}],
        }

    try:
        result = run_backtest(
            CASE_STUDY_ID,
            pred_hash,
            spec_risk,
            prices=prices,
            predictions=predictions,
            label=LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
            precomputed_weights=combo_weights,
        )
        print(
            f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
            f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
        )
        return True
    except Exception as e:
        print(f"    {rc['name']}: FAILED — {e}")
        return False


# %%
n_done = 0

for combo_idx, combo_row in enumerate(top_combos.iter_rows(named=True)):
    pred_hash = combo_row["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo_row["spec_json"]),
        prices=prices,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
    )
    alloc_method = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
    predictions = read_predictions(CASE_STUDY_ID, pred_hash)

    t0 = time.time()
    combo_weights = precompute_weights(
        predictions, base_spec, prices, label=LABEL, case_study=CASE_STUDY_ID
    )
    print(
        f"  Combo {combo_idx + 1}/{len(top_combos)}: {alloc_method} — "
        f"weights precomputed in {time.time() - t0:.0f}s"
    )

    if not IS_VECTORIZED:
        for rc in position_controls:
            n_done += run_risk_backtest(
                rc, base_spec, pred_hash, predictions, combo_weights, "position"
            )

    for rc in portfolio_controls:
        n_done += run_risk_backtest(
            rc, base_spec, pred_hash, predictions, combo_weights, "portfolio"
        )

print(f"\nRisk sweep complete: {n_done} backtests")

# %% [markdown]
# <a id="3-risk-impact-analysis"></a>
#
# ## 3. 风险影响分析
#
# 本节**只读**——查询注册表中的风险覆盖结果，并衡量相对于配置阶段基线的影响。
#
# 关键指标是 `sharpe_delta`：在预测和配置器相同的条件下，风险覆盖运行的 Sharpe 相对于对应无覆盖配置基线的变化。
# 因此它表示变化量而非排名——每种组合都带有自己的配置方法和信号；若将某个覆盖运行与另一组合的基线比较，就会把两种策略的差异错误归因于风险规则。
#
# 两列指标的变化方向相反，因此都要报告。`max_drawdown` 是覆盖规则要改善的指标；若规则没有降低它，就没有发挥作用。
# `sharpe` 则体现其代价：退出规则增加的往返交易，以及退出后至下一决策时点之间空仓所损失的机会。
# 对日内策略，第二项尤其明显：在一分钟监控时钟下，紧阈值可能会被普通的十五分钟波动触发；
# 每次触发只带来少量回撤改善，却要付出一次完整往返交易的成本。
#
# 可迁移到其他策略的是阈值之间的变化趋势——权衡是否单调改善、是否在某个阈值处转向，或是否始终没有改善。
# 单独某一行的数值水平不能迁移。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %%
risk_df = explorer.risk_impact()

if not risk_df.is_empty():
    # 按风险规则类型选出最佳项
    for risk_type in risk_df["risk_type"].unique().sort().to_list():
        subset = risk_df.filter(pl.col("risk_type") == risk_type).sort("sharpe", descending=True)
        best = subset.head(1)
        print(f"  Best {risk_type}: {best['risk_name'][0]} → Sharpe={best['sharpe'][0]:.3f}")

    print(f"\nAll risk overlays ({len(risk_df)}):")
    print(
        risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta")
        .sort("sharpe", descending=True)
        .head(15)
    )
else:
    print("No risk overlay data in registry")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 每项头寸级风险覆盖都会依据与信号不同的条件退出头寸：止损依据亏损阈值，追踪止损依据价格从最高点回落，定时退出依据固定持有期限。
# 每项规则都会通过增加交易来收紧亏损分布，因为每次触发退出都是信号本身并未要求的一次往返交易。
#
# 因此，阈值决定了设计的全部取舍。阈值越紧，触发越频繁，也就越常为保护付出成本；在较短调仓间隔下，
# 它可能被普通波动触发，而非本来要防范的亏损。阈值较宽时，触发少、成本低，保护也少。
# 可迁移到其他策略的是阈值之间的变化趋势，单独某一行的数值水平则不能。
#
# 组合级熔断器——最大回撤限额和每日亏损限额——有意不纳入此处搜索。一旦触发，它们会永久停止交易；
# 因此每个触发熔断的配置都会产生截断收益序列，其汇总统计量无法与运行至结束的配置相比较。
# 这些规则仍可通过引擎的 `MaxDrawdownLimit` 和 `DailyLossLimit` 类作为治理工具使用，而非作为优化参数。
#
# **下一步**：第 20 章的综合分析会汇总所有案例研究中第 16—19 章的结果。

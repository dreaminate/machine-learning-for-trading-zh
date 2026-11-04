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
# <a id="us-firm-characteristics-risk-overlay-applicability"></a>
#
# # 美国公司特征：风险叠加规则的适用性
#
# **第 19 章——风险管理**
#
# 风险叠加规则会根据持仓期间发生的情况平仓：例如价格从买入价下跌到设定幅度时触发止损、价格从持仓期间最高点回落到设定幅度时触发移动止损，或持有固定数量的 K 线后退出。所有这些规则都需要知道价格在开仓与原计划平仓时点*之间*的变化。
#
# 本案例使用向量化前瞻收益路径进行回测。该路径每次调仓保存一个权重向量，再乘以整个月的实际前瞻收益；它看不到月内价格。因此，止损所需的信息不只是未被使用，而是在回测所用的数据结构中根本不存在。在该路径上模拟止损，就等于凭空编造月内价格轨迹，再报告虚构轨迹产生的结果。
#
# **这种缺失源于数据发布内容，而非回测引擎**；因此它是永久边界，无法通过投入资金消除。请一并阅读 `config/setup.yaml` 中的两项声明。`universe.identifiers` 设为 `anonymous_split_scoped_firm_axis`，旁注说明股票标识仅在每个发布的张量块内部保持一致，不同块之间没有公开映射。观测本身是月度特征向量。因此，既没有可用于查询日频价格的股票代码，也没有可贯穿各块的连续公司身份；这些公司的月内价格序列无法购买、连接或重建。将本案例切换为引擎路径，只会在背后增加更多机制，却仍得到同一张空表。
#
# 本书中的其他案例在这一点上不同，并非工程质量有别。若证券有公开标识并附带日频或日内价格历史，就可以使用引擎路径。本数据发布有意不提供这些信息，因为匿名化正是这些特征能够发布的前提。
#
# 因此，本笔记本确立的是一条边界，而非一项结果。它选出本应应用风险叠加规则的父级运行，说明配置声明了哪些控制项，但不会登记任何风险叠加回测。第 3 节的注册表查询会确认这一点：空结果是预期结论，而非输入缺失。
#
# **学习目标：**
# 1. 在基准和资产配置阶段中选出父级运行。
# 2. 在配置规则前判断回测路径能否表示该规则。
# 3. 区分治理控制项与依据 Sharpe 参与验证比较的变体。
#
# **教材对应：**第 19 章第 19.3–19.6 节及第 19.8 节
#
# **前置条件：**第 17 章的资产配置扫描（`12_portfolio_management`）已完成，相关运行已写入 `registry.db`。

# %%
"""美国公司特征：风险管理：引擎层风险规则。"""

import json
import time
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir

# %% [markdown]
# `MAX_SYMBOLS` 只会缩小价格面板，不影响其他内容。向量化路径的股票池和损益都来自预测数据框，价格面板仅用于调仓日历，因此降低该值不会缩小此处的回测。此参数保留在单元格中，是因为其他引擎路径案例使用同一参数缩小股票池，而且测试框架会在所有案例中统一绑定该参数。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
# 设为零表示使用全部控制项；正数则分别限制仓位级和组合级控制项的数量。
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None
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
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label

IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
MODE_LABEL = "vectorized" if IS_VECTORIZED else "engine"
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}, mode: {MODE_LABEL}")

# %% [markdown]
# <a id="1-the-parent-run"></a>
#
# ## 1. 父级运行
#
# 风险叠加规则需要应用到某个既有策略，因此第一步是明确其父级运行。候选来自两个阶段：`11_backtest` 中的等权基准和 `12_portfolio_management` 中的配置器变体。比较二者的验证集 Sharpe 并选择较高者，而非总是选择配置器结果，可以确保当投资组合构建未改善其等权父级时，研究漏斗仍如实反映这一点。
#
# 该选择仅使用验证月份，下方所有数值也都来自验证期。留出期留给策略分析笔记本。


# %%
def _resolve_pre_risk_runs(case_study: str, label: str, *, split: str, top_n: int) -> pl.DataFrame:
    candidates = [
        resolve_best_backtest_runs(
            case_study,
            label,
            split=split,
            stage=stage,
            top_n=top_n,
        )
        for stage in ("signal", "allocation")
    ]
    candidates = [frame for frame in candidates if not frame.is_empty()]
    if not candidates:
        return pl.DataFrame()
    return (
        pl.concat(candidates)
        .sort("sharpe", descending=True)
        .unique("backtest_hash", maintain_order=True)
        .head(top_n)
    )


# %% tags=["results"]
top_combos = _resolve_pre_risk_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    top_n=TOP_N_COMBOS,
)

if top_combos.is_empty():
    msg = "No baseline or allocation results found. Run the upstream notebooks first."
    raise RuntimeError(msg)

for row in top_combos.iter_rows(named=True):
    spec = json.loads(row["spec_json"])
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
    # 账户破产后没有 Sharpe。净值达到零点时，引擎会将所有比率指标写为 NULL；本案例已登记的资产配置运行中有 29 次处于这种状态，而且全部发生在 `top_k=5` 时，此时多空映射持有 10 只股票。在声明的 `top_n` 范围内，父级总是排名最佳的运行，按定义不会是这些运行之一；因此，扩大候选池之前，下方格式字符串从未遇到 None。
    sharpe = row["sharpe"]
    shown = f"{sharpe:.3f}" if sharpe is not None else "ruined"
    print(f"  Sharpe={shown}  alloc={alloc}  bt_hash={row['backtest_hash'][:8]}")

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# %% [markdown]
# <a id="maemfe-calibrated-trailing-stops"></a>
#
# ### 基于 MAE/MFE 校准的移动止损
#
# 最大不利变动（MAE）是持仓平仓前，价格朝不利于开仓方向移动的最大幅度；最大有利变动（MFE）是价格朝有利方向移动的最大幅度。二者都取决于持仓期间价格路径。依据它们校准止损，就是要设定一个阈值，使止损能够避开亏损交易，却不提前截断盈利交易：如果止损幅度小于典型盈利交易的不利波动，交易可能会在即将奏效时被平仓。
#
# 因此，这种校准需要止损规则本身所需的同一项数据：开仓到平仓之间的价格。在向量化月度结果路径中，持仓只有入场权重和月度实际收益，完全没有价格变动幅度——不是未测量，而是未定义。因此会跳过此项校准，也不会执行配置中声明的仓位控制目录。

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
    reason = (
        "the backtest path is vectorized"
        if IS_VECTORIZED
        else "the price panel carries no close column"
    )
    print(f"Skipping MAE/MFE calibration: {reason}")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
# 组合限额叠加规则已于 2026-05-17 清除；本案例只扫描仓位级叠加规则。若未来在 `setup.yaml` 中重新加入组合级叠加规则，就应明确报错，以免它静默地针对主干重新登记叠加回测。
assert not portfolio_controls, (
    f"Unexpected portfolio risk controls for {CASE_STUDY_ID}: {portfolio_controls}. "
    "Portfolio-limit overlays were removed; only position-level overlays are swept."
)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    print(f"Risk variants limited to {MAX_RISK_VARIANTS} each")

# %% [markdown]
# <a id="2-risk-overlay-sweep"></a>
#
# ## 2. 风险叠加规则扫描
#
# 对使用引擎路径的案例，此循环会为每个仓位级控制项登记一次回测。此处因回测路径无法表示这些规则而跳过仓位级循环；配置中又没有组合级控制项，因此循环体没有可登记的内容。下方计数为零是由设计决定，而非运行失败；两种结果不同，计数器会将其区分。
#
# 两个列表为空的原因不同，且只有其中一个与回测路径有关。仓位级控制项询问单个仓位在持有期间发生了什么，因此受缺少月内价格的限制。组合级控制项询问调仓时组合的状态：总敞口、单只股票的最大权重、必须持有的股票数量。这些都能从该路径保存的权重向量中获知，因此向量化路径并不妨碍实现它们。
#
# 它们缺席是因为 `config/setup.yaml` 没有声明这些控制项，这是有意决定，并非疏漏。总敞口限制或单只股票上限是交易台无论回测结果如何都要遵守的约束，因此应从外部设定，而非从数据中寻找。若将其与配置器一同扫描，就会让它们参与验证集 Sharpe 排名；而该排名无法回答设置限制本来要解决的问题：交易台愿意承担多大的损失。验证月份中分数最高的上限会成为推荐值，最终投资授权就会由估计值决定，而非由承担风险的人决定。
#
# 无论结果向哪个方向变化，都无法预先判断；需要明确的是，这个论点并不依赖某个特定结果。成本尚未计入时，将所有权重乘以同一个常数不会改变 Sharpe。单只股票上限并非简单缩放：`_cap_weights`（定义于 `case_studies/utils/allocation.py`）会截断任何超过 `max_weight` 的权重，并将超出部分平均分配给仍低于上限的股票，反复执行直到没有超限。**没有股票会被剔除**——限额前后的持仓集合相同——因此生效的上限改变的是同一组股票间的相对敞口。这会改变实际 Sharpe，而且方向无法预判：上限会从配置器权重最高的股票中抽走敞口并分配给其他股票；若最高权重股票表现较差，这会有帮助，若它们贡献了收益，则会有害。这里质疑的是这个问题的提法，而非它可能得出的答案。
#
# 本案例确实通过策略中声明并纳入扫描的 `top_k` 来限制集中度。

# %%
n_done = 0
n_failed = 0

# %% [markdown]
# 下方循环中的每次运行都会使用 `combo_weights`；计算这些权重就意味着要再次运行父级配置器。若两个控制列表都无法产生运行结果，这些计算就没有用途，因此不会进入循环，也不会计算权重。

# %%
will_register = bool(portfolio_controls) or (not IS_VECTORIZED and bool(position_controls))
if not will_register:
    print(
        "No control can run on this backtest path, so no allocation weights are "
        "computed and no backtest is registered."
    )

for combo_idx, combo_row in enumerate(top_combos.iter_rows(named=True) if will_register else []):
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
        f"  Combo {combo_idx + 1}/{len(top_combos)}: {alloc_method} - "
        f"weights precomputed in {time.time() - t0:.0f}s"
    )

    # 仓位级风险规则（仅引擎路径适用）
    if not IS_VECTORIZED:
        for rc in position_controls:
            spec_risk = clone_backtest_spec(base_spec)
            spec_risk["chapter"] = "ch19"
            if rc["type"] == "time_exit":
                spec_risk["strategy"]["risk"] = {
                    "name": rc["name"],
                    "position_rules": [{"type": rc["type"], "bars": rc["bars"]}],
                }
            else:
                spec_risk["strategy"]["risk"] = {
                    "name": rc["name"],
                    "position_rules": [{"type": rc["type"], "threshold": rc["threshold"]}],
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
                n_done += 1
                print(
                    f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
                    f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
                )
            except Exception as e:
                n_failed += 1
                print(f"    {rc['name']}: FAILED - {e}")

    # 组合级风险限制
    for rc in portfolio_controls:
        spec_risk = clone_backtest_spec(base_spec)
        spec_risk["chapter"] = "ch19"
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
            n_done += 1
            print(
                f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
                f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
            )
        except Exception as e:
            n_failed += 1
            print(f"    {rc['name']}: FAILED - {e}")

print(f"\nRisk sweep complete: {n_done} registered, {n_failed} failed")

# %% [markdown]
# <a id="3-what-the-registry-holds"></a>
#
# ## 3. 注册表中的内容
#
# 本节只读取数据。它会查询针对本案例登记的所有风险叠加运行，并逐一报告相对于其所应用父级运行的 Sharpe 变化。
#
# 此处结果为空，正是本笔记本要展示的结论，而非内容缺失。若每项规则旁边都有 Sharpe 变化，它看起来就像止损规则实际取得的结果；但在此路径中，这一变化只能来自数据中不存在的月内价格序列。因此空表才是如实的答案。

# %% [markdown]
# 查询范围限制为父级运行所对应的预测。注册表会累积不同标签和前序漏斗的结果，而本节回答的是行数；若不限制范围，就可能把针对其他选择登记的风险叠加行误当成本次运行的证据。这样一来，本笔记本的论点就可能被从未检验过它的记录反驳。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
parent_hash = top_combos["prediction_hash"][0]

# %% tags=["results"]
risk_df = explorer.risk_impact(prediction_hash=parent_hash)

if risk_df.is_empty():
    print("No risk overlay run is filed against the parent run, which is the outcome.")
else:
    print(f"Risk overlays filed against the parent run: {len(risk_df)}")
    with pl.Config(tbl_rows=risk_df.height):
        print(
            risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta").sort(
                "sharpe_delta", descending=True
            )
        )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 规则能否表示，取决于回测路径，而非配置设置。止损需要调仓之间的价格；向量化前瞻收益路径每次调仓只有一个收益值，没有月内价格，因此无论参数如何设置，都无法在这条路径上评估止损。
# 2. 配置仍然声明了仓位级控制项，因为同一配置文件也用于可以运行这些规则的引擎路径案例。是否声明与是否适用是两个不同问题，本笔记本回答的是后者。
# 3. 组合级限制是有意缺席的。总敞口限制或单股上限是交易台必须遵守的约束，不是要竞争最高验证 Sharpe 的变体；若将其纳入扫描，就可能因为某个上限得分最高而选择最宽松的限制。
# 4. 风险叠加阶段不会登记任何结果，也不会读取留出月份，因此研究漏斗会将第 1 节选定的父级运行原样传入策略分析阶段。
#
# **接下来：**[`14_costs`](14_costs.ipynb) 会在本阶段结果可能成为候选的配置上扫描成本网格。[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会审视此漏斗作出的筛选，并在那里解读结果。

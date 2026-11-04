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
# <a id="etf-costs-where-the-edge-runs-out"></a>
#
# # ETF 交易成本：收益优势会在哪里耗尽
#
# 目前为止的每个 Sharpe 比率都基于一个交易成本水平计算——即 `config/setup.yaml` 中声明的水平。这个单一数值掩盖了读者真正想知道的问题：并非“赚了多少”，
# 而是**“成本摩擦增加到多少会让收益归零”**。某策略在成本提高到声明值的四倍时 Sharpe 仍不变，与另一个策略在略高于声明值时就达到盈亏平衡，性质完全不同；
# 即使它们今天报告的数值相同。
#
# 本 notebook 会对领先的资产配置阶段组合进行成本网格搜索，并在每个成本水平登记一次回测，因此衰减曲线由一组已登记结果构成，而非从单个点外推。
#
# **这里搜索两种成本模式，它们并非同一事物的两种视角。**本案例研究声明的成本模型是每股佣金加以美分计价的半价差，这符合 ETF 的实际交易方式：每股成本不会随股价变化。
# 基点网格是大多数文献采用、此处多数其他案例研究也声明的惯例；本 notebook 同时运行该网格作为对照。二者本就会有不同结果——一只价值 500 美元的基金，1 美分半价差约为 1 个基点；
# 对一只价值 20 美元的基金则约为 5 个基点——因此应比较两张图的斜率和盈亏平衡点，而非逐点对照。
#
# **学习目标**
#
# - 阅读成本衰减曲线，并找出策略不再盈利的成本水平。
# - 说明每股成本模型与基点成本模型为何会在同一投资范围上给出不同答案，以及本投资范围采用哪一种成本定价。
# - 说明统一成本搜索能否解释按资产价差映射定价的策略，以及它无法说明什么。
#
# **书中参考**：第 18 章第 18.2 至 18.5 节。
#
# **前置条件**：[`16_risk_management`](16_risk_management.ipynb)，以及它所依赖的
# [`15_portfolio_management`](15_portfolio_management.ipynb) 和 [`14_backtest`](14_backtest.ipynb)。本阶段是最后一个进行选择的阶段，
# 因此会在这三个 notebook 之后运行，并从它们的结果中取值。
#
# **写入内容**：在两种成本模式下，对每个组合和成本水平都在 `stage='cost_sensitivity'` 下向 `backtest_runs` 写入一行。

# %%
"""在两种成本模型网格上重新评估领先的 ETF 资产配置组合。"""

import json
import sqlite3
import time
import warnings

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.paths import get_case_study_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# None 表示使用案例研究配置的数量；整数值用于限制数量。
TOP_N_COMBOS = None
# 尽管下方不会读取这两个名称，此处仍保留绑定，以便测试框架强制使用预览层级并提供工作区——`tests/pm_helpers.py` 中的
# `_declares_tier_and_workspace` 会专门查找这一对变量。若没有它们，规范分支会在原地重新生成内容，而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-what-is-being-re-priced-and-under-what"></a>
#
# ## 1. 重新评估什么，以及采用什么条件
#
# 这些组合是已选配置可能来自的所有阶段中、验证集 Sharpe 最高的运行——包括等权基线、资产配置搜索和风险覆盖，而非仅资产配置阶段。后续每个阶段从设计上都是前一阶段的
# 替代方案，而非必然的改进：如果所有配置器的表现都低于其等权父策略，单独使用资产配置规则就会推进一个被前面 notebook 评为不如不作为的策略；如果所有风险控制都带来损害，
# 仅考虑覆盖层就会对搜索刚刚发现无益的覆盖规则收费。哪个阶段胜出由本 notebook 的测量结果决定并在下方打印，而非由查询中恰好包含哪些阶段决定。
#
# 这里是重新定价，而非重新选择：预测、集中度和配置器都严格沿用登记内容，唯一变化的是成本模型。因此，下方曲线反映的是成本敏感度，而非哪种策略恰好在摩擦成本下表现最好。
#
# 每股佣金直接从 `setup.yaml` 读取，不设默认值。在其他案例中，该键用于探索性分析，缺失时可以回退；但这里它是主要成本模式，因此若缺失就必须明确报错，而不是静默地按某个默认值
# 对整个搜索重新定价。

# %%
# 这里只读取配置。所有读取登记表的操作都会在调用时解析目录，因为预览运行时 `Study.activate()` 会更改输出根目录，而本绑定发生在它之前。
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
if not LABEL:
    LABEL = bt_config.primary_label

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)
COST_GRID_HALF_SPREAD_USD = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
PER_SHARE_COMMISSION = float(
    yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())["costs"]["per_share"]
)

print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
print(f"Per-share commission: ${PER_SHARE_COMMISSION}/share")
print(f"Basis-point grid:     {COST_GRID_BPS}")
print(f"Half-spread grid (¢): {[round(v * 100, 2) for v in COST_GRID_HALF_SPREAD_USD]}")

# %% [markdown]
# **领先组合所来自的模型群体。**重新拟合会在同一模型群体名称下发布新一代，同时将被替代的版本及其回测结果留在登记表中。如果不查询模型群体沿革就读取领先组合，
# 已退役身份或从未列入任何群体的身份也可能在此被重新定价，并被当作模型 notebook 所发布的结果继续推进。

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
# 搜索可能从以下阶段中选择需要覆盖的配置。该范围不能随意决定：它必须与 `resolve_canonical_rank1_lineage` 实际使用的阶段集合完全一致。若汇总范围更窄，二者可能选中不同配置；
# 那么下方曲线就会描述 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 未报告的策略，而那个 notebook 也会找不到其所选配置对应的成本行。
#
# 覆盖范围足够广，也能让风险问题由实证结果决定。风险阶段会为每个命名控制项写入一行，但不会为未添加覆盖的策略写入行，因此如果只汇总 `risk_overlay`，即使每种控制都带来损害，
# 选中的配置也会被迫套上一个覆盖层——这会让查询形式决定搜索本应测量的内容。`signal` 和 `allocation` 阶段则允许未覆盖配置在合适时胜出。
#
# `cost_sensitivity` 不纳入汇总：否则，已计入成本的运行会重新进入它所依赖的模型选择过程。它也是流程的终端阶段，因此取它之前的所有阶段就是完整汇总，而非其中某个阶段的子集——
# `STAGE_SEQUENCE` 决定回测运行顺序，`STAGE_CARRIER_BLOCK` 则记录成本搜索之上不会再构建其他阶段。这里根据该序列推导阶段集合，而不再次手写，因此流程中新增阶段后会自动加入
# 此汇总，无需另外记得修改本 notebook。
#
# `holdout` 是解析器阶段列表中唯一不在上述集合中的成员，而且并非出于可选性。解析器使用原始 SQL 读取 `backtest_runs`；本路径则经过
# `registry.store._stage_filter_clause`，其 `VALID_STAGES` 遇到 {signal, allocation, risk_overlay, cost_sensitivity} 之外的值就会报错。在此命名 `holdout` 不会扩展汇总范围，
# 而会在读取首个阶段前直接报错。两处选择仍然一致，因为解析器查询的是 validation 拆分行，而留出阶段的回测不属于 validation。
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")


def resolve_pre_cost_runs(top_n: int) -> pl.DataFrame:
    """返回已选配置可能来自的所有阶段中，验证 Sharpe 最高的运行。

    对每个阶段都先获取完整排序清单，再对汇总结果排序；不应先从每个阶段截取 `top_n` 再合并。若先截断，某一阶段的领先项可能占据本应由另一阶段更佳运行获得的位置；
    当 `top_n=1` 时，也会导致整个阶段被排除，而不是继续检查下一个候选项。

    此处不使用偿付能力筛选。与 `us_firm_characteristics/14_costs` 不同，后者会在搜索前丢弃权益降至零的运行——其多空组合没有追加保证金要求，因此运行可能在权益穿过零后继续复利，
    并产生基于已不存在余额计算的 Sharpe。应由应用该限制的阶段自行处理此边界，而本案例研究的回测阶段都未应用该限制。截至 2026-08-30，在此登记表中检查了 1,289 次回测，
    没有任何一项 `max_drawdown` 达到或低于 -100%，也没有缺失该值的记录；因此在这里使用该筛选不会排除任何记录，却会引入上游阶段从未使用的标准。
    """
    ranked = [
        frame.with_columns(pl.lit(stage).alias("pool_stage"))
        for stage, frame in (
            (
                stage,
                resolve_best_backtest_runs(
                    CASE_STUDY_ID,
                    LABEL,
                    split="validation",
                    stage=stage,
                    top_n=1_000_000,
                    prediction_hashes=set(LIVE_PREDICTIONS),
                ),
            )
            for stage in PRE_COST_STAGES
        )
        if not frame.is_empty()
    ]
    if not ranked:
        return pl.DataFrame()
    return (
        pl.concat(ranked)
        .sort("sharpe", descending=True)
        .unique("backtest_hash", maintain_order=True)
        .head(top_n)
    )


# %% tags=["results"]
top_combos = resolve_pre_cost_runs(TOP_N_COMBOS)
if top_combos.is_empty():
    raise RuntimeError(
        "no backtests are registered at any of "
        f"{', '.join(PRE_COST_STAGES)}, so there is nothing to re-price; run 14_backtest, "
        "15_portfolio_management and 16_risk_management first"
    )
# `resolve_best_backtest_runs` 会返回已保存的规格和 Sharpe，但不会返回其对应模型信息——模型系列和配置已被投影去除。模型信息从 explorer 中读取，并通过双方都包含的
# `backtest_hash` 字段连接。
sources: dict[str, str] = {}
for _stage in PRE_COST_STAGES:
    sources.update(
        BacktestExplorer(CASE_STUDY_ID)
        .best(stage=_stage, top_n=100000, label=LABEL, prediction_hashes=LIVE_PREDICTIONS)
        .select("backtest_hash", "source")
        .iter_rows()
    )
# 会打印每个已选运行来自哪个阶段，而不是预先假定，因为汇总范围正是为了留出“哪个阶段胜出”这一问题。
for row in top_combos.iter_rows(named=True):
    allocator = strategy_view(json.loads(row["spec_json"])).get("allocation", {}).get("method")
    print(
        f"  Sharpe={row['sharpe']:+.3f}  stage={row['pool_stage']}  "
        f"{sources.get(row['backtest_hash'], 'unknown source')}  "
        f"alloc={allocator}  backtest={row['backtest_hash'][:8]}"
    )

# 风险覆盖是否值得保留，应通过报告得出，而非预先假定。风险阶段会为每个命名控制项写入一行，但不会为未覆盖策略写入行，因此需要分别读取两侧并计算差值。负差值说明该阶段的控制项
# 没有带来帮助；这是结果，而非运行失败。
#
# 两侧都限定在模型选择实际使用的同一当前模型群体内。否则，已退役或未发布的代次可能贡献任一 Sharpe，差值比较的就会是一个搜索绝不会推进的数字与一个可能推进的数字。
_best: dict[str, float | None] = {}
for _stage in ("risk_overlay", "allocation"):
    _frame = resolve_best_backtest_runs(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        stage=_stage,
        top_n=1,
        prediction_hashes=set(LIVE_PREDICTIONS),
    )
    _best[_stage] = None if _frame.is_empty() else _frame["sharpe"][0]
if _best["risk_overlay"] is None:
    print("  Risk overlay: no run registered, so the selected configuration above is un-overlaid.")
elif _best["allocation"] is None:
    print(f"  Risk overlay: {_best['risk_overlay']:+.3f}, with no allocation run to compare it to.")
else:
    _delta = _best["risk_overlay"] - _best["allocation"]
    print(
        f"  Best overlaid {_best['risk_overlay']:+.3f} vs best un-overlaid "
        f"{_best['allocation']:+.3f}, difference {_delta:+.3f}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} tradeable funds")

# %% [markdown]
# <a id="2-sweeping-both-grids"></a>
#
# ## 2. 搜索两种网格
#
# **此处对所有基金使用统一费率，而生产回测并非如此。**信号、资产配置和风险阶段会依据 `setup.yaml` 中按资产分档的半价差映射定价——最大型基金为半美分，行业基金为 1 美分，
# 默认值为 2 美分。因此，下方结果反映的是整个投资范围统一成本水平下的单维敏感度，而非对实时成本结构的重新定价。应观察曲线斜率和盈亏平衡点；不要将单个点解读为策略的实际收益。


# %%
# 汇总两种成本模式的搜索结果，供下方曲线加载器读取。
SWEPT_COST_HASHES: set[str] = set()


def _stage_of(backtest_hash: str) -> str | None:
    """从登记表中读取某次回测实际登记的阶段。

    此处会重新解析目录，而不复用在首次调用 `open_study` 前绑定的 `CASE_DIR`。预览运行时，`Study.activate()` 会将输出根目录重新指向
    `<workspace>/.preview`，因此预览搜索会写入 `CASE_DIR` 未指向的登记表；如果沿用旧目录，此处就会读取规范数据库，找不到刚刚写入的哈希，并将其全部误报为写错阶段。
    `resolve_best_backtest_runs` 和 `load_existing_backtest_hashes` 已采用调用时解析目录的方式，因此这里会读取 notebook 其他部分使用的同一个数据库。
    """
    registry = get_case_study_dir(CASE_STUDY_ID) / "run_log" / "registry.db"
    with sqlite3.connect(str(registry)) as conn:
        row = conn.execute(
            "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    return None if row is None else row[0]


def sweep_costs(regime: str, grid, apply_costs) -> tuple[int, list[dict]]:
    """按一种成本网格中的每个水平，重新评估所有领先组合。

    打印读者需要同时了解的两项事实：本次运行前该阶段已有哪些结果，以及本次执行实际完成了什么。`run_backtest` 通过同一调用返回缓存结果或新拟合结果；因此如果不区分二者，
    热启动重跑就会在瞬间报告搜索完成——一个看似正确、实则错误的数字；而如果只报告本次计算的内容，同一次重跑又会看起来像一个空阶段。

    失败记录会包含触发异常的原因。只报告数量无法区分搜索是少了一个成本水平，还是某种成本模式的所有水平都失败；而这两种情况对曲线的含义截然不同。
    """
    registered, served, failures = 0, 0, []
    started = time.time()
    total = len(top_combos) * len(grid)
    # 记录本次搜索负责的所有结果，包括缓存命中的结果。登记表还保存着领先组合不同的早期成本敏感度搜索结果；若将其一起纳入下方曲线，就会给本次运行从未选择的组合定价。
    swept: set[str] = SWEPT_COST_HASHES
    registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity")
    print(f"{regime}: {len(registered_before):,} cost-sensitivity backtests already registered")

    for combo_row in top_combos.iter_rows(named=True):
        pred_hash = combo_row["prediction_hash"]
        base_spec = ensure_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            json.loads(combo_row["spec_json"]),
            prices=prices,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
        )
        allocator = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for level in grid:
            spec = apply_costs(clone_backtest_spec(base_spec), level)
            spec["chapter"] = "ch18"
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
                        "regime": regime,
                        "allocator": allocator,
                        "level": level,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            swept.add(result.backtest_hash)
            if result.backtest_hash in registered_before:
                served += 1
            registered += 1
            print(
                f"  [{registered}/{total}] {regime} {allocator} @ {level}: "
                f"Sharpe={result.metrics.get('sharpe', 0):+.3f}"
            )

    print(
        f"{regime} sweep in {time.time() - started:.0f}s: "
        f"{reuse_disclosure(registered - served, served, len(failures))}"
    )
    return registered, failures


bps_done, bps_failures = sweep_costs(
    "bps",
    COST_GRID_BPS,
    lambda spec, level: set_backtest_costs_bps(
        spec, commission_bps=level / 2, slippage_bps=level / 2
    ),
)
ps_done, ps_failures = sweep_costs(
    "per-share",
    COST_GRID_HALF_SPREAD_USD,
    lambda spec, level: set_backtest_costs_per_share(
        spec, per_share=PER_SHARE_COMMISSION, default_half_spread_usd=level
    ),
)

# %%
# 本次搜索登记的每个哈希都必须属于 `cost_sensitivity` 阶段。这里要实际检查而非直接假定，因为阶段是从规格推断的，而当前定价的规格是已选配置的副本——如果配置来自风险阶段，
# 其中会保留风险规则；如果阶段推断在章节标签之前读取该规则，就会将整条成本曲线登记为新的风险覆盖。下方读回结果时会显示该阶段为空，问题却实际出在搜索而非分类逻辑；
# 这项检查可明确揭示原因。
_misfiled = {
    _hash: _stage
    for _hash, _stage in ((_hash, _stage_of(_hash)) for _hash in sorted(SWEPT_COST_HASHES))
    if _stage != "cost_sensitivity"
}
if _misfiled:
    raise RuntimeError(
        f"{len(_misfiled)} of {len(SWEPT_COST_HASHES)} cost-sweep backtests were registered "
        f"under the wrong stage, e.g. {sorted(_misfiled.items())[:3]}; they carry chapter='ch18' "
        "so `registry.store._infer_stage` should classify them as cost_sensitivity"
    )

# %%
failures = bps_failures + ps_failures
if failures:
    failure_frame = pl.DataFrame(failures)
    print(f"{failure_frame.height} backtests raised. Distinct causes:")
    print(failure_frame.group_by("regime", "error").len().sort("len", descending=True))
else:
    print("no backtest raised in either regime")

# %% [markdown]
# <a id="3-the-decay-curves"></a>
#
# ## 3. 成本衰减曲线
#
# 从登记表中读回，而非读取本次搜索结果，因此恢复运行和新运行显示的内容相同。每一行的成本水平和配置器都从其自身已登记规格中读取；这些内容就是回测哈希所基于的规格。

# %%
COST_REGIMES = {"percentage": "bps per leg", "per_share": "cents of half-spread per share"}


def load_cost_curve(commission_model: str) -> pl.DataFrame:
    """读取一种佣金模型对应的已登记成本敏感度行。"""
    rows = resolve_best_backtest_runs(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        stage="cost_sensitivity",
        top_n=100000,
        prediction_hashes=set(LIVE_PREDICTIONS),
    )
    if rows.is_empty():
        return pl.DataFrame()
    # 当前有效预测对应的成本敏感度行并非都属于本次搜索：此前仍有效的领先组合留下了自己的曲线。此处只保留本次运行生成的行。
    rows = rows.filter(pl.col("backtest_hash").is_in(list(SWEPT_COST_HASHES)))
    if rows.is_empty():
        return pl.DataFrame()
    parsed = []
    for row in rows.iter_rows(named=True):
        spec = json.loads(row["spec_json"])
        config = spec.get("backtest_config", {})
        commission, slippage = config.get("commission", {}), config.get("slippage", {})
        if commission.get("model") != commission_model:
            continue
        level = (
            round((commission.get("rate", 0.0) + slippage.get("rate", 0.0)) * 10_000.0, 4)
            if commission_model == "percentage"
            else round(slippage.get("spread", 0.0) * 100.0, 4)
        )
        parsed.append(
            {
                "level": level,
                "sharpe": row["sharpe"],
                "allocator": strategy_view(spec)
                .get("allocation", {})
                .get("method", "equal_weight"),
            }
        )
    if not parsed:
        return pl.DataFrame()
    return (
        pl.DataFrame(parsed)
        .group_by("allocator", "level")
        .agg(pl.col("sharpe").mean())
        .sort("allocator", "level")
    )


bps_curve = load_cost_curve("percentage")
ps_curve = load_cost_curve("per_share")
if bps_curve.is_empty() and ps_curve.is_empty():
    raise RuntimeError("the cost-sensitivity stage registered no readable rows")
print(f"basis-point regime: {bps_curve.height} allocator-level points")
print(f"per-share regime:   {ps_curve.height} allocator-level points")

# %% [markdown]
# <a id="where-each-regime-crosses-zero"></a>
#
# ### 各成本模式在何处降至零
#
# 盈亏平衡点是平均 Sharpe 穿过零值时的成本水平，通过夹住该位置的两个网格点进行插值。如果曲线在网格范围内从未穿过零，就没有可报告的盈亏平衡点；如实说明这一点
# 就是答案：网格范围不足以找到该位置。


# %% tags=["results"]
def breakeven(curve: pl.DataFrame) -> tuple[str, float | None]:
    """返回平均 Sharpe 首次穿过零值的位置，以及曲线属于三种情况中的哪一种。

    返回值可能是 "crosses" 并附带插值后的成本水平；若曲线在网格中成本最低的水平上已不高于零，则返回 "never_positive"；若成本最高时仍未穿过零，则返回
    "stays_positive"。这三种情况代表不同发现；若都归为 "no breakeven"，就会用同一句话报告从未盈利的策略和始终保持盈利的策略。
    """
    if curve.is_empty():
        return "empty", None
    mean_curve = curve.group_by("level").agg(pl.col("sharpe").mean()).sort("level")
    levels = mean_curve["level"].to_list()
    sharpes = mean_curve["sharpe"].to_list()
    if sharpes[0] <= 0:
        return "never_positive", levels[0]
    for (low, low_sharpe), (high, high_sharpe) in zip(
        zip(levels, sharpes, strict=True), zip(levels[1:], sharpes[1:], strict=True), strict=False
    ):
        if low_sharpe >= 0 > high_sharpe:
            return "crosses", low + (high - low) * low_sharpe / (low_sharpe - high_sharpe)
    return "stays_positive", levels[-1]


for name, curve, unit in [
    ("basis points per leg", bps_curve, "bps"),
    ("cents of half-spread", ps_curve, "¢"),
]:
    case, level = breakeven(curve)
    if case == "empty":
        print(f"{name}: no registered rows")
    elif case == "never_positive":
        print(
            f"{name}: mean Sharpe is already at or below zero at {level}{unit}, the cheapest "
            "level on the grid, so there is no edge for cost to consume"
        )
    elif case == "stays_positive":
        print(
            f"{name}: mean Sharpe is still above zero at {level}{unit}, the most expensive "
            "level on the grid, so the grid does not reach the breakeven"
        )
    else:
        print(f"{name}: mean Sharpe crosses zero at {level:.2f}{unit}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=("Basis points per leg (comparator)", "Cents of half-spread (declared regime)"),
)
allocators = sorted(
    set(bps_curve["allocator"].to_list() if not bps_curve.is_empty() else [])
    | set(ps_curve["allocator"].to_list() if not ps_curve.is_empty() else [])
)
palette = ml4t_palette(max(len(allocators), 1), categorical=True)
for column, curve in ((1, bps_curve), (2, ps_curve)):
    if curve.is_empty():
        continue
    for index, allocator in enumerate(allocators):
        subset = curve.filter(pl.col("allocator") == allocator).sort("level")
        if subset.is_empty():
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["level"].to_list(),
                y=subset["sharpe"].to_list(),
                mode="lines+markers",
                name=allocator,
                legendgroup=allocator,
                showlegend=column == 1,
                line=dict(color=palette[index % len(palette)]),
            ),
            row=1,
            col=column,
        )
    fig.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=1, col=column
    )
fig.update_xaxes(title_text="Total cost, bps per leg", row=1, col=1)
fig.update_xaxes(title_text="Half-spread, cents per share", row=1, col=2)
fig.update_yaxes(title_text="Net Sharpe ratio", row=1, col=1)
fig.update_layout(
    title="Two cost models disagree about the same strategy",
    height=460,
    width=980,
    margin=dict(t=110),
)
_all_sharpes = pl.concat(
    [curve["sharpe"] for curve in (bps_curve, ps_curve) if not curve.is_empty()]
)
show_plotly_with_alt(
    fig,
    "Two side-by-side line charts of net Sharpe ratio against transaction cost, one line per "
    "allocator, sharing a y-axis, each with a dashed line at zero. The left panel's x-axis is "
    "basis points per leg and the right panel's is cents of half-spread per share. Counted from "
    f"the frames: {bps_curve.height} points on the left and {ps_curve.height} on the right, across "
    f"{len(allocators)} allocators, net Sharpe from {_all_sharpes.min():+.2f} to "
    f"{_all_sharpes.max():+.2f}.",
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 观察要点
#
# **再平衡频率决定策略能承受多少成本，而这是设计选择，不是测量结果。**持仓一个月只需支付一次买入和卖出的往返成本，并获得一个月的收益；同一仓位若每日持有，
# 同一个月内大约要支付 20 次成本。因此，盈亏平衡点的位置——或者网格是否能到达该点——早在 [`02_labels`](02_labels.ipynb) 中就由标签期限决定了，远早于任何成本计算。
#
# **网格即使没有到达盈亏平衡点，仍然提供了信息。**它给出了策略可承受摩擦成本的下界，而非精确位置；诚实的报告应当给出该界限，而非将曲线外推到最后一个点之外。
# 若要确定具体位置，需要拓宽网格；这属于关于要建模多大成本范围的决策，而非搜索缺陷。
#
# **两种成本模式回答的是不同问题，而本案例声明使用的是每股成本模式。**基点成本意味着摩擦成本随交易金额变化；每股成本则意味着成本随股份数量变化，而 ETF 价差实际正是
# 如此——同样的半价差对高价基金成本较低，对低价基金成本较高，因此对同时持有二者的投资范围使用统一模型都会产生错误定价。两个面板之间的差异，就是该惯例对本投资范围的影响。
#
# **盈亏平衡点不是安全边际。**它是基于验证折、统一成本、且未考虑市场冲击和容量限制的曲线上平均 Sharpe 降至零的位置。声明成本与该位置之间的距离值得了解，但不是承诺。
#
# **已知局限。**搜索对每只基金都采用统一费率，而生产阶段依据分档映射为其定价，因此这里测量的是统一成本水平的敏感度，而非对真实成本重新定价。
# 此处不建模市场冲击，因此若资金规模超过声明的初始现金，实际成本会高于曲线所示。重新定价的组合是各自模型群体中的领先者，因此曲线描述的是已表现良好的策略如何退化，
# 而非整个模型群体的表现。此外，每个点都在验证折上测量；不会查看留出集。

# %% [markdown]
# **下一步**：[`18_holdout_predictions`](18_holdout_predictions.ipynb) 会基于留出窗口之前的历史数据，重新拟合本次搜索评估过的所选配置；
# [`19_holdout_backtest`](19_holdout_backtest.ipynb) 会在留出期交易该配置；[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会报告整个流程。这里是最后一个进行选择的阶段，
# 此后不会再进行选择。

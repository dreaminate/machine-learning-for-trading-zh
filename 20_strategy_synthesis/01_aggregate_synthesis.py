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
# <a id="aggregate-synthesis"></a>
#
# # 汇总综合分析
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本通过 `BacktestExplorer` 查询全部 9 个案例研究的注册表，并构建跨数据集比较 DataFrame，供第 20 章其余笔记本使用。
#
# **数据源**：每个案例研究各自的 `registry.db`（无需 JSON 文件）。
#
# **学习目标**：
# - 查询各案例研究的回测注册表，提取信号、配置、成本和风险指标
# - 构建跨数据集比较表
# - 导出汇总 DataFrame，供后续笔记本（02–06）使用
#
# **教材对应内容**：第 20 章第 20.1 节（九个案例研究的初步结果）
#
# **前置要求**：各案例研究必须已运行第 16–19 章的回测。

# %%
"""第 20 章综合汇总——查询注册表并比较全部 9 个案例研究。"""

import json
import sqlite3
from functools import cache
from pathlib import Path

import polars as pl
import yaml
from IPython.display import Markdown, display

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_returns
from case_studies.utils.strategy_analysis import (
    allocation_method_of,
    compute_cost_bps,
    rank_one,
    training_run_fitted_for_the_holdout,
)
from utils.paths import REPO_ROOT, get_case_study_dir, get_chapter_dir

# %% tags=["parameters"]
MAX_SYMBOLS = 0
# 非空时，将跨案例研究迭代限制为指定子集。
# 供单案例研究流程驱动器使用：在某个案例的留出结果生成后，
# 填充其 `backtest_paired_metrics`，无需重新运行
# 九案例汇总。
CASE_STUDIES: list[str] = []
# 仅供测试使用：在隔离的测试注册表中，NASDAQ 超出常规范围的
# 成本可行入选配置缺失，因此无法解析其主干。
# 生产环境将此项设为 False（缺少入选配置时会明确报错）；
# 测试框架将其设为 True，使此类案例的成本/风险报告为“不适用”，而不抛出异常。
ALLOW_MISSING_SPINE = False
# 完整模式运行会覆盖所有下游笔记本和本章图表读取的九案例产物。
# 除非九个注册表均存在且包含回测，否则拒绝启动完整模式，
# 以免将部分汇总作为完整结果发布。测试框架将此项设为 False，
# 因为其隔离注册表不是生产注册表；子集运行（`CASE_STUDIES` 非空）
# 属于单案例研究驱动路径，永远不属于完整模式。
REQUIRE_ALL_REGISTRIES = True

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

ALL_CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    # FX 的排名第一配置是 linear/ridge_a100.0，目标为 fwd_ret_21d（验证 Sharpe +0.048，
    # 留出 Sharpe +0.194），这是在 2026-06-01 修复深度学习回看窗口后解析出的结果。
    # 此前选中的 deep_learning/tcn（验证 +0.108 / 留出 -1.59）是验证折存在空档所导致的伪象
    # （lookback=60 的预热消耗了每折开头部分）；相关集合已隔离清理，
    # 并重新解析出正确谱系。参见 backtest_audit.md 和 project_registry_hash_collisions。
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]
if CASE_STUDIES:
    ALL_CASE_STUDIES = [cs for cs in ALL_CASE_STUDIES if cs in set(CASE_STUDIES)]

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# %%
ASSET_CLASS_MAP = {
    "etfs": "equity_etf",
    "crypto_perps_funding": "crypto",
    "nasdaq100_microstructure": "equity_micro",
    "sp500_equity_option_analytics": "equity_options",
    "us_firm_characteristics": "equity_firm",
    "fx_pairs": "fx",
    "cme_futures": "futures",
    "sp500_options": "options",
    "us_equities_panel": "equity_panel",
}

FREQ_MAP = {
    "etfs": "daily",
    "crypto_perps_funding": "8h",
    "nasdaq100_microstructure": "15min",
    "sp500_equity_option_analytics": "daily",
    "us_firm_characteristics": "monthly",
    "fx_pairs": "daily",
    "cme_futures": "daily",
    "sp500_options": "daily",
    "us_equities_panel": "daily",
}

# %% [markdown]
# <a id="load-registries"></a>
#
# ## 加载注册表
#
# 为每个存在注册表的案例研究创建一个 `BacktestExplorer`。

# %%
explorers: dict[str, BacktestExplorer] = {}
configs: dict[str, dict] = {}
unreadable_registries: list[str] = []
empty_registries: list[str] = []

for cs in ALL_CASE_STUDIES:
    try:
        explorers[cs] = BacktestExplorer(cs)
        setup_path = get_case_study_dir(cs) / "config" / "setup.yaml"
        if setup_path.exists():
            configs[cs] = yaml.safe_load(setup_path.read_text())
        else:
            configs[cs] = {}
        summary = explorers[cs].summary()
        total = sum(summary.values())
        if total == 0:
            empty_registries.append(cs)
            print(f"  [EMPTY] {cs}: registry.db present, zero backtest runs")
        else:
            print(f"  [OK] {cs}: {total} backtests ({summary})")
    except FileNotFoundError:
        unreadable_registries.append(cs)
        print(f"  [MISSING] {cs}: no registry.db")

print(f"\nLoaded: {len(explorers)}/{len(ALL_CASE_STUDIES)} case studies")

# %% [markdown]
# <a id="the-full-mode-precondition"></a>
#
# ### 完整模式的前置条件
#
# 本笔记本会覆盖后续笔记本 02 至 08 以及本章图表读取的九案例汇总产物。如果运行时只找到九个注册表中的一部分，输出仍会与完整运行的结果无法区分；2026-08-28 确实发生过这种情况：一个仅包含三个注册表的工作树运行了汇总流程，却将结果标记为生产结果，并在描述九个案例研究的文字下发布了留出集 Sharpe。推送门禁发现了问题，笔记本本身却没有。
#
# 因此，除非上面列出的每个案例研究都有可读取且包含回测的注册表，完整模式运行就会拒绝继续。子集运行——即 `CASE_STUDIES` 非空、在某个案例研究的留出结果生成后重新填充该案例配对指标的单案例驱动路径——不属于完整模式，也不受此检查覆盖。


# %%
def refuse_partial_full_mode(
    *,
    expected: list[str],
    subset: list[str],
    unreadable: list[str],
    empty: list[str],
    enforce: bool = True,
) -> None:
    """要求完整模式运行必须能读取其声称要汇总的所有注册表，否则报错。

    子集运行——即 ``subset`` 非空——属于单案例研究驱动路径，并非
    完整模式，因此不会被拒绝。``enforce`` 是种子测试注册表的例外开关，且
    只在一处设为 False，即 ``tests/overrides.yaml``。
    """
    if not enforce or subset or not (unreadable or empty):
        return
    raise RuntimeError(
        f"Full-mode synthesis needs all {len(expected)} registries present and holding "
        "backtests, and this checkout does not have them. Refusing before anything is "
        "written, because the artifacts this notebook overwrites are read as a complete "
        "set covering every case study.\n"
        f"  no registry.db:      {unreadable or 'none'}\n"
        f"  zero backtest runs:  {empty or 'none'}\n"
        "Run this once every case study has registered its backtests and the fleet has "
        "stopped writing to them. Passing CASE_STUDIES is not a way round this: a subset "
        "run repopulates one case study's paired metrics in its own registry and writes "
        "none of the chapter-wide artifacts."
    )


refuse_partial_full_mode(
    expected=ALL_CASE_STUDIES,
    subset=CASE_STUDIES,
    unreadable=unreadable_registries,
    empty=empty_registries,
    enforce=REQUIRE_ALL_REGISTRIES,
)

# %% [markdown]
# <a id="top-cluster-diagnostics"></a>
#
# ## 顶部配置簇诊断
#
# 我们不预先为每个案例研究指定单一配置，而是在验证集上检查排名靠前的配置*簇*。如果信号确有预测结构，分布顶部会比较厚：许多配置的 Sharpe 与排名第一的结果相差不超过一个折标准误，而且对选择规则的微小调整不敏感。若配置簇较薄——排名第一与排名第十的配置差距很大——则表明顶端结果更像是尾部抽样值，而非稳定的最优点。
#
# 对每个案例研究，我们报告排名第一的 Sharpe；若至少有十个配置，也报告排名第十的 Sharpe；以及二者的差距、逐折 Sharpe 均值、排名第一配置 Sharpe 为正的折数。这些指标为后续分析提供依据。
#
# <a id="the-selection-rule"></a>
#
# ### 选择规则
#
# **完整的回测策略规格由信号方法、配置方法和风险覆盖规则共同构成。** 明确列出这三者，才能让验证集结果与留出集结果具有可比性，因为这样固定了整个流程，而非仅固定信号。
#
# 每个案例研究选用的配置，是这三个流程阶段中验证集 Sharpe 最高的回测。部署时使用的留出集配置仍是同一规格，但会在留出数据上重新训练。如果留出集重训后无法在该配置下生成可用回测——例如预测退化、波动窗口与可用历史不匹配、样本被资产池筛选器拒绝，或发生其他生成失败——规则就会回退到验证集 Sharpe 次高且留出结果可用的配置，并依次尝试，直到成功。执行这一遍历的辅助函数会为留出查询和谱系解析器提供结果，确保每组验证集与留出集结果对应同一规格。

# %% [markdown]
# <a id="two-restrictions-and-why-the-selection-needs-both"></a>
#
# ### 两项限制及其必要性
#
# **标签限制**，使配置簇诊断与第 20 章留出集重训对同一对象进行排序。sp500_options 会训练一个持有到期标签，并使用一致的期权成本；此外还有四个固定期限跨式组合标签，通过向量化路径和通用基点成本进行定价。第 20 章叙述以持有到期标签作为期权策略基准，因此将配置簇诊断限定为同一标签，才能使 §20.1 的顶部配置簇数值与 §20.5 和 §20.6 的叙述保持一致。
#
# 这两个章节编号是正确的，这里之所以记录下来，是因为它们看起来并不像正确引用。本章有十一个引用指向确实存在、但并不包含所声称内容的章节；现在在第 20 章笔记本中搜索 §20.5 会找到这里，并看到类似的结构。但内容并不相同：§20.5 的表 20.6 包含 sp500_options 配置器行，而具体是哪一行取决于这里固定的标签；§20.6 包含期权成本模型，采用持有到期核算，而其他四个标签使用基点扫描。这两处目标章节都包含由该限制决定的材料。不要更改这项引用。
#
# **执行机制限制**，因为 sp500_options 根据 O'Donovan-Yu（2025）成本缓解阶梯进行评估，该阶梯包括三个层级：朴素往返交易、全资产池持有到期，以及限制在买卖价差最低的流动性五分位内持有到期。注册策略采用第三个层级；第二个是 §18.8 讨论的降级版本。前两个层级使用相同的资产池筛选条件，因此仅按该列筛选时，`ORDER BY sharpe DESC LIMIT 1` 仍可根据当前数据在二者中选择得分较高者。将资产池筛选条件与退出规则一并固定，才能使所选行确定且与持有到期方式一致。没有该限制项的案例研究会跳过此筛选。

# %%
# 层级固定条件从其他模块导入，而不是在此重复声明。本文件过去逐字复制了两个谓词及其字典，
# `paired_metrics.populate_paired_metrics` 中也有另一份副本——二者都会写入 `backtest_paired_metrics`，
# 因此若只修正一处固定条件，其中一个流程就可能用不同选择的谱系覆盖另一个流程的行。重复实现正是产生偏差的原因；
# 每个谓词旁的镜像键（`universe_filter`、`exit_at_max_days`、`label`）供 SQL 路径和
# 无法接收 polars 表达式的 `progression(...)` 调用使用。
from case_studies.utils.paired_metrics import RUNG_PINS as _CLUSTER_RUNG_RESTRICTIONS  # noqa: E402
from case_studies.utils.strategy_analysis import (  # noqa: E402
    LABEL_RESTRICTIONS as _CLUSTER_LABEL_RESTRICTIONS,
)
from case_studies.utils.strategy_analysis import (  # noqa: E402
    NoSelectableCandidates,
    resolve_solvent_carrier,
    selectable_validation_candidates,
)


@cache
def _canonical_carrier(cs: str) -> dict | None:
    """返回解析器为该案例研究确定并报告的配置。

    本笔记本曾在四处手工构建相同的跨阶段排名第一配置：拼接
    `explorer.best` 的 signal、allocation 和 risk_overlay 阶段结果，排除基准家族，
    应用 `LABEL_RESTRICTIONS` 和 `RUNG_PINS`，再取最高 Sharpe。三个位置需要获胜配置时会从这里读取；
    第四处 `_val_rank1_carrier` 会遍历整个候选字段，并从
    `selectable_validation_candidates` 读取前一流程步骤的同类排序；
    但这并不是案例研究实际报告的排序。
    `resolve_canonical_rank1_lineage` 会在候选中包含保形配置时，按完全相同的共同时间戳样本重新排序，
    因为保形配置器在完成校准前会弃权，并将弃权期间的收益记为零。
    它还会应用 `UNIVERSE_RESTRICTIONS` 和 `CARRIER_PINS`。2026-09-18
    对照九个规范注册表时，两种排序在
    两个案例中选出了不同配置：`fx_pairs`（`linear/ridge_a1000000.0` 的 Sharpe 为 0.4121，
    对比 `deep_learning/lstm_h64` 的比较 Sharpe 0.3091）以及
    `nasdaq100_microstructure`（`deep_learning/nlinear` 对 fwd_ret_15m 的 Sharpe 为 2.3001，
    对比 `gbm/default_multiclass` 对 fwd_dir_15m 的 2.4159）。`spine_prediction_hash` 被
    `05_portfolio_allocation` 和图 20.7 用于固定配置器比较，因此在
    `fx_pairs` 案例中，本章曾将配置器与案例实际报告的配置不同的配置进行比较。

    如果解析器找不到可选配置，则返回 None；手工构建的排序曾将这种状态报告为空数据框。
    若主干已资不抵债或校准不当，仍会抛出异常：这是需要修复的扫描问题，而非应跳过该案例研究。
    """
    try:
        return resolve_solvent_carrier(cs)
    except NoSelectableCandidates:
        return None


def _retired(cs: str) -> frozenset[str]:
    """返回由后续一代标记为退役的身份；该逻辑与 `populate_paired_metrics` 使用同一个辅助函数。
    两者都会写入 `backtest_paired_metrics`，若这里结果不一致，第 20 章运行就可能用退役谱系覆盖已修正的配对。"""
    from case_studies.utils.paired_metrics import _retired_prediction_hashes

    return _retired_prediction_hashes(cs)


@cache
def _live_predictions(cs: str) -> list[str] | None:
    """返回该案例研究当前发布的预测；若未声明任何资产总体，则返回 None。

    按当前有效成员筛选，而非取退役集合的补集。若某个预测从未被任何总体列出，
    就谈不上被退役；因此，按“所有未退役项”排序会纳入案例从未发布的实验结果，
    而仅按当前有效成员排序则不会。

    筛选在查询内部完成，而非查询结果返回后再处理，因为 `best()` 会先应用 SQL
    `LIMIT top_n`；之后才筛掉的行已经占用了一个名额，可能遮住截断位置以下的
    有效候选项。
    """
    from case_studies.research.population import published_members_at

    published = published_members_at(get_case_study_dir(cs), member_kind="prediction")
    if published is None:
        return None
    if not published:
        # `best()` 会检查此参数的真值，因此空列表会被视为“无筛选”，并对所有内容排序。如果某项研究声明了资产总体
        # 却没有发布任何内容，那么就没有可报告结果；此时应拒绝运行，而非取消限制后开放全部排序。
        raise RuntimeError(f"{cs} declares populations but publishes no prediction identities")
    return sorted(published)


def _best_live(explorer: "BacktestExplorer", cs: str, stage: str, top_n: int) -> pl.DataFrame:
    """将 `explorer.best` 限定为案例研究仍在发布的内容。"""
    return explorer.best(stage=stage, top_n=top_n, prediction_hashes=_live_predictions(cs))


def _best_pinned(explorer: "BacktestExplorer", cs: str, stage: str, top_n: int) -> pl.DataFrame:
    """获取某阶段的 `explorer.best` 结果，并多取足够的行，使受层级限制的样本组
    能在事后谓词筛选后保留下来。

    `best()` 在 Python 中从 `universe_filter`（由 `spec_json` 提取）执行筛选；这一操作发生在 SQL `LIMIT top_n` 之后。
    对于 nasdaq，固定的成本可行主干排在全资产池样本内最大值之后，
    因此较小的 `top_n` 会在 `_apply_rung_restriction` 执行前将其截掉。受限案例应拉取所有行。"""
    live = _live_predictions(cs)
    if cs in _CLUSTER_RUNG_RESTRICTIONS:
        return explorer.best(stage=stage, top_n=1_000_000, prediction_hashes=live)
    return explorer.best(stage=stage, top_n=top_n, prediction_hashes=live)


def _apply_rung_restriction(df: pl.DataFrame, cs: str) -> pl.DataFrame:
    """如果为该案例配置了层级限制，则按固定层级筛选 `df`。

    若没有适用的限制，则原样返回输入。该辅助函数
    假定 `BacktestExplorer.best()` 始终输出
    `universe_filter` 和 `exit_at_max_days` 两列；若将来
    schema 回归时这两列被移除，polars `filter` 会抛出
    找不到列的错误，而不会静默允许排名第一配置
    漂移回跨层级最大值。"""
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    if rung is None or df.is_empty():
        return df
    return df.filter(rung["predicate"])


# 这里没有所选配置固定条件，也没有应用固定条件的机制。
# `_CARRIER_PIN_PREDICATES` 曾在 2026-08-25 之前保留
# `"us_firm_characteristics": pl.col("config_name") == "default_huber"`，这是从
# `case_studies.utils.strategy_analysis.CARRIER_PINS` 复制并转换成配置名称谓词的副本，
# 旁边只有一句“保持同步”的注释，试图代替真正的机制。
#
# 注册表重建后，该副本没有同步。根据当前注册表，进入配置阶段的十个配置中，`default_huber` 是表现最差的
# （48 个验证回测中，最高 Sharpe 为 2.128，均值 2.075，在十个配置中排名第十）；而文档规定的规则会选择
# `leaves_63_mse`（59 个回测，Sharpe 为 3.116）。因此，该固定条件将这个案例限制在表现最差的高级配置上，
# 而该案例的每个笔记本却都报告了最佳配置。
#
# 这比同日从 `CARRIER_PINS` 移除的哈希固定条件更糟，因为哈希固定条件失效时会明确报错：每次重新扫描都会改变哈希，
# 因而旧哈希无法解析并会停止流程。配置名称谓词却能在重建后继续运行，并悄悄选错配置。
#
# 一个再也不会触发的 `_apply_carrier_pin` 背后仍保留着空映射，这是第二份无人使用的规则实现。此处若再次需要限制
# 所选配置，应使用 `carrier_pins.carrier_config_name(cs)`，通过注册表将所有者的固定条件解析为其配置——这正是当初复制谓词想要避免的机制，但它会明确失败，而不是筛选出错误配置。


def _progression_for(
    explorer: "BacktestExplorer",
    pred_hash: str,
    cs: str,
) -> pl.DataFrame:
    """如果案例设有限制层级，则在调用 `progression()` 时传入该范围。"""
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    if rung is None:
        return explorer.progression(pred_hash)
    return explorer.progression(
        pred_hash,
        universe_filter=rung["universe_filter"],
        exit_at_max_days=rung["exit_at_max_days"],
    )


# 某个案例研究不应报告其注册表中的某些阶段数值：要么是该策略导致阶段在结构上没有意义（持有到期的卖出跨式策略没有配置选项，也没有基点成本扫描），
# 要么是旧注册表包含策略重构前已弃用的条目。下方的 `build_backtest_rows` 和 `synthesis_dict` 清理器都会读取此配置，
# 以确保笔记本内的流失漏斗和 JSON 产物不会对同一案例给出不同结果。
_STAGES_NOT_APPLICABLE: dict[str, set[str]] = {
    "sp500_options": {"costs", "risk"},
    "us_firm_characteristics": {"risk"},
    "nasdaq100_microstructure": {"allocation", "costs", "risk"},
}

# `not_applicable_reason` 字段的逐案例说明文字写入 `synthesis_dict`。按（案例、阶段）作为键，
# 这样两个案例即使因不同结构性原因跳过同一阶段，也会显示不同说明。
_STAGE_NA_REASONS: dict[tuple[str, str], str] = {
    ("sp500_options", "allocation"): ("HTM short-straddle has fixed 1/n_roll cohort weighting"),
    ("sp500_options", "costs"): ("option costs use §18.8 bid-ask accounting, not bps sweep"),
    ("sp500_options", "risk"): ("HTM expiration structure sets risk profile"),
    ("us_firm_characteristics", "risk"): (
        "vectorized-engine path; portfolio overlays purged 2026-05-17"
    ),
    ("nasdaq100_microstructure", "allocation"): (
        "carrier is a signal-stage slot strategy; the slot mechanism is the sizing rule"
    ),
    ("nasdaq100_microstructure", "costs"): (
        "timing-corrected broad carrier cost grid deferred to v3.1"
    ),
    ("nasdaq100_microstructure", "risk"): (
        "timing-corrected broad carrier risk grid deferred to v3.1"
    ),
}


def _stage_applicable(cs: str, stage: str) -> bool:
    """如果 `cs` 声明阶段 `stage` 不适用，则返回 False。

    `stage` 必须是
    ``_STAGES_NOT_APPLICABLE`` 中使用的标准标签之一（`allocation`、`costs`、`risk`）。
    本笔记本的调用方始终传入标准字面值。"""
    return stage not in _STAGES_NOT_APPLICABLE.get(cs, set())


# %%
cluster_rows = []
for cs, explorer in explorers.items():
    top = _best_pinned(explorer, cs, "signal", 200)
    if top.is_empty() or top["sharpe"][0] is None:
        continue
    if "family" in top.columns:
        top = top.filter(pl.col("family") != "benchmark")
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    if label_restriction and "label" in top.columns:
        top = top.filter(pl.col("label").is_in(list(label_restriction)))
    top = _apply_rung_restriction(top, cs)
    if top.is_empty() or top["sharpe"][0] is None:
        continue
    rank1 = top["sharpe"][0]
    rank10 = top["sharpe"][9] if top.height >= 10 else None
    spread = (rank1 - rank10) if rank10 is not None else None
    # 排名第一回测的逐折稳定性
    try:
        bt_hash = top["backtest_hash"][0]
        fold_df = explorer.fold_performance(bt_hash)
        if not fold_df.is_empty():
            mean_fold_sh = float(fold_df["sharpe"].mean())
            se_fold_sh = (
                float(fold_df["sharpe"].std(ddof=1) / (fold_df.height**0.5))
                if fold_df.height > 1
                else None
            )
            n_folds_pos = int(fold_df.filter(pl.col("sharpe") > 0).height)
            n_folds = fold_df.height
        else:
            mean_fold_sh, se_fold_sh, n_folds_pos, n_folds = None, None, 0, 0
    except Exception:
        mean_fold_sh, se_fold_sh, n_folds_pos, n_folds = None, None, 0, 0

    cluster_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "cs_id": cs,
            "rank1_sharpe": rank1,
            "rank10_sharpe": rank10,
            "rank1_rank10_spread": spread,
            "mean_per_fold_sharpe": mean_fold_sh,
            "fold_sharpe_se": se_fold_sh,
            "n_folds_pos": n_folds_pos,
            "n_folds": n_folds,
            "n_configs": int(top.height),
        }
    )

cluster_df = pl.DataFrame(cluster_rows)
if not cluster_df.is_empty():
    print("\n=== Rank-1 Cluster Diagnostics (validation) ===")
    print(
        cluster_df.select(
            "case_study",
            "rank1_sharpe",
            "rank10_sharpe",
            "rank1_rank10_spread",
            "mean_per_fold_sharpe",
            "fold_sharpe_se",
            "n_folds_pos",
            "n_folds",
            "n_configs",
        )
    )

# %% [markdown]
# 按一组指标读取此表：（rank1 Sharpe、rank10 Sharpe、spread、fold-SE、folds-positive）。相较于 fold-SE，rank1→rank10 的差距较小，表示分布顶部较厚。folds-positive 接近折总数，表示时间稳定性较强。每个案例研究都可以单独读出这两项信息，而不必将证据压缩为单一标签。

# %% [markdown]
# <a id="overview-table"></a>
#
# ## 概览表
#
# 九个案例研究在资产类别、再平衡频率、资产池规模和成本假设方面各不相同。该表记录了这四项属性，使后续结果能够归因于测量时的设定，而不是生成结果的模型。

# %%
overview_rows = []
for cs, explorer in explorers.items():
    setup = configs.get(cs, {})
    cost_bps = compute_cost_bps(setup)
    universe = setup.get("universe", {})
    # 期货资产池按产品数量而非资产数量计数，
    # 因此 cme_futures 声明的是 `n_products`，其他案例声明的是 `n_assets`。
    # 若只读取后者，该案例研究就会被误报为空资产池。
    n_assets = (
        universe.get("n_assets")
        or universe.get("n_products")
        or len(universe.get("symbols", []))
        or 0
    )
    primary_label = setup.get("labels", {}).get("primary", "")

    families = explorer.compare_families(stage="signal")

    overview_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "cs_id": cs,
            "asset_class": ASSET_CLASS_MAP.get(cs, "unknown"),
            "frequency": FREQ_MAP.get(cs, "daily"),
            "universe": n_assets,
            "primary_label": primary_label,
            "cost_bps": cost_bps,
            "n_model_families": len(families) if not families.is_empty() else 0,
        }
    )

overview_df = pl.DataFrame(overview_rows)
overview_df.select("case_study", "asset_class", "frequency", "universe", "cost_bps")

# %% [markdown]
# 测试集涵盖股票 ETF、加密货币永续合约、日内微观结构、股票及期权、公司特征、外汇、期货、纯期权和广泛的股票面板。上表的 `cost_bps` 列记录每个案例采用的交易成本假设，因此后续结果都可以结合其测量时的成本机制来解读。

# %% [markdown]
# <a id="model-ic-comparison"></a>
#
# ## 模型 IC 比较
#
# 通过 `prediction_metrics` 查询各案例研究中按模型家族汇总的平均 IC。每个单元格显示该家族所有配置在案例主要标签上的平均 IC。

# %%
ic_rows = []
for cs, explorer in explorers.items():
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        continue

    # 按主要标签筛选，使 IC 数值与教材叙述一致
    primary_label = configs.get(cs, {}).get("labels", {}).get("primary", "")

    db = sqlite3.connect(str(db_path))
    # 仅针对主要标签，取各家族中的最高 IC
    # 排除 causal_dml：它估计的是处理效应，而非预测性 IC。
    # 注意：best_ic 和 best_ic_daily 分别独立地对每个家族取最大值，二者可能
    # 来自*不同*的预测。这是有意设计的（“该家族中最高的日度 IC”），而不是
    # “逐折指标最高的模型对应的日度 IC”。
    query = """
        SELECT t.family, MAX(pm.ic_mean) AS best_ic,
               MAX(pm.ic_mean_daily) AS best_ic_daily,
               AVG(pm.ic_mean) AS mean_ic, COUNT(*) AS n_preds
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE p.split != 'holdout'
          AND pm.ic_mean IS NOT NULL
          AND t.family != 'causal_dml'
    """
    params: tuple = ()
    if primary_label:
        query += "      AND t.label = ?\n"
        params = (primary_label,)
    query += "    GROUP BY t.family"

    rows = db.execute(query, params).fetchall()
    db.close()

    for family, best_ic, best_ic_daily, mean_ic, n_preds in rows:
        ic_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "family": family,
                "ic_mean": mean_ic,
                "ic_best": best_ic,
                "ic_best_daily": best_ic_daily,
                "n_predictions": n_preds,
            }
        )

ic_df = pl.DataFrame(ic_rows)

# %%
if not ic_df.is_empty():
    ic_pivot = ic_df.pivot(on="family", index="case_study", values="ic_mean").sort("case_study")
else:
    ic_pivot = pl.DataFrame()

# %% [markdown]
# <a id="mean-ic-by-model-family"></a>
#
# ### 各模型家族的平均 IC

# %%
ic_pivot

# %% [markdown]
# 每个单元格是该模型家族非留出预测集的 `ic_mean` 均值，使用案例研究在 `setup.yaml` 中声明的主要标签；由于 `causal_dml` 的运行并非用于预测，因此予以排除。同一行内的模型家族可以比较，因为整行使用相同标签；不同行之间则不可直接比较，因为每个案例研究声明的主要标签不同，范围从 15 分钟前向收益到 21 天前向收益不等，而且定价的工具也不同。平均 IC 为负表示该标签下的案例研究较难预测，而非该模型家族存在缺陷。§20.3 将此表列为表 20.4；§20.6 讨论期权案例在计入单名执行成本后，原始 IC 如何转化为 Sharpe。

# %% [markdown]
# <a id="backtest-comparison"></a>
#
# ## 回测比较
#
# 跨数据集比较流程结果。每一行在**每个阶段独立**选取 Sharpe 最高的结果，因此某列排名第一的信号可能来自与下一列排名第一的配置不同的模型。


# %%
def build_backtest_rows():
    """根据所有案例研究的 explorer 构建回测比较行。"""
    bt_rows = []
    for cs, explorer in explorers.items():
        summary = explorer.summary()

        # 信号阶段的最佳结果——排除基准家族（如 equal_weight 等），
        # 因为 §20.4 的模型比较针对训练模型，而非被动基准。
        # 同时应用案例标签和资产池筛选限制，使第 20 章排名第一的 sp500_options 结果
        # 与持有到期（HTM）方式一致，并固定到第 3 层级的流动性子集，
        # 即 `strategy_analysis.UNIVERSE_RESTRICTIONS` 中的设置（{"sp500_options": "liquid"}）。
        # 第 2 层级的完整资产池仅用于 §18.8 成本缓解阶梯比较，
        # 不作为部署主干。
        label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
        signal_candidates = _best_pinned(explorer, cs, "signal", 200)
        if not signal_candidates.is_empty() and "family" in signal_candidates.columns:
            signal_candidates = signal_candidates.filter(pl.col("family") != "benchmark")
        if (
            label_restriction
            and "label" in signal_candidates.columns
            and not signal_candidates.is_empty()
        ):
            signal_candidates = signal_candidates.filter(
                pl.col("label").is_in(list(label_restriction))
            )
        signal_candidates = _apply_rung_restriction(signal_candidates, cs)
        best_signal = signal_candidates.head(1)
        signal_sharpe = best_signal["sharpe"][0] if not best_signal.is_empty() else None
        best_source = best_signal["source"][0] if not best_signal.is_empty() else ""

        # 成本/风险计算固定到主干预测。带有层级限制的案例研究（nasdaq 成本可行集）
        # 仅对选定预测报告核心成本/风险指标；全资产池扫描行用于第 18/19 章展示成本如何令策略表现失效，
        # 不得汇总到跨案例比较中。其他案例传入 None（不固定），保持注册表范围内的聚合方式不变。
        carrier_pred = (
            best_signal["prediction_hash"][0]
            if cs in _CLUSTER_RUNG_RESTRICTIONS and not best_signal.is_empty()
            else None
        )

        # 配置阶段的最佳结果（使用相同筛选条件）。若案例研究声明配置阶段不适用
        # （例如持有到期的 sp500_options），注册表中的数值来自已弃用的运行，
        # 因此应报告 None，与下方 synthesis_dict 清理逻辑保持一致。
        if _stage_applicable(cs, "allocation"):
            alloc_candidates = _best_live(explorer, cs, "allocation", 200)
            if not alloc_candidates.is_empty() and "family" in alloc_candidates.columns:
                alloc_candidates = alloc_candidates.filter(pl.col("family") != "benchmark")
            if (
                label_restriction
                and "label" in alloc_candidates.columns
                and not alloc_candidates.is_empty()
            ):
                alloc_candidates = alloc_candidates.filter(
                    pl.col("label").is_in(list(label_restriction))
                )
            alloc_candidates = _apply_rung_restriction(alloc_candidates, cs)
            best_alloc = alloc_candidates.head(1)
            alloc_sharpe = best_alloc["sharpe"][0] if not best_alloc.is_empty() else None
            # 从该行自己的规格中读取生成 `alloc_sharpe` 的配置方法，
            # 确保名称和数值描述同一配置。参见
            # `strategy_analysis.allocation_method_of`。
            best_allocator = allocation_method_of(
                cs, best_alloc["backtest_hash"][0] if not best_alloc.is_empty() else None
            )
        else:
            alloc_sharpe = None
            best_allocator = ""

        # 成本敏感性（受阶段策略限制）
        survives_costs = None
        if _stage_applicable(cs, "costs"):
            cost_df = explorer.cost_sensitivity(prediction_hash=carrier_pred)
            if not cost_df.is_empty():
                zero_cost = cost_df.filter(pl.col("cost_bps") == 0)
                survives_costs = not zero_cost.is_empty() and zero_cost["sharpe"].max() > 0

        # 风险覆盖（受阶段策略限制）
        best_overlay = ""
        managed_sharpe = None
        if _stage_applicable(cs, "risk"):
            risk_df = explorer.risk_impact(prediction_hash=carrier_pred)
            if not risk_df.is_empty():
                # 使用 rank_one，而非仅按一个键排序：从未触发的风险覆盖会得到与基线完全相同的 Sharpe，
                # 因此最高分并列很常见；若只按一个键排序，
                # 下方报告的名称就会由数据框行顺序决定。
                best_risk_row = rank_one(risk_df, by="sharpe", name="risk_name")
                best_overlay = best_risk_row["risk_name"][0]
                managed_sharpe = best_risk_row["sharpe"][0]

        # 主干排名第一预测的 prediction_hash——它标识案例研究报告的配置，直接从 `_canonical_carrier` 读取，
        # 而不是在此处再次排序。图 20.7 和 `05_portfolio_allocation` 都会读取该值；
        # 第 20 章表 20.5–20.7 也引用解析器结果，因此两者必须一致。
        _carrier = _canonical_carrier(cs)
        spine_pred_hash = _carrier["val_prediction_hash"] if _carrier else None

        bt_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "case_study_id": cs,
                "spine_prediction_hash": spine_pred_hash,
                "n_signal": summary.get("signal", 0),
                "n_allocation": summary.get("allocation", 0),
                "n_cost": summary.get("cost_sensitivity", 0),
                "n_risk": summary.get("risk_overlay", 0),
                "best_source": best_source,
                "signal_sharpe": signal_sharpe,
                "best_allocator": best_allocator,
                "alloc_sharpe": alloc_sharpe,
                "survives_costs": survives_costs,
                "best_overlay": best_overlay,
                "managed_sharpe": managed_sharpe,
            }
        )
    return bt_rows


# %%
bt_rows = build_backtest_rows()

# %%
bt_df = pl.DataFrame(bt_rows)
print("\nPipeline Comparison:")
print(
    bt_df.select(
        "case_study",
        "signal_sharpe",
        "alloc_sharpe",
        "survives_costs",
        "managed_sharpe",
    )
)

# %% [markdown]
# 查看上表的基线列，可知有多少案例研究在流程开始时基线阶段 Sharpe 为正，以及哪些不是。每次重建注册表后，计数都可能变化，因此将其放在表中，而不是写死在句子里。
#
# 下方的谱系表按回测执行顺序追踪每项入选预测经过的阶段：基线、配置、风险覆盖，最后是对保留下来的结果应用成本扫描。只有当后续阶段沿用前一阶段的配置时，Sharpe 从一列到下一列的上升才表示该阶段带来的增益；上方配对行指出哪些阶段转换符合这一条件。v3.0 中未将 NASDAQ-100 纳入该比较，因为其经过时序校正的广泛成本和风险网格已推迟到 v3.1。

# %% [markdown]
# <a id="paired-bootstrap-comparison-vs-equal-weight-benchmark"></a>
#
# ## 与等权基准的配对自助法比较
#
# 对每个案例研究，采用与配置簇诊断相同的标签、资产池筛选器和层级限制，将选定的基线阶段回测与其等权基准进行**基于日策略收益的配对平稳区块自助法**比较。区块长度根据 ``setup.yaml.labels.{label}.rebalance_step`` 推导（若不可用，则回退到最优区块大小，且不得小于标签期限）。报告以下指标：
#
# - ``sharpe_diff`` 及其自助法置信区间
# - ``ret_diff``（年化收益差）及其置信区间
# - 日收益差的 ``info_ratio``
# - ``prob_challenger_wins``——挑战策略 Sharpe 高于基准的自助抽样比例
# - ``p_value``——检验 ``sharpe_diff = 0`` 的双侧自助法 p 值
#
# 结果写入 ``backtest_paired_metrics``（每个案例研究各自一份），并汇总到下方的跨数据集表格。区间置信水平由自助法调用设置，采用常用水平。对于所选配置的核心结论而言，这是恰当的不确定性度量单位：即**经历相同市场条件的被动基准与该配置之间的 Sharpe 差**，而非单看 Sharpe。


# %%
def _benchmark_returns_from_artifact(
    cs: str, label: str, period: str = "overall"
) -> tuple[str, pl.DataFrame, str] | None:
    """解析 ``(cs, label)`` 对应的旁路等权基准。

    该基准是由 ``scripts/compute_vectorized_ew_benchmark.py`` 持久化保存的
    日度 MTM 等权参考序列，路径为
    ``case_studies/{cs}/benchmark/{label}.parquet``。每个（cs，label）仅对应一种明确的方法，
    不存在注册表侧的 ``family='benchmark'`` 查询必须消解的资产池/层级/频率歧义。

    ``period`` 选择时间窗口切片（``"overall"`` 或 ``"holdout"``），
    并由 ``load_benchmark_returns`` 应用。分类标签在两个时期都会回退到
    匹配的 ``fwd_ret_*`` 产物。

    返回 ``(synthetic_hash, returns_df, resolved_label)``，其中
    ``synthetic_hash`` 是确定性标识符，可安全用作
    ``backtest_paired_metrics`` 的主键列
    （该表在 ``benchmark_hash`` 上没有外键）。``resolved_label`` 是所加载产物的实际标签，
    通常等于 ``label``；若触发分类标签回退，则等于匹配的
    ``fwd_ret_*`` 标签。若产物不存在，则返回 ``None``。
    """
    df = load_benchmark_returns(cs, label, period=period)
    bench_label = label
    if df.is_empty() or "ew_return" not in df.columns:
        # 回退处理：分类标签（``fwd_class_*``、``fwd_dir_*``、
        # ``fwd_tb_*``、``fwd_carry_*``）与其连续型对应项（``fwd_ret_*``）
        # 使用相同的预测窗口。相同窗口内的等权资产池与标签类型无关，保持一致。
        # 因此，例如将 ``fwd_class_1m`` 映射到 ``fwd_ret_1m``。
        fallback = None
        for prefix in ("fwd_class_", "fwd_dir_", "fwd_tb_", "fwd_carry_"):
            if label.startswith(prefix):
                fallback = "fwd_ret_" + label[len(prefix) :]
                break
        if fallback is None:
            return None
        df = load_benchmark_returns(cs, fallback, period=period)
        if df.is_empty() or "ew_return" not in df.columns:
            return None
        bench_label = fallback
    suffix = "" if period == "overall" else f":{period}"
    bench_hash = f"side_ew:{cs}:{bench_label}{suffix}"
    return (
        bench_hash,
        df.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("ew_return").cast(pl.Float64).alias("ret"),
        ),
        bench_label,
    )


def _aligned_returns(cs: str, h: str) -> pl.DataFrame | None:
    """加载并规范化回测的日收益；返回列为 ``[timestamp, ret]`` 的数据。"""
    parquet = get_case_study_dir(cs) / "run_log" / "backtest" / h / "daily_returns.parquet"
    if not parquet.exists():
        return None
    df = pl.read_parquet(parquet)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    ts_col = next(
        (c for c in ("timestamp", "date", "datetime") if c in df.columns),
        df.columns[0],
    )
    return df.select(
        pl.col(ts_col).cast(pl.Date).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    )


# %%
import numpy as np

from case_studies.utils.uncertainty import (
    SIGNAL_BASELINE_BY_CASE_STUDY,
    STAGE_SEQUENCE,
    compute_independent_diff_uncertainty,
    compute_paired_uncertainty,
    descends_from,
    joint_returns,
)


def _min_paired_n(ppy: int) -> int:
    """配对自助法稳定性所需的最小序列长度，按频率调整。

    约 21 的下限适用于日度频率（约一个月的观测值）。
    月度案例研究（例如 ``us_firm_characteristics``）按设计约有 12 个留出
    观测值，而 ``compute_paired_uncertainty`` 在 n=12 时也能正常运行。
    根据 ``ppy`` 缩放下限，避免月度/周度案例受到
    按日度频率调优的限制。
    """
    if ppy <= 12:  # 月度
        return 6
    if ppy <= 52:  # 周度
        return 12
    return 21  # 日度 / 8h / 日内


# 区分跳过案例和真实失败，避免空的跨数据集汇总
# 与静默崩溃无法区分。
paired_rows: list[dict] = []
paired_skips: list[dict] = []

for cs, explorer in explorers.items():
    # 主选配置是案例研究报告的配置，而非在此重新排序的结果。
    # `_canonical_carrier` 说明了两种顺序为何不同。
    carrier = _canonical_carrier(cs)
    if carrier is None:
        paired_skips.append({"case_study": cs, "reason": "no_selectable_candidates"})
        continue
    leader_hash = carrier["val_backtest_hash"]
    leader_label = carrier["label"]
    if not leader_label:
        paired_skips.append({"case_study": cs, "reason": "no_label_on_leader"})
        continue
    bench_resolution = _benchmark_returns_from_artifact(cs, leader_label)
    if not bench_resolution:
        paired_skips.append(
            {"case_study": cs, "reason": f"no_benchmark_artifact_for_label:{leader_label}"}
        )
        continue
    benchmark_hash, base, resolved_bench_label = bench_resolution

    chal = _aligned_returns(cs, leader_hash)
    if chal is None:
        paired_skips.append({"case_study": cs, "reason": "no_challenger_returns_parquet"})
        continue

    ppy = {"daily": 252, "weekly": 52, "monthly": 12, "8h": 1095}.get(
        FREQ_MAP.get(cs, "daily"), 252
    )
    min_n = _min_paired_n(ppy)
    aligned = chal.join(base, on="timestamp", how="inner", suffix="_b")
    if aligned.height < min_n:
        paired_skips.append(
            {"case_study": cs, "reason": f"insufficient_overlap:n={aligned.height}"}
        )
        continue
    # 策略与基准比较时：主选策略开头连续持平的区间是其首个信号出现前的预热期，
    # 而非实际持仓，因此样本从双方都开始交易时算起。
    c_arr, b_arr = joint_returns(aligned["ret"].to_numpy(), aligned["ret_b"].to_numpy())
    if c_arr.size < min_n:
        paired_skips.append(
            {"case_study": cs, "reason": f"insufficient_after_coerce:n={c_arr.size}"}
        )
        continue
    paired = compute_paired_uncertainty(
        c_arr,
        b_arr,
        periods_per_year=ppy,
        case_study=cs,
        label=leader_label,
        n_boot=2000,
        seed=42,
    )
    if not paired:
        paired_skips.append({"case_study": cs, "reason": "paired_uncertainty_empty"})
        continue

    # 旁路产物基准——在 (cs, label) 维度确定性唯一，不存在资产池/层级歧义，
    # 也不会按最近时间回退。
    benchmark_kind = f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_side_artifact"
    paired_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "label": leader_label,
            "benchmark_label": resolved_bench_label,  # 分类标签回退触发时可能不同于 leader_label
            "sharpe_diff": paired.get("sharpe_diff"),
            "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
            "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
            "ret_diff": paired.get("ret_diff"),
            "info_ratio": paired.get("info_ratio"),
            "p_value": paired.get("p_value"),
            "prob_wins": paired.get("prob_challenger_wins"),
            "block": paired.get("bootstrap_block_length"),
            "n_boot": paired.get("bootstrap_n"),
        }
    )

paired_df = pl.DataFrame(paired_rows)
if not paired_df.is_empty():
    print("\n=== Paired Bootstrap: rank-1 vs equal-weight ===")
    print(
        paired_df.select(
            "case_study",
            "label",
            "benchmark_label",
            "sharpe_diff",
            "sharpe_diff_ci_lo",
            "sharpe_diff_ci_hi",
            "info_ratio",
            "prob_wins",
            "p_value",
        )
    )
else:
    print("\n=== Paired Bootstrap: rank-1 vs equal-weight ===")
    print("No paired-bootstrap rows produced — see skip table below for reasons.")

if paired_skips:
    print("\nSkipped case studies:")
    for s in paired_skips:
        print(f"  - {s['case_study']:<32}  {s['reason']}")

# 明确展示关键不变量：0/N 或全部跳过的结果会直接显示在笔记本输出中，
# 不会再埋在“没有配对自助法数据行”的信息下面。
print(f"\npaired={len(paired_rows)}/{len(explorers)}, skipped={len(paired_skips)}/{len(explorers)}")

# %% [markdown]
# 每一行表示入选挑战策略的年化 Sharpe **减去**等权基准的年化 Sharpe；置信区间来自对日收益差进行的配对平稳区块自助法。信息比率总结超额收益与跟踪误差之比；``prob_wins`` 表示自助重采样中挑战策略胜过基准的比例；``p_value`` 检验 ``H0: sharpe_diff = 0``。若要有把握地声称“模型相较被动基准带来了技能增益”，需要：(i) CI 不包含零；(ii) ``prob_wins`` 接近 1；(iii) ``p_value`` 较小。CI 跨过零并不代表失败——它说明表面上的 Sharpe 差异处于区块自助法抽样误差范围内，应如实报告。

# %% [markdown]
# <a id="paired-metrics--full-coverage-for-strategy-analysis-notebook"></a>
#
# ## 配对指标——完整覆盖策略分析笔记本
#
# 上一部分填充了第一种配对类型，即在整个窗口内将所选基线信号与等权基准比较。策略分析笔记本（各案例研究的策略笔记本）还需要为每个案例研究提供另外五种配对类型，以便在 §2（阶段转换瀑布图）、§6（留出表现衰减及留出集与基准比较）和 §7（基准感知诊断）中展示结果，而无需在笔记本内重新计算自助法。
#
# 配对集合如下：
#
# 1. 所选信号（整体窗口）↔ 等权基准（整体窗口）——已在上文填充
# 2. 所选信号（留出集）↔ 等权基准（留出窗口）
# 3. 留出集上的所选配置 ↔ 验证集上的同一配置（同一谱系表现衰减；由于两个窗口不重叠，按较短长度截断）
# 4–6. 按 ``STAGE_SEQUENCE`` 顺序，对预测实际经过的每个连续阶段转换各做一组配对：配置 ↔ 信号、风险覆盖 ↔ 配置、成本敏感性 ↔ 风险覆盖。未运行某个阶段的案例研究会产生较少配对；若某个阶段未沿用前一阶段的配置，则不会为该转换生成配对——两阶段是独立选择的，其差异不能归因于阶段变化。
#
# 第 3 组配对将两个序列都截断为 ``min(len(val), len(ho))``，以满足 ``compute_paired_uncertainty`` 对等长序列的前置要求。CI 的解读方式是：分别对两个窗口的 Sharpe 进行自助重采样，再计算两者之差；截断信息保存在 ``benchmark_kind`` 值中（``val_rank1_self`` 始终附有截断说明）。所有配对都使用相同的配对平稳区块自助法辅助函数。


# %%
def _full_strategy_spec_from_backtest(db: sqlite3.Connection, bt_hash: str) -> dict | None:
    """从 `bt_hash` 的 spec_json 中提取完整策略规格字典（signal + allocation + risk）。
    若对应记录缺失，或 signal 没有
    `method` 字段，则返回 None。

    回测的完整规格是（signal, allocation, risk）元组。根据完整规格固定
    val→holdout 配对，才能进行同规格比较；若只按 signal 固定，MAX(sharpe) 可能选出
    配置不同（例如 conformal_weighted）或风险覆盖不同的留出
    结果，
    而非验证集排名第一主干对应的完整规格。
    """
    row = db.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (bt_hash,),
    ).fetchone()
    if not row:
        return None
    strat = json.loads(row[0]).get("strategy", {})
    sig = strat.get("signal", {})
    if not sig.get("method"):
        return None
    alloc = strat.get("allocation") or {}
    risk = strat.get("risk") or {}
    return {
        "signal": {
            "method": sig.get("method"),
            "top_k": sig.get("top_k"),
            "percentile": sig.get("percentile"),
        },
        "allocation": {
            "method": alloc.get("method"),
            "top_k": alloc.get("top_k"),
            "long_short": alloc.get("long_short"),
        },
        "risk": {
            "name": risk.get("name"),
        },
    }


def _val_rank1_carrier(cs: str) -> dict | None:
    """返回 ``{'spec', 'prediction_hash'}``，对应 ``cs`` 的验证集排名第一主干。

    同时传递预测哈希和规格，因为留出解析器需要它：列出全部三个阶段
    可固定配置和检查点；若一个案例为同一策略登记了多个检查点，
    不提供预测哈希就会造成歧义，
    从而使解析器拒绝。这个哈希一直可以确定——遍历中已有，
    却把它丢弃了；若在此拒绝处理，案例研究就会
    因缺少上方已有的该值而从面向读者的留出表中消失。

    ``cs`` 的验证集排名第一完整策略规格，是
    跨（signal、allocation、risk_overlay）阶段 Sharpe 最高的验证回测。
    按验证 Sharpe 从高到低遍历候选项，
    直到找到具有相同完整规格的留出回测。

    实现 §20.1 所述的选择规则：
    每个案例的部署留出配置，是三个流程阶段中验证集排名第一的配置，
    并在留出数据上重训；若重训没有在该完整规格下生成可用的
    留出回测（例如预测退化、波动窗口不匹配、资产池筛选拒绝等），
    遍历就按验证 Sharpe 从高到低继续尝试下一候选。
    首个已登记留出回测并且完整
    （signal, allocation, risk）元组一致的验证候选项，
    构成公平可比的主干配对。

    若排名约前 200 的验证候选项中，没有任何一项在该案例的标签/层级限制下找到匹配的
    留出回测，则返回 None。
    """
    explorer = explorers.get(cs)
    if explorer is None:
        return None
    # 字段按解析器的实际排序顺序处理，而非在此重新筛选 `explorer.best` 的拼接结果：
    # 遍历从主干 `_canonical_carrier` 指定的名称开始，
    # 并按与解析器相同的顺序依次回退。保留每一行，不按 prediction_hash 去重，
    # 因为排名第一配置没有匹配留出重训结果时，可能存在同一预测下 Sharpe 较低的变体
    # （采用了不同配置器或风险覆盖）；若去重，就会跳到
    # 另一项预测，而不是接受同一预测的变体
    # 作为公平的一一比较。
    try:
        candidates = selectable_validation_candidates(cs)
    except NoSelectableCandidates:
        # 辅助函数遇到空资产池时会抛出异常，而非返回空值；本遍历的调用方将 `None` 解释为
        # “该案例研究没有留出配对”——这正是手工排序结果为空数据框时的状态。
        # 若资产池中没有符合条件的条目，就表示处于这种状态，
        # 而不应因此停止对其他八个案例的汇总。
        return None
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    db = sqlite3.connect(str(db_path))
    try:
        for candidate in candidates[:200]:
            bt_hash = candidate["backtest_hash"]
            spec = _full_strategy_spec_from_backtest(db, bt_hash)
            if spec is None:
                continue
            # 下方探测会检查当前候选项自身是否有留出结果，因此会匹配
            # 候选项自己的配置和检查点，而不只匹配策略规格。
            #
            # 仅按规格匹配会使遍历停在一个自身检查点没有留出结果的候选项上，
            # 只因为同一规格的兄弟检查点有留出结果。解析器收到该配置后仍找不到对应结果，
            # 而遍历已经停止，所以即使后续候选项有留出结果，
            # 该案例也会被报告为没有留出结果。继续遍历到下一个候选项，
            # 才能完成解析器不再执行的回退，
            # 而不只是禁止解析器进行回退。
            carrier_row = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (candidate["prediction_hash"],),
            ).fetchone()
            if carrier_row is None:
                continue
            spec_clauses, spec_params = _full_strategy_clauses(spec)
            ho_clauses = ["p.split = 'holdout'"] + spec_clauses
            if _retired(cs):
                ho_clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
            ho_params: list[object] = list(spec_params)
            if _retired(cs):
                ho_params.append(json.dumps(sorted(_retired(cs))))
            if label_restriction:
                placeholders = ",".join("?" for _ in label_restriction)
                ho_clauses.append(f"t.label IN ({placeholders})")
                ho_params.extend(sorted(label_restriction))
            if rung is not None:
                ho_clauses.append(
                    "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
                )
                ho_params.append(rung["universe_filter"])
                if rung["exit_at_max_days"] is None:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                    )
                else:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                    )
                    ho_params.append(rung["exit_at_max_days"])
            # 使用 `t.spec_json` 而不是 `1`，且不设 LIMIT：探测必须应用与解析器相同的
            # 资格判断，而该判断无法用 SQL 表达。
            #
            # 根据验证折拟合的模型也可能在留出窗口生成预测，因此仅凭 `p.split = 'holdout'`
            # 且 Sharpe 非空，并不足以认定该行是留出结果。解析器会通过
            # `training_run_fitted_for_the_holdout` 排除这类结果；若探测纳入这些行，遍历就会停在
            # 一个候选项上，而该候选项唯一的留出结果是由验证数据拟合得到的模型生成的。
            # 解析器随后找不到符合条件的结果，因此该案例
            # 会被报告为没有留出结果，
            # 尽管后续候选项存在真实的留出结果。
            probe_rows = db.execute(
                f"""
                SELECT t.spec_json FROM prediction_sets p
                JOIN training_runs t ON p.training_hash = t.training_hash
                JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                     AND b.stage IN ('signal','allocation','risk_overlay','holdout')
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                WHERE {" AND ".join(ho_clauses)}
                  AND t.family = ?
                  AND t.config_name = ?
                  AND t.label = ?
                  AND p.checkpoint_value IS ?
                  AND p.checkpoint_kind IS ?
                  AND bm.sharpe IS NOT NULL
                """,
                ho_params + list(carrier_row),
            ).fetchall()
            row = any(training_run_fitted_for_the_holdout(probe[0]) for probe in probe_rows)
            if row:
                return {"spec": spec, "prediction_hash": candidate["prediction_hash"]}
    finally:
        db.close()
    return None


def _full_strategy_clauses(spec: dict | None) -> tuple[list[str], list[object]]:
    """构建 SQL WHERE 子句和参数，将回测行固定到完整
    策略规格（signal + allocation + risk）。spec 为 None 时返回空列表
    （即不添加限制）。

    按完整规格固定配置，可确保候选留出回测中的 `MAX(sharpe)` 不会选出
    与验证集主干不同的配置器（例如验证排名第一为 score_weighted，却选到 conformal_weighted）
    或不同的风险覆盖规则，
    从而使 val→holdout 配对始终基于完整流程配置进行公平比较，
    而不只是固定信号。
    """
    if not spec:
        return [], []
    clauses: list[str] = []
    params: list[object] = []

    sig = spec.get("signal") or {}
    method = sig.get("method")
    if method is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') = ?")
        params.append(method)
    top_k = sig.get("top_k")
    if top_k is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.top_k') IS NULL")
    else:
        clauses.append("CAST(json_extract(b.spec_json, '$.strategy.signal.top_k') AS INTEGER) = ?")
        params.append(int(top_k))
    pct = sig.get("percentile")
    if pct is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.percentile') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.signal.percentile') AS REAL) = ?"
        )
        params.append(float(pct))

    alloc = spec.get("allocation") or {}
    am = alloc.get("method")
    if am is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') = ?")
        params.append(am)
    ak = alloc.get("top_k")
    if ak is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.top_k') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.top_k') AS INTEGER) = ?"
        )
        params.append(int(ak))
    als = alloc.get("long_short")
    if als is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.long_short') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.long_short') AS INTEGER) = ?"
        )
        params.append(int(bool(als)))

    risk = spec.get("risk") or {}
    risk_name = risk.get("name")
    if risk_name is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') = ?")
        params.append(risk_name)

    return clauses, params


def _holdout_lineage_for(
    cs: str,
    leader_label: str,
    strategy_spec: dict | None = None,
    *,
    prefer_prediction_hash: str | None = None,
) -> dict | None:
    """使用共享解析器，返回该案例研究的留出结果
    ``{backtest_hash, prediction_hash, family, config_name, label}``。

    这曾是查询的另一套实现，并且与
    `populate_paired_metrics` 的实现存在三处同向偏差：它没有
    检查候选项背后的训练运行是否确实针对留出集重训，因此
    根据验证折拟合、在留出窗口评分的模型也会被当作合格结果。
    当有多个候选项时，它使用 `ORDER BY b.backtest_hash LIMIT 1`，
    该排序并不由策略配置决定。它还优先使用验证集的
    `training_hash`，但正确的留出重训不会共享此哈希——重训会注册自己的身份，
    该身份覆盖留出集 CV 区间，因此这种优先顺序只能匹配
    由验证集拟合模型评分的留出结果，而这正是要排除的对象。

    本笔记本和 `populate_paired_metrics` 都会写入 `backtest_paired_metrics`。
    两套重复规则可能导致第 20 章运行以不同谱系覆盖案例研究的配对结果；
    这正是委托统一处理的重要性，不只是为了消除重复代码。

    规格通过预测哈希标识，而非训练哈希，因为它既能固定检查点，
    也能固定配置；一个训练模型会为每个声明的检查点注册一个预测集，
    这些预测集共享相同的策略规格。

    ``leader_label`` 与以前一样未使用：这里返回留出结果自身的标签，
    使调用方可以与匹配的基准配对；若限制为主选项的标签，
    就会悄悄漏掉回退到其他标签的留出结果。
    """
    from case_studies.utils.paired_metrics import _holdout_lineage_for as _shared_lineage_for

    retired = _retired(cs)
    return _shared_lineage_for(
        cs,
        leader_label,
        strategy_spec,
        label_restriction=_CLUSTER_LABEL_RESTRICTIONS.get(cs),
        rung=_CLUSTER_RUNG_RESTRICTIONS.get(cs),
        prefer_prediction_hash=prefer_prediction_hash,
        retired_hashes=retired or None,
    )


def _val_backtest_for_lineage(cs: str, family: str, config_name: str, label: str) -> str | None:
    """返回给定（family、config_name、label）谱系中验证集信号阶段 Sharpe 最高的 backtest_hash，
    若不存在则返回 None。

    供 ``val_rank1_self`` 配对构造使用，以确保留出重训来自回退
    候选项（第 2 名及之后）而非验证集排名第一时，比较仍保持在
    *同一谱系*内。
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.backtest_hash
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage = 'signal'
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE p.split = 'validation'
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
              {scope}
            ORDER BY bm.sharpe DESC NULLS LAST
            LIMIT 1
            """.format(
                scope=(
                    " AND p.prediction_hash NOT IN (SELECT value FROM json_each(?))"
                    if _retired(cs)
                    else ""
                )
            ),
            (family, config_name, label)
            + ((json.dumps(sorted(_retired(cs))),) if _retired(cs) else ()),
        ).fetchone()
    finally:
        db.close()
    return row[0] if row else None


# %%
def _populate_pair(
    cs,
    challenger_hash,
    benchmark_hash,
    benchmark_kind,
    challenger_returns,
    benchmark_returns,
    ppy,
    label,
    *,
    disjoint_windows: bool = False,
    challenger_overlays_baseline: bool = False,
    benchmark_label: str | None = None,
):
    """计算一行配对指标，不修改案例研究的注册表。

    当 ``disjoint_windows=True``（验证集到留出集的衰减）时，两个序列分别在
    各自完整窗口上进行自助抽样，再由这些抽样结果构建差值分布，
    因为两个窗口没有共享时间戳，无法形成可配对的差值序列。
    同理，``info_ratio`` 列会是 NaN。关于该区间涵盖和不涵盖的内容，参见
    :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty`。

    否则，会按时间戳对两个序列进行内连接，并对对齐后的差值序列运行配对平稳
    自助法。

    ``challenger_overlays_baseline`` 指明挑战策略开头的平坦区间代表什么，
    这一点只有调用方知道。若与基准比较，这段时间是挑战策略发出首个信号前的预热期，
    样本从双方都开始交易时计起；若风险覆盖规则与其主干配置比较，
    这段时间表示覆盖规则选择继续持仓，是被衡量的效果，
    因此样本从任一策略开始交易时计起。本笔记本构建的所有配对都属于第一种，
    因此显式传入该含义，而不依赖默认值。参见
    :func:`case_studies.utils.uncertainty.joint_returns`。
    """
    min_n = _min_paired_n(ppy)
    if disjoint_windows:
        c_arr = challenger_returns.sort("timestamp")["ret"].to_numpy()
        b_arr = benchmark_returns.sort("timestamp")["ret"].to_numpy()
        finite_c = np.isfinite(c_arr)
        finite_b = np.isfinite(b_arr)
        c_arr, b_arr = c_arr[finite_c], b_arr[finite_b]
        if c_arr.size < min_n or b_arr.size < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_disjoint:n_c={c_arr.size},n_b={b_arr.size}",
            }
        n_overlap = min(c_arr.size, b_arr.size)
        paired = compute_independent_diff_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
        )
    else:
        aligned = challenger_returns.join(
            benchmark_returns, on="timestamp", how="inner", suffix="_b"
        )
        if aligned.height < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_overlap:n={aligned.height}",
            }
        c_arr = aligned["ret"].to_numpy()
        b_arr = aligned["ret_b"].to_numpy()
        # 在此处计算，并在 `compute_paired_uncertainty` 内只应用一次；该函数会裁剪
        # 传入的数据。若传入已裁剪的配对数据，就会悄悄抵消覆盖规则：
        # 第二次裁剪会使用此函数自身的默认值，因此覆盖规则配对可能会以
        # 基准配对的形状返回且不报错。这与 `paired_metrics._populate_pair` 使用的
        # 安排相同，因为两者都写入此表。
        n_overlap = joint_returns(
            c_arr, b_arr, challenger_overlays_baseline=challenger_overlays_baseline
        )[0].size
        if n_overlap < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_after_coerce:n={n_overlap}",
            }
        paired = compute_paired_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
            challenger_overlays_baseline=challenger_overlays_baseline,
        )

    if not paired:
        return {
            "cs": cs,
            "kind": benchmark_kind,
            "label": label,
            "benchmark_label": benchmark_label if benchmark_label is not None else label,
            "skip": "uncertainty_empty",
        }
    # 对不相交窗口路径，paired 携带 n_c/n_b（各侧强制转换后的样本量）；
    # 使用 min(n_c, n_b)，使 n_overlap 反映自助法实际采用的样本量，
    # 而非填充器在强制转换前计算的最小值。对已配对路径，
    # paired 不含 n_c/n_b，n_overlap 已是 `joint_returns` 之后的长度。
    n_actual = n_overlap
    n_c = paired.get("n_c")
    n_b = paired.get("n_b")
    if n_c is not None and n_b is not None:
        n_actual = int(min(float(n_c), float(n_b)))
    return {
        "cs": cs,
        "kind": benchmark_kind,
        "label": label,
        "benchmark_label": benchmark_label if benchmark_label is not None else label,
        "n_overlap": n_actual,
        "sharpe_diff": paired.get("sharpe_diff"),
        "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
        "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
        "info_ratio": paired.get("info_ratio"),
        "p_value": paired.get("p_value"),
    }


# %%
extra_paired_rows: list[dict] = []
_PAIRED_STAGES = ("signal", "allocation", "risk_overlay")
for cs, explorer in explorers.items():
    # 与主干和上方配对自助法主选项相同的主干配置。留出重训会重放排名第一项的完整策略规格，
    # 因此这里读取跨阶段主干，而不是信号阶段的排名第一项：在加密案例中，信号阶段排名第一的是
    # `quintile_long_short`，而主干的配置方法为 `score_weighted`，作用于 `equal_weight_top_k`；
    # 若使用 `_val_rank1_signal_spec`，
    # 将找不到匹配的留出结果。
    carrier = _canonical_carrier(cs)
    if carrier is None:
        continue
    leader_hash = carrier["val_backtest_hash"]
    leader_phash = carrier["val_prediction_hash"]
    leader_label = carrier["label"]
    if not leader_label:
        continue
    ppy = {"daily": 252, "weekly": 52, "monthly": 12, "8h": 1095}.get(
        FREQ_MAP.get(cs, "daily"), 252
    )

    chal_full = _aligned_returns(cs, leader_hash)
    if chal_full is None:
        continue

    # 配对 2：跨阶段排名第一的留出回测 ↔ 等权基准（留出
    # 窗口）。解析基准时使用留出结果*自身*的标签。留出谱系的模型家族
    # 和标签都可能不同于验证集排名第一项，因为 generate_holdout 的退化回退可能被触发（例如，
    # 加密案例跨阶段排名第一在 signal/allocation/risk_overlay 阶段
    # 使用 fwd_ret_24h，而下一回退候选项使用
    # fwd_ret_8h）。约束到验证集排名第一的完整（signal、allocation、
    # risk）规格，避免把验证集到留出集的衰减与不同的配置器
    # （例如 score_weighted 与 conformal_weighted）、不同
    # 仓位规模参数或不同风险覆盖混为一谈。
    # 最终入选配置由 WALK 决定，规格和预测哈希需作为整体处理，
    # 不能只用 `leader_phash`。如果主选项没有自己的留出结果，遍历会继续寻找后续候选项；
    # 若将主选项哈希与后续候选项的规格组合传入，就会请求一个二者都不匹配的留出结果，
    # 严格固定逻辑会返回 None，而不会悄悄继续回退；这样会使案例研究遗漏已有的回退配置。
    #
    # 这里传入预测哈希，而非训练哈希：它同时固定检查点和配置；正确的留出重训会注册一个新的训练身份，
    # 覆盖留出 CV 区间。若优先使用验证训练哈希，只能匹配由验证拟合模型评分的留出结果。
    # 原先放在此处的查找逻辑——从预测哈希映射到训练哈希，另有自己的连接和错误分支——
    # 已随之移除；解析器现在直接读取所选配置。
    #
    # 与 `query_holdout_rows` 一样，此处会捕获拒绝异常：它只针对某一个案例研究，若让异常向外传播，
    # 循环就会终止并丢弃其他八个案例。随后本笔记本会报告此案例没有留出配对；如果无法证明任何配置
    # 被选中，这就是正确答案，然后流程继续。
    val_rank1 = _val_rank1_carrier(cs)
    val_spec = val_rank1["spec"] if val_rank1 else None
    try:
        ho_lineage = _holdout_lineage_for(
            cs,
            leader_label,
            strategy_spec=val_spec,
            prefer_prediction_hash=val_rank1["prediction_hash"] if val_rank1 else leader_phash,
        )
    except ValueError as exc:
        print(f"[warn] {cs}: no holdout pair, holdout not resolvable: {exc}")
        ho_lineage = None
    ho_hash = ho_lineage["backtest_hash"] if ho_lineage else None
    ho_label = ho_lineage["label"] if ho_lineage else leader_label
    chal_ho = _aligned_returns(cs, ho_hash) if ho_hash else None
    bench_ho_resolved = _benchmark_returns_from_artifact(cs, ho_label, period="holdout")

    if bench_ho_resolved is not None and chal_ho is not None:
        bench_ho_hash, bench_ho_norm, bench_ho_label = bench_ho_resolved
        extra_paired_rows.append(
            _populate_pair(
                cs,
                ho_hash,
                bench_ho_hash,
                f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_holdout_side_artifact",
                chal_ho,
                bench_ho_norm,
                ppy,
                ho_label,
                # 该挑战策略与基准比较，因此留出集开始时的平坦区间是首次信号前的预热期，
                # 而非持仓状态。
                challenger_overlays_baseline=False,
                benchmark_label=bench_ho_label,
            )
        )
    else:
        # 显示被静默跳过的情况，避免下游汇总混淆
        # "no holdout EW pair" 与 "fallback succeeded but bootstrap empty"。
        # 当 us_firm_characteristics 的留出窗口中
        # 分类标签及其
        # fwd_ret_* 回退标签都缺少等权基准产物时，就会出现这种情况。
        # 这是多轴原因分类：若两类输入都缺失，应合并
        # 各项原因，以便审查者看到完整的问题，而非只看到第一个。
        skip_parts: list[str] = []
        if chal_ho is None:
            skip_parts.append("no_holdout_challenger_returns")
        if bench_ho_resolved is None:
            skip_parts.append("no_holdout_benchmark_artifact")
        extra_paired_rows.append(
            {
                "cs": cs,
                "kind": f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_holdout_side_artifact",
                "label": ho_label,
                "benchmark_label": None,
                "skip": "+".join(skip_parts),
            }
        )

    # 配对 3：留出集排名第一 ↔ 同一谱系的验证回测。
    # 当排名第一的重训产生退化预测时，案例研究的留出笔记本可能会从验证集排名第一回退到排名第 K。
    # 发生回退后，
    # 若将留出结果与
    # 不同谱系的验证集排名第一配置比较，衡量的就是跨谱系差异，
    # 而非表现衰减。应始终与
    # 留出谱系自身的验证回测配对，以保留 val_rank1_self 的
    # "同谱系衰减"语义。
    if chal_ho is not None and ho_lineage is not None:
        ho_family = ho_lineage["family"]
        ho_config = ho_lineage["config_name"]
        same_lineage = (
            ho_family == carrier["family"]
            and ho_config == carrier["config_name"]
            and ho_label == leader_label
        )
        if same_lineage:
            val_self_hash = leader_hash
            val_self_returns = chal_full
        else:
            val_self_hash = _val_backtest_for_lineage(cs, ho_family, ho_config, ho_label)
            val_self_returns = _aligned_returns(cs, val_self_hash) if val_self_hash else None
        if val_self_hash is not None and val_self_returns is not None:
            extra_paired_rows.append(
                _populate_pair(
                    cs,
                    ho_hash,
                    val_self_hash,
                    "val_rank1_self",
                    chal_ho,
                    val_self_returns,
                    ppy,
                    ho_label,
                    disjoint_windows=True,
                )
            )

    # 追踪验证集排名第一谱系上的阶段转换。仅对 STAGE_SEQUENCE 中连续且*实际存在*的阶段，
    # 并且仅当后一阶段确实基于前一阶段构建时才进行配对——
    # 这与 `populate_paired_metrics` 使用相同规则，因为两者都会写入此表。
    lineage = explorer.champion_lineage(leader_phash)
    present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
    for prev_stage, this_stage in zip(present, present[1:]):
        kind = f"{prev_stage}_leader"
        prev_entry = lineage[prev_stage]
        this_entry = lineage[this_stage]
        if not descends_from(
            this_entry.get("_strategy", {}), prev_entry.get("_strategy", {}), prev_stage
        ):
            print(
                f"  skip {prev_stage} -> {this_stage}: the {this_stage} leader is not "
                f"built on the {prev_stage} leader"
            )
            continue
        prev_hash = prev_entry["backtest_hash"]
        this_hash = this_entry["backtest_hash"]
        prev_returns = _aligned_returns(cs, prev_hash)
        this_returns = _aligned_returns(cs, this_hash)
        if prev_returns is None or this_returns is None:
            continue
        extra_paired_rows.append(
            _populate_pair(
                cs,
                this_hash,
                prev_hash,
                kind,
                this_returns,
                prev_returns,
                ppy,
                leader_label,
                # `champion_lineage` 会在各阶段独立选择最佳回测，因此
                # 两个相邻条目不一定存在可证明的父子关系，后一项也可能包含真实的预热期。
                # `populate_paired_metrics` 对相同阶段转换也采用相同处理，
                # 因为两者都会写入此表。
                challenger_overlays_baseline=False,
            )
        )

# %%
extra_paired_df = pl.DataFrame(extra_paired_rows)
if extra_paired_df.is_empty():
    print("\n=== Extended Paired-Bootstrap Coverage ===")
    print("No extended paired rows produced.")
else:
    print(
        f"\nextra_paired={len(extra_paired_rows)} rows across "
        f"{extra_paired_df['cs'].n_unique()} case studies"
    )

# %% [markdown]
# <a id="extended-paired-bootstrap-coverage"></a>
#
# ### 扩展配对自助法覆盖

# %%
extra_paired_df

# %% [markdown]
# 按 `benchmark_kind` 汇总可显示各案例研究生成了哪些扩展配对类型。``equal_weight_holdout_side_artifact`` 和 ``val_rank1_self`` 是通用类型（是否有留出结果会影响可用性）；阶段转换配对则取决于各案例研究的流程覆盖情况：每个有后继阶段的阶段各生成一条 ``<stage>_leader``，后继关系按 ``STAGE_SEQUENCE`` 判断；具体包括 ``signal_leader``、``allocation_leader`` 和 ``risk_overlay_leader``。固定在信号阶段的案例研究（例如 ``sp500_options`` 的第 2 层级）不会生成阶段转换行。

# %% [markdown]
# <a id="sharpe-progression"></a>
#
# ## Sharpe 变化轨迹
#
# 对每个案例研究，追踪**最佳信号**的 Sharpe 如何随流程阶段变化。本节沿着一个 `prediction_hash` 追踪配置、成本和风险阶段；后续阶段显示 `null`，表示这些阶段尚未针对该信号运行。

# %%
prog_rows = []
for cs, explorer in explorers.items():
    # 与排名第一的配置簇诊断采用相同的模型家族/标签/资产池筛选条件，
    # 使 Sharpe 变化轨迹图跟踪
    # 本章范围内排名第一的信号，而不是任何执行机制下
    # 恰好 Sharpe 最高的信号。
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    candidates = _best_live(explorer, cs, "signal", 200)
    if not candidates.is_empty() and "family" in candidates.columns:
        candidates = candidates.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in candidates.columns and not candidates.is_empty():
        candidates = candidates.filter(pl.col("label").is_in(list(label_restriction)))
    candidates = _apply_rung_restriction(candidates, cs)
    best_signal = candidates.head(1)
    if best_signal.is_empty():
        continue
    pred_hash = best_signal["prediction_hash"][0]
    # 将 progression() 固定到相同层级，使 sp500_options 的配置/成本/风险行
    # 跟踪第 2 层级谱系，而不是使用相同 prediction_hash、Sharpe 更高的
    # 第 3 层级回测。
    prog = _progression_for(explorer, pred_hash, cs)
    if prog.is_empty():
        continue
    # 将经过范围筛选的 best_signal 作为信号行传入，确保
    # 排名第一的 Sharpe 与配置簇诊断表保持一致。
    _bs = best_signal.row(0, named=True)
    prog_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "stage": "signal",
            "sharpe": _bs["sharpe"],
            "cagr": _bs.get("cagr"),
            "max_drawdown": _bs.get("max_drawdown"),
        }
    )
    for row in prog.filter(pl.col("stage") != "signal").iter_rows(named=True):
        prog_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "stage": row["stage"],
                "sharpe": row["sharpe"],
                "cagr": row.get("cagr"),
                "max_drawdown": row.get("max_drawdown"),
            }
        )

prog_df = pl.DataFrame(prog_rows)
if not prog_df.is_empty():
    prog_pivot = prog_df.pivot(on="stage", index="case_study", values="sharpe").sort("case_study")
else:
    prog_pivot = pl.DataFrame()

# %% [markdown]
# <a id="sharpe-progression-best-prediction-per-cs"></a>
#
# ### Sharpe 变化轨迹（每个案例研究的最佳预测）

# %%
prog_pivot

# %% [markdown]
# 从左到右查看各列，即可了解所选预测哈希经过了哪些阶段，以及轨迹在哪一阶段停止。`null` 表示该哈希未在该阶段测试，并不表示案例研究没有这一阶段。

# %% [markdown]
# <a id="selected-configuration-lineage"></a>
#
# ## 所选配置的谱系
#
# 对每个案例研究，追踪所选验证信号在流程中的*固定*路径：同一预测集经过配置、成本和风险阶段时，Sharpe 如何变化。锁定预测后，每个阶段之间的差异才能归因明确——若 Sharpe 在配置和成本阶段之间变化，变化来自成本，而非上游信号悄悄改变。
#
# 路径依次为：所选信号、该信号下 Sharpe 最高的配置、经过成本检验的版本，以及经过风险管理的版本。

# %%
lineage_rows = []
for cs, explorer in explorers.items():
    # 应用案例研究筛选条件：排除被动基准（equal_weight 等），
    # 将 sp500_options 限制为 ret_to_expiry / HTM 规则，并
    # 将 sp500_options 固定到第 2 层级的全资产池基线，使谱系
    # 跟踪与跨案例配置簇诊断相同的信号。
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    candidates = _best_live(explorer, cs, "signal", 200)
    if not candidates.is_empty() and "family" in candidates.columns:
        candidates = candidates.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in candidates.columns and not candidates.is_empty():
        candidates = candidates.filter(pl.col("label").is_in(list(label_restriction)))
    candidates = _apply_rung_restriction(candidates, cs)
    if candidates.is_empty():
        continue
    best_signal = candidates.head(1)
    pred_hash = best_signal["prediction_hash"][0]
    signal_source = best_signal["source"][0] if "source" in best_signal.columns else ""

    prog = _progression_for(explorer, pred_hash, cs)
    if prog.is_empty():
        continue

    row = {
        "case_study": DISPLAY_NAMES.get(cs, cs),
        "cs_id": cs,
        "pred_hash": pred_hash,
        "signal_source": signal_source,
    }
    stage_order = list(STAGE_SEQUENCE)
    for stage in stage_order:
        if stage == "signal":
            # 直接使用经过范围筛选的 best_signal；progression() 本身不会
            # 应用 universe_filter，因此 sp500_options 中同时在第 2 层级（全资产池）和第 3 层级（高流动性）
            # 运行过回测的预测，若不这样处理，便会显示 Sharpe 更高的第 3 层级结果。
            r = best_signal.row(0, named=True)
            row["signal_sharpe"] = round(r["sharpe"], 3)
            row["signal_max_dd"] = round(r.get("max_drawdown") or 0, 3)
            row["signal_hash"] = r.get("backtest_hash", "")
            continue
        stage_data = prog.filter(pl.col("stage") == stage)
        if not stage_data.is_empty():
            r = stage_data.row(0, named=True)
            row[f"{stage}_sharpe"] = round(r["sharpe"], 3)
            row[f"{stage}_max_dd"] = round(r.get("max_drawdown") or 0, 3)
            row[f"{stage}_hash"] = r.get("backtest_hash", "")
        else:
            row[f"{stage}_sharpe"] = None
            row[f"{stage}_max_dd"] = None
            row[f"{stage}_hash"] = None

    lineage_rows.append(row)

# %%
lineage_df = pl.DataFrame(lineage_rows)
if not lineage_df.is_empty():
    print("\n=== Rank-1 Lineage (locked stage path per CS) ===")
    print(
        lineage_df.select(
            "case_study",
            "signal_source",
            *[f"{stage}_sharpe" for stage in STAGE_SEQUENCE],
        )
    )

# %% [markdown]
# 谱系表展示所选信号的 Sharpe 如何逐阶段变化。后续阶段留空，表示尚未针对该预测哈希运行下游回测；这不代表流程中没有该阶段，只表示该哈希被选中后没有重新运行该阶段。§20.3 将详细说明如何解读这一模式。

# %% [markdown]
# <a id="holdout-integration"></a>
#
# ## 留出集结果集成
#
# 从各案例研究的注册表加载留出集回测结果。这些结果是各案例研究通过自身的 `NN_holdout_predictions` 和 `NN_holdout_backtest` 配对生成并冻结的样本外验证结果，在 `prediction_sets` 中登记为 `split='holdout'`。本章只读取这些结果，不生成它们。


# %%
def _optional_metric(db: sqlite3.Connection, table: str, column: str, alias: str) -> str:
    """若注册表中存在 `table.column`，则选择该列；否则返回同别名的 NULL。

    指标加入前写入的注册表不会包含对应列；查询引用该列会因 `no such column`
    错误而中止，并连带影响其他所有案例研究。先检查 schema 可将旧注册表处理为缺失值，
    而不是让整个运行失败。
    """
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    prefix = {"backtest_metrics": "bm", "prediction_metrics": "pm"}[table]
    return f"{prefix}.{column} AS {alias}" if column in columns else f"NULL AS {alias}"


def query_holdout_rows():
    """从各案例研究的注册表查询留出集回测结果。

    应用与配置簇诊断排名第一选择相同的标签和
    资产池筛选条件，
    使报告的留出结果与规范信号一致。对于 sp500_options，使用第 3 层级重训——
    在半价差最低五分位的流动性子集上持有至到期——
    因为 ``strategy_analysis.UNIVERSE_RESTRICTIONS`` 将该案例限制到
    ``liquid`` 资产池，并在排名第一的选择中排除完整资产池的行。
    第 2 层级的全资产池版本是降级方案，
    保留供 §18.8 逐层分析成本缓解阶梯时使用，
    并非此处的核心结果。
    """
    holdout_rows = []
    for cs in ALL_CASE_STUDIES:
        case_dir = get_case_study_dir(cs)
        db_path = case_dir / "run_log" / "registry.db"
        if not db_path.exists():
            continue

        # 具体选中哪一个留出结果由唯一的解析器决定，这里只读取指标。
        #
        # 这里过去曾自行构建 WHERE 子句，并使用 `ORDER BY b.backtest_hash LIMIT 1`，
        # 该查询的选择依据不受配置约束，还会纳入未针对留出集重训的训练运行。
        # 它也是 `_holdout_lineage_for` 已有规则的另一份副本，
        # 而这两处都会写入同一张面向读者的比较表；若两者不一致，
        # 就会发布一个留出行，而其配对指标来自另一项评估，
        # 从而造成结果不匹配。
        #
        # 拒绝只针对单个案例研究，不会导致整章失败：解析器在多个候选项都满足条件时会报错，
        # 但其他八个案例研究仍有结果可报告。
        # 拒绝原因会打印出来，而不是被吞掉，因为
        # 案例研究悄然缺席留出表会看起来像尚未运行。
        # 没有选定配置本身就是一个答案：对应的结果是没有数据行。
        #
        # 选定配置本身就是答案：只有验证集排名第一的配置可以指定留出结果，
        # 解析器的核心不变量是留出结果不能由其自身结果选出。
        # 若选定配置缺失时回退到未固定的查询，
        # 就会破坏这一原则——它会发布注册表中碰巧存在的任意一个合格留出结果，
        # 这等于让留出结果自行选择了自己。
        # 此表面向读者，因此只能呈现固定选择的结果或空值。
        #
        # 这与上方的配对指标调用方不同：后者回退到 `leader_phash`，
        # 因为已有一个主选项，固定条件会将结果限定到已知谱系。此处标签不受限制（`""`），
        # 因此未固定查询会放宽到最大程度。
        carrier = _val_rank1_carrier(cs)
        if carrier is None:
            print(
                f"[warn] {cs}: no rank-1 validation carrier, so no holdout row - "
                "nothing selected a holdout, and an unpinned query would let one select itself"
            )
            continue
        try:
            lineage = _holdout_lineage_for(
                cs,
                "",
                carrier["spec"],
                prefer_prediction_hash=carrier["prediction_hash"],
            )
        except ValueError as exc:
            print(f"[warn] {cs}: holdout not resolvable, so no holdout row: {exc}")
            continue
        if lineage is None:
            continue
        clauses = ["b.backtest_hash = ?"]
        params: list[object] = [lineage["backtest_hash"]]
        db = sqlite3.connect(str(db_path))
        where_sql = " AND ".join(clauses)

        db.row_factory = sqlite3.Row
        optional = ", ".join(
            [
                _optional_metric(db, "prediction_metrics", "ic_mean_daily", "holdout_ic_daily"),
                _optional_metric(db, "prediction_metrics", "ic_se_hac", "holdout_ic_se_hac"),
                _optional_metric(db, "prediction_metrics", "ic_p_hac", "holdout_ic_p_hac"),
                _optional_metric(db, "prediction_metrics", "ic_ci_lo", "holdout_ic_ci_lo"),
                _optional_metric(db, "prediction_metrics", "ic_ci_hi", "holdout_ic_ci_hi"),
                _optional_metric(db, "backtest_metrics", "sharpe_ci95_lo", "holdout_sharpe_ci_lo"),
                _optional_metric(db, "backtest_metrics", "sharpe_ci95_hi", "holdout_sharpe_ci_hi"),
                _optional_metric(db, "backtest_metrics", "psr_pvalue", "holdout_psr_p"),
            ]
        )
        rows = db.execute(
            f"""
            SELECT t.family, t.config_name, t.label,
                   b.backtest_hash AS holdout_backtest_hash,
                   p.prediction_hash AS holdout_prediction_hash,
                   pm.ic_mean AS holdout_ic,
                   {optional},
                   bm.sharpe AS holdout_sharpe,
                   bm.max_drawdown AS holdout_max_dd,
                   bm.cagr AS holdout_cagr,
                   bm.num_trades AS holdout_num_trades
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN prediction_metrics pm
                ON p.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs b
                ON p.prediction_hash = b.prediction_hash AND b.stage IN ('signal','allocation','risk_overlay','holdout')
            LEFT JOIN backtest_metrics bm
                ON b.backtest_hash = bm.backtest_hash
            WHERE {where_sql}
            ORDER BY b.backtest_hash
            LIMIT 1
            """,
            params,
        ).fetchall()
        db.close()

        for row in rows:
            holdout_rows.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "cs_id": cs,
                    "family": row["family"],
                    "config": row["config_name"],
                    "label": row["label"],
                    "holdout_backtest_hash": row["holdout_backtest_hash"],
                    "holdout_prediction_hash": row["holdout_prediction_hash"],
                    "holdout_ic": row["holdout_ic"],
                    "holdout_ic_daily": row["holdout_ic_daily"],
                    "holdout_ic_se_hac": row["holdout_ic_se_hac"],
                    "holdout_ic_p_hac": row["holdout_ic_p_hac"],
                    "holdout_ic_ci_lo": row["holdout_ic_ci_lo"],
                    "holdout_ic_ci_hi": row["holdout_ic_ci_hi"],
                    "holdout_sharpe": row["holdout_sharpe"],
                    "holdout_sharpe_ci_lo": row["holdout_sharpe_ci_lo"],
                    "holdout_sharpe_ci_hi": row["holdout_sharpe_ci_hi"],
                    "holdout_max_dd": row["holdout_max_dd"],
                    "holdout_cagr": row["holdout_cagr"],
                    "holdout_num_trades": row["holdout_num_trades"],
                    "holdout_psr_p": row["holdout_psr_p"],
                }
            )
    return holdout_rows


# 显式声明 query_holdout_rows 输出的列，使空结果也具有固定结构。
# `pl.DataFrame([])` 是 0x0 的无列数据框；下游笔记本会按这些列名进行选择和连接：
# 没有 schema 的数据框会把“暂时没有案例研究有留出结果”
# 变成后续笔记本中的缺列错误，比原问题更糟。
# 非空路径不变——polars 仍按原有方式从数据行推断类型。
HOLDOUT_SCHEMA = {
    "case_study": pl.String,
    "cs_id": pl.String,
    "family": pl.String,
    "config": pl.String,
    "label": pl.String,
    "holdout_backtest_hash": pl.String,
    "holdout_prediction_hash": pl.String,
    "holdout_ic": pl.Float64,
    "holdout_ic_daily": pl.Float64,
    "holdout_ic_se_hac": pl.Float64,
    "holdout_ic_p_hac": pl.Float64,
    "holdout_ic_ci_lo": pl.Float64,
    "holdout_ic_ci_hi": pl.Float64,
    "holdout_sharpe": pl.Float64,
    "holdout_sharpe_ci_lo": pl.Float64,
    "holdout_sharpe_ci_hi": pl.Float64,
    "holdout_max_dd": pl.Float64,
    "holdout_cagr": pl.Float64,
    "holdout_num_trades": pl.Float64,
    "holdout_psr_p": pl.Float64,
}


# %%
holdout_rows = query_holdout_rows()

# %%
holdout_df = pl.DataFrame(holdout_rows) if holdout_rows else pl.DataFrame(schema=HOLDOUT_SCHEMA)
if not holdout_df.is_empty():
    print(f"\n=== Holdout Results ({len(holdout_df)} entries) ===")
    print(
        holdout_df.select("case_study", "family", "holdout_ic", "holdout_sharpe", "holdout_max_dd")
    )

# %% [markdown]
# 上表汇总了全部留出结果，可用于查看哪些案例研究的 Sharpe 为正、哪些案例研究的 IC 为正。对同一个案例研究，这两列的结果不一定一致，因此两列都要展示。排序准确度和投资组合构建是不同问题：案例研究可能只在其中一个方面表现良好，因为投资组合构建会引入样本外排序准确度无法反映的方差。
#
# **解读优势未延续到留出集的案例。** 如果某案例研究的留出集 Sharpe 和 IC 都为负，而验证集 Sharpe 显著为正，说明模型排序在留出窗口发生了反转。留出评估正是为了能够报告这样的结果；上表还会注明重训时采用的配置。
#
# 每次重建注册表后，这两列的计数都可能变化，因此本节只说明结果形态，具体数量以表格为准。

# %% [markdown]
# <a id="stage-attrition-funnel"></a>
#
# ## 各阶段留存漏斗
#
# 流程的每个阶段分别有多少案例研究通过？
# “预测效果良好”表示 IC 为正；“可交易”表示毛 Sharpe 为正；“计入成本后仍有表现”表示在假定成本下 Sharpe 为正；“风险可接受”表示风险管理后的 Sharpe 为正；“留出集有效”表示留出集 Sharpe 为正。
#
# 各行分别对照 `bt_df` 和 `holdout_df` 进行*独立*计数——案例研究可能出现在 `cost_surviving` 中，却没有出现在 `tradable_gross` 中，因为流程的两个阶段都基于选定的已训练模型运行。NB08 报告的是同一漏斗的*累计*版本（每个门槛统计通过此前所有门槛的子集）；严格统计最终留存数量时请使用 NB08，而本节用于查看章节叙述讨论的各阶段流失情况。

# %%
attrition = {
    "good_predictor": 0,  # IC 为正
    "tradable_gross": 0,  # 信号阶段 Sharpe 为正
    "cost_surviving": 0,  # 成本调整后 Sharpe 为正
    "risk_tolerable": 0,  # 风险管理后 Sharpe 为正
    "holdout_valid": 0,  # 留出集 Sharpe 为正
}

for cs in ALL_CASE_STUDIES:
    display_name = DISPLAY_NAMES.get(cs, cs)

    # 检查 IC
    cs_ic = ic_df.filter(pl.col("case_study") == display_name)
    if not cs_ic.is_empty() and cs_ic["ic_best"].max() > 0:
        attrition["good_predictor"] += 1

    # 检查信号 Sharpe
    cs_bt = bt_df.filter(pl.col("case_study") == display_name)
    if not cs_bt.is_empty():
        sig_sr = cs_bt["signal_sharpe"][0]
        if sig_sr is not None and sig_sr > 0:
            attrition["tradable_gross"] += 1

        # 成本检查（来自 bt_df 的 survives_costs）
        surv = cs_bt["survives_costs"][0] if cs_bt["survives_costs"][0] is not None else False
        if surv:
            attrition["cost_surviving"] += 1

        # 风险检查（来自 bt_df 的 managed_sharpe）
        mgd = cs_bt["managed_sharpe"][0]
        if mgd is not None and mgd > 0:
            attrition["risk_tolerable"] += 1

    # 检查留出集
    cs_ho = (
        holdout_df.filter(pl.col("cs_id") == cs) if not holdout_df.is_empty() else pl.DataFrame()
    )
    if not cs_ho.is_empty():
        ho_sr = cs_ho["holdout_sharpe"][0]
        if ho_sr is not None and ho_sr > 0:
            attrition["holdout_valid"] += 1

print("\n=== Stage Attrition Funnel ===")
total = len(ALL_CASE_STUDIES)
for stage, count in attrition.items():
    bar = "█" * count + "░" * (total - count)
    print(f"  {stage:20s}  {bar}  {count}/{total}")

# %% [markdown]
# 每行都是独立计数：在九个案例研究中，有多少通过了这一项门槛；判断对象是 `bt_df` 和 `holdout_df`，而非通过上方门槛的子集。该行的失败数量等于 9 减去通过数。相邻两行的差值不表示某一门槛剔除了多少案例，因为两项门槛通过的数量可能相同、但失败的是不同案例；也可能某案例出现在较低行却未出现在较高行。累计漏斗见 NB08：每项门槛仅作用于上一项的留存案例，并标明每轮剔除的案例。无论这些计数显示的留出率是多少，它们都没有考虑证据质量；下一节将对此进行说明。

# %% [markdown]
# <a id="measurement-quality-disclosures"></a>
#
# ## 度量质量说明
#
# 我们不为每个案例研究贴上单一可信度标签，而是展示决定所选配置数值可信程度的度量特征：各折 Sharpe 的波动程度、Sharpe 为正的折数、与排名第十配置之间的差距，以及从验证集到留出集的衰减幅度。这些是相互独立的维度；一个案例研究可能逐折离散程度较小，却在留出集上大幅衰减（信号在验证期内时间稳定，但无法泛化），反之亦然。将这些维度压缩为“高置信/暂定/不可靠”，会掩盖读者需要了解的权衡。

# %%
measurement_rows = []
for cs in ALL_CASE_STUDIES:
    display_name = DISPLAY_NAMES.get(cs, cs)
    cluster_row = (
        cluster_df.filter(pl.col("cs_id") == cs) if not cluster_df.is_empty() else pl.DataFrame()
    )
    ho_row = (
        holdout_df.filter(pl.col("cs_id") == cs) if not holdout_df.is_empty() else pl.DataFrame()
    )
    cs_assessment_cluster = cluster_row.to_dicts()[0] if not cluster_row.is_empty() else {}
    cs_assessment_ho = ho_row.to_dicts()[0] if not ho_row.is_empty() else {}

    rank1 = cs_assessment_cluster.get("rank1_sharpe")
    rank10_spread = cs_assessment_cluster.get("rank1_rank10_spread")
    fold_se = cs_assessment_cluster.get("fold_sharpe_se")
    n_folds_pos = cs_assessment_cluster.get("n_folds_pos") or 0
    n_folds = cs_assessment_cluster.get("n_folds") or 0
    ho_sharpe = cs_assessment_ho.get("holdout_sharpe")
    decay = (rank1 - ho_sharpe) if (rank1 is not None and ho_sharpe is not None) else None

    measurement_rows.append(
        {
            "case_study": display_name,
            "cs_id": cs,
            "rank1_val_sharpe": rank1,
            "rank1_rank10_spread": rank10_spread,
            "fold_sharpe_se": fold_se,
            "n_folds_positive": n_folds_pos,
            "n_folds": n_folds,
            "holdout_sharpe": ho_sharpe,
            "validation_holdout_decay": decay,
        }
    )

measurement_df = pl.DataFrame(measurement_rows)
print("\n=== Measurement Quality Disclosures ===")
print(
    measurement_df.select(
        "case_study",
        "rank1_val_sharpe",
        "rank1_rank10_spread",
        "fold_sharpe_se",
        "n_folds_positive",
        "n_folds",
        "holdout_sharpe",
        "validation_holdout_decay",
    )
)

# %% [markdown]
# <a id="variant-analysis"></a>
#
# ## 模型变体分析
#
# 汇总各案例研究信号阶段所有模型变体的 IC、Sharpe 和 Sharpe 为正的变体占比。NB03 使用此表进行详细的跨变体分析。


# %%
def build_variant_rows():
    """收集所有案例研究在信号阶段的模型变体。"""
    variant_rows = []
    for cs, explorer in explorers.items():
        case_dir = get_case_study_dir(cs)
        db_path = case_dir / "run_log" / "registry.db"
        if not db_path.exists():
            continue

        primary_label = configs.get(cs, {}).get("labels", {}).get("primary", "")
        db = sqlite3.connect(str(db_path))
        var_query = """
            SELECT t.family || '/' || t.config_name AS source, t.family,
                   MAX(pm.ic_mean) AS ic,
                   MAX(bm_s.sharpe) AS sharpe
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            LEFT JOIN prediction_metrics pm
                ON p.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs b
                ON p.prediction_hash = b.prediction_hash AND b.stage = 'signal'
            LEFT JOIN backtest_metrics bm_s
                ON b.backtest_hash = bm_s.backtest_hash
            WHERE p.split != 'holdout'
              AND (pm.ic_mean IS NOT NULL OR bm_s.sharpe IS NOT NULL)
              AND t.family != 'causal_dml'
        """
        var_params: tuple = ()
        if primary_label:
            var_query += "      AND t.label = ?\n"
            var_params = (primary_label,)
        var_query += "    GROUP BY t.family, t.config_name"
        rows = db.execute(var_query, var_params).fetchall()
        db.close()

        for source, family, ic_val, sharpe_val in rows:
            variant_rows.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "cs_id": cs,
                    "cadence": FREQ_MAP.get(cs, "unknown"),
                    "source": source or "",
                    "family": family or "",
                    "ic": ic_val,
                    "sharpe": sharpe_val,
                    "positive_sharpe": sharpe_val is not None and sharpe_val > 0,
                }
            )
    return variant_rows


# %% [markdown]
# 这里显式声明数据结构，而不是依赖推断。Polars 会读取前几行来猜测列类型；尚无指标的注册表会提供 `ic` 和 `sharpe` 均为空的行。此类行足够多时，推断结果会变成 Null 列，之后遇到第一个实际浮点数就会报错。显式声明类型后，空注册表只会提供缺失值，而不会破坏数据框。

# %%
variant_rows = build_variant_rows()

# %%
variant_df = pl.DataFrame(
    variant_rows,
    schema={
        "case_study": pl.String,
        "cs_id": pl.String,
        "cadence": pl.String,
        "source": pl.String,
        "family": pl.String,
        "ic": pl.Float64,
        "sharpe": pl.Float64,
        "positive_sharpe": pl.Boolean,
    },
)
print(f"\n=== Variant Analysis: {len(variant_df)} variants ===")
if not variant_df.is_empty():
    print(
        variant_df.group_by("case_study")
        .agg(n=pl.len(), pct_positive=((pl.col("positive_sharpe").sum()) / pl.len() * 100))
        .sort("case_study")
    )

# %% [markdown]
# `pct_positive` 列报告案例研究信号阶段的模型变体中，基线 Sharpe 为正的比例。这反映的是整个变体空间，而非所选配置：案例研究可能所选行表现强劲，但 Sharpe 为正的变体占比很低，反之亦然。
#
# 期权案例研究有一项重要注意事项：这里的 Sharpe 正值比例是在**计入执行成本之前**测量的。§20.6 中持有到期的卖出跨式回测会计入完整的期权买卖价差和佣金，并报告扣除这些成本后仍保持正值的比例。

# %% [markdown]
# <a id="synthesis-json"></a>
#
# ## 综合 JSON
#
# 构建 `all_synthesis.json`，其中包含按案例研究汇总的数据，供笔记本 02–06 和 `generate_figures.py` 使用。所有值都从 `registry.db` 和 `setup.yaml` 查询；没有任何硬编码值。

# %% [markdown]
# 将案例研究固定到其主干预测，可避免所选策略只运行于受限子集时，从完整资产池的行中汇总成本和风险指标；若无法匹配，`build_all_synthesis` 会抛出异常，而非静默汇总。此保护针对的是无法匹配到现存行的固定项，表示该固定项已经过时。如果注册表中完全没有回测，则无行可汇总，也无从判断固定项是否过时；若对其进行固定，就会因一个空注册表而中止九案例汇总。此类案例会保持未固定状态，其成本和风险条目报告为不适用。

# %%
_PINNED_WITH_EVIDENCE = frozenset(
    row["case_study_id"]
    for row in bt_rows
    if row["case_study_id"] in _CLUSTER_RUNG_RESTRICTIONS
    and (row["n_signal"] + row["n_allocation"] + row["n_risk"]) > 0
)

from case_studies.utils.strategy_analysis import build_all_synthesis

synthesis_dict = build_all_synthesis(
    case_studies=ALL_CASE_STUDIES,
    explorers=explorers,
    configs=configs,
    ic_df=ic_df,
    bt_df=bt_df,
    holdout_df=holdout_df,
    assessments={},
    display_names=DISPLAY_NAMES,
    asset_class_map=ASSET_CLASS_MAP,
    freq_map=FREQ_MAP,
    pin_cost_risk_to_spine=_PINNED_WITH_EVIDENCE,
    allow_missing_spine=ALLOW_MISSING_SPINE,
)

# 移除不适用于某案例规范策略的流程阶段。
# 对 HTM 卖出跨式策略 sp500_options 而言，
# 不存在通用配置阶段，因为资本按 1/n_roll
# 在重叠 cohort 中等权分配；也不存在通用 cost_sensitivity
# 阶段，因为 §18.8 阶梯使用期权专属买卖价差核算，而非
# 基点扫描；也不存在通用 risk_overlay 阶段，因为到期
# 结构决定其风险特征。us_firm_characteristics 会跳过
# risk_overlay，因为月度多空面板采用的向量化引擎路径
# 不使用仓位级覆盖规则；组合级覆盖规则则在 2026-05-17
# （`f3d7fa8f`）被清除，此前已诊断出
# 永久停交易导致的零标准差 Sharpe 伪象。原因说明
# 保存在 `_STAGE_NA_REASONS` 中，确保两个案例研究即使
# 因不同原因跳过同一阶段，也能呈现不同说明。
# `_STAGES_NOT_APPLICABLE` 在笔记本顶部只定义一次，
# 并由此处（`synthesis_dict` JSON）和 `build_backtest_rows`（`bt_df`）共同使用，
# 防止同一案例的两个产物出现内容不一致。
for _cs, _stages in _STAGES_NOT_APPLICABLE.items():
    if _cs not in synthesis_dict:
        continue
    _ps = synthesis_dict[_cs].get("pipeline_summary", {})
    if "allocation" in _stages:
        _ps["allocation"] = {
            "best_allocator": None,
            "best_sharpe": None,
            "allocator_comparison": {},
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "allocation")],
        }
    if "costs" in _stages:
        _ps["costs"] = {
            "actual_bps": None,
            "breakeven_bps": None,
            "survives_costs": None,
            "gross_sharpe_at_zero": None,
            "net_sharpe_at_actual": None,
            "capacity_usd_10pct": None,
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "costs")],
        }
    if "risk" in _stages:
        _ps["risk"] = {
            "best_overlay": None,
            "baseline_sharpe": None,
            "managed_sharpe": None,
            "managed_max_dd": None,
            "overlay_sharpe_delta": None,
            "overlay_count": 0,
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "risk")],
        }

print(f"\nBuilt synthesis JSON for {len(synthesis_dict)} case studies")
for cs_id, cs_data in synthesis_dict.items():
    models = cs_data["pipeline_summary"]["models"]
    best_fam = max(models.items(), key=lambda x: x[1].get("ic_mean") or 0) if models else ("", {})
    best_ic = best_fam[1].get("ic_mean", 0) if best_fam[1] else 0
    print(f"  {cs_id}: {len(models)} families, best IC={best_ic}")

# %% [markdown]
# <a id="save-aggregated-dataframes"></a>
#
# ## 保存汇总数据框
#
# 导出以供后续笔记本（02–06）使用。
#
# **子集运行不会写入下列任何文件。** 后续笔记本和本章图表将下方每个路径都视为覆盖全部九个案例研究的完整数据集，因此仅限于一个案例研究的运行会用一份案例的表格替换原先九个案例的表格。子集运行应只负责将配对指标写入该案例自己的注册表，并在此停止。


# %%
def write_chapter_artifacts(
    output_dir: Path,
    frames: dict[str, pl.DataFrame | None],
    documents: dict[str, object],
    *,
    subset: list[str],
) -> list[str]:
    """写入本章范围的产物并返回其名称；若为子集运行，则不写入任何文件。

    ``None`` 数据框表示无需写入；调用方负责决定哪些表可以缺失，
    哪些表即使为空也必须存在。
    """
    if subset:
        print(
            "Subset run over "
            f"{subset}: chapter-wide artifacts left as they are. They cover every case "
            "study, and a subset cannot produce them."
        )
        return []
    written: list[str] = []
    for name, frame in frames.items():
        if frame is None:
            continue
        frame.write_parquet(output_dir / name)
        written.append(name)
    for name, payload in documents.items():
        (output_dir / name).write_text(json.dumps(payload, indent=2))
        written.append(name)
    return written


# `holdout_results.parquet` 和 `measurement_quality.parquet` 即使为空也会写入，
# 这与相邻产物不同。04_signal_to_strategy 和 08_recommendations 都会直接使用
# `pl.read_parquet` 读取；而 08 已区分“该案例研究没有留出行”
# 和“未通过门槛”，因此空表是一种可以报告的状态，而文件缺失会在第五个单元格中触发
# FileNotFoundError。CI 夹具没有为任何案例研究预置留出行，
# 这就是所有留出数据均为空的情形。
saved = write_chapter_artifacts(
    OUTPUT_DIR,
    {
        "overview.parquet": overview_df,
        "ic_comparison.parquet": None if ic_df.is_empty() else ic_df,
        "backtest_comparison.parquet": bt_df,
        "sharpe_progression.parquet": None if prog_df.is_empty() else prog_df,
        "lineage.parquet": None if lineage_df.is_empty() else lineage_df,
        "holdout_results.parquet": holdout_df,
        "rank1_cluster_diagnostics.parquet": None if cluster_df.is_empty() else cluster_df,
        "measurement_quality.parquet": measurement_df,
        "variant_analysis.parquet": None if variant_df.is_empty() else variant_df,
    },
    {
        "stage_attrition.json": {"total": total, "stages": attrition},
        "all_synthesis.json": synthesis_dict,
    },
    subset=CASE_STUDIES,
)

# 使用相对于仓库根目录的路径：绝对路径只适用于运行笔记本的机器，
# 对读者没有帮助。
if saved:
    print(f"\nSaved aggregated data to {OUTPUT_DIR.relative_to(REPO_ROOT)}")
    for name in saved:
        print(f"  {name}: {(OUTPUT_DIR / name).stat().st_size / 1024:.1f} KB")

# %% [markdown]
# <a id="what-the-empty-cells-mean"></a>
#
# ## 空单元格的含义
#
# 上方多张表中，某些案例研究的整行数据为 null。这并不代表策略失败，而是表示当前没有度量结果：这些案例研究正在重建，注册表中尚无回测行，因此汇总流程无数据可读。预测及其 IC 在重建过程中会保留于另一张表 `prediction_metrics` 中；因此，同一案例研究可能在模型家族比较中有 IC，而其下游结果均为 null。下方单元格会明确指出这些案例，而不是让读者从空白模式中自行推测。

# %% tags=["results"]
_empty = [
    row["case_study"]
    for row in bt_rows
    if (row["n_signal"] + row["n_allocation"] + row["n_cost"] + row["n_risk"]) == 0
]
display(
    Markdown(
        f"**{len(_empty)} of {len(bt_rows)} case studies have no registered backtests**: "
        + (", ".join(_empty) if _empty else "none")
        + ". Every backtest-derived column is null for these, and the stage "
        "attrition counts above treat them as not reaching the tradable stage."
    )
)

# %% [markdown]
# <a id="artifacts-produced"></a>
#
# ## 生成的产物
#
# 本笔记本汇总全部 9 个案例研究的注册表状态，生成供笔记本 02–06 和第 20 章图表生成器使用的比较表。所有定量数据均来自各案例研究自己的 `registry.db` 和 `setup.yaml`；没有任何硬编码数据。
#
# - `overview.parquet`：案例研究元数据（资产类别、频率、资产池规模、成本假设、主要标签、模型家族数量）。
# - `ic_comparison.parquet`：每个案例研究中各模型家族排名最高的 IC，用于 §20.3 表 20.4 的模型家族比较，由笔记本 03 和 04 读取。
# - `backtest_comparison.parquet`：每个案例研究在各流程阶段选定配置的 Sharpe / CAGR / 回撤。
# - `sharpe_progression.parquet`：各案例研究的选定配置在每个阶段的 Sharpe。
# - `lineage.parquet`：各案例研究选定配置从信号 → 配置 → 成本 → 风险的阶段路径。
# - `holdout_results.parquet`：各案例研究选定配置的验证集与留出集 Sharpe，用于 §20.1 的验证集到留出集衰减分析。
# - `rank1_cluster_diagnostics.parquet`：每个案例研究排名第一和第十的 Sharpe、二者差距、折标准误以及 Sharpe 为正的折数——这些指标帮助读者判断各项选择的稳定性。该文件名早于当前术语，但因下游笔记本按名称读取，故予以保留。
# - `measurement_quality.parquet`：各案例研究的度量质量说明（折标准误、排名第一至第十的差距、Sharpe 为正的折比例、留出集衰减）——这些是读者评估证据所需的信息，不会被捆绑成单一可信度标签。
# - `variant_analysis.parquet`：各案例研究所有模型变体的 IC、Sharpe 和 Sharpe 为正标记，用于支持 §20.3 对变体空间密度的讨论。
# - `stage_attrition.json`：各流程阶段的漏斗计数。
# - `all_synthesis.json`：汇总各案例研究结果，供下游笔记本使用。
#
# 全文采用度量优先的思路：每个数值都从注册表读取，且其不确定性已知（逐折标准误、排名簇宽度）；下游笔记本会解读这些度量，而不是将它们压缩成类别标签。
#
# **下一步**：使用 [`02_feature_evaluation`](02_feature_evaluation.ipynb) 评估跨案例研究特征，再使用 [`03_signal_quality`](03_signal_quality.ipynb) 分析 IC 格局和模型家族比较。

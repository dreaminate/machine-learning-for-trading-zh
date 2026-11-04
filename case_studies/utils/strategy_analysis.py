"""策略分析图表辅助函数与评估结果写入器。

本模块配合 ``BacktestExplorer`` 使用，为各案例研究的 ``strategy_analysis.py`` 笔记本生成图表和结构化产物。

用法::

    from case_studies.utils.strategy_analysis import (
        plot_sharpe_waterfall,
        plot_concentration_curve,
        plot_equity_drawdown,
        load_holdout_metrics,
        write_strategy_assessment,
        load_strategy_assessment,
    )
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.utils.carrier_pins import CARRIER_PINS
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# 规范 rank-1 解析（应用 LABEL_RESTRICTIONS）
# ---------------------------------------------------------------------------
#
# 每个案例研究中，可作为已登记策略锚点的标签白名单。
# 目前只有 sp500_options 一个条目，限制为 ret_to_expiry，因为
# 四个旧诊断变体（fwd_ret_5d、fwd_ret_10d、fwd_ret_dh_5d、
# fwd_ret_dh_10d）已于 2026-05-17 从扫描和注册表中移除——它们
# 经过向量化回测路径，该路径将其 5d/10d
# 远期收益视为日收益，导致 Sharpe 被夸大（例如 fwd_ret_10d
# allocation Sharpe 约为 6.5），达到不可信的水平。ret_to_expiry 走
# HTM 日频 MTM 群体路径，是此案例研究唯一采用合理成本
# 模型的标签。这是代码树中唯一的定义，
# ``tests/test_carrier_routing_contract.py`` 会读取每个模块以进行检查；已退役的
# ``20_strategy_synthesis/holdout.py`` 曾保留另一份副本，并靠注释要求同步，但两份定义最终发生了偏离。
LABEL_RESTRICTIONS: dict[str, frozenset[str]] = {
    "sp500_options": frozenset({"ret_to_expiry"}),
}


# 每个案例研究的规范样本空间固定项：case_study -> strategy.signal.universe_filter
# 值，决定哪些结果可作为已登记的 rank-1 锚点。sp500_options 只交易
# 流动性子集（half-spread 位于最低五分位），
# 因为全样本往返
# 期权价差会耗尽方差风险溢价收益，
# 因此全样本行不得参与 rank-1
# 选择（全样本仅用于 Ch18 htm_cost_cascade 比较，不能作为实际部署载体）。
# 若没有此固定条件，标准扫描登记的全样本 allocation 回测会按原始 Sharpe 混入 rank-1，
# 并使流动性血缘的留出集失去对应关系。这是唯一的定义；留出集选择会通过
# :func:`selectable_validation_candidates` 应用此条件，而不是
# 重复编写筛选逻辑。
#
# nasdaq100_microstructure 也采用同样安排，只是样本空间不同。其
# ``setup.yaml`` 声明 ``backtest.sweep.universe_filter: cost_feasible``，并在旁边注明：
# "the full-universe variant is NOT a canonical rank-1 / cohort / DSR
# candidate; it lives only in the 17_costs.py full-vs-screened comparison"。过去没有
# 任何逻辑落实这项声明：扫描第二阶段会登记全样本参考组，供
# ``17_costs`` 计算筛选成本；而本解析器仍按原始 Sharpe 将它们与筛选后的
# 行一同排名。此条目使声明从文字变为实际规则。
#
# 2026-09-13 在加入该条件前进行测量：注册表中有 96 条全样本 signal 行，
# 无论是否添加固定条件，rank-1 都是同一行——
# `gbm/default_multiclass` 在 `fwd_dir_15m` 上，属于 Sharpe 为 2.416 的 cost-feasible 槽位配置——
# 因此当前不会改变任何已发布数值。这正是修补缺口的时机，
# 而不是等全样本行胜出并影响章节内容之后再处理。
#
# ``test_declared_canonical_universe_is_pinned`` 会断言声明与固定条件保持一致：
# 若某案例研究声明了该键、却未在此登记，说明其声明没有得到落实。
UNIVERSE_RESTRICTIONS: dict[str, str] = {
    "nasdaq100_microstructure": "cost_feasible",
    "sp500_options": "liquid",
}


# carrier 选择由 ``carrier_pins`` 中的所有者控制，且只使用验证集信息。
# 修正后的 S&P 500 options carrier 是流动性样本空间的
# 跨阶段 rank-1。两个备选分配器行与它的 Sharpe 完全相同，因此
# 确定性平局规则会保留更简单的等权基准 spec。


def _ruined(returns) -> bool:
    """判断该收益路径是否曾使账户权益触及零或更低。"""
    from case_studies.utils.backtest_runner import first_ruin_index

    return first_ruin_index(returns) is not None


def rank_returns_on_common_support(
    returns_by_hash: dict[str, pl.DataFrame], *, periods_per_year: int
) -> pl.DataFrame:
    """将每条收益序列限制在完全相同的共同支持区间后，对回测进行排名。"""
    if not returns_by_hash:
        raise ValueError("No return series supplied for common-support ranking")

    normalized: dict[str, pl.DataFrame] = {}
    common_timestamps: set[Any] | None = None
    for backtest_hash, frame in returns_by_hash.items():
        return_col = next(
            (name for name in ("daily_return", "return", "returns") if name in frame.columns),
            None,
        )
        if "timestamp" not in frame.columns or return_col is None:
            raise ValueError(
                f"{backtest_hash}: expected timestamp plus a return column; got {frame.columns}"
            )
        selected = (
            frame.select("timestamp", pl.col(return_col).alias("daily_return"))
            .with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
            .sort("timestamp")
        )
        if selected["timestamp"].n_unique() != selected.height:
            raise ValueError(f"{backtest_hash}: duplicate timestamps in daily returns")
        normalized[backtest_hash] = selected
        timestamps = set(selected["timestamp"].to_list())
        common_timestamps = (
            timestamps if common_timestamps is None else common_timestamps & timestamps
        )

    if common_timestamps is None or len(common_timestamps) < 2:
        raise ValueError("Backtest candidates have fewer than two common timestamps")

    from case_studies.utils.backtest_runner import compute_portfolio_metrics

    common = sorted(common_timestamps)
    common_frame = pl.DataFrame({"timestamp": common}, schema={"timestamp": pl.Datetime("ns")})
    common_ns = common_frame["timestamp"].cast(pl.Int64).to_list()
    rows: list[dict[str, Any]] = []
    for backtest_hash, frame in normalized.items():
        aligned = frame.join(common_frame, on="timestamp", how="inner").sort("timestamp")
        if aligned["timestamp"].cast(pl.Int64).to_list() != common_ns:
            raise ValueError(f"{backtest_hash}: failed exact common-support alignment")
        metrics = compute_portfolio_metrics(
            aligned["daily_return"].to_numpy(),
            periods_per_year=periods_per_year,
            uncertainty=False,
            trim_leading_zeros=False,
        )
        # 引擎在路径破产时停止，因此按设计不返回 Sharpe：
        # 均值与离散度之比描述的是仍在持续的过程。
        # 候选项仍留在框架中，以便调用方看到它参与了比较，
        # 并排在所有有偿付能力的候选之后。
        #
        # 破产状态要根据*完整*序列判断，
        # 而不是根据共同支持区间的切片。
        # 交集可能在导致账户归零的时段之前结束；
        # 若只保留破产之前的月份，该破产组合就不能参与排名——
        # 否则它可能凭借比较时恰好选取的窗口，
        # 排在 Sharpe 为负、但仍有偿付能力的候选之前。
        #
        # 返回 None 而不是指标中的 NaN：polars 在降序排序时会把 NaN 排在最前面，
        # 这正是此处必须区分二者的情况。
        sharpe = metrics["sharpe"]
        if _ruined(frame["daily_return"].to_numpy()) or (sharpe is not None and math.isnan(sharpe)):
            sharpe = None
        rows.append(
            {
                "backtest_hash": backtest_hash,
                "sharpe": None if sharpe is None else float(sharpe),
                "n_periods": aligned.height,
                "start": common[0],
                "end": common[-1],
            }
        )
    return pl.DataFrame(rows).sort("sharpe", descending=True, nulls_last=True)


def rank_backtests_on_common_support(
    case_study: str, backtest_hashes: list[str], *, periods_per_year: int
) -> pl.DataFrame:
    """读取已登记的收益，并按它们完全相同的时间戳交集进行排名。"""
    from utils.paths import get_case_study_dir

    backtest_root = get_case_study_dir(case_study) / "run_log" / "backtest"
    returns_by_hash: dict[str, pl.DataFrame] = {}
    for backtest_hash in backtest_hashes:
        path = backtest_root / backtest_hash / "daily_returns.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing registered return artifact: {path}")
        returns_by_hash[backtest_hash] = pl.read_parquet(path)
    return rank_returns_on_common_support(returns_by_hash, periods_per_year=periods_per_year)


@dataclass(frozen=True)
class HoldoutSelfBacktest:
    """查找某个验证集运行在留出集上的重放结果。

    ``select_holdout_self_backtest`` 返回哈希或 ``None``；``None`` 对应注册表中的四种不同状态：验证集回测未登记、其预测集未登记、该配置完全没有留出集预测集，
    或者虽有留出集回测，但没有一项重放了验证策略。因此，策略分析笔记本若遇到 ``None`` 就抛出异常，读者仍无法知道具体是哪一种状态。其中最常见的情况——留出阶段尚未
    运行——对按顺序处理笔记本的读者而言是正常状态，不是缺陷。

    ``reason`` 是供渲染页面显示的一句话。它指出查找所针对的验证集运行，使读者能确认查询设置正确，也不会误以为发生了错误。

    ``training_hash`` 是生成返回留出结果的身份标识；之所以保留它，是因为单有哈希无法回答关键问题。查找依据已声明配置和三个后置条件进行匹配，这些条件都不依赖时钟：
    返回哈希表示“注册的留出结果是所请求配置的有效重新拟合”，而不是“该配置在留出集产生时处于 rank-1”。在留出窗口已用完后，候选池仍继续增长时，这两者就会分离。

    具体缺口是：此查找和 `18_holdout_predictions` 都无法表达“该配置存在留出结果，但它由如今无法复现的一代生成”。笔记本会推导本应执行的重新拟合并进行比较；有了这里返回的
    身份，调用方也能执行同样的比较，而不必盲信哈希。

    这里返回的是已登记身份，不是对其作出的判定。判定某一代是否已被替代需要排名，而此查找是在 `resolve_canonical_rank1_lineage` 内调用的；若在此处再解析排名，
    就会递归进入自身。
    """

    backtest_hash: str | None
    reason: str | None = None
    training_hash: str | None = None
    """返回的留出结果所对应的训练身份；未找到结果时为 None。"""

    @property
    def found(self) -> bool:
        return self.backtest_hash is not None


HoldoutRefitStatus = Literal["refit", "not_out_of_sample", "unattributable"]


def holdout_refit_status(training_spec_json: str | None) -> HoldoutRefitStatus:
    """读取训练运行自身的 spec，判断其训练方式。

    此处有三种结果，而非两种；第三种正是新增此函数的原因。判断依据是训练 spec，而不是预测集的 split，因为 split 只说明预测结果落在哪个区间，并不说明模型拟合时看到了什么。
    在验证折上拟合的模型也可以在留出窗口发布预测，而留出集正是为了排除这种错误。

    ``refit``
        运行的 CV 声明了留出折。这属于留出集评估。
    ``not_out_of_sample``
        运行记录了 CV split，且该 split 不是留出集。**这是对记录内容的说明，并非对拟合过程的判定。** 已退役的
        `20_strategy_synthesis/holdout.py::generate_holdout` 于 2026-09-12 删除；它确实在留出折上重新拟合，却将预测登记在*验证集*训练身份下，
        而该身份的 CV 声明为 ``validation``。它写入的行仍留在注册表中，因此返回此状态的行可能是验证集拟合模型在留出窗口发布的预测，也可能是真正的重新拟合结果被登记在错误身份下；
        注册表无法区分二者。无论哪种情况，都不能将其报告为留出集结果；具体属于哪种情况只能由操作人员判断。
    ``unattributable``
        运行没有记录 CV split，因此无法得出任何结论。

    后两种状态都不能单独授权删除数据。这是对此函数需要作出的更正：CV 声明不是留出集，不能证明留出评估从未发生。它们支持的是一项指出具体记录的拒绝判定；此前没有这种处理，
    笔记本只按两值谓词筛选，因此这些行不会出现在拒绝结果中，也不会进入后续流程。
    """
    if not training_spec_json:
        return "unattributable"
    try:
        cv = (json.loads(training_spec_json).get("computation") or {}).get("cv") or {}
    except (TypeError, ValueError):
        return "unattributable"
    split = cv.get("split")
    if split is None:
        return "unattributable"
    return "refit" if split == "holdout" else "not_out_of_sample"


def training_run_fitted_for_the_holdout(training_spec_json: str | None) -> bool:
    """当训练运行自身的 CV 声明了留出折时返回 True。

    这用于区分重新拟合的模型与在验证集拟合、再到后续窗口评分的模型。见 :func:`holdout_refit_status`；此函数是它的二值读取方式：无法证明已重新拟合的运行返回 False，
    这适合作为血缘查找的默认值，却不适合作为删除记录的依据。
    """
    return holdout_refit_status(training_spec_json) == "refit"


def registered_holdout_generations(case_dir: str | Path) -> list[dict[str, Any]]:
    """返回注册表中的所有留出预测集及其 spec 所述信息。

    只保留一份实现。此逻辑曾复制到 `etfs/18_holdout_predictions`、`sp500_options/16_holdout_predictions` 和
    `us_firm_characteristics/15_holdout_predictions`，而副本已经出现分歧：其中两处通过 `registry/maintenance.py` 根据架构推导级联删除，第三处则手动列出子表；
    若注册表中存在 `cohort_metrics.leader_hash` 行，手动列出子表的版本会中止。

    ``status`` 是对每组预测背后的训练运行调用 :func:`holdout_refit_status` 得到的结果。
    ``checkpoint`` 属于身份本身，而非附属信息：一个训练运行会为每个已声明的检查点发布一个预测集，因此在同一窗口中将选择从一个检查点改到另一个检查点，
    就是在评估不同配置。若只用训练哈希标识，就会把它们视为同一代并同时保留。
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            """
            SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value,
                   t.config_name, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.prediction_hash
            """
        ).fetchall()
    return [
        {
            "prediction_hash": prediction_hash,
            "training_hash": training_hash,
            "checkpoint": (checkpoint_kind, checkpoint_value),
            "config_name": config_name,
            "status": holdout_refit_status(training_spec_json),
            "refitted": holdout_refit_status(training_spec_json) == "refit",
        }
        for (
            prediction_hash,
            training_hash,
            checkpoint_kind,
            checkpoint_value,
            config_name,
            training_spec_json,
        ) in rows
    ]


@dataclass(frozen=True)
class HoldoutGenerationsToRetire:
    """留出集运行在其窗口上发现的已登记内容，分为三类。

    关键就在于分开处理。每一类适用的规则都不同；此前的实现只处理第一类——它按 ``refitted`` 筛选已登记代际，因此不是重新拟合的行既不会触发拒绝，
    也不会进入后续删除。没有任何机制负责移除这些行。2026-08-30 手动删除一条过时的 `us_firm_characteristics` 记录时留下的说明就指出了这一点：下一个运行到该阶段的案例研究会遇到同一代际和同样的沉默。
    """

    superseded: tuple[dict[str, Any], ...]
    """在同一窗口上对*不同*配置进行的重新拟合。

    这是第二次留出评估；替换已有评估属于研究决策，而非维护操作：删除记录不能撤销已经观察过结果这一事实。由扫描的负责人决定，这正是笔记本中 ``REPLACE_HOLDOUT`` 开关的用途。
    """

    not_out_of_sample: tuple[dict[str, Any], ...]
    """训练运行记录的 CV 划分不是留出集的行。

    两种不同情形会生成此类记录，而记录无法区分二者。第一种是在验证集上拟合的模型对留出窗口发布预测，即 `29f13165` 修复的问题；这根本不属于留出评估。第二种是真正重新拟合的结果，却被登记在验证训练身份下。这正是已于 2026-09-12 删除的旧函数 `20_strategy_synthesis/holdout.py::generate_holdout` 所做的事：它构建留出折，在该折上训练，随后却把预测登记到 `candidate["training_hash"]`。删除该函数移除了生成这些记录的来源；它已经写入的行仍然存在，因此保留此分类。

    所以，对此分类应拒绝使用，而不是删除。其中的行不能报告为留出结果：第一种情形没有测量任何样本外表现，第二种情形则身份错误。然而，自动删除这些行会在第二种情形下毁掉一次真实评估，而删除依据恰恰是已知无法可靠区分这两种情形的记录。
    """

    unattributable: tuple[dict[str, Any], ...]
    """训练运行没有记录 CV 划分的行，因此无法作出上述任一种判断。

    拒绝使用，且不提供绕过方式：缺少规格不证明该运行没有重新拟合，记录中也没有可据以裁定的信息。
    """


def holdout_generations_to_retire(
    case_dir: str | Path,
    *,
    this_generation: tuple[str, tuple[Any, Any]],
) -> HoldoutGenerationsToRetire:
    """按照各自适用的规则，对已登记在留出窗口上的内容分类。

    ``this_generation`` 是即将登记的运行对应的 ``(training_hash, (checkpoint_kind, checkpoint_value))``；相同的一代就是当前运行，不属于任何待处理类别。
    """
    superseded, not_out_of_sample, unattributable = [], [], []
    for row in registered_holdout_generations(case_dir):
        if (row["training_hash"], row["checkpoint"]) == this_generation:
            continue
        if row["status"] == "refit":
            superseded.append(row)
        elif row["status"] == "not_out_of_sample":
            not_out_of_sample.append(row)
        else:
            unattributable.append(row)
    return HoldoutGenerationsToRetire(
        superseded=tuple(superseded),
        not_out_of_sample=tuple(not_out_of_sample),
        unattributable=tuple(unattributable),
    )


class HoldoutWindowSpent(RuntimeError):
    """拒绝了对该案例研究已报告为未使用的窗口进行第二次评估。"""


def refuse_a_second_look(
    retire: HoldoutGenerationsToRetire,
    *,
    this_configuration: str,
    this_training_hash: str,
    checkpoint: tuple[Any, Any],
    retiring: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    """除非明确指定，否则拒绝对已用尽的留出窗口进行第二次评估。

    默认行为是拒绝，且覆盖例外按代际而非按运行设置。若使用布尔值，设置一次后就会一直生效，防护逻辑会沦为摆设；指定预测集则意味着每次例外都针对一个有人查询过的窗口作出说明。
    ``retiring`` 是操作人员同意退役的预测哈希序列；只有明确列出所有已登记项时，运行才会继续。

    返回待退役的行，供调用方放入渲染结果。若有意执行第二次查看，必须在读者能看到的地方说明，而不只写在启动命令中——否则注册表只会显示一次窗口评估，
    读者无法知道实际评估过两次。

    只有 ``superseded`` 可以通过例外处理。其他两类不能仅凭指定哈希就作出判断：

    * ``unattributable``：训练运行没有记录 CV split，因此无法确认它是否针对留出集重新拟合。指定某个哈希等于声称注册表并未记录的事实。
    * ``not_out_of_sample``：该行可能是验证集拟合模型在此窗口发布的结果，也可能是重新拟合结果被登记在验证集身份下；注册表无法区分二者。对这类记录授权例外，
      并非批准第二次查看，而是批准报告一个可能并非样本外的结果。
    """
    if retire.unattributable:
        raise HoldoutWindowSpent(
            "the holdout window carries prediction sets whose training runs record no CV "
            "split, so whether they were refitted for the holdout cannot be established: "
            + ", ".join(
                f"{row['prediction_hash']} (training {row['training_hash']})"
                for row in retire.unattributable
            )
            + ". Establish what produced them before registering another evaluation on the "
            "same window. This is not what `retiring` is for: naming one of these would "
            "assert something the registry does not record."
        )
    if retire.not_out_of_sample:
        raise HoldoutWindowSpent(
            "the holdout window carries prediction sets whose training runs declare a CV "
            "split other than the holdout: "
            + ", ".join(
                f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
                for row in retire.not_out_of_sample
            )
            + ". Each is either a validation-fitted model published over the window, which "
            "is not an out-of-sample result, or a refit registered under its validation "
            "training identity, and the registry cannot tell those apart. Resolve it "
            "through the registry's own lifecycle, which records that the row was retired."
        )

    registered = {row["prediction_hash"] for row in retire.superseded}
    named = dict.fromkeys(retiring)

    unknown = [hash_ for hash_ in named if hash_ not in registered]
    if unknown:
        raise HoldoutWindowSpent(
            f"the run authorizes retiring {', '.join(unknown)}, which this window does not "
            "carry. An override that names something absent is either aimed at another case "
            "study or has outlived the generation it was written for, and either way it "
            "would sit in the launch line authorizing whatever arrives next. Registered "
            "here: " + (", ".join(sorted(registered)) or "nothing") + "."
        )

    unnamed = [row for row in retire.superseded if row["prediction_hash"] not in named]
    if unnamed:
        kind, value = checkpoint
        raise HoldoutWindowSpent(
            "the holdout window already carries a refit of a different configuration: "
            + ", ".join(
                f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
                for row in unnamed
            )
            + f". This run would evaluate {this_configuration} (training "
            f"{this_training_hash}, checkpoint {kind}={value}) on the same window, which "
            "would be a second configuration measured on a period this case study reports "
            "as unseen. Deleting the earlier rows does not undo having observed their "
            "result - the selection that produced this configuration may have been informed "
            "by the earlier holdout number, and no deletion reaches that. To take the second "
            "look deliberately, name what is being retired: "
            "RETIRE_HOLDOUT_GENERATIONS:json="
            + json.dumps(sorted(row["prediction_hash"] for row in unnamed))
            + ". The run then records it where a reader sees it."
        )
    return retire.superseded


# 留出集重新拟合允许改变的字段仅限于此集合。
# 集合之外的所有字段必须与验证运行一致，因为留出集定义为在较晚窗口重新拟合*同一配置*，
# 而不是另一条碰巧与它同名的运行。
#
#   cv                        重拟合的定义：split、folds、identity、request
#   expected_prediction_keys  根据折结构派生，因此会随 cv 变化
#   input_data_spec           包含折划分及其指纹。其
#                             `artifacts` 仍会通过顶层
#                             `feature_artifacts` 检查；后者是对其内容的重复记录。
#   runtime_identity          运行所处的环境
#   source_identity           执行该运行的笔记本和 commit
#   model.effective_params_by_fold   按折编号索引；重新拟合会重新编号
#
# 此处有意采用拒绝清单而非允许清单：以后新增到 spec 的字段默认也会被比较，
# 因此 spec 扩展时检查会收紧，
# 而不会静默忽略新字段。
# 重拟合可能因折集合之外的原因而不同，
# 例如请求的 CV spec、输入来源和两个身份标记。
# 折派生字段不在此列出；它们来自 `FOLD_DERIVED_FIELDS`，
# 该常量声明了留出集重新拟合必须重新计算的内容。
_REFIT_MAY_CHANGE = frozenset({"cv", "input_data_spec", "runtime_identity", "source_identity"})


def _refit_comparable(training_spec_json: str | None) -> dict | None:
    """将训练 spec 归约为重新拟合必须保留的内容。

    对折派生字段，不手工维护一份需与生成器同步的字段列表，而是读取留出集生成器用来写入这些字段的同一个元组。手工维护的列表中，三项有两项匹配，但还比较了
    `macro_context.resolved_fold_digest`；`_resolved_macro_digest` 会依据 `case.splits` 计算该值，因此正确重新拟合时该字段必然变化。结果是，唯一到达此检查的
    留出运行因为改变了一个本应改变的字段而遭到拒绝。

    比较范围应限于指定子字段，不能扩展到其容器：`macro_context` 下的另外五项是宏观*配置*——`series`、`policy`、`alignment`、
    `availability_lag_days`、`version`。其中任何一项不同，都说明该运行不是此 spec 的重新拟合。
    """
    if not training_spec_json:
        return None
    # 在函数内部导入，因为导入 `case_studies.research` 会加载 workspace，
    # 而本模块也会被一些不打开 Study 的笔记本调用。
    from case_studies.research.holdout import FOLD_DERIVED_FIELDS

    computation = dict(json.loads(training_spec_json).get("computation") or {})
    for key in _REFIT_MAY_CHANGE:
        computation.pop(key, None)
    for container, field in FOLD_DERIVED_FIELDS:
        if container == "computation":
            computation.pop(field, None)
            continue
        nested = dict(computation.get(container) or {})
        if nested:
            nested.pop(field, None)
            computation[container] = nested
    return computation


def is_refit_of(holdout_spec_json: str | None, validation_spec_json: str | None) -> bool:
    """当留出训练运行是对验证运行所用配置的重新拟合时返回 True。

    SQL 查询能筛选 family、配置名称、label 和 checkpoint，但这些字段不足以唯一标识一个配置。它们只是一个*名称*，且名称会跨代际复用：研究特征改变后重新拟合，
    新运行仍会带有与旧运行相同的四个值。目前注册表中的测量结果显示，fx_pairs 有 144 组配置跨越多代特征产物，etfs 有 10 组；因此在这两个案例研究中，仅用粗略
    条件筛选可能返回一个基于研究已不再发布的特征拟合的留出结果，并将其报告为所选载体的结果。

    比较完整 spec 可以弥补这一点。特征产物摘要是识别过时代际的字段，但比较有意不只限于摘要：模型超参数、特征名称、任务和抽样方式都必须一致，因为其中任一项不同，
    留出运行就不是对已选配置的重新拟合。

    若某运行没有记录 spec，则返回 False。无法证明它是重新拟合；留出集血缘查找不应对此作假设。
    """
    holdout = _refit_comparable(holdout_spec_json)
    validation = _refit_comparable(validation_spec_json)
    if holdout is None or validation is None:
        return False
    return holdout == validation


def resolve_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> HoldoutSelfBacktest:
    """查找重放验证策略的留出回测；不存在时说明原因。

    这是 :func:`_resolve_holdout_self_backtest` 的轻量包装：每个“未找到”结果都会先经过 :func:`_refuse_a_selection_disagreement`，因此若调用方所选载体与留出集
    笔记本执行的不同，会明确告知这一点，而不会误称留出评估尚未生成。

    ``labels`` 和 ``admitted`` 表示调用方自己的筛选范围，并会带入诊断逻辑，而不会被丢弃。在预览标签子集或冻结候选集合中选出的 carrier，在其范围内是正确结果；
    若拿它与无限制解析结果比较，就会因它与一个从未提出的问题不一致而拒绝。
    """
    found = _resolve_holdout_self_backtest(case_study, val_backtest_hash)
    if found.backtest_hash is None:
        _refuse_a_selection_disagreement(
            case_study, val_backtest_hash, labels=labels, admitted=admitted
        )
    return found


def _resolve_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
) -> HoldoutSelfBacktest:
    """查找重放验证运行策略的留出回测；无法找到时说明原因。

    此处执行实际查找。调用方会使用 :func:`resolve_holdout_self_backtest`，由后者在每个“未找到”结果中加入筛选不一致诊断。

    这是第 6 节留出集收尾流程的规范 ``val_rank1_self`` 血缘锚点：在留出集预测集上重放验证集 rank-1 策略所生成的留出回测。按策略 spec 匹配，而不在共享
    ``training_hash`` 的候选项中选择留出 Sharpe 最高者，可以防止实验性的旁路分配器干扰查找；尤其是 ``conformal_weighted``，它可能与留出预测集相同，
    但分配器与验证集 rank-1 不同。若没有该保护，留出 Sharpe 偶然较高的分配器变体就会静默取代锚点；而基于规范血缘留出哈希写入的
    ``backtest_paired_metrics`` ``val_rank1_self`` 配对随后便无法找到。

    checkpoint 是模型配置的一部分，因此重放还要固定到验证集预测集自身的 ``checkpoint_value`` 和 ``checkpoint_kind``，以及 ``training_hash``。一个训练模型会为每个
    已声明检查点登记一个预测集，而各检查点的策略 spec 相同；仅凭 ``training_hash`` 会留下多个无法区分的留出候选项。按留出 Sharpe 解决这一歧义——旧查询曾使用
    ``ORDER BY bm.sharpe DESC``——等于依据留出集结果在不同配置间作选择，这是 ``reference/CASE_STUDY_PIPELINE.md`` 第 6 节明确禁止的做法。

    若固定的血缘仍有歧义，则抛出异常，而不擅自选择其中一项。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    with sqlite3.connect(str(db_path)) as db:
        row = db.execute(
            "SELECT prediction_hash, spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (val_backtest_hash,),
        ).fetchone()
        if row is None:
            return HoldoutSelfBacktest(
                None,
                f"the selected validation backtest {val_backtest_hash} is not registered in "
                f"{case_study}'s run log, so there is nothing to look for a holdout replay of",
            )
        val_pred_hash, val_spec_json = row
        val_strategy = json.loads(val_spec_json).get("strategy", {})

        train_row = db.execute(
            """
            SELECT training_hash, checkpoint_value, checkpoint_kind
            FROM prediction_sets WHERE prediction_hash = ?
            """,
            (val_pred_hash,),
        ).fetchone()
        if train_row is None:
            return HoldoutSelfBacktest(
                None,
                f"the selected validation backtest {val_backtest_hash} names prediction set "
                f"{val_pred_hash}, which is not registered, so the configuration to replay "
                "cannot be identified",
            )
        training_hash, checkpoint_value, checkpoint_kind = train_row

        val_train_row = db.execute(
            "SELECT family, config_name, label, spec_json FROM training_runs "
            "WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
        configuration = val_train_row[:3] if val_train_row is not None else None
        val_training_spec_json = val_train_row[3] if val_train_row is not None else None
        if configuration is None:
            return HoldoutSelfBacktest(
                None,
                f"the training run {training_hash} behind validation backtest "
                f"{val_backtest_hash} is not registered, so the configuration to look for a "
                "holdout refit of cannot be named",
            )

        # ``IS`` 是 SQLite 的空值安全相等判断：没有 checkpoint 维度的配置
        # 会在两侧存储 NULL，此时仍必须匹配；若使用 ``=`` 则会将该行排除。
        # 这样才能保留没有 checkpoint 的配置。
        #
        # 连接使用已声明的配置，而非验证集训练哈希。
        # 正确生成的留出预测会带有新的训练身份——
        # 它是同一配置在留出折上重新拟合的结果，
        # 且该身份覆盖 CV 区间——因此若按验证集训练哈希匹配，
        # 只会找到由验证集拟合模型评分的留出结果，
        # 而这正是留出集评估要避免的情况。
        candidates = db.execute(
            """
            SELECT b.backtest_hash, b.spec_json, t.training_hash, t.spec_json
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
              AND p.checkpoint_value IS ?
              AND p.checkpoint_kind IS ?
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
            ORDER BY b.backtest_hash
            """,
            (checkpoint_value, checkpoint_kind, *configuration),
        ).fetchall()

    checkpoint = f"checkpoint {checkpoint_kind}={checkpoint_value}"
    if not candidates:
        return HoldoutSelfBacktest(
            None,
            f"no holdout backtest is registered for the configuration behind validation run "
            f"{val_backtest_hash} ({configuration[0]}/{configuration[1]} on "
            f"{configuration[2]}, {checkpoint}), so the holdout has not been evaluated for "
            "this case study",
        )

    # 需要满足三个条件，而上方 SQL 无法表达其中任何一个。
    # 策略 spec 必须与验证运行相同，才能确保锚点重放的是已选策略，而不是共享留出预测的相邻分配器。
    # 其训练运行必须针对留出集重新拟合：
    # 在验证折上拟合的模型可能在留出窗口发布预测，
    # 若接受该行，就会报告留出集本来要排除的结果。
    # 此外，它还必须是对此 spec 的重新拟合，而不只是对同名配置的重新拟合；
    # 见 `is_refit_of`，该函数会阻止将基于已被替代特征代际拟合的留出结果
    # 报告为 carrier 的结果。
    matched = sorted(
        {
            (bh, holdout_training_hash)
            for bh, spec_json, holdout_training_hash, training_spec_json in candidates
            if json.loads(spec_json).get("strategy", {}) == val_strategy
            and training_run_fitted_for_the_holdout(training_spec_json)
            and is_refit_of(training_spec_json, val_training_spec_json)
        }
    )
    if not matched:
        return HoldoutSelfBacktest(
            None,
            f"{len(candidates)} holdout backtests are registered for "
            f"{configuration[0]}/{configuration[1]} on {configuration[2]} ({checkpoint}), and "
            "none of them replays that run's strategy from a run refitted for the holdout "
            "under the same specification, so the anchor is not a replay of what was "
            "selected",
        )
    if len(matched) > 1:
        raise ValueError(
            f"holdout replay for {val_backtest_hash} is ambiguous: "
            f"{[bh for bh, _ in matched]} are all "
            f"{configuration[0]}/{configuration[1]} on {configuration[2]}, refitted for the "
            f"holdout at {checkpoint}, with one strategy spec"
        )
    backtest_hash, holdout_training_hash = matched[0]
    return HoldoutSelfBacktest(backtest_hash, training_hash=holdout_training_hash)


def _refuse_a_selection_disagreement(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> None:
    """当调用方未能找到留出结果、但另一个 carrier 有该结果时抛出异常。

    若策略分析笔记本直接按候选池中的 Sharpe 列排名，可能会选出与 `resolve_solvent_carrier` 不同的配置。不同配置基于不同长度的可用历史计算 Sharpe，彼此不可直接比较；
    原始排名会奖励评估窗口最宽松的候选项。cme_futures 上的测量（992 条 signal、120 条 allocation、28 条 risk_overlay 回测，2026-08-30 重建）显示：
    原始列选出 latent_factors/sdf（fwd_ret_21d，Sharpe 1.274）；解析器则选出 gbm/leaves_31_mse（fwd_ret_5d，原始 Sharpe 1.236，按共同定价的 1,270 个时段比较后为 1.294）。

    随后出现的问题是静默发生的，读者也因此误读结果。`17_holdout_predictions` 和 `18_holdout_backtest` 都通过 `resolve_solvent_carrier` 解析载体，笔记本于是查找
    自己从未运行过的另一配置的留出重放，得到 None，并打印“尚未生成”；但留出结果其实已经在注册表中。读者因此误以为留出集尚未运行。

    只有这种确切情形才会抛出异常：调用方询问的是一个已登记、但并非规范载体的哈希，而且规范 carrier 确实有重放结果。若案例研究的留出阶段确实尚未运行，则仍像以前一样报告
    “尚未生成”；对按顺序处理笔记本的读者而言，这是正常状态。未登记的哈希仍保留原有回答，这比抛出此异常更有用——运行日志从未见过的哈希是过时常量，不是从候选池选出的
    carrier。若解析器无法作答（例如注册表为空，或案例研究没有 rank-1），则保留原始回答，而不把缺少留出结果变成解析器错误。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    # 只有实际登记的哈希才可能是*选择结果*。
    # 若调用方指定的回测从未出现在运行日志中，
    # `_resolve_holdout_self_backtest` 已会明确说明这一点；
    # 这比本函数的错误更有帮助——该哈希是过时的硬编码值，而不是从候选池选出的 carrier。
    try:
        db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            registered = db.execute(
                "SELECT 1 FROM backtest_runs WHERE backtest_hash = ?", (val_backtest_hash,)
            ).fetchone()
    except sqlite3.Error:
        return
    if registered is None:
        return

    try:
        canonical = resolve_canonical_rank1_lineage(case_study, admitted=admitted, labels=labels)
    except Exception:  # noqa: BLE001 - this diagnoses; it must never replace the real answer
        return
    canonical_hash = canonical.get("val_backtest_hash")
    if not canonical_hash or canonical_hash == val_backtest_hash:
        return
    if canonical.get("holdout_backtest_hash") is None:
        return
    raise RuntimeError(
        f"{case_study}: no holdout replays validation backtest {val_backtest_hash}, but "
        f"{canonical['holdout_backtest_hash']} replays {canonical_hash} - "
        f"{canonical.get('family')}/{canonical.get('config_name')} on "
        f"{canonical.get('label')}, which is what `resolve_solvent_carrier` selects and what "
        "the holdout notebooks ran. This is a selection disagreement, not a missing holdout: "
        "the caller ranked its own pool and chose a different carrier. Resolve the carrier "
        "through `resolve_solvent_carrier`, which re-ranks candidates on exact common "
        "timestamp support and applies LABEL_RESTRICTIONS, UNIVERSE_RESTRICTIONS and "
        "CARRIER_PINS."
    )


def select_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
    *,
    labels: Sequence[str] | None = None,
    admitted: frozenset[str] | None = None,
) -> str | None:
    """返回留出重放的哈希；匹配结果并非恰好一个时返回 ``None``。

    此函数供只需要哈希的调用方使用。若笔记本还要向读者说明缺少什么，应使用会同时返回原因的 ``resolve_holdout_self_backtest``。
    """
    return resolve_holdout_self_backtest(
        case_study, val_backtest_hash, labels=labels, admitted=admitted
    ).backtest_hash


class NoSelectableCandidates(RuntimeError):
    """该案例研究当前没有发布可供选择的配置。

    `selectable_validation_candidates` 因候选池为空而拒绝时都会抛出此类型；因此，只想确认是否存在可选配置的调用方可以直接回答“否”，而不必吞掉无关错误。此类继承
    ``RuntimeError``，因为此类型创建前选择器抛出的就是该异常；所有只报告拒绝、而不针对异常分支处理的调用方仍可继续工作。

    `has_holdout_predictions` 是需要区分该状态的调用方：它报告当前 top-N 是否已有留出预测；已初始化的注册表中暂时没有合格验证回测是合理的“尚未运行”，不是错误。
    该调用方过去捕获 `ValueError`，即它自行构造的候选池曾抛出的异常；改用规范选择器后，异常类型也随之改变。引发该问题的调用方是
    `20_strategy_synthesis/00_holdout_predictions.py`：该笔记本将调用放在生成循环的异常处理器之外，因此一个尚未运行的案例研究会中断其后的所有案例研究。
    该笔记本已随第 20 章其他留出生成逻辑一并退役；保留这种区分，是因为“尚未运行”无论在哪里被读取，都不应被报告成失败。
    """


SELECTION_STAGES: tuple[str, ...] = ("signal", "allocation", "risk_overlay")
"""选择配置所依据的候选池。

``reference/CASE_STUDY_PIPELINE.md`` 第 5 节规定：所选配置必须是这三个阶段中验证回测 Sharpe 最高的配置。``cost_sensitivity`` 属于扰动分析，并非备选策略，因此被排除；``benchmark`` 模型族另在下方排除。
"""


def selectable_validation_candidates(
    case_study: str,
    *,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """返回该案例研究可供选择的所有验证集回测，并按 Sharpe 从高到低排列。

    这里只保留一份实现，因为留出选择过去有两套逻辑。已退役的 ``20_strategy_synthesis/holdout.py::select_best_models`` 会按阶段通过
    ``BacktestExplorer.best`` 构建自己的候选池，而此函数的调用方则用 SQL 构建候选池；两者仅靠注释维系。它们使用的资格条件不同——前者只在预测一侧检查成员关系，
    此处则在连接两侧都排除已退役项——排序规则也不同，因此同一留出用途可能得到不同配置。2026-09-07 在 ``fx_pairs`` 上测量：``fwd_ret_21d`` 的
    ``deep_learning/tcn`` 有两条回测并列，Sharpe 均为 0.2639142245820113；``select_best_models`` 返回 ``9402978117e9``，而此路径返回
    ``56070f34dff1``。模型相同、策略 spec 不同；留出集会精确重放对应的 spec。

    资格条件按以下顺序应用：

    * 阶段候选池（:data:`SELECTION_STAGES`）中 ``split='validation'``、Sharpe 非空、``family != 'benchmark'``，且预测集未退化的记录；
    * ``LABEL_RESTRICTIONS`` 与 ``UNIVERSE_RESTRICTIONS``；若该案例负责人记录了 ``CARRIER_PINS``，则采用该固定项，并完全取代排名；
    * ``families`` 和 ``labels``：调用方自身的缩窄条件。``labels`` 会替代已声明限制，而不是与之叠加，因此预览缩小候选池后会在缩小后的池中解析；
    * **发布状态**：某身份只有在其生产方当前发布的样本群体仍列出该身份时才可选择；分别按成员种类检查连接的两侧。
    * **扫描拒绝项**：扫描曾测量并剔除的预测集，因为它覆盖的横截面少于特征面板提供的范围。此处读取注册表而不重新计算，因为这项检查的成本与扫描启动成本相当；
      两处实现同一规则，正是解析器曾采用较宽松规则的原因。没有记录不代表通过：扫描尚未测量的成员没有记录，并保持原状。

    发布状态询问的是成员关系，而非排除关系；两者对应的集合不同。若某预测从未被任何样本群体列出，就没有发布者能将它退役，因此排除集合会允许它，而成员集合不会；
    这正是案例研究从未发布的实验结果进入排名的方式。:func:`published_members_at` 已经扣除了退役成员，因此成员关系检查不会更宽松；若注册表没有声明某种成员类别的样本群体，该函数返回 ``None``，
    且该类别不构成限制。这是测试夹具或该机制引入前所写注册表的状态。

    若提供 ``admitted``，此处会应用该限制，而非等选出 winner 后再检查。见 :func:`resolve_canonical_rank1_lineage`；其共同支持集重排名由整个候选池决定，
    而不仅由最终胜出的行决定。

    每个候选项都是一个字典，包含 ``backtest_hash``、``prediction_hash``、``stage``、``training_hash``、``family``、``config_name``、``label``、``sharpe`` 和
    ``spec_json``。排序顺序为 Sharpe 降序、仅包含 signal 的 spec 优先于带 allocation 区块的 spec，最后按 ``backtest_hash`` 升序；该顺序完整且确定，因此两个调用方
    对同一注册表排名不会出现分歧。
    """
    import sqlite3

    from case_studies.research.population import published_members_at
    from case_studies.utils.notebook_contracts import (
        predictions_the_sweep_refused,
    )
    from utils.paths import get_case_study_dir

    case_dir = get_case_study_dir(case_study)
    db_path = case_dir / "run_log" / "registry.db"
    label_filter = tuple(labels) if labels is not None else LABEL_RESTRICTIONS.get(case_study)
    universe_pin = UNIVERSE_RESTRICTIONS.get(case_study)
    carrier_pin = CARRIER_PINS.get(case_study)
    columns = (
        "backtest_hash",
        "prediction_hash",
        "stage",
        "training_hash",
        "family",
        "config_name",
        "label",
        "sharpe",
        "spec_json",
    )

    base_select = """
        SELECT b.backtest_hash, b.prediction_hash, b.stage,
               t.training_hash, t.family, t.config_name, t.label,
               bm.sharpe, b.spec_json
        FROM backtest_runs b
        JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
        JOIN training_runs t ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
    """
    # Sharpe 若基于比其他候选更少的决策日期计算，就描述了不同样本，不能与其他候选比较，
    # 也不应放在一起排名（`reference/CASE_STUDY_PIPELINE.md` 第 10 节）。`select_best_models` 会
    # 通过 `BacktestExplorer.best` 应用该条件，而此解析器过去没有；
    # 这又造成两边候选池不一致。
    # 合并后的路径取两边中较严格的条件，
    # 而不是沿用恰好使用较短区间的一边。2026-09-07 对全部九个生产注册表测量：
    # etfs 中 2,038 条排名行有 18 条被移除，其他注册表均无变化，
    # 且 rank-1 未发生变化。
    #
    # 没有沿用 explorer 的另一个门槛 `num_trades > 0`。
    # 它不属于选择规则——平坦区间是收益为零的观测，而不是放弃交易——
    # 而且在九个注册表中的任何一个都不会移除记录。
    #
    # 最大值只在已发布的样本群体内计算，而不是跨整张表；这一区别并非表面差异。
    # 该条件保留 `ic_n_days` 等于其 `(split, family, label)` 组合最大值的行。
    # 若某个已退役预测覆盖了更长窗口，它就会决定该最大值，
    # 同一 family 和 label 下的所有有效行都会低于该值，进而被查询剔除。
    # 事后再按发布状态筛选无法把它们找回来——它们根本没有从数据库中取出。
    # `BacktestExplorer.best` 正是因此传入样本群体；
    # 合并两个选择器时若漏掉它，
    # 就会在唯一一个折数因重新拟合而变化的案例研究中引入回归。
    published_predictions = published_members_at(case_dir, member_kind="prediction")
    if published_predictions is not None and not published_predictions:
        raise NoSelectableCandidates(
            f"{case_study} declares prediction populations and publishes no prediction "
            "identities, so there is nothing it may select. Re-run the stage that publishes "
            "them rather than ranking over an empty population."
        )
    coverage_params: tuple = ()
    if published_predictions is None:
        coverage_bar = full_coverage_prediction_sql("p", "t", "pm")
    else:
        coverage_bar = full_coverage_prediction_sql(
            "p", "t", "pm", population_subquery="SELECT value FROM json_each(?)"
        )
        coverage_params = (json.dumps(sorted(published_predictions)),)

    if carrier_pin:
        # 文档声明的先验 carrier 固定项：直接解析到固定的验证集回测，
        # 而不是跨阶段 Sharpe 最大的 rank-1。
        # 由负责人控制的固定项是在验证阶段作出的选择；当前血缘的
        # carrier 判定会推迟到所有模型生成流程完成后再进行。
        val_sql = base_select + (
            " WHERE b.backtest_hash LIKE ?"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            + degenerate_prediction_sql("p.prediction_hash")
            + coverage_bar
            + " ORDER BY bm.sharpe DESC, b.backtest_hash ASC"
        )
        params: tuple = (carrier_pin + "%",) + coverage_params
    else:
        stages = ",".join("?" for _ in SELECTION_STAGES)
        val_sql = base_select + (
            f" WHERE b.stage IN ({stages})"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            " AND t.family != 'benchmark'"
            + degenerate_prediction_sql("p.prediction_hash")
            + coverage_bar
        )
        params = tuple(SELECTION_STAGES) + coverage_params
        if label_filter:
            placeholders = ",".join("?" for _ in label_filter)
            val_sql += f" AND t.label IN ({placeholders})"
            params += tuple(label_filter)
        if families:
            placeholders = ",".join("?" for _ in families)
            val_sql += f" AND t.family IN ({placeholders})"
            params += tuple(families)
        if universe_pin:
            val_sql += " AND json_extract(b.spec_json, '$.strategy.signal.universe_filter') = ?"
            params += (universe_pin,)
        # 平局处理：Sharpe 完全相同的行中，
        # 例如等权基准选择与经济含义相同的
        # equal_weight allocation 阶段重跑结果，它们共享同一预测集），优先选择
        # 仅含 signal、没有 allocation 区块的 spec。
        # 留出集会重放该 spec，因而规范血缘与其留出结果可以保持配对。
        # 最后使用 ``backtest_hash`` 作为排序键，确保顺序确定。
        val_sql += (
            " ORDER BY bm.sharpe DESC,"
            " (json_extract(b.spec_json, '$.strategy.allocation') IS NULL) DESC,"
            " b.backtest_hash ASC"
        )

    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(val_sql, params).fetchall()
    finally:
        db.close()
    candidates = [dict(zip(columns, row, strict=True)) for row in rows]

    # 被替代的一代仍然完整，在其架构版本下仍标记为 `current`，也仍参与排名。
    # `identity_status` 表示注册表能够识别该行；它并不说明生产方是否仍发布该行，
    # 后者记录在样本群体血缘中。
    # 若缺少此筛选，载体可能解析自已退役的一代——
    # fx_pairs 上曾测得此情况：重建 allocation 阶段后，
    # 已退役的 conformal-v2 回测仍排名第一，
    # 导致所有下游笔记本都因无法复现而拒绝它，
    # 而没有选择当前生效的一代。
    #
    # 连接两侧都要检查，因为已退役代际可能从任一侧进入排名。
    # 回测侧显而易见；容易漏掉的是预测侧：重新拟合若没有改变任何数值——例如重新标注、换键，
    # 或重跑但复现了原始输入——会用新身份发布逐值完全相同的预测，
    # 因此新旧行的 Sharpe 精确到最后一位都相同。
    # 发生完全并列时，ORDER BY 会任意返回一行；实测发现它曾返回已退役行。
    # 对 sp500_equity_option_analytics 的测量中，有三项候选的 Sharpe 都是 1.965796084396144；
    # 解析器选中了一条来自已被替代代际的训练运行，
    # 之后还在该运行上登记了完整的 17 点成本曲线。
    #
    # 应记住的问题模式是：只要重新拟合没有改变任何内容，就会按构造产生并列；
    # 因而任何曾替代样本群体的路径都有风险。
    # 没有并列时缺陷不可见，出现并列时则会静默地产生错误结果，
    # 这正是它长期留存的原因。
    #
    # 两种成员类别都要按各自的名称询问，而不是全局询问。
    # 直觉上似乎等价的“曾被某处退役，且未被任何当前群体列出”并不成立：
    # 同一身份可以合法地列在多个名称下，
    # 而缩窄或预览运行会永久保留自己的冻结快照。
    ranked = len(candidates)
    published_backtests = published_members_at(case_dir, member_kind="backtest")
    if published_backtests is not None and not published_backtests:
        raise NoSelectableCandidates(
            f"{case_study} declares backtest populations and publishes no backtest "
            "identities, so there is nothing it may select. Re-run the stage that publishes "
            "them rather than ranking over an empty population."
        )
    for key, published in (
        ("backtest_hash", published_backtests),
        ("prediction_hash", published_predictions),
    ):
        if published is None:
            continue
        candidates = [row for row in candidates if row[key] in published]

    # 读取扫描实际测量并拒绝的候选项。上方的 `full_coverage_prediction_sql` 是此查询能够表达的门槛，
    # 它统计决策日期：若某模型族每天都覆盖一半样本空间，其日期数仍会并列，
    # 并与覆盖全部样本空间的模型族一同排名。
    # 扫描会按实际提供的特征面板核算每个成员，剔除未达标者；
    # 在记录扫描结论之前，这两条规则并不一致，解析器采用了较宽松的一条。
    # 2026-09-13 在 nasdaq100_microstructure 上测得，固定标签后
    # carrier 是一个覆盖率为 67.4%、IC 为 -0.00125 的预测集，
    # 而扫描早已停止对它进行回测。
    #
    # 此处只剔除扫描明确记录为覆盖不足的成员。扫描从未测量过的成员没有记录，会保持原状；
    # 因此在这项记录机制出现前已执行过扫描的注册表会保留当前候选池，
    # 而且该筛选本身永远不会清空候选池。
    refused = predictions_the_sweep_refused(case_dir)
    if refused:
        before_refusals = len(candidates)
        candidates = [row for row in candidates if row["prediction_hash"] not in refused]
        if before_refusals and not candidates:
            named = "; ".join(
                f"{member} {reason.splitlines()[0]}" for member, reason in sorted(refused.items())
            )
            raise NoSelectableCandidates(
                f"Every one of the {before_refusals} live validation backtests for "
                f"{case_study} stands on a prediction set the sweep measured and dropped for "
                f"covering less than the cross-section its feature panels offered it: {named}. "
                "Selecting one of these would carry the case study on a prediction the sweep "
                "will not backtest. Re-run the fitting stages rather than ranking them."
            )

    if admitted is not None:
        admitted_before = len(candidates)
        candidates = [row for row in candidates if row["backtest_hash"] in admitted]
        if admitted_before and not candidates:
            raise NoSelectableCandidates(
                f"None of the {admitted_before} live validation backtests for {case_study} "
                f"is among the {len(admitted)} the frozen candidate set admits. The set and "
                "the registry describe different sweeps; re-freeze the set rather than "
                "selecting outside it."
            )
    if ranked and not candidates:
        raise NoSelectableCandidates(
            f"Every one of the {ranked} ranked validation backtests for {case_study} belongs "
            "to a superseded generation or to none the case study publishes, on the backtest "
            "side or the prediction side. The stages have been rebuilt and nothing was "
            "re-registered under a name still in force, so there is no configuration this "
            "case study currently publishes. Re-run the validation stages rather than "
            "selecting a retired one."
        )
    if not candidates:
        # 指出导致候选集为空的限制。固定项失败时既静默又会完全筛空：它使用 backtest-hash 前缀，
        # 而哈希
        # 覆盖完整策略 spec；扫描重建后会生成新的
        # 哈希，因此基于旧注册表设置的固定项不会匹配任何记录，
        # 而笔记本中第一个会接触该固定项的单元格就在此处。
        # 若只报告标签筛选问题，读者就会去检查 LABEL_RESTRICTIONS，
        # 但实际原因并不在那里。
        if carrier_pin:
            raise NoSelectableCandidates(
                f"Carrier pin {carrier_pin!r} for {case_study} matches no validation "
                f"backtest in {db_path}. A pin is a backtest-hash prefix and every "
                "hash changes when the sweep is rebuilt, so a pin outlives at most "
                "one rebuild. Re-derive it from the current registry, or remove the "
                "entry from CARRIER_PINS to select by validation Sharpe."
            )
        raise NoSelectableCandidates(
            f"No validation rank-1 candidate for {case_study} (label_filter={label_filter})"
        )

    return _rank_on_common_support_where_a_conformal_candidate_is_present(case_study, candidates)


def _rank_on_common_support_where_a_conformal_candidate_is_present(
    case_study: str, candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """必要时，在精确的共同时间戳支持集上重新排列候选池。

    所有 conformal 校准都会暂缓给出结果，版本只决定暂缓多久。``walk_forward_v2`` 会完全跳过最早的折，因为它依据更早的完整折进行校准，而最早折没有更早数据。
    ``walk_forward_v3`` 使用当前折截至当时的历史进行校准，将暂缓缩短为预热期——在 8 小时频率下为三个决策——但并未消除它。候选项若前 N 个决策都不持仓，
    就会记录 N 个精确为零的收益，然后与覆盖完整区间的分配器排名，因此无论何种版本，候选池都必须在共同支持集上重新排名。

    曾经读取版本并据此判断，结果在两个方面都不正确。作为触发条件，它会对一组 v3 候选关闭对齐，而这些候选仍需要对齐；作为资格条件，它会从同时含有 v2 候选的候选池中
    丢弃所有 v3 conformal 候选，移除有效结果而不是将其对齐。如今不再读取版本：直接检查真正相关的属性——候选池中是否存在 conformal 候选项。

    这套逻辑放在共享候选池内部，而不是某一个调用方中，原因正在于此。它改变的是整个候选池的顺序，而不仅是 winner：当它只存在于
    ``resolve_canonical_rank1_lineage`` 时，``select_best_models`` 仍按注册的 Sharpe 顺序读取相同候选项。因此，含 conformal 候选的案例研究中，两者可能对资格判断一致，
    却选出不同配置；退化回退中的第 2 和第 3 名所依据的排序标准，也与 rank-1 不同。

    每个候选项保留其已登记的 ``sharpe``，并新增 ``comparison_sharpe``，表示在所有候选项都覆盖的时间戳上计算的 Sharpe。调用方若报告所选项的 Sharpe，应在
    ``comparison_sharpe`` 有值时使用它；若要报告注册表中存储的值，则应使用 ``sharpe``。

    ``comparison_sharpe`` 在两种不同状态下都会是 ``None``；``comparison_ruined`` 用于区分它们，因为两种状态应采用相反处理：

    ``comparison_ruined is None``
        未执行重排名——候选池中没有 conformal 候选——因此已登记的 ``sharpe`` 是唯一可用的 Sharpe，调用方应读取它。
    ``comparison_ruined is True``
        已执行重排名，而 :func:`rank_returns_on_common_support` 没有为该候选返回 Sharpe。该函数有意将两种情况合并为 ``None``：收益路径因破产而终止，或退化序列的
        Sharpe 为 NaN，因为两者的后果相同——没有可用于排名的数值。这个名称源自更常见的情况；在 ``us_firm_characteristics`` 中，46 个候选都是真实破产，权益穿过零点，
        这一事实可从收益路径而非注册表列中读取。**破产规则正是为了防止此处回退到已登记的 ``sharpe``**：该数值是基于已不存在的余额计算的；读取它会让破产路径与有偿付能力的路径
        作比较。候选项仍保留在数据框中，并排在所有有偿付能力的候选之后，以便调用方看到它参与过比较但未被选中。

    以前的实现会将该 ``None`` 强制转换为浮点数，并在唯一一个同时存在 conformal 候选与破产候选的案例研究中触发
    ``TypeError:
    float() argument must be a string or a real number, not 'NoneType'``（``us_firm_characteristics``：在所有候选都定价的 109 个月度期间中，
    2,516 个候选有 46 个无法计算 Sharpe，期间为 2006-12-29 至 2015-12-31）。崩溃是该行为较诚实的一面；它掩盖的回退才是危险的一面。
    """

    def _is_conformal(row: dict[str, Any]) -> bool:
        strategy = json.loads(row["spec_json"]).get("strategy", {})
        allocation = strategy.get("allocation") or {}
        return allocation.get("method") == "conformal_weighted"

    if not any(_is_conformal(row) for row in candidates):
        return [
            {
                **row,
                "comparison_sharpe": None,
                "comparison_n_periods": None,
                "comparison_ruined": None,
            }
            for row in candidates
        ]

    from case_studies.utils.uncertainty import periods_per_year_from_setup

    common_ranking = rank_backtests_on_common_support(
        case_study,
        [row["backtest_hash"] for row in candidates],
        periods_per_year=int(periods_per_year_from_setup(case_study)),
    )
    rank_rows = {row["backtest_hash"]: row for row in common_ranking.iter_rows(named=True)}
    comparison_n_periods = int(common_ranking["n_periods"][0])
    if any(
        rank_rows[row["backtest_hash"]]["n_periods"] != comparison_n_periods for row in candidates
    ):
        raise RuntimeError("Common-support ranking produced unequal n_periods")
    by_hash = {row["backtest_hash"]: row for row in candidates}

    def _compared(backtest_hash: str) -> dict[str, Any]:
        # None 是生成逻辑对破产终止路径规定的返回值，不是待填补的缺失值。
        # 保持 None 并加上标记，确保调用方不会把它当作数值读取，
        # 也无需猜测它属于两种 None 中的哪一种。
        sharpe = rank_rows[backtest_hash]["sharpe"]
        return {
            **by_hash[backtest_hash],
            "comparison_sharpe": None if sharpe is None else float(sharpe),
            "comparison_ruined": sharpe is None,
            "comparison_n_periods": comparison_n_periods,
            "comparison_start": rank_rows[backtest_hash]["start"],
            "comparison_end": rank_rows[backtest_hash]["end"],
        }

    return [_compared(backtest_hash) for backtest_hash in common_ranking["backtest_hash"].to_list()]


def resolve_canonical_rank1_lineage(
    case_study: str,
    *,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """解析案例研究的规范验证集 rank-1 及其匹配的留出集结果。

    在 signal、allocation、risk_overlay 阶段中选择 Sharpe 最高的验证集 rank-1，并在适用时应用 LABEL_RESTRICTIONS。只要任一校准版本中存在 conformal 候选项，
    就会按完全相同的时间戳支持集对所有候选项（无论是否为 conformal）重新排名，因为 conformal 分配器在完成校准之前会暂缓交易，并在此期间记录零收益。

    留出集**不**按 rank-1 的训练哈希匹配；此前的说明曾这样写。`_resolve_holdout_self_backtest` 根据已声明配置——checkpoint、family、配置名称、label——连接结果，
    因为正确生成的留出结果会带有在留出折上重新拟合得到的新训练身份。若按验证集身份匹配，只会找到由验证集拟合模型评分的留出结果。之后还要检查三个后置条件：
    策略 spec 与验证运行相同；训练运行确实针对留出集拟合；`is_refit_of` 与验证集训练 spec 匹配，以排除使用已被替代特征代际拟合的留出结果。旧说明让人以为这里只按名称匹配，
    这比运行时执行的检查弱得多，也是审计人员会据以采取行动的错误理解。

    每个策略分析笔记本都应使用此函数，而不是写死哈希——每次扫描重建后，硬编码哈希都会过时；漏掉 LABEL_RESTRICTIONS 的查询还会把诊断变体行（sp500_options 的
    fwd_ret_10d Sharpe 约为 9.7）当作错误的 rank-1 候选项。

    若提供 ``admitted``，它表示案例研究冻结为本次选择候选范围的回测哈希集合，即 ``CandidateSet`` 的成员。该集合会在排名*之前*应用于候选项，而不是排名后检查 winner，
    因为只要进入 conformal 分支，这两种检查就不等价：共同支持集排名会将每条序列限制到所有候选共有的时间戳范围，因此一个最终不会胜出的候选项，仍可能决定交集能延伸多远，
    进而改变哪个已准入候选胜出。事后检查成员关系时，答案可能已经被一条从未具备资格的记录改变。默认值 None 会将整个注册表纳入候选池，适用于未冻结候选集合的案例研究。

    返回一个字典，包含 ``val_backtest_hash``、``val_prediction_hash``、``val_stage``、``val_sharpe``、``training_hash``、``family``、``config_name``、
    ``label``、``holdout_backtest_hash``、``holdout_prediction_hash`` 和 ``holdout_sharpe``；若尚无匹配留出行，留出相关字段为 None。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    # `labels` 会替代而非叠加模块级限制。
    # 预览运行会用 PREVIEW_LABELS 缩窄候选池，
    # 解析器此前并不知道这项限制，因此可能解析出一个被候选池排除标签上的 carrier；
    # 该 carrier 随后不在候选池中，笔记本便会报告结果缺失。
    # 默认使用已声明的限制，这是所有规范运行所需的行为。
    # 候选池本身由 `selectable_validation_candidates` 生成，这是唯一排名入口，
    # 因此不会为同一个留出用途指定另一个 carrier。
    candidates = selectable_validation_candidates(case_study, admitted=admitted, labels=labels)
    val = candidates[0]
    # 候选池已按最终顺序排列，并已完成共同支持集重排名；
    # 因此直接读取 rank-1，不再重新计算。
    # 重排名发生时会设置 `comparison_sharpe`；它是在所有候选共同覆盖时间戳上计算的 Sharpe，
    # 是这些候选唯一可比较的 Sharpe。
    # 破产的 rank-1 没有可报告的 Sharpe，不得借用其已登记值。
    # 排名会将 null 放在最后。
    # 因此只有两种情况会到达这里：候选池中的所有记录都因破产而终止，
    # 或某个 CARRIER_PINS 项将候选池缩小到一条破产记录。
    # 这两种情况都需要修正扫描或重新推导固定项；此函数无权替人作出选择，
    # 因此会在此拒绝，而不返回一个 Sharpe 是根据已不存在的余额计算的配置。
    if val.get("comparison_ruined"):
        raise NoSelectableCandidates(
            f"The rank-1 validation candidate for {case_study} ({val['backtest_hash']}) was "
            "stopped at ruin, so it carries no Sharpe over the common support and nothing "
            "measured downstream of it would mean anything. Its registered Sharpe of "
            f"{float(val['sharpe']):.4f} is computed on a balance that no longer exists. "
            "Ruined candidates sort below every solvent one, so reaching this means the whole "
            "field was ruined, or a CARRIER_PINS entry narrowed it to one that was. Fix the "
            "sweep, or re-derive the pin, rather than selecting a bankrupt path."
        )
    val_sharpe = (
        float(val["comparison_sharpe"])
        if val["comparison_sharpe"] is not None
        else float(val["sharpe"])
    )
    comparison_n_periods: int | None = val["comparison_n_periods"]
    comparison_start = val.get("comparison_start")
    comparison_end = val.get("comparison_end")

    val_bh = val["backtest_hash"]
    val_ph = val["prediction_hash"]
    val_stage = val["stage"]
    train_h = val["training_hash"]
    family = val["family"]
    config_name = val["config_name"]
    label = val["label"]

    # 按策略 spec 将留出集与验证集 rank-1 回测匹配，
    # 避免同一留出预测集上的实验性旁路分配器（例如 conformal_weighted）
    # 取代规范血缘。
    # 此处必须调用原始查找函数，而非带诊断的包装器。
    # `_refuse_a_selection_disagreement` 会通过此函数获取规范 carrier；
    # 若这里再调用包装器，就会重入：每次调用都会更深一层地重新解析整个排名，
    # 直至达到递归上限；诊断逻辑随后会在读取数百条注册表记录后吞掉 RecursionError。
    # 而且这条路径没有需要诊断的分歧：此函数本身就是规范选择，
    # 不可能与自身不一致。
    ho_bh = _resolve_holdout_self_backtest(case_study, val_bh).backtest_hash
    ho_ph: str | None = None
    ho_sharpe: float | None = None
    if ho_bh is not None:
        db = sqlite3.connect(str(db_path))
        try:
            ho_row = db.execute(
                """
                SELECT b.prediction_hash, bm.sharpe
                FROM backtest_runs b
                LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
                WHERE b.backtest_hash = ?
                """,
                (ho_bh,),
            ).fetchone()
        finally:
            db.close()
        if ho_row is not None:
            ho_ph, ho_sharpe = ho_row

    return {
        "val_backtest_hash": val_bh,
        "val_prediction_hash": val_ph,
        "val_stage": val_stage,
        "val_sharpe": val_sharpe,
        "comparison_n_periods": comparison_n_periods,
        "comparison_start": comparison_start,
        "comparison_end": comparison_end,
        "training_hash": train_h,
        "family": family,
        "config_name": config_name,
        "label": label,
        "holdout_backtest_hash": ho_bh,
        "holdout_prediction_hash": ho_ph,
        "holdout_sharpe": ho_sharpe,
    }


def allocation_method_of(case_study: str, backtest_hash: str | None) -> str:
    """从回测自身的 spec 中读取其声明的 allocation 方法。

    页面若要在 Sharpe 旁展示分配器名称，两者必须取自同一行。`BacktestExplorer.compare_allocators` 无法提供这对信息：它按每个分配器所运行配置的平均 Sharpe 排名，
    因此排名第一的分配器经常不是单条最高 Sharpe 记录所用的分配器——扫描会为不同预测集和分配器改变集中度，平均值与最大值便会分离。2026-09-07 对生产注册表中
    每个案例研究 allocation 阶段的领先行进行测量：`etfs` 曾在 Sharpe 0.8769 旁标出 `risk_parity`，但实际结果由 `hrp` 产生；
    `sp500_equity_option_analytics` 曾在 2.0408 旁标出 `mvo_ledoit_wolf`，实际也由 `hrp` 产生。其余四个案例研究一致。

    将比较范围缩到该行自己的预测集可以减少分歧，但不能消除，因为对同一预测集，均值与最大值仍可能不同。读取该行的 spec 才能解决问题：该行恰好声明了一个分配器。

    此函数应接收 allocation 阶段的行。该阶段中没有 allocation 区块的行是等权基准的重新运行；等权本身也是一种分配决策（``reference/CASE_STUDY_PIPELINE.md`` 第 12 节），
    因此应为其命名，而不是留空。risk-overlay 阶段也可能没有 allocation 区块，但含义完全不同；在那种行上使用此函数会误报分配器。

    策略区块通过 ``strategy_view`` 读取，而不是直接索引 ``spec["strategy"]``；因此，此函数和 ``compare_allocators`` 对哪些 spec 结构包含 allocation 的判断不会互相矛盾。
    """
    import sqlite3

    from case_studies.utils.backtest_presets import strategy_view
    from utils.paths import get_case_study_dir

    if not backtest_hash:
        return ""
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    if row is None or not row[0]:
        return ""
    allocation = strategy_view(json.loads(row[0])).get("allocation") or {}
    return allocation.get("method") or "equal_weight"


INSOLVENT_MAX_DRAWDOWN = -1.0
"""回撤达到这一程度或更深时，运行中的账户权益已降至零。

未触发追加保证金要求的多空账簿仍会在权益穿过零之后继续复利计算，因此此后报告的每项指标都只是对已不再存在的余额进行算术运算，包括足以高居排名首位的 Sharpe。
"""


def resolve_solvent_carrier(
    case_study: str,
    *,
    require_solvent: bool = True,
    admitted: frozenset[str] | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """返回下游笔记本要运行的配置，以及其 spec 和回撤信息。

    成本敏感性分析、留出预测和留出回测都必须运行该案例研究所报告的配置，也就是 ``resolve_canonical_rank1_lineage`` 选出的验证集 rank-1。每个笔记本自行对注册表排名，
    并非假想的风险，而是持续存在的分歧来源：规范解析器会按精确共同时间戳支持集对严格 conformal 候选重新排名，并应用 LABEL_RESTRICTIONS、
    UNIVERSE_RESTRICTIONS 和 CARRIER_PINS；旁边的普通 Sharpe 排名则都不处理。当两者不一致时，成本曲线描述的策略并非章节报告的策略，策略分析笔记本也找不到其所选载体的成本记录。

    此处检查偿付能力，而不放进规范解析器，因为两者回答的是不同问题：解析器决定案例研究对应哪个配置；此处决定该配置是否可用于计算。若载体资不抵债或无法测量，则抛出异常。
    此处有意不退回到 runner-up——否则下游笔记本会改用章节未报告的配置，这正是此函数要消除的分歧。若要跳过破产的 rank-1，应由扫描负责人通过修正扫描或固定 carrier 作出决定。

    ``labels`` 会像 ``LABEL_RESTRICTIONS`` 一样缩小候选池，并替代原限制。预览模式下，笔记本会用 ``PREVIEW_LABELS`` 限定自身候选池，而此解析器过去只读取模块级限制，
    因此可能在候选池排除的标签上解析出 carrier；该载体随后在候选池中找不到，表面看起来像结果缺失，而非双方提出了不同的问题。两处应传入相同限制。

    返回 ``resolve_canonical_rank1_lineage`` 的字典，并补入 ``spec_json`` 和验证集 rank-1 的 ``max_drawdown``。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    lineage = resolve_canonical_rank1_lineage(case_study, admitted=admitted, labels=labels)
    backtest_hash = lineage["val_backtest_hash"]

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.spec_json, bm.max_drawdown
            FROM backtest_runs b
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.backtest_hash = ?
            """,
            (backtest_hash,),
        ).fetchone()
    finally:
        db.close()
    if row is None:
        raise RuntimeError(
            f"Canonical rank-1 {backtest_hash} for {case_study} is not in backtest_runs "
            f"of {db_path}. The resolver and this lookup read the same registry, so this "
            "means the registry changed under the process."
        )
    spec_json, max_drawdown = row

    if require_solvent:
        if max_drawdown is None:
            raise RuntimeError(
                f"Canonical rank-1 {backtest_hash} for {case_study} has no recorded "
                "max_drawdown, so it cannot be shown to have survived. Re-run the backtest "
                "so its metrics are registered, rather than sweeping a run whose equity path "
                "is unknown."
            )
        if max_drawdown <= INSOLVENT_MAX_DRAWDOWN:
            raise RuntimeError(
                f"Canonical rank-1 {backtest_hash} for {case_study} reached zero equity "
                f"(max_drawdown={max_drawdown:.4f}). Its Sharpe of {lineage['val_sharpe']:.3f} "
                "is computed on a balance that no longer exists, so nothing measured "
                "downstream of it means anything. Fix the sweep, or pin a carrier in "
                "CARRIER_PINS, rather than selecting past this row silently."
            )

    _assert_carrier_calibration_is_current(case_study, backtest_hash, spec_json)

    return {**lineage, "spec_json": spec_json, "max_drawdown": max_drawdown}


def _assert_carrier_calibration_is_current(
    case_study: str, backtest_hash: str, spec_json: str | None
) -> None:
    """拒绝使用代码无法运行其 conformal 校准的载体。

    选择逻辑按 Sharpe 排名，不了解校准版本；因此，即使契约已修正，按旧契约拟合的回测仍可能被选中。下游无法执行它——``run_backtest`` 会直接拒绝非当前的
    ``calibration_version``——所以第一个迹象会是排名第一配置所在的整个阶段失败。2026-08-30 在 ``us_firm_characteristics`` 中，52 条 conformal 回测
    全部使用已退役版本，11 个成本级别也全部失败；v3 重新拟合结果恰好凭表现胜出，因此错误载体最终没有被使用，但若它胜出也不会有任何机制发现问题。

    此处选择抛出异常，而不是跳过该行再选下一个。若在解析器内部排除退役记录，会静默改变七个案例研究所报告的配置；应由扫描负责人决定是否通过按当前校准重新运行该阶段解决，
    而不应依赖一个不可见的筛选条件。
    """
    import json

    from case_studies.utils.conformal import CALIBRATION_VERSION

    if not spec_json:
        return
    try:
        allocation = (json.loads(spec_json).get("strategy") or {}).get("allocation") or {}
    except (TypeError, ValueError):
        return
    recorded = allocation.get("calibration_version")
    if recorded is None or recorded == CALIBRATION_VERSION:
        return
    raise RuntimeError(
        f"Canonical rank-1 {backtest_hash} for {case_study} was fitted under conformal "
        f"calibration {recorded!r}, and the current contract is {CALIBRATION_VERSION!r}. "
        "Nothing downstream can execute it. Re-run the allocation stage so the sweep "
        "holds current-calibration candidates, rather than measuring costs or a holdout "
        "on a configuration that cannot be reproduced."
    )


# ---------------------------------------------------------------------------
# Spine 置信区间 / 否决门槛辅助函数（三态约定）
# ---------------------------------------------------------------------------

CIStatus = Literal["excludes_zero_strong", "straddles_zero", "no_data"]
GateStatus = Literal["pass", "fail", "no_data"]


def _missing(x: float | None) -> bool:
    """当置信区间边界或估计值不包含信息时返回 True。

    若无法计算成对自助法（``backtest_paired_metrics`` 中没有配对记录），NaN 也会传到这些门槛。必须像处理 ``None`` 一样处理 NaN：与 NaN 的比较结果均为 False，
    因此未加保护的 NaN 会静默地落入 ``pass``。
    """
    return x is None or not np.isfinite(x)


def ci_status(lo: float | None, hi: float | None) -> CIStatus:
    """在 spine §3、§6 和 §7 中统一使用的三档置信区间状态。

    `no_data` 专用于缺少置信区间边界的情况（上游未运行自助法，或注册表中的值为 NULL）；它*不*表示可信度低。
    """
    if _missing(lo) or _missing(hi):
        return "no_data"
    if lo > 0 or hi < 0:
        return "excludes_zero_strong"
    return "straddles_zero"


def gate1_validation_sharpe_geq_zero(sharpe_ci_lo: float | None) -> GateStatus:
    """否决门槛 1：验证集全区间 Sharpe 置信区间下界 ≥ 0。

    若缺少置信区间下界，则返回 ``no_data``。
    """
    if _missing(sharpe_ci_lo):
        return "no_data"
    return "pass" if sharpe_ci_lo >= 0 else "fail"


def gate2_holdout_diff_not_excludes_zero_negatively(
    diff_ci_status: CIStatus, sharpe_diff: float | None
) -> GateStatus:
    """否决门槛 2：留出集策略相对等权重基准的 Sharpe 差值置信区间没有在负向排除零。

    通过：差值置信区间未显著排除零，或在正向显著排除零。失败：差值置信区间显著排除零，且点估计为负。若差值置信区间状态为 ``no_data`` 或缺少 ``sharpe_diff``，则返回 ``no_data``。
    """
    if diff_ci_status == "no_data" or _missing(sharpe_diff):
        return "no_data"
    if diff_ci_status == "excludes_zero_strong" and sharpe_diff < 0:
        return "fail"
    return "pass"


def fmt_gate(status: GateStatus) -> str:
    """返回打印的否决门槛摘要中使用的状态显示标签。"""
    return {"pass": "PASS", "fail": "FAIL", "no_data": "NO DATA"}[status]


def gate_passes(status: GateStatus) -> bool | None:
    """返回可 JSON 序列化的结果：通过为 True，失败为 False，no_data 为 None。

    此函数替代 ``strategy_assessment.json`` 中的 ``bool(gate_pass)``，避免缺少置信区间时被静默转换为 True。
    """
    return {"pass": True, "fail": False, "no_data": None}[status]


# ---------------------------------------------------------------------------
# 留出指标加载器
# ---------------------------------------------------------------------------


def load_holdout_metrics(case_study: str) -> dict[str, Any]:
    """从注册表加载留出集预测与回测指标。

    返回包含以下键的字典：available、holdout_sharpe、holdout_ic、holdout_cagr、holdout_maxdd、family、config_name、label。若没有留出数据，所有值均为 None。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    result: dict[str, Any] = {
        "available": False,
        "holdout_sharpe": None,
        "holdout_ic": None,
        "holdout_cagr": None,
        "holdout_maxdd": None,
        "family": None,
        "config_name": None,
        "label": None,
    }
    if not db_path.exists():
        return result

    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT tr.family, tr.config_name, tr.label,
                   pm.ic_mean,
                   bm.sharpe, bm.cagr, bm.max_drawdown
            FROM prediction_sets ps
            JOIN training_runs tr ON ps.training_hash = tr.training_hash
            LEFT JOIN prediction_metrics pm
                ON ps.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs br
                ON ps.prediction_hash = br.prediction_hash AND br.stage = 'signal'
            LEFT JOIN backtest_metrics bm
                ON br.backtest_hash = bm.backtest_hash
            WHERE ps.split = 'holdout'
            ORDER BY bm.sharpe DESC NULLS LAST, pm.ic_mean DESC NULLS LAST
            LIMIT 1
            """,
        ).fetchone()
        if row:
            holdout_sharpe, holdout_cagr, holdout_maxdd = row[4], row[5], row[6]
            available = (
                holdout_sharpe is not None
                and holdout_cagr is not None
                and holdout_maxdd is not None
            )
            result.update(
                available=available,
                family=row[0],
                config_name=row[1],
                label=row[2],
                holdout_ic=row[3],
                holdout_sharpe=holdout_sharpe,
                holdout_cagr=holdout_cagr,
                holdout_maxdd=holdout_maxdd,
            )
    finally:
        db.close()
    return result


# ---------------------------------------------------------------------------
# 图 1：IC 与 signal 阶段 Sharpe
# ---------------------------------------------------------------------------


def plot_sharpe_waterfall(
    lineage: dict[str, dict],
    *,
    ax: plt.Axes | None = None,
    ci_lo: dict[str, float] | None = None,
    ci_hi: dict[str, float] | None = None,
) -> plt.Figure:
    """固定血缘的瀑布图：signal -> allocation -> cost -> risk。

    参数
    ----------
    lineage : dict
        来自 ``BacktestExplorer.champion_lineage()``。
    ax : plt.Axes, 可选
    ci_lo, ci_hi : dict, 可选
        以阶段名称为键的区块自助法 95% 置信区间边界。若提供，则在各阶段柱形上绘制不对称误差线。

    返回值
    -------
    plt.Figure
    """
    stage_order = list(STAGE_SEQUENCE)
    stage_labels = {
        "signal": "Signal",
        "allocation": "Allocation",
        "cost_sensitivity": "Costs",
        "risk_overlay": "Risk Overlay",
    }

    stages: list[str] = []
    stage_keys: list[str] = []
    sharpes: list[float] = []
    annotations: list[str] = []

    for s in stage_order:
        if s not in lineage:
            continue
        info = lineage[s]
        stages.append(stage_labels[s])
        stage_keys.append(s)
        sharpes.append(info["sharpe"])

        if s == "signal":
            method = info.get("signal_method", "")
            top_k = info.get("top_k", "")
            annotations.append(f"{method}\nk={top_k}" if top_k else method)
        elif s == "allocation":
            annotations.append(info.get("allocator", ""))
        elif s == "cost_sensitivity":
            cost = info.get("cost_bps", "?")
            annotations.append(f"{cost} bps")
        elif s == "risk_overlay":
            annotations.append(info.get("risk_name", ""))

    if not stages:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No lineage data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    x = np.arange(len(stages))
    colors: list[str] = []
    for i in range(len(sharpes)):
        if i == 0:
            colors.append("#2196F3")
        elif sharpes[i] >= sharpes[i - 1]:
            colors.append("#4CAF50")
        else:
            colors.append("#F44336")

    bars = ax.bar(x, sharpes, color=colors, width=0.6, edgecolor="white", linewidth=0.5)

    # 记录哪些置信区间实际包含点估计，
    # 使下方数值标签锚定在柱形上缘，
    # 而不是锚定在低于柱顶的过期 ``ci_hi`` 上。
    ci_brackets_point: set[int] = set()
    skipped_ci_stages: list[str] = []
    if ci_lo is not None and ci_hi is not None:
        err_lo = []
        err_hi = []
        valid_idx = []
        valid_centers = []
        for i, k in enumerate(stage_keys):
            lo = ci_lo.get(k)
            hi = ci_hi.get(k)
            if lo is None or hi is None:
                continue
            # 稳健性处理：较早引擎运行产生的过期置信区间可能不再包含当前点估计。
            # 跳过这些区间，避免 matplotlib 抛错；
            # 同时记录其过期状态，
            # 使数据质量问题显示在笔记本输出中，
            # 而不只是表现为缺少误差线。
            if lo > sharpes[i] or hi < sharpes[i]:
                skipped_ci_stages.append(k)
                continue
            ci_brackets_point.add(i)
            valid_idx.append(i)
            err_lo.append(sharpes[i] - lo)
            err_hi.append(hi - sharpes[i])
            valid_centers.append(sharpes[i])
        if valid_idx:
            ax.errorbar(
                np.array(valid_idx),
                np.array(valid_centers),
                yerr=np.array([err_lo, err_hi]),
                fmt="none",
                ecolor="#333333",
                elinewidth=1.2,
                capsize=4,
                zorder=4,
            )
        if skipped_ci_stages:
            warn_the_reader(
                f"dropped CIs not bracketing the point estimate for "
                f"stages={skipped_ci_stages}; rerun uncertainty backfill to refresh.",
                source="plot_sharpe_waterfall",
                key=("waterfall_ci", tuple(skipped_ci_stages)),
            )

    # 数值标签始终放在上缘之外，避免与置信区间柱重叠。
    for i, (bar, val) in enumerate(zip(bars, sharpes, strict=False)):
        # 只有当置信区间确实包含点估计时，
        # 才使用 ci_hi 作为锚点（见上方的 ci_brackets_point）；
        # 否则过期的 ``ci_hi`` 可能低于 ``val``，
        # 将标签拉到柱形内部。
        if i in ci_brackets_point:
            top = ci_hi[stage_keys[i]]
        else:
            top = max(val, 0)
        offset = max(abs(top) * 0.04, 0.02)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + offset,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    for i in range(1, len(sharpes)):
        delta = sharpes[i] - sharpes[i - 1]
        color = "#4CAF50" if delta >= 0 else "#F44336"
        sign = "+" if delta >= 0 else ""
        anchor = max(sharpes[i], sharpes[i - 1])
        offset = max(abs(anchor) * 0.12, 0.08)
        ax.annotate(
            f"{sign}{delta:.3f}",
            xy=(i - 0.5, anchor + offset),
            ha="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    for i, ann in enumerate(annotations):
        if ann:
            ax.text(
                i,
                -0.03,
                ann,
                ha="center",
                va="top",
                fontsize=8,
                color="gray",
                transform=ax.get_xaxis_transform(),
            )

    ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Lineage: Sharpe Through Pipeline Stages")

    # 对称留白同时适用于正值与负值区域，
    # 并为超出柱顶的误差线留出空间。
    if ci_lo and ci_hi:
        lo_extents = [ci_lo[k] for k in stage_keys if k in ci_lo and ci_lo[k] is not None]
        hi_extents = [ci_hi[k] for k in stage_keys if k in ci_hi and ci_hi[k] is not None]
        all_lo = list(sharpes) + lo_extents
        all_hi = list(sharpes) + hi_extents
    else:
        all_lo = list(sharpes)
        all_hi = list(sharpes)
    lo_lim = min(all_lo + [0])
    hi_lim = max(all_hi + [0])
    span = hi_lim - lo_lim
    pad = max(span * 0.18, 0.15)
    ax.set_ylim(lo_lim - pad, hi_lim + pad)

    return fig


# ---------------------------------------------------------------------------
# 图 3：集中度曲线（top_k 分析）
# ---------------------------------------------------------------------------


def plot_concentration_curve(
    conc_df: pl.DataFrame,
    *,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """用于集中度分析的 Sharpe 与 top_k 关系图。

    参数
    ----------
    conc_df : pl.DataFrame
        来自 ``BacktestExplorer.concentration_curve()``。
    ax : plt.Axes, 可选

    返回值
    -------
    plt.Figure
    """
    if conc_df.is_empty():
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No concentration data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    # 每个 top_k 对应的最佳分配器
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")

    top_k = best_per_k["top_k"].to_numpy()
    sharpe = best_per_k["sharpe"].to_numpy()
    max_dd = best_per_k["max_drawdown"].to_numpy()
    allocators = best_per_k["allocator"].to_list()

    # Sharpe 曲线
    ax.plot(top_k, sharpe, "o-", color="#2196F3", linewidth=2, markersize=8, label="Sharpe")

    # 标注每个点的最佳分配器
    for k, s, a in zip(top_k, sharpe, allocators, strict=False):
        ax.annotate(
            a.replace("_", " "),
            (k, s),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=7,
            ha="center",
            alpha=0.7,
        )

    # 标记最优点
    best_idx = np.argmax(sharpe)
    ax.scatter(
        [top_k[best_idx]],
        [sharpe[best_idx]],
        s=150,
        c="#FF9800",
        zorder=5,
        edgecolors="black",
        linewidths=1,
        label=f"Optimal k={top_k[best_idx]}",
    )

    # 最大回撤使用第二坐标轴
    ax2 = ax.twinx()
    ax2.plot(top_k, max_dd, "s--", color="#F44336", alpha=0.6, markersize=6, label="Max DD")
    ax2.set_ylabel("Max Drawdown", color="#F44336")
    ax2.tick_params(axis="y", labelcolor="#F44336")

    ax.set_xlabel("Top K (Portfolio Concentration)")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Concentration Analysis: Sharpe vs Portfolio Size")
    ax.legend(loc="upper left", frameon=False)
    ax2.legend(loc="upper right", frameon=False)

    return fig


# ---------------------------------------------------------------------------
# 图 4：成本衰减曲线
# ---------------------------------------------------------------------------


def plot_equity_drawdown(
    daily_returns_path: Path,
    *,
    comparison_path: Path | None = None,
    labels: tuple[str, str] = ("Strategy", "Comparison"),
    ax: tuple[plt.Axes, plt.Axes] | None = None,
) -> plt.Figure:
    """双面板图：上方面板为累计收益，下方面板为回撤。

    参数
    ----------
    daily_returns_path : Path
        包含 ``timestamp`` 和 ``daily_return`` 两列的 parquet 文件。
    comparison_path : Path, 可选
        用于叠加的第二条收益序列（例如成本前与成本后）。
    labels : tuple[str, str]
        主序列与比较序列的标签。
    ax : tuple[plt.Axes, plt.Axes], 可选

    返回值
    -------
    plt.Figure
    """
    if ax is None:
        fig, (ax_eq, ax_dd) = plt.subplots(
            2, 1, figsize=(12, 7), sharex=True, height_ratios=[2, 1], layout="tight"
        )
    else:
        ax_eq, ax_dd = ax
        fig = ax_eq.figure

    def _load_and_compute(path: Path):
        df = pl.read_parquet(path).sort("timestamp")
        dates = df["timestamp"].to_numpy()
        rets = df["daily_return"].to_numpy()
        cum = np.cumprod(1 + rets)
        running_max = np.maximum.accumulate(cum)
        dd = cum / running_max - 1
        return dates, cum, dd

    dates, cum, dd = _load_and_compute(daily_returns_path)

    ax_eq.plot(dates, cum, color="#2196F3", linewidth=1.5, label=labels[0])
    ax_dd.fill_between(dates, dd, 0, color="#F44336", alpha=0.3)
    ax_dd.plot(dates, dd, color="#F44336", linewidth=0.8, label=labels[0])

    if comparison_path is not None and comparison_path.exists():
        dates2, cum2, dd2 = _load_and_compute(comparison_path)
        ax_eq.plot(dates2, cum2, color="#FF9800", linewidth=1.2, alpha=0.7, label=labels[1])
        ax_dd.plot(dates2, dd2, color="#FF9800", linewidth=0.8, alpha=0.7, label=labels[1])

    # 标注最大回撤
    worst_idx = np.argmin(dd)
    ax_dd.annotate(
        f"Max DD: {dd[worst_idx]:.1%}",
        xy=(dates[worst_idx], dd[worst_idx]),
        textcoords="offset points",
        xytext=(20, -10),
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#F44336"),
        color="#F44336",
    )

    ax_eq.set_ylabel("Cumulative Return")
    ax_eq.set_title("Equity Curve and Drawdown Profile")
    ax_eq.legend(loc="upper left", frameon=False)

    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Date")
    ax_dd.legend(loc="lower left", frameon=False)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 图 6：留出集比较（配对哑铃图）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 评估结果写入器 / 读取器
# ---------------------------------------------------------------------------


def write_strategy_assessment(case_study: str, assessment: dict) -> Path:
    """将 strategy_assessment.json 写入案例研究结果目录。

    参数
    ----------
    case_study : str
        案例研究 ID。
    assessment : dict
        包含流水线初步评估结果的字典。

    返回值
    -------
    Path
        写入文件的路径。
    """
    from utils.paths import get_case_study_dir

    results_dir = get_case_study_dir(case_study) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    assessment["generated_at"] = datetime.now(tz=UTC).isoformat()

    path = results_dir / "strategy_assessment.json"
    path.write_text(json.dumps(assessment, indent=2, default=str))
    return path


def load_strategy_assessment(
    case_study: str,
    *,
    verify_against_registry: bool = True,
) -> dict[str, Any]:
    """读取案例研究的 strategy_assessment.json。

    assessment JSON 是缓存的汇总结果；注册表才是单一事实来源（只以注册表为准，不以 JSON 为准）。若 ``verify_against_registry`` 为 True（默认），函数会检查 assessment 中的
    ``champion`` 是否仍作为训练运行存在于注册表；若不存在则发出数据过期警告。无论检查结果如何，都会返回该 JSON；如何处理过期评估由调用方决定。

    参数
    ----------
    case_study : str
    verify_against_registry : bool, 默认 True
        为 True 时，若 assessment 的 champion 配置已不在 ``training_runs`` 中，则记录警告（常见原因是训练扫描重新运行后生成了新哈希，但 assessment JSON 未刷新）。

    返回值
    -------
    dict
        assessment 字典；找不到时返回空字典。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    path = get_case_study_dir(case_study) / "results" / "strategy_assessment.json"
    if not path.exists():
        return {}
    assessment = json.loads(path.read_text())

    if verify_against_registry and assessment:
        champion_source = assessment.get("champion", {}).get("source", "")
        primary_label = assessment.get("primary_label", "")
        if champion_source and "/" in champion_source and primary_label:
            family, config_name = champion_source.split("/", 1)
            db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
            if db_path.exists():
                con = sqlite3.connect(str(db_path))
                n = con.execute(
                    "SELECT COUNT(*) FROM training_runs "
                    "WHERE family = ? AND config_name = ? AND label = ?",
                    (family, config_name, primary_label),
                ).fetchone()[0]
                con.close()
                if n == 0:
                    warn_the_reader(
                        f"strategy_assessment.json for '{case_study}' is STALE: "
                        f"champion {champion_source}/{primary_label} is not in the "
                        f"registry. Regenerate by running "
                        f"case_studies/{case_study}/*_strategy_analysis.py.",
                        source="load_assessment",
                        key=("stale_assessment", case_study, champion_source, primary_label),
                    )
    return assessment


def load_all_assessments(
    case_studies: list[str] | None = None,
) -> dict[str, dict]:
    """加载所有案例研究的策略评估结果。

    供 Ch20 汇总流程使用。

    返回值
    -------
    dict[str, dict]
        以案例研究 ID 为键。
    """
    if case_studies is None:
        case_studies = [
            "etfs",
            "crypto_perps_funding",
            "nasdaq100_microstructure",
            "sp500_equity_option_analytics",
            "us_firm_characteristics",
            "fx_pairs",
            "cme_futures",
            "sp500_options",
            "us_equities_panel",
        ]

    results = {}
    for cs in case_studies:
        v = load_strategy_assessment(cs)
        if v:
            results[cs] = v
    return results


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def compute_cost_bps(setup: dict) -> float:
    """根据案例研究的 setup.yaml 计算每条交易腿的成本（bps）。

    优先顺序：
    1. ``costs.per_leg_cost_bps_range``：声明区间的平均值。
    2. ``costs.fee_schedule`` + ``costs.cost_tiers``：按档位加权计算 taker/maker 手续费平均值（例如加密资产的分层结构）。
    3. 仅含 taker_bps/maker_bps 的 ``costs.fee_schedule``：简单平均。
    4. 回退值 ``10.0``：明确的最后兜底。

    setup.yaml 是权威来源。只有案例研究未声明任何成本结构时才会使用回退值（10.0）；这类情况应标记为 setup.yaml 缺项，而不是静默假定成本为 10 bps。

    关于加密资产（目前采用优先级 3）：过去产生约 3.47 bps 档位加权值的 `cost_tiers` 区块已在提交 `2b3bff1a`（setup.yaml 读取逻辑清理）中删除；主流币与山寨币的
    拆分现只写在 YAML 行内注释中，不再是机器可读数据。清理后的配置有意使用简单的 (taker+maker)/2 = 3.0 bps 标题数值；若未来要恢复档位加权平均值，必须将
    `cost_tiers` 重新加入 setup.yaml。
    """
    costs = setup.get("costs", {}) or {}
    cost_range = costs.get("per_leg_cost_bps_range")
    if cost_range:
        return sum(cost_range) / len(cost_range)

    fee_schedule = costs.get("fee_schedule", {}) or {}
    cost_tiers = costs.get("cost_tiers", {}) or {}
    if cost_tiers:
        weighted_sum = 0.0
        total_symbols = 0
        for tier in cost_tiers.values():
            tier_fee = tier.get("fee_bps")
            tier_symbols = tier.get("symbols") or []
            if tier_fee is None or not tier_symbols:
                continue
            weighted_sum += tier_fee * len(tier_symbols)
            total_symbols += len(tier_symbols)
        if total_symbols:
            return weighted_sum / total_symbols

    taker = fee_schedule.get("taker_bps")
    maker = fee_schedule.get("maker_bps")
    if taker is not None and maker is not None:
        return (taker + maker) / 2
    if taker is not None:
        return taker
    if maker is not None:
        return maker

    return 10.0


def compute_search_risk_table(explorer) -> pl.DataFrame:
    """生成用于展示的搜索风险摘要表。

    参数
    ----------
    explorer : BacktestExplorer

    返回值
    -------
    pl.DataFrame
        用于展示的单列表格。
    """
    ctx = explorer.search_context("signal")
    if not ctx:
        return pl.DataFrame()

    dsr = explorer.deflated_sharpe(stage="signal", top_n=1)
    dsr_pval = None
    dsr_sig = None
    if not dsr.is_empty() and "dsr_pvalue" in dsr.columns:
        row = dsr.row(0, named=True)
        dsr_pval = row.get("dsr_pvalue")
        dsr_sig = row.get("significant")

    rows = [
        {"metric": "Total signal backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Champion Sharpe", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "90th percentile Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "Champion percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
    ]
    if dsr_pval is not None:
        rows.append({"metric": "DSR p-value", "value": f"{dsr_pval:.4f}"})
        rows.append({"metric": "DSR significant", "value": "Yes" if dsr_sig else "No"})

    return pl.DataFrame(rows)


def compute_operating_profile(lineage: dict, setup: dict) -> pl.DataFrame:
    """生成供部署备忘录使用的运营概况表。

    参数
    ----------
    lineage : dict
        来自 ``champion_lineage()``。
    setup : dict
        已加载的 setup.yaml。

    返回值
    -------
    pl.DataFrame
    """
    # 从血缘和 setup 中提取
    cadence = setup.get("evaluation_protocol", {}).get("rebalance_frequency", "monthly")
    top_k = None
    allocator = None
    worst_dd = None

    if "allocation" in lineage:
        top_k = lineage["allocation"].get("top_k")
        allocator = lineage["allocation"].get("allocator")

    # 找出所有阶段中的最大回撤
    for stage_data in lineage.values():
        dd = stage_data.get("max_drawdown")
        if dd is not None and (worst_dd is None or dd < worst_dd):
            worst_dd = dd

    cost_model = setup.get("cost_model", {})
    cost_bps = cost_model.get("per_leg_cost_bps", None)

    rows = [
        {"property": "Trading cadence", "value": cadence},
        {"property": "Portfolio concentration (top_k)", "value": str(top_k) if top_k else "-"},
        {"property": "Allocator", "value": (allocator or "-").replace("_", " ")},
        {"property": "Cost assumption", "value": f"{cost_bps} bps/leg" if cost_bps else "-"},
        {"property": "Worst drawdown", "value": f"{worst_dd:.1%}" if worst_dd else "-"},
    ]

    return pl.DataFrame(rows)


def classify_holdout_degradation(
    val_sharpe: float | None,
    hold_sharpe: float | None,
) -> str:
    """对留出集衰减类型进行分类。

    返回以下类型之一：proportional、signal_lost、sign_flip、degenerate、evidence_gap。
    """
    if val_sharpe is None or hold_sharpe is None:
        return "evidence_gap"
    if hold_sharpe < -0.1:
        return "sign_flip"
    if abs(hold_sharpe) < 0.05:
        return "signal_lost"
    if val_sharpe > 0 and hold_sharpe > 0:
        ratio = hold_sharpe / val_sharpe
        if ratio > 0.5:
            return "proportional"
        return "signal_lost"
    return "degenerate"


def rank_one(frame: pl.DataFrame, *, by: str, name: str) -> pl.DataFrame:
    """按 *by* 返回 *frame* 的首行，并在并列时使用 *name* 决定顺序。

    单键排序 ``sort(by, descending=True).head(1)`` 会将并列项交给输入框架原有的顺序，因此返回行不再是数据本身的函数。这类缺陷的特征是：表面上有排序这项防护，
    答案仍有一个维度不确定。

    这些指标出现精确并列并非假设。2026-09-11 对九个在线注册表的测量显示，14 个（案例研究、阶段）组合至少有一组完全相同的 Sharpe，最多重复 6 次；
    crypto_perps_funding 的 signal 阶段有两行并列最高值。两个从未触发的风险覆盖会精确生成基线结果，因此会产生这些并列。

    没有并列时，按名称打破平局没有额外成本：只有第一个键相等时才会检查第二个键。

    指定 ``nulls_last`` 是因为 polars 在 ``descending=True`` 时会把 null 排在最前面；否则 *by* 无值的行可能赢得排名并被报告为最佳。目前没有在线注册表包含 null Sharpe，
    因此这一设置不会改变当前结果；之所以保留，是因为该框架由连接生成，且读取结果的代码已经会防护 null ``max_drawdown``。
    """
    return frame.sort([by, name], descending=[True, False], nulls_last=True).head(1)


def build_all_synthesis(
    case_studies: list[str],
    explorers: dict,
    configs: dict[str, dict],
    ic_df: pl.DataFrame,
    bt_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    assessments: dict[str, dict],
    display_names: dict[str, str],
    asset_class_map: dict[str, str],
    freq_map: dict[str, str],
    pin_cost_risk_to_spine: frozenset[str] = frozenset(),
    allow_missing_spine: bool = False,
) -> dict[str, dict]:
    """为所有案例研究生成供 all_synthesis.json 使用的汇总字典。

    针对每个案例研究查询注册表和 setup.yaml。返回以 case_study_id 为键的字典，包含 meta、pipeline_summary、strategy_assessment、selection_flow 和 variant_analysis。

    ``pin_cost_risk_to_spine`` 列出成本敏感性和风险覆盖指标必须限定在主干（carrier）预测集上、不能从整个注册表汇总的案例研究。nasdaq 属于此类：其 cost-feasible
    ensemble carrier 提供标题中的成本和风险数值；而 full-universe 扫描行用于展示第 18/19 章中成本导致策略失效的情形，不应混入跨案例比较。

    ``allow_missing_spine`` 是仅供测试使用的放宽条件：若为 True，固定主干却无法解析的案例研究（其 carrier 在隔离测试注册表之外登记，因而在其中不存在），会将成本和风险
    标记为不适用，而不是抛出异常。生产调用方保持 False，确保真正缺失的 carrier 仍会明确报错。
    """
    import contextlib

    from utils.paths import get_case_study_dir

    synthesis_dict = {}

    for cs in case_studies:
        explorer = explorers.get(cs)
        if explorer is None:
            continue
        setup = configs.get(cs, {})
        case_dir = get_case_study_dir(cs)
        display = display_names.get(cs, cs)

        # --- 元信息 ---
        universe = setup.get("universe", {})
        n_assets = universe.get("n_assets", 0) or len(universe.get("symbols", []))
        cost_bps = compute_cost_bps(setup)
        labels_cfg = setup.get("labels", {})

        # 日期范围取自主标签；若对应文件不存在则报告为空。
        # 此前通过 `glob("*.parquet")[0]` 读取，
        # 即从未排序目录中任意选取一个文件：目录中放入任何文件都会决定结果，
        # 而具有不同预测期限的变体标签会报告案例研究自身结果未覆盖的时间范围。
        date_start, date_end = "", ""
        primary_label = labels_cfg.get("primary", "")
        if primary_label:
            for labels_subdir in ["labels", "data/labels"]:
                label_file = case_dir / labels_subdir / f"{primary_label}.parquet"
                if not label_file.exists():
                    continue
                try:
                    lf = pl.scan_parquet(label_file)
                    cols = lf.collect_schema().names()
                    ts_col = (
                        "timestamp" if "timestamp" in cols else "date" if "date" in cols else None
                    )
                    if ts_col:
                        ts_df = lf.select(ts_col).collect()
                        if not ts_df.is_empty():
                            date_start = str(ts_df[ts_col].min())[:10]
                            date_end = str(ts_df[ts_col].max())[:10]
                except Exception:
                    pass
                if date_start:
                    break

        meta = {
            "case_study_id": cs,
            "asset_class": asset_class_map.get(cs, "unknown"),
            "frequency": freq_map.get(cs, "daily"),
            "universe_size": n_assets,
            "date_range": [date_start, date_end],
            "primary_label": labels_cfg.get("primary", ""),
            "cadence": setup.get("decision", {}).get("cadence", ""),
            "cost_bps": cost_bps,
            "calendar": setup.get("decision", {}).get("calendar", ""),
            "timestamp": datetime.now(UTC).isoformat(),
        }

        # --- 模型：每个模型族的最佳 IC ---
        models_dict = {}
        cs_ic = ic_df.filter(pl.col("case_study") == display)
        if not cs_ic.is_empty():
            for row in cs_ic.iter_rows(named=True):
                models_dict[row["family"]] = {
                    "best_model": row.get("source", row["family"]),
                    "ic_mean": round(row["ic_best"], 4) if row["ic_best"] is not None else None,
                    "ic_mean_daily": (
                        round(row["ic_best_daily"], 4)
                        if row.get("ic_best_daily") is not None
                        else None
                    ),
                    "ic_std": None,
                    "n_folds": row.get("n_predictions", 0),
                }

        # --- 回测：等权基准的冠军 ---
        cs_bt = bt_df.filter(pl.col("case_study") == display)
        backtest_dict: dict[str, Any] = {}
        if not cs_bt.is_empty():
            r = cs_bt.row(0, named=True)
            backtest_dict = {
                "selection_stage": "signal",
                "best_source": r.get("best_source", ""),
                "spine_prediction_hash": r.get("spine_prediction_hash"),
                "ml_sharpe": round(r["signal_sharpe"], 4)
                if r["signal_sharpe"] is not None
                else None,
                "ew_sharpe": None,
                "ml_beats_ew": None,
                "max_dd": None,
                "total_return": None,
                "positive_sharpe": r["signal_sharpe"] is not None and r["signal_sharpe"] > 0,
            }

            # 添加留出集字段
            cs_ho = (
                holdout_df.filter(pl.col("cs_id") == cs)
                if not holdout_df.is_empty()
                else pl.DataFrame()
            )
            if not cs_ho.is_empty():
                ho = cs_ho.row(0, named=True)
                backtest_dict.update(
                    {
                        "holdout_available": True,
                        "holdout_best_source": f"{ho.get('family', '')}/{ho.get('config', '')}",
                        "holdout_ml_sharpe": round(ho["holdout_sharpe"], 4)
                        if ho["holdout_sharpe"] is not None
                        else None,
                        "holdout_positive_sharpe": ho["holdout_sharpe"] is not None
                        and ho["holdout_sharpe"] > 0,
                    }
                )
            else:
                backtest_dict.update(
                    {
                        "holdout_available": False,
                        "holdout_best_source": None,
                        "holdout_ml_sharpe": None,
                        "holdout_positive_sharpe": None,
                    }
                )

        # --- 分配 ---
        # 若 bt_df 带有 spine rank-1 的 prediction_hash，
        # 就限定为该值。
        # 若不固定，分配器按方法取 MAX 的聚合就会跨注册表中的所有预测集汇总，
        # 导致图 20.7 展示的预测集与 Ch20 正文表 20.5–20.7 不同。
        cs_bt_row = bt_df.filter(pl.col("case_study") == display)
        spine_pred = None
        if not cs_bt_row.is_empty() and "spine_prediction_hash" in cs_bt_row.columns:
            spine_pred = cs_bt_row["spine_prediction_hash"][0]
        # 仅使用 allocation 阶段。
        # 图 20.14 / 表 20.6 在固定 signal 的条件下单独展示分配器层；
        # 风险覆盖（ch19）是下游层，在 §20.7 中讨论；若在此处计入它的 Sharpe，
        # 就会把风险覆盖的贡献记到分配器头上（并在 §20.7 中重复计数）。
        # 这与“allocation-stage Sharpe”图注及 05_portfolio_allocation 中
        # 固定 spine 的纯 allocation 计算一致。
        alloc_comp = explorer.compare_allocators(
            prediction_hash=spine_pred,
            stages=("allocation",),
        )
        alloc_dict: dict[str, Any] = {
            "best_allocator": "",
            "best_sharpe": None,
            "allocator_comparison": {},
        }
        if not alloc_comp.is_empty():
            # compare_allocators 按 avg_sharpe 排序；热图和正文报告的是 best_sharpe 最高的分配器，
            # 因此要在此显式重新排名。
            #
            _top = rank_one(alloc_comp, by="best_sharpe", name="allocator")
            alloc_dict["best_allocator"] = _top["allocator"][0]
            alloc_dict["best_sharpe"] = round(float(_top["best_sharpe"][0]), 4)
            for row in alloc_comp.iter_rows(named=True):
                alloc_dict["allocator_comparison"][row["allocator"]] = round(
                    float(row["best_sharpe"]), 4
                )

        # --- 成本 ---
        # 固定 carrier 的案例研究必须基于 spine 预测集计算成本和风险；若此处回退到 None，
        # 就会汇总全样本行——这正是固定项要防止的 cost-defeat-demo 泄漏。
        # 应明确失败，而不是静默泄漏。
        skip_cost_risk = False
        if cs in pin_cost_risk_to_spine and spine_pred is None:
            if not allow_missing_spine:
                raise ValueError(
                    f"{cs!r} is pinned to the spine prediction for cost/risk, but no "
                    f"spine_prediction_hash resolved (empty backtest row or missing "
                    f"column); refusing to silently pool full-universe cost/risk rows."
                )
            # 测试模式的放宽入口：固定 carrier 在测试注册表之外登记
            # （例如 nasdaq 的 cost-feasible ensemble），
            # 因此隔离测试注册表中没有 carrier 行可用于解析 spine。
            # 将成本和风险标记为不适用，而不是汇总全样本行——这与生产环境中的硬性异常所防止的是同一种泄漏
            # （生产环境传入 allow_missing_spine=False）。
            skip_cost_risk = True
        cost_risk_pred = spine_pred if cs in pin_cost_risk_to_spine else None
        cost_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.cost_sensitivity(prediction_hash=cost_risk_pred)
        )
        costs_dict: dict[str, Any] = {
            "actual_bps": cost_bps,
            "breakeven_bps": None,
            "survives_costs": None,
            "gross_sharpe_at_zero": None,
            "net_sharpe_at_actual": None,
            "capacity_usd_10pct": None,
        }
        if not cost_df.is_empty():
            # 零成本上界：
            # 计入任何成本前可达到的最佳 Sharpe，是成本瀑布图中的 gross 端，
            # 与 ``net_sharpe_at_actual`` 配对（同一次成本扫描、相同样本范围）。
            # 二者都是按配置取最大值的上界，
            # 因此按构造 gross >= net（成本提高只会降低每个配置的 Sharpe）。
            zero_rows = cost_df.filter(pl.col("cost_bps") == 0)
            if not zero_rows.is_empty():
                costs_dict["gross_sharpe_at_zero"] = round(float(zero_rows["sharpe"].max()), 4)

            available = sorted(cost_df["cost_bps"].unique().to_list())
            match_bps = None
            for lvl in available:
                if lvl >= cost_bps:
                    match_bps = lvl
                    break
            if match_bps is None and available:
                match_bps = available[-1]

            if match_bps is not None:
                matched = cost_df.filter(pl.col("cost_bps") == match_bps)
                if not matched.is_empty():
                    net_sr = float(matched["sharpe"].max())
                    costs_dict["net_sharpe_at_actual"] = round(net_sr, 4)
                    costs_dict["survives_costs"] = net_sr > 0

            best_per_cost = (
                cost_df.group_by("cost_bps").agg(sharpe=pl.col("sharpe").max()).sort("cost_bps")
            )
            for row in best_per_cost.iter_rows(named=True):
                if row["sharpe"] is not None and row["sharpe"] <= 0:
                    costs_dict["breakeven_bps"] = row["cost_bps"]
                    break
            else:
                if not best_per_cost.is_empty():
                    costs_dict["breakeven_bps"] = float(best_per_cost["cost_bps"].max()) + 10

        # --- 风险 ---
        risk_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.risk_impact(prediction_hash=cost_risk_pred)
        )
        risk_dict: dict[str, Any] = {
            "best_overlay": "none",
            "baseline_sharpe": 0,
            "baseline_max_dd": 0,
            "managed_sharpe": None,
            "managed_max_dd": None,
            "overlay_sharpe_delta": None,
            "worst_drawdown_pct": 0,
            "var_95": 0,
            "cvar_95": 0,
            "overlay_count": 0,
        }
        if not risk_df.is_empty():
            if "baseline_sharpe" in risk_df.columns:
                bs = risk_df["baseline_sharpe"].drop_nulls()
                if len(bs) > 0:
                    risk_dict["baseline_sharpe"] = round(float(bs[0]), 4)

            best_risk = rank_one(risk_df, by="sharpe", name="risk_name")
            risk_dict["best_overlay"] = best_risk["risk_name"][0]
            risk_dict["managed_sharpe"] = round(float(best_risk["sharpe"][0]), 4)
            risk_dict["managed_max_dd"] = round(float(best_risk["max_drawdown"][0] or 0), 4)
            risk_dict["overlay_sharpe_delta"] = round(
                risk_dict["managed_sharpe"] - risk_dict["baseline_sharpe"], 4
            )
            risk_dict["overlay_count"] = len(risk_df)

        # --- 标签（来自 setup.yaml） ---
        labels_dict = {
            "primary": labels_cfg.get("primary", ""),
            "variants": labels_cfg.get("variants", []),
            "n_obs": 0,
            "mean": 0,
            "std": 0,
            "hit_rate": 0,
        }

        # --- 特征（从 features 目录计数） ---
        n_financial = 0
        n_temporal = 0
        for feat_subdir in ["features", "data/features"]:
            feat_dir = case_dir / feat_subdir
            if feat_dir.exists():
                fin_path = feat_dir / "financial.parquet"
                if fin_path.exists():
                    with contextlib.suppress(Exception):
                        n_financial = len(pl.read_parquet_schema(fin_path)) - 2
                temp_path = feat_dir / "model_based.parquet"
                if temp_path.exists():
                    with contextlib.suppress(Exception):
                        n_temporal = len(pl.read_parquet_schema(temp_path)) - 2
                if n_financial > 0:
                    break

        features_dict = {
            "financial": n_financial,
            "temporal": n_temporal,
            "total": n_financial + n_temporal,
            "passed_eval": n_financial + n_temporal,
            "top_3_by_ic": [],
        }

        # --- 选择流程 ---
        best_model_source = backtest_dict.get("best_source", "")
        selection_flow = {
            "validation_selected_label": labels_cfg.get("primary", ""),
            "selection_origin": None,
            "selected_model_id": best_model_source.split("/")[-1] if best_model_source else "",
        }

        # --- 策略评估 ---
        cs_assessment = assessments.get(cs, {})

        # --- 汇总组装 ---
        synthesis_dict[cs] = {
            "meta": meta,
            "pipeline_summary": {
                "labels": labels_dict,
                "features": features_dict,
                "models": models_dict,
                "backtest": backtest_dict,
                "allocation": alloc_dict,
                "costs": costs_dict,
                "risk": risk_dict,
            },
            "strategy_assessment": cs_assessment if cs_assessment else None,
            "selection_flow": selection_flow,
            "variant_analysis": {},
            "signal_sweep": {},
            "next_steps": [],
            "key_findings": [],
        }

    return synthesis_dict


def _family_color_map() -> dict[str, str]:
    """为模型族提供一致的颜色映射。"""
    return {
        "linear": "#4CAF50",
        "gbm": "#FF9800",
        "tabular_dl": "#2196F3",
        "deep_learning": "#9C27B0",
        "latent_factors": "#E91E63",
        "causal_dml": "#795548",
    }

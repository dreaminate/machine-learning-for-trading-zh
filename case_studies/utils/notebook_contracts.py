from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from case_studies.utils.coverage import CrossSectionReport

# 所有回测扫描均排除的模型族——预测结果缺少 y_score 列
_BACKTEST_EXCLUDED_FAMILIES: set[str] = {"causal_dml"}

# `cross_sectional_ic_series` 返回某日系数前所需的最小横截面规模。
# 所有案例研究调用点均为 5；该库的默认值为 10。
IC_MIN_OBS = 5


def require_bool_parameter(name: str, value: object) -> bool:
    """返回 Notebook 开关的值，拒绝所有非 bool 类型。

    Papermill 的原始参数形式（`-r`，即 nb-run 的 `NAME=value`）注入字符串，而字符串 "False" 的真值为真。授权删除已登记结果的开关必须拒绝这种歧义。"""
    if not isinstance(value, bool):
        raise TypeError(
            f"{name} must be True or False, got {value!r} ({type(value).__name__}). "
            f"Leave it out to keep the notebook's default, or pass it typed and spelled exactly "
            f"True or False: nb-run {name}:=False, papermill -p {name} False."
        )
    return value


def defined_ic(frame: pl.DataFrame, ic_col: str = "ic") -> pl.DataFrame:
    """剔除 IC 系列中相关系数未定义的日期。

    若某日期的实体数少于 `IC_MIN_OBS`，或该日所有预测值或所有收益值完全相同，则无法计算秩相关。ml4t-diagnostic 0.1.2 及后续版本会将此类日期
    报告为 null，但 polars 会区分 null 和 NaN，而该版本之前写入的 `daily_metrics.parquet` 文件保存的是 NaN。因此仅调用 `drop_nulls` 无法
    移除 NaN，后续计算的任意均值、标准差或滚动均值都会被它变成 NaN。

    任何从磁盘重新读取 IC 系列或将其传入统计计算的地方，都应使用此函数，而不是 `drop_nulls(ic_col)`。
    """
    if ic_col not in frame.columns:
        return frame
    return frame.filter(pl.col(ic_col).is_not_null() & pl.col(ic_col).is_finite())


# 九个案例研究的 predictions parquet 架构并不统一，因此
# 有效性规则必须先解析各自的列名，才能进行计数。
# 实测：etfs / fx_pairs / us_firm_characteristics 使用 prediction+actual+symbol，
# sp500_equity_option_analytics 使用 y_score+y_true+symbol，cme_futures 则以 product 为键。
_PREDICTION_ALIASES = ("prediction", "y_score", "y_pred", "score")
# 优先选择 `eval_actual`：对于分类标签，存储的 IC 根据连续收益计算；
# `registry/store.py:712-745` 会使用该名称将收益写在类别目标旁边。
# 若先解析 `actual`/`y_true`，就会依据类别列判断日期是否有效，
# 但指标实际使用的是收益列。
_ACTUAL_ALIASES = ("eval_actual", "actual", "y_true", "realized", "target")
_ENTITY_ALIASES = ("symbol", "product", "asset", "entity")


def _first_present(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    return next((a for a in aliases if a in columns), None)


def _is_finite(dtype: pl.DataType, column: str) -> pl.Expr:
    """当列中包含有限实数时为 True，符合 IC 系列的要求。

    Null、NaN 和无穷值都表示该实体不参与当日秩相关。对非浮点列而言，``is_finite`` 没有定义；此时条件只需判断值是否非空。
    """
    if dtype.is_float():
        return pl.col(column).is_not_null() & pl.col(column).is_finite()
    return pl.col(column).is_not_null()


def excluded_families(case_study: str, *, for_backtest: bool = False) -> set[str]:
    return set(_BACKTEST_EXCLUDED_FAMILIES) if for_backtest else set()


def excluded_family_sql(
    case_study: str, family_column: str = "family", *, for_backtest: bool = False
) -> tuple[str, list[str]]:
    excluded = sorted(excluded_families(case_study, for_backtest=for_backtest))
    if not excluded:
        return "", []

    placeholders = ", ".join("?" for _ in excluded)
    return f" AND {family_column} NOT IN ({placeholders})", excluded


# 恒定预测的一折会以两种形式之一进入注册表，测试必须同时覆盖这两种情况。
# 九个注册表中有五个将其存为 NULL；`nasdaq100_microstructure` 则存储一个非规格化数，
# 因为其预测值在显示精度上恒定，但并非逐位相同，
# 所以日频 IC 序列仍然存在，平均值约为 2e-16，而不是变成未定义值。
#
# `1e-12` 不是调参得到的数值，而是一个空区间的中点。2026-09-12 对全部九个注册表的测量结果：
# 24 行小于 1e-12，全部来自 nasdaq 的四种 LASSO/ElasticNet 配置，
# 对应三个连续标签，最小值为 2.0048e-16。任何位置出现的最小合法 |ic|
# 为 3.1941e-07 (`sp500_equity_option_analytics`)，其后依次是 4.0948e-06、4.4127e-06、
# 5.9011e-06 和 6.5706e-06。两组相差九个数量级，
# 因此 1e-12 到 1e-9 之间的任意阈值都会选中完全相同的行，也不会改变其他案例研究的结果。
#
# 测试中还使用 `ic_std`，因为单看 `ic` 无法区分折均值接近零的两种情况。
# `fold_metrics.ic` 是 `ic_result["ic_mean"]` (`registry/metrics.py:121`)，
# 即该折各横截面 Spearman IC 的平均值。因此，若某折排序效果良好、
# 但日频 IC 相互抵消，均值也会接近零。该折是真实结果，不能排除。
# 两种情况的区别在离散程度而非均值：相互抵消的序列具有较大的 `ic_std`，恒定序列则没有。
#
# 2026-09-12 对全部九个注册表共 38,518 条折记录的测量结果：
# 24 条含非规格化 `ic` 的记录，其 `ic_std` 为 1.95e-17 至 2.02e-17；
# 其他记录中最小的 `ic_std` 为 1.69e-03 (`us_equities_panel`)，最大为 0.269。
# 二者相差十四个数量级；所有记录中都不存在 `ic` 非空而 `ic_std` 为空的情况，
# 因此合取条件无需额外的 null 分支。采用这种写法并非因为差距大，
# 而是因为该子句直接检验并排除相互抵消的情况，
# 而非依赖尚未发现反例。
_DEGENERATE_IC_EPS = 1e-12
_DEGENERATE_SUBQUERY = (
    "SELECT prediction_hash FROM fold_metrics WHERE ic IS NULL "
    f"OR (abs(ic) < {_DEGENERATE_IC_EPS} AND ic_std < {_DEGENERATE_IC_EPS})"
)


def degenerate_prediction_sql(prediction_hash_column: str = "p.prediction_hash") -> str:
    """返回一段 SQL 子句，排除任意折上预测值恒定的预测集。

    正则化线性模型（高 ``alpha_frac`` 下的 LASSO / ElasticNet）若在某折将所有系数都压缩为零，该折预测值就恒定，IC 不包含有效信息。此时
    汇总日频 IC 会纳入一个无法排序的折，从而产生偏差（通常偏高），不能视作有效模型结果。此类预测集绝不能被用于回测或后续排行榜。

    **IC 不一定总是 NULL，且只检查 NULL 正是该问题长期隐身的原因。** 若一折的预测值完全相同，相关系数确实未定义，会存为 NULL；若预测值在显示精度上相同、
    但并非逐位相同，则会产生已定义但非规格化的 IC。二者属于同一种缺陷，此子句会同时排除；阈值测量依据见 ``_DEGENERATE_IC_EPS``。

    返回以 ``" AND "`` 开头、可追加到 WHERE 子句的片段；不需要绑定参数。应传入外围查询中表示 ``prediction_hash`` 的列表达式（默认
    ``p.prediction_hash``）。
    """
    return f" AND {prediction_hash_column} NOT IN ({_DEGENERATE_SUBQUERY})"


def degenerate_prediction_hashes(case_dir: Path) -> set[str]:
    """以集合形式返回 ``degenerate_prediction_sql`` 排除的预测集。

    规则和数据来源相同，供需要解释排除原因、而非直接应用 SQL 子句的调用方使用。样本群体在拟合前声明，退化问题则只能在拟合后观察到；因此核对已声明
    样本与排行榜时必须允许排行榜丢弃这些记录，否则会将正确的排除误报为成员缺失。若注册表或数据表不存在，则返回空集合。
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='fold_metrics'"
        ).fetchone():
            return set()
        return {row[0] for row in db.execute(f"SELECT DISTINCT {_DEGENERATE_SUBQUERY[7:]}")}


def incompletely_registered_predictions(case_dir: Path, hashes: Iterable[str]) -> dict[str, str]:
    """返回 ``hashes`` 中已登记但尚未完成的成员，以及每个成员缺少的内容。

    ``prediction_metrics`` 中的汇总行并不能证明预测集已经到齐。覆盖信息、汇总指标和逐折指标分别写入，因此运行若在写入过程中中断，会留下一个被所有
    指标查询返回、却被 `PredictionResult.complete` 拒绝的哈希。此时若排行榜只读取汇总指标，就会基于该成员已完成的折评分；较短的窗口也更容易。

    检查覆盖状态是否为 ``complete``、每个预期折是否都有一条 ``fold_metrics`` 记录，以及预测 parquet 文件是否存在。完全没有覆盖记录的成员不在此报告——
    见 :func:`predictions_without_coverage`，该函数会区分证据缺失和运行中途停止。这里仅检查文件是否存在，不读取内容：`PredictionResult.complete`
    会重新计算文件摘要；若调用方每次运行都要对一千个成员执行此操作，会产生数分钟 I/O。而该检查发现的是登记后文件损坏，不是这里关注的登记中断。产物
    已删除或从未写入的成员则是另一问题：注册表仍会列出它，排行榜仍会为其排名，而 `load_predictions` 会静默地返回空结果。

    对未完成的成员返回 ``{hash: reason}``；若所有成员均已到齐，或注册表没有覆盖表可供核验，则返回空字典。
    """
    run_log = Path(case_dir) / "run_log"
    db_path = run_log / "registry.db"
    predictions_dir = run_log / "predictions"
    wanted = sorted(set(hashes))
    if not wanted or not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"prediction_coverage", "fold_metrics"} <= tables:
            return {}
        # 读取计数，而不只读 `status`。
        # `status` 是存储的判定，已存储行无法与之矛盾：
        # 覆盖不完整时登记会抛出异常；
        # 且生产环境中的 `allow_partial` 默认均为 False，
        # 因此被拒绝的评估不会写入；全部九个注册表的 6,480 行中，
        # 该列均为 `complete`。单独读取它只会重复行本身已表达的信息，
        # 而计数才是得出该状态的证据；行中的计数可能与状态相矛盾。
        #
        # 在当前语料中，计数不会与状态矛盾；本次修改也不是为了解决该问题。
        # 2026-09-18 的测量显示，以下五项信号在全部 6,480 行中均正常：
        # `n_missing`、`n_extra` 和 `n_duplicates` 均为零，两个摘要相等且非空；
        # 其中也包括 `sp500_equity_option_analytics` 中被 `prediction_admissibility`
        # 判为不合格的 140 个成员。所有信号都依据同一个 `expected_keys` 计算，
        # 即模型族适配器自行准备的框架，因此即使预测结果缩小了自己声明的样本空间，
        # 也会在这些指标上与自身一致。
        # 样本空间声明的比较由 `prediction_admissibility` 执行，结果现已记录在该表的列中。
        coverage = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT prediction_hash, status, n_folds_expected, n_missing, n_extra, "
                "n_duplicates, expected_key_digest, actual_key_digest FROM prediction_coverage"
            )
        }
        folds = dict(
            db.execute("SELECT prediction_hash, COUNT(*) FROM fold_metrics GROUP BY 1").fetchall()
        )
    short: dict[str, str] = {}
    for member in wanted:
        if member not in coverage:
            # 不在此处报告。完全没有覆盖记录不能证明运行中断：
            # 覆盖信息是后续迁移新增的，
            # 因此迁移之前写入的注册表，或写指标时未写覆盖信息的生产方，都会留下缺失记录，
            # 而预测集本身仍可能完整。etfs 上的测量结果中，全部 40 个此类成员
            # 都有自己的 `prediction_sets` 记录和 parquet 文件。`predictions_without_coverage`
            # 会单独报告这些成员，将其视为证据缺口，而非运行未完成。
            continue
        status, expected, n_missing, n_extra, n_duplicates, want_digest, got_digest = coverage[
            member
        ]
        actual = folds.get(member, 0)
        artifact = predictions_dir / member / "predictions.parquet"
        gaps = [
            f"{count} {name}"
            for count, name in (
                (n_missing, "missing"),
                (n_extra, "extra"),
                (n_duplicates, "duplicate"),
            )
            if count
        ]
        if gaps:
            short[member] = "coverage " + ", ".join(gaps) + " key(s)"
        elif want_digest != got_digest:
            short[member] = "coverage key set differs from the expected one"
        elif status != "complete":
            short[member] = f"coverage {status}"
        elif expected is not None and actual != expected:
            short[member] = f"{actual} of {expected} folds scored"
        elif not artifact.is_file():
            short[member] = "no predictions.parquet"
    return short


def predictions_without_coverage(case_dir: Path, hashes: Iterable[str]) -> set[str]:
    """返回注册表中没有 ``prediction_coverage`` 记录的 ``hashes`` 成员。

    此函数与 :func:`incompletely_registered_predictions` 分开，是因为两种情况表面相似，处理方式却相反。覆盖记录若不为 ``complete``，或实际折数少于
    该记录声明的预期折数，说明运行中途停止，不得参与排名。缺少覆盖记录属于证据缺口：``prediction_coverage`` 是后续迁移新增的，所以迁移之前写入的
    注册表，或写指标时未写覆盖记录的生产方，会留下缺行，但预测集本身可能完整。在 etfs 上实测，全部 40 个此类成员都同时有 ``prediction_sets`` 记录
    和对应 parquet 文件。

    报告这些成员，但不要因此拒绝运行。若注册表或数据表不存在，则返回空集合，因为二者都不能说明任何特定成员的情况。
    """
    db_path = Path(case_dir) / "run_log" / "registry.db"
    wanted = set(hashes)
    if not wanted or not db_path.is_file():
        return set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_coverage'"
        ).fetchone():
            return set()
        covered = {row[0] for row in db.execute("SELECT prediction_hash FROM prediction_coverage")}
    return wanted - covered


def prediction_members_in_force(
    study,
    case_dir: Path | None = None,
    *,
    candidates: Iterable[str] | None = None,
) -> tuple[frozenset[str] | None, list[str]]:
    """返回注册表当前各样本群体发布的全部预测集，以及应输出的说明。

    下游扫描不会指定来源模型族，而是对所有可用成员排名，因此此处的问题不是 `declared_population_members` 所问的“这些声明名称能否解析”，而是
    “当前到底有哪些成员有效”。答案分两步确定，任一步单独执行都不够。

    样本群体不可变，且每一代记录都仍可读取，因此直接从注册表构建候选池会将重新拟合的配置重复计入：读取路径没有按替代关系筛选
    （`case_studies/utils/registry/queries.py` 中没有出现 ``supersed``），导致已发布榜首看起来包含的独立策略数多于实际数量。通过
    `OfficialPopulation.one` 解析每个已发布名称，可得到没有后续替代记录的那一代；若替代链分叉，它会拒绝而不是猜测。之后仍需扣除已退役成员，因为
    缩减或预览运行会冻结当天目录的快照，并永久以自己的名称保持生效；仅取并集会通过仍列出旧代的冻结名称再次纳入已退役记录。

    若成员已登记但尚未完成，则按 :func:`incompletely_registered_predictions` 的规则拒绝——用于选择的候选池不能包含一个评估折数少于所要求折数的成员。

    ``candidates`` 是调用方实际可能处理的成员；传入它，才能检查扫描自身的候选池，而不是遍历整个注册表。若不提供，在
    ``nasdaq100_microstructure/14_backtest`` 中就会读取所有标签发布的 784 个成员：``predictions.parquet`` 共 94.3 GB，每个读取耗时
    11.0 s，首个回测开始前就需 **8,608 s**。但该运行实际只扫描其中 162 个，因为另 537 个属于 ``fwd_ret_60m``、``fwd_ret_5m`` 和
    ``fwd_dir_15m``，该运行永远不会处理这些标签。68% 的读取用于调用方已排除的记录，而且单元中的所有 ``print`` 都在此函数返回后才执行，观察者
    因此会连续两个半小时看不到输出。

    该参数缩小检查范围，而不减少检查内容。调用方可能选中的每个成员仍会接受之前的全部检查，包括下方的拒绝条件；变化只在于不再检查本次运行无法处理的
    成员。另有一点行为变化：未扫描标签下的不完整成员不再导致当前运行拒绝。此拒绝条件用于保护选择结果，而无法被选中的成员不会影响该选择；此前的行为
    只是对注册表的附带预警，并非本次运行的保障；实际扫描该标签时仍会拒绝。

    若注册表未发布任何样本群体（如测试夹具或读者的干净副本，没有可用于筛选的声明），则返回 ``None`` 和一条说明。此处返回 ``None`` 而非空集合，
    因为调用方会将结果直接传给 ``prediction_hashes`` 参数，该参数将 ``None`` 解释为不限定范围；若传空集合，就会把“无筛选条件”误解为“无任何成员可用”，
    并将零候选池作为普通结果报告。
    """
    from case_studies.research import (
        OfficialPopulation,
        published_population_names_at,
        superseded_members_at,
    )

    # 本研究读取的注册表仅在规范层级下为 `study.root`：
    # 预览时 `root` 仍指向案例目录，
    # 而写入发生在别处，因此通过它查询会返回规范样本群体。随后预览会用 866 个哈希筛选自己的预测集，
    # 但该注册表一个也没有，因此会在拥有 247 个预测集的注册表上报告 "No predictions found"——
    # 正是此函数说明会返回 None 的状态。`declared_population_members` 也接收目录，原因相同；
    # 此处此前只接收了 study。2026-09-06 实测。
    root = case_dir if case_dir is not None else study.root
    names = sorted(published_population_names_at(root))
    if not names:
        return None, [
            f"{root} publishes no official populations, so no supersession filter is "
            "applied: the candidate pool rests on catalog admissibility alone."
        ]
    published: set[str] = set()
    for name in names:
        published.update(OfficialPopulation.one(study, name=name).members)
    members = frozenset(published - superseded_members_at(root))
    if candidates is not None:
        members = members & frozenset(candidates)

    # 样本群体在成员拟合前就已记录，
    # 因此当前有效并不能证明成员已经完成。
    # 此处的每个调用方都会对返回结果排名，并据此筛选；未完成成员只按已完成的折评分，
    # 窗口较短更容易，误差因此会使其排名靠前。安全的处理方式只有拒绝：
    # 无法绕过该成员排名，而不说明候选池已发生变化。
    short = incompletely_registered_predictions(root, members)
    if short:
        named = ", ".join(f"{member}: {why}" for member, why in sorted(short.items())[:5])
        raise RuntimeError(
            f"{len(short)} member(s) of the populations in force are registered but "
            f"unfinished: {named}. Selecting from this pool would compare a partial run "
            "against complete ones."
        )
    uncovered = predictions_without_coverage(study.root, members)
    notes = (
        [
            f"{len(uncovered):,} of {len(members):,} members carry no prediction_coverage row. "
            "They are ranked; the gap is in the registry, not in the run. A member that does "
            "carry one is not thereby shown to cover the cross-section its peers ranked - that "
            "row compares a prediction against the keys its own family's adapter prepared, and "
            "the declared-universe comparison is the one recorded in prediction_admissibility."
        ]
        if uncovered
        else []
    )

    # 上方的注册表检查用于确认是否存在完整性记录。
    # 此处检查产物是否实际存在，
    # 并检查 `ic_n_days` 无法反映的标的轴。某成员只覆盖横截面的一部分时，
    # 会从候选池中剔除，而不是继续排名；原因与上方拒绝未完成成员相同：
    # 样本范围更窄更容易，误差会使其排名靠前。
    # 这里选择剔除而非拒绝，
    # 是因为这属于模型本身的特性，候选池仍可在没有它的情况下排名；
    # 但绝不能静默剔除，说明中必须列出每个成员
    # 及其覆盖缺口。
    # 缩减层级登记的运行在此没有分母，因此既不测量，也不剔除。
    # 仍需报告，因为未检查与通过检查是不同状态，而说明是唯一能体现这一差异的地方。
    reduced = _reduced_tier_members(root, members)
    if reduced:
        notes.append(
            f"{len(reduced):,} of {len(members):,} members were not measured for "
            f"cross-sectional coverage: {sorted(reduced.values())[0]}. They are ranked."
        )
    from case_studies.utils.coverage import BACKTEST_COVERAGE_MINIMUM

    measured, unevaluable = measure_prediction_cross_sections(
        root, [member for member in members if member not in reduced], case_study=study.case_study
    )
    short = {
        phash: report.summary()
        for phash, report in measured.items()
        if report.accountable_coverage < BACKTEST_COVERAGE_MINIMUM
    }
    short.update(unevaluable)
    if short:
        members = frozenset(members - short.keys())
        listed = "; ".join(
            f"{member} {reason.splitlines()[0]}" for member, reason in sorted(short.items())[:5]
        )
        more = f" (+{len(short) - 5} more)" if len(short) > 5 else ""
        notes.append(
            f"{len(short):,} member(s) were dropped from the candidate pool for covering less "
            f"than the cross-section their feature panels offered them: {listed}{more}"
        )
    notes.extend(
        record_prediction_admissibility(root, admitted=members, short=short, measured=measured)
    )
    if not members:
        raise RuntimeError(
            f"every member of the populations in force at {root} was dropped for incomplete "
            f"cross-sectional coverage ({len(short)} of them). There is nothing left to rank, "
            "and ranking the survivors of a universe filter against each other would not be a "
            f"comparison. Reasons:\n" + "\n".join(sorted(short.values()))
        )
    return members, notes


def record_prediction_admissibility(
    root: Path | str,
    *,
    admitted: Iterable[str],
    short: Mapping[str, str],
    measured: Mapping[str, CrossSectionReport] | None = None,
) -> list[str]:
    """记录本次测量结果，供解析器读取，避免自行猜测。

    扫描会按实际提供给成员的特征面板检查覆盖范围，载体解析器无法做到这一点：`full_coverage_prediction_sql` 的标准是决策日数，一个只对半数资产评分、
    但覆盖每天的模型族仍会达到相同的日数，并与较窄的横截面进行排名。因此，解析器原先的规则比扫描宽松，扫描拒绝回测的预测仍可能成为案例研究的载体。

    若在解析器内部重新计算检查结果，每个策略分析笔记本都要支付一次扫描启动成本；而两份实现只能靠人工检查保持一致，正是这种安排导致了逻辑分歧。此函数
    将结果记录在两个流程都能读取的位置。

    只写入已测量的成员。扫描未处理的成员保持缺失，不会被视为已允许；:func:`selectable_validation_candidates` 只剔除明确记录为未允许的成员——因此，
    尚未执行过扫描的注册表会保留当前候选池，登记本身不会清空候选池。

    返回说明，而非拒绝信号。读者打开只读注册表副本是正常情况，扫描结果本身也不依赖该记录是否成功写入。
    """
    from datetime import UTC, datetime

    from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL, _migrate_registry

    admitted = sorted(set(admitted))
    if not admitted and not short:
        return []
    db_path = Path(root) / "run_log" / "registry.db"
    if not db_path.is_file():
        return []
    recorded_at = datetime.now(UTC).isoformat()
    commit = _git_commit_or_none()
    measured = measured or {}

    def counts(member: str) -> tuple[int | None, ...]:
        """将已声明的分母与实际交付的分子并列；未测量时则返回 null。

        没有报告的成员——即完全无法评估覆盖率的成员——存储 null，而不是零：已声明为零且实际交付为零属于一次测量；“从未测量”则不是。
        """
        report = measured.get(member)
        if report is None:
            return (None, None, None, None, None)
        return (
            report.expected,
            report.delivered,
            report.achievable,
            report.delivered_achievable,
            report.entities_declared,
        )

    rows = [(member, 1, None, recorded_at, commit, *counts(member)) for member in admitted]
    rows += [
        (member, 0, reason, recorded_at, commit, *counts(member))
        for member, reason in sorted(short.items())
    ]
    try:
        with closing(sqlite3.connect(str(db_path))) as db:
            db.executescript(REGISTRY_SCHEMA_SQL)
            _migrate_registry(db)
            db.executemany(
                "INSERT INTO prediction_admissibility "
                "(prediction_hash, admitted, reason, recorded_at, git_commit, "
                " n_declared, n_delivered, n_offered, n_delivered_offered, n_entities_declared) "
                "VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(prediction_hash) DO UPDATE SET "
                "admitted=excluded.admitted, reason=excluded.reason, "
                "recorded_at=excluded.recorded_at, git_commit=excluded.git_commit, "
                "n_declared=excluded.n_declared, n_delivered=excluded.n_delivered, "
                "n_offered=excluded.n_offered, "
                "n_delivered_offered=excluded.n_delivered_offered, "
                "n_entities_declared=excluded.n_entities_declared",
                rows,
            )
            db.commit()
    except sqlite3.Error as failure:
        return [
            f"the cross-sectional coverage result was not recorded in {db_path}: {failure}. "
            "The pool this run selects from is unaffected; the carrier resolver will fall back "
            "to its own weaker bar for these members."
        ]
    return []


def predictions_the_sweep_refused(case_dir: Path | str) -> dict[str, str]:
    """返回扫描测量后剔除的成员及剔除原因。

    这是 :func:`record_prediction_admissibility` 所记录内容的补集。没有记录不代表已获准：扫描尚未测量的成员在此没有记录，调用方应保持其原有状态，不能
    把未记录当作任何一种结论。若注册表或数据表不存在（例如测试夹具、读者的干净副本，或最后一次扫描发生在该表建立之前的注册表），则返回空字典。
    """
    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_admissibility'"
        ).fetchone():
            return {}
        return {
            row[0]: row[1] or "measured short of the cross-section its feature panels offered"
            for row in db.execute(
                "SELECT prediction_hash, reason FROM prediction_admissibility WHERE admitted = 0"
            )
        }


def _git_commit_or_none() -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _reduced_tier_members(
    case_dir: Path | str,
    members: Iterable[str],
) -> dict[str, str]:
    """返回以缩减层级登记、因而无法在此计算覆盖分母的成员。

    ``undercovered_prediction_members`` 会按案例研究的特征面板评估成员覆盖率，而缩减运行并没有获得完整面板。``Study.activate`` 会将规范案例目录中的
    ``features`` 和 ``labels`` 符号链接到预览工作区，因此读取时看到的是完整资产池，但运行实际只获得其中一部分。2026-09-09 在
    ``~/ml4t/artifacts/smoke/etfs/.preview/etfs`` 上实测：247 个成员、100 只 ETF 的面板，缩减配置从 ``max_symbols: 8`` 降至 5 只标的。
    若仍按完整面板计量，每个成员都会显得覆盖不足，247 个都会被剔除，候选池随之抛出 "nothing left to rank"——而该 smoke 运行本就是每个阶段
    运行前的自检，因遵循配置运行而失败。

    **应依据执行层级，而非 spec。** 对 ``linear``、``gbm`` 和 ``tabular_dl``，``input_data_spec`` 包含 ``max_symbols`` 和 ``symbols``；
    但 ``deep_learning`` 和 ``latent_factors`` 使用完全不同的结构——``{files, input_digest, version}``——其中根本没有声明资产池。因此，从 spec 中读取
    缩减信息会测量三个模型族、静默跳过另外两个；若再给这两个模型族添加资产池键，就会改变整体参与哈希的 ``computation``，并重新计价它们已登记的
    每次运行。``execution_tier`` 位于训练记录中，已是缩减运行声明的一部分，而且适用于所有模型族。

    返回这些成员，使调用方能说明它们尚未测量，而不是将其标记为覆盖不足：覆盖不足表示运行丢失了已提供的行；缩减运行一开始就没有获得被缩减的部分。
    没有层级字段的记录属于规范运行——该列新增之前，这正是所有记录的含义。
    """
    case_dir = Path(case_dir)
    db_path = case_dir / "run_log" / "registry.db"
    wanted = list(members)
    if not wanted or not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        placeholders = ",".join("?" * len(wanted))
        rows = db.execute(
            f"""SELECT p.prediction_hash, t.execution_tier
                FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash IN ({placeholders})""",
            wanted,
        ).fetchall()
    return {
        phash: (
            f"registered at execution tier {tier!r}, which is offered a reduced universe "
            "while the feature panel beside it is the canonical one"
        )
        for phash, tier in rows
        if tier is not None and tier != "canonical"
    }


def _declared_folds(spec_json: str | None) -> tuple[int, ...] | None:
    """返回训练 spec 声明运行的折索引；未作声明时返回 ``None``。

    此处返回 ``None``，而非空元组：若 spec 不包含 ``computation.cv.folds``，就没有声明折轴信息，调用方应回退到配置读取，而不是与空集合比较。
    """
    if not spec_json:
        return None
    try:
        cv = json.loads(spec_json).get("computation", {}).get("cv", {})
    except (TypeError, ValueError):
        return None
    declared = cv.get("folds") if isinstance(cv, dict) else None
    if not isinstance(declared, list):
        return None
    indices = [
        int(entry["fold"])
        for entry in declared
        if isinstance(entry, dict) and isinstance(entry.get("fold"), int)
    ]
    return tuple(sorted(set(indices))) or None


def _persistent_panel_entities(
    spec_json: str | None,
    panel: pl.DataFrame,
    *,
    family: str,
    config: str,
) -> dict[int, list[str]] | None:
    """返回每折面板构建器纳入的实体；若全部实体均被纳入，则返回 ``None``。

    只有 ``latent_factors.PERSISTENT_PANEL_MODELS`` 中的模型会构建稠密面板，也只有它们会在拟合前拒绝某个实体。其他模型均纳入所有实体；``None``
    就表示这一点，保护逻辑无需改变。

    此处重新计算纳入实体集合，而不从成员记录读取，因为成员没有保存此声明——``predictions.parquet`` 旁没有 sidecar 说明输入了哪些实体。只有在规则
    唯一时，重新计算才可靠：``prepare_panel_data`` 自身调用的函数就是 ``eligible_persistent_entities``，因此此处不会得出与面板构建器不同的答案。
    计算成本也很低：每折只需对面板执行一次 group-by；相比之下，本函数已为每个成员读取 120 MB 的 parquet，且该检查不会用于其他配置的成员。
    """
    # 在此处导入的原因与下方导入 `coverage` 相同：`coverage` 会从本模块导入，
    # 因此在模块顶层导入任一方都会形成循环依赖。
    from case_studies.utils.coverage import _normalize_time
    from case_studies.utils.persistent_panel import (
        PERSISTENT_PANEL_MODELS,
        eligible_persistent_entities,
    )

    if family != "latent_factors" or config not in PERSISTENT_PANEL_MODELS:
        return None
    if not spec_json:
        return None
    try:
        folds = json.loads(spec_json).get("computation", {}).get("cv", {}).get("folds")
    except (TypeError, ValueError):
        return None
    if not isinstance(folds, list):
        return None

    session = _normalize_time(panel.get_column("session"))
    keys = panel.select(pl.col("entity").cast(pl.String)).with_columns(session.alias("session"))
    admitted: dict[int, list[str]] = {}
    for entry in folds:
        if not isinstance(entry, dict) or not isinstance(entry.get("fold"), int):
            continue
        start, end = entry.get("train_start"), entry.get("train_end")
        if not isinstance(start, str) or not isinstance(end, str):
            # 未声明训练窗口的折无法缩小范围；
            # 若自行猜测，就会按无人声明过的分母核算该成员。
            return None
        window = keys.filter(
            (pl.col("session") >= _parse_declared(start))
            & (pl.col("session") <= _parse_declared(end))
        )
        if window.is_empty():
            return None
        admitted[int(entry["fold"])] = (
            eligible_persistent_entities(window, entity_col="entity", date_col="session")
            .get_column("entity")
            .to_list()
        )
    return admitted or None


def _parse_declared(stamp: str) -> datetime:
    """返回 spec 声明的折边界，并转换为与 ``_normalize_time`` 一致的无时区 datetime。"""
    parsed = datetime.fromisoformat(stamp)
    return parsed.replace(tzinfo=None) if parsed.tzinfo is not None else parsed


def undercovered_prediction_members(
    root: Path,
    members: Iterable[str],
    *,
    case_study: str,
    minimum: float | None = None,
) -> dict[str, str]:
    """返回当前有效成员中，覆盖范围不足以涵盖所提供横截面的成员。

    根据 :func:`measure_prediction_cross_sections` 的测量结果筛选；具体数字由该函数计算。单独实现此函数，是因为多数调用方需要阈值判断，而其返回的原因
    文本也会显示在拒绝信息中。

    上方的 ``full_coverage_prediction_sql`` 询问类似问题，但采取相对比较：保留 ``ic_n_days`` 在同一模型族和标签中达到最大值的记录。若所有候选项都
    同样缺失，它无法发现这一缺口；若缺失发生在*标的*维度，它也无法发现，因为 ``ic_n_days`` 计量的是决策日期。只覆盖一半资产但覆盖所有日期的模型族，
    会与覆盖全部资产的模型族并列排名。

    此函数直接读取产物：对每个成员，将实际提供的 ``(symbol,
    timestamp)`` 对与其标签声明的集合比较，并进一步限制在特征面板实际提供的范围内，
    使模型族只为丢失的数据负责，而不为从未获得的数据负责。覆盖不足时返回 ``{hash: reason}``；所有成员完整时返回空结果。

    无法评估覆盖率的成员会按覆盖不足返回，而不是视为通过；``coverage.py`` 对自身也声明了同一规则。
    """
    # 在此处导入而不放在模块顶层：`coverage` 会从本模块导入 `_first_present` 和
    # `_is_finite`，因此在顶层导入会形成循环依赖。
    from case_studies.utils.coverage import BACKTEST_COVERAGE_MINIMUM

    threshold = BACKTEST_COVERAGE_MINIMUM if minimum is None else minimum
    measured, unevaluable = measure_prediction_cross_sections(root, members, case_study=case_study)
    short = {
        phash: report.summary()
        for phash, report in measured.items()
        if report.accountable_coverage < threshold
    }
    short.update(unevaluable)
    return short


def measure_prediction_cross_sections(
    root: Path,
    members: Iterable[str],
    *,
    case_study: str,
) -> tuple[dict[str, CrossSectionReport], dict[str, str]]:
    """针对标签声明的横截面，测量每个成员实际交付的横截面。

    返回可测量成员的报告，以及无法测量成员的原因。此函数与阈值判断分离，使计算值可以传给 :func:`record_prediction_admissibility`；注册表中只有该处
    保存声明的分母。``prediction_coverage.n_expected`` 不是该分母：它由模型族适配器根据其准备的折输入生成，只表示模型输出了计划输出的内容。
    两者针对同一批预测，却可能明显不同——在 ``sp500_equity_option_analytics`` 上，本测量判定不合格的 140 个成员均有
    ``prediction_coverage`` 记录，状态为 ``complete``、``n_missing = 0``，且其 ``n_expected`` 恰好等于本测量中缩小后的分子。

    通过测量的成员也会返回报告：若读者要比较 126,458 与 248,460，就同样需要通过测量成员的记录和未通过成员的记录。
    """
    # 在此处导入而不放在模块顶层：`coverage` 会从本模块导入 `_first_present` 和
    # `_is_finite`，因此在顶层导入会形成循环依赖。
    from case_studies.utils.coverage import (
        CoverageError,
        check_prediction_cross_section,
        feature_panel_keys,
    )

    root = Path(root)
    db_path = root / "run_log" / "registry.db"
    wanted = list(members)
    if not wanted or not db_path.is_file():
        return {}, {}

    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        placeholders = ",".join("?" * len(wanted))
        # `training_runs` 没有 `case_study` 列——一个注册表只属于一个案例研究，
        # 因此案例标识属于所读取的目录，而不是其中的某一行。
        # 在此处选取该列会使每个已有数据的注册表都触发 `sqlite3.OperationalError`，
        # 也就是每次确实有内容需要检查时都会出错。
        rows = db.execute(
            f"""SELECT p.prediction_hash, p.split, t.label, t.family, t.config_name, t.spec_json
                FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash IN ({placeholders})""",
            wanted,
        ).fetchall()

    # 分母是特征面板，而非每个运行自己的 `expected_prediction_keys`。
    # 运行会在拟合前声明其键构建器认为可以评分哪些键；看起来可以据此核算，
    # 但序列模型无法对短于回看期的窗口评分，
    # 因此其声明集合按构造就小于特征面板，
    # 按特征面板测量似乎会把预热期也算作缺失。
    #
    # 2026-09-09 在 sp500_equity_option_analytics/fwd_ret_10d/validation 上进行测量，
    # 采用金融特征面板，每个模型族一组：
    #
    #     模型族          可达范围覆盖率  未评分实体     部分评分实体
    #     linear             100.0%           1              302
    #     gbm                100.0%           1              302
    #     tabular_dl         100.0%           1              302
    #     latent_factors      91.3%          72              239
    #     deep_learning       65.0%         262               45
    #
    # 预热期会表现为部分评分，deep_learning 有 45 个此类标的。
    # 它完全无法评分的有 548 个标的中的 262 个：它按 286 个标的的横截面排名，
    # 而 gbm 按 548 个排名；两者的 Sharpe 不可比较。
    # 若按模型自身的声明核算，就会报告为完整——
    # 262 个标的正是在该声明集合中被删去的。
    # 这也不是过时产物：#857 之后登记的、将序列窗口放入日历的运行
    # 仍显示相同的 64.9%。
    #
    # `coverage.py` 中的 `feature_panel_keys` 是该分母的唯一实现。
    # 以前有两处：
    # `load_backtest_predictions` 在加载时也以相同方式测量覆盖范围，
    # 而此注释曾要求两处结果一致。它们不可能不一致，因为该函数在仓库中没有任何调用方——
    # 它应用的排除规则看似生效，实际上并未执行。该函数已删除；
    # 只有确有调用时，第二套分母实现才有存在价值。
    # 折轴来自运行自身的 spec，而非配置文件。
    # `declared_sessions` 从 `config/setup.yaml` 读取折窗口，文件会列出所有配置折，
    # 无论运行实际要求执行哪些折。
    # 因此只拟合部分折的运行也会被要求为从未要求生成的折负责。
    # 当前所有规范运行都声明完整列表，对它们而言缩小范围不会改变结果；
    # 触发该逻辑的形式是三个案例研究中出现的 `splits[:MAX_FOLDS]`。
    # 标的轴仍取自特征面板，因此若某模型族在其运行的折内丢失了一些标的，仍会按这些标的核算。
    panel = feature_panel_keys(root)
    measured: dict[str, CrossSectionReport] = {}
    unevaluable: dict[str, str] = {}
    for phash, split, label, family, config, spec_json in rows:
        path = root / "run_log" / "predictions" / phash / "predictions.parquet"
        if not path.is_file():
            continue

        try:
            report = check_prediction_cross_section(
                pl.read_parquet(path),
                case_study,
                label,
                split=split,
                case_dir=root,
                input_panel=panel,
                # 留出集只有一个窗口；`declared_cross_section` 将其
                # 标记为 `fold=None`，而留出集 spec 携带交叉验证构建器给出的整数编号，
                # 即 etfs 中的 8 和 sp500_options 中的 2。按该编号筛选会清空横截面，
                # 并将一个完整的留出成员报告为不可评估，
                # 继而将其剔除。折轴属于验证集的判断范畴；留出集只有一个
                # 窗口，且只有配置声明了该窗口。
                folds=None if split == "holdout" else _declared_folds(spec_json),
                # 标的轴仅适用于一个会在拟合前缩小标的范围的模型族。
                # 其他所有成员均为 `None`，检查行为因此保持原样。
                eligible_entities=(
                    None
                    if split == "holdout"
                    else _persistent_panel_entities(spec_json, panel, family=family, config=config)
                ),
                source=f"{family}/{config}",
            )
        except CoverageError as exc:
            unevaluable[phash] = f"coverage could not be evaluated: {exc}"
            continue
        measured[phash] = report
    return measured, unevaluable


def full_coverage_prediction_sql(
    prediction_set_alias: str = "p",
    training_run_alias: str = "t",
    prediction_metric_alias: str = "pm",
    population_subquery: str | None = None,
) -> str:
    """返回 SQL 子句，为每个模型族和标签保留覆盖范围最大的行。

    某模型族的检查点可能在少于其他检查点的决策日期上完成评估，即便逐折 IC 均非 NULL。将这些行与覆盖完整的检查点比较或选择会改变评估样本。因此，
    可用数据集只保留在相同 ``(split, family, label)`` 组中 ``ic_n_days`` 达到最大值的行。若提供 ``population_subquery``，最大值会在明确锁定的
    预测样本群体内部计算，而不是跨已退役身份计算。

    外层查询必须使用提供的别名连接 ``prediction_sets``、``training_runs`` 和 ``prediction_metrics``。返回片段以 ``" AND "`` 开头。
    ``population_subquery`` 所需的绑定参数应由外层查询提供。
    """
    population_clause = ""
    if population_subquery is not None:
        population_clause = f" AND p_full.prediction_hash IN ({population_subquery})"
    return f"""
        AND {prediction_metric_alias}.ic_n_days IS NOT NULL
        AND {prediction_metric_alias}.ic_n_days = (
            SELECT MAX(pm_full.ic_n_days)
            FROM prediction_sets p_full
            JOIN training_runs t_full
              ON p_full.training_hash = t_full.training_hash
            JOIN prediction_metrics pm_full
              ON p_full.prediction_hash = pm_full.prediction_hash
            WHERE p_full.split = {prediction_set_alias}.split
              AND t_full.family = {training_run_alias}.family
              AND t_full.label = {training_run_alias}.label
              {population_clause}
        )
    """


def canonical_coverage_days(
    case_study: str,
    label: str,
    split: str,
    prediction_hash: str,
    case_dir: Path | None = None,
) -> int | None:
    """统计预测集在 ``canonical_window`` 中*可评分*的决策日期数。

    登记时存入 ``prediction_metrics`` 的 ``ic_n_days`` 会统计写入阶段传给指标函数的预测 parquet 中所有日期；若预测集早于 CV 窗口变更，
    这些日期可能超出*当前* ``canonical_window``。若直接比较原始存储计数，会使 ``full_coverage_prediction_sql`` 排除掉建模窗口覆盖范围与其他
    预测集完全相同、仅在窗口外多出日期的预测集。

    此函数直接从预测 parquet 重算覆盖日期数，并限制在窗口内，供 ``resolve_best_predictions`` / ``resolve_best_backtest_runs`` 的
    ``coverage_window="canonical"`` 路径使用。

    **只有横截面可评分的日期才会计入。** 这与 ``ic_n_days`` 的口径一致；该字段统计 ``cross_sectional_ic_series`` 实际生成系数的日期，而该函数要求
    至少 ``min_obs`` 个实体同时具有有限预测值*和*有限实现收益，否则当天值为 null。若只统计存在行的日期，某预测集可能每天都有一行、但部分日期只有
    两个可用名称；这会让它看起来覆盖完整，而原始评分路径会正确将这些日期排除，两种计数再被拿来比较。所有案例研究调用点的 ``min_obs`` 均为 5。

    若窗口、parquet 或有效性规则所需列不可用，则返回 ``None``。调用方必须将其视为“无法评估”，而不是零覆盖。
    """
    from case_studies.utils.cv_window import canonical_window
    from utils.paths import get_case_study_dir

    window = canonical_window(case_study, label, split=split)
    if window is None:
        return None
    if case_dir is None:
        case_dir = get_case_study_dir(case_study)
    path = case_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
    if not path.exists():
        return None
    cols = pl.scan_parquet(path).collect_schema().names()
    date_col = "timestamp" if "timestamp" in cols else ("date" if "date" in cols else None)
    if date_col is None:
        return None
    prediction_col = _first_present(cols, _PREDICTION_ALIASES)
    actual_col = _first_present(cols, _ACTUAL_ALIASES)
    if prediction_col is None or actual_col is None:
        return None
    entity_col = _first_present(cols, _ENTITY_ALIASES)

    selected = [date_col, prediction_col, actual_col] + ([entity_col] if entity_col else [])
    frame = pl.scan_parquet(path).select(selected).collect()
    if frame.is_empty():
        return 0

    # 必须在分组前转换为日历日期，不能在分组后转换：
    # 日内案例研究中的列类型是 Datetime，同一天的每个时间戳都不同，
    # 因此若先分组，就会把一个决策日期重复计数，
    # 使计数无法再与其所替代的日频 `ic_n_days` 比较。
    if frame.schema[date_col] != pl.Date:
        try:
            frame = frame.with_columns(pl.col(date_col).cast(pl.Date))
        except pl.exceptions.PolarsError:
            # 名为 `timestamp` 但不是日历日期的列也属于一种“无法评估”情况，
            # 因此与其他情况一样返回 None，
            # 而不是向上抛出异常，使所有调用方失败。
            return None

    lo, hi = window
    scorable = frame.filter(
        pl.col(date_col).is_between(lo, hi)
        & _is_finite(frame.schema[prediction_col], prediction_col)
        & _is_finite(frame.schema[actual_col], actual_col)
    )
    if scorable.is_empty():
        return 0
    # 横截面是实体集合，因此同一日期的重复实体不会扩大横截面。
    # 若没有实体列，行数是现有的最佳替代指标。
    breadth = pl.col(entity_col).n_unique() if entity_col else pl.len()
    per_date = scorable.group_by(date_col).agg(
        breadth.alias("_breadth"),
        # 若某日期所有标的在任一侧的值都相同，秩相关便未定义，
        # 因此仅看横截面宽度会把 IC 序列返回 null 的日期也计入。
        # 这里使用 n_unique 而非方差：Spearman 依据秩计算，
        # 恒定列无论数值分布范围如何都只有一个秩。
        pl.col(prediction_col).n_unique().alias("_pred_levels"),
        pl.col(actual_col).n_unique().alias("_actual_levels"),
    )
    defined = (
        (per_date["_breadth"] >= IC_MIN_OBS)
        & (per_date["_pred_levels"] > 1)
        & (per_date["_actual_levels"] > 1)
    )
    return int(defined.sum())


def filter_active_model_rows(
    df: pl.DataFrame,
    case_study: str,
    *,
    family_col: str = "family",
) -> pl.DataFrame:
    if df.is_empty() or family_col not in df.columns:
        return df

    excluded = excluded_families(case_study)
    if not excluded:
        return df

    return df.filter(~pl.col(family_col).is_in(sorted(excluded)))


def declared_population_members(
    study,
    case_dir: Path,
    names: dict[str, str],
    *,
    produced: dict[str, int],
) -> tuple[dict[str, set[str]], list[str]]:
    """解析每个模型族声明的样本群体；未声明时予以说明。

    此处有三种状态，而 `OfficialPopulation.one` 会用相同措辞报告其中两种，因此判断逻辑放在此处，而不是异常处理器中。

    注册表未发布样本群体并不表示损坏，例如它可能是测试夹具或读者的干净副本。此时给出说明，下游比较依据目录中的可采纳性；这比依据已声明样本群体的结论
    弱，但仍是可陈述的判断。此时不会调用解析器：若注册表的结构早于该机制，调用会引发 ``sqlite3.OperationalError: no such table``；要容忍这种状态，就
    必须避免进入该调用。

    注册表已发布样本群体，但无法解析此名称，说明其血缘关系已损坏。若该模型族已有登记行，则拒绝，因为继续比较会报告一个没有任何声明覆盖的模型族；若该模型族
    尚无产出，则只给出说明，因为目前还没有未被声明的内容。

    笔记本若填写*真实*样本群体名称，将无法在 CI 测试夹具中找到它们。种子注册表使用 ``{cs}-fixture-{family}-validation-v1`` 前缀发布样本群体，
    这是必要的：``OfficialPopulation.create`` 按成员列表匹配，因此若建模笔记本使用已被夹具冻结的名称发布新拟合的哈希，就会被拒绝。应将笔记本的群体名称
    参数指向 ``tests/overrides.yaml`` 中的夹具名称，而不是在此处绕过检查——笔记本声明的名称代表它在生产中所指的群体，有差异的是测试夹具。

    返回每个模型族解析出的成员，以及待输出的说明。
    """
    from case_studies.research import OfficialPopulation, published_population_names_at

    published = published_population_names_at(case_dir)
    if not published:
        return {}, [
            f"{case_dir} publishes no official populations, so nothing is checked against a "
            "declaration: every comparison rests on catalog admissibility alone."
        ]

    members: dict[str, set[str]] = {}
    notes: list[str] = []
    for family, name in names.items():
        try:
            members[family] = set(OfficialPopulation.one(study, name=name).members)
        except (ValueError, FileNotFoundError) as error:
            if produced.get(family):
                msg = (
                    f"{family} has {produced[family]} registered prediction sets but its "
                    f"declared population {name} does not resolve ({error}). This registry "
                    f"publishes {len(published)} population name(s), so the declaration is "
                    "missing rather than unused. Comparing them would report a family no "
                    "declaration covers. Republish the population, or name the one in force."
                )
                raise RuntimeError(msg) from error
            notes.append(f"no current official population for {family} ({name}): {error}")
    return members, notes


_STRATEGY_ANALYSIS_TABLES = ("backtest_runs", "cohort_metrics", "backtest_paired_metrics")


def strategy_input_counts(case_dir: Path) -> dict[str, int]:
    """返回策略分析笔记本读取的三张表的行数。

    ``backtest_runs`` 由回测阶段登记。``cohort_metrics`` 和 ``backtest_paired_metrics`` 根据这些运行结果*派生*。直到最近，只有
    ``cme_futures/17`` 会在自己的案例研究中生成这些派生表；其他所有案例研究中，这些表都仅因运行过 ``20_strategy_synthesis/01_aggregate_synthesis.py``
    才存在，这使案例研究依赖于负责汇总它们的后续章节。

    调用方需要区分“没有可分析的运行”和“运行已存在，但尚未派生任何结果”。前者应拒绝：下游所有图表和门槛都由回测运行计算；若没有登记运行，笔记本不会
    得到一个较弱的答案，而会得到一个看似已完成分析的空结果。后者表示仍有工作待完成，且两个生成过程都已经是案例研究范围内的函数。

    注册表或表缺失时按零行计，这是干净克隆的常见状态。此处会报告而不抛出异常，由调用方决定如何处理。
    """
    import sqlite3

    db_path = Path(case_dir) / "run_log" / "registry.db"
    if not db_path.is_file():
        return dict.fromkeys(_STRATEGY_ANALYSIS_TABLES, 0)
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        present = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table in _STRATEGY_ANALYSIS_TABLES:
            counts[table] = (
                db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if table in present else 0
            )
    return counts


_DERIVED_TABLE_REFERENCES: dict[str, tuple[str, ...]] = {
    "cohort_metrics": ("leader_hash",),
    "backtest_paired_metrics": ("challenger_hash", "benchmark_hash"),
}


def derived_tables_off_canonical_universe(case_dir: Path, universe_filter: str | None) -> set[str]:
    """识别包含非规范样本空间所选行的派生表。

    行数回答的是“表是否有数据”，而重新运行时需要回答的不是这个问题。``cohort_metrics`` 和 ``backtest_paired_metrics`` 根据*筛选结果*写入；若表由
    先前采用不同筛选结果的运行填充，虽然数据齐全，却仍然错误。这两张表都不记录生成它们的筛选结果，因此只能从行所指向的内容还原：每条被引用的
    ``backtest_runs`` 记录都会在 ``spec_json`` 中携带其样本空间，而规范表不能引用规范样本空间之外的回测运行。

    只判断与 ``backtest_runs`` 记录对应的哈希。``backtest_paired_metrics`` 的 ``benchmark_hash`` 没有外键，其等权重侧使用合成的
    ``side_ew:<cs>:<label>`` 标识符，该标识符有意不对应任何运行；一个未命名任何运行的标识符不能作为运行来自样本空间之外的证据。若将缺失哈希视为
    ``"full"``，每次运行都会永远报告配对表已过时。

    ``cohort_metrics`` 只记录 ``leader_hash``，因此若群体的领导成员属于规范样本空间、但其余成员取自更广的样本空间，此处仍会判定为正常。其试验计数、
    DSR 和 PBO 都基于更广样本计算，而 ``k_variants`` 统计的是有可用收益序列的成员数，并非被选中的成员数，所以不能代替缺失的筛选身份记录。要补上此缺口，
    需要将筛选结果持久化到该行。

    返回需重新生成的表名。未固定规范样本空间的案例研究传入 ``None``，并得到空集合，因为不存在可用来判断某行是否越界的规范样本空间。
    """
    if universe_filter is None:
        return set()

    from case_studies.utils.backtest_explorer import _parse_spec
    from case_studies.utils.backtest_presets import strategy_view

    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return set()

    stale: set[str] = set()
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        present = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "backtest_runs" not in present:
            return set()
        universes = {
            row[0]: (
                strategy_view(_parse_spec(row[1]) or {}).get("signal", {}).get("universe_filter")
                or "full"
            )
            for row in db.execute("SELECT backtest_hash, spec_json FROM backtest_runs")
        }
        for table, columns in _DERIVED_TABLE_REFERENCES.items():
            if table not in present:
                continue
            for column in columns:
                referenced = [
                    row[0]
                    for row in db.execute(f"SELECT {column} FROM {table}")  # noqa: S608
                    if row[0] is not None
                ]
                if any(universes[h] != universe_filter for h in referenced if h in universes):
                    stale.add(table)
    return stale

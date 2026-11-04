"""所有读取方都使用同一种方式构建 holdout 选择字段。

一个案例研究中有五个 Notebook 需要对“此选择可以从哪些结果中作出”得到相同答案：冻结字段的阶段，以及读取冻结集合的四个下游阶段；
在没有 ``run_log`` 的干净克隆中，则由它们实时重建字段。此前每个 Notebook 都有自己的构建副本，这些副本在两个方面存在分歧，
并改变了已发布的数值：

- **冻结字段覆盖所有已声明标签，回退路径却只覆盖一个。** 因此，当选择对象是某个变体标签时，读取方会从冻结集合中读取该标签，
  却从回退路径读取主标签；读者看到哪种结果取决于注册表中是否存在 ``candidate_sets`` 表。
- **下游使用的标签是主标签，而非胜出项的标签。** 选择范围覆盖所有标签，但随后加载的窗口、稀疏化的交易计划和分析全都以
  ``labels.primary`` 为键。10 天期限或分类标签的胜出项会按 5 天回归契约评估，呈现的 Notebook 标签与实际选择的标签也不一致。

这两个问题都通过统一构建逻辑，并从选择结果中读取标签来解决。
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from .comparison import CandidateSet, binding_table
from .configs import sweep_labels
from .population import OfficialPopulation

if TYPE_CHECKING:
    from .results import Result
    from .workspace import Study

#: 参与 holdout 竞争的验证阶段。若配置器和风险控制都没有证明其复杂度合理，基线策略可能直接胜出，因此三者都纳入字段。
FIELD_STAGES: tuple[str, ...] = ("signal", "allocation", "risk_overlay")

#: 每个已声明标签都必须到达的阶段。基线是衡量每个标签的等权回测，因此缺少该阶段的标签表示运行未完成。
#: 到达该阶段只是最低要求，而非完成检查——基线 sweep 是否完成，应与后续阶段一样依据其计划判断。
COVERAGE_STAGE: str = "signal"


@dataclass(frozen=True)
class SelectionField:
    """holdout 选择的候选范围，以及最终选中的结果。"""

    name: str
    members: tuple[str, ...]
    selected: Result
    label: str
    source: str
    candidate_set: CandidateSet | None

    @property
    def frozen(self) -> bool:
        """判断此字段是否来自已记录的候选集，而非实时排名。"""
        return self.candidate_set is not None


def _recorded_set_count(registry: Any, name: str) -> int:
    """返回此注册表记录的 ``name`` 代次数；未记录时返回 0。

    直接查询数据库，而不是通过异常推断。``CandidateSet.one`` 会因两种互不相关的原因抛出 ``ValueError``——名称没有解析到未被取代的集合，
    或名称解析到多个集合——其中只有第一种表示“此注册表没有冻结选择”。若两种情况都捕获，就会把存在歧义的集合静默送入实时排名路径；
    这类集合是重新拟合后遗留了两个有效代次、需要人工决定相互取代关系的情况。
    """
    try:
        with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as db:
            # 代次是名称绑定，而非身份行：若一个并集恰好等于其某个输入，一个集合就会有多个名称。因此按名称统计
            # `candidate_sets` 行数，会让已绑定且可解析的名称返回 0。`binding_table` 会确定此注册表存储绑定的表；
            # 此处只读取 `name`，因此也适用于其他列出现之前的旧注册表。
            return int(
                db.execute(
                    f"SELECT COUNT(*) FROM {binding_table(db)} WHERE name = ?",  # noqa: S608
                    (name,),
                ).fetchone()[0]
            )
    except sqlite3.OperationalError as error:
        # 只有两种情况表示“此注册表没有记录任何代次”，也只有这两种情况可以返回 0：不存在 `candidate_sets` 表，
        # 表示注册表早于此机制；或没有可打开的文件，表示读者使用的是干净克隆。
        # `sqlite3` 通过同一异常类型报告的其他情况都是暂时性问题，不说明注册表内容；尤其是并发写入时持有的锁，
        # 读者恰好会在 Notebook 冻结集合时遇到它。此时返回 0 会让读者走实时重建路径，并对冻结集合排除的字段进行排名，
        # 输出中却没有任何信息表明跳过了某项选择。应当抛出异常：调用方可以重试锁定问题，却无法恢复被静默错误字段误导的结果。
        message = str(error)
        if "no such table" in message or "unable to open database file" in message:
            return 0
        raise


#: sweep 按阶段发布其计划回测所用的总体。
#:
#: 基线阶段也在其中。过去误以为覆盖率——每个已声明标签至少有一行可排名数据——足以说明其已完成，因此将基线排除；
#: 这一判断有两处错误。基线本身是一个网格，按入场方式形成不同预测，因此中断后留下的形态与其他中断的 sweep 相同：
#: 阶段存在，每个剩余预测都有完整记录，却没有可供比较的数量基准。此后发生变化的网格——例如撤下某入场方式或重新拟合预测总体——
#: 也会留下仍可排名的行，因此这些行仍具备资格，并可能在任何当前计划都未包含的情况下赢得选择。存在一行可排名数据只能证明 sweep 已启动，
#: 覆盖率仍仅检查这一点；它不能证明 sweep 已完成，只有计划能回答此问题。
PLAN_STAGE_KEYS: Mapping[str, str] = {
    "signal": "baseline",
    "allocation": "allocation",
    "risk_overlay": "risk",
}


def predictions_identity(prediction_hashes: Collection[str] | None) -> str:
    """为当前有效的预测集集合生成一个简短且稳定的名称。

    下方计划名称会携带此名称，用来记录 sweep 针对的是预测池的哪个代次。此前它也被用作查找键，因为认为相等比推断更可靠：
    比较计划成员和当前预测集，可以发现重新拟合移除的预测，却无法发现新加入的预测，因为使用新预测的回测只有在 sweep 运行后才会存在。
    前一个方向的判断确实成立；另一个方向——哪些当前有效的预测尚无计划回测——也能直接从相同的两个集合中读取，而且正是它回答了所需问题。
    因此查找时不再要求名称相等，而改由 :func:`_plan_in_force` 检查覆盖情况。

    整个集合的摘要会在集合发生任一变化时更新，也会在集合没有变化时保持不变：摘要基于 ``prediction_members_in_force`` 的结果，
    而该函数的筛选逻辑属于仓库代码；即使没有任何预测、回测或网格变化，只要修正筛选代码，摘要也会改变。

    ``None`` 表示案例研究未声明预测总体，因此计划没有对应的预测池代次；此时只检查该名称下每个计划的完整性。
    """
    if prediction_hashes is None:
        return "unrestricted"
    return members_digest(prediction_hashes)


def members_digest(hashes: Collection[str]) -> str:
    """为已登记身份集合生成与顺序无关的简短稳定名称。"""
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()[:12]


def sweep_plan_name(case_study: str, label: str, stage: str, predictions: str) -> str:
    """返回 sweep 发布其计划回测时使用的官方总体名称。

    此名称逻辑集中在这里，而不是由每个调用点分别构造。冻结阶段和四个实时重建字段的 Notebook 必须为同一总体命名；
    若五处各自维护一套约定，其中一处就可能不同。

    ``predictions`` 是 sweep 所依据预测总体的 :func:`predictions_identity`，因此名称记录该计划针对预测池的哪个代次。
    它用于记录，**不是查找键**：:func:`_plan_in_force` 根据 ``(case_study, stage, label)`` 查找阶段计划，
    然后检查它是否覆盖当前有效预测集。

    此前该值曾用作查找键，导致即使数据没有改变，计划也会失效。当前集合由仓库代码 ``prediction_members_in_force`` 计算；
    其横截面筛选读取制品和特征面板。因此，只要修正该代码，所有案例研究的每个计划都会同时换键。2026-09-14 的提交
    ``dd44ff59`` 缩小了持久面板模型的分母，并纳入 sp500_equity_option_analytics 原先排除的三个
    ``latent_factors/pca`` 成员。这三个预测集于 2026-09-06 登记，此后从未改变；sweep、其行和网格也都未变。
    但该案例研究的十五个计划在同一天全部无法查找；六天内第二次导致 ``15_portfolio_management`` 在拟合前拒绝运行，
    而三天前重新运行 sweep 才刚“修复”过这一问题。
    """
    return f"{case_study}-{PLAN_STAGE_KEYS[stage]}-{label}-{predictions}"


def _is_plan_name(name: str, prefix: str) -> bool:
    """判断 ``name`` 是否为以 ``prefix`` 发布的计划名称，而不是计划记录之一。

    计划名的形式为 ``{prefix}{predictions}``，后面没有额外的 ``-``；引用它的尝试和证明记录会追加
    ``-g<generation>-attempt-N`` 和 ``-g<generation>-swept-N``。案例研究 ID 和标签使用下划线，
    因此此处的连字符分隔符不会产生歧义。
    """
    return name.startswith(prefix) and "-" not in name[len(prefix) :]


def _plan_names_in_force(study: Study, case_study: str, label: str, stage: str) -> list[str]:
    """返回此标签此阶段记录的所有计划，按发布时间从新到旧排列。

    不按名称中的预测池部分匹配。计划针对预测池哪个代次构建，是关于计划内容的问题，应由 :func:`_plan_in_force` 根据当前有效池判断；
    若查找时就匹配名称中的该部分，预测池无论因何原因一变，计划就会立即无法查找。

    **返回所有计划，而非只返回最新计划。** 以发布时间为优先看似合理，实际并非如此，因为 ``create`` 对成员列表具有幂等性：
    若预测池从 A 变为 B 再回到 A，返回的是 A 的*现有*总体，其 ``created_at`` 保持不变。此时名称发布时间最新的是 B，
    但 B 的网格无法为当前池定价；真正覆盖当前池的 sweep 反而会因预测缺失遭到拒绝。此时重新运行也无济于事，
    因为运行仍会复用 A 的快照和时间戳。因此调用方应逐个检查计划，并采用第一个能够回答问题的计划；只有都无法回答时，
    发布时间才决定报告哪一个失败。
    """
    db_path = study.root / "run_log" / "registry.db"
    prefix = f"{case_study}-{PLAN_STAGE_KEYS[stage]}-{label}-"
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            rows = db.execute(
                "SELECT name, MAX(created_at) FROM official_populations "
                "WHERE name LIKE ? ESCAPE '\\' GROUP BY name ORDER BY 2 DESC",
                (prefix.replace("_", r"\_").replace("%", r"\%") + "%",),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise
    return [name for name, _created_at in rows if _is_plan_name(name, prefix)]


def _in_force_for_label(study: Study, in_force: Collection[str], label: str) -> set[str]:
    """返回针对 ``label`` 的计划可能用于回测的当前有效预测集。

    Notebook 传入的预测池涵盖所有已声明标签——``prediction_members_in_force`` 会从注册表读取已发布内容并进行筛选，
    这两个步骤都不知道即将运行的 sweep 针对哪个标签。计划针对具体的 (stage, label)，因此若与整个预测池比较，就会要求它覆盖
    从未被要求 sweep 的其他四个标签：在 ``sp500_equity_option_analytics`` 中，``fwd_ret_5d`` 的基线计划对 807 个当前成员中的
    228 个安排了 684 次回测，其余 579 个成员属于其他四个标签。

    注册表无法归类到任何标签的成员也应保留，而不能从池中排除。该成员没有 ``prediction_sets`` 行，因此没有任何 sweep 处理过它，
    也无法处理；在这里将它删除，会让最需要报告的状态变成沉默。这与 ``coverage.py`` 对自身的要求相同：无法评估时应报告未覆盖，
    而不是通过检查。
    """
    wanted = sorted(set(in_force))
    if not wanted:
        return set()
    db_path = study.root / "run_log" / "registry.db"
    placed: set[str] = set()
    matching: set[str] = set()
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            placeholders = ",".join("?" * len(wanted))
            for member, member_label in db.execute(
                f"SELECT p.prediction_hash, t.label FROM prediction_sets p "  # noqa: S608
                f"JOIN training_runs t ON t.training_hash = p.training_hash "
                f"WHERE p.prediction_hash IN ({placeholders})",
                wanted,
            ):
                placed.add(member)
                if member_label == label:
                    matching.add(member)
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
    return matching | (set(wanted) - placed)


def _plan_predictions(study: Study, members: Collection[str]) -> set[str]:
    """从注册表读取计划中回测所依赖的预测集。

    不将其存储在计划中，以免与计划成员不一致：查询此值之前会先要求计划完整，因此每个成员都有 ``backtest_runs`` 行，
    连接结果是完整的。另存一份列表就等于对同一事实重复声明；这正是层级固定和标签限制此前逐项发生偏离的原因。
    """
    if not members:
        return set()
    db_path = study.root / "run_log" / "registry.db"
    wanted = sorted(set(members))
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=120.0) as db:
        db.execute("PRAGMA busy_timeout = 60000")
        placeholders = ",".join("?" * len(wanted))
        return {
            row[0]
            for row in db.execute(
                f"SELECT DISTINCT prediction_hash FROM backtest_runs "  # noqa: S608
                f"WHERE backtest_hash IN ({placeholders})",
                wanted,
            )
        }


#: 某阶段网格所依赖的上游阶段，按上游优先的顺序排列。
#:
#: 配置器网格是基线 sweep 中按配置器和集中度筛出的领先配置；风险网格则从基线和配置器行中选出一个载体。
#: 因此，上游网格变化意味着下游网格本应随之变化；其身份会在下方记录这一关系。
UPSTREAM_STAGES: Mapping[str, tuple[str, ...]] = {
    "signal": (),
    "allocation": ("signal",),
    "risk_overlay": ("signal", "allocation"),
}


def sweep_generation(plan_hash: str, upstream: Sequence[str] = ()) -> str:
    """返回已记录尝试所针对的网格，以及该网格由哪些上游网格推导而来。

    计划名称包含它所依据的预测集，但不包含网格本身：若 sweep 声明的配置发生变化——例如增加一个配置器或撤下一项调度安排——
    新计划会以相同名称取代旧计划。若尝试仅按计划名称编号，两个不同网格的尝试就会混在一起；尚未运行的新网格也会被错误地
    认为已有尝试，因为旧网格的成功尝试仍是记录中的最新一项。按具体代次为尝试命名后，每代会单独编号；未执行的新网格就没有尝试，
    而不会继承旧网格的尝试。

    **使用计划自身的身份，而非其成员摘要。** 网格从 A 变为 B 再回到 A 时，会发布第三个总体；由于 ``supersedes`` 包含在哈希快照中，
    其哈希与第一个 A 不同。因此回归的网格会重新编号，而不会继承原始 A 的尝试。成员摘要无法区分两个 A 代次；若在发布计划和创建尝试之间
    发生中断，原始 A 的成功证明就可能被误用于新代次。

    **``upstream`` 记录此网格所依据的上游计划身份。** 下游计划完整且已证明通过时，对应的是运行当时的上游网格；
    上游计划一旦被取代，该证明就不再适用：基线 sweep 重新运行并推进另一组十个配置后，基于原先十个配置生成的配置器计划仍会显示完整。
    将上游计划身份纳入代次后，下游证明就绑定到某一上游代次；上游计划被取代时，相关下游网格会变为未证明状态，直到它自己的 sweep 重新运行。
    """
    return members_digest((plan_hash, *upstream))


def sweep_attempt_name(plan_name: str, generation: str, attempt: int) -> str:
    """sweep 开始执行计划时发布的总体，每次尝试发布一次。"""
    return f"{plan_name}-g{generation}-attempt-{attempt}"


def sweep_attestation_name(plan_name: str, generation: str, attempt: int) -> str:
    """sweep 的某次尝试无失败地结束时发布的总体。

    计划本身不能说明这一点。计划在 sweep 开始*之前*发布，因此若运行中断，计划会明确显示不完整，而不会让上一代继续生效；
    随后再检查计划成员是否完整。但成员执行失败并不一定导致计划不完整：若失败是因为已登记制品与当前预测窗口不一致，
    该行仍是已登记且内部完整的回测，而 ``require_complete`` 检查的是成员而非整次运行。sweep 会因这种失败抛出异常，
    这会终止*当前*进程，却无法告知之后的读取方——而冻结操作发生在另一个 Notebook、通常也是另一个进程中。

    **证明记录按尝试区分；读取方要求最新尝试带有证明。** 若只按计划记录一次不可撤销的证明，sweep 成功一次后在相同网格的重跑中失败——
    这正是制品过期情形——先前运行的证明仍然存在，冻结操作就会依据它接受失败的尝试。为尝试编号，才能回答真正的问题：
    “此 sweep 最近一次运行是否完成？”每个名称只使用一次，因此尝试和证明都无需声明 ``supersedes``。
    """
    return f"{plan_name}-g{generation}-swept-{attempt}"


def _attempts(names: Collection[str], plan_name: str, generation: str) -> list[int]:
    """返回此注册表为 ``plan_name`` 当前代次记录的尝试编号。"""
    prefix = f"{plan_name}-g{generation}-attempt-"
    found = []
    for name in names:
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit():
                found.append(int(suffix))
    return sorted(found)


def open_sweep_attempt(study: Study, plan: OfficialPopulation, upstream: Sequence[str] = ()) -> int:
    """记录本次运行即将执行 ``plan``，并返回尝试编号。

    在计划发布后、任何成员执行前立即调用，因此若运行中途退出，会留下一个尚无证明记录的尝试。成员列表取自计划本身并排序，
    使该记录可定位且能准确反映尝试执行的内容。

    ``upstream`` 是 :func:`upstream_plan_hashes` 为此 sweep 返回的值；调用方此前必须要求这些计划完成，才能进行任何排名，因此已持有该值。
    """
    names = _population_names(study) or set()
    generation = sweep_generation(plan.hash, upstream)
    attempt = (max(_attempts(names, plan.name, generation), default=0)) + 1
    OfficialPopulation.create(
        study,
        name=sweep_attempt_name(plan.name, generation, attempt),
        member_kind="backtest",
        members=sorted(set(plan.members)),
    )
    return attempt


def attest_sweep(
    study: Study, plan: OfficialPopulation, attempt: int, upstream: Sequence[str] = ()
) -> OfficialPopulation:
    """记录 ``plan`` 的 ``attempt`` 次尝试已完整执行且无失败。

    sweep Notebook 在发生任何失败时都会先抛出异常；若能调用到此处，就表示本次运行已完整执行。名称构造由此处统一实现，
    原因与 :func:`sweep_plan_name` 集中定义相同：三个 Notebook 会发布计划，而冻结操作会读取这三类计划；若四处分别书写命名约定，
    其中一处就可能出现偏差。
    """
    return OfficialPopulation.create(
        study,
        name=sweep_attestation_name(plan.name, sweep_generation(plan.hash, upstream), attempt),
        member_kind="backtest",
        members=sorted(set(plan.members)),
    )


def _attested(names: set[str] | None, plan: OfficialPopulation, upstream: Sequence[str]) -> bool:
    """判断此计划网格最近一次有记录的尝试是否无失败地完成。

    没有尝试记录不表示成功。引入尝试记录之前发布的计划没有尝试编号，而对应 sweep 的运行结果也从未写入注册表。
    此处查询的是某一网格代次，而该网格由特定的上游网格代次推导；参见 :func:`sweep_generation`。
    """
    if names is None:
        return False
    generation = sweep_generation(plan.hash, upstream)
    attempts = _attempts(names, plan.name, generation)
    if not attempts:
        return False
    return sweep_attestation_name(plan.name, generation, attempts[-1]) in names


def _population_names(study: Study) -> set[str] | None:
    """返回此注册表记录的所有官方总体名称；若注册表没有该表，则返回 ``None``。

    ``None`` 表示注册表早于官方总体机制；只有在这种情况下，缺少计划记录才不构成任何证据。其他读取失败都会继续抛出：
    锁超时并不表示案例研究没有发布计划。
    """
    # 使用此注册表其他读取方相同的超时。现在，构建字段时会为每个 (label, stage) 读取一次，而非每个标签一次；
    # 因此发生读取时，另一个进程正在写入 sweep 并持有锁的可能性更高。SQLite 默认五秒超时会使重建直接中止，而不是等待。
    # 超时确实发生时仍应继续抛出：注册表被锁住不代表案例研究没有发布计划。
    try:
        with sqlite3.connect(
            f"file:{study.root / 'run_log' / 'registry.db'}?mode=ro", uri=True, timeout=120.0
        ) as db:
            db.execute("PRAGMA busy_timeout = 60000")
            return {row[0] for row in db.execute("SELECT name FROM official_populations")}
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise


def publishes_sweep_plans(study: Study, case_study: str) -> bool:
    """判断此案例研究的注册表是否曾记录过任何代次的 sweep 计划。

    此函数区分两种情况：案例研究的 sweep 会发布计划，或其 sweep 早于计划机制。第一种情况下，若当前预测所对应名称下没有计划，
    就表示 sweep 尚未针对这些预测运行，无法构建选择字段。第二种情况下，没有内容可查，所有阶段会完整纳入；这正是这类案例研究
    最初发布的字段范围。

    查询所有名称，而不是只查询当前声明名称，因为某案例研究一旦发布过计划，就不能撤销发布；旧代次始终可以按名称读取。
    """
    names = _population_names(study)
    if names is None:
        return False
    prefixes = tuple(f"{case_study}-{key}-" for key in PLAN_STAGE_KEYS.values())
    return any(name.startswith(prefixes) for name in names)


def _upstream_hashes(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> tuple[str, ...]:
    """按上游优先的顺序，返回推导此阶段网格所依赖的计划身份。

    强制要求这些计划完成，才能避免下游 sweep 在上游 sweep 尚未结束时就进行排名。这并非假设情形：此案例研究的配置器和风险计划
    曾在基线 sweep 仍运行时发布，而它们推进的十个配置中，有三个并非最终完成的基线 sweep 所推进的配置。

    通过 :func:`_plan_in_force` 读取，因此每个上游计划也必须完整，并且已根据其上游计划完成验证；递归最终到达没有上游的基线计划。

    缺失的上游计划在此不返回任何身份，也不会在此处报错。案例研究是否允许计划缺失，是关于字段本身的问题；
    :func:`planned_backtests` 已在构建字段的每个阶段回答了这个问题，也在 sweep Notebook 排名之前要求的两个阶段进行了检查。
    若此处重复拒绝缺失计划，就无法单独查询某个阶段，这也是 ``unfinished_sweep_plans`` 按阶段报告状态的原因。
    """
    hashes: list[str] = []
    for upstream in UPSTREAM_STAGES.get(stage, ()):
        plan = _plan_in_force(study, case_study, label, upstream, in_force)
        if plan is not None:
            hashes.append(plan.hash)
    return tuple(hashes)


def _plan_in_force(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> OfficialPopulation | None:
    """返回此阶段当前有效的计划；计划必须完整、已证明且覆盖当前预测池。

    若此标签的此阶段根本没有记录计划，则返回 ``None``。缺失计划与空计划不同：``create`` 会拒绝空成员列表，因此已记录计划一定至少
    包含一个成员。它也不同于无法读取或存在歧义的计划——若名称解析到两个当前身份，说明沿袭链分叉，需要人工处理；若将这两种情况都视为缺失，
    就会跳过成员资格筛选并纳入历史行。

    返回成员前必须确认已记录计划完整。计划在 sweep 执行*之前*发布，因此“当前但不完整”的计划正是运行中断时留下的状态；
    若直接筛到该计划，就会只根据已完成的网格部分进行排名。冻结阶段通过 :func:`unfinished_sweep_plans` 检查相同条件并拒绝操作；
    实时重建也必须得到相同结果，否则读者在 sweep 运行期间重建字段时，会获得冻结阶段本来会拒绝的选择结果。

    完整性是必要条件但不充分，因此还必须检查证明记录。参见 :func:`sweep_attestation_name`：若成员依据不同预测窗口的已登记制品执行失败，
    计划仍可能完整，只有运行记录知道该次执行失败。

    **计划还必须描述当前有效的预测池；该判断应依据计划内容，而不是名称。** 名称过去包含 :func:`predictions_identity`，
    查找时也要求它们相等；当时尝试的成员级判断——计划中的每个成员是否仍对应有效预测——可以发现预测池移除了某个预测，
    却无法发现新增预测，因为“使用新预测的回测只有在 sweep 运行后才会存在”。这只覆盖了一个方向；另一个方向也能从相同的两个集合读取。
    此处会同时检查两种情况，并分别报告：

    * ``in_force - planned`` 表示当前有效、但没有计划回测的预测。没有任何回测为其定价，因此网格确实不完整。此检查只针对基线：
      只有基线网格直接从预测池派生；配置器和风险阶段处理的是其上游推进的配置——在 ``sp500_equity_option_analytics`` 的方向标签中，
      这类配置为 60 个中的 10 个。若要求这些下游阶段覆盖整个预测池，就会在链路完全符合声明时仍报告缺少 50 个成员。
    * ``planned - in_force`` 表示该网格曾为之定价、但后来从预测池移除的预测。所有阶段都要检查，因为移除成员会改变后续阶段推进所依据的排名：
      若推进配置中的一个被移除，原本排第 11 的配置现在应晋级；而配置器计划仍可能完整、仍根据未变化的基线计划哈希获得证明，且只为九个配置定价。
      若缩减成员后直接对九个配置排名，就会发布一个规则已不再指定的网格。

    因此，计划应遵循实际规则——它是否恰好为当前标签预测池允许的预测定价——而不是要求与某个较早日期该规则生成的摘要相等。
    这并非表面差异：摘要由 ``prediction_members_in_force`` 计算，其筛选逻辑属于仓库代码；修正代码时，即使其他内容都没变，摘要也会变化。
    一个案例研究曾在同一下午因此有十五个计划全部失效——参见 :func:`sweep_plan_name`。这也解释了为什么两类发现要分别报告：
    一类表示需要运行 sweep，另一类表示需要重新推导阶段网格。
    """
    recorded = _plan_names_in_force(study, case_study, label, stage)
    if not recorded:
        return None
    first_failure: _PlanDoesNotCover | None = None
    for name in recorded:
        try:
            return _plan_under_name(study, name, case_study, label, stage, in_force)
        except _PlanDoesNotCover as exc:
            # 只检查当前这一代。不完整或缺少证明的计划不是针对另一个预测池的计划，而是需要报告的 sweep；若继续查找较早计划，
            # 就会让旧计划替代当前计划。此情况切实可能发生，并非理论假设：计划名称会对整个预测池计算哈希，而覆盖率按标签检查，
            # 因此只改变一个标签的预测，也会为其他所有预测未变的标签生成新的计划名称。若其中一个新 sweep 中断，
            # 它的前序计划仍会完全覆盖相同预测，并因此被错误接受。
            if first_failure is None:
                first_failure = exc
    assert first_failure is not None
    raise first_failure


def _plan_under_name(
    study: Study,
    name: str,
    case_study: str,
    label: str,
    stage: str,
    in_force: frozenset[str] | None,
) -> OfficialPopulation | None:
    """返回一个已记录计划，并要求它满足 :func:`_plan_in_force` 所述的全部条件。"""
    names = _population_names(study)
    if names is None:
        return None
    plan = OfficialPopulation.one(study, name=name)
    plan.require_complete()
    upstream = _upstream_hashes(study, case_study, label, stage, in_force)
    if not _attested(names, plan, upstream):
        raise ValueError(
            f"sweep plan {name} is complete but records no attestation for the grid it now "
            "describes, so the run that filled it either reported failures, did not finish, "
            "or ran against an upstream grid that has since been superseded; re-run that sweep"
        )
    if in_force is not None:
        wanted = _in_force_for_label(study, in_force, label)
        planned = _plan_predictions(study, plan.members)
        # 网格直接由预测池构成的阶段必须为池中所有成员定价。只有基线阶段符合这一条件；其后的两个阶段为上游推进的配置定价。
        if not UPSTREAM_STAGES.get(stage, ()):
            _refuse(
                sorted(wanted - planned),
                f"sweep plan {name} prices {len(plan.members)} backtests and none of them "
                f"rides {{count}} of the {len(wanted)} {label} prediction sets in force: "
                "{listed}. This grid was not asked to include them, so ranking what it does "
                "hold would rank a grid the pool no longer describes. Whether some earlier run "
                f"priced them is a separate question - what is missing is a {stage!r} plan "
                f"covering the pool in force. Run the {stage!r} sweep for {label}.",
            )
        # 所有阶段都检查，包括链路中的上游阶段。预测离开池后，下一阶段推进所依据的排名也会改变——若十个晋级配置中有一个被移除，
        # 原本第十一个配置现在就应晋级——而下游计划仍可能完整且已获证明，因为上游计划身份没有变化。
        _refuse(
            sorted(planned - wanted),
            f"sweep plan {name} prices {{count}} {label} prediction sets the pool no longer "
            "admits: {listed}. What the rule selects from has changed under this grid, so "
            f"ranking the members that are left would publish a {stage!r} grid the rule no "
            f"longer specifies - and any stage derived from it advanced from a ranking that "
            f"has moved. Re-run the {stage!r} sweep for {label}.",
        )
    return plan


class _PlanDoesNotCover(RuntimeError):
    """此计划的网格与当前预测池未覆盖相同的预测集。

    使用单独的异常类型，是因为这是唯一说明“请求的是哪一个计划”的失败，而不是 sweep 本身的问题：可能另有已记录计划覆盖当前预测池，
    :func:`_plan_in_force` 会继续检查其他计划。完整性和证明记录不同——计划未通过任一检查都表示 sweep 需要重新运行，
    必须报告而不能继续尝试其他计划。此处使用 ``RuntimeError``，以便 :func:`unfinished_sweep_plans` 捕获后保留原样报告。
    """


def _refuse(missing: Sequence[str], template: str) -> None:
    """若 ``missing`` 非空，则列出最多五个并构成 ``template`` 异常；为空时返回。"""
    if not missing:
        return
    listed = ", ".join(missing[:5])
    if len(missing) > 5:
        listed += f" (+{len(missing) - 5} more)"
    raise _PlanDoesNotCover(template.format(count=len(missing), listed=listed))


def _plan_members(
    study: Study, case_study: str, label: str, stage: str, in_force: frozenset[str] | None
) -> set[str] | None:
    """返回当前有效计划允许使用的回测；未记录计划时返回 ``None``。

    此处会原样返回所有成员。:func:`_plan_in_force` 已检查该计划曾定价的每项预测仍在当前预测池中，因此无需进一步缩减：
    若计划包含已从池中移除的成员，会在那里报错，而不是在此处静默裁剪。最初的实现曾采用裁剪方式，但那会在不报告问题的情况下，
    将规则不再指定的网格交给调用方。
    """
    plan = _plan_in_force(study, case_study, label, stage, in_force)
    return None if plan is None else set(plan.members)


def upstream_plan_hashes(
    study: Study,
    *,
    case_study: str,
    label: str,
    stage: str,
    prediction_hashes: Collection[str] | None,
) -> tuple[str, ...]:
    """返回 sweep Notebook 传给 :func:`open_sweep_attempt` 和 :func:`attest_sweep` 的值。

    调用此函数本身也是前置要求：除非此网格所依赖的每个上游 sweep 都已经针对当前有效预测集发布计划、执行完成并提供证明，否则会抛出异常。
    若 sweep 未调用此函数就进行排名，排名所依据的行可能不属于任何当前有效的上游计划。
    """
    return _upstream_hashes(study, case_study, label, stage, _in_force(prediction_hashes))


def _in_force(prediction_hashes: Collection[str] | None) -> frozenset[str] | None:
    """返回计划必须覆盖的预测池；案例研究未声明预测池时返回 ``None``。"""
    return None if prediction_hashes is None else frozenset(prediction_hashes)


def planned_backtests(
    study: Study,
    *,
    case_study: str,
    label: str,
    stage: str,
    prediction_hashes: Collection[str] | None,
) -> set[str] | None:
    """返回某阶段计划允许参与该阶段行排名的回测。

    若此案例研究没有为任何阶段记录计划，则返回 ``None``；这样，早于计划机制的案例研究可以继续使用其原先发布的字段。
    若该案例研究记录了计划，但此阶段缺少计划，表示此标签与阶段的 sweep 从未运行；对历史行进行排名会得到从未被声明的网格，
    因此应抛出异常。若计划存在但未覆盖当前预测池，则由 :func:`_plan_in_force` 抛出异常并指出缺少的成员。
    """
    in_force = _in_force(prediction_hashes)
    members = _plan_members(study, case_study, label, stage, in_force)
    if members is None and publishes_sweep_plans(study, case_study):
        raise RuntimeError(
            f"{case_study} publishes sweep plans, and none is recorded for {label} "
            f"at the {stage!r} stage under any generation of the prediction pool. "
            "That sweep has not been run, so the rows this stage does have "
            "belong to another generation. Run the sweep for this label."
        )
    return members


def unfinished_sweep_plans(
    study: Study,
    *,
    case_study: str,
    labels: Sequence[str],
    prediction_hashes: Collection[str] | None = None,
    stages: Sequence[str] = tuple(PLAN_STAGE_KEYS),
) -> list[str]:
    """逐行返回已声明标签中缺失或尚未完整执行的 sweep 计划。

    sweep Notebook 会在登记任何回测前，先计算计划登记的所有回测身份，并将成员列表作为官方总体发布。此处检查每个计划的所有成员
    是否存在且完整；这是注册表唯一能够回答的 sweep 完成状态问题。

    需要检查计划，是因为其他判断方式都不可靠。运行中断后遗留的行看起来与规模较小但已完成的 sweep 完全相同：阶段存在，
    尚存模型配置完整，行数只是较少，却没有可供比较的基准。阶段是否存在、行数和配置数都曾被用作判断，每一种都会把中断误判为完成。
    计划正是之前缺失的比较基准。

    **检查所有已声明标签，而不是根据现有行推断子集。** 早期版本只等待已经有基线之后记录的标签；这样先运行的标签可能在其他标签尚未开始时
    就冻结字段——这两种状态在注册表中完全相同，而前一种状态下冻结的集合会永久排除后续标签。这里不存在“确实不打算运行 sweep”的标签：
    配置器 Notebook 会在推进的配置少于声明数量时抛出异常，因此不存在某标签只运行到基线阶段就停止的路径。若将来引入这种情况，
    必须显式发布该决定，因为行数据无法区分它和一个尚未开始的运行。

    **根据计划成员读取它针对哪些预测运行，而不是将该信息匹配到计划名称。** 名称包含 :func:`predictions_identity`，
    过去查找也依赖它；因此，若 sweep 尚未针对当前预测池运行，名称查询会找不到计划——缺失计划本身已经得到处理。
    但同一机制也把另一种情况当作计划缺失：预测池只要因任何原因变化，包括修正计算预测池的筛选逻辑，即使没有 sweep、行或网格发生变化，
    所有计划也会一并查找失败。现在 :func:`_plan_in_force` 会检查计划内容是否覆盖当前预测池，并报告缺失成员，而不是认为计划不存在。

    缺失和不完整计划有意采用相同的报告方式。未写入的计划表示 sweep 尚未运行，或在计划机制出现前运行；无论哪种情况，
    结果都不能封存到不可变集合中。

    同时捕获 ``OperationalError``，因为早于官方总体机制的注册表没有可查询的表，这表示计划缺失而非计划损坏。
    捕获 ``RuntimeError``，因为预测池未被计划覆盖时会抛出此异常。
    """
    in_force = _in_force(prediction_hashes)
    predictions = predictions_identity(prediction_hashes)
    unfinished: list[str] = []
    for label in labels:
        for stage in stages:
            # 返回当前运行 sweep 会使用的名称；因此即使计划不存在，也能用一个可定位的名称报告，而不是报告 `None`。
            recorded = _plan_names_in_force(study, case_study, label, stage)
            name = (
                recorded[0] if recorded else sweep_plan_name(case_study, label, stage, predictions)
            )
            try:
                if _plan_in_force(study, case_study, label, stage, in_force) is None:
                    raise KeyError(
                        f"no sweep plan is recorded for {label} at the {stage!r} stage "
                        "under any generation of the prediction pool"
                    )
            except (
                KeyError,
                ValueError,
                RuntimeError,
                sqlite3.OperationalError,
            ) as exc:
                unfinished.append(f"{label} {stage} ({name}): {exc}")
    return unfinished


def _complete_only(study: Study, rows: pl.DataFrame, *, planned: bool) -> pl.DataFrame:
    """返回回测已完整登记的行；遇到其他行时拒绝整个集合，而不是跳过并继续排名。

    过去只有实时排名会在字段构建完成后检查完整性。这使检查发生在覆盖率判断之后，也发生在冻结操作接受该行之后；
    因此，某标签唯一的基线若只写入一半，也会先计入覆盖率，随后才从排名中消失。读取方的干净克隆走实时路径，
    就可能选中冻结路径曾拒绝的配置。``CandidateSet.create`` 会拒绝不完整成员，因此冻结时得到相同答案；现在两条路径会在同一位置检查。

    若成员资格由计划确定，成员不完整就必须立即停止：计划在 sweep 开始前发布，且发布前要求其成员完整；现在发现成员不完整，
    就说明注册表内容与计划不符，若继续排名其余成员，就会发布一个 sweep 从未完整完成的网格。对于尚未使用计划机制的案例研究，
    则丢弃不完整成员，与实时排名过去的行为一致；区别在于，现在会在计算覆盖率之前丢弃，而非之后。
    """
    if rows.is_empty():
        return rows
    incomplete: list[str] = []
    for member_hash in rows["backtest_hash"].to_list():
        reason = study.results.open(member_hash).completeness()
        if reason is not None:
            incomplete.append(f"{member_hash} ({reason})")
    if not incomplete:
        return rows
    if planned:
        raise RuntimeError(
            "a sweep plan admits validation backtests that are registered but not complete, "
            "so the registry no longer holds the grid the plan describes and the field cannot "
            "be built until that sweep is re-run: " + "; ".join(incomplete[:5])
        )
    dropped = {entry.split(" ", 1)[0] for entry in incomplete}
    return rows.filter(~pl.col("backtest_hash").is_in(list(dropped)))


def resolve_field_members(
    study: Study,
    *,
    case_study: str,
    prediction_hashes: Any,
    resolve_best_backtest_runs: Any,
    stages: tuple[str, ...] = FIELD_STAGES,
    coverage_stage: str = COVERAGE_STAGE,
) -> pl.DataFrame:
    """返回所有已声明标签和字段阶段中符合条件的验证回测。

    **所有已声明标签都要进行等权回测**，这样标签之间才能比较；因此，已声明标签缺少基线行表示运行尚未完成。
    集合在其名称下不可变，因此一旦冻结，就会发布一个之后无法再添加内容的字段。

    **无法仅从某阶段现有行判断其是否完成，基线阶段也不例外。** 每个 sweep 都会规划一个网格——按入场方式区分预测，
    按 top-k 和配置器区分配置，或按风险控制区分载体。运行中断后留下的行从各方面看都像一个规模较小但已完成的网格：
    阶段存在，每个剩余配置也完整呈现。阶段是否存在、行数和配置数都曾被尝试作为判断条件，但它们都会将中断误判为完成。
    覆盖率可以发现某标签完全没有基线，却无法判断基线是否只完成了一部分。

    应以计划本身判断。sweep Notebook 会在执行前计算所有预期回测身份，并将该列表作为官方总体发布；因此完成状态应通过对已记录计划执行
    ``require_complete`` 来确认，而不是根据注册表中碰巧出现的行推断。该检查应放在冻结字段的位置，因为冻结是不可逆操作；
    此函数负责构建字段，由调用方决定是否可以封存。

    **若有计划记录，它还决定成员资格，而且计划必须完整。** 只检查计划完整性会使计划沦为装饰：被取代的网格——例如某入场方式撤销、
    某配置器撤销或某个 top-k 级别移除——可能仍有预测当前有效的行，因此它们仍符合条件，并可能胜出，即使当前计划已不包含这些成员。
    将各阶段限制为其计划成员，才能让已发布字段反映 sweep 实际声明的网格；同时要求计划完整，可避免实时重建时在 sweep 过程中对已完成的一半网格排名。
    若阶段没有记录计划，则完整纳入，这样早于计划机制的案例研究仍保持其原有字段范围。判断依据是此注册表是否曾为该案例研究记录过计划，
    而不是当前阶段恰好缺少计划。如果曾经记录过计划，那么当前计划缺失表示 sweep 尚未针对当前有效预测运行；若此时仍构建字段，
    所有实时重建字段的读者都会得到与冻结字段不同的成员集合。因此应抛出异常。

    **要根据计划当前描述的网格来判断，而不是计划运行时所描述的网格。** 证明记录绑定到一个包含其上游计划身份的代次，因此若基线 sweep 重跑后推进了
    另一组十个配置，建立在旧十个配置上的配置器计划和风险计划就不再有效，直到各自的 sweep 重新运行为止。否则这些计划会永远保持完整且已证明；
    而此案例研究实际就遇到过这种情况：配置器和风险计划在为它们提供数据的基线 sweep 完成前一小时就已发布。

    Sharpe 为空的行会在以上所有处理之前被删除。由于选择依据是验证回测 Sharpe，这些行按定义不符合条件；若保留它们，就会计入覆盖率，
    随后整个冻结集合会在 ``best_validation_sharpe`` 遇到无法排序的成员时失败。已登记但不完整的成员也在同一位置由 :func:`_complete_only` 处理，
    原因相同：过去二者都在覆盖率统计之后才处理，因此若标签唯一的基线不可排序或只写了一半，就会先通过覆盖率检查，最后却从字段中消失。
    """
    labels = sweep_labels(study)
    frames: list[pl.DataFrame] = []
    reached: dict[str, set[str]] = {label: set() for label in labels}
    for label in labels:
        for stage in stages:
            rows = resolve_best_backtest_runs(
                case_study,
                label,
                split="validation",
                stage=stage,
                top_n=9999,
                prediction_hashes=prediction_hashes,
            )
            if "sharpe" in rows.columns:
                rows = rows.filter(pl.col("sharpe").is_not_null())
            admitted: set[str] | None = None
            if stage in PLAN_STAGE_KEYS:
                admitted = planned_backtests(
                    study,
                    case_study=case_study,
                    label=label,
                    stage=stage,
                    prediction_hashes=prediction_hashes,
                )
                if admitted is not None:
                    rows = rows.filter(pl.col("backtest_hash").is_in(list(admitted)))
            rows = _complete_only(study, rows, planned=admitted is not None)
            if rows.is_empty():
                continue
            reached[label].add(stage)
            frames.append(rows)

    uncovered = [label for label in labels if coverage_stage not in reached[label]]
    if uncovered:
        raise RuntimeError(
            f"the holdout field cannot be frozen while these declared labels have no rankable "
            f"validation backtests at the {coverage_stage!r} stage: {uncovered}. Every declared "
            "label is backtested equal-weight, so an absent one means the run is unfinished, and "
            "the set is immutable under its name, so no later run could add it."
        )

    if not frames:
        raise RuntimeError(
            "the holdout field cannot be frozen: no declared label has a rankable validation "
            "backtest at any stage."
        )
    return pl.concat(frames, how="diagonal_relaxed").unique("backtest_hash")


def label_of(study: Study, result: Result) -> str:
    """从训练运行中读取拟合此回测所用的标签。

    选择范围涵盖所有已声明标签，因此下游阶段要使用的标签由胜出项决定，而不是 ``labels.primary``；二者只有偶然情况下相同。

    注册表应从 ``result.root`` 读取，而不是 ``study.root``：结果对象携带其实际解析来源的根目录；对 preview study 而言是
    ``.preview/<case>``，对已发布基线而言是发布根目录。读取 ``study.root`` 会用只存在于 preview 注册表中的哈希查询 canonical 注册表，
    并对上一行刚刚排过名的回测抛出 "has no label in this registry"。对 canonical 工作区结果，两者路径相同。
    """
    registry = result.root / "run_log" / "registry.db"
    with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as db:
        row = db.execute(
            """
            SELECT t.label
            FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE b.backtest_hash = ?
            """,
            (result.hash,),
        ).fetchone()
    if row is None or not row[0]:
        raise RuntimeError(
            f"backtest {result.hash} has no label in this registry, so the stages after the "
            "selection have no label contract to run under"
        )
    return str(row[0])


def open_selection_field(
    study: Study,
    *,
    case_study: str,
    name: str,
    prediction_hashes: Any,
    resolve_best_backtest_runs: Any,
    stages: tuple[str, ...] = FIELD_STAGES,
) -> SelectionField:
    """若存在记录的冻结字段，则读取它；否则按相同规则实时重建。

    读取已记录集合的约束更强：它是不可变的，因此不会随上游变化。实时重建仍采用相同规则，但无法发现上游已经变化。
    返回对象会指出实际采用哪条路径；如今两条路径都覆盖所有已声明标签——此前只有冻结路径如此，因此读者的干净克隆可能会选出
    与已发布版本不同的配置。
    """
    registry = study.root / "run_log" / "registry.db"
    if _recorded_set_count(registry, name):
        candidates = CandidateSet.one(study, name=name)
        if candidates.member_kind != "backtest":
            raise RuntimeError(
                f"candidate set {candidates.hash} holds {candidates.member_kind} members; "
                "the holdout selection requires backtests"
            )
        selected = candidates.best_validation_sharpe()
        return SelectionField(
            name=name,
            members=tuple(candidates.members),
            selected=selected,
            label=label_of(study, selected),
            source=f"frozen candidate set {candidates.hash} ({len(candidates.members)} members)",
            candidate_set=candidates,
        )

    live = resolve_field_members(
        study,
        case_study=case_study,
        prediction_hashes=prediction_hashes,
        resolve_best_backtest_runs=resolve_best_backtest_runs,
        stages=stages,
    )
    # 未登记 Sharpe 的候选项无法排名，因此不具备资格；`completeness()` 也无法发现这一点，因为只要存在指标行，
    # 回测就被视为完整，无论其中是否包含 Sharpe。Polars 降序排序会将 null 排在最前面；若没有此筛选，Sharpe 为 null 的行会高于所有
    # 有效值并被选中。现在完整性检查由 `resolve_field_members` 在覆盖率检查之前执行，使实时字段和冻结字段包含相同成员，
    # 而不是实时路径悄悄删除部分成员后的结果。
    rankable = live.filter(pl.col("sharpe").is_not_null())
    complete: list[Result] = [
        study.results.open(row["backtest_hash"])
        for row in rankable.sort("sharpe", "backtest_hash", descending=[True, False]).iter_rows(
            named=True
        )
    ]
    if not complete:
        raise RuntimeError(
            f"no candidate set {name!r} in this registry and none of the {live.height} "
            "eligible validation backtests carries a Sharpe, so there is no selection to "
            "carry forward"
        )
    selected = complete[0]
    return SelectionField(
        name=name,
        members=tuple(member.hash for member in complete),
        selected=selected,
        label=label_of(study, selected),
        source=(
            f"live ranking of {len(complete)} complete validation backtests "
            f"(no {name!r} in this registry)"
        ),
        candidate_set=None,
    )

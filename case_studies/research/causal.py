from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from case_studies.utils.causal import classify_refutation
from case_studies.utils.registry.specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
    training_hash_from_spec,
)
from case_studies.utils.registry.store import current_causal_identities

from .adapters import get_adapter, registered_adapters
from .contracts import ExecutionTier

if TYPE_CHECKING:
    from .workspace import Study


def _has_causal_runs(db: sqlite3.Connection) -> bool:
    """判断此注册表中是否存在该表。

    在任何因果运行产生之前播种的发布版注册表中没有 ``causal_runs`` 表；在 SELECT 中引用不存在的表会报错，
    而不会返回空结果。下方的回退逻辑正是为了处理此类注册表，因此检查也应放在这里。
    """
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'causal_runs'"
        ).fetchone()
        is not None
    )


def _registry_paths(study: Study, tier: ExecutionTier) -> list[Path]:
    """按从近到远的顺序，返回此层级下因果查询会读取的注册表。

    canonical 层级包含发布版注册表：基于发布版打开的工作区在写入内容之前，其 ``run_log`` 为空，因此已发布的
    canonical 结果只能在发布版注册表中找到。
    """
    roots = [study.storage_root(tier)]
    if tier is ExecutionTier.CANONICAL and study.release_case_root != study.root:
        roots.append(study.release_case_root)
    return [path for path in (root / "run_log" / "registry.db" for root in roots) if path.is_file()]


@dataclass(frozen=True)
class CausalResult:
    study: Study
    hash: str
    spec: dict[str, Any]
    metrics: dict[str, Any]
    execution_tier: str

    @classmethod
    def one(
        cls,
        study: Study,
        *,
        label: str,
        execution_tier: str = "canonical",
    ) -> CausalResult:
        """按声明的标签和执行层级解析唯一的因果结果。"""
        tier = ExecutionTier(execution_tier)

        def _current(db_path: Path) -> list[str]:
            with sqlite3.connect(db_path) as db:
                if not _has_causal_runs(db):
                    return []
                # 此派生逻辑与 register_causal_run 写入时的检查共用。两个副本写出不到一小时就出现了分歧；
                # 这种分歧会因为读者无法看到的歧义而拒绝登记。
                return current_causal_identities(db, label=label, tier=tier.value)

        # 直接采用最靠近且持有请求身份和层级结果的注册表。若合并注册表，在修正输入后重新推导结果的工作区会把
        # 自身读成两个当前身份，并与发布版中的旧身份冲突，从而拒绝操作；若只要发现该标签的任意行就停止，
        # 旧身份的过时工作区行又会遮住当前的已发布结果。
        current: list[str] = []
        for db_path in _registry_paths(study, tier):
            current = _current(db_path)
            if current:
                break
        if len(current) != 1:
            hint = ""
            if len(current) > 1:
                hint = (
                    f" ({', '.join(current)}). A refit left more than one live, and none of "
                    "them says which it retires - re-register the newer with SUPERSEDES_CAUSAL "
                    "naming the older."
                )
            raise ValueError(
                f"causal selection for {label!r} resolved to {len(current)} identities{hint}"
            )
        return cls.open(
            study,
            current[0],
            include_preview=tier is ExecutionTier.PREVIEW,
        )

    @classmethod
    def open(
        cls,
        study: Study,
        causal_hash: str,
        *,
        include_preview: bool = False,
    ) -> CausalResult:
        roots = [(study.root, ExecutionTier.CANONICAL.value)]
        # 基于发布版打开的工作区会从空的 `run_log` 开始，因此发布版登记的 canonical 制品只存在于发布版注册表中。
        # 预测目录和回测目录已经会叠加读取发布版；若此处没有相同的回退逻辑，要求 canonical 因果结果的 preview 运行
        # 就会什么也找不到。
        release_root = study.release_case_root
        if release_root != study.root:
            roots.append((release_root, ExecutionTier.CANONICAL.value))
        if include_preview and study.output_root is not None:
            roots.insert(
                0,
                (
                    study.output_root / ".preview" / study.case_study,
                    ExecutionTier.PREVIEW.value,
                ),
            )
        for root, namespace in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.is_file():
                continue
            with sqlite3.connect(db_path) as db:
                if not _has_causal_runs(db):
                    continue
                # `refutation_n_successful` 是通过一次迁移加入的；此读取不会经过会执行迁移的 opener。这是刻意的，
                # 因为被要求查看注册表的读取若重写其 schema，就变成了写入。若无条件指定该列，在它出现之前写入的注册表上
                # 会抛出 OperationalError；而 `run_resolved_causal_request` 的缓存探测只捕获 KeyError，因此错误会继续抛出，
                # 本应迁移数据库的登记写入也不会发生，重新运行 Notebook 仍会以同样方式失败。
                columns = {
                    row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()
                }
                draws_column = (
                    "refutation_n_successful"
                    if "refutation_n_successful" in columns
                    else "NULL AS refutation_n_successful"
                )
                placebo_column = (
                    "refutation_placebo_json"
                    if "refutation_placebo_json" in columns
                    else "NULL AS refutation_placebo_json"
                )
                placebo_t_column = (
                    "refutation_placebo_t_json"
                    if "refutation_placebo_t_json" in columns
                    else "NULL AS refutation_placebo_t_json"
                )
                frozen_column = (
                    "refutation_frozen_fraction"
                    if "refutation_frozen_fraction" in columns
                    else "NULL AS refutation_frozen_fraction"
                )
                covariance_column = (
                    "covariance_type" if "covariance_type" in columns else "NULL AS covariance_type"
                )
                row = db.execute(
                    "SELECT n_obs, dml_effect, dml_se_hac, p_value_hac, naive_effect, "
                    f"confounding_bias_pct, refutation_p, {draws_column}, spec_json, "
                    f"{placebo_column}, {placebo_t_column}, {frozen_column}, "
                    f"{covariance_column} "
                    "FROM causal_runs WHERE causal_hash = ?",
                    (causal_hash,),
                ).fetchone()
            if row is None:
                continue
            spec = json.loads(row[8])
            tier = str(spec.get("execution_tier", namespace))
            return cls(
                study=study,
                hash=causal_hash,
                spec=spec,
                metrics={
                    "n_obs": row[0],
                    "dml_effect": row[1],
                    "dml_se_hac": row[2],
                    "p_value_hac": row[3],
                    "naive_effect": row[4],
                    "confounding_bias_pct": row[5],
                    "refutation_p": row[6],
                    "refutation_n_successful": row[7],
                    # 提供计算 `refutation_p` 的抽样结果，使读者可以绘制置换分布，而不用描述一个并不存在的图。
                    # 若该列存在但运行早于此字段，则返回空列表而不是 None，调用方只需进行一次检查。
                    "placebo_effects": json.loads(row[9]) if row[9] else [],
                    # t 统计量修正后，`refutation_p` 实际基于这些抽样结果计算。若列表为空，表示该行的 p 值仍按旧方法基于原始
                    # theta 计算，因此偏于拒绝原假设：置换后的处理变量不再能由控制变量预测，其残差仍保留原方差；第二阶段因此
                    # 除以更大的数值，每个安慰剂 theta 都会被压向零，无论数据中是否存在值得发现的效应。若调用方要绘制支撑判定的
                    # 分布，必须使用这些值而非 `placebo_effects`，并在这些值缺失时明确说明。
                    "placebo_t_stats": json.loads(row[10]) if row[10] else [],
                    # 因果反驳自身的警告会提醒读者结合此诊断项判断 p 值，而读者只能从这里取得该项：警告在拟合时触发，
                    # 命中缓存的重新运行不会执行拟合。若该列不存在或反驳过程没有记录此项，应返回 None 而非 0.0；
                    # 零表示置换改变了每一行，这与“不知道”恰好相反。
                    "placebo_frozen_fraction": row[11],
                    # 生成 dml_se_hac 的估计器："driscoll_kraay"、"newey_west" 或 "failed"。None 表示该行写入时尚无记录此项的
                    # 机制，事后无法恢复——回退逻辑以稳健估计器的名称返回 HC0 数值，且数值完全一致，因此没有存储字段能将它与稳健结果区分。
                    "covariance_type": row[12],
                    # 在此处派生该结论，使所有读取方都按同一规则得出相同判断。仅凭 p 值无法知道抽样是否足以拒绝原假设，
                    # 因此调用方若只重新应用阈值，就会把仅仅统计功效不足的运行报告为 "Fails"。抽样次数未知也会造成同一问题：
                    # 在该列出现之前写入的行，其值为 NULL；若只根据 p 值分类，就会得出此派生逻辑正要避免的结论。没有次数，就没有判断。
                    "refutation_class": (
                        classify_refutation(row[6], row[7])
                        if row[6] is not None and row[7] is not None
                        else None
                    ),
                },
                execution_tier=tier,
            )
        raise KeyError(f"unknown causal result {causal_hash!r}")

    @property
    def complete(self) -> bool:
        """判断此行是否包含其所记录运行被要求生成的全部内容。

        若运行要求进行因果反驳，反驳结果也属于完整性要求。若安慰剂重新拟合大多失败，该运行会以 null
        ``refutation_p`` 和 null 抽样次数登记。若仍将其视为完整，会产生两个行本身无法显示的后果：读者会对 null
        做格式化和除法；更糟的是，运行器的缓存探测会将此行提供给所有后续运行，因此第一次失败也成了最后一次拟合，
        缺失的反驳结果此后再也不会重新计算。

        ``n_placebo`` 从规格读取，而不是根据指标推断，因为“没有要求进行反驳”和“要求了反驳但结果未生成”是两种不同状态，
        但在这些列中看起来相同。配置未声明安慰剂时，即使没有 p 值也算完整；若声明了一百个安慰剂，则不完整。

        检查依据是 p 值，特意不依据 ``refutation_n_successful``。该列由一次迁移加入，并列在
        ``MIGRATION_BACKFILLED_COLUMNS`` 中，因此在该列出现之前写入的行都会在此处保留 NULL，无论运行实际情况如何。
        如果要求该列，就会把 schema 信息缺失误当作因果反驳缺失，将所有迁移前的行都判为不完整，造成相反的错误：
        要求重新拟合已有记录的结果。读取方若需要抽样次数（例如计算 p 值下限或得出结论），必须自行处理该列缺失；
        ``refutation_class`` 已采用这种做法。
        """
        refutation = (self.spec.get("computation") or {}).get("refutation") or {}
        requested = int(refutation.get("n_placebo") or 0)
        return (
            self.spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS
            and self.metrics.get("n_obs", 0) > 0
            and self.metrics.get("dml_effect") is not None
            and self.metrics.get("dml_se_hac") is not None
            and (requested == 0 or self.metrics.get("refutation_p") is not None)
        )


@dataclass(frozen=True)
class ResolvedCausalRequest:
    study: Study
    method: str
    spec: dict[str, Any]
    _context: Any
    # 与规格并列保存，但刻意不放入规格：身份描述拟合的内容，而本次运行要取代哪个早期身份是关于注册表的声明。
    # 若把它放进规格，所有声明该字段的运行都会改变哈希；重新拟合后虽会取代一行，却不再是它声称的那一行。
    supersedes: str | None = None

    @property
    def identity(self) -> str:
        return training_hash_from_spec(self.spec)

    def run(self) -> CausalResult:
        module = get_adapter("causal", self.method)
        runner = getattr(module, "run_resolved_causal_request", None)
        if runner is None:
            raise NotImplementedError(f"{self.method!r} has no shared causal runner")
        result = runner(self.study, self.spec, self._context, supersedes=self.supersedes)
        if not isinstance(result, CausalResult):
            raise TypeError(
                f"{self.method!r} runner returned {type(result).__name__}, not CausalResult"
            )
        return result


@dataclass(frozen=True)
class CausalRequest:
    study: Study
    method: str
    label: str
    config_name: str
    overrides: dict[str, Any]
    execution_tier: ExecutionTier
    preview_reductions: dict[str, Any]
    supersedes: str | None = None
    # 提交此请求的 Notebook，用于填写 `runtime_provenance["notebook_path"]`。
    # 这只是溯源信息——`registry/specs.py:_V2_PROVENANCE_FIELDS` 会将其排除在因果身份之外，因此两个 Notebook
    # 提交相同分析时仍会得到同一个哈希。它回答的是哪个 Notebook 生成了该行；`entry_point` 无法回答这个问题，
    # 因为它记录的是模块（`case_studies.utils.causal`），而所有因果 Notebook 都共用该模块。
    notebook: str | None = None

    @classmethod
    def from_request(cls, study: Study, request: dict[str, Any]) -> CausalRequest:
        supported = {
            "method",
            "label",
            "config_name",
            "overrides",
            "execution_tier",
            "preview_reductions",
            "supersedes",
            "notebook",
        }
        unknown = set(request) - supported
        if unknown:
            raise ValueError(f"unsupported causal request fields: {sorted(unknown)}")
        missing = {"method", "label"} - set(request)
        if missing:
            raise ValueError(f"causal request is missing fields: {sorted(missing)}")
        method = str(request["method"])
        available = {binding.name for binding in registered_adapters("causal")}
        if method not in available:
            raise ValueError(f"unsupported causal method {method!r}")
        tier = ExecutionTier(request.get("execution_tier", ExecutionTier.CANONICAL))
        reductions = dict(request.get("preview_reductions") or {})
        if tier is ExecutionTier.PREVIEW and not reductions:
            raise ValueError("preview causal requests must declare every reduction")
        if tier is ExecutionTier.CANONICAL and reductions:
            raise ValueError("canonical causal requests cannot declare preview reductions")
        return cls(
            study=study,
            method=method,
            label=str(request["label"]),
            config_name=str(request.get("config_name", method)),
            overrides=dict(request.get("overrides") or {}),
            execution_tier=tier,
            preview_reductions=reductions,
            supersedes=(str(request["supersedes"]) if request.get("supersedes") else None),
            # 与 `model_requests` 相同，此值默认取自 study：`entry_point` 与 `notebook_path` 回答同一个问题，
            # 同时传入这两个值的 Notebook 会把同一字符串重复传两次。
            notebook=(str(request["notebook"]) if request.get("notebook") else study.entry_point),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "label": self.label,
            "config_name": self.config_name,
            "overrides": dict(self.overrides),
            "execution_tier": self.execution_tier.value,
            "preview_reductions": dict(self.preview_reductions),
            "notebook": self.notebook,
        }
        # 此处有意省略 `supersedes`：解析器会将此字典转换为规格，并对规格计算哈希。`notebook` 则可以安全保留，
        # 原因与不传入 `supersedes` 相同：解析器按名称读取字段，并根据一组明确列出的键构建 `computation`，
        # 因此未被读取的请求键不会进入哈希。它会进入 `provenance`，而身份计算会排除该字段。

    def resolve(self) -> ResolvedCausalRequest:
        module = get_adapter("causal", self.method)
        resolver = getattr(module, "resolve_causal_request", None)
        if resolver is None:
            raise NotImplementedError(f"{self.method!r} has no shared causal resolver")
        spec, context = resolver(self.study, self.as_dict())
        if spec.get("identity_version") != IDENTITY_VERSION:
            raise ValueError("causal resolver did not produce the current identity version")
        if spec.get("resolved_spec_schema") != "ml4t.resolved-spec/v1":
            raise ValueError("causal resolver did not produce the resolved-spec schema")
        if spec.get("execution_tier") != self.execution_tier.value:
            raise ValueError("causal resolver changed the execution tier")
        return ResolvedCausalRequest(self.study, self.method, spec, context, self.supersedes)

    def run(self) -> CausalResult:
        return self.resolve().run()


def causal_supersedes(
    study: Study,
    declaration: str | None,
    label: str,
    *,
    labels: list[str] | None = None,
    execution_tier: str = "canonical",
) -> str | None:
    """仅当此注册表持有该前序身份时，才提供已声明的前序身份。

    因果身份改变后重新拟合的 Notebook 必须命名它要取代的身份，否则 ``_enforce_causal_supersedes`` 会拒绝写入；
    此时 DML 拟合及每一次安慰剂重新拟合都已经耗费完毕。若将该哈希提交到源码中，对作者以外的所有人都会出错：
    ``run_log/`` 被 git 忽略，读者的克隆根本不含因果行；若命名一个不存在的前序身份，也会在同一位置、完成同样的
    计算后失败。作者的修复会变成读者的问题。

    在这里改为将映射作为运行时参数传入也不可行，因为 ``run-production-notebook.sh`` 不会执行参数覆盖；溯源检查
    要求提交的 Notebook 对应当前源码的一次干净执行，因此只通过参数覆盖传入的值永远无法纳入执行戳。

    根据注册表解析该值，才能让同一份已提交声明对双方都正确。当此注册表持有该标签的当前身份时，提供该哈希；
    若不持有（即干净克隆），则不提供。原因相同，规则也与
    :func:`case_studies.research.population.population_supersedes` 为总体哈希采用的规则一致。

    解析仍由 :func:`supersedes_for` 执行；此处只判断解析后的值是否适用。若声明中提到 Notebook 未拟合的标签，
    仍会在那里、拟合之前报错。
    """
    declared = supersedes_for(declaration, label, labels=labels)
    if not declared:
        return None
    tier = ExecutionTier(execution_tier)
    db_path = study.storage_root(tier) / "run_log" / "registry.db"
    if not db_path.is_file():
        return None
    # 与 `population_supersedes` 相同，使用注册表自身的超时设置：并发写入时，即使普通争用也可能在五秒后抛出
    # `database is locked`。
    db = sqlite3.connect(str(db_path), timeout=120.0)
    try:
        db.execute("PRAGMA busy_timeout = 60000")
        try:
            current = current_causal_identities(db, label=label, tier=tier.value)
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error):
                # 锁超时、I/O 错误和只完成一部分迁移的 schema，都不能证明此注册表没有因果身份。若把这些情况当作干净克隆，
                # 就会不提供前序身份；随后 Notebook 会先花费资源完成 DML 拟合和每次安慰剂重新拟合，直到登记时因没有命名
                # 前序身份而拒绝写入。
                raise
            # 完全没有因果表，这是读者克隆中常见的状态，而非罕见情况。理由与 `population_supersedes` 相同。
            return None
    finally:
        db.close()
    return declared if declared in current else None


def supersedes_for(
    declaration: str | None, label: str, *, labels: list[str] | None = None
) -> str | None:
    """从笔记本参数中读取某个标签被取代的因果身份。

    重新拟合会为同一标签生成第二个规范身份，而 ``CausalResult.one`` 必须将标签
    解析为唯一身份，因此运行必须说明它停用哪个身份。Papermill 将参数作为字符串
    传入，所以声明有三种形式：空值，表示不撤销任何身份，拟合本身必须只留下一个
    当前身份；单独的因果哈希，适用于只拟合一个标签的笔记本；或将标签映射到哈希的
    JSON 对象，适用于拟合多个标签的笔记本。

    为笔记本并未拟合的标签声明哈希，是输入错误，而非无效果的操作：运行会继续，
    却不撤销任何身份，最终在注册时失败。因此在此处、付出拟合开销之前就报错。
    """
    text = (declaration or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"SUPERSEDES_CAUSAL is not valid JSON: {text!r}. Give a bare causal hash "
                f'for a single-label notebook, or {{"<label>": "<hash>"}} for several.'
            ) from error
        if not isinstance(mapping, dict):
            raise ValueError(
                f"SUPERSEDES_CAUSAL must be an object mapping label to hash, got {text!r}"
            )
        known = set(labels) if labels is not None else None
        if known is not None:
            unknown = sorted(set(mapping) - known)
            if unknown:
                raise ValueError(
                    f"SUPERSEDES_CAUSAL names {unknown}, which this notebook does not fit. "
                    f"It fits {sorted(known)}."
                )
        value = mapping.get(label)
        return str(value) if value else None
    if labels is not None and len(labels) > 1:
        raise ValueError(
            f"SUPERSEDES_CAUSAL is a bare hash but this notebook fits {sorted(labels)}. "
            f'Use {{"<label>": "<hash>"}} so each label retires its own identity.'
        )
    return text

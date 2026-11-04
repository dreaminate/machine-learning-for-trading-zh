"""跳过输入尚未由重建流程生成的笔记本测试。

重建流程会从头生成每个案例研究产物。重建进行期间，如果某个笔记本依赖的上游阶段尚未运行，
它就没有可读取的输入，测试失败也不能说明笔记本本身有问题。`main` 分支上的 29 个失败中有 24 个属于这种情况，
导致测试套件一个月来都无法提供有效信息。

在 ``overrides.yaml`` 中直接设置 ``skip: true`` 会让问题变得更糟：如果没人移除该跳过项，测试就会悄无声息地停止运行。
因此，只有注册表确认输入缺失时，这里声明的跳过项才会生效。

    case_studies/fx_pairs/12_model_analysis:
      awaiting_rebuild:
        needs: {family: deep_learning, of: fx_pairs}
        issue: 874

``needs`` 列出必须存在的内容：一个 ``family``、一个 ``backtest_stage``、笔记本按名称解析的官方
``populations``，或仅声明 ``registry``。注册表一旦包含完整的家族数据，跳过项就不再生效，测试会重新运行；
这样跳过项不会在原因消失后继续存在，也不必有人记得手动删除它。若某条声明的条件已经满足，
``test_awaiting_rebuild.py`` 会使构建失败，因此过时声明会成为红灯测试，而不是悄然留下缺口。

注册表才是判断依据，而不是日期或清单：
agents 仓库中的 ``scripts/case_study_completion.py`` 也会读取相同的数据表。
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ARTIFACT_ROOT = Path(
    os.environ.get("ML4T_ARTIFACT_ROOT", str(Path.home() / "ml4t" / "artifacts" / "case_studies"))
)


def _registry(case_study: str) -> Path:
    return ARTIFACT_ROOT / case_study / "run_log" / "registry.db"


def family_is_available(case_study: str, family: str, *, label: str | None = None) -> bool:
    """检查注册表中是否至少有一个 ``family`` 的预测配置。

    判断依据是已生成预测，而不是已完成训练：nasdaq100_microstructure 的 GBM 有 15 条训练记录，
    却没有预测集，因此下游笔记本读取该注册表时没有可用内容。某个家族即使完成训练，
    但没有生成任何结果，也不算可用。
    """
    db = _registry(case_study)
    if not db.is_file():
        return False
    query = """
        select count(*)
          from training_runs t
          join prediction_sets p on p.training_hash = t.training_hash
         where t.family = ?
    """
    params: list[str] = [family]
    if label:
        query += " and t.label = ?"
        params.append(label)
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return False
    try:
        return bool(con.execute(query, params).fetchone()[0])
    except sqlite3.DatabaseError:
        # 当前模式无法读取的注册表，笔记本同样无法读取。
        return False
    finally:
        con.close()


def backtest_stage_is_available(case_study: str, stage: str) -> bool:
    """检查注册表中是否包含 ``stage`` 阶段（signal、allocation 等）的回测运行记录。"""
    db = _registry(case_study)
    if not db.is_file():
        return False
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return False
    try:
        return bool(
            con.execute("select count(*) from backtest_runs where stage = ?", (stage,)).fetchone()[
                0
            ]
        )
    except sqlite3.DatabaseError:
        return False
    finally:
        con.close()


def missing_populations(case_study: str, names: list[str]) -> list[str]:
    """列出注册表中缺少官方总体的 ``names``。

    模型分析笔记本按名称解析总体，因此解析到的每个名称都必须存在：四个名称中即使有三个存在，
    笔记本也无法运行，和一个都不存在一样。因此，判断条件是名称集合，而不是数量；
    返回的原因会指出实际缺少的名称，不会在注册表并非空表时笼统地说它为空。

    在研究边界建立前写入的注册表可能根本没有 ``official_populations`` 表。这与表存在但查无记录并不相同，
    但在此处结果一致：无论哪种情况，笔记本都没有可解析的总体。
    """
    db = _registry(case_study)
    if not db.is_file():
        return list(names)
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return list(names)
    try:
        if not con.execute(
            "select 1 from sqlite_master where type = 'table' and name = 'official_populations'"
        ).fetchone():
            return list(names)
        present = {row[0] for row in con.execute("select distinct name from official_populations")}
    except sqlite3.DatabaseError:
        return list(names)
    finally:
        con.close()
    return [name for name in names if name not in present]


def unmet_reason(declaration: dict) -> str | None:
    """若声明的输入仍然缺失，则返回跳过原因；否则返回 None。

    返回 None 可以让跳过项自动失效：重建流程生成输入后，此函数不再返回原因，测试便会重新运行，
    无须修改任何文件。
    """
    needs = declaration.get("needs") or {}
    case_study = needs.get("of")
    if not case_study:
        raise ValueError(f"awaiting_rebuild needs.of is required: {declaration!r}")

    if family := needs.get("family"):
        label = needs.get("label")
        if family_is_available(case_study, family, label=label):
            return None
        target = f"{case_study} {family}" + (f" ({label})" if label else "")
        return f"awaiting rebuild: no predicted {target} in the registry"

    if stage := needs.get("backtest_stage"):
        if backtest_stage_is_available(case_study, stage):
            return None
        return f"awaiting rebuild: no {case_study} backtest at stage {stage!r} in the registry"

    if declared := needs.get("populations"):
        names = [declared] if isinstance(declared, str) else list(declared)
        if not names:
            raise ValueError(f"awaiting_rebuild needs.populations is empty: {declaration!r}")
        absent = missing_populations(case_study, names)
        if not absent:
            return None
        return (
            f"awaiting rebuild: {case_study} has no official population named "
            f"{', '.join(repr(name) for name in absent)}"
        )

    if not _registry(case_study).is_file():
        return f"awaiting rebuild: {case_study} has no registry yet"
    return None

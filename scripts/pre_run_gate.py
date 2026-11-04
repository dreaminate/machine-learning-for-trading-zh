"""Everything that must be true before an expensive model run starts.

A canonical model run costs hours. Discovering afterwards that it recorded no runtime, or that
the same configuration would have resolved to a different identity on another code path, means
paying for it twice. This script states those conditions as executable checks and exits non-zero
if any of them fails, so "we verified the preconditions" is something you can see rather than
something someone remembers to do.

The substantive checks run a real reduced population end to end in a throwaway workspace and then
interrogate what it wrote. A check that reads the source and concludes the code looks right would
pass on exactly the runs that fail.

    uv run python scripts/pre_run_gate.py --case-study etfs --family linear --label fwd_ret_21d

Add ``--json <path>`` to write the report next to the run it cleared.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    measurements: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"  [{mark}] {self.name}: {self.detail}"


@dataclass
class Report:
    case_study: str
    family: str
    label: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def add(self, name: str, passed: bool, detail: str, **measurements: Any) -> Check:
        check = Check(name=name, passed=passed, detail=detail, measurements=measurements)
        self.checks.append(check)
        print(check.render(), flush=True)
        return check


# ---------------------------------------------------------------------------
# 检查
# ---------------------------------------------------------------------------


def check_configurations(report: Report, study, requests) -> None:
    """每个已声明的配置都必须能被解析，且两条解析路径必须一致。

    批量规划器与逐请求解析器都会生成训练身份。若两者不一致，同一个已声明配置就会因执行路径不同
    而注册为两个不同结果，而且 registry 无法检测出其中任何一个的问题。
    """
    from case_studies.research import plan_models

    started = time.perf_counter()
    plan = plan_models(study, requests=list(requests))
    planned = {member.config_name: member.training_hash for member in plan.members}
    resolved = {}
    for request in requests:
        item = request.resolve()
        resolved[item.spec["config_name"]] = item.identity
    elapsed = time.perf_counter() - started

    missing = sorted(set(planned) - set(resolved)) + sorted(set(resolved) - set(planned))
    mismatched = sorted(name for name in planned if planned.get(name) != resolved.get(name))
    report.add(
        "identities agree across resolve paths",
        not missing and not mismatched,
        (
            f"{len(resolved)} configurations, all identities agree ({elapsed:.1f}s)"
            if not missing and not mismatched
            else f"mismatched={mismatched} missing={missing}"
        ),
        configurations=len(resolved),
        resolve_s=elapsed,
    )

    duplicates = len(resolved) - len(set(resolved.values()))
    report.add(
        "identities are distinct",
        duplicates == 0,
        (
            "every configuration has its own identity"
            if duplicates == 0
            else f"{duplicates} configurations share an identity with another"
        ),
    )


def check_fold_preparation(report: Report, study, requests) -> None:
    """每个配置将用于拟合的折都必须能够完成准备，而且只需准备一次。

    特征列全部缺失、折为空，或折中没有带标签的行，都会产生与已记录规格不符的结果。
    这三种情况都在此处抛出错误，而非等到规范运行的第四个小时。
    """
    from case_studies.utils import linear as linear_runner
    from case_studies.utils.folds import clear_memo, holds_in_memory, prepare_standardized_folds

    request = requests[0].as_dict() if hasattr(requests[0], "as_dict") else requests[0]
    base = linear_runner._load_batch_base(study, request)
    declared_width = len(base["mds"].feature_names)

    # 每次准备一个折，并在准备下一个前释放，因为实际运行就是这样准备的，而且无法同时容纳全部折：
    # `us_equities_panel` 有 16 个折，每折 997 万行、71 个特征，同时驻留会占用 90 GB。
    # 仍然检查每个折，变化只是不会同时保留两个折。
    clear_memo()
    widths, rows, first, total = set(), [], None, 0.0
    for split in base["splits"]:
        started = time.perf_counter()
        fold = prepare_standardized_folds(
            base["mds"], [split], train_sample_frac=base["train_sample_frac"]
        )[0]
        elapsed = time.perf_counter() - started
        total += elapsed
        if first is None:
            first = elapsed
            started = time.perf_counter()
            prepare_standardized_folds(
                base["mds"], [split], train_sample_frac=base["train_sample_frac"]
            )
            second = time.perf_counter() - started
        widths.add(fold["X_train"].shape[1])
        rows.append(int(fold["n_train"]))
        del fold
        clear_memo()

    report.add(
        "folds prepare with the declared feature set",
        widths == {declared_width},
        (
            f"{len(base['splits'])} folds, {declared_width} features each, {total:.1f}s to build "
            f"every one"
            if widths == {declared_width}
            else f"design matrix widths {sorted(widths)} against {declared_width} declared features"
        ),
        folds=len(base["splits"]),
        features=declared_width,
        rows=rows,
        prepare_all_folds_s=total,
    )
    # 缓存只保存内存预算容得下的折集合。若它拒绝缓存，第二次调用重新准备就是合理行为；
    # 此时断言耗时应降至十分之一，会把按设计工作的机制误报为故障。
    # 无论哪种情况都报告耗时；只在本应复用时作断言。
    memoized = holds_in_memory(base["mds"], base["splits"][:1])
    report.add(
        "prepared folds are reused, not rebuilt per configuration",
        second < max(first, 1e-6) / 10 if memoized else True,
        (
            f"first preparation {first:.1f}s, reuse {second:.3f}s"
            if memoized
            else f"fold set exceeds the memo budget, so each configuration re-prepares "
            f"(first {first:.1f}s, second {second:.1f}s)"
        ),
        first_s=first,
        reuse_s=second,
        memoized=memoized,
    )


def check_preview_run(report: Report, case_study: str, family: str, label: str) -> dict[str, Any]:
    """端到端运行一个缩小规模的模型总体，并核查其记录。

    其他检查都是为此检查提供支持。它在临时工作区中的小规模资产池上完成拟合、注册与验证，
    再读回记录：若运行无法记录自身耗时，或无法通过总体校验，就会在此处用几秒钟发现失败，
    而非等到规范运行结束。
    """
    from case_studies.research import (
        load_model_configs,
        model_requests,
        open_study,
        run_model_population,
    )

    workspace = Path(tempfile.mkdtemp(prefix=f"pre-run-gate-{case_study}-"))
    measurements: dict[str, Any] = {}
    try:
        study = open_study(case_study, execution_tier="preview", workspace=workspace)
        configs = load_model_configs(study, family, labels=[label])
        requests = model_requests(
            study,
            configs,
            execution_tier="preview",
            preview_reductions={"max_symbols": 5, "folds": [0, 1]},
        )
        started = time.perf_counter()
        execution, population = run_model_population(
            study, requests, population_name=f"pre-run-gate-{family}"
        )
        elapsed = time.perf_counter() - started
        report.add(
            "a reduced population runs end to end",
            True,
            f"{len(execution.runs)} configurations, "
            f"{len(population.members)} prediction sets, {elapsed:.1f}s",
            configurations=len(execution.runs),
            elapsed_s=elapsed,
        )
        measurements = _inspect_registry(report, execution, expected=len(execution.runs))
    except Exception:
        report.add(
            "a reduced population runs end to end",
            False,
            traceback.format_exc(limit=6).strip().splitlines()[-1],
        )
    finally:
        # 激活预览层级后，ML4T_OUTPUT_DIR 指向此临时工作区。在移除工作区前恢复规范运行的激活状态：
        # 此后的每个检查都通过该变量解析路径，耗时外推还会读取建模数据集。
        # 若仍指向已删除的目录，就会恰好在为没有已记录耗时的模型系列提供服务的分支上导致检查失败。
        try:
            open_study(case_study).activate()
        except Exception:
            report.add(
                "the canonical study is restored after the preview",
                False,
                traceback.format_exc(limit=6).strip().splitlines()[-1],
            )
        shutil.rmtree(workspace, ignore_errors=True)
    return measurements


def _inspect_registry(report: Report, execution, *, expected: int) -> dict[str, Any]:
    """读回本次运行记录的自身信息。

    通过训练哈希，将范围限定为本次运行产生的行。此前读取 registry 中的每一行，
    实际评判的却是其中已有的迁移前记录：`cme_futures` 有 202 条早于运行时长列的旧记录，
    它们不可能带有该列，因此这三项检查全部失败；耗时外推结果也达到了 723 分钟，
    因为累加的是这些记录的 `elapsed_s`，而非缩小规模运行的耗时。
    """
    # 只检查本次运行实际拟合的行。复用某行意味着运行器不再重复计算已注册的结果，这是预期行为；
    # 它没有可供测量的拟合，对它作评判会让本应跳过的行导致检查失败。
    reused = {
        item.get("training_hash")
        for item in execution.diagnostics
        if item.get("cache_hit") or (item.get("fitted_folds") == [] and item.get("reused_folds"))
    }
    by_root: dict[Path, list[str]] = {}
    for run in execution.runs:
        if run.training.hash in reused:
            continue
        by_root.setdefault(Path(run.training.root), []).append(run.training.hash)

    rows: list[tuple] = []
    for root, hashes in by_root.items():
        db_path = root / "run_log" / "registry.db"
        if not db_path.exists():
            continue
        placeholders = ",".join("?" * len(hashes))
        with sqlite3.connect(db_path) as db:
            rows.extend(
                db.execute(
                    "SELECT training_hash, elapsed_s, runtime_json FROM training_runs "
                    f"WHERE training_hash IN ({placeholders})",
                    hashes,
                ).fetchall()
            )

    if not rows:
        every_row_reused = len(reused) == len(execution.runs) and bool(execution.runs)
        report.add(
            "training rows record their runtime",
            every_row_reused,
            "every configuration was already registered and was reused, so this run fitted "
            "nothing to measure"
            if every_row_reused
            else f"the run produced no readable training rows under {sorted(map(str, by_root))}",
        )
        return {}

    without_elapsed = [row[0] for row in rows if row[1] is None or row[1] <= 0]
    report.add(
        "training rows record their runtime",
        not without_elapsed,
        (
            f"{len(rows)} rows, every one with a positive elapsed_s"
            if not without_elapsed
            else f"{len(without_elapsed)} of {len(rows)} rows have no elapsed_s: "
            f"{without_elapsed[:5]}"
        ),
        rows=len(rows),
    )

    peaks, cores = [], []
    without_memory = []
    for training_hash, _, runtime_json in rows:
        resources = (json.loads(runtime_json) if runtime_json else {}).get("resources") or {}
        if resources.get("process_peak_rss_bytes"):
            peaks.append(int(resources["process_peak_rss_bytes"]))
        else:
            without_memory.append(training_hash)
        if resources.get("cores_used") is not None:
            cores.append(float(resources["cores_used"]))

    report.add(
        "training rows record peak memory",
        not without_memory,
        (
            f"peak resident {max(peaks) / 1e9:.2f} GB"
            if not without_memory
            else f"{len(without_memory)} of {len(rows)} rows have no peak memory"
        ),
        peak_rss_bytes=max(peaks) if peaks else None,
    )
    report.add(
        "the run reports how much of the machine it used",
        bool(cores),
        (
            f"{max(cores):.1f} cores at peak across {len(cores)} runs"
            if cores
            else "no run recorded CPU seconds, so concurrency cannot be planned"
        ),
        max_cores_used=max(cores) if cores else None,
    )
    report.add(
        "every configuration produced a row",
        len(rows) >= expected,
        f"{len(rows)} training rows for {expected} configurations",
    )
    return {
        "peak_rss_bytes": max(peaks) if peaks else None,
        "max_cores_used": max(cores) if cores else None,
        "preview_elapsed_s": sum(row[1] or 0.0 for row in rows),
    }


def check_the_run_is_costed(
    report: Report,
    study,
    requests,
    preview: dict[str, Any],
    *,
    family: str,
    label: str,
) -> None:
    """未估算耗时的运行无法纳入机器的任务安排。

    两种来源按权威性排序。本模型系列此前规范运行记录的 ``elapsed_s`` 是实测值；
    上方的缩小规模运行则用于外推，并明确标为外推。在此之前，两种来源都不存在：
    当前路径写入的每一行中，该列都是 NULL。
    """
    from case_studies.utils import linear as linear_runner

    recorded = _recorded_family_cost(study, family, label)
    if recorded is not None:
        report.add(
            "the canonical run is costed",
            True,
            f"{recorded['rows']} earlier runs ({recorded['basis']}), median "
            f"{recorded['median_s']:.1f}s each, projected "
            f"{recorded['median_s'] * len(requests) / 60:.0f} min for "
            f"{len(requests)} configurations",
            **recorded,
        )
        return

    if not preview.get("preview_elapsed_s"):
        report.add(
            "the canonical run is costed",
            False,
            "no earlier run recorded its cost and the reduced run produced no measurement",
        )
        return

    request = requests[0].as_dict() if hasattr(requests[0], "as_dict") else requests[0]
    base = linear_runner._load_batch_base(study, request)
    canonical_rows = base["mds"].dataset.height
    canonical_folds = len(base["splits"])
    # 缩小规模的运行使用五个实体和两个折；耗时随拟合行数缩放，
    # 即每折行数乘以折数。
    entities = base["mds"].dataset.get_column(base["mds"].entity_cols[0]).n_unique()
    scale = (entities / 5) * (canonical_folds / 2)
    projected_s = preview["preview_elapsed_s"] * scale
    report.add(
        "the canonical run is costed",
        True,
        f"no recorded cost for this family yet; extrapolated from the reduced run "
        f"({preview['preview_elapsed_s']:.1f}s at 5 of {entities} entities and 2 of "
        f"{canonical_folds} folds) to about {projected_s / 60:.0f} min",
        projected_s=projected_s,
        basis="extrapolated from the reduced run",
        canonical_rows=canonical_rows,
        canonical_folds=canonical_folds,
        entities=entities,
    )


def _recorded_family_cost(study, family: str, label: str) -> dict[str, Any] | None:
    """同一模型系列和标签此前规范运行的已记录时长中位数。

    优先使用当前身份版本的记录：它们是在最终确定的标签与特征上拟合的，
    因而能度量正在安排的运行。重建前的记录单独报告，且只作为下限：
    其计时使用的特征已经由第 01–05 阶段替换；`REBUILD-PLAN.md` 第 4 节
    实测表明，这一变化使 L1 配置的耗时改变了一个数量级。

    九个 registry 中有五个仍使用重建前的 schema，其 `training_runs` 中
    既没有 `execution_tier`，也没有 `identity_version`。
    查询 registry 不存在的列，曾使此处在 `sp500_equity_option_analytics` 和
    `us_firm_characteristics` 上崩溃，因此现在按实际存在的列构建查询。
    """
    db_path = study.root / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(training_runs)")}
        if "elapsed_s" not in columns:
            return None
        canonical_only = ["execution_tier = 'canonical'"] if "execution_tier" in columns else []
        attempts: list[tuple[str, list[Any], str]] = []
        if "identity_version" in columns:
            attempts.append(
                ("identity_version = 3 AND label = ?", [label], "measured on the finalized inputs")
            )
            attempts.append(("(identity_version IS NULL OR identity_version < 3)", [], "floor"))
        else:
            attempts.append(("1 = 1", [], "floor, pre-rebuild schema"))

        for clause, extra, basis in attempts:
            where = " AND ".join(["family = ?", "elapsed_s IS NOT NULL", clause, *canonical_only])
            rows = sorted(
                row[0]
                for row in db.execute(
                    f"SELECT elapsed_s FROM training_runs WHERE {where}", [family, *extra]
                )
            )
            if rows:
                return {"rows": len(rows), "median_s": rows[len(rows) // 2], "basis": basis}
    return None


def check_registry_ready(report: Report, case_study: str) -> None:
    """规范 registry 必须存在、可写，且包含运行将写入的表。

    九个 registry 中有五个早于总体表和覆盖率表；若断言这些表必须存在，就会拒绝这五个。
    这些表并不存在实质性缺失：`_open_registry` 会在打开时迁移并创建它们，因此运行本来就会添加它们。
    所以此检查通过该代码路径打开 registry，并报告打开操作带来的变化；
    这正是“这些表大概会出现”与“它们已经存在”的区别。
    打开操作是幂等的，且只添加结构，不读取、写入或修改任何行。
    """
    from case_studies.utils.registry.store import _open_registry
    from utils.paths import get_case_study_dir

    case_dir = get_case_study_dir(case_study)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        report.add("canonical registry is ready", False, f"no registry at {db_path}")
        return

    def tables_in(path: Path) -> set[str]:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            return {
                row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }

    before = tables_in(db_path)
    try:
        db = _open_registry(case_dir)
        try:
            existing = db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
        finally:
            db.close()
    except Exception as exc:
        report.add("canonical registry is ready", False, f"cannot open for writing: {exc}")
        return

    after = tables_in(db_path)
    required = {"training_runs", "prediction_sets", "official_populations", "prediction_coverage"}
    missing = sorted(required - after)
    added = sorted(after - before)
    report.add(
        "canonical registry is ready",
        not missing,
        (
            f"{len(after)} tables, {existing} existing training rows"
            + (f"; migrated on open, added {len(added)}: {added[:4]}" if added else "")
            if not missing
            else f"missing tables after migration: {missing}"
        ),
        existing_training_rows=existing,
        tables_added=added,
    )


def check_notebook_is_current(report: Report, case_study: str, notebook: str | None) -> None:
    """即将运行的 Notebook 必须与其导入的模块保持同步。"""
    if notebook is None:
        return
    source = REPO_ROOT / "case_studies" / case_study / f"{notebook}.py"
    paired = source.with_suffix(".ipynb")
    report.add(
        "the notebook exists as a pair",
        source.exists() and paired.exists(),
        f"{source.name} and {paired.name}"
        if source.exists() and paired.exists()
        else f"missing {source if not source.exists() else paired}",
    )


def check_supersedes_declarations(report: Report, case_study: str, notebook: str | None) -> None:
    """本次运行可能读取的每个 `SUPERSEDES_*` 字面量都必须仍指向存在的代次。

    若字面量指向 registry 已不再保存的哈希，`population_supersedes` 会扣下该声明，
    随后 `create` 会拒绝写入。指向已被最新代次替代的代次也会遭到拒绝：
    解析器会提供该哈希，但 `create` 只接受最新代次，因此拒绝它。
    两种拒绝都会发生在冻结时，也就是已经付出拟合成本*之后*；这正是本检查要防止的情况。
    在那之前，两者都不可见：未改变的重运行会匹配成员，从不读取声明，
    因此字面量可以经历任意多次成功运行，直到首次改变集合成员时才失败，
    而这种重新拟合正是 Notebook 存在的目的。

    检查器打印的修复值是 `"live"`，而非当前头部哈希；两者的差别正是此问题反复出现的原因。
    头部哈希是 registry 每次发布都会改变的值，因此复制它只能维持到下次冻结该沿革的运行；
    `case_studies.research.population.SUPERSEDES_LIVE` 指定的则是沿革，并在运行时解析。

    `scripts/check_supersedes_literals.py` 自 #944 起就能回答此问题，
    但之前没有任何地方会在运行前调用它。此检查不能放在 CI 中：它需要 `run_log/`，
    而该目录被 gitignore 忽略，所以 CI 没有 registry 可查；这里则有。

    无法导入检查器时报告失败，而非通过，原因与 `check_notebook_prose` 中相同：
    未执行却通过的检查比没有检查更糟。
    """
    try:
        # 使用本模块自身的目录，而非 `REPO_ROOT`：检查器是同目录文件，
        # 无论正在检查哪个目录树，这一点都不变。
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_supersedes_literals import _registry_for, check_case_study

        from utils.paths import get_case_study_dir
    except Exception as error:  # noqa: BLE001 - 报告原因，而非抛出异常
        report.add(
            "supersedes literals name live generations",
            False,
            f"could not load scripts/check_supersedes_literals.py: {error}",
        )
        return

    # 检查器自身默认使用 `~/ml4t/artifacts/case_studies`，只有在标准检出目录中，
    # `run_log/` 符号链接才恰好指向这里。改用 `check_registry_ready` 的方式解析 registry，
    # 使 `ML4T_OUTPUT_DIR` 或迁移后的 `CASE_STUDIES_DIR` 下的运行，
    # 对照自己实际将写入的 registry 检查，而非对照别处的 registry。
    artifacts_root = get_case_study_dir(case_study, create=False).parent
    registry = _registry_for(case_study, artifacts_root)
    if not registry.exists():
        # registry 缺失并不等于“没有失效声明”。`check_case_study` 将其记录为
        # `no-registry` 发现，而非 `stale`；若让它通过，就会给出本检查要防止的误报通过。
        report.add(
            "supersedes literals name live generations",
            False,
            f"no registry at {registry}, so no declaration was checked",
        )
        return

    try:
        findings = check_case_study(case_study, repo_root=REPO_ROOT, artifacts_root=artifacts_root)
    except Exception as error:  # noqa: BLE001
        report.add(
            "supersedes literals name live generations",
            False,
            f"the checker raised against {case_study}: {error}",
        )
        return

    # 使用 `refused_at_the_freeze`，而非 `is_stale`。有两种状态会被拒绝；只读取失效状态，
    # 曾使语料中的 19 个声明被误报为通过：`behind` 指向已被最新代次替代的代次，
    # `population_supersedes` 会提供它，而 `create` 只接受最新代次，所以随后会拒绝它。
    # 2026-09-11，`us_equities_panel/06_linear` 浪费了 78 分钟冷启动拟合时，
    # 就处于这种状态，而本检查当时会让它通过。
    stale = [f for f in findings if f.refused_at_the_freeze]
    # 若指定了 Notebook，范围就限定为即将运行的那一个。同目录其他 Notebook 中的失效字面量
    # 应由对应运行修复，不能阻塞本次运行。
    if notebook is not None:
        stale = [f for f in stale if f.notebook == f"{notebook}.py"]

    scope = f"{case_study}/{notebook}.py" if notebook else case_study
    if not stale:
        report.add(
            "supersedes literals name live generations",
            True,
            f"no refused declaration in {scope}",
            checked=len(findings),
        )
        return

    lines = [
        f"{f.notebook}:{f.parameter} = {f.declared!r}"
        + (f" -> paste {f.remedy!r}" if f.remedy else " -> no head to paste; look")
        for f in stale
    ]
    report.add(
        "supersedes literals name live generations",
        False,
        f"{len(stale)} declaration(s) in {scope} that the registry refuses, each of which "
        f"refuses the write at the freeze once membership moves: " + "; ".join(lines),
        stale=[asdict(f) for f in stale],
    )


def check_notebook_prose(report: Report, case_study: str, notebook: str | None) -> None:
    """Notebook 的讲解文本与图表标题必须在执行前符合标准。

    执行 Notebook 会写入来源记录，因此执行后修正文案就要再运行一次。
    2026-08-17，`etfs/06_linear` 在运行、提交并被 Stefan 阅读时，仍有四处图表标题违规：
    两处将计算值插入标题，两处超过 75 字符上限，因为从编写到运行之间没有任何检查。
    检查器位于 agents 仓库中，因此本检查找不到它们时会报告失败，而非通过：
    未执行却通过的检查比没有检查更糟。
    """
    if notebook is None:
        return
    source = REPO_ROOT / "case_studies" / case_study / f"{notebook}.py"
    agents_root = Path(
        os.environ.get("ML4T_AGENTS_ROOT", Path.home() / "ml4t" / "agents")
    ).expanduser()
    checkers = {
        "prose": agents_root / "scripts" / "check_notebook_prose.py",
        "conformance": agents_root / "scripts" / "check_notebook_conformance.py",
    }
    missing = sorted(name for name, path in checkers.items() if not path.is_file())
    if missing:
        report.add(
            "the notebook passes the prose and figure standard",
            False,
            f"cannot find the {', '.join(missing)} checker under {agents_root}; "
            "set ML4T_AGENTS_ROOT",
        )
        return

    commands = [
        [sys.executable, str(checkers["prose"]), str(source)],
        [
            sys.executable,
            str(checkers["conformance"]),
            # 按 Notebook 的功能而非编号判断：模型执行分别位于 06_linear、07_gbm 和 08_tabular_dl，
            # 按编号解析时，除了第一个之外都找不到标准。
            "--stem",
            notebook.split("_", 1)[-1],
            # 只有运行后才能判断已执行的 Notebook 是否保留了图表；
            # scripts/validate_notebook_run.py 会在那时检查。若在此处检查，
            # 每个重写过的 Notebook 都会因尚未执行而失败。
            "--pre-run",
            "--case-study",
            case_study,
            "--public-root",
            str(REPO_ROOT),
        ],
    ]
    failures = []
    for command in commands:
        finished = subprocess.run(command, capture_output=True, text=True, cwd=agents_root)
        if finished.returncode != 0:
            failures.append((finished.stdout + finished.stderr).strip().splitlines())
    report.add(
        "the notebook passes the prose and figure standard",
        not failures,
        "prose and conformance checkers report no violations"
        if not failures
        else "; ".join(line for block in failures for line in block[-3:]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-study", required=True)
    parser.add_argument("--family", default="linear")
    parser.add_argument("--label", required=True)
    parser.add_argument("--notebook", default=None, help="notebook stem, e.g. 06_linear")
    parser.add_argument("--json", type=Path, default=None, help="write the report here")
    parser.add_argument(
        "--skip-preview",
        action="store_true",
        help="skip the end-to-end reduced run (the substantive check; for debugging only)",
    )
    args = parser.parse_args()

    from case_studies.research import load_model_configs, model_requests, open_study

    report = Report(case_study=args.case_study, family=args.family, label=args.label)
    print(f"\npre-run gate: {args.case_study} / {args.family} / {args.label}\n", flush=True)

    check_registry_ready(report, args.case_study)
    check_notebook_is_current(report, args.case_study, args.notebook)
    check_notebook_prose(report, args.case_study, args.notebook)
    check_supersedes_declarations(report, args.case_study, args.notebook)

    study = open_study(args.case_study, execution_tier="canonical")
    configs = load_model_configs(study, args.family, labels=[args.label])
    requests = model_requests(study, configs)
    if not requests:
        report.add("configurations are declared", False, "the training menu declares none")
    else:
        report.add(
            "configurations are declared",
            True,
            f"{len(requests)} configurations for {args.label}",
        )
        check_configurations(report, study, requests)
        if args.family == "linear":
            check_fold_preparation(report, study, requests)

    if not args.skip_preview:
        preview = check_preview_run(report, args.case_study, args.family, args.label)
        if requests:
            check_the_run_is_costed(
                report, study, requests, preview, family=args.family, label=args.label
            )

    print()
    if report.passed:
        print(f"GATE PASSED - {len(report.checks)} checks\n")
    else:
        failed = [check.name for check in report.checks if not check.passed]
        print(f"GATE FAILED - {len(failed)} of {len(report.checks)} checks: {failed}\n")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(report), indent=2, default=str) + "\n")
        print(f"report written to {args.json}\n")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

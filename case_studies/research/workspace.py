from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from case_studies.utils.runtime import source_commit
from scripts.create_experiment import create_experiment
from utils.paths import REPO_ROOT

from .contracts import ExecutionTier

if TYPE_CHECKING:
    from .catalog import BacktestCatalog, PredictionCatalog
    from .causal import CausalRequest
    from .labels import LabelCatalog
    from .models import ModelRequest
    from .recovery import ExecutionLedger
    from .results import ResultsCatalog
    from .strategy import Strategy


_ACTIVE_OUTPUT_ROOT: Path | None = None


def default_release_root() -> Path:
    """返回调用方未指定时 study 读取的已发布目录。

    对读者和生产环境而言，默认值是 ``REPO_ROOT``；对于干净检出，这就是全部，因为其中不存在
    ``case_studies/<case study>/run_log``。

    ``ML4T_RELEASE_ROOT`` 可以覆盖该值，测试运行器会设置它。在维护者工作树中，相同路径是指向 ``~/ml4t/artifacts`` 的符号链接；
    因此，测试运行若通过 ``REPO_ROOT`` 解析 canonical 读取路径，就会把机器上的已发布目录叠加到隔离工作区。对刚播种的 fx_pairs
    夹具进行测量时，工作区有 23 行目录数据，读取到的却是 749 行；而 CI 运行器没有该符号链接，只读取已播种的 23 行。
    同样代码，不同行数；并且在 push 前实际运行测试套件的环境反而不具备隔离性：本地通过不代表 CI 通过，本地失败也不代表 CI 失败。

    将此值指向类似检出目录的树，才能让二者一致。这并未改变“canonical”的含义——已发布目录仍会叠加到工作区；
    ``test_workspace_overlay_restarts_without_copying_release_run_log`` 固定了这一契约——改变的只是未显式指定时使用哪个已发布目录。
    """
    named = os.environ.get("ML4T_RELEASE_ROOT")
    return Path(named).expanduser().resolve() if named else REPO_ROOT


def _resolve_release_root(named: str | Path | None) -> Path:
    """显式指定的发布根目录优先于环境变量，环境变量又优先于 REPO_ROOT。"""
    if named is None:
        return default_release_root()
    return Path(named).expanduser().resolve()


def _resolve_entry_point(named: str | None) -> str | None:
    """显式入口点优先于运行器通过 `ML4T_ENTRY_POINT` 指定的入口点。

    优先级与 `_resolve_release_root` 相同，原因也相同：调用方最了解实际情况；环境变量至少提供了一些信息；两者都不应由程序推断。

    内核无法自行确定入口点，因此由启动器设置该变量。在 papermill 下，正在执行的文件是临时 `.ipynb`，没有 `__file__`，
    Notebook 的任何信息也不会传到内核。2026-09-12 对 papermill 运行进行探测，在 `os.environ`、`globals()` 和 `dir()` 中查找
    `PAPERMILL_*`，三者结果均为空。因此，恰恰在需要此值时，通过调用栈推断是错误的；应显式提供字段，而不是推断。
    `nb-run.sh` 和 `tests/pm_helpers.run_notebook` 在启动时都知道文件名主干，因此由它们传入。

    该值会规范化为文件名主干：移除目录部分和 `.py` 或 `.ipynb` 后缀，因此 `case_studies/etfs/08_tabular_dl.py` 和
    `08_tabular_dl` 会记录为同一个值。注册表中目前两种写法都存在——`nasdaq100_microstructure` 同时记录了
    `14_backtest.py` 和 `06_linear`——若同一列有时包含扩展名，每个查询都必须额外移除扩展名。
    """
    if named is None:
        named = os.environ.get("ML4T_ENTRY_POINT")
    if not named:
        return None
    stem = Path(named).name
    for suffix in (".py", ".ipynb"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem or None


def _release_manifest_digest(case_dir: Path) -> str:
    release_manifest = case_dir / "run_log" / ".release" / "SHA256SUMS"
    if release_manifest.exists():
        return hashlib.sha256(release_manifest.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for path in sorted(p for p in case_dir.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(case_dir)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _source_commit(release_root: Path) -> str:
    """返回研究基线所依据的提交，并附带工作树标记。

    `case_studies/utils/causal.py:1338` 会将该值复制到因果运行的 runtime provenance 中的 `source_commit` 字段，
    因此它与模型运行器声明的是同一来源，并带有相同标记。
    """
    return source_commit(release_root)


def _clear_root_sensitive_caches() -> None:
    from case_studies.utils import backtest_loaders, cv_window
    from case_studies.utils.registry import specs
    from utils import artifact_specs

    for cached in (
        artifact_specs._load_setup_config_cached,
        artifact_specs._load_market_data_spec_cached,
        artifact_specs._load_label_spec_cached,
        artifact_specs._load_feature_spec_cached,
        cv_window._load_setup_yaml,
        cv_window._fold_splits,
        cv_window._holdout_window,
        backtest_loaders._load_backtest_preset_config,
        backtest_loaders._load_case_setup_yaml,
    ):
        cached.cache_clear()
    specs._CONFIG_DIR = None


def _resolved_directory_symlink(path: Path) -> Path | None:
    if not path.is_symlink():
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _ensure_input_link(preview_case: Path, source: Path) -> None:
    """将 `<preview>/<name>` 指向当前 study 的输入目录。

    此链接属于当前激活的 study，因此若它由上一个 study 创建，应重新指向当前目录，而不是拒绝操作。此前这里会抛出异常，
    导致同一工作区中的第二个 study 在激活 preview 时失败。拒绝操作并不更安全：若保留旧链接，preview 会以当前 study 名称读取
    上一个 study 的标签。下方 `_ensure_config_link` 对 `config` 采用了相同处理；二者此前不一致才是缺陷所在。
    """
    resolved = source.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"preview input is not a directory: {source}")
    link = preview_case / source.name
    if _resolved_directory_symlink(link) == resolved:
        return
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise ValueError(f"preview input path must be a directory symlink: {link}")
    link.symlink_to(resolved, target_is_directory=True)


def _ensure_config_link(link: Path, source: Path) -> None:
    resolved = source.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"preview config is not a directory: {source}")
    if _resolved_directory_symlink(link) == resolved:
        return
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        if not link.is_dir():
            raise ValueError(f"preview config path is not a directory: {link}")
        backup = link.with_name(f".{link.name}.{uuid.uuid4().hex}.stale")
        link.rename(backup)
        try:
            link.symlink_to(resolved, target_is_directory=True)
        except Exception:
            backup.rename(link)
            raise
        shutil.rmtree(backup)
        return
    link.symlink_to(resolved, target_is_directory=True)


@dataclass(frozen=True)
class Study:
    case_study: str
    root: Path
    release_root: Path
    output_root: Path | None
    read_only: bool
    manifest: dict
    # 打开此 study 的 Notebook；它会记录在每次登记的训练运行中，使注册表能够回答“哪个 Notebook 写入了此记录”。
    # 该值由调用方明确提供，而非推断：在 papermill 下，正在执行的文件是临时 .ipynb，`__file__` 甚至可能完全不存在，
    # 因此恰恰在需要答案时通过调用栈查找会出错。唯一改变的是信息提供方——若 Notebook 传入值则由 Notebook 提供，
    # 否则由运行器通过 `ML4T_ENTRY_POINT` 提供。参见 `_resolve_entry_point`。
    entry_point: str | None = None
    # 记录此 study 打开时采用的层级，而不是重新推导。`ML4T_OUTPUT_DIR` 是进程全局变量，且 `activate` 从不清除它；
    # 因此，任何从环境变量读取层级的调用方，在询问“此 study 是否为 preview”时，实际回答的都是“此进程中是否有任意 preview 处于活动状态”。
    # 一个进程同时持有两个 study 时，这两个问题的答案可能不同，而且过去两个方向的偏差都发生过——参见此处修复的两个故障。
    execution_tier: ExecutionTier = ExecutionTier.CANONICAL

    # 仅由 `Study.at` 设置：此时已发布案例目录就是 study 被传入的根目录，无法从 `release_root` 推导，
    # 例如测试夹具根目录，或任何不符合 `<repo>/case_studies/<name>` 形式的输出目录。
    release_case_dir: Path | None = None

    @classmethod
    def at(
        cls,
        case_dir: str | Path,
        *,
        case_study: str | None = None,
        entry_point: str | None = None,
    ) -> Study:
        """基于一个注册表根目录创建只读 study，从不执行激活。

        其他所有入口最终都会调用 `activate()`，在整个进程范围内重写 `ML4T_OUTPUT_DIR`，
        并清除依赖根目录的缓存。对于*生成*结果的 notebook，这正是目的：决定写入位置。
        对只读取结果的 notebook，它却会悄然将后续所有路径查询移到不同于原先解析结果的案例目录。
        `open_study(execution_tier="preview")` 会移到 `.preview/<case>`，该处的注册表初建时为空。
        指向它的分析 notebook 不会失败，而是对空内容生成报告。

        此入口接收调用方已经解析的目录，只读取该注册表：`root` 和 `release_case_root`
        都是 `case_dir`，因此 `OfficialPopulation.one` 和 `Result.open` 只读取它，不读取其他位置。
        """
        case_dir = Path(case_dir).expanduser().resolve()
        entry_point = _resolve_entry_point(entry_point)
        return cls(
            case_study=case_study or case_dir.name,
            root=case_dir,
            release_root=REPO_ROOT,
            output_root=None,
            read_only=True,
            manifest={
                "schema_version": 1,
                "case_study": case_study or case_dir.name,
                "single_root": str(case_dir),
            },
            entry_point=entry_point,
            release_case_dir=case_dir,
        )

    @classmethod
    def open(
        cls,
        case_study: str,
        workspace: str | Path | None = None,
        *,
        release_root: str | Path | None = None,
        entry_point: str | None = None,
        execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    ) -> Study:
        execution_tier = ExecutionTier(execution_tier)
        release_root = _resolve_release_root(release_root)
        entry_point = _resolve_entry_point(entry_point)
        release_case_dir = release_root / "case_studies" / case_study
        if not release_case_dir.is_dir():
            raise FileNotFoundError(f"Unknown released case study: {release_case_dir}")

        if workspace is None:
            study = cls(
                case_study=case_study,
                root=release_case_dir,
                release_root=release_root,
                output_root=None,
                read_only=True,
                manifest={
                    "schema_version": 1,
                    "case_study": case_study,
                    "baseline_source_commit": _source_commit(release_root),
                    "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                },
                entry_point=entry_point,
                execution_tier=execution_tier,
            )
            study.activate()
            return study

        output_root = Path(workspace).expanduser().resolve()
        target = output_root / case_study
        manifest_path = target / ".study.json"
        if target.exists():
            if not manifest_path.is_file():
                isolated_root = os.environ.get("ML4T_OUTPUT_DIR")
                may_adopt = (
                    isolated_root is not None
                    and Path(isolated_root).expanduser().resolve() == output_root
                    and not target.is_symlink()
                    and (target / "config").is_dir()
                )
                if not may_adopt:
                    raise ValueError(f"Existing workspace has no .study.json manifest: {target}")
                manifest = {
                    "schema_version": 1,
                    "case_study": case_study,
                    "baseline_source_commit": _source_commit(release_root),
                    "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                    "created_at": datetime.now(UTC).isoformat(),
                    "adopted_output_root": True,
                }
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            else:
                manifest = json.loads(manifest_path.read_text())
            if manifest.get("schema_version") != 1 or manifest.get("case_study") != case_study:
                raise ValueError(f"Invalid workspace manifest: {manifest_path}")
        else:
            manifest = {
                "schema_version": 1,
                "case_study": case_study,
                "baseline_source_commit": _source_commit(release_root),
                "baseline_manifest_sha256": _release_manifest_digest(release_case_dir),
                "created_at": datetime.now(UTC).isoformat(),
            }
            create_experiment(
                case_study,
                output_root,
                repo_root=release_root,
                manifest=manifest,
                include_release_run_log=False,
            )
        study = cls(
            case_study=case_study,
            root=target,
            release_root=release_root,
            output_root=output_root,
            read_only=False,
            manifest=manifest,
            entry_point=entry_point,
            execution_tier=execution_tier,
        )
        from case_studies.utils.registry.store import _open_registry

        _open_registry(target).close()
        study.activate()
        return study

    @classmethod
    def regenerate(
        cls,
        case_study: str,
        *,
        release_root: str | Path | None = None,
        entry_point: str | None = None,
    ) -> Study:
        """打开规范生成产物的链接，供维护者重新生成。"""
        release_root = _resolve_release_root(release_root)
        entry_point = _resolve_entry_point(entry_point)
        _refuse_incidental_regeneration(release_root)
        case_dir = release_root / "case_studies" / case_study
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Unknown released case study: {case_dir}")
        generated = (case_dir / "features", case_dir / "labels", case_dir / "run_log")
        invalid = [path for path in generated if _resolved_directory_symlink(path) is None]
        if invalid:
            raise PermissionError(
                f"canonical regeneration requires generated-artifact directory symlinks: {invalid}"
            )
        study = cls(
            case_study=case_study,
            root=case_dir,
            release_root=release_root,
            output_root=case_dir.parent,
            read_only=False,
            entry_point=entry_point,
            manifest={
                "schema_version": 1,
                "case_study": case_study,
                "baseline_source_commit": _source_commit(release_root),
                "baseline_manifest_sha256": _release_manifest_digest(case_dir),
                "regeneration": True,
            },
        )
        study.activate()
        return study

    def activate(self, execution_tier: str | ExecutionTier | None = None) -> Path:
        global _ACTIVE_OUTPUT_ROOT
        tier = self.execution_tier if execution_tier is None else ExecutionTier(execution_tier)
        if self.read_only:
            # 将路径辅助函数指向此 study 当前使用的根目录，而不是清除环境变量。`get_case_study_dir` 会读取 `ML4T_OUTPUT_DIR`；
            # 若变量不存在，则回退到仓库自身的 `case_studies/`。因此，清除变量会让进程之后的所有路径查找——包括
            # `LabelCatalog.get` 查找标签制品——从调用方解析的目录转到仓库目录。在重定向的输出根目录下，该目录没有文件，
            # 于是报错会表现为制品缺失，而不是根目录被更改：sp500_equity_option_analytics 的 20_strategy_analysis
            # 就曾通过潜在因子 holdout 钩子以这种方式失败。
            #
            # `get_case_study_dir` 会拼接 `ML4T_OUTPUT_DIR / case_study`，因此该变量应设置为此根目录的父目录，
            # 且仅当根目录确实以案例研究名称命名时才如此。若根目录不是这种形式，就保留变量当前值：调用方设置的值比仓库默认路径更可能正确。
            if self.root.name == self.case_study:
                output_root = self.root.parent
                if output_root != _ACTIVE_OUTPUT_ROOT:
                    os.environ["ML4T_OUTPUT_DIR"] = str(output_root)
                    _ACTIVE_OUTPUT_ROOT = output_root
            _clear_root_sensitive_caches()
            return self.root

        base_output_root = self.output_root
        assert base_output_root is not None
        output_root = base_output_root
        if tier is ExecutionTier.PREVIEW:
            output_root = output_root / ".preview"
            preview_case = output_root / self.case_study
            preview_case.mkdir(parents=True, exist_ok=True)
            _ensure_config_link(preview_case / "config", self.root / "config")
            shared_config = base_output_root / "config"
            if shared_config.exists():
                _ensure_config_link(output_root / "config", shared_config)
            # `benchmark` 与 labels 和 features 一样，属于已提交的只读输入，没有任何第 06 阶段及之后的 Notebook 会写入。
            # 九个案例研究都包含该目录。若不链接它，`benchmark_dir` 会解析到 preview 根目录，`load_benchmark_metrics` 返回 None，
            # `load_benchmark_returns` 返回空数据框；随后 `20_strategy_analysis` 在将选定策略与磁盘上另一目录中的基准比较时失败。
            # 建立链接后，该 Notebook 才能参加冒烟运行，而无需被结构性地豁免。
            for name in ("labels", "features", "benchmark"):
                source = self.root / name
                if source.exists():
                    _ensure_input_link(preview_case, source)
            from case_studies.utils.registry.store import _open_registry

            _open_registry(preview_case).close()
        if output_root != _ACTIVE_OUTPUT_ROOT:
            os.environ["ML4T_OUTPUT_DIR"] = str(output_root)
            _ACTIVE_OUTPUT_ROOT = output_root
        _clear_root_sensitive_caches()
        return output_root / self.case_study

    def storage_root(self, execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL) -> Path:
        tier = ExecutionTier(execution_tier)
        if tier is ExecutionTier.PREVIEW:
            if self.read_only:
                raise PermissionError("read-only release cannot create preview results")
            assert self.output_root is not None
            return self.output_root / ".preview" / self.case_study
        return self.root

    def require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("released baseline is read-only; open a workspace to write")

    @property
    def labels(self) -> LabelCatalog:
        from .labels import LabelCatalog

        return LabelCatalog(self)

    @property
    def results(self) -> ResultsCatalog:
        from .results import ResultsCatalog

        return ResultsCatalog(self)

    @property
    def predictions(self) -> PredictionCatalog:
        from .catalog import PredictionCatalog

        return PredictionCatalog(self)

    @property
    def backtests(self) -> BacktestCatalog:
        from .catalog import BacktestCatalog

        return BacktestCatalog(self)

    @property
    def release_root_is_immutable(self) -> bool:
        """此 study 打开期间，已发布案例目录是否保证不发生变化。

        已发布根目录是一份检出内容，因此读取方可以告知 SQLite 文件不可变，并跳过加锁。
        `Study.at` 的根目录则是调用方指定的任意目录，仍可能被写入；此时作出同样承诺就不成立，
        读取也可能遗漏 study 构造之后提交的行。
        """
        return self.release_case_dir is None

    @property
    def release_case_root(self) -> Path:
        if self.release_case_dir is not None:
            return self.release_case_dir
        return self.release_root / "case_studies" / self.case_study

    @property
    def executions(self) -> ExecutionLedger:
        from .recovery import ExecutionLedger

        return ExecutionLedger(self)

    def strategy(self, **request) -> Strategy:
        from .strategy import Strategy

        return Strategy.from_request(self, request)

    def model(self, **request) -> ModelRequest:
        from .models import ModelRequest

        return ModelRequest.from_request(self, request)

    def causal(self, **request) -> CausalRequest:
        from .causal import CausalRequest

        return CausalRequest.from_request(self, request)


def _refuse_incidental_regeneration(release_root: Path) -> None:
    """由测试运行器控制时，拒绝原地生产运行路径。

    `Study.regenerate` 通过生成产物的符号链接写入，因此在维护者工作树中会写入
    `~/ml4t/artifacts/case_studies/<cs>/run_log/registry.db`，即已发布注册表。
    这对生产运行正确，对测试却是灾难：2026-08-16，`fx_pairs` 13–16 的一次测试运行
    向已发布注册表写入 269 行 `backtest_runs`、13 个 `official_populations` 和一个候选集；
    其中一个总体在不可变名称下以**不完整**状态冻结，阻止了使用该名称重新运行。

    `population.py` 中的 `_refuse_preview_activation` 防护相反情况，即预览运行进入规范存储。
    此处这个方向此前缺少对应防护。`require_writable` 不能承担此职责，因为生产 study 按设计可写。

    判断依据是**解析后的**根目录，而不是它如何传入。首版只检查调用方是否传入根目录，
    因而在唯一重要的路径上完全失效：`open_study` 在调用 `Study.regenerate` 前已解析默认值，
    参数到达此处时绝不会是 None，检查便每次都直接返回。合法执行重新生成的测试，都会在
    `tmp_path` 下填充自身的发布目录树，因此不会指向本仓库。在测试运行器控制下解析到检出
    目录本身的调用，才是破坏性的调用，无论它通过哪个入口进入。
    """
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if release_root != default_release_root():
        return
    raise PermissionError(
        "canonical in-place regeneration is refused under a test runner: it writes the "
        "published registry through the generated-artifact symlinks. Seed a release tree and "
        "pass release_root, or open a workspace with open_study(workspace=...)."
    )


def _resolve_preview_workspace(workspace: str | Path) -> Path:
    """将相对路径指定的预览工作区放到检出目录之外。

    预览会在传入的位置下写入注册表、`config` 符号链接和 `.preview/` 目录树。
    notebook 从仓库根目录运行，因此若将单独名称相对于调用方 cwd 解析，就会把这些内容
    全放进仓库根目录：2026-09-06，五个绝对符号链接和一个 268K 注册表就这样进入了分支。
    绝对路径由调用方自行选择，按原样使用；相对路径则相对于仓库之外的根目录解析，
    从而不必靠某条 `.gitignore` 规则来守住这一边界。
    """
    path = Path(workspace).expanduser()
    if path.is_absolute():
        return path.resolve()
    declared = os.environ.get("ML4T_PREVIEW_ROOT")
    base = (
        Path(declared).expanduser() if declared else Path.home() / "ml4t" / "artifacts" / "preview"
    )
    return (base / path).resolve()


def read_only_study(
    case_study: str,
    *,
    workspace: str | Path | None = None,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    release_root: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    """报告型 notebook 在自身执行层级应读取的只读 study。

    不登记任何内容的 notebook 不得通过 :func:`open_study`，因为其中每条路径最终都会
    调用 :meth:`Study.activate`，在进程余下运行中重写 ``ML4T_OUTPUT_DIR``。
    :meth:`Study.at` 不会这样做，但它接收根目录；在本函数出现前，notebook 无法指定
    *缩减*运行的根目录：`storage_root` 不允许在只读 study 上取得预览路径，因此只能
    将 `.preview` 写入 notebook，使它依赖本不该知晓的目录布局。

    这使分析 notebook 无法进入冒烟流程。`smoke-chain.sh` 会跳过没有 ``WORKSPACE``
    参数的 notebook，因为输出无法重定向时，就会写入规范产物存储；2026-09-07，它
    就这样覆盖了 fx_pairs 的 `model_based.parquet`。报告型 notebook 没有内容需要
    重定向，却仍需该参数，以说明自己读取的是哪个注册表。

    预览位置与 :meth:`Study.activate` 一致：在输出根目录之后、案例名称之前追加
    ``.preview``。`test_read_only_study_agrees_with_activation` 负责保持二者一致。
    """
    tier = ExecutionTier(execution_tier)
    if workspace is None:
        root = _resolve_release_root(release_root) / "case_studies" / case_study
    else:
        root = _resolve_preview_workspace(workspace)
        if tier is ExecutionTier.PREVIEW:
            root = root / ".preview"
        root = root / case_study
    study = Study.at(root, case_study=case_study, entry_point=entry_point)
    # 激活只读 study 并非 `Study.at` 要避免的操作。只读分支不会写入输出根目录，也不会移动任何内容：
    # 它会将 `ML4T_OUTPUT_DIR` 指向此 study 当前使用的根目录，并清除以该根目录为键的缓存。
    #
    # 若不执行此操作，Notebook 会同时持有两种路径答案。`study` 读取上方解析的根目录；而所有接收案例研究*名称*而非 study 的辅助函数——
    # 如 `load_all_metrics`、`load_predictions` 以及任何调用 `get_case_study_dir` 的函数——都会通过 `ML4T_OUTPUT_DIR` 解析路径，
    # 并读取 canonical 注册表。2026-09-09 的测量结果：nasdaq100_microstructure 的 `13_model_analysis` 从包含 126 个已评分预测集的
    # 冒烟工作区读取后，调用 `load_all_metrics` 查询这些成员，却得到 canonical 注册表中的零行。它因此报错，这是较好的情况；
    # 若两边都非空，同样的分离会让一个注册表的目录与另一个注册表的指标悄悄进行比较。
    study.activate()
    return study


def open_study(
    case_study: str,
    *,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    workspace: str | Path | None = None,
    release_root: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    """打开 notebook 在自身执行层级应使用的 study。

    未指定工作区的规范执行会原地重新生成案例自身产物，这是生产路径。
    *指定了*工作区的规范执行则以完整规模执行同一计算，写入隔离注册表；这种演练可以
    与已发布结果比较，却无法损坏它。预览读取相同输入，只写入 ``workspace``，
    并且必须声明使其开销降低的缩减设置。
    """
    tier = ExecutionTier(execution_tier)
    release_root = _resolve_release_root(release_root)
    # 在此处以及下方构造器中都解析该值，因为隔离 preview 分支会直接构造 `Study`，而不会调用这些构造器之一。
    entry_point = _resolve_entry_point(entry_point)
    if tier is ExecutionTier.CANONICAL:
        if workspace is None:
            return Study.regenerate(case_study, release_root=release_root, entry_point=entry_point)
        return Study.open(
            case_study,
            workspace=workspace,
            release_root=release_root,
            entry_point=entry_point,
        )

    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = _resolve_preview_workspace(workspace)
    case_dir = release_root / "case_studies" / case_study
    generated = tuple(case_dir / name for name in ("features", "labels", "run_log"))
    linked = all(path.is_symlink() for path in generated)
    # 记录实际采用的分支。两条分支从不同位置读取输入；采用哪一条由检出形式决定，而非调用方请求决定：维护者工作树会将生成目录
    # 符号链接到共享制品并就地读取；CI 检出包含真实目录，并使用工作区。两者都没有错。但运行必须说明采用了哪条分支，
    # 否则同一 Notebook 在两种环境下报告的输入不同，日志却没有任何信息可区分它们。
    print(
        f"open_study({case_study}): generated directories under {case_dir} are "
        + (
            "symlinks - reading inputs in place, writes redirected to the workspace"
            if linked
            else "real directories - the workspace is the study root"
        )
    )
    if not linked:
        return Study.open(
            case_study,
            workspace=workspace,
            release_root=release_root,
            entry_point=entry_point,
            execution_tier=tier,
        )

    # 维护者工作树会将生成目录链接到共享数据，而 `create_experiment` 无法复制这些目录。应就地读取这些输入，并将所有写入重定向。
    workspace.mkdir(parents=True, exist_ok=True)
    shared_config = workspace / "config"
    if not shared_config.exists():
        shared_config.symlink_to(release_root / "case_studies" / "config", target_is_directory=True)
    study = Study(
        case_study=case_study,
        root=case_dir,
        release_root=release_root,
        output_root=workspace,
        read_only=False,
        entry_point=entry_point,
        manifest={
            "schema_version": 1,
            "case_study": case_study,
            "baseline_source_commit": _source_commit(release_root),
            "preview_only": True,
        },
        execution_tier=tier,
    )
    study.activate()
    return study

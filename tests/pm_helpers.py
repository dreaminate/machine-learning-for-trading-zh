"""基于 Papermill 的笔记本执行辅助工具。

提供：
- run_notebook()：通过 Papermill 注入参数并执行 .py 笔记本。
- get_overrides()：读取 tests/overrides.yaml 中每本笔记本对应的 overrides。
- collect_chapter_notebooks()：发现章节目录中的笔记本。
- get_tier() / current_test_tier()：路由测试运行层级（每次提交 / 每周 / 按需）。
- get_record_mode()：设置 VCR 磁带模式（由第 5 步读取）。
- unusable_parameters()：找出 overrides 声明但笔记本无法接收的参数名
  （由 tests/test_pm_helpers.py 检查）。

注意：笔记本直接放在章节目录中
（例如 05_synthetic_data/01_timegan.py），不放在 code/ 子目录中。

overrides.yaml 配置结构（按笔记本配置，所有字段均可选）：
    timeout: int (seconds, default 300)
    parameters: dict (papermill -p overrides). Papermill 会在笔记本自身带有 ``# %% tags=["parameters"]`` 标签的单元之后插入注入单元，
        因此每个参数名都必须在该位置之后被笔记本读取，且读取前没有被覆盖。
        不检查笔记本在哪一处为该名称赋值：注入点之前的赋值会被注入值覆盖。
        如果名称从未被读取，它就是未使用变量；如果先被覆盖，注入值也会失效。
        任一情况都会导致测试按生产规模运行，尽管此文件声明了精简。
        ``unusable_parameters`` 负责检测，tests/test_pm_helpers.py 会对检测结果使构建失败，不设 allowlist。
    research_preview: bool — 默认 true。此项只选择 TIER；无论是否启用预览，都会注入隔离 workspace，并且有意不提供使用原地生产路径的方式。
        harness 会在全新的 workspace 中，以 preview 层级运行同时声明 EXECUTION_TIER 和 WORKSPACE 的笔记本，
        因为这两个声明合起来表示“该笔记本能够在精简规模下独立运行”。对于会写入数据的笔记本，这一判断准确：模型笔记本以较小规模拟合并将结果注册到分配给它的 workspace，
        因此无须预先写入其他内容。对于只读取数据的笔记本，这一判断不成立：只有其生产者也向同一个 workspace 写入数据时，笔记本才可独立运行；
        而逐笔记本测试套件会单独运行每本笔记本，因此它会筛选没人写入的 preview 行，并在第一个单元格停止。对于读取型笔记本，将此项设为 false，
        它便会在隔离 workspace 中以声明的层级运行，并读取 fixture 播种的规范行——这是 `open_study` 文档串中命名的第三种组合，
        即 "the same computation at full scale writing to an isolated registry ... without being able to damage" 已发布的 registry。这样可以获得真实覆盖，而不是跳过。
        不要改为播种 preview 层级的行：这会伪造一个从未拟合过的层级下的预测。
    skip: bool — 在 uv 原生运行中强制跳过（Docker 测试忽略此项）
    skip_reason: str
    requires_import: str | list[str]
    requires_env: str | list[str] — 笔记本运行所需的环境变量（API 密钥、SEC 身份信息）。任一变量未设置或为空时跳过，全部存在时执行。
        缺少运行能力时，优先使用此项而不是 `skip: true`：`skip` 会无条件跳过，因此即使工作流提供了凭据，标记为 skip 的笔记本仍不会执行。
    gpu: bool
    long_running: bool
    docker_env: str — 仅供说明（例如 "benchmark"）
    kernel_python: str — 执行笔记本时使用的解释器，适用于依赖项安装在运行 pytest 的虚拟环境之外的情况
        （py312 镜像将 tfcausalimpact 安装在 /opt/bsts，并使用 NumPy 1.x）。
    kernel_launcher: str — 相对于仓库根目录的解释器启动脚本。
    tier: "per_commit" | "weekly" | "on_demand" — 默认 "per_commit"
        per_commit 会在每个 PR/推送上触发 Tests 工作流。
        weekly 会运行定时的 weekly-external 工作流（第 2 步）。
        on_demand 仅在手动 dispatch 时运行（GPU 专用笔记本）。
    reruns: int — 不稳定测试的重试次数（第 2 步引入 pytest-rerunfailures 后使用）。默认值为 0。
    record_mode: "replay" | "rewrite" — VCR 磁带模式（由第 5 步读取）。默认值为 "replay"。
"""

import ast
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import yaml

REPO_ROOT = Path(__file__).parent.parent
OVERRIDES_PATH = REPO_ROOT / "tests" / "overrides.yaml"

# 列出每个条目允许携带的所有键，并在旁边标出读取方。该文件是普通 YAML，因此未被读取的键会被静默接受：曾有 `env:`，
# 但没有任何效果，因为 `test_chapter_notebook` 调用 `run_notebook` 时没有传入 `extra_env`。精简参数若没有传到实际运行路径，
# 表面上不会表现为精简失效，而只会让笔记本运行变慢——`12_gradient_boosting/08_shap_analysis` 声明了 `MAX_SYMBOLS: 10`，
# 并设置单元格超时 300 s，却仍在完整股票池上训练，最终被误认为是笔记本本身运行缓慢。
#
# 在此添加键即声明其读取方。`tests/test_overrides_schema.py` 会检查文件中是否出现未列出的键，也会单独检查参数名是否能传到 papermill，
# 因此即使这份清单尚未更新，也能发现新键未生效的问题。
KNOWN_OVERRIDE_KEYS = frozenset(
    {
        "docker_env",  # pm_helpers.check_kernel_routing
        "gpu",  # pm_helpers.gpu_skip_reason
        "invocations",  # pm_helpers.invocations_for
        "kernel_launcher",  # pm_helpers.check_kernel_routing
        "kernel_python",  # pm_helpers.check_kernel_routing
        "long_running",  # tests/conftest.py, marker application
        "parameters",  # pm_helpers.sole_invocation -> papermill
        "record_mode",  # pm_helpers.get_record_mode
        "requires_env",  # pm_helpers.missing_required_env
        "requires_import",  # tests/test_chapter_notebooks.py
        "requires_stage",  # tests/test_case_studies.py
        "research_preview",  # pm_helpers.injected_parameters
        "reruns",  # pm_helpers.get_reruns
        "skip",  # tests/test_chapter_notebooks.py
        "skip_blocker",  # tests/skip_blockers.py
        "skip_reason",  # tests/test_chapter_notebooks.py
        "tier",  # pm_helpers.get_tier
        "timeout",  # tests/test_chapter_notebooks.py -> run_notebook
        # 笔记本按规范层级运行前所需的可用 VRAM，单位为整 GB。由仓库外的启动器读取（agents/scripts/nb-run.sh 中的
        # `needs_vram`），因此本文件中的测试不会消费它：测量值属于笔记本，故键与笔记本配置并列；若调度门槛只写在 runner 中，
        # 就只能根据模型名称猜测需求。CI 不会读取此项，因为 CI 没有 GPU。
        "vram_gb",  # agents/scripts/nb-run.sh needs_vram
    }
)

STAGE_RE = re.compile(r"^(\d{2})([a-z]?)_")


def stage_sort_key(path: Path) -> tuple[str, int, str]:
    """同一阶段编号内，带字母的生产者笔记本排在未带字母的汇总笔记本之前。"""
    match = STAGE_RE.match(path.name)
    if match is None:
        return (path.name, 1, path.name)
    number, letter = match.group(1), match.group(2)
    return (number, 1 if not letter else 0, path.name)


# papermill kernel 的线程池上限。
#
# scikit-learn、NumPy 的 BLAS、numexpr 及其依赖默认都会为每个核心启用一个线程。因此，本机的每个 notebook kernel 进程会为每个线程池启动约 24 个线程；
# 多个套件同时运行时，线程池数量会让机器超额调度约一个数量级。OpenMP 线程池等待时采用自旋而不是阻塞，因此开销会计入当时正在运行的单元格墙钟时间，
# 表现为该单元格超时。对 11_ml_pipeline/02_regularization_paths 的测量显示：一个 fold 的 10 次 LASSO 拟合 alpha 网格，未设上限时耗时 761 s，
# 设置上限后为 0.90 s，且迭代次数相同，说明优化器执行的计算量一致。端到端来看，该笔记本从触发 300 s 的单元格超时，变为 41 s 内通过。
#
# CI runner 核心数较少，设置上限不会损失性能。确实需要更多线程的笔记本应通过库自身设置，而不是修改环境（LightGBM 的 num_threads 和
# torch.set_num_threads 都会覆盖此处）；调用方也可以通过 extra_env 提高上限，该变量会在应用本表之后设置。
KERNEL_THREAD_CAP = os.environ.get("ML4T_TEST_THREADS", "1")
KERNEL_THREAD_CAPS = {
    "OMP_NUM_THREADS": KERNEL_THREAD_CAP,
    "OPENBLAS_NUM_THREADS": KERNEL_THREAD_CAP,
    "MKL_NUM_THREADS": KERNEL_THREAD_CAP,
    "NUMEXPR_NUM_THREADS": KERNEL_THREAD_CAP,
}

# 缓存已加载的 overrides
_overrides_cache: dict | None = None

# ---------------------------------------------------------------------------
# 测试层级——控制笔记本何时在 CI 中运行。
# per_commit（默认）：每个 PR/推送都会触发 Tests 工作流。
# weekly：仅由定时的 weekly-external 工作流运行（周一 06:00 UTC）。
# on_demand：仅在手动 workflow_dispatch 时运行（例如仅 GPU 的 Tier 3）。
# ---------------------------------------------------------------------------
TIER_PER_COMMIT = "per_commit"
TIER_WEEKLY = "weekly"
TIER_ON_DEMAND = "on_demand"
VALID_TIERS = frozenset({TIER_PER_COMMIT, TIER_WEEKLY, TIER_ON_DEMAND})

# VCR 磁带模式（第 5 步：pytest-recording）。
RECORD_REPLAY = "replay"
RECORD_REWRITE = "rewrite"
VALID_RECORD_MODES = frozenset({RECORD_REPLAY, RECORD_REWRITE})


def get_tier(overrides: dict) -> str:
    """返回 overrides 声明的测试层级（默认：per_commit）。"""
    tier = overrides.get("tier") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(
            f"Invalid tier {tier!r} in overrides — must be one of {sorted(VALID_TIERS)}"
        )
    return tier


def current_test_tier() -> str:
    """返回当前 pytest 运行所针对的层级。

    从环境变量 ML4T_TEST_TIER 读取；若未设置则默认为 per_commit，使未配置该变量的现有工作流保持当前行为
    （只有未声明 tier 键的笔记本，即 tier=per_commit，才会执行）。
    """
    tier = os.environ.get("ML4T_TEST_TIER") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid ML4T_TEST_TIER={tier!r} — must be one of {sorted(VALID_TIERS)}")
    return tier


def missing_required_env(overrides: dict) -> list[str]:
    """返回未设置或值为空的 ``requires_env`` 环境变量。

    空列表表示笔记本所需的凭据全部就绪，必须执行。这样可确保凭据门控笔记本在两种情况下都正确运行：没有密钥的 per_commit 任务不会失败，
    而凭据齐全的 weekly 任务也不会继续被静默跳过。
    """
    declared = overrides.get("requires_env")
    if not declared:
        return []
    names = [declared] if isinstance(declared, str) else list(declared)
    return [name for name in names if not (os.environ.get(name) or "").strip()]


GPU_CAPABILITIES = ("torch", "lightgbm_cuda")


# 区分 LightGBM 构建时未启用 CUDA，与已启用 CUDA 但暂时无法使用 GPU。只有前一种情况由安装方式决定，也只有它可以作为跳过理由：
# 3090 正忙时应等待或明确失败，不能因此将笔记本报告为缺少本机已有的硬件。
_NO_CUDA_BUILD = "was not enabled in this build"


@functools.lru_cache(maxsize=1)
def _cuda_lightgbm_probe() -> str | None:
    """如果此处可执行 CUDA LightGBM 拟合则返回 None，否则返回失败原因。

    通过拟合一棵树桩进行检测，而不是读取版本号或构建标志，因为 LightGBM 没有暴露构建配置属性，且失败时会产生运行时异常
    `LightGBMError`，由 `fit()` 抛出。在 20 行数据上约耗时 9 ms，并会缓存结果，因此同一会话无论有多少本笔记本声明此能力，都只需检测一次。

    C 库会将 `[LightGBM] [Fatal]` 信息直接写入文件描述符 2，Python 层重定向无法截获，因此探测期间将该文件描述符指向空设备。
    按编号使用文件描述符 2，而不是 `sys.stderr.fileno()`：pytest 使用 `--capture=sys` 时该属性会抛出 `UnsupportedOperation`；
    默认 fd 捕获模式下，它指向捕获文件而非 C 库写入的流。此处的失败信息就是探测结果，不应另行视为错误。
    """
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        return "lightgbm is not installed"
    try:
        saved = os.dup(2)
    except OSError:  # 没有可借用的文件描述符 2，不值得仅因此让检查失败
        saved = None
    try:
        with open(os.devnull, "w") as devnull:
            if saved is not None:
                os.dup2(devnull.fileno(), 2)
            try:
                lgb.train(
                    {
                        "objective": "binary",
                        "device_type": "cuda",
                        "verbose": -1,
                        "num_leaves": 2,
                        "min_data_in_leaf": 1,
                    },
                    lgb.Dataset(np.zeros((20, 2)), label=np.arange(20) % 2),
                    num_boost_round=1,
                )
            except Exception as exc:  # noqa: BLE001 - 异常消息就是判断依据
                if _NO_CUDA_BUILD in str(exc):
                    return "the installed LightGBM has no CUDA build"
                return f"the CUDA LightGBM probe failed for another reason: {exc}"
    finally:
        if saved is not None:
            os.dup2(saved, 2)
            os.close(saved)
    return None


def gpu_skip_reason(overrides: dict) -> str | None:
    """Why this notebook cannot run on this machine, or None if it can.

    `gpu:` names the capability the notebook needs, not the fact that it wants a card.
    The two in use are different things and are checked differently:

    - ``torch`` - a CUDA device torch can see, which is what a `.to("cuda")` model needs.
    - ``lightgbm_cuda`` - a LightGBM built with ``-DUSE_CUDA=1``, which is what
      ``device_type="cuda"`` needs. The PyPI wheel this repo's lockfile resolves is not
      one, so on a machine with an NVIDIA card and this repo's own environment, torch
      reports CUDA and LightGBM still raises "CUDA Tree Learner was not enabled in this
      build" from `fit()`. Checking torch for a LightGBM notebook let those four Ch19
      notebooks run and fail rather than skip.

    ``gpu: true`` is read as ``torch``, which is what it has always meant. A notebook needing
    both writes a list - ``19_risk_management/07_drift_detection`` fits a LightGBM at
    ``device_type="cuda"`` and separately reads ``torch.cuda.get_device_name`` - and it runs
    only where every capability it names is present.
    """
    declared = overrides.get("gpu")
    if not declared:
        return None
    if declared is True:
        names = ["torch"]
    elif isinstance(declared, str):
        names = [declared]
    else:
        names = [str(name) for name in declared]
    unknown = [name for name in names if name not in GPU_CAPABILITIES]
    if unknown:
        raise ValueError(
            f"Invalid gpu={declared!r} - {', '.join(unknown)} is not one of "
            f"{', '.join(GPU_CAPABILITIES)} (or true, which means torch)"
        )
    for name in names:
        if name == "torch":
            try:
                import torch
            except ImportError:
                return "declares gpu: torch, and torch is not installed"
            if not torch.cuda.is_available():
                return "declares gpu: torch, and torch reports no CUDA device"
        else:
            failure = _cuda_lightgbm_probe()
            if failure is not None:
                return f"declares gpu: lightgbm_cuda, and {failure}"
    return None


def get_reruns(overrides: dict) -> int:
    """返回每本笔记本的不稳定重试次数（默认值为 0）。

    该值由第 2 步消费（引入 pytest-rerunfailures 依赖后，收集钩子会在 N > 0 时添加
    @pytest.mark.flaky(reruns=N)）。该步骤完成前，虽然会解析此值，但不会执行重试。
    """
    val = overrides.get("reruns", 0)
    if not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid reruns={val!r} — must be non-negative int")
    return val


def get_record_mode(overrides: dict) -> str:
    """返回笔记本的 VCR 磁带模式（默认值：replay）。"""
    mode = overrides.get("record_mode") or RECORD_REPLAY
    if mode not in VALID_RECORD_MODES:
        raise ValueError(
            f"Invalid record_mode {mode!r} — must be one of {sorted(VALID_RECORD_MODES)}"
        )
    return mode


# ---------------------------------------------------------------------------
# Papermill 参数校验。
#
# Papermill 会把 `parameters` 区块注入到笔记本自身带有 `parameters` 标签的单元之后。因此，注入值只有在后续代码读取该名称且之前未覆盖它时，
# 才会传到实际使用处。运行时不会强制这两个条件：papermill 接受任意名称，而没有命中这两项条件的 override 会让笔记本继续使用生产默认值，
# 尽管 overrides.yaml 声明了精简。`unusable_parameters` 负责检测；test_pm_helpers.py 会扫描整个文件，不设 allowlist。
# ---------------------------------------------------------------------------

PARAMETERS_CELL_MARKER = 'tags=["parameters"]'
INJECTED_CELL_MARKER = 'tags=["injected-parameters"]'


def _percent_cell_bounds(source: str) -> list[tuple[str, int, int]]:
    """将 Jupytext 百分号格式源码按单元切分，返回 (header, first_line, last_line)。

    行号从 1 开始，且包含首尾，和 `ast` 的行号规则一致。
    """
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("# %%")]
    bounds = []
    for pos, start in enumerate(starts):
        end = starts[pos + 1] - 1 if pos + 1 < len(starts) else len(lines) - 1
        bounds.append((lines[start], start + 1, end + 1))
    return bounds


def _module_level_events(node: ast.AST, events: list[tuple[str, str, int]]) -> None:
    """按源代码顺序记录模块级代码中的 ("read"|"bind", name, line) 事件。

    会进入 `if`、`for`、`try` 和 `with` 的代码块：其中的重新赋值执行后仍会覆盖注入值；是否在覆盖前读取该值，则由事件顺序判断。

    不会进入函数、lambda 和 class 的代码块。它们在被调用时才运行，此时模块其他代码已经执行完毕；因此其中提到的名称不能算作读取，
    也不能保护先前注入值免受后续模块级重新赋值。定义中会在原位置求值的部分（装饰器、默认参数、基类）仍会收集。
    """
    if isinstance(node, ast.Lambda):
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                _module_level_events(default, events)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        evaluated: list[ast.AST] = list(node.decorator_list)
        evaluated += [d for d in node.args.defaults if d is not None]
        evaluated += [d for d in node.args.kw_defaults if d is not None]
        for sub in evaluated:
            _module_level_events(sub, evaluated_events := [])
            events.extend(evaluated_events)
        events.append(("bind", node.name, node.lineno))
        return
    if isinstance(node, ast.ClassDef):
        # 类体会在源码所在位置执行，而不是等到某处调用类时才执行，因此其中读取的名称属于模块级读取。类体中赋予的值则是类属性，
        # 这些绑定不会传递到模块作用域；但它们会在类体余下部分遮蔽模块名称，因此后续读取会解析为该属性，而不是参数。
        for sub in [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)]:
            _module_level_events(sub, events)
        body: list[tuple[str, str, int]] = []
        for statement in node.body:
            _module_level_events(statement, body)
        shadowed: set[str] = set()
        for kind, bound, line in body:
            if kind == "read" and bound not in shadowed:
                events.append((kind, bound, line))
            elif kind == "bind":
                shadowed.add(bound)
        events.append(("bind", node.name, node.lineno))
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        # 推导式有自己的作用域：其中的循环目标不会绑定到模块作用域；在推导式内部，它们会遮蔽模块名称，而不是读取模块变量。
        targets: set[str] = set()
        for gen in node.generators:
            for sub in ast.walk(gen.target):
                if isinstance(sub, ast.Name):
                    targets.add(sub.id)
        for gen in node.generators:
            _module_level_events(gen.iter, events)
        inner: list[tuple[str, str, int]] = []
        for gen in node.generators:
            for condition in gen.ifs:
                _module_level_events(condition, inner)
        for part in ("elt", "key", "value"):
            if (sub := getattr(node, part, None)) is not None:
                _module_level_events(sub, inner)
        events.extend(event for event in inner if event[1] not in targets)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        # 单元格之后的 `from x import MAX_SYMBOLS` 会像赋值语句一样覆盖已注入的值。
        for alias in node.names:
            events.append(("bind", (alias.asname or alias.name).split(".")[0], node.lineno))
        return
    if isinstance(node, ast.Name):
        kind = "read" if isinstance(node.ctx, ast.Load) else "bind"
        events.append((kind, node.id, node.lineno))
        return
    if isinstance(node, ast.Call):
        # 函数调用发生前会先计算被调用对象和参数，因此调用事件应排在它们之后。调用是函数体实际执行的位置，也是延迟读取唯一可能发生的时机；
        # 将调用与读取和绑定按顺序记录，才能比较三者的先后关系。
        for sub in ast.iter_child_nodes(node):
            _module_level_events(sub, events)
        if isinstance(node.func, ast.Name):
            events.append(("call", node.func.id, node.lineno))
        return
    if isinstance(node, ast.AugAssign):
        # `X += 1` 会先读取 X，再写入新值。
        _module_level_events(node.value, events)
        if isinstance(node.target, ast.Name):
            events.append(("read", node.target.id, node.target.lineno))
        _module_level_events(node.target, events)
        return
    if isinstance(node, ast.AnnAssign) and node.value is None:
        # `X: int` 只添加类型注解而不赋值，因此不会绑定新值，注入的值会保留。这里只会计算注解本身。
        _module_level_events(node.annotation, events)
        return
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        # 右侧表达式先于目标求值，顺序会影响判断：`X = X + 1` 会读取 X，`X = 1` 则会丢弃它。对于 `Assign` 和 `NamedExpr`，
        # 子节点顺序都把目标放在前面，因此这两种节点都不能交由下方通用遍历处理。
        _module_level_events(node.value, events)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            _module_level_events(target, events)
        return
    for child in ast.iter_child_nodes(node):
        _module_level_events(child, events)


#: 在某次运行中，其内容可能不会执行的语句字段。位于这些字段内的绑定只会影响同一分支中的代码；位于它们之外的绑定则会在每条路径上运行。
_CONDITIONAL_BODIES = {
    ast.If: ("body", "orelse"),
    ast.For: ("body", "orelse"),
    ast.AsyncFor: ("body", "orelse"),
    ast.While: ("body", "orelse"),
    # `body` 也属于条件执行字段：其中的语句可能永远不会执行，因此该处的绑定无法传递到因上方语句抛出异常而运行的处理器。
    ast.Try: ("body", "handlers", "orelse"),
    ast.ExceptHandler: ("body",),
}


def _branch_paths(tree: ast.Module) -> dict[int, tuple]:
    """返回每个 line 对应的外层条件分支链。

    路径为空表示该行会在模块执行的每条路径上运行。若一条路径是另一条的前缀，则前者分支包围后者；这表示绑定能够影响同一分支或内层分支中的读取。
    """
    paths: dict[int, tuple] = {}

    def walk(node: ast.AST, path: tuple) -> None:
        for field, value in ast.iter_fields(node):
            branching = field in _CONDITIONAL_BODIES.get(type(node), ())
            for item in value if isinstance(value, list) else [value]:
                if not isinstance(item, ast.AST):
                    continue
                inner = path + ((id(node), field),) if branching else path
                line = getattr(item, "lineno", None)
                if line is not None and len(inner) >= len(paths.get(line, ())):
                    paths[line] = inner
                walk(item, inner)

    walk(tree, ())
    return paths


def _top_level_bindings(tree: ast.Module) -> list[tuple[str, int]]:
    """返回模块级无条件语句创建的 (name, line) 绑定项。

    排除嵌套语句，因此返回的是笔记本每次运行都会执行的绑定。位于 `if`、`for` 或 `try` 内的绑定可能执行，也可能不执行；判断这些情况需要分支分析，
    这超出了配置检查器的职责范围，因此不在此处处理。
    """
    bound = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.append((node.name, node.lineno))
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.append(((alias.asname or alias.name).split(".")[0], node.lineno))
            continue
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    bound.append((sub.id, sub.lineno))
    return bound


_NESTED_SCOPE = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ClassDef,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _own_scope_nodes(body: list[ast.AST]) -> list[ast.AST]:
    """收集一个作用域中的节点，并在每个嵌套作用域处停止遍历。

    嵌套作用域中的语句属于另一个作用域的局部变量；若继续深入，就会让内层函数中的赋值掩盖父作用域中的读取。
    调用方会在之后通过 `ast.walk` 单独遍历每个嵌套作用域。
    """
    found: list[ast.AST] = []
    stack = list(body)
    while stack:
        node = stack.pop()
        found.append(node)
        if not isinstance(node, _NESTED_SCOPE):
            stack.extend(ast.iter_child_nodes(node))
    return found


def _comprehension_free_reads(node: ast.AST) -> set[str]:
    """返回推导式从外层作用域读取的名称。

    推导式自身的循环目标属于局部变量，因此从结果中排除；其余求值内容都在外层作用域中解析。
    """
    targets = {
        sub.id
        for gen in node.generators
        for sub in ast.walk(gen.target)
        if isinstance(sub, ast.Name)
    }
    parts: list[ast.AST] = [gen.iter for gen in node.generators]
    parts += [condition for gen in node.generators for condition in gen.ifs]
    for attr in ("elt", "key", "value"):
        if (sub := getattr(node, attr, None)) is not None:
            parts.append(sub)
    reads = set()
    for part in parts:
        for sub in ast.walk(part):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                reads.add(sub.id)
    return reads - targets


def _class_body_free_reads(node: ast.ClassDef) -> set[str]:
    """返回类体从外围作用域读取的名称。

    类体中的赋值会创建类属性，并在类体剩余部分遮蔽外层名称，因此从结果中排除。此处不遍历方法：它们属于函数，`_deferred_global_reads`
    会单独处理语法树中的每个函数。
    """
    seen: set[str] = set()
    bound: set[str] = set()
    for sub in _own_scope_nodes(node.body):
        if isinstance(sub, ast.Name):
            (seen if isinstance(sub.ctx, ast.Load) else bound).add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in sub.names}
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(sub.name)
        elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            seen |= _comprehension_free_reads(sub)
    for outer in [*node.bases, *node.decorator_list]:
        seen |= {
            sub.id
            for sub in ast.walk(outer)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
    return seen - bound


def _scope_reads_and_calls(node: ast.AST) -> tuple[set[str], set[str]]:
    """返回（此函数读取的自由名称，它调用的名称）。

    位于模块级的类体不属于调用方分析范围：Python 会在类定义处执行它，因此类体读取的名称属于模块级读取，并由 `_module_level_events` 记录。
    如果类体位于函数内部，则要在函数被调用时才执行；这类读取在此处收集。

    根据 Python 作用域规则，函数体中同时被绑定的名称始终是局部名称，因此读取它并不能说明读取了模块级变量。此类名称会被排除；
    `global` 声明则会将其重新纳入。
    """
    args = node.args
    local = {
        a.arg
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]
        + [x for x in (args.vararg, args.kwarg) if x is not None]
    }
    declared_global: set[str] = set()
    seen: set[str] = set()
    called: set[str] = set()
    for sub in _own_scope_nodes(node.body if isinstance(node.body, list) else [node.body]):
        if isinstance(sub, ast.Global):
            declared_global |= set(sub.names)
        elif isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                called.add(sub.func.id)
        elif isinstance(sub, ast.Name):
            (seen if isinstance(sub.ctx, ast.Load) else local).add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            local |= {(a.asname or a.name).split(".")[0] for a in sub.names}
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(sub.name)
            if isinstance(sub, ast.ClassDef):
                # 该函数被调用时才会运行，因此它从外部读取的名称也属于延迟读取。`_own_scope_nodes` 会在类处停止遍历，故需在此直接收集。
                seen |= _class_body_free_reads(sub)
        elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # 推导式有自己的作用域，但其中的自由变量会沿此作用域向外解析。`_own_scope_nodes` 会在此停止遍历，故需在此直接收集。
            seen |= _comprehension_free_reads(sub)
    return (seen - local) | (seen & declared_global), called


def _deferred_readers(tree: ast.Module) -> tuple[dict[str, set[str]], set[str]]:
    """返回（name 到读取它的模块级函数的映射，以及无法明确归属的读取名称集合）。

    确认哪个函数读取某个参数后，模块级函数调用才可以作为该参数的证据，而不仅是一般性的函数调用。读取会沿调用链传递，
    因此此映射会沿本地函数调用关系传递闭包。

    第二个集合用于记录无法归属的情形：模块级代码无法直接命名 lambda 或嵌套定义的函数，因此其中读取的参数继续使用整体豁免，
    而不归到某个模块级调用名下。
    """
    top = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    direct: dict[str, set[str]] = {}
    calls: dict[str, set[str]] = {}
    opaque: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        reads, called = _scope_reads_and_calls(node)
        if top.get(getattr(node, "name", None)) is node:
            direct[node.name] = reads
            calls[node.name] = called
        else:
            opaque |= reads
    changed = True
    while changed:
        changed = False
        for caller, callees in calls.items():
            for callee in callees & direct.keys():
                if not direct[callee] <= direct[caller]:
                    direct[caller] |= direct[callee]
                    changed = True
    readers: dict[str, set[str]] = {}
    for func, names in direct.items():
        for name in names:
            readers.setdefault(name, set()).add(func)
    return readers, opaque


def _papermill_visible(py_path: Path) -> set[str] | None:
    """返回 papermill 自身能够识别的参数名；若无法查询则返回 None。

    Papermill 不会使用 `ast` 读取参数单元格，而是逐行扫描并按 `=` 拆分，因此有两种对读者而言显然是参数、且 Python 语法有效的声明会被忽略：

    - PEP 604 联合类型注解 `TOP_N_COMBOS: int | None = None`，其中的 `|` 无法解析（`Optional[int]` 和单独的 `int` 都可以）；
    - 行尾注释包含 `=`，例如 `TOP_K = 0  # 0 = smallest feasible k`，导致拆分位置错误。

    任一情况都会悄悄丢弃 override：papermill 记录 "Passed unknown parameter"，笔记本则继续使用自身默认值。因此，CI 条目虽然声明了工作负载精简，
    实际并未精简；job 仍然通过，但测量的是其他内容。2026-08-30 的测量发现，六个案例研究中的十本笔记本存在此问题。

    直接向 papermill 查询，而不是在此重述其规则，以免本模块继续强制执行 papermill 已不再采用的规则。这与使用
    `test_every_declared_parameter_
    reaches_its_notebook` 驱动此 helper、而不是复制其判定逻辑的原因相同。
    """
    ipynb = py_path.with_suffix(".ipynb")
    if not ipynb.exists():
        return None
    # 有意不通过 try/import/return-None 做保护。papermill 是显式依赖（`pyproject.toml`），所有运行此检查的 job 都会安装它。
    # 若忽略 papermill 缺失，整个语料扫描就会变成“什么都没检查但仍然通过”，而这正是此 helper 要捕获的问题：编写此代码时，`test-unit` 没安装 papermill，
    # 容错导入只会掩盖问题，而不会将其暴露出来。
    from papermill import inspect_notebook

    try:
        return set(inspect_notebook(str(ipynb)))
    except Exception:
        # 笔记本无法读取或无法配对属于另一类失败，由各自的检查负责。
        return None


def parameters_cell_names(py_path: Path) -> set[str]:
    """返回笔记本所有 `parameters` 标签单元在模块级绑定的名称。

    一本笔记本可能有多个此类单元——`15_model_analysis` 有三个——因此此函数会合并其名称。`unusable_parameters` 只读取最后一个单元，
    因为 papermill 会在最后一个单元之后注入参数，覆盖分析也只针对该范围；若调用方要查询笔记本声明了哪些名称，则需要全部单元。
    """
    source = py_path.read_text()
    tree = ast.parse(source, filename=str(py_path))
    spans = [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]
    return {
        name
        for name, line in _top_level_bindings(tree)
        if any(lo <= line <= hi for lo, hi in spans)
    }


def unusable_parameters(
    py_path: Path, names: Iterable[str], *, research_preview: bool = True
) -> dict[str, str]:
    """将无法传到笔记本中的每个已声明参数名映射到其原因。

    空字典表示所有名称均可注入。判断取决于 papermill 注入值的位置：有标签单元时注入在笔记本的 `parameters` 标签单元之后；
    没有标签单元时则注入在 import 语句之前，即整个笔记本的最前面。笔记本在注入点之前对名称的赋值会被覆盖，不影响结果。注入点之后有两种情况会造成问题：

    - 有赋值在任何读取之前覆盖了注入值，因此笔记本继续使用自身的数值；
    - 没有任何代码读取该名称，因此注入值落到笔记本不会使用的变量上。

    判断是否被覆盖要看变量是否已读取，而不是代码缩进。先读取注入值、再给同名变量赋值，是 `12_causal_dml` 笔记本应用 override 的方式：
    它们先将 `CV_FOLDS` 写入 config dict，再读回该值。由于值仍被使用，该配置有效；
    `if MAX_SYMBOLS == 0: MAX_SYMBOLS = len(universe)` 也属于相同情况，因为条件读取了该名称。检查会覆盖所有绑定，而不只检查第一个，
    因此合法的读取并恢复不会为后续覆盖开脱。

    仅当绑定在每条执行路径上都会发生，且没有函数体读取该名称时，才会计入检查。条件绑定可能不会执行，读取名称的函数也可能先于赋值函数调用；
    要证明这些情况，需要本文件不需要承担的分支和调用分析。无法确定时就不作判断——漏掉一个无效声明会留下过期条目，误判则会阻止实际精简。

    参数：
        py_path: 笔记本的 `.py` 源文件。
        names: `overrides.yaml` 为该笔记本声明的参数名。
        research_preview: 指明正在检查的两个调用方之一。
            `injected_parameters` 只在 preview tier 下将翻译后的名称合并到 PREVIEW_REDUCTIONS；在 canonical 路径下则按名称原样传递。
            因此，只声明映射、未声明具体参数名的笔记本不会收到这些参数。默认值 True 保留 smoke 路径的原有结果；
            fixture 生成器使用的路径必须显式传入该值，参见 `test_every_declared_parameter_reaches_both_callers`。

    返回值：
        {name: reason}，列出所有无法生效的参数名。
    """
    names = list(names)
    if not names:
        return {}
    if not py_path.exists():
        return dict.fromkeys(names, f"no notebook at {py_path}")

    source = py_path.read_text()
    tree = ast.parse(source, filename=str(py_path))
    cells = _percent_cell_bounds(source)
    tagged = [c for c in cells if PARAMETERS_CELL_MARKER in c[0]]
    # 已提交的 `injected-parameters` 单元是上次 papermill 运行留下的内容，会在下次运行时替换。若将其当作笔记本代码读取，
    # 就会误报笔记本覆盖了 papermill 即将注入的值。
    stale = [(lo, hi) for header, lo, hi in cells if INJECTED_CELL_MARKER in header]

    # Papermill 注入的单元紧跟带标签的单元；如果没有此类单元，则放在笔记本最前面。
    injected_at = tagged[-1][2] if tagged else 0
    where = (
        "the parameters cell"
        if tagged
        else 'the top of the notebook (it has no `# %% tags=["parameters"]` cell)'
    )

    def live(line: int) -> bool:
        return line > injected_at and not any(lo <= line <= hi for lo, hi in stale)

    # 声明 PREVIEW_REDUCTIONS 的笔记本会通过名称映射接收这些参数，而不是直接使用名称——`research_preview_parameters` 会将其合并——
    # 因此源代码中不会出现原始参数名，下面“从未读取”的检查会误将它们报告为无法到达。参数并未被丢弃，而是被重定向：值会写入 PREVIEW_REDUCTIONS，
    # 因此检查映射名称是否可达，才能判断 override 是否生效。若直接豁免原名称，即使笔记本声明了映射却从未读取，也会通过检查；这正是本 helper 要捕获的情况。
    cell_declares = (
        {name for name, line in _top_level_bindings(tree) if tagged[-1][1] <= line <= injected_at}
        if tagged
        else set()
    )
    # 是否重定向取决于调用方，而非笔记本。`injected_parameters` 会应用 `_collect_preview_reductions`，但仅限于
    # `research_preview=True`；在 canonical
    # 路径中，它会去掉名称前缀 `PREVIEW_`，并按原名称传递其他参数。无条件豁免这些名称，曾导致 `us_equities_panel` 的 06 和 07 声明了
    # MAX_FOLDS 和 MAX_SYMBOLS，却无法通过 `tests/generate_intermediates.py` 注入，因为后者会传入 `research_preview=False`；papermill 对两项都记录
    # "Passed unknown parameter"，fixture 因此没有精简。
    translated = (
        set(PREVIEW_TRANSLATED_PARAMETERS)
        if research_preview and TRANSLATION_TARGET in cell_declares
        else set()
    )

    events: list[tuple[str, str, int]] = []
    _module_level_events(tree, events)
    branch = _branch_paths(tree)
    readers, opaque = _deferred_readers(tree)

    def reaches(bind: tuple[int, int], read: tuple[int, int]) -> bool:
        """判断该绑定是否先于读取发生，且与读取位于同一条执行路径上。

        顺序以事件序列而非行号为准：`_module_level_events` 会先记录赋值语句右侧，再记录赋值目标。因此，在多行赋值语句
        `X = (\\n    X + 1\\n)` 中，即使目标位于较早的一行，读取事件也会先发生。行号仅用于查询分支路径。
        """
        (bind_seq, bind_line), (read_seq, read_line) = bind, read
        if bind_seq >= read_seq:
            return False
        here, there = branch.get(bind_line, ()), branch.get(read_line, ())
        return here == there[: len(here)]

    visible = _papermill_visible(py_path)

    problems = {}
    for name in names:
        # 翻译后的名称通过其汇入的映射进行分析，并将问题报告在该映射上，因为 override 实际上必须写入该映射。
        analysed = TRANSLATION_TARGET if name in translated else name
        via = f" (it reaches the notebook as {TRANSLATION_TARGET})" if analysed != name else ""
        if visible is not None and analysed not in visible:
            # 首先检查这一点，因为它决定值是否会被注入。下面的读取和重新绑定检查都在判断已注入的值会怎样；
            # 对于 Papermill 根本不会注入的名称，这些检查都没有意义。
            problems[name] = (
                f"papermill cannot see it in {where}, so the value is never injected and the "
                f"notebook keeps its own default; check the declaration for a `|` union "
                f"annotation or an `=` inside a trailing comment{via}"
            )
            continue
        reads = [
            (seq, line)
            for seq, (kind, bound, line) in enumerate(events)
            if kind == "read" and bound == analysed and live(line)
        ]
        binds = [
            (seq, line)
            for seq, (kind, bound, line) in enumerate(events)
            if kind == "bind" and bound == analysed and live(line)
        ]
        if analysed in opaque or analysed in readers:
            # 有函数读取该名称，通常就足以保留该条目：该函数可能在下方绑定之前被调用，而语法树无法判断两者的先后顺序。
            # 例外情况是某个绑定之前没有任何操作可先行执行——它无条件执行，且上方既没有模块级读取，也没有调用会读取此名称的函数。
            # 在这种情况下，所有相关调用都发生在绑定之后，因此无法看到注入值。lambda 或嵌套函数中的读取无法归因到调用点可用的名称，
            # 因而仍保留统一豁免。
            blocking = [(seq, line) for seq, line in binds if branch.get(line, ()) == ()]
            reaching = [
                seq
                for seq, (kind, bound, line) in enumerate(events)
                if kind == "call" and bound in readers.get(analysed, set()) and live(line)
            ]
            first = min((seq for seq, _ in blocking), default=None)
            reachable = (
                analysed in opaque
                or first is None
                or any(seq < first for seq in [*(r for r, _ in reads), *reaching])
            )
            if reachable:
                continue
            problems[name] = (
                f"the binding on line {min(line for _, line in blocking)} overwrites the "
                f"injected value before anything below {where} can call a function that "
                f"reads it{via}"
            )
        elif not reads:
            problems[name] = f"the notebook never reads it below {where}{via}"
        elif all(any(reaches(b, r) for b in binds) for r in reads):
            problems[name] = (
                f"the binding on line {min(line for _, line in binds)} overwrites the "
                f"injected value: every read below {where} is on a path that rebinds "
                f"the name first{via}"
            )
    return problems


def get_overrides(notebook_key: str) -> dict:
    """从 tests/overrides.yaml 获取指定笔记本的参数 overrides。

    参数：
        notebook_key: 相对于仓库根目录的笔记本路径，不含扩展名，例如 "05_synthetic_data/02_tailgan_tail_risk"。

    返回值：
        包含可选键 timeout、gpu、parameters 的字典。
    """
    global _overrides_cache
    if _overrides_cache is None:
        if OVERRIDES_PATH.exists():
            with open(OVERRIDES_PATH) as f:
                _overrides_cache = yaml.safe_load(f) or {}
        else:
            _overrides_cache = {}

    return _overrides_cache.get(notebook_key) or {}


def sync_notebook(py_path: Path) -> Path:
    """使用 Jupytext 将 .py 笔记本同步为临时 .ipynb 文件。

    写入临时文件，以免覆盖真实的 .ipynb 文件（其中可能包含预先执行的输出）。

    参数：
        py_path: .py 源文件路径。

    返回值：
        临时 .ipynb 文件路径（调用方负责清理）。
    """
    # 写入临时文件，绝不改动真实的 .ipynb 文件
    tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=".ipynb", prefix=f"_pm_{py_path.stem}_")
    os.close(tmp_fd)
    tmp_ipynb = Path(tmp_path_str)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupytext",
            "--to",
            "notebook",
            "--set-kernel",
            "python3",
            "--output",
            str(tmp_ipynb),
            str(py_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        tmp_ipynb.unlink(missing_ok=True)
        raise RuntimeError(f"Jupytext sync failed for {py_path}: {result.stderr}")

    if not tmp_ipynb.exists():
        raise FileNotFoundError(f"Expected temp .ipynb not found after sync: {tmp_ipynb}")

    return tmp_ipynb


class KernelRouting(NamedTuple):
    """经过验证的笔记本 kernel 路由配置；若不可用则包含原因。

    路由可用时 `problem` 为 None。调用方应将已验证的 `python` 和 `launcher` 值传给 `run_notebook`，
    这样调用处使用的 overrides 就不会与检查时读取的值不一致。
    """

    problem: str | None
    python: str | None = None
    launcher: Path | None = None


def check_kernel_routing(overrides: dict) -> KernelRouting:
    """无需访问笔记本指定的镜像，即可验证其 kernel 路由。

    如果笔记本的依赖位于 pytest 当前解释器之外，就会在 overrides.yaml 中声明 `kernel_python`（以及可选的 `kernel_launcher`）。
    两项都会直接写入 kernelspec 的 `argv`，所以镜像过期或路径拼错会导致笔记本被静默跳过，或出现难以诊断的 kernel 启动错误。
    调用方会将问题转换为测试失败；此函数返回错误而不直接抛出，使其无需真实镜像也能进行单元测试。
    """
    kernel_python = overrides.get("kernel_python")
    launcher = overrides.get("kernel_launcher")

    if not kernel_python:
        # run_notebook 仅在提供 kernel_python 时才会设置整个 kernelspec，因此单独设置 launcher 会被静默忽略。
        # 本函数正是为了补上这对配置的另一半，避免这种无法诊断的错误路由。
        if launcher:
            return KernelRouting(
                f"overrides.yaml declares kernel_launcher {launcher} with no kernel_python. "
                f"The launcher is ignored and the notebook runs on the pytest interpreter."
            )
        return KernelRouting(None)

    # 对可搜索目录调用 os.access(..., X_OK) 也会返回 true，因此像 /opt/bsts/bin 这样的路径会通过检查，
    # 随后在启动 kernel 时失败。目录本身就是 override 配置错误，因此将其指向镜像也会误导排查方向。
    if Path(kernel_python).is_dir():
        return KernelRouting(
            f"overrides.yaml routes this notebook to {kernel_python}, "
            f"which is a directory, not an executable file. Correct the kernel_python entry."
        )

    image = overrides.get("docker_env")
    rebuild = (
        f"Rebuild or repull the {image} image." if image else "Rebuild the image that provides it."
    )

    if not (Path(kernel_python).is_file() and os.access(kernel_python, os.X_OK)):
        # 检查的是哪个文件系统，决定了问题应归因于谁；否则两种情况读起来完全相同：从主机虚拟环境运行此文件时，
        # 正确的镜像也会被报告为需要重建。/.dockerenv 由运行时创建，而不是由我们的镜像创建。
        where = (
            f"inside this container. {rebuild}"
            if Path("/.dockerenv").exists()
            else "on this host. That path lives inside the "
            f"{image or 'notebook'} image, where this test is meant to execute, so nothing "
            "here says the image is stale. Run it through the docker job instead."
        )
        return KernelRouting(
            f"overrides.yaml routes this notebook to {kernel_python}, "
            f"which is not an executable file {where}"
        )

    launcher_path = REPO_ROOT / launcher if launcher else None
    if launcher_path is not None and not launcher_path.is_file():
        return KernelRouting(
            f"overrides.yaml routes this notebook through the kernel launcher {launcher}, "
            f"which does not exist at {launcher_path}. The kernel would die at startup "
            f"with an unrelated papermill error."
        )
    return KernelRouting(None, kernel_python, launcher_path)


def register_kernelspec(python_exe: str, launcher: Path | None = None) -> tuple[str, Path]:
    """写入临时 kernelspec，以指定解释器运行。

    py312 镜像将 `tfcausalimpact` 安装在隔离的 `/opt/bsts` 虚拟环境中，因为它需要 NumPy 1.x，而
    `/opt/ml4t` 中的 signature 技术栈需要 NumPy 2.x。镜像内置的 kernelspec 指向
    `/app/envs/py312/bsts_kernel.py`，该路径仅在 docker-compose 下有效；CI 会在其他位置检出仓库。
    在此生成 kernelspec 可将启动器路径固定到 REPO_ROOT，使相同代码在两种环境中都能运行。

    参数：
        python_exe：用于运行 kernel 的解释器。
        launcher：可选的 kernel 启动脚本（默认直接使用 ipykernel）。

    返回：
        (kernel_name, jupyter_path)——将 JUPYTER_PATH 设置为第二个值。
    """
    kernel_name = "ml4t-scoped"
    root = Path(tempfile.mkdtemp(prefix="_pm_kernels_"))
    spec_dir = root / "kernels" / kernel_name
    spec_dir.mkdir(parents=True)

    if launcher is not None:
        argv = [python_exe, str(launcher), "-f", "{connection_file}"]
    else:
        argv = [python_exe, "-m", "ipykernel_launcher", "-f", "{connection_file}"]

    (spec_dir / "kernel.json").write_text(
        json.dumps({"argv": argv, "display_name": kernel_name, "language": "python"})
    )
    return kernel_name, root


def _declares_tier_and_workspace(py_path: Path) -> bool:
    """检查笔记本的参数单元是否同时声明 EXECUTION_TIER 和 WORKSPACE。

    只有同时声明两者，才能通过层级和 workspace 定位笔记本。此处读取该信息，而不放在
    `research_preview_parameters` 中，是因为预览路径和使用 workspace 的规范层级路径都需要相同的判断结果。
    """
    source = py_path.read_text(encoding="utf-8")
    bounds = next(
        (
            (first_line, last_line)
            for header, first_line, last_line in _percent_cell_bounds(source)
            if PARAMETERS_CELL_MARKER in header
        ),
        None,
    )
    if bounds is None:
        return False
    first_line, last_line = bounds
    tree = ast.parse(source, filename=str(py_path))
    declared = {name for name, line in _top_level_bindings(tree) if first_line <= line <= last_line}
    return {"EXECUTION_TIER", "WORKSPACE"} <= declared


def research_preview_parameters(
    py_path: Path,
    parameters: dict | None,
    output_dir: Path | None,
) -> dict:
    """将迁移后的 Study 笔记本路由到隔离的精简运行 workspace。"""
    resolved = dict(parameters or {})
    if output_dir is None:
        return resolved
    source = py_path.read_text(encoding="utf-8")
    parameter_bounds = next(
        (
            (first_line, last_line)
            for header, first_line, last_line in _percent_cell_bounds(source)
            if PARAMETERS_CELL_MARKER in header
        ),
        None,
    )
    if parameter_bounds is None:
        return resolved
    first_line, last_line = parameter_bounds
    tree = ast.parse(source, filename=str(py_path))
    declared = {name for name, line in _top_level_bindings(tree) if first_line <= line <= last_line}
    if {"EXECUTION_TIER", "WORKSPACE"} <= declared:
        resolved["EXECUTION_TIER"] = "preview"
        resolved["WORKSPACE"] = str(output_dir.resolve())
        if "SUPERSEDES_POPULATION" in declared:
            # 预览人口会随 workspace 一起丢弃，因此不会延续任何 lineage；`run_model_population` 也会直接拒绝非 None 的 `supersedes`。
            # 笔记本现在将其默认值设为空，因此这里清除的是显式传入的值，而不是默认值——调用方若指定规范前序人口并请求预览，
            # 就是在要求两件互不相容的事，此时以运行层级为准。之所以强制执行，与强制设置层级和 workspace 的原因相同：
            # 预览路由属于本函数的职责；若由九本笔记本各自决定，就有九种机会产生不同结果。
            resolved["SUPERSEDES_POPULATION"] = ""
    if "PREVIEW_REDUCTIONS" in declared:
        resolved = _collect_preview_reductions(resolved)
    return resolved


def resolved_registry_path(
    py_path: Path,
    output_dir: Path,
    case_study: str,
    *,
    research_preview: bool,
) -> Path:
    """返回此 harness 即将启动的运行实际写入的 registry 路径。

    层级决定目录，而层级由此处确定，不由调用方决定：对于迁移后的 Study 笔记本，
    :func:`research_preview_parameters` 会绑定 ``EXECUTION_TIER="preview"``，随后
    ``Study.activate`` 将输出根目录迁移到 ``<workspace>/.preview``。如果调用方直接指定规范路径，
    它快照并查询的数据库并非本次运行实际打开的数据库，因此每个 registry 断言都会把不存在的文件解读为
    "the notebook registered nothing"；这看起来像笔记本损坏，实际却是路径错误。通过绑定层级的同一个调用解析路径，
    可再次避免两者出现偏差。
    """
    root = output_dir
    if research_preview:
        resolved = research_preview_parameters(py_path, None, output_dir)
        if resolved.get("EXECUTION_TIER") == "preview":
            root = output_dir / ".preview"
    return root / case_study / "run_log" / "registry.db"


# `_collect_preview_reductions` 会将这些 override 名称映射到 PREVIEW_REDUCTIONS 中对应的精简键。
# `unusable_parameters` 也读取同一张表，因此某个名称即使未出现在笔记本源码中，只要能通过转换传入笔记本，就不会被报告为不可达。
#
# 这些名称**仅在 preview 路径中**通过转换传入。`injected_parameters` 仅在 `research_preview=True` 时调用转换，
# 否则会原样传递这些名称；`tests/generate_intermediates.py:315` 正是传入 False 的调用方。此注释早先曾写道
# `06_linear` 和 `07_gbm` “确实能收到这些参数”，这只对 smoke 路径成立，对 fixture 路径并不成立；2026-09-06，
# 两本笔记本都未执行精简，Papermill 分别记录了 "Passed unknown parameter"，随后 `us_equities_panel/06_linear` 在 fold 0 失败，
# 因为它的 223 个交易日训练窗口短于 `model_based.regime` 声明的 756 个交易日 burn-in。因此 `unusable_parameters` 会接收路径参数。
TRANSLATION_TARGET = "PREVIEW_REDUCTIONS"

# 设备 override，以及仅用于承载该 override 的人口名称。两者都没有 `PREVIEW_` 前缀，
# 因为预览运行会将它们作为普通参数读取。
#
# 只有在 `DEVICE` 存在时才会成对移除它们。对声明为 CUDA 的人口使用 CPU 拟合，是另一种计算——设备属于训练身份的一部分——
# 因此笔记本会拒绝发布由此产生的规范人口，并由条目自行命名一个人口。人口名称依赖设备 override：移除设备后，命名理由也随之消失。
#
# 按 `DEVICE` 判断，可避免将这组规则应用于规范运行中本来就表示人口名称的条目。`fx_pairs` 第 13 至 16 项声明了
# `research_preview: false`，并需要 `fx_pairs:preflight`；此配置用于
# `tests/test_case_studies.py` 执行的运行。`us_equities_panel` 第 06 和 07 项也指定了人口名称，但没有设备信息。这些条目都没有声明 `DEVICE`，
# 目前也没有条目同时声明 `DEVICE` 和 `research_preview: false`。若以后出现此类条目，
# `test_no_entry_pairs_a_device_with_a_canonical_ci_run` 会失败，因为这组移除规则将影响 CI 执行的规范运行，而不再仅影响 fixture 生成器。
#
# 保留这组参数不会明确报错，因此有必要将其移除。带有两者的规范运行会以预览名称发布真实人口，并报告成功：
# `cme_futures/research_workflow.py` 解析 `MODEL_POPULATION_NAMES` 时使用 `OfficialPopulation.one`，
# 如果没有任何数据写入该名称就会抛出异常，因此 `generate_intermediates.py --through-stage 12 --no-skip-dl` 会生成一个
# 连其自身的 `12_model_analysis` 都无法读取的 fixture。
DEVICE_SCOPED_NAMES = ("DEVICE", "POPULATION_NAME")

# 第三个元素列出所有表示同一数量的精简名称。如果笔记本自身的映射中已包含其中一个名称，就会丢弃转换后的默认值，
# 因为有两个使用方会读取此映射，而它们对 fold 数量的表示方式不同：模型族使用显式列表 `folds`，
# DML resolver 使用计数 `n_folds`，并拒绝其四个允许字段以外的任何键（`case_studies/utils/causal.py:_DML_PREVIEW_FIELDS`）。
# 若没有这些别名，`MAX_FOLDS`（位于 `_QUICK_PARAMS` 中）会作为第五个键进入完整的因果映射，
# `resolve_causal_request` 会在任何拟合开始前拒绝该请求。
PREVIEW_TRANSLATED_PARAMETERS: dict[str, tuple[str, Callable[[Any], Any], tuple[str, ...]]] = {
    "MAX_FOLDS": ("folds", lambda value: list(range(int(value))), ("folds", "n_folds")),
    "MAX_SYMBOLS": ("max_symbols", int, ("max_symbols",)),
    "TRAIN_SAMPLE_FRAC": ("train_sample_frac", float, ("train_sample_frac",)),
}


def _collect_preview_reductions(parameters: dict) -> dict:
    """将每本笔记本各自配置的精简 overrides 汇总到承载这些值的单个参数中。

    模型笔记本通过一个 ``PREVIEW_REDUCTIONS`` 映射接收精简配置，因为预览请求必须声明实际应用的每项精简，
    以便记录的身份准确描述拟合时使用的配置。``overrides.yaml`` 仍像其他笔记本一样逐项列出这些值，
    因此在此处进行转换，而不在九个条目中分别配置并要求它们始终保持一致。
    """
    resolved = dict(parameters)
    reductions = dict(resolved.get("PREVIEW_REDUCTIONS") or {})
    for name, (key, cast, aliases) in PREVIEW_TRANSLATED_PARAMETERS.items():
        value = resolved.pop(name, None)
        if value is None or any(alias in reductions for alias in aliases):
            continue
        reductions[key] = cast(value)
    # 没有任何精简的 preview 运行只是层级标记错误的规范运行，请求构建器会拒绝它。缩小 universe 是始终适用的精简方式。
    if not reductions:
        reductions["max_symbols"] = 5
    resolved["PREVIEW_REDUCTIONS"] = reductions
    return resolved


def _is_canonical_tier_test(node: ast.expr) -> bool:
    """判断这是否是 `EXECUTION_TIER == "canonical"` 这一比较表达式本身。"""
    return (
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "EXECUTION_TIER"
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == "canonical"
    )


def _refused_by_guard(test: ast.expr) -> frozenset[str]:
    """返回守卫拒绝的名称；如果守卫表达的是必需条件而非拒绝条件，则返回 None。

    拒绝守卫的形式为 `if A or B or C: raise`——每个操作数都是独立名称，因此只要其中任一名称为真，
    即调用方传入了该参数，守卫就会触发。必需条件的形式为 `if not X or len(X) != len(set(X)): raise`，
    调用方未传入参数时才会触发。同一规范分支中可能并列出现这两种条件（`16_backtest.py` 中两者都有）；
    如果将第二种也视作拒绝条件，就会移除规范运行需要的参数 `PREDICTION_SET_NAMES`。操作数中出现 `not`、
    比较或调用时，即表明该守卫属于第二种。
    """
    operands = (
        test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]
    )
    names: set[str] = set()
    for operand in operands:
        if not isinstance(operand, ast.Name):
            return frozenset()
        names.add(operand.id)
    return frozenset(names)


def canonically_refused_parameters(py_path: Path) -> frozenset[str]:
    """从笔记本源码中读取其规范分支会拒绝的参数。

    参数是否仅供预览使用取决于笔记本，而不是参数名。按照惯例，`PREVIEW_` 前缀涵盖了大多数此类参数，
    但 `MAX_SYMBOLS` 没有前缀：它是 `us_equities_panel` 第 16 至 19 本笔记本的预览专用精简参数，
    在其他位置却是合法的规范参数，因此既不能全局移除，也不能一律保留。笔记本已经在唯一能够作出判断的地方说明了这一点：
    `if EXECUTION_TIER == "canonical": if ... raise`。这里直接读取该判断，而不重新维护一份名称列表；
    这也正是此前用该前缀替代逐渐扩大的十四项名称列表的原因。

    此处处理了笔记本中出现的两种守卫形式：在 `if EXECUTION_TIER == "canonical":` 内嵌套拒绝条件，
    以及扁平写法 `if EXECUTION_TIER == "canonical" and (...)`。结果会与参数单元声明的名称取交集，
    因此本地聚合变量 `preview_filters` 会被排除；其中带 `PREVIEW_` 前缀的名称无论如何都会按前缀移除，
    而聚合变量本身不是可供调用方传入的参数。
    """
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    cells = _percent_cell_bounds(source)
    tagged = [cell for cell in cells if PARAMETERS_CELL_MARKER in cell[0]]
    if not tagged:
        return frozenset()
    declared = {
        name for name, line in _top_level_bindings(tree) if tagged[-1][1] <= line <= tagged[-1][2]
    }

    refused: set[str] = set()

    def walk(node: ast.AST, in_canonical: bool) -> None:
        if isinstance(node, ast.If):
            here, inner = in_canonical, node.test
            if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
                rest = [v for v in node.test.values if not _is_canonical_tier_test(v)]
                if len(rest) < len(node.test.values):
                    here = True
                inner = rest[0] if len(rest) == 1 else None
            elif _is_canonical_tier_test(node.test):
                here, inner = True, None
            if here and inner is not None and any(isinstance(s, ast.Raise) for s in node.body):
                refused.update(_refused_by_guard(inner))
            for statement in node.body:
                walk(statement, here)
            for statement in node.orelse:
                walk(statement, in_canonical)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, in_canonical)

    walk(tree, False)
    return frozenset(refused & declared)


def injected_parameters(
    py_path: Path,
    parameters: dict | None,
    output_dir: Path | None,
    *,
    research_preview: bool,
) -> dict | None:
    """根据本次运行声明的层级，返回应注入 Papermill 的参数。

    ``PREVIEW_*`` 参数仅在 preview 层级下有意义，笔记本在 canonical 运行中会直接拒绝此类参数。override 文件只声明一次，
    两条路径都会读取该文件：``tests/generate_intermediates.py`` 会通过 ``research_preview=False`` 传入同一条配置，
    因此若保留该参数，Papermill 会在构造请求时失败，而不会执行精简。

    此处按前缀移除所有 ``PREVIEW_`` 参数，而不是维护名称列表。名称列表只包含 ``PREVIEW_REDUCTIONS``，
    但 ``tests/overrides.yaml`` 已扩展到十四个不同的 ``PREVIEW_`` 名称，因此其中十三个已经进入规范路径：
    ``PREVIEW_LABELS``、``PREVIEW_MAX_ALLOCATORS``、``PREVIEW_MAX_BASELINE_ROWS``、
    ``PREVIEW_MAX_COST_VALUES``、``PREVIEW_MAX_DIAGNOSTICS``、``PREVIEW_MAX_PREDICTIONS``、
    ``PREVIEW_MAX_RISK_CONTROLS``、``PREVIEW_MAX_SAMPLES``、``PREVIEW_MAX_SOURCE_ROWS``、
    ``PREVIEW_N_EPOCHS``、``PREVIEW_N_FACTORS``、``PREVIEW_N_FOLDS`` 和 ``PREVIEW_N_PLACEBO``。
    只要新增参数时不同时更新名称列表，该列表就会过时；此前已有十三个名称未被列入。

    由于泄漏的参数只会影响拒绝该参数的笔记本，这个问题此前潜伏着而未暴露：``cme_futures`` 第 13 至 17 本笔记本会抛出
    "canonical execution cannot declare preview reductions"，因此能触发此问题；但它们的阶段高于
    ``generate_intermediates.py`` 默认的 ``--through-stage 8``。提高阶段上限，或在更早的笔记本中加入相同守卫，都会触发此问题。

    **前缀缩小了问题范围，笔记本自身的判断则将其封闭。** 参数是否仅供预览使用取决于笔记本，而不是名称。
    ``MAX_SYMBOLS`` 没有前缀；它是 ``us_equities_panel`` 第 16 至 19 项的预览专用精简参数，这些笔记本的规范分支会拒绝它；
    但它在另外 57 个条目中是合法的规范参数，``test_injected_parameters_keeps_everything_else_on_a_canonical_run`` 对此有测试覆盖。
    因此不能按名称移除或一律保留，也无法由此处的名称列表决定。只有笔记本自身能够作出判断，而且它已经这样做了：
    ``canonically_refused_parameters`` 会从笔记本自己的 ``EXECUTION_TIER == "canonical"`` 守卫中读取拒绝条件。
    如果改为在此列出这四项名称，列表也会像那十四个 ``PREVIEW_`` 名称一样过时。

    此处会处理所有带 ``PREVIEW_`` 前缀的名称，以及 ``DEVICE_SCOPED_NAMES`` 中的名称，而不受笔记本自身守卫拒绝哪些名称的影响。
    后一组仅适用于声明了 ``DEVICE`` 的条目，这会将它们限制在存在用于承载设备信息的人口名称的条目中。
    设备参数对保持独立，不合并到守卫判断中：没有笔记本会拒绝 ``DEVICE`` 或 ``POPULATION_NAME``，
    因为 CPU 拟合的人口被规范运行使用时，笔记本会通过拒绝发布来表示错误，而不是抛出异常。
    """
    if research_preview:
        return research_preview_parameters(py_path, parameters, output_dir)
    resolved = dict(parameters or {})
    for name in [key for key in resolved if key.startswith("PREVIEW_")]:
        resolved.pop(name)
    for name in canonically_refused_parameters(py_path):
        resolved.pop(name, None)
    if "DEVICE" in resolved:
        for name in DEVICE_SCOPED_NAMES:
            resolved.pop(name, None)
    # 不选择 preview 层级，不应同时取消隔离 workspace。两者是两个独立决定，而此前这个标志会将它们合并：false 会让 WORKSPACE 保持
    # 笔记本声明的 ""；`open_study` 随后进入 `workspace=None` 分支（workspace.py:374），调用 `Study.regenerate`，
    # 进而走原地生产路径——维护者的 worktree 中，case_studies/*/run_log 链接到共享产物，因此会写入真实 registry。
    # 此路径还会调用 activate()，重置后续所有操作的 ML4T_OUTPUT_DIR。2026-08-24 的测量显示：一次 fx_pairs 第 13 至 16 项的测试运行
    # 向已发布的 fx_pairs registry 写入了 13 个人口、1 个候选集和 269 次回测运行，并将一个人口冻结在未完成状态。
    #
    # 使用 workspace 的规范层级是 `open_study` 文档串提到的第三种组合：在隔离 registry 中以完整规模执行相同计算，
    # 不会损坏已发布的 registry。这正是被测读取型笔记本需要的模式，harness 绝不能进入原地生产路径。
    if output_dir is not None and _declares_tier_and_workspace(py_path):
        resolved["WORKSPACE"] = str(output_dir.resolve())
    return resolved or None


def _progress_log_path(py_path: Path) -> Path:
    """返回本次运行写入单元级进度日志的位置。

    日志路径由笔记本相对于仓库根目录的路径和进程 pid 共同决定。仅使用文件主名并不唯一：`04_model_based_features`、
    `12_backtest` 和 `05_evaluation` 在九个案例研究和章节笔记本中都会重复出现；而日志文件以 "w" 模式打开，
    因此一个窗口可能会截断另一个窗口的日志。2026-08-05 观察到 `cs-sp500_options` 正在执行自己的
    `04_model_based_features` 时，日志中却包含 `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS': 5, ...}`，
    这是另一个窗口写入的 `tests/overrides.yaml` 中 etfs 条目。

    这一点很重要，因为 `work/2026-08-05-ci-green/PROTOCOL.md` 将该文件列为查看卡住的笔记本当前执行到哪个单元的方法，
    并称其 "which is faster than waiting for the traceback"。报告另一个任务的笔记本信息比不报告更糟：
    它既错误，又看似可信。

    对于同时运行同一本笔记本的两个窗口，单靠路径无法区分，而 pid 可以。`ML4T_OUTPUT_DIR` 也可用于区分，
    但它并非总会设置，pid 则始终存在。
    """
    try:
        slug = py_path.resolve().relative_to(REPO_ROOT).with_suffix("").as_posix()
    except ValueError:
        slug = py_path.stem
    return Path(f"/tmp/ml4t-pm-{slug.replace('/', '_')}.{os.getpid()}.log")


def run_notebook(
    py_path: Path,
    parameters: dict | None = None,
    timeout: int = 300,
    output_dir: Path | None = None,
    data_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
    log_path: Path | None = None,
    cwd: Path | None = None,
    kernel_python: str | None = None,
    kernel_launcher: Path | None = None,
    research_preview: bool = False,
) -> dict:
    """通过 Papermill 注入参数并执行笔记本。

    这是核心测试辅助函数，执行以下操作：
    1. 使用 Jupytext 将 .py 同步为 .ipynb。
    2. 通过 Papermill 和参数 overrides 执行笔记本。
    3. 如果提供 log_path，则记录逐单元格进度。
    4. 返回状态和错误信息。

    参数：
        py_path：.py 笔记本源文件的路径。
        parameters：要注入的参数字典（覆盖 parameters 单元中的默认值）。
        timeout：每个单元格的超时时间，单位为秒。
        output_dir：ML4T_OUTPUT_DIR 对应的目录（将保存位置重定向到临时目录）。
        data_dir：ML4T_DATA_PATH 对应的目录（测试数据位置）。
        extra_env：笔记本执行时使用的其他环境变量。
        log_path：进度日志文件的路径（以追加方式写入）。
        kernel_python：当笔记本需要使用不同于 pytest 所在环境时，执行笔记本所用的解释器。
        kernel_launcher：该解释器可选的启动脚本。
        research_preview：为迁移后的 Study 笔记本注入 preview 层级和 workspace。

    返回：
        包含以下键的字典：status（"ok" 或 "error"）、error（失败时为 str）、duration_s（float）和 n_cells（int）。
    """
    import time

    import papermill as pm

    start = time.time()
    nb_name = py_path.stem
    parameters = injected_parameters(
        py_path, parameters, output_dir, research_preview=research_preview
    )

    def _log(msg: str) -> None:
        if log_path:
            with open(log_path, "a") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                f.flush()

    _log(f"START {nb_name} (timeout={timeout}s)")

    # 同步为临时 .ipynb 文件（不会覆盖真实的 .ipynb 文件）。
    tmp_ipynb: Path | None = None
    try:
        tmp_ipynb = sync_notebook(py_path)
    except (RuntimeError, FileNotFoundError) as e:
        _log(f"SYNC_FAIL {nb_name}: {e}")
        return {
            "status": "error",
            "error": f"Jupytext sync failed: {e}",
            "duration_s": time.time() - start,
            "n_cells": 0,
        }

    ipynb_path = tmp_ipynb

    # 执行后笔记本的输出路径。
    executed_path = py_path.parent / f"_executed_{py_path.stem}.ipynb"

    # 设置环境。Papermill 的 execute_notebook 会继承 os.environ，因此我们临时设置环境变量，并在执行后恢复。
    saved_env = {}
    env_vars = {
        "MPLBACKEND": "Agg",
        "PLOTLY_RENDERER": "json",
        # 指明当前运行的是哪本笔记本。Papermill 注入的内容不会传到 kernel，因此未显式提供 `entry_point` 打开的 study
        # 无法得知是哪本笔记本打开了它，所有登记的训练运行都会将该列写为 NULL。启动器是唯一掌握此信息的一方，因此由它传入；
        # `research/workspace._resolve_entry_point` 会读取该值，而显式参数仍具有更高优先级。
        "ML4T_ENTRY_POINT": nb_name,
        **KERNEL_THREAD_CAPS,
    }
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        env_vars["ML4T_OUTPUT_DIR"] = str(output_dir)
    if data_dir:
        env_vars["ML4T_DATA_PATH"] = str(data_dir)
    if extra_env:
        env_vars.update({key: str(value) for key, value in extra_env.items()})

    # PYTHONPATH 同时包含仓库根目录（用于导入 utils）和笔记本目录（用于导入同级模块）。
    existing = os.environ.get("PYTHONPATH", "")
    nb_dir = str(py_path.parent.resolve())
    env_vars["PYTHONPATH"] = (
        f"{REPO_ROOT}:{nb_dir}:{existing}" if existing else f"{REPO_ROOT}:{nb_dir}"
    )

    # 确保优先于系统库找到 torch 自带的 CUDA 库。系统中的 libcudart.so.12 可能版本过旧，缺少 torch 自带版本提供的
    # cudaGetDriverEntryPointByVersion 等符号。这里通过 find_spec 定位，而不导入 torch：此进程只需要这些路径；
    # 为读取路径而执行包代码会让每个 worker 多占用 502 MB 常驻内存（#558）。最终得到的字符串完全相同。
    try:
        torch_spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        torch_spec = None
    if torch_spec is not None and torch_spec.origin:
        torch_root = Path(torch_spec.origin).parent
        nvidia_libs = list((torch_root.parent / "nvidia").glob("*/lib"))
        cuda_paths = [str(torch_root / "lib")] + [str(p) for p in nvidia_libs]
        existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        env_vars["LD_LIBRARY_PATH"] = ":".join(cuda_paths + [existing_ld])

    # 依赖项位于独立虚拟环境中的笔记本使用自己的 kernelspec；该文件写入临时 JUPYTER_PATH，不会修改全局配置。
    kernel_name = "python3"
    kernel_root: Path | None = None
    if kernel_python:
        kernel_name, kernel_root = register_kernelspec(kernel_python, kernel_launcher)
        env_vars["JUPYTER_PATH"] = str(kernel_root)

    remove_vars = ["TEST", "QUICK_TEST"]
    if extra_env:
        for key in extra_env:
            if key in remove_vars:
                remove_vars.remove(key)

    # 应用环境变量变更。
    for key, value in env_vars.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = value
    for key in remove_vars:
        saved_env[key] = os.environ.pop(key, None)

    # 始终记录单元级进度，便于查看。由于 request_save_on_cell_execute=True，执行后的笔记本会在每个单元完成后更新。
    # 可使用以下命令监控：watch -n5 'python -c "import json; ..."'
    progress_log = _progress_log_path(py_path)
    n_cells = 0
    try:
        with open(progress_log, "w") as pf:
            pf.write(f"START {nb_name} timeout={timeout}s params={parameters}\n")

        pm.execute_notebook(
            str(ipynb_path),
            str(executed_path),
            parameters=parameters or {},
            cwd=str(cwd or REPO_ROOT),
            kernel_name=kernel_name,
            execution_timeout=timeout,
            request_save_on_cell_execute=True,
            progress_bar=False,
            log_output=True,
        )
        # 统计执行后笔记本中的单元数。
        try:
            import nbformat

            nb = nbformat.read(str(executed_path), as_version=4)
            n_cells = len([c for c in nb.cells if c.cell_type == "code"])
        except Exception:
            pass

        elapsed = time.time() - start
        msg = f"OK    {nb_name} ({elapsed:.1f}s, {n_cells} cells)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {"status": "ok", "error": None, "duration_s": elapsed, "n_cells": n_cells}
    except pm.PapermillExecutionError as e:
        elapsed = time.time() - start
        msg = f"FAIL  {nb_name} cell {e.cell_index} ({e.ename}): {e.evalue} ({elapsed:.1f}s)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {
            "status": "error",
            "error": f"Cell {e.cell_index} ({e.ename}): {e.evalue}",
            "duration_s": elapsed,
            "n_cells": e.cell_index,
        }
    except Exception as e:
        elapsed = time.time() - start
        _log(f"FAIL  {nb_name}: {e} ({elapsed:.1f}s)")
        return {"status": "error", "error": str(e), "duration_s": elapsed, "n_cells": 0}
    finally:
        # 恢复环境变量。
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        # 清理临时输入笔记本。
        if tmp_ipynb is not None and tmp_ipynb.exists():
            tmp_ipynb.unlink()
        # 清理执行后的笔记本。
        if executed_path.exists():
            executed_path.unlink()
        # 清理临时 kernelspec。
        if kernel_root is not None:
            shutil.rmtree(kernel_root, ignore_errors=True)


def collect_chapter_notebooks(repo_root: Path, chapter_range: range) -> list[Path]:
    """收集章节目录中的所有教学笔记本。

    注意：Review 仓库采用扁平目录结构，笔记本直接放在章节目录中
    （例如 05_synthetic_data/01_timegan.py），而不是放在 code/ 子目录中。

    参数：
        repo_root：仓库根目录路径。
        chapter_range：要包含的章节编号范围。

    返回：
        按排序排列的 .py 笔记本路径列表。
    """
    notebooks = []
    for chapter_dir in sorted(repo_root.glob("[0-9][0-9]_*")):
        if not chapter_dir.is_dir():
            continue

        # 从目录名中提取章节编号。
        try:
            ch_num = int(chapter_dir.name[:2])
        except ValueError:
            continue

        if ch_num not in chapter_range:
            continue

        # Review 仓库的笔记本直接位于章节目录中。
        for notebook in sorted(chapter_dir.glob("*.py")):
            # 跳过非笔记本文件；使用 startswith 可避免误判
            # （例如 "test_" 不应匹配 "backtest_"）。
            if any(
                notebook.name.startswith(prefix)
                for prefix in [
                    "test_",
                    "conftest",
                    "extract_book_figures",
                    "export_figures",
                    "batch_",
                ]
            ) or any(x in notebook.name for x in ["__pycache__", "__init__"]):
                continue

            # 跳过归档、草稿和预留目录。
            if any(
                x in str(notebook)
                for x in ["_archive", "archived", "drafts", "inventory", "_reserved"]
            ):
                continue

            # 跳过辅助文件和工具文件（以 _ 开头）。
            if notebook.name.startswith("_"):
                continue

            if not notebook.name[0].isdigit() and not notebook.with_suffix(".ipynb").exists():
                continue

            notebooks.append(notebook)

    return notebooks


# ---------------------------------------------------------------------------
# 一条 overrides 配置对应一次或多次带参数的运行。
# ---------------------------------------------------------------------------


class Invocation(NamedTuple):
    """一次带参数的笔记本执行。

    对于仅声明一次未命名运行的条目，``id`` 为 ``None``；这种情况涵盖所有早于该语法的条目。其他情况下则使用简短标签。
    该值会出现在 pytest 测试 id 中，因此失败信息能够指出具体哪次运行失败，而不只是指出笔记本名称。
    """

    id: str | None
    parameters: dict


def invocations_for(entry: dict, *, key: str = "<entry>") -> list[Invocation]:
    """返回 overrides 条目要求执行的所有带参数运行。

    该配置有两种形式。常见形式是单个 `parameters` 映射，对应一次运行，也是此前该文件支持的全部形式::

        case_studies/etfs/06_linear:
          parameters: {MAX_FOLDS: 2}

    另一种形式是 `invocations`，用于列出同一本笔记本的多次运行::

        case_studies/etfs/14_backtest:
          invocations:
            - id: fwd_ret_5d
              parameters: {LABEL: fwd_ret_5d}
            - id: fwd_ret_21d
              parameters: {LABEL: fwd_ret_21d}

    增加这一形式，是因为三个案例研究将标签作为参数并声明了多个运行：`etfs` 有两个，`us_firm_characteristics` 有三个，
    `sp500_equity_option_analytics` 有五个；而 runner 之前每本笔记本只能执行一次。只运行五个标签中的一个，无法验证另外四个；
    而“每个已声明的标签都包含可排名的验证回测”是这些案例研究必须满足的条件。

    **遇到无法识别的形式时抛出异常，而不是返回看似合理的结果。** 此函数原先对应的检查会按
    `isinstance(entry.get("parameters"), dict)` 进行筛选，因此以其他形式编写的条目会被静默排除——不是检查失败，而是被丢弃；
    被丢弃的条目与通过检查的条目无法区分。该函数的作用正是明确拒绝此类形式，让调用方不必各自读取该键。
    """
    if not isinstance(entry, dict):
        raise TypeError(f"{key}: an overrides entry must be a mapping, got {type(entry).__name__}")

    declared = entry.get("invocations")
    parameters = entry.get("parameters")

    if declared is None:
        if parameters is None:
            return [Invocation(None, {})]
        if not isinstance(parameters, dict):
            raise TypeError(
                f"{key}: `parameters` must be a mapping of names to values, got "
                f"{type(parameters).__name__}. Several runs of one notebook are declared "
                f"under `invocations`, not by making this a list."
            )
        return [Invocation(None, parameters)]

    if parameters is not None:
        raise ValueError(
            f"{key}: declares both `parameters` and `invocations`. Everything a run needs "
            f"goes in its own entry under `invocations`, so that what each run was given is "
            f"readable in one place."
        )
    if not isinstance(declared, list) or not declared:
        raise TypeError(f"{key}: `invocations` must be a non-empty list, got {declared!r}")

    seen: list[str] = []
    out: list[Invocation] = []
    for position, item in enumerate(declared):
        where = f"{key}: invocations[{position}]"
        if not isinstance(item, dict):
            raise TypeError(f"{where}: must be a mapping with `id` and `parameters`")
        unknown = set(item) - {"id", "parameters"}
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown)}. An invocation carries only its "
                f"`id` and its `parameters`; anything that applies to every run of the "
                f"notebook - timeout, skip, requires_stage - belongs on the entry."
            )
        run_id = item.get("id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"{where}: needs a non-empty string `id`; it names the run in CI")
        if run_id in seen:
            raise ValueError(f"{where}: duplicate id {run_id!r}; ids identify a run in a failure")
        run_parameters = item.get("parameters")
        if run_parameters is None:
            run_parameters = {}
        if not isinstance(run_parameters, dict):
            raise TypeError(f"{where}: `parameters` must be a mapping, got {run_parameters!r}")
        seen.append(run_id)
        out.append(Invocation(run_id, run_parameters))
    return out


def sole_invocation(entry: dict, *, key: str = "<entry>") -> Invocation:
    """当调用方只能执行一次时，返回此条目声明的那次运行。

    如果条目声明了多次运行，则抛出异常，而不是静默地执行第一次运行；否则会让笔记本看起来是在无人选择的参数集上运行过。
    """
    runs = invocations_for(entry, key=key)
    if len(runs) > 1:
        raise ValueError(
            f"{key}: declares {len(runs)} invocations ({', '.join(r.id or '?' for r in runs)}), "
            f"and this caller executes a notebook once. Teach it to iterate "
            f"`invocations_for` rather than picking one."
        )
    return runs[0]


def declares_parameters(entry: dict, *, key: str = "<entry>") -> bool:
    """判断该笔记本的任意一次运行是否传入了参数。"""
    return any(run.parameters for run in invocations_for(entry, key=key))


def unreachable_declared_parameters(
    overrides: dict, *, research_preview: bool
) -> dict[str, dict[str, str]]:
    """检查所有运行中声明但 Papermill 无法注入的参数名。

    单次运行条目以 `<notebook>` 为键，多次运行条目中的每次运行以 `<notebook>[<id>]` 为键，
    因此失败信息会指出具体运行，而不只是笔记本名称。`invocations_for` 无法识别的条目形式会在此处抛出异常，而不会跳过：
    如果一次全面检查静默遗漏了某个条目，它返回的空字典将与检查后确认无问题的结果完全相同。
    """
    unreachable: dict[str, dict[str, str]] = {}
    for key, entry in overrides.items():
        if not isinstance(entry, dict):
            continue
        for run in invocations_for(entry, key=key):
            if not run.parameters:
                continue
            unusable = unusable_parameters(
                REPO_ROOT / f"{key}.py", run.parameters, research_preview=research_preview
            )
            if unusable:
                unreachable[key if run.id is None else f"{key}[{run.id}]"] = unusable
    return unreachable

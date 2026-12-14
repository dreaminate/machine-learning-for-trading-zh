"""Gate-0 泄漏检测器：方法论棘轮。

采用默认拒绝策略的 AST 扫描，用于检测时点偏差和前视偏差等泄漏类型。注释和字符串字面量对 ``ast`` 不可见，因此教学说明中仅仅*提到*禁止模式（例如 markdown 单元格中的警告 "do not use ``hmm.predict`` as a feature"）不会触发检测；只有可执行代码才会触发。

每个检测器都会将所有出现项归入以下三类之一：

* **APPROVED**（``*_ALLOWLIST``）——经审查并确认符合时点要求（PIT-safe）或纯属教学用途，且附有一行理由。仅从已完成正确性审计的章节（Ch01–11）中录入。
* **PENDING**（``*_PENDING``）——某个尚未重新通过 Gate 0 检查的章节中，*已知但未审计*的出现项。这是**待办项，不是批准**：须等待该章节的对抗性审查，由工作者修复问题，或附上理由后移入 allowlist。此状态可使基线上的测试套件保持通过，同时确保一旦出现*新的*泄漏形态调用，就会立即报错；这就是常见的 lint 基线棘轮。必须满足以下不变量：**已审计章节（Ch01–11）不得处于 PENDING**。已审计章节必须通过实际批准解决，不能留在待办清单中。
* **VIOLATION**——不属于上述任何一类的出现项。负责逐笔记本签核的工作者必须解决它（修复泄漏，或提出由负责人提交的 allowlist 条目）。

每个 Gate-0 发现项都会在此新增 allowlist 键，并对同类笔记本进行横向扫描，确保已修复的泄漏不会悄然复发，同一错误也不会在其他笔记本中漏过。设计说明：``agents/notebooks/CHECKLIST.md`` §Gate 0，以及 ``agents/work/2026-07-17-signoff-process-redesign/SPEC.md`` §A.3。
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
# 每个章节目录使用一个 glob；案例研究属于 Program 2，需单独扫描。
NOTEBOOK_GLOB = "[0-9][0-9]_*/*.py"


def _notebooks() -> list[Path]:
    return sorted(REPO_ROOT.glob(NOTEBOOK_GLOB))


def _rel(p: Path) -> str:
    return p.relative_to(REPO_ROOT).as_posix()


def _rel_of_key(key: object) -> str:
    """桶键所指向的笔记本相对路径（键可以是相对路径字符串，也可以是首个元素为该相对路径的元组）。"""
    return key if isinstance(key, str) else key[0]  # type: ignore[index]


def _is_audited(rel: str) -> bool:
    """Ch01–11 是已经通过正确性审计、用于初始化 allowlist 的章节。"""
    return int(rel[:2]) <= 11


def _assert_ratchet(kind: str, live: set, approved: dict, pending: dict) -> None:
    """共享棘轮检查：各桶互斥；已审计章节不得留在 PENDING；不得存在未归类的有效出现项（门控）；不得残留已失效的桶条目（清理）。"""
    approved_keys, pending_keys = set(approved), set(pending)

    overlap = approved_keys & pending_keys
    assert not overlap, f"{kind}: keys in BOTH approved and pending:\n" + "\n".join(
        f"  {k}" for k in sorted(map(str, overlap))
    )

    audited_pending = [k for k in pending_keys if _is_audited(_rel_of_key(k))]
    assert not audited_pending, (
        f"{kind}: audited chapter(s) parked in PENDING — resolve via a real approval "
        "or a fix, never the backlog:\n"
        + "\n".join(f"  {k}" for k in sorted(map(str, audited_pending)))
    )

    violations = [k for k in live if k not in approved_keys and k not in pending_keys]
    assert not violations, (
        f"{kind}: un-reviewed occurrence(s) — fix the leak, or (manager lands) an "
        "allowlist entry with a justification:\n"
        + "\n".join(f"  {k}" for k in sorted(map(str, violations)))
    )

    dead = [k for k in (approved_keys | pending_keys) if k not in live]
    assert not dead, f"{kind}: stale bucket entry (occurrence no longer present):\n" + "\n".join(
        f"  {k}" for k in sorted(map(str, dead))
    )


# --------------------------------------------------------------------------- #
# 元测试：检测器必须扫描所有笔记本，否则泄漏会躲在未扫描的空隙中。
# --------------------------------------------------------------------------- #
def test_detectors_cover_every_notebook() -> None:
    """``NOTEBOOK_GLOB`` 仅匹配一层目录（``chapter/*.py``）；若笔记本位于嵌套子目录中，就会悄然逃过所有检测器。断言每个与 jupytext 配对的笔记本都已纳入扫描，否则未扫描的笔记本会破坏整套棘轮机制。"""
    scanned = {_rel(p) for p in _notebooks()}
    paired = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.glob("[0-9][0-9]_*/**/*.py")
        if p.with_suffix(".ipynb").exists()
    }
    missed = sorted(paired - scanned)
    assert not missed, (
        "notebook(s) not scanned by the leakage detectors (a nested dir escaped "
        f"NOTEBOOK_GLOB={NOTEBOOK_GLOB!r}):\n" + "\n".join(f"  {m}" for m in missed)
    )


# --------------------------------------------------------------------------- #
# 检测器：笔记本中使用全局解码器或平滑输出（SPEC §A.3）
#
# Viterbi/全局解码（``hmm.predict``）和平滑方法（``hmm.predict_proba``、
# ``hmm.decode``、``res.smoothed_marginal_probabilities``）会读取*整个*观测序列，包括未来数据，来标注每个时间步。将这些标签或概率作为 ML 特征或回测信号会造成前视偏差；前向算法（截至 t 时点的过滤概率）是符合 PIT 要求的替代方案。这对应 11_hmm_regimes → 13_regime_as_feature 曾发生的同日漏检。
#
# 通过两轮扫描实现召回，不依赖接收方名称猜测：
#   1. 污染追踪——收集由已知 HMM/Markov 构造器绑定的名称，因此即使接收方名称是 "model"
#      本身不带提示，``model = GaussianHMM(...); model.predict(X)`` 也能被捕获。
#      （jupytext .py 文件按自上而下的顺序排列，因此单文件污染追踪是可靠的。）
#      sklearn ``clf.predict`` 在测试折上的调用不会被污染，也不会触发检测。
#   2. 提示回退——接收方名称含 hmm/markov/switch 时进行识别（覆盖 pickle 加载）。
# 此外还扫描 Markov 结果中的 ``smoothed_*`` 属性（属性访问而非调用，因此仅扫描
# 调用的检测器无法发现）。精确率较高，因为这些名称含义明确。
# --------------------------------------------------------------------------- #

_DECODER_METHODS = {"predict", "predict_proba", "decode"}
_DECODER_RECEIVER_HINTS = ("hmm", "markov", "switch")
_HMM_CONSTRUCTORS = {
    "GaussianHMM",
    "GMMHMM",
    "MultinomialHMM",
    "CategoricalHMM",
    "PoissonHMM",
    "MarkovRegression",
    "MarkovAutoregression",
}
_SMOOTHED_ATTRS = {"smoothed_marginal_probabilities", "smoothed_state", "smoothed_probabilities"}

# 键 =（笔记本相对路径、接收方表达式、方法或平滑属性）；值 = 原因。
DECODER_ALLOWLIST: dict[tuple[str, str, str], str] = {
    (
        "05_synthetic_data/05_diffusion_ts.py",
        "hmm",
        "predict",
    ): "Ch05: labels regimes of the full historical series to *condition a generator*; "
    "not a PIT feature for a backtest. Signed 2026-07-11.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "spy_hmm",
        "predict",
    ): "Ch09 teaching: Viterbi labels on SPY, computed only to be named as the thing the "
    "hard state feature does NOT use; the feature is the argmax of the filtered probability, "
    "and the prose beside it says which is which. Signed 2026-09-08.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "spy_hmm",
        "predict_proba",
    ): "Ch09 teaching: smoothed probabilities on SPY, plotted against the filtered series to "
    "show the lead the smoothed reading gets from the future; the feature frame carries "
    "smoothed_stressed as the labelled mistake and no model reads it. Signed 2026-09-08.",
    (
        "09_model_based_features/11_hmm_regimes.py",
        "toy_hmm",
        "predict_proba",
    ): "Ch09 teaching: toy-HMM smoothed vs filtered comparison in the forward-algorithm "
    "walkthrough. Signed 2026-07-11.",
}

# 待办项：已知的 UN-AUDITED 出现项，等待该章节 Gate-0 检查；NOT approvals（不是批准）。
DECODER_PENDING: dict[tuple[str, str, str], str] = {
    (
        "21_rl_execution_hedging/rl_calibration.py",
        "model",
        "predict",
    ): "Ch21 helper, UN-AUDITED: HMM/Markov `model.predict` surfaced by taint. Resolve at "
    "the Ch21 Gate-0 pass (fix or approve with a downstream-sink argument). NOT approved.",
}


def _decoder_occurrences(tree: ast.AST) -> set[tuple[str, str, str]]:
    """解码器调用（receiver_expr、method|attr）：接收方受 HMM 污染或名称含提示词，另包括 ``smoothed_*`` 属性访问。返回的键不含相对路径前缀。"""
    tainted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            ctor = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if ctor in _HMM_CONSTRUCTORS:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        tainted.add(tgt.id)

    found: set[tuple[str, str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _DECODER_METHODS:
                receiver = ast.unparse(node.func.value)
                hinted = any(h in receiver.lower() for h in _DECODER_RECEIVER_HINTS)
                if hinted or receiver in tainted:
                    found.add(("", receiver, node.func.attr))
        elif isinstance(node, ast.Attribute) and node.attr in _SMOOTHED_ATTRS:
            found.add(("", ast.unparse(node.value), node.attr))
    return found


def test_no_unallowlisted_global_decoder_features() -> None:
    """笔记本中不得出现 HMM/Markov 全局解码或平滑输出，除非已列入 allowlist（经审查的教学用途或非 PIT 用途）或未审计待办项。"""
    live: set[tuple[str, str, str]] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover - a broken notebook is its own failure
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        rel = _rel(nb)
        for _, receiver, method in _decoder_occurrences(tree):
            live.add((rel, receiver, method))
    _assert_ratchet("global-decoder/smoothed", live, DECODER_ALLOWLIST, DECODER_PENDING)


# --------------------------------------------------------------------------- #
# 检测器：手写随机/打乱切分，绕过已批准的交叉验证流程
#
# 清除和隔离期由 ``generate_cv_splits`` 集中强制执行（隔离期 =
# ``label_buffer``，由 ``tests/test_cv_splits.py`` 断言）。笔记本层面的泄漏风险是
# 跳过该生成器，改用随机打乱器自行切分，例如 ``train_test_split``、``ShuffleSplit``、
# ``StratifiedShuffleSplit``，或 ``shuffle=True`` 的 ``KFold``/``StratifiedKFold``
# （打乱的 KFold 只是换了名字的 ShuffleSplit），从而在切分边界两侧混入未来与过去。
# 普通（连续）的 KFold 有意不予禁止：它只是较轻的重叠问题，可由中心策略处理；禁止它会产生大量误报。
#
# 只有真正 i.i.d. 的数据（例如逐文档文本分类）才可以随机切分。此类用途经审查后列入 allowlist；其他情况都必须使用 ``generate_cv_splits``。
# --------------------------------------------------------------------------- #

_RANDOM_SPLITTERS = {"train_test_split", "ShuffleSplit", "StratifiedShuffleSplit"}
_KFOLD_SPLITTERS = {"KFold", "StratifiedKFold"}

# 键 = 笔记本相对路径；值 = 理由（此类别会审查整份笔记本，因此笔记本内部行号变动不会导致 allowlist 反复变化）。
RANDOM_SPLIT_ALLOWLIST: dict[str, str] = {
    "06_strategy_definition/02_cv_foundations.py": "Ch06 teaching: KFold(shuffle=True) on "
    "np.arange(100) synthetic indices, plotted as fold bars to *demonstrate why shuffling "
    "destroys temporal structure* (the notebook's own comment). No model, no features. "
    "Signed 2026-07-11.",
    "10_text_feature_engineering/03_sentiment_evolution.py": "Ch10: stratified split of "
    "Financial PhraseBank *sentences* by sentiment label — i.i.d. documents, not a time "
    "series. Signed 2026-07-11.",
    "10_text_feature_engineering/04_bert_finetuning.py": "Ch10: stratified train/val/test "
    "split of labeled documents for BERT fine-tuning — i.i.d. documents. Signed 2026-07-11.",
    "10_text_feature_engineering/05_financial_ner_finetuning.py": "Ch10: HF-datasets "
    "train_test_split of the NER corpus — i.i.d. sentences/tokens. Signed 2026-07-11.",
}

# 待办项：已知的 UN-AUDITED 出现项，等待该章节 Gate-0 检查；NOT approvals（不是批准）。
RANDOM_SPLIT_PENDING: dict[str, str] = {
    "23_knowledge_graphs/06_gnn_feature_engineering.py": "Ch23, UN-AUDITED: KFold(shuffle="
    "True) in GNN feature engineering. Resolve at the Ch23 Gate-0 pass. NOT approved.",
}


def _has_random_split(tree: ast.AST) -> bool:
    """若笔记本调用随机/打乱切分器并绕过已批准的交叉验证流程，则返回 True。"""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = None
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name in _RANDOM_SPLITTERS:
            return True
        if name in _KFOLD_SPLITTERS and any(
            kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            return True
    return False


def test_no_hand_rolled_random_time_split() -> None:
    """时序笔记本必须通过 ``generate_cv_splits``（清除+隔离）进行切分，不能使用随机/打乱切分器。真正 i.i.d. 的用途可在提供理由后列入 allowlist。"""
    live: set[str] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        if _has_random_split(tree):
            live.add(_rel(nb))
    _assert_ratchet("random/shuffled-split", live, RANDOM_SPLIT_ALLOWLIST, RANDOM_SPLIT_PENDING)


# --------------------------------------------------------------------------- #
# 检测器：面向未来的填充/居中窗口（分类体系此前遗漏的一类泄漏）
#
# ``bfill``/向后填充、``rolling(center=True)`` 以及向后/双向插值都会将*未来*值填入*过去*行。在金融时序特征代码中，这些操作几乎从不合理（居中平滑可用于事后图表，但不能用作模型输入）。该检测器精确率高，allowlist 很小，适合纳入棘轮检查。
# --------------------------------------------------------------------------- #

FUTURE_FILL_ALLOWLIST: dict[tuple[str, str], str] = {}

# 待办项：已知的 UN-AUDITED 出现项，等待该章节 Gate-0 检查；NOT approvals（不是批准）。
# 自 2026-07-31 起为空。此前两项都是 Ch17 中的 `bfill`，暂列为未审计，等待 Ch17 检查；#428 经审查的版本替换了这两个笔记本，现已都改为向前填充，因此这些用法已消失，棘轮自身的失效条目检查也要求同步删除对应行。该 PR 合入后，清单一直未更新，导致此测试在 `main` 上报错。
FUTURE_FILL_PENDING: dict[tuple[str, str], str] = {}


def _future_fill_occurrences(tree: ast.AST) -> set[tuple[str, str]]:
    """面向未来的填充/居中窗口用法（op-label）。返回的键不含相对路径。"""
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        method = node.func.attr
        if method in ("bfill", "backfill"):
            found.add(("", "bfill"))
        elif method == "fillna":
            for kw in node.keywords:
                if (
                    kw.arg == "method"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in ("bfill", "backfill")
                ):
                    found.add(("", "fillna_bfill"))
        elif method == "rolling":
            for kw in node.keywords:
                if (
                    kw.arg == "center"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    found.add(("", "rolling_center"))
        elif method == "interpolate":
            for kw in node.keywords:
                if (
                    kw.arg == "limit_direction"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in ("backward", "both")
                ):
                    found.add(("", "interpolate_backward"))
    return found


def test_no_future_aware_fill_or_centered_window() -> None:
    """笔记本中不得使用向后填充/居中窗口，除非已列入 allowlist（事后绘图或静态序列填充）或未审计待办项。"""
    live: set[tuple[str, str]] = set()
    for nb in _notebooks():
        try:
            tree = ast.parse(nb.read_text())
        except SyntaxError as exc:  # pragma: no cover
            raise AssertionError(f"{_rel(nb)}: could not parse ({exc})") from exc
        rel = _rel(nb)
        for _, op in _future_fill_occurrences(tree):
            live.add((rel, op))
    _assert_ratchet("future-aware-fill", live, FUTURE_FILL_ALLOWLIST, FUTURE_FILL_PENDING)

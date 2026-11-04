"""rung pin 只定义一处，且每个 pin 的选择结果都必须与其镜像 keys 完全一致。

`18_strategy_analysis` 会自行构造 cohort 和 paired-metric 输入，而不依赖 `20_strategy_synthesis`，因此过去同一个固定选择被写了两遍：
一处是章节使用的 `_CLUSTER_RUNG_RESTRICTIONS`，另一处是案例研究笔记本使用的 `RUNG_PINS`。两处都会写入 `backtest_paired_metrics`。
同一选择存在两份定义时可能静默偏离，而且输出中看不出来——错误的 pin 不会失败，只会选择另一个 carrier，并以同样的确信程度报告结果。

此文件过去会解析章节中的字面值并与另一处比较，以固定这种重复。现在章节会导入 `RUNG_PINS`，所以测试改为确认导入仍然存在，且没有
重新引入相竞争的字面定义。这比以前更严格：旧版本只能在有人引入偏差后才发现。

truth table 仍然保留，因为 pin 的另一半仍以无法通过 import 消除的形式重复存在：每个条目都同时包含给 SQL 路径使用的普通
`universe_filter` / `exit_at_max_days` / `label` 值（这些路径无法接收 polars 表达式），以及表达式本身。两部分可能不一致，
因此应比较实际选择结果，而不是只检查定义内容。
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.paired_metrics import RUNG_PINS

CH20 = Path(__file__).resolve().parents[1] / "20_strategy_synthesis" / "01_aggregate_synthesis.py"


def test_chapter_20_imports_the_pins_rather_than_restating_them() -> None:
    source = CH20.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(CH20))

    imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "case_studies.utils.paired_metrics"
        and any(alias.name == "RUNG_PINS" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported, (
        f"{CH20.name} no longer imports RUNG_PINS from paired_metrics. If it has gone back to "
        "defining its own table, the two will drift and each will overwrite the other's "
        "backtest_paired_metrics rows with a differently-selected lineage."
    )

    # 导入后再赋一个同名变量，仍是同一类重复定义。
    rival = [
        node
        for node in tree.body
        if (isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "RUNG_PINS")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "RUNG_PINS" for t in node.targets)
        )
    ]
    assert not rival, f"{CH20.name} imports RUNG_PINS and then reassigns it"


# 涵盖 pin 能够区分的所有组合。`exit_at_max_days` 同时包含 null 和具体值，因为 sp500_options 的 pin 会检查它是否为空；
# `universe_filter` 包含两个被固定的值，以及 rung-1 和 rung-2 共同使用的 "full"；`label` 用于区分 nasdaq 成本可行 sweep 涵盖的四个标签。
# 这里也包含 `family`，因为若某个 pin 按其标量部分无法表达的列进行筛选，下方的 superset 检查必须能够发现。
_TRUTH_TABLE = pl.DataFrame(
    [
        {"universe_filter": uf, "family": fam, "exit_at_max_days": exit_days, "label": label}
        for uf in ("full", "liquid", "cost_feasible", None)
        for fam in ("ensemble", "linear", None)
        for exit_days in (None, 5)
        for label in ("fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m", "ret_to_expiry", None)
    ],
    schema={
        "universe_filter": pl.String,
        "family": pl.String,
        "exit_at_max_days": pl.Int64,
        "label": pl.String,
    },
)


@pytest.mark.parametrize("case_study", sorted(RUNG_PINS))
def test_the_predicate_agrees_with_its_scalar_mirror(case_study: str) -> None:
    """表达式和旁边的普通值必须选择相同的行。

    比较它们引用的列或包含的字面值，无法发现 predicate 选择了相反集合的情况；因此，本测试会在 pin 能区分的所有组合上分别执行两者，
    再比较结果。它要捕获的是 pin 声明了某个 key，却在其中漏掉了该 key；此问题曾真实发生：nasdaq 的 predicate 匹配了三个标签，
    而其标量部分只指定一个。
    """
    pin = RUNG_PINS[case_study]

    # 只检查 predicate 实际约束的列。标量 key 若指向 predicate 忽略的列，并不代表两者不一致：对 predicate 明确要求为空的
    # sp500_options，`exit_at_max_days: None` 表示“必须为空”；对没有到期日的 nasdaq100 股票，它则表示“不适用”。字典无法区分这两种情况，
    # 因此由 predicate 决定哪些列属于范围，镜像只在这些列上接受检查。
    constrained = set(pin["predicate"].meta.root_names())

    mirror = pl.lit(True)
    if "universe_filter" in constrained and "universe_filter" in pin:
        mirror = mirror & (pl.col("universe_filter") == pin["universe_filter"])
    if "label" in constrained and "label" in pin:
        mirror = mirror & (pl.col("label") == pin["label"])
    if "exit_at_max_days" in constrained and pin.get("exit_at_max_days", "unset") is None:
        mirror = mirror & pl.col("exit_at_max_days").is_null()

    by_predicate = _TRUTH_TABLE.select(pin["predicate"].alias("hit"))["hit"]
    by_mirror = _TRUTH_TABLE.select(mirror.alias("hit"))["hit"]

    # predicate 可以比镜像表达得更窄，因此镜像必须是 superset，不能反过来。当前没有 pin 使用这一余地：nasdaq 过去使用的
    # `family` 条件曾是唯一一个这样的例子，但它已经移除。
    escaped = _TRUTH_TABLE.filter(by_predicate.fill_null(False) & ~by_mirror.fill_null(False))
    assert escaped.is_empty(), (
        f"{case_study}: the predicate selects rows its scalar half excludes\n{escaped}"
    )
    assert by_predicate.fill_null(False).any(), (
        f"{case_study}: the pin matches no row in the truth table, so the check above is vacuous"
    )
    # 镜像本身也不能是空约束：若 pin 的标量部分什么都不限制，superset 检查就会对任何 predicate 都通过。
    assert not by_mirror.fill_null(False).all(), (
        f"{case_study}: the scalar half excludes no row, so it constrains nothing"
    )

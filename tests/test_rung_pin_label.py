"""nasdaq 的 rank-1 阶梯固定项声明了一个 label，而且该 label 与案例研究声明的一致。

该固定项将范围限制在成本可行总体内，而该总体涵盖全部四个已声明标签。若没有 label 条件，`ORDER BY sharpe DESC LIMIT 1` 会在它们中选取；
2026-09-14 若如此运行，就会以 +2.416 选中 `fwd_dir_15m`，而 primary label 的最佳值只有 +2.300——rank-1 阶梯会因此落到本案例研究
并未重点呈现的标签上，输出中却没有任何说明。

该条件过去还有一个更具体的必要性：固定项也指定了 `family == "ensemble"`；`14_backtest` 会为每个标签登记一个 ensemble，因此当时匹配的三行是
+0.566（`fwd_ret_15m`）、+0.215（`fwd_ret_5m`）和 -0.268（`fwd_ret_60m`）。family 条件已移除，因此 label 现在要在整个成本可行 sweep
中进行区分，而非只在三个 ensemble 中选择；它决定的差距也从 0.351 变为 0.116 Sharpe。

这里断言两件事，其中第二件若没有测试最容易随时间失效：固定项必须包含 label，而且该 label 必须等于
`config/setup.yaml::labels.primary`。若将固定值直接写在它必须匹配的声明旁边，声明变更时固定值就可能漂移。
"""

from __future__ import annotations

import polars as pl
import pytest
import yaml

from case_studies.utils.paired_metrics import RUNG_PINS
from utils.paths import get_case_study_dir

PINNED_WITH_A_LABEL = ("nasdaq100_microstructure",)


def declared_primary_label(case_study: str) -> str:
    setup = yaml.safe_load((get_case_study_dir(case_study) / "config" / "setup.yaml").read_text())
    return setup["labels"]["primary"]


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_pin_names_a_label(case_study):
    pin = RUNG_PINS[case_study]
    assert "label" in pin, (
        f"{case_study}'s rung pin has no label, so one ensemble per label matches it and the "
        "sort decides which anchors the rank-1 rung"
    )


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_pinned_label_is_the_declared_primary(case_study):
    assert RUNG_PINS[case_study]["label"] == declared_primary_label(case_study)


@pytest.mark.parametrize("case_study", PINNED_WITH_A_LABEL)
def test_the_predicate_and_its_mirror_agree(case_study):
    """polars predicate 和旁边列出的普通 keys 必须选出相同内容。

    这些 keys 供无法接收表达式的 SQL 路径使用；若只修正 predicate 而不同步修改它的镜像，就会在同一名称下产生两种选择结果。
    对每个 label 含一行的 frame 应用 predicate 时，必须恰好保留镜像所指定的那一行。
    """
    pin = RUNG_PINS[case_study]
    # 不同行的 family 不同；如果 predicate 仍按某个 family 缩小范围，保留行数就会少于镜像指定的行数，
    # 而不会像 family 全都相同的 frame 那样让测试通过。
    frame = pl.DataFrame(
        {
            "label": ["fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m", "fwd_dir_15m"],
            "family": ["ensemble", "deep_learning", "gbm", "gbm"],
            "universe_filter": [pin["universe_filter"]] * 4,
            "exit_at_max_days": [None] * 4,
        }
    )
    kept = frame.filter(pin["predicate"])
    assert kept.height == 1, f"the predicate matched {kept.height} of 4 labels, not 1"
    assert kept["label"][0] == pin["label"]

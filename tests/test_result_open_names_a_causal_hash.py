"""注册表中已存在的 causal hash，不能被报告为“unknown”。

`Result.open` 会查询 `training_runs`、`prediction_sets` 和 `backtest_runs`，随后引发 `KeyError: Unknown result hash`。同一注册表文件中的
causal 运行则存放在 `causal_runs`，因此会话在检查某哈希是否可以迁移时，被告知该行不存在——尽管它就在同一个数据库中。这个答案会让人
偏离事实，而且后果重要：`migrate_equivalent_training_identity` 也不会查找 causal 行，所以准确答案应是“它确实存在，之后会重新拟合”。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from case_studies.research.results import Result
from case_studies.utils.registry.registration import register_causal_run

SPEC = '{"family":"causal_dml","identity_version":3}'


def _register(case_dir, causal_hash: str) -> None:
    register_causal_run(
        "test_case",
        causal_hash,
        label="fwd_ret_5d",
        treatment="ivrv_spread",
        confounders_json='["rv_20"]',
        embargo=10,
        n_folds=5,
        n_obs=100,
        dml_effect=-0.02,
        dml_se_hac=0.02,
        p_value_hac=0.25,
        naive_effect=-0.02,
        confounding_bias_pct=-0.5,
        refutation_p=0.25,
        refutation_n_successful=10,
        spec_json=SPEC,
        notebook="12_causal_dml",
        started_at="first",
        elapsed_s=1.0,
        case_dir=case_dir,
    )


def _study(case_dir):
    return SimpleNamespace(
        root=case_dir,
        output_root=None,
        release_case_root=case_dir,
        read_only=False,
        case_study="test_case",
    )


def test_a_causal_hash_is_named_rather_than_called_unknown(tmp_path) -> None:
    case_dir = tmp_path / "test_case"
    _register(case_dir, "ca6a93f0d776")

    with pytest.raises(KeyError) as excinfo:
        Result.open(_study(case_dir), "ca6a93f0d776")

    message = str(excinfo.value)
    assert "Unknown result hash" not in message
    assert "causal run" in message
    # 读者需要知道哪个调用能够完成工作，而不只是知道当前调用做不到。
    assert "CausalResult.open" in message
    # 以及由此产生的成本；这正是错误答案代价高昂的原因。
    assert "migrate_equivalent_training_identity" in message


def test_a_hash_in_no_table_is_still_unknown(tmp_path) -> None:
    """因果检查不能把所有查找失败都认作 causal 结果。"""
    case_dir = tmp_path / "test_case"
    _register(case_dir, "ca6a93f0d776")

    with pytest.raises(KeyError, match="Unknown result hash"):
        Result.open(_study(case_dir), "deadbeefdead")


def test_a_registry_with_no_causal_table_is_still_unknown(tmp_path) -> None:
    """在任何 causal 运行产生前创建的 release 没有 `causal_runs` 表；在 SELECT 中引用不存在的表会报错，而不会返回空结果。"""
    case_dir = tmp_path / "test_case"
    (case_dir / "run_log").mkdir(parents=True)
    import sqlite3

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute("CREATE TABLE training_runs (training_hash TEXT)")

    with pytest.raises(KeyError, match="Unknown result hash"):
        Result.open(_study(case_dir), "deadbeefdead")

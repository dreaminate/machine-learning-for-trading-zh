"""无论是否附带摘要 sidecar，标签身份都由其取值决定。

没有 sidecar 时，`LabelCatalog.get` 会对制品的*字节*计算摘要；有 sidecar 时则对其*取值*计算摘要。所有生产标签都附带 sidecar；而在 sidecar 引入之前编写的 CI 夹具没有。因此，同一数据会得到不同身份；没有 sidecar 时，parquet 默认设置一旦变化还会进一步造成身份分叉。容器文件的整体摘要并不等同于其内容的身份。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from case_studies.research.labels import LabelCatalog
from case_studies.research.workspace import Study
from case_studies.utils.artifact_digest import value_digest

LABEL = "fwd_ret_21d"


def _case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / "release" / "case_studies" / "etfs"
    (case_dir / "run_log").mkdir(parents=True)
    (case_dir / "run_log" / "registry.db").write_bytes(b"")
    (case_dir / "config").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        "labels:\n"
        f"  primary: {LABEL}\n"
        "  buffer: 2D\n"
        f"  horizons: {{{LABEL}: 2D}}\n"
        "evaluation:\n"
        "  n_splits: 2\n"
        "  train_size: 4D\n"
        "  val_size: 2D\n"
        "  holdout_start: '2024-01-11'\n"
        "  holdout_end: '2024-01-12'\n"
        "  calendar: crypto\n"
    )
    (case_dir / "labels").mkdir()
    return case_dir


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB"] * 50,
            "timestamp": list(range(100)),
            LABEL: [i / 7 for i in range(100)],
        }
    )


@pytest.fixture(autouse=True)
def _no_output_redirect(monkeypatch):
    """此文件写入自己的 ``tmp_path``，因此不得使用已设定的输出根目录。

    ``monkeypatch.delenv`` 会在测试期间移除该环境变量，并在之后恢复原值。若改为在 teardown 时弹出该变量，就会导致工作进程的后续部分也无法使用它，因为 ``seeded_output_dir`` 的作用域为 session，且只会设置一次该变量。
    """
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    yield


def _digest_for(case_dir: Path, **write_kwargs) -> str:
    _frame().write_parquet(case_dir / "labels" / f"{LABEL}.parquet", **write_kwargs)
    study = Study.at(case_dir, case_study="etfs")
    return LabelCatalog(study).get(LABEL).digest


def test_the_same_values_under_two_codecs_have_one_identity(tmp_path: Path) -> None:
    """重复写入会产生相同字节，因此只有设置变化或升级才会造成差异。"""
    default = _digest_for(_case_dir(tmp_path / "a"))
    lz4 = _digest_for(_case_dir(tmp_path / "b"), compression="lz4")
    row_groups = _digest_for(_case_dir(tmp_path / "c"), row_group_size=10)

    assert default == lz4 == row_groups


def test_the_identity_is_the_value_digest_the_sidecar_would_have_carried(
    tmp_path: Path,
) -> None:
    assert _digest_for(_case_dir(tmp_path)) == value_digest(_frame())

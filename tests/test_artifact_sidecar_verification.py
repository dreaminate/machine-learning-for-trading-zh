"""摘要 sidecar 开始具备读取端。

`artifact_digest.py` 会在每个产物旁写入 `<artifact>.digest.json`，而它自己的 docstring 曾表示链路到此为止：“It is a record, not propagation.
Nothing downstream reads these sidecars today.” Registry 只记录特征集名称，不记录特征值摘要，因此，基于修正后特征训练的模型与基于被其替换的泄漏版本训练的模型会得到相同的 training_hash。
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.artifact_digest import value_digest, write_artifact
from utils.modeling import verify_artifact_sidecars


def _artifact(tmp_path: Path, name: str = "financial", values=(1.0, 2.0, 3.0)) -> Path:
    frame = pl.DataFrame(
        {"timestamp": [1, 2, 3], "symbol": ["A", "B", "C"], "feature": list(values)}
    )
    path = tmp_path / f"{name}.parquet"
    write_artifact(frame, path, keys=["timestamp", "symbol"], written_by="test")
    return path


def test_an_artifact_matching_its_sidecar_verifies(tmp_path: Path) -> None:
    path = _artifact(tmp_path)
    assert verify_artifact_sidecars({"financial": path}) == {
        "financial": value_digest(pl.read_parquet(path))
    }


def test_a_changed_feature_value_is_caught(tmp_path: Path) -> None:
    """这个问题指的就是：值发生变化，sidecar 却没有变化。"""
    path = _artifact(tmp_path)
    pl.DataFrame(
        {"timestamp": [1, 2, 3], "symbol": ["A", "B", "C"], "feature": [9.0, 9.0, 9.0]}
    ).write_parquet(path)

    with pytest.raises(ValueError, match="hashes .*, its sidecar records"):
        verify_artifact_sidecars({"financial": path})


def test_an_artifact_with_no_sidecar_is_refused(tmp_path: Path) -> None:
    """如果产物的生产者没有记录摘要，就无法判断它与已变更的产物有何区别。"""
    bare = tmp_path / "model_based.parquet"
    pl.DataFrame({"timestamp": [1], "symbol": ["A"], "f": [1.0]}).write_parquet(bare)

    with pytest.raises(ValueError, match="no digest sidecar"):
        verify_artifact_sidecars({"model_based": bare})


def test_a_sidecar_recording_no_digest_is_refused(tmp_path: Path) -> None:
    path = _artifact(tmp_path)
    side = Path(f"{path}.digest.json")
    side.write_text(json.dumps({"n_rows": 3}))

    with pytest.raises(ValueError, match="records no digest"):
        verify_artifact_sidecars({"financial": path})


def test_an_unreadable_sidecar_is_refused(tmp_path: Path) -> None:
    path = _artifact(tmp_path)
    Path(f"{path}.digest.json").write_text("{not json")

    with pytest.raises(ValueError, match="unreadable"):
        verify_artifact_sidecars({"financial": path})


def test_a_missing_sidecar_is_skipped_when_presence_is_not_required(tmp_path: Path) -> None:
    """CI fixture 早于 sidecar，因此在普通加载中，缺少 sidecar 不应导致失败。

    跳过的产物不会出现在返回映射中，而不是以 null 值保留其中；因此，将这些结果传入训练规格的调用方记录的是已验证的内容，而非主动略过的内容。
    """
    good = _artifact(tmp_path, "financial")
    bare = tmp_path / "model_based.parquet"
    pl.DataFrame({"timestamp": [1], "symbol": ["A"], "f": [1.0]}).write_parquet(bare)

    verified = verify_artifact_sidecars(
        {"financial": good, "model_based": bare}, require_sidecar=False
    )
    assert verified == {"financial": value_digest(pl.read_parquet(good))}


def test_a_disagreeing_sidecar_is_refused_even_when_presence_is_not_required(
    tmp_path: Path,
) -> None:
    """缺失与不一致提供的证据不同，只有缺失可以忽略。

    这个问题指的就是这种情况；普通加载时也必须对此报错：值发生了变化，记录却没有随之变化。
    """
    path = _artifact(tmp_path)
    pl.DataFrame(
        {"timestamp": [1, 2, 3], "symbol": ["A", "B", "C"], "feature": [9.0, 9.0, 9.0]}
    ).write_parquet(path)

    with pytest.raises(ValueError, match="hashes .*, its sidecar records"):
        verify_artifact_sidecars({"financial": path}, require_sidecar=False)


def test_every_failing_artifact_is_named_not_just_the_first(tmp_path: Path) -> None:
    """一次运行中有两个过期输入时，应报告这两个输入，以便一次处理就能修复两处。"""
    good = _artifact(tmp_path, "financial")
    stale = _artifact(tmp_path, "label")
    pl.DataFrame({"timestamp": [1], "symbol": ["A"], "feature": [0.0]}).write_parquet(stale)
    bare = tmp_path / "model_based.parquet"
    pl.DataFrame({"timestamp": [1], "symbol": ["A"], "f": [1.0]}).write_parquet(bare)

    with pytest.raises(ValueError) as excinfo:
        verify_artifact_sidecars({"financial": good, "label": stale, "model_based": bare})
    message = str(excinfo.value)
    assert "label:" in message and "model_based:" in message and "financial:" not in message


def _tiny_case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, stale: bool):
    """一个案例研究，其中 `financial.parquet` 的 sidecar 与文件内容可能一致，也可能不一致。"""
    from datetime import datetime

    import utils.modeling as modeling

    case_dir = tmp_path / "cs"
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()
    (case_dir / "config" / "setup.yaml").write_text("labels:\n  primary: primary\n  buffer: 1D\n")

    days = pl.datetime_range(datetime(2020, 1, 1), datetime(2020, 3, 1), "1d", eager=True).dt.date()
    keys = {"timestamp": days, "symbol": ["AAA"] * len(days)}
    write_artifact(
        pl.DataFrame({**keys, "primary": [0.1] * len(days)}),
        case_dir / "labels" / "primary.parquet",
        keys=["timestamp", "symbol"],
        written_by="test",
    )
    features = case_dir / "features" / "financial.parquet"
    write_artifact(
        pl.DataFrame({**keys, "feature": [1.0] * len(days)}),
        features,
        keys=["timestamp", "symbol"],
        written_by="test",
    )
    if stale:
        # 值发生了变化，旁边的 sidecar 却没有变化，这正是缺陷所在。
        pl.DataFrame({**keys, "feature": [9.0] * len(days)}).write_parquet(features)

    splits = [
        {
            "fold": 0,
            "train_start": days[0],
            "train_end": days[20],
            "val_start": days[25],
            "val_end": days[-1],
        }
    ]
    monkeypatch.setattr(modeling, "get_case_study_dir", lambda _case_id: case_dir)
    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling, "resolve_storage_path", lambda _case_id, _spec, fallback: case_dir / fallback
    )
    monkeypatch.setattr(modeling, "resolve_label_buffer", lambda *_args: "1D")
    monkeypatch.setattr(modeling, "resolve_label_horizon", lambda *_args: "1D")
    monkeypatch.setattr(modeling, "generate_cv_splits", lambda *_a, **_k: splits)
    monkeypatch.setattr(modeling, "make_wf_config", lambda *_args, **_kwargs: None)
    return modeling


def test_the_loader_refuses_a_stale_sidecar_under_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """如果没有这项测试，即使生产调用路径完全未接入，该辅助函数的测试仍会通过。

    本文件中的其他测试都会直接调用 `verify_artifact_sidecars`，因此，若删除 `load_modeling_dataset` 中的调用，这些测试仍会全部通过，缺陷也会重新出现。删除该调用后，本测试会失败。
    """
    modeling = _tiny_case_study(tmp_path, monkeypatch, stale=True)

    with pytest.raises(ValueError, match="hashes .*, its sidecar records"):
        modeling.load_modeling_dataset("cs", "primary", verify_input_digests=True)


def test_the_loader_is_silent_about_digests_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证内容摘要需要重新读取并重新计算整个产物的摘要。

    这就是该标志存在却默认关闭的原因：每次加载都要读取数 GB 的数据，并对每一行的摘要排序；而只有重新生成产物才会造成它要捕捉的状态。由 `scripts/verify_artifact_sidecars.py` 一次性对所有产物执行验证，成本只需承担一次。
    """
    modeling = _tiny_case_study(tmp_path, monkeypatch, stale=True)

    assert modeling.load_modeling_dataset("cs", "primary").label_col == "primary"


def test_the_loader_accepts_an_artifact_that_matches_its_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modeling = _tiny_case_study(tmp_path, monkeypatch, stale=False)

    assert modeling.load_modeling_dataset("cs", "primary", verify_input_digests=True).label_col == (
        "primary"
    )


def test_the_cheap_check_catches_an_artifact_whose_row_count_moved(tmp_path: Path) -> None:
    """`write_artifact` 会先写入 parquet，因此发生崩溃时会留下新数据和旧记录。

    行数取自 parquet 元数据，因此无需读取任何列，可以在每次加载时执行。
    """
    path = _artifact(tmp_path)
    pl.DataFrame({"timestamp": [1], "symbol": ["A"], "feature": [1.0]}).write_parquet(path)

    with pytest.raises(ValueError, match="holds 1 rows, its sidecar records 3"):
        verify_artifact_sidecars({"financial": path}, values=False)


def test_the_cheap_check_does_not_see_a_value_change_at_the_same_row_count(
    tmp_path: Path,
) -> None:
    """这里明确写出，而不是留作隐含行为：`values=True` 就是为此而设。"""
    path = _artifact(tmp_path)
    pl.DataFrame(
        {"timestamp": [1, 2, 3], "symbol": ["A", "B", "C"], "feature": [9.0, 9.0, 9.0]}
    ).write_parquet(path)

    assert verify_artifact_sidecars({"financial": path}, values=False) == {}
    with pytest.raises(ValueError, match="hashes .*, its sidecar records"):
        verify_artifact_sidecars({"financial": path})


def test_the_loader_catches_a_truncated_artifact_without_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认加载并非对所有问题都静默处理，只对值的变化保持静默。"""
    modeling = _tiny_case_study(tmp_path, monkeypatch, stale=False)
    features = tmp_path / "cs" / "features" / "financial.parquet"
    pl.read_parquet(features).head(3).write_parquet(features)

    with pytest.raises(ValueError, match="holds 3 rows, its sidecar records"):
        modeling.load_modeling_dataset("cs", "primary")

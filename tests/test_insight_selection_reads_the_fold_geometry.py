"""折编号取自候选项，因为任何规格结构都没有声明这些编号。

``select_rank1`` 只会对覆盖所有已声明折的候选项进行排名，这一点是正确的：只在较少折上评分的配置使用了更容易的样本，不能与完整候选项进行排名。问题出在折 *编号* 的来源上。所有调用方都传入了 ``range(n_folds)``，而现有规格结构都没有提供折编号列表：identity v3 在 ``computation.expected_prediction_keys`` 下嵌套了折数，v2 结构则将 ``n_folds`` 放在顶层，但二者都没有说明实际使用了哪些折。

``us_equities_panel/deep_learning/fwd_ret_5d`` 声明了四折，其全部 30 个预测集报告的折编号都是 0、5、10 和 15，这是更宽折结构中步长为 5 的一个子样本。所有候选项都未通过身份比较，可选列表因此为空；``13_dl_time_series/12_case_study_insights`` 随即因“没有有限候选项覆盖所有已声明折”而停止执行。此前，在该案例研究尚无深度学习记录可供选择时，这本笔记本一直可以正常执行。

此处的门控仍履行原有职责：从达到已声明折数的候选项中读取折编号，因此仍会拒绝折数不足的候选项；若两个完整几何结构不一致，也会因不可比较而拒绝，而不会按多数结果裁定。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.cv_window import IntradayFoldBoundaryError
from case_studies.utils.insight_chapter import (
    IncomparableFoldGeometryError,
    RegistrySelectionError,
    canonical_fold_ids,
    collect_checkpoint_fold_trajectories,
    collect_grid_per_cs,
    collect_multi_label_per_cs,
    collect_rank1_per_cs,
    resolve_expected_fold_ids,
)
from case_studies.utils.registry import (
    register_fold_metrics,
    register_prediction_set,
    register_training_run,
)

LABEL = "fwd_ret_5d"
STRIDE_FIVE = (0, 5, 10, 15)


def _register(case_dir: Path, config_name: str, daily_ic: float, fold_ids: tuple[int, ...]) -> str:
    """一个候选项报告的 `fold_ids` 与声明的四折完全相符。"""
    training_hash = register_training_run(
        "test",
        {
            "family": "deep_learning",
            "label": LABEL,
            "config_name": config_name,
            "params": {},
            "seed": 42,
            "n_folds": 4,
        },
        case_dir=case_dir,
    )
    prediction_hash = register_prediction_set(
        "test",
        training_hash,
        checkpoint_value=5,
        checkpoint_kind="epoch",
        split="validation",
        metrics={
            "ic_mean": daily_ic,
            "ic_mean_daily": daily_ic,
            "ic_std": 0.01,
            "ic_n_days": 100,
            "ic_se_hac": 0.02,
            "ic_ci_lo": daily_ic - 0.04,
            "ic_ci_hi": daily_ic + 0.04,
            "ic_t_hac": daily_ic / 0.02,
            "ic_p_hac": 0.01,
            "ic_hac_lag": 1,
        },
        case_dir=case_dir,
    )
    register_fold_metrics(
        "test",
        prediction_hash,
        {fold_id: {"ic": daily_ic} for fold_id in fold_ids},
        case_dir=case_dir,
    )
    return prediction_hash


def _register_without_metrics(case_dir: Path, config_name: str, fold_ids: tuple[int, ...]) -> str:
    """预测集包含折指标，但没有 `prediction_metrics` 行。

    `register_prediction_set` 可以传入 `metrics=None`，而两张表由不同调用分别写入，因此注册表本身就可能处于这种状态：运行中断在已写入各折指标之后，或预测集仅登记了预测结果。
    """
    training_hash = register_training_run(
        "test",
        {
            "family": "deep_learning",
            "label": LABEL,
            "config_name": config_name,
            "params": {},
            "seed": 42,
            "n_folds": 4,
        },
        case_dir=case_dir,
    )
    prediction_hash = register_prediction_set(
        "test",
        training_hash,
        checkpoint_value=5,
        checkpoint_kind="epoch",
        split="validation",
        case_dir=case_dir,
    )
    register_fold_metrics(
        "test",
        prediction_hash,
        {fold_id: {"ic": 0.05} for fold_id in fold_ids},
        case_dir=case_dir,
    )
    return prediction_hash


def _publish(case_dir: Path, members: list[str]) -> None:
    """只有一个现行总体，因此替代关系筛选会保留所有成员。"""
    snapshot = {
        "schema_version": 1,
        "name": "test-deep_learning-validation-v1",
        "member_kind": "prediction",
        "members": members,
        "supersedes": None,
    }
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO official_populations "
            "(population_hash, name, member_kind, snapshot_json, supersedes_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "pop000000000a",
                snapshot["name"],
                "prediction",
                json.dumps(snapshot),
                None,
                "2026-01-01T00:00:00+00:00",
            ),
        )


@pytest.fixture(autouse=True)
def _clear_canonical_fold_cache():
    """`canonical_fold_ids` 会以（案例研究、标签）为键进行 lru 缓存。

    都会为相同的 "test"/fwd_ret_5d 组合声明不同网格；未设置测试替身的测试会缓存 None。进入和退出时都清理该缓存，避免泄漏到随后运行、且使用相同组合的 `test_insight_selection_reads_the_live_generation.py`。
    """
    canonical_fold_ids.cache_clear()
    yield
    canonical_fold_ids.cache_clear()


@pytest.fixture
def selects_from(monkeypatch):
    """使用一个临时注册表测试 `collect_rank1_per_cs(["test"], "deep_learning")`。"""

    def _build(case_dir: Path, candidates: list[tuple[str, float, tuple[int, ...]]]):
        members = [
            _register(case_dir, config_name, daily_ic, fold_ids)
            for config_name, daily_ic, fold_ids in candidates
        ]
        _publish(case_dir, members)
        monkeypatch.setattr(
            "case_studies.utils.insight_chapter.get_case_study_dir", lambda _: case_dir
        )
        monkeypatch.setattr(
            "case_studies.utils.insight_chapter._resolve_label", lambda *_a, **_k: LABEL
        )
        return members

    return _build


def test_a_stride_five_geometry_selects_instead_of_raising(tmp_path, selects_from) -> None:
    """us_equities_panel 案例：声明的四折编号为 0、5、10、15。"""
    _, winner = selects_from(
        tmp_path, [("nlinear", 0.02, STRIDE_FIVE), ("lstm_h64", 0.05, STRIDE_FIVE)]
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected.height == 1
    assert selected["prediction_hash"].to_list() == [winner]
    assert selected["config_name"].to_list() == ["lstm_h64"]


def test_a_short_candidate_is_still_refused(tmp_path, selects_from) -> None:
    """只对四折中的三折评分，使用的样本较容易；若允许其参与排名，它会在 IC 上胜出。"""
    complete, _short = selects_from(
        tmp_path, [("nlinear", 0.02, STRIDE_FIVE), ("lstm_h64", 0.40, (0, 5, 10))]
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected["prediction_hash"].to_list() == [complete]
    assert selected["ic_mean_daily"].to_list() == [0.02]


def test_two_full_length_geometries_are_refused_as_incomparable(tmp_path, selects_from) -> None:
    """两者都包含四折，但编号各不相同，不能互相作为对方的标准。"""
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE), ("lstm_h64", 0.05, (0, 1, 2, 3))])

    with pytest.raises(RegistrySelectionError) as raised:
        collect_rank1_per_cs(["test"], "deep_learning")

    message = str(raised.value)
    assert "disagree on which 4 folds" in message
    assert "(0, 1, 2, 3)" in message
    assert "(0, 5, 10, 15)" in message


def test_a_contiguous_geometry_is_unchanged(tmp_path, selects_from) -> None:
    _, winner = selects_from(
        tmp_path, [("nlinear", 0.02, (0, 1, 2, 3)), ("lstm_h64", 0.05, (0, 1, 2, 3))]
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected["prediction_hash"].to_list() == [winner]


def test_no_candidate_reaching_the_declared_count_is_named_as_such(tmp_path, selects_from) -> None:
    """所有候选项的折数都不足：这正是门控要报告的失败情况。"""
    selects_from(tmp_path, [("nlinear", 0.02, (0, 5)), ("lstm_h64", 0.05, (0, 5, 10))])

    with pytest.raises(RegistrySelectionError, match="no candidate reports all 4 declared folds"):
        collect_rank1_per_cs(["test"], "deep_learning")


def test_the_resolver_refuses_an_undeclared_fold_count() -> None:
    folds = pl.DataFrame({"prediction_hash": ["a", "a"], "fold_id": [0, 5]})
    with pytest.raises(RegistrySelectionError, match="n_folds is not declared"):
        resolve_expected_fold_ids(folds, 0)


def test_the_grid_refuses_a_disagreement_rather_than_shortening_itself(
    tmp_path, selects_from
) -> None:
    """全网格收集器会跳过无法排名的案例研究，因此原因会被隐藏。

    没有候选项达到已声明的折数，意味着该案例研究没有完整候选项，因此应将其排除。若两个完整的几何结构互相冲突，则表示注册表无法排名；若表格因此悄然漏掉案例研究，就不会向读者提供可采取行动的信息。
    """
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE), ("lstm_h64", 0.05, (0, 1, 2, 3))])

    with pytest.raises(IncomparableFoldGeometryError) as raised:
        collect_grid_per_cs(["test"], "deep_learning")

    # 网格会遍历九个案例研究，因此错误必须指出具体是哪一个。
    assert str(raised.value).startswith(f"test/deep_learning/{LABEL}: ")
    assert "disagree on which 4 folds" in str(raised.value)


def test_the_grid_still_skips_a_case_study_with_no_complete_candidate(
    tmp_path, selects_from
) -> None:
    selects_from(tmp_path, [("nlinear", 0.02, (0, 5)), ("lstm_h64", 0.05, (0, 5, 10))])

    assert collect_grid_per_cs(["test"], "deep_learning").is_empty()


def test_a_checkpoint_geometry_failure_names_the_case_study_and_run(tmp_path, monkeypatch) -> None:
    """`collect_checkpoint_fold_trajectories` 会遍历九个案例研究。"""
    training_hash = register_training_run(
        "test",
        {
            "family": "deep_learning",
            "label": LABEL,
            "config_name": "nlinear",
            "params": {},
            "seed": 42,
            "n_folds": 4,
        },
        case_dir=tmp_path,
    )
    for checkpoint, fold_ids in ((5, STRIDE_FIVE), (10, (0, 1, 2, 3))):
        prediction_hash = register_prediction_set(
            "test",
            training_hash,
            checkpoint_value=checkpoint,
            checkpoint_kind="epoch",
            split="validation",
            metrics={"ic_mean": 0.02, "ic_mean_daily": 0.02, "ic_std": 0.01},
            case_dir=tmp_path,
        )
        register_fold_metrics(
            "test",
            prediction_hash,
            {fold_id: {"ic": 0.02} for fold_id in fold_ids},
            case_dir=tmp_path,
        )
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    rank1 = pl.DataFrame(
        [
            {
                "case_study": "test",
                "short_name": "Test",
                "family": "deep_learning",
                "config_name": "nlinear",
                "label": LABEL,
                "training_hash": training_hash,
                "spec_json": json.dumps({"n_folds": 4}),
            }
        ]
    )

    with pytest.raises(RegistrySelectionError, match=f"test/{training_hash}: "):
        collect_checkpoint_fold_trajectories(rank1)


def _grid(monkeypatch, fold_ids):
    """将案例研究的规范建模网格设为 `fold_ids`，或设为不可用。"""

    def _boundaries(_case_study, _label):
        if fold_ids is None:
            raise IntradayFoldBoundaryError("fold boundary carries a time of day")
        return [{"fold": fold_id} for fold_id in fold_ids]

    monkeypatch.setattr("case_studies.utils.insight_chapter.modeling_fold_boundaries", _boundaries)


def test_a_subsampled_grid_is_selected_and_says_so(tmp_path, selects_from, monkeypatch) -> None:
    """现有的唯一情况：12_dl_weekly 对 us_equities_panel 的 16 个建模折中的 4 个进行了评分。

    组内仍然可比较，因为 30 个候选项都对相同四折进行了评分，因此选择结果有效。但不能将该行视为完整覆盖：编号是规范编号，而运行只声明了其选择的子样本大小，因此比较数量会变成自我参照，只有网格才能给出答案。

    三个收集器都需要断言这一点。这些列是供 `13_dl_time_series/12_case_study_insights` 的期限统计读取的；它会从 `collect_multi_label_per_cs` 读取这些列。因此，若只固定 `collect_rank1_per_cs` 的行为，笔记本失去该排除项时，测试套件仍会全部通过。
    """
    _grid(monkeypatch, range(16))
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE), ("lstm_h64", 0.05, STRIDE_FIVE)])

    collected = {
        "rank1": collect_rank1_per_cs(["test"], "deep_learning"),
        "multi_label": collect_multi_label_per_cs(["test"], "deep_learning", [LABEL]),
        "grid": collect_grid_per_cs(["test"], "deep_learning"),
    }
    for name, frame in collected.items():
        assert not frame.is_empty(), name
        for row in frame.iter_rows(named=True):
            assert row["n_folds_scored"] == 4, name
            assert row["n_folds_canonical"] == 16, name
            assert row["covers_fold_grid"] is False, name


def test_a_full_grid_is_marked_covered(tmp_path, selects_from, monkeypatch) -> None:
    _grid(monkeypatch, (0, 5, 10, 15))
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE)])

    row = collect_rank1_per_cs(["test"], "deep_learning").row(0, named=True)

    assert row["n_folds_scored"] == 4
    assert row["n_folds_canonical"] == 4
    assert row["covers_fold_grid"] is True


def test_a_missing_label_surface_is_null_rather_than_complete(
    tmp_path, selects_from, monkeypatch
) -> None:
    """读者数据包中只有磁盘上的 `run_log/`，没有 `labels/`。

    `case_studies/*/labels` 被 gitignore 排除，发布数据包也只包含注册表，因此 `modeling_fold_boundaries` 会直接返回 None，而非拒绝某个边界。这是第二种无法推导网格的情况，应与日内情形一样标记为“未测量”：所有单元格都返回空值时，读者不应看到统计表声称每个单元格都覆盖了网格。
    """
    monkeypatch.setattr(
        "case_studies.utils.insight_chapter.modeling_fold_boundaries",
        lambda _case_study, _label: None,
    )
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE)])

    row = collect_rank1_per_cs(["test"], "deep_learning").row(0, named=True)

    assert row["n_folds_scored"] == 4
    assert row["n_folds_canonical"] is None
    assert row["covers_fold_grid"] is None


def test_an_underivable_grid_is_null_rather_than_false(tmp_path, selects_from, monkeypatch) -> None:
    """日内案例研究的折边界包含一天中的具体时刻。

    “未测量”和“已测量但覆盖不足”是不同结果，调用方必须能区分；因此这些列应为空值，而不是 False。
    """
    _grid(monkeypatch, None)
    selects_from(tmp_path, [("nlinear", 0.02, STRIDE_FIVE)])

    row = collect_rank1_per_cs(["test"], "deep_learning").row(0, named=True)

    assert row["n_folds_scored"] == 4
    assert row["n_folds_canonical"] is None
    assert row["covers_fold_grid"] is None


def test_a_prediction_set_with_no_metrics_row_does_not_set_the_geometry(
    tmp_path, selects_from
) -> None:
    """几何结构的标准应来自有资格被选中的候选项。

    `_raw_primary_candidates` 会将 metrics frame 与 `prediction_metrics` 联接，但构建 folds frame 时不会联接。因此，包含折记录却没有 metrics 行的集合会进入解析器，但它没有排名资格。此处该集合报告的完整几何结构与两个真实候选项不同；在增加此限制前，这会触发 `IncomparableFoldGeometryError`，并因一个 `select_rank1` 不可能返回的行而中止整章。

    三个收集器都需要断言这一点。此修复的首个版本只在 `collect_rank1_per_cs` 内限制了数据帧，却让 `collect_grid_per_cs` 和 `collect_multi_label_per_cs` 继续从未限制的数据帧解析几何结构。于是选择阶段成功了，但笔记本随后在期限统计单元格中中止；问题看起来像是期限标签有误，而非存在多余的登记。因此应在共享构建器中实施此限制。
    """
    selects_from(tmp_path, [("nlinear", 0.05, STRIDE_FIVE), ("lstm", 0.02, STRIDE_FIVE)])
    _register_without_metrics(tmp_path, "interrupted", (1, 6, 11, 16))

    collected = {
        "rank1": collect_rank1_per_cs(["test"], "deep_learning"),
        "multi_label": collect_multi_label_per_cs(["test"], "deep_learning", [LABEL]),
        "grid": collect_grid_per_cs(["test"], "deep_learning"),
    }
    # 能执行到这里就已验证了大部分行为：若没有该限制，三个收集器都会因多余的几何结构触发 IncomparableFoldGeometryError。
    for name, frame in collected.items():
        assert not frame.is_empty(), name
        assert "interrupted" not in frame["config_name"].to_list(), name
        assert set(frame["n_folds_scored"].to_list()) == {4}, name
    # rank1 和期限统计会返回选中的行；网格则会返回所有候选项，因此两者的 config 断言不同。
    assert collected["rank1"]["config_name"].to_list() == ["nlinear"]
    assert collected["multi_label"]["config_name"].to_list() == ["nlinear"]
    assert sorted(collected["grid"]["config_name"].to_list()) == ["lstm", "nlinear"]


def test_a_metric_less_checkpoint_does_not_set_the_trajectory_geometry(
    tmp_path, monkeypatch
) -> None:
    """第四个解析器直接查询注册表，而非使用 `_raw_primary_candidates` 处理过的数据帧。

    `collect_checkpoint_fold_trajectories` 会在 `13_dl_time_series/12_case_study_insights` 中排名第一的配置选定后立即运行。因此，若此处几何结构未受保护，本章就会在修复点之后一个单元格处中止，并报告折几何结构不一致，而不是指出有多余登记。这里的检查点 10 有折记录却没有 metrics 行，并报告了两个真实检查点都不具备的几何结构。
    """
    training_hash = register_training_run(
        "test",
        {
            "family": "deep_learning",
            "label": LABEL,
            "config_name": "nlinear",
            "params": {},
            "seed": 42,
            "n_folds": 4,
        },
        case_dir=tmp_path,
    )
    for checkpoint in (5, 15):
        prediction_hash = register_prediction_set(
            "test",
            training_hash,
            checkpoint_value=checkpoint,
            checkpoint_kind="epoch",
            split="validation",
            metrics={"ic_mean": 0.02, "ic_mean_daily": 0.02, "ic_n_days": 100},
            case_dir=tmp_path,
        )
        register_fold_metrics(
            "test",
            prediction_hash,
            {fold_id: {"ic": 0.02} for fold_id in STRIDE_FIVE},
            case_dir=tmp_path,
        )
    ghost = register_prediction_set(
        "test",
        training_hash,
        checkpoint_value=10,
        checkpoint_kind="epoch",
        split="validation",
        case_dir=tmp_path,
    )
    register_fold_metrics(
        "test", ghost, {fold_id: {"ic": 0.9} for fold_id in (1, 6, 11, 16)}, case_dir=tmp_path
    )
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    rank1 = pl.DataFrame(
        [
            {
                "case_study": "test",
                "short_name": "Test",
                "family": "deep_learning",
                "config_name": "nlinear",
                "label": LABEL,
                "training_hash": training_hash,
                "spec_json": json.dumps({"n_folds": 4}),
            }
        ]
    )

    trajectories = collect_checkpoint_fold_trajectories(rank1)

    assert sorted(trajectories["checkpoint_value"].unique().to_list()) == [5, 15]

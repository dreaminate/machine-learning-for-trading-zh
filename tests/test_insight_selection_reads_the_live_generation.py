"""跨案例研究的洞察表必须对当前代次进行排名，而非对注册表中的历史代次排名。

注册表会保留每个代次，因为被替代记录本身就是证据；替代关系则记录在上一层的 ``official_populations`` 中。因此，若读取方将 ``training_runs`` 与 ``prediction_metrics`` 联接，就会同时看到已退役和当前记录，无法根据数值区分二者，因为仅重新声明输入的重拟合会留下逐位完全相同的指标。

基于这些记录进行排名并非无害错误。重新拟合某个代次，通常是因为它覆盖范围较短或较窄；较窄的样本更容易，因此过时记录容易排到排名的*前列*。2026-09-18 对 ``cme_futures`` 的测量显示：已退役的 ``deep_learning`` 代次覆盖了 38,262 个已声明（实体、交易时段）对中的 27,326 个，占 71.4%，其排名甚至超过替代它的完整重拟合结果。书中表 14.3 有两个单元格采用了已退役记录。

本测试覆盖这两张表背后的读取方，因为它们走的是不同查询路径：``insight_chapter._raw_primary_candidates``（第 12、13、14 章）以及 ``model_analysis.load_metrics_from_registry``（第 12、13、14 章的监督学习部分）。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.insight_chapter import (
    SYMMETRY_TABLE_SCHEMA,
    collect_rank1_per_cs,
    discover_symmetry_pairs,
)
from case_studies.utils.model_analysis import load_metrics_from_registry
from case_studies.utils.registry import (
    register_fold_metrics,
    register_prediction_set,
    register_training_run,
)

RETIRED_IC = 0.40  # 更容易、覆盖更短的代次：仅按得分就会胜出
LIVE_IC = 0.12


def _register(case_dir: Path, config_name: str, daily_ic: float, lineage: str) -> str:
    training_hash = register_training_run(
        "test",
        {
            "family": "deep_learning",
            "label": "fwd_ret_5d",
            "config_name": config_name,
            "params": {"input_lineage": lineage},
            "seed": 42,
            "n_folds": 2,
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
            "auc_mean_daily": 0.5 + daily_ic,
            "auc_se_hac": 0.01,
            "auc_ci_lo": 0.5 + daily_ic - 0.01,
            "auc_ci_hi": 0.5 + daily_ic + 0.01,
            "auc_n_days": 100,
        },
        case_dir=case_dir,
    )
    register_fold_metrics(
        "test",
        prediction_hash,
        {0: {"ic": daily_ic}, 1: {"ic": daily_ic}},
        case_dir=case_dir,
    )
    return prediction_hash


def _publish(
    case_dir: Path,
    population_hash: str,
    members: list[str],
    supersedes: str | None,
    name: str = "test-deep_learning-validation-v1",
):
    snapshot = {
        "schema_version": 1,
        "name": name,
        "member_kind": "prediction",
        "members": members,
        "supersedes": supersedes,
    }
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO official_populations "
            "(population_hash, name, member_kind, snapshot_json, supersedes_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                population_hash,
                snapshot["name"],
                "prediction",
                json.dumps(snapshot),
                supersedes,
                "2026-01-01T00:00:00+00:00",
            ),
        )


def _two_generations(case_dir: Path) -> tuple[str, str]:
    retired = _register(case_dir, "seq_model", RETIRED_IC, "narrow")
    live = _register(case_dir, "seq_model", LIVE_IC, "complete")
    _publish(case_dir, "pop000000000a", [retired], supersedes=None)
    _publish(case_dir, "pop000000000b", [live], supersedes="pop000000000a")
    return retired, live


def test_the_shared_metrics_loader_drops_a_retired_generation(tmp_path, monkeypatch) -> None:
    retired, live = _two_generations(tmp_path)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    metrics = load_metrics_from_registry("test", families=["deep_learning"])

    assert metrics["prediction_hash"].to_list() == [live]
    assert metrics.sort("ic_mean", descending=True)["ic_mean"][0] == LIVE_IC
    # 不应用过滤器时，已退役行会因得分较高而胜出，这正是要修复的问题。
    history = load_metrics_from_registry("test", families=["deep_learning"], include_retired=True)
    assert set(history["prediction_hash"].to_list()) == {retired, live}
    assert history.sort("ic_mean", descending=True)["prediction_hash"][0] == retired


def test_the_rank1_selector_drops_a_retired_generation(tmp_path, monkeypatch) -> None:
    retired, live = _two_generations(tmp_path)
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.insight_chapter._resolve_label", lambda *_args, **_kw: "fwd_ret_5d"
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected.height == 1
    assert selected["prediction_hash"].to_list() == [live]
    assert selected["ic_mean_daily"].to_list() == [LIVE_IC]
    assert retired not in selected["prediction_hash"].to_list()


def test_the_rank1_selector_drops_a_refit_a_stale_case_wide_snapshot_still_lists(
    tmp_path, monkeypatch
) -> None:
    """若另一个名称仍列出已退役成员，也不得让其重新进入排名。

    模型家族自身的总体会在重拟合时更新，而之后阶段发布的跨案例总体不会更新。因此，在该阶段再次运行之前，其当前快照仍会列出已被重拟合替代的代次，以及其他模型家族的当前集合；不能简单忽略这一快照。若根据名称并集决定记录是否退役，已退役的拟合仍会参与排名，且不会报告异常。

    2026-10-16 TabM 重拟合后对 ``fx_pairs`` 的测量结果：按名称并集的方式发现 180 个已退役预测集，而逐名称的方式发现 252 个；漏掉的 72 个属于已被替代的 TabM 代次，该代次于 9 月被 ``fx_pairs:validation-predictions`` 固定。fx_pairs 第 12 章的 TabM 单元格使用的正是该代次，其 ``tabm_s`` 为 +0.00554，而当前 ``tabm_l`` 为 +0.00119。
    """
    retired, live = _two_generations(tmp_path)
    _publish(
        tmp_path,
        "pop000000000c",
        [retired, "gbm_live_hash"],
        supersedes=None,
        name="test:validation-predictions",
    )
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.insight_chapter._resolve_label", lambda *_args, **_kw: "fwd_ret_5d"
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected["prediction_hash"].to_list() == [live]
    assert selected["ic_mean_daily"].to_list() == [LIVE_IC]


def test_a_case_wide_snapshot_that_advanced_too_still_ranks_the_live_generation(
    tmp_path, monkeypatch
) -> None:
    """反向自检：若两个名称都发布某代次，规则不得将其退役。

    若模型家族笔记本也同步更新跨案例总体（crypto_perps_funding 正是如此），两个名称都会指向新代次。只有旧代次退役，选择器应得到与此前相同的结果。若规则看到任一名称下存在替代关系就将记录退役，也会错误地退役当前拟合结果。
    """
    retired, live = _two_generations(tmp_path)
    _publish(
        tmp_path,
        "pop000000000c",
        [retired, "gbm_live_hash"],
        supersedes=None,
        name="test:validation-predictions",
    )
    _publish(
        tmp_path,
        "pop000000000d",
        [live, "gbm_live_hash"],
        supersedes="pop000000000c",
        name="test:validation-predictions",
    )
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.insight_chapter._resolve_label", lambda *_args, **_kw: "fwd_ret_5d"
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    assert selected["prediction_hash"].to_list() == [live]


def test_the_rank1_selector_carries_the_auc_columns_the_book_tables_print(
    tmp_path, monkeypatch
) -> None:
    """第 11 章的“Native AUC”和第 12 章的“Classifier -> AUC”都使用这些列。

    这些列与 IC 位于同一条 ``prediction_metrics`` 记录中。查询只选择了七个 ``ic_*`` 列，却漏掉了五个 ``auc_*`` 列，因此两个笔记本都发布了一个无法从自身输出复现的列。
    """
    _two_generations(tmp_path)
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.insight_chapter._resolve_label", lambda *_args, **_kw: "fwd_ret_5d"
    )

    selected = collect_rank1_per_cs(["test"], "deep_learning")

    for column in ("auc_mean_daily", "auc_se_hac", "auc_ci_lo", "auc_ci_hi", "auc_n_days"):
        assert column in selected.columns, column
    assert selected["auc_mean_daily"].to_list() == [0.5 + LIVE_IC]


def _declare(case_dir: Path, mapping: dict[str, str]) -> None:
    """写入发现逻辑会读取的 `labels.classification_eval_label` 区块。"""
    config = case_dir / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "setup.yaml").write_text(
        "labels:\n  classification_eval_label:\n"
        + "".join(f"    {direction}: {regression}\n" for direction, regression in mapping.items())
    )


def _register_pair(case_dir: Path, regression: str, direction: str, domain: list[int]) -> None:
    for label in (regression, direction):
        training_hash = register_training_run(
            "test",
            {"family": "gbm", "label": label, "config_name": "c", "params": {}, "seed": 1},
            case_dir=case_dir,
        )
        register_prediction_set(
            "test",
            training_hash,
            checkpoint_value=1,
            split="validation",
            metrics={"ic_mean": 0.1, "ic_mean_daily": 0.1, "ic_std": 0.01},
            case_dir=case_dir,
        )
    labels_dir = case_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({direction: domain}).write_parquet(labels_dir / f"{direction}.parquet")


def test_symmetry_pairs_are_discovered_and_a_skip_is_named(tmp_path, monkeypatch) -> None:
    """手写的配对清单无法报告清单中缺少了什么。

    2026-07-31 恢复章节目录时，第 12 章的固定清单丢失了 ``us_firm_characteristics`` 项，却仍报告“3 个单元格中有 3 个匹配”——对清单本身而言为真，对整个代码库而言为假。发现逻辑取代手写清单：通过度量标签取值范围并明确指出三分类标签来将其排除，而不是因清单中缺失而排除。
    """
    _register_pair(tmp_path, "fwd_ret_1m", "fwd_class_1m", [0, 1])
    _register_pair(tmp_path, "fwd_ret_15m", "fwd_dir_15m", [-1, 0, 1])
    _declare(tmp_path, {"fwd_class_1m": "fwd_ret_1m", "fwd_dir_15m": "fwd_ret_15m"})
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)

    pairs, skipped = discover_symmetry_pairs(["test"], "gbm")

    assert pairs == {"test": [("fwd_ret_1m", "fwd_class_1m")]}
    assert len(skipped) == 1
    assert "fwd_dir_15m" in skipped[0]
    assert "[-1, 0, 1]" in skipped[0]


def test_two_direction_labels_on_one_regression_label_are_both_examined(
    tmp_path, monkeypatch
) -> None:
    """这是 Crypto 的结构，也是发现逻辑读取声明而非名称的原因。

    ``crypto_perps_funding`` 将 ``fwd_dir_8h`` 和 ``fwd_dir_8h_3c`` 都映射到 ``fwd_ret_8h``。若规则根据回归标签后缀构造方向标签名称，就只能找到二分类标签，无法发现三分类标签，也就无法报告该标签被跳过；本函数正是为消除这一静默情况而设。
    """
    _register_pair(tmp_path, "fwd_ret_8h", "fwd_dir_8h", [0, 1])
    _register_pair(tmp_path, "fwd_ret_8h", "fwd_dir_8h_3c", [-1, 0, 1])
    _declare(tmp_path, {"fwd_dir_8h": "fwd_ret_8h", "fwd_dir_8h_3c": "fwd_ret_8h"})
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)

    pairs, skipped = discover_symmetry_pairs(["test"], "gbm")

    assert pairs == {"test": [("fwd_ret_8h", "fwd_dir_8h")]}
    assert len(skipped) == 1
    assert "fwd_dir_8h_3c" in skipped[0]


def test_a_direction_label_with_no_surface_on_disk_is_named_not_dropped(
    tmp_path, monkeypatch
) -> None:
    _register_pair(tmp_path, "fwd_ret_1m", "fwd_class_1m", [0, 1])
    _declare(tmp_path, {"fwd_class_1m": "fwd_ret_1m"})
    (tmp_path / "labels" / "fwd_class_1m.parquet").unlink()
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)

    pairs, skipped = discover_symmetry_pairs(["test"], "gbm")

    assert pairs == {}
    assert skipped == ["test/fwd_class_1m: no label surface on disk"]


def test_discovery_can_return_nothing_and_the_shared_table_schema_still_renders(
    tmp_path, monkeypatch
) -> None:
    """空结果必须能够渲染，而不能抛出异常；本测试固定验证笔记本自身的 schema。

    两个笔记本都会通过 ``pl.DataFrame(sym_rows, schema=SYMMETRY_TABLE_SCHEMA)`` 构建对称性表格，然后选择 ``short_name``、``reg_label`` 和 ``dir_label``。在 2026-09-18 之前，它们仅使用数值型 ``schema_overrides`` 从空列表构建数据帧，结果不包含字符串列，选择这些列时会触发 ``ColumnNotFoundError``；于是，恰恰在输出完全由跳过原因组成的唯一路径上，运行会中止。

    本测试直接断言笔记本导入的共享常量，而非其副本，因此若从常量中移除字符串列，会在这里失败，而非等到渲染时才失败。
    """
    _register_pair(tmp_path, "fwd_ret_1m", "fwd_class_1m", [-1, 0, 1])
    _declare(tmp_path, {"fwd_class_1m": "fwd_ret_1m"})
    monkeypatch.setattr("case_studies.utils.insight_chapter.get_case_study_dir", lambda _: tmp_path)

    pairs, skipped = discover_symmetry_pairs(["test"], "gbm")
    assert pairs == {}
    assert len(skipped) == 1

    # 笔记本原有的构建方式，直接用于刚刚返回的空发现结果。
    sym_df = pl.DataFrame([], schema=SYMMETRY_TABLE_SCHEMA)
    rendered = sym_df.select(
        "short_name",
        "reg_label",
        "dir_label",
        pl.col("cls_score_ic").round(4).alias("A_ic"),
        pl.col("cls_score_auc").round(4).alias("native_auc"),
        pl.col("reg_score_auc").round(4).alias("B_auc"),
    )
    assert rendered.is_empty()
    assert sym_df.is_empty()
    assert [f"{r['short_name']} · {r['dir_label']}" for r in sym_df.iter_rows(named=True)] == []

    # 被替换的构建方式，作为负向对照。
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        pl.DataFrame([], schema_overrides={"cls_score_ic": pl.Float64}).select("short_name")


def test_the_shared_table_schema_covers_every_column_both_notebooks_select() -> None:
    """任一笔记本渲染的列都必须包含在 schema 中，否则空结果运行会中止。

    列清单应从笔记本源码读取，而非在此重复列出：否则就会出现第三份列集合副本，新增列时这份副本会过时。
    """
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    for notebook in (
        "11_ml_pipeline/07_case_study_insights.py",
        "12_gradient_boosting/12_case_study_insights.py",
    ):
        source = (repo / notebook).read_text()
        block = source[source.index("sym_df = pl.DataFrame(sym_rows") :]
        block = block[: block.index("\n# %%", block.index("sym_df.select("))]
        selected = set(re.findall(r'pl\.col\("(\w+)"\)', block)) | set(
            re.findall(r'^\s+"(\w+)",$', block, re.M)
        )
        missing = {c for c in selected if c.startswith(("cls_", "reg_", "short_", "dir_", "n_b"))}
        missing -= set(SYMMETRY_TABLE_SCHEMA)
        assert not missing, f"{notebook} renders columns absent from the schema: {sorted(missing)}"

"""``columns=`` 投影会缩小加载列的范围，但不能改变记录的 identity。

``load_modeling_dataset`` 会从连接后的数据帧推导 ``feature_names``，该列表会被纳入每个已注册 run 的 hash 两次：一次直接写入
``computation.feature_names``，另一次写入 ``computation.input_data_spec``；两处都由 ``training_hash_from_spec`` 覆盖。因此，
如果调用方为了节省内存只请求 74 列中的 7 列，若不做此保护，案例研究已注册的每个 run 都会被重新分配 key；但该变化读取的产物相同，
保留列中的值也相同，最终计算出的估计值也相同。

``build_modeling_input_lineage`` 已从相反方向说明同一原则，也解释了为何只有 ``feature_dtype`` 非默认值时才会写入它：若案例研究的声明未变，
某个 key 却改变了它的 fingerprint，就会使依赖该 fingerprint 注册的每个 run 失效。

最后一个测试是对照组。若没有它，即使某个实现完全没有做投影，fingerprint 比较也可能照样通过；而这正是该参数要避免的情况。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

from tests.test_column_projection_happens_in_the_scan import (  # noqa: F401
    CASE,
    FEATURES,
    TEMPORAL,
    seeded_case_study,
)

PROJECTION = ["beta", "latent_2"]


def _lineage(mds) -> dict:  # type: ignore[no-untyped-def]
    return mds.input_lineage


def test_a_projected_load_records_the_panels_feature_list_not_its_own(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    # 不只检查成员是否相同，也检查顺序：payload 使用 json.dumps(..., sort_keys=True)，它会排序 dict 键但保留 list 顺序，因此重排也会改变 fingerprint。
    assert projected.panel_feature_names == full.feature_names


def test_a_projection_does_not_move_the_input_lineage_fingerprint(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    assert _lineage(projected)["feature_names"] == _lineage(full)["feature_names"]
    assert _lineage(projected)["fingerprint"] == _lineage(full)["fingerprint"]


def test_feature_names_still_describes_the_frame_the_caller_was_handed(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    """这两个列表含义不同，投影加载能体现这种区别。"""
    from utils.modeling import load_modeling_dataset

    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    assert set(projected.feature_names) == set(PROJECTION)
    assert set(projected.panel_feature_names) == set(FEATURES) | set(TEMPORAL)
    assert set(projected.feature_names) < set(projected.panel_feature_names)


def test_an_unprojected_load_records_exactly_what_it_always_did(
    seeded_case_study: Path,  # noqa: F811
) -> None:
    """未执行投影时，新字段必须保持不生效，否则会改变每个 fingerprint。"""
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")

    assert full.panel_feature_names == full.feature_names
    assert _lineage(full)["feature_names"] == full.feature_names


def test_the_fingerprint_comparison_can_fail(seeded_case_study: Path) -> None:  # noqa: F811
    """对照组：记录的 feature 列表变化时，lineage fingerprint 确实会变化。

    若没有该测试，上方的相等断言会被任何对 ``feature_names`` 不敏感的 fingerprint 实现满足，包括完全不执行投影的实现。
    """
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    projected = load_modeling_dataset(CASE, "fwd_ret_1d", columns=PROJECTION)

    # 若投影也进入 identity，本次投影加载本应注册的内容。
    projected.panel_feature_names = list(projected.feature_names)
    projected._input_lineage = None  # noqa: SLF001 - 在缩小后的列表上重新推导

    assert projected.feature_names != full.feature_names
    assert _lineage(projected)["fingerprint"] != _lineage(full)["fingerprint"]


COLLIDING = "shared_name"


def _seed_colliding(tmp_path: Path) -> None:
    case_dir = tmp_path / CASE
    (case_dir / "config").mkdir(parents=True, exist_ok=True)
    (case_dir / "features").mkdir(exist_ok=True)
    (case_dir / "labels").mkdir(exist_ok=True)
    (case_dir / "config" / "setup.yaml").write_text(
        yaml.safe_dump(
            {
                "strategy_id": CASE,
                "labels": {"primary": "fwd_ret_1d", "buffer": "1D"},
                "evaluation": {
                    "n_splits": 2,
                    "train_size": "1Y",
                    "val_size": "6M",
                    "calendar": "NYSE",
                    "periods_per_year": 252,
                },
            }
        )
    )
    days = pl.date_range(date(2018, 1, 1), date(2021, 6, 30), interval="1d", eager=True)
    rows: dict[str, list] = {"timestamp": [], "symbol": []}
    for symbol in ("AAA", "BBB", "CCC"):
        rows["timestamp"].extend(days.to_list())
        rows["symbol"].extend([symbol] * len(days))
    frame = pl.DataFrame(rows)
    frame.with_columns([pl.lit(1.0).alias("beta"), pl.lit(2.0).alias(COLLIDING)]).write_parquet(
        case_dir / "features" / "financial.parquet"
    )
    frame.with_columns([pl.lit(3.0).alias("latent_2"), pl.lit(4.0).alias(COLLIDING)]).write_parquet(
        case_dir / "features" / "model_based.parquet"
    )
    frame.with_columns(pl.lit(0.01).alias("fwd_ret_1d")).write_parquet(
        case_dir / "labels" / "fwd_ret_1d.parquet"
    )


def test_a_name_carried_by_both_artifacts_is_refused_rather_than_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """polars 会给第二个同名列加上 ``_t`` 后缀，这里无法还原其原始位置。

    截至 2026-09-11，检查过的八个案例研究都没有这种列名；因此，投影加载会拒绝执行，而不是注册一个与未投影加载不同的 identity。
    未投影加载不受影响，因为它会直接读取 ``feature_names``。
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed_colliding(tmp_path)

    import utils.modeling as modeling
    from case_studies.utils import cv_window

    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling,
        "resolve_storage_path",
        lambda _case_id, _spec, fallback: tmp_path / CASE / fallback,
    )
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    try:
        modeling.load_modeling_dataset(CASE, "fwd_ret_1d")  # 未投影：仍可正常加载

        with pytest.raises(ValueError, match=f"both carry.*{COLLIDING}"):
            modeling.load_modeling_dataset(CASE, "fwd_ret_1d", columns=["beta"])
    finally:
        cv_window._fold_splits.cache_clear()
        cv_window._load_setup_yaml.cache_clear()

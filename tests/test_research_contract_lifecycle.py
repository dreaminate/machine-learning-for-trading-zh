from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import (
    DecisionArtifact,
    StateTransitionPolicy,
    Study,
)
from case_studies.research.strategy import apply_state_transition_policy
from tests.test_research_contract_catalog import _publish, _resolved_spec
from tests.test_research_registry import _predictions
from tests.test_research_workspace import _seed_release


def _study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _decisions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": [date(2024, 1, 5), date(2024, 1, 5)],
            "position": [1.0, 0.0],
        }
    )


def test_fold_boundary_liquidates_unchanged_positions_before_next_fold() -> None:
    decisions = pl.DataFrame(
        {
            "symbol": ["A", "A", "A"],
            "timestamp": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "fold": [0, 0, 1],
            "weight": pl.Series([1.0, 1.0, 1.0], dtype=pl.Float32),
        }
    )

    transitioned = apply_state_transition_policy(
        decisions,
        policy={"fold_boundary": "liquidate", "temporal_gap": "continue"},
        cadence="1d",
    )

    assert transitioned.get_column("weight").to_list() == [1.0, 1.0, 1.0]
    assert transitioned.get_column("_state_transition").to_list() == [False, False, True]


def test_state_transition_preserves_millisecond_utc_timestamp_dtype() -> None:
    timestamps = pl.Series(
        "timestamp",
        [datetime(2024, 1, day, tzinfo=UTC) for day in (1, 2)],
        dtype=pl.Datetime("ms", "UTC"),
    )
    weights = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": timestamps,
            "fold": [0, 1],
            "weight": [1.0, 1.0],
        }
    )

    transitioned = apply_state_transition_policy(
        weights,
        policy={"fold_boundary": "liquidate", "temporal_gap": "continue"},
        cadence="1d",
    )

    assert transitioned.schema["timestamp"] == pl.Datetime("ms", "UTC")
    assert transitioned.get_column("_state_transition").to_list() == [False, True]


def test_temporal_gap_resets_unchanged_positions_before_gap() -> None:
    decisions = pl.DataFrame(
        {
            "symbol": ["A", "A", "A"],
            "timestamp": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 5),
            ],
            "fold": [0, 0, 0],
            "weight": pl.Series([1.0, 1.0, 1.0], dtype=pl.Float32),
        }
    )

    transitioned = apply_state_transition_policy(
        decisions,
        policy={"fold_boundary": "continue", "temporal_gap": "reset"},
        cadence="1d",
        price_keys=pl.DataFrame(
            {
                "symbol": ["A"] * 5,
                "timestamp": [date(2024, 1, day) for day in range(1, 6)],
            }
        ),
    )

    assert transitioned.get_column("timestamp").to_list() == [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 5),
    ]
    assert transitioned.get_column("weight").to_list() == [1.0, 1.0, 0.0, 1.0]
    assert transitioned.schema["weight"] == pl.Float32
    assert transitioned.get_column("_state_transition").to_list() == [
        False,
        False,
        True,
        False,
    ]


def test_rebalance_thinned_weights_do_not_read_as_observation_gaps() -> None:
    """若权重数据帧比声明的交易频率更粗，不代表存在数据缺口。

    precompute_weights 会按不重叠的再平衡日程对权重数据抽稀，因此 crypto 的 fwd_ret_24h（rebalance_step 为 3）会产生相隔 24 小时的权重，而 16_risk_management 声明的频率为 8 小时。若直接在权重数据帧上运行缺口检查，每次正常再平衡都会被误判为观测缺失，导致投资组合在下一根 bar 被清仓，且每三根 bar 中有两根都保持空仓。
    """
    observations = [datetime(2024, 1, 1, hour, tzinfo=UTC) for hour in (0, 8, 16)] + [
        datetime(2024, 1, 2, hour, tzinfo=UTC) for hour in (0, 8, 16)
    ]
    # 权重仅在再平衡日程上记录：每三个观测时点一次。
    rebalanced = [observations[0], observations[3]]
    weights = pl.DataFrame(
        {
            "symbol": ["A"] * len(rebalanced),
            "timestamp": rebalanced,
            "fold": [0] * len(rebalanced),
            "weight": [1.0] * len(rebalanced),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    timeline = pl.DataFrame(
        {"timestamp": observations, "fold": [0] * len(observations)}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    prices = pl.DataFrame(
        {"symbol": ["A"] * len(observations), "timestamp": observations}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

    transitioned = apply_state_transition_policy(
        weights,
        policy={"fold_boundary": "liquidate", "temporal_gap": "reset"},
        cadence="8h",
        price_keys=prices,
        timeline=timeline,
    )

    assert not transitioned.get_column("_state_transition").any(), (
        "a rebalance interval was misread as an observation gap"
    )
    assert transitioned.height == weights.height, (
        "synthetic flat rows were inserted for ordinary rebalance intervals"
    )


def test_fold_boundary_off_the_weight_grid_liquidates_at_the_boundary() -> None:
    """声明的清算必须按声明时点执行，不能推迟至下一次再平衡。

    使用经过抽稀的权重数据帧时，折边界通常落在两条权重记录之间。若将标记时点向后对齐，旧折的投资组合就会延续到新折；又因对齐后的时间戳本身恰好是再平衡 bar，引擎会在同一根 bar 上先清仓、再应用新目标权重，相当于在敞口没有变化时进行了一次往返交易。
    """
    observations = [datetime(2024, 1, 1, hour, tzinfo=UTC) for hour in (0, 8, 16)]
    # 权重仅记录于 00:00；折边界在 08:00 变化，该时点没有对应的权重记录。
    weights = pl.DataFrame(
        {"symbol": ["A"], "timestamp": [observations[0]], "fold": [0], "weight": [1.0]}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    timeline = pl.DataFrame({"timestamp": observations, "fold": [0, 1, 1]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )
    prices = pl.DataFrame({"symbol": ["A"] * 3, "timestamp": observations}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )

    transitioned = apply_state_transition_policy(
        weights,
        policy={"fold_boundary": "liquidate", "temporal_gap": "continue"},
        cadence="8h",
        price_keys=prices,
        timeline=timeline,
    )

    marked = transitioned.filter(pl.col("_state_transition"))
    assert marked.height == 1, "the fold boundary produced no executable reset"
    assert marked.item(0, "timestamp") == observations[1], (
        "the liquidation was snapped away from the boundary it was declared for"
    )
    assert marked.item(0, "weight") == 0.0, "the reset did not flatten the position"


def test_a_fold_boundary_and_a_gap_at_one_moment_insert_one_flat_row() -> None:
    """两种规则可能解析到同一个不在网格上的时点，但状态重置仍须执行。

    网格内路径会用集合去重。若空权重行路径没有相同的保护，该时点就会出现两条重复记录，`_target_weights_by_timestamp` 会拒绝重复的（symbol, timestamp）配对，导致回测中止，无法执行已声明的状态重置。
    """
    observations = [
        datetime(2024, 1, 1, 0, tzinfo=UTC),
        # 缺少 08:00：既是观测缺口，折边界也在该时点切换。
        datetime(2024, 1, 1, 16, tzinfo=UTC),
    ]
    weights = pl.DataFrame(
        {"symbol": ["A"], "timestamp": [observations[0]], "fold": [0], "weight": [1.0]}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    timeline = pl.DataFrame({"timestamp": observations, "fold": [0, 1]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )
    # 08:00 没有价格 bar，因此缺口分支会进入与折边界分支在 16:00 调用的同一个 _mark。
    prices = pl.DataFrame({"symbol": ["A", "A"], "timestamp": observations}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )

    transitioned = apply_state_transition_policy(
        weights,
        policy={"fold_boundary": "liquidate", "temporal_gap": "reset"},
        cadence="8h",
        price_keys=prices,
        timeline=timeline,
    )

    keys = transitioned.select("symbol", "timestamp")
    assert keys.height == keys.unique().height, (
        "the same moment produced duplicate rows, which the backtest runner rejects"
    )
    assert transitioned.filter(pl.col("_state_transition")).height == 1


def test_a_declared_reset_that_cannot_be_represented_fails_closed() -> None:
    """没有对应价格 bar 可供执行的状态重置属于约定违例，而非无需处理的操作。"""
    observations = [datetime(2024, 1, 1, hour, tzinfo=UTC) for hour in (0, 8)]
    weights = pl.DataFrame(
        {"symbol": ["A"], "timestamp": [observations[0]], "fold": [0], "weight": [1.0]}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    timeline = pl.DataFrame({"timestamp": observations, "fold": [0, 1]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )
    # 08:00 没有价格 bar，因此无法在任何时点执行已声明的清算。
    prices = pl.DataFrame({"symbol": ["A"], "timestamp": [observations[0]]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )

    with pytest.raises(ValueError, match="cannot be represented on the weight grid"):
        apply_state_transition_policy(
            weights,
            policy={"fold_boundary": "liquidate", "temporal_gap": "continue"},
            cadence="8h",
            price_keys=prices,
            timeline=timeline,
        )


def test_a_real_observation_gap_still_resets_thinned_weights() -> None:
    """对应的另一种情况：观测网格中出现缺口时，仍须重置状态。"""
    observations = [
        datetime(2024, 1, 1, 0, tzinfo=UTC),
        datetime(2024, 1, 1, 8, tzinfo=UTC),
        # 缺少 16:00 这一时点：观测网格中确实存在缺口。
        datetime(2024, 1, 2, 0, tzinfo=UTC),
    ]
    weights = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": [observations[0], observations[2]],
            "fold": [0, 0],
            "weight": [1.0, 1.0],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    timeline = pl.DataFrame({"timestamp": observations, "fold": [0, 0, 0]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
    )
    prices = pl.DataFrame(
        {
            "symbol": ["A"] * 4,
            "timestamp": observations + [datetime(2024, 1, 1, 16, tzinfo=UTC)],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

    transitioned = apply_state_transition_policy(
        weights,
        policy={"fold_boundary": "liquidate", "temporal_gap": "reset"},
        cadence="8h",
        price_keys=prices,
        timeline=timeline,
    )

    assert transitioned.get_column("_state_transition").any(), (
        "a real hole in the observation grid did not reset state"
    )


def test_generated_strategy_weights_execute_declared_fold_and_gap_policy(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    timestamps = [date(2024, 1, day) for day in (1, 2, 5)]
    frame = pl.DataFrame(
        {
            "symbol": [symbol for timestamp in timestamps for symbol in ("A", "B")],
            "timestamp": [timestamp for timestamp in timestamps for _ in ("A", "B")],
            "fold_id": [fold for fold in (0, 0, 1) for _ in ("A", "B")],
            "y_true": [0.01, -0.01] * len(timestamps),
            "y_score": [0.02, -0.02] * len(timestamps),
        }
    )
    training = study.results.register_training(_resolved_spec())
    prediction = study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )
    prices = pl.DataFrame(
        {
            "symbol": [symbol for day in range(1, 6) for symbol in ("A", "B")],
            "timestamp": [date(2024, 1, day) for day in range(1, 6) for _ in ("A", "B")],
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.0] * 10,
            "volume": [1_000] * 10,
        }
    )
    strategy = study.strategy(
        prediction=prediction,
        signal={"method": "equal_weight_top_k", "top_k": 1},
        risk={
            "state_transition_policy": {
                "fold_boundary": "liquidate",
                "temporal_gap": "reset",
            },
            "state_transition_cadence": "1d",
        },
    )

    weights = strategy._risk_state_weights(frame, prices, strategy.resolve(prices=prices))

    assert weights is not None
    transitions = weights.filter(pl.col("_state_transition")).get_column("timestamp").unique()
    assert {timestamp.date() for timestamp in transitions} == {
        date(2024, 1, 3),
        date(2024, 1, 5),
    }


def _prediction(study: Study) -> str:
    training = study.results.register_training(_resolved_spec())
    frame = _predictions()
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    ).hash


def test_stateful_decision_artifact_requires_policy_before_write(tmp_path: Path) -> None:
    study = _study(tmp_path)

    with pytest.raises(ValueError, match="state transition policy"):
        DecisionArtifact.publish(
            study,
            kind="target_positions",
            decisions=_decisions(),
            prediction_hashes=["prediction-a"],
            parameters={"entry_threshold": 0.5},
        )

    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        assert db.execute("SELECT COUNT(*) FROM decision_artifacts").fetchone() == (0,)
    assert not (study.root / "run_log" / "decisions").exists()


def test_typed_decision_artifact_survives_restart_with_state_policy(tmp_path: Path) -> None:
    study = _study(tmp_path)
    policy = StateTransitionPolicy(fold_boundary="liquidate", temporal_gap="reset")
    prediction_hash = _prediction(study)
    published = DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=_decisions(),
        prediction_hashes=[prediction_hash],
        parameters={"entry_threshold": 0.5},
        state_transition_policy=policy,
    )
    reopened_study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=study.release_root
    )
    reopened = DecisionArtifact.open(reopened_study, published.hash)

    assert reopened.kind == "target_positions"
    assert reopened.spec["state_transition_policy"] == {
        "fold_boundary": "liquidate",
        "temporal_gap": "reset",
    }
    assert reopened.load().equals(_decisions())


def test_identical_decision_publishers_and_orphan_recovery_preserve_artifact(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    prediction_hash = _prediction(study)
    policy = StateTransitionPolicy(fold_boundary="reset", temporal_gap="reset")

    def publish() -> DecisionArtifact:
        return DecisionArtifact.publish(
            study,
            kind="target_positions",
            decisions=_decisions(),
            prediction_hashes=[prediction_hash],
            parameters={"threshold": 0.5},
            state_transition_policy=policy,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        published = list(pool.map(lambda _: publish(), range(2)))

    assert published[0].hash == published[1].hash
    assert published[0].path.is_file()
    with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
        db.execute(
            "DELETE FROM decision_artifacts WHERE decision_hash = ?",
            (published[0].hash,),
        )
        db.commit()

    recovered = publish()
    assert recovered.load().equals(_decisions())


def test_released_decision_artifact_opens_without_workspace_copy(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    release_case = release / "case_studies" / "etfs"
    prediction_hash = _publish(release_case, spec=_resolved_spec())
    writable_release = Study("etfs", release_case, release, release.parent, False, {})
    published = DecisionArtifact.publish(
        writable_release,
        kind="target_positions",
        decisions=_decisions(),
        prediction_hashes=[prediction_hash],
        parameters={},
        state_transition_policy=StateTransitionPolicy("reset", "reset"),
    )
    workspace = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)

    reopened = DecisionArtifact.open(workspace, published.hash)

    assert reopened.root == release_case
    assert reopened.load().equals(_decisions())


def test_canonical_decision_promotion_requires_replay_evidence(tmp_path: Path) -> None:
    study = _study(tmp_path)
    policy = StateTransitionPolicy(fold_boundary="reset", temporal_gap="reset")
    prediction_hash = _prediction(study)

    with pytest.raises(ValueError, match="missing evidence"):
        DecisionArtifact.publish(
            study,
            kind="target_positions",
            decisions=_decisions(),
            prediction_hashes=[prediction_hash],
            parameters={},
            source_identity={"module": "research.custom"},
            state_transition_policy=policy,
            canonical=True,
        )

    with pytest.raises(ValueError, match="exact prediction_hashes"):
        DecisionArtifact.publish(
            study,
            kind="target_positions",
            decisions=_decisions(),
            prediction_hashes=[prediction_hash],
            parameters={},
            source_identity={
                "module": "case_studies.research.decisions",
                "source_digest": "source-a",
                "declared_inputs": {"prediction_hashes": ["undisclosed-other-input"]},
                "determinism": {"seed": 42},
                "clean_replay_digest": "not-reached",
            },
            state_transition_policy=policy,
            canonical=True,
        )

    exploratory = DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=_decisions(),
        prediction_hashes=[prediction_hash],
        parameters={},
        state_transition_policy=policy,
    )
    evidence = {
        "module": "case_studies.research.decisions",
        "source_digest": "source-a",
        "declared_inputs": {"prediction_hashes": [prediction_hash]},
        "determinism": {"seed": 42},
        "clean_replay_digest": exploratory.spec["artifact_digest"],
    }
    canonical = DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=_decisions(),
        prediction_hashes=[prediction_hash],
        parameters={},
        source_identity=evidence,
        state_transition_policy=policy,
        canonical=True,
    )

    assert not exploratory.canonical
    assert canonical.canonical
    assert canonical.hash != exploratory.hash

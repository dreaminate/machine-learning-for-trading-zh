"""在 registry 写入入口执行规则，确保每个 holdout window 只评估一次。

`holdout_generations_to_retire` 和 `refuse_a_second_look` 定义了这条规则。此前，规则由复制过相关逻辑的笔记本各自执行：九本 holdout-predictions 笔记本中，
五本自行实现了检查，四本没有；`fx_pairs` 在同一个 window 中保留了两代结果，因为登记第二代的笔记本没有触发任何守卫。
复制到九本笔记本中的守卫，实际上只存在于其中五本。

`register_prediction_set` 是所有路径最终都会调用的唯一入口，也准确掌握应用规则所需的信息：案例目录、训练 identity 和 checkpoint。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.registry.registration import register_prediction_set
from case_studies.utils.strategy_analysis import HoldoutWindowSpent

CASE_STUDY = "fixture_case_study"
CARRIER = ("pred_first", "train_first", "ridge_a1000000.0", "holdout")


def _spec(cv_split: str | None) -> str | None:
    if cv_split is None:
        return None
    return json.dumps({"computation": {"cv": {"split": cv_split}}})


def _registry(case_dir: Path, rows: list[tuple[str, str, str, str | None]]) -> None:
    """每行数据均为 ``(prediction_hash, training_hash, config_name, cv_split)``。

    ``identity_version`` 留空，以便注册流程停留在 legacy 路径，不要求 coverage 证据；本文件中的测试都断言该步骤之前的行为。
    """
    db_path = case_dir / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT,
                spec_json TEXT, identity_version TEXT, execution_tier TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_kind TEXT, checkpoint_value INTEGER
            );
            """
        )
        for prediction_hash, training_hash, config_name, cv_split in rows:
            db.execute(
                "INSERT OR IGNORE INTO training_runs VALUES (?,'linear',?, 'fwd_ret_5d',?,NULL,NULL)",
                (training_hash, config_name, _spec(cv_split)),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?,?, 'holdout', 'final', NULL)",
                (prediction_hash, training_hash),
            )


def _arriving(case_dir: Path, training_hash: str, config_name: str) -> None:
    """一个尚未发布、即将进行注册的 training run。"""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        db.execute(
            "INSERT OR IGNORE INTO training_runs VALUES (?,'deep_learning',?, 'fwd_ret_5d',?,NULL,NULL)",
            (training_hash, config_name, _spec("holdout")),
        )


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / CASE_STUDY
    _registry(case_dir, [CARRIER])
    return case_dir


def _register(case_dir: Path, training_hash: str, *, split: str = "holdout", **kwargs):
    return register_prediction_set(
        CASE_STUDY,
        training_hash,
        split=split,
        checkpoint_kind="final",
        checkpoint_value=None,
        case_dir=case_dir,
        **kwargs,
    )


class TestASecondConfigurationIsRefused:
    def test_a_different_training_identity_on_a_spent_window_refuses(self, case_dir: Path) -> None:
        """模拟 fx_pairs 的情况：已有观察记录的 window 又收到第二个配置。"""
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent) as refusal:
            _register(case_dir, "train_second")

        assert "already carries a refit of a different configuration" in str(refusal.value)

    def test_the_refusal_names_both_configurations(self, case_dir: Path) -> None:
        """读取方必须能看到 window 已被哪个配置消耗，以及哪个配置正尝试再次使用它。"""
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent) as refusal:
            _register(case_dir, "train_second")

        message = str(refusal.value)
        assert "ridge_a1000000.0" in message
        assert "lstm_h64" in message
        assert "pred_first" in message

    def test_naming_the_registered_hash_is_the_way_past_it(self, case_dir: Path) -> None:
        """override 针对单独一代，因此不能设置一次后一直保留。

        通过守卫不等于注册成功：后续调用仍会因未提供 predictions 而失败。此处只断言拒绝异常不再是阻止调用的原因。
        """
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(Exception) as outcome:
            _register(case_dir, "train_second", retiring=["pred_first"])

        assert not isinstance(outcome.value, HoldoutWindowSpent)

    def test_an_override_naming_something_absent_is_itself_refused(self, case_dir: Path) -> None:
        """若 override 超出对应 generation 的生命周期，它就会授权之后到来的任意内容。"""
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent, match="which this window does not carry"):
            _register(case_dir, "train_second", retiring=["pred_absent"])


class TestWhatIsNotASecondLook:
    def test_re_registering_this_generation_is_not_refused(self, case_dir: Path) -> None:
        """holdout 笔记本可以像其他 stage 一样重新运行。

        即将注册的 generation 已经存在，因此该 window 并未被重复观察。若缺少此规则，守卫就会让每本 holdout 笔记本只能运行一次，
        这与它实际要执行的规则不同。
        """
        with pytest.raises(Exception) as outcome:
            _register(case_dir, "train_first")

        assert not isinstance(outcome.value, HoldoutWindowSpent)

    def test_a_validation_registration_is_not_touched(self, case_dir: Path) -> None:
        """该规则针对 holdout window；validation 可以反复 sweep。"""
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(Exception) as outcome:
            _register(case_dir, "train_second", split="validation")

        assert not isinstance(outcome.value, HoldoutWindowSpent)

    def test_an_empty_window_admits_the_first_evaluation(self, tmp_path: Path) -> None:
        """对照组：尚无任何注册记录，因此不存在重复观察。"""
        case_dir = tmp_path / CASE_STUDY
        _registry(case_dir, [])
        _arriving(case_dir, "train_only", "lstm_h64")

        with pytest.raises(Exception) as outcome:
            _register(case_dir, "train_only")

        assert not isinstance(outcome.value, HoldoutWindowSpent)


class TestTheOtherTwoBucketsAreNotOverridable:
    def test_a_row_with_no_cv_record_refuses_and_says_why(self, tmp_path: Path) -> None:
        case_dir = tmp_path / CASE_STUDY
        _registry(case_dir, [("pred_mystery", "train_mystery", "unknown_config", None)])
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent, match="record no CV split"):
            _register(case_dir, "train_second")

    def test_naming_an_unattributable_row_does_not_authorize_it(self, tmp_path: Path) -> None:
        """`retiring` 表示某行可以被退役，并不表示其来源已知。"""
        case_dir = tmp_path / CASE_STUDY
        _registry(case_dir, [("pred_mystery", "train_mystery", "unknown_config", None)])
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent, match="record no CV split"):
            _register(case_dir, "train_second", retiring=["pred_mystery"])

    def test_a_validation_fitted_row_published_over_the_window_refuses(
        self, tmp_path: Path
    ) -> None:
        case_dir = tmp_path / CASE_STUDY
        _registry(case_dir, [("pred_stale", "train_stale", "sae", "validation")])
        _arriving(case_dir, "train_second", "lstm_h64")

        with pytest.raises(HoldoutWindowSpent, match="declare a CV split other than the holdout"):
            _register(case_dir, "train_second")

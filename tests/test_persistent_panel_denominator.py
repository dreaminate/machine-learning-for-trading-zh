"""面板构建器拒绝某实体后，模型并未丢失数据，因此不应为其扣减覆盖率。

``latent_factors/pca`` 是唯一使用 ``prepare_panel_data``、而非 ``prepare_ragged_panel_data`` 构建的配置。该构建器只会接纳出现在折训练窗口至少一半日期中的实体。2026-09-14 对 ``etfs``/``fwd_ret_5d`` 的测量显示，将该规则应用于训练规格中的滚动十年折窗口后，8 个折中每折缺失的实体集合都能被精确预测；对于 pca 实际包含的实体，每折均覆盖 166,372 对中的全部 166,372 对。覆盖短缺完全来自实体维度，是估计器声明的行为，而非成员数据的缺陷。

下方测试覆盖两个方面：缩减必须应用于 pca，但不能因此造成数据缺口。若 pca 成员在其*实际包含*的实体上缺少某个时段，仍须失败；其他配置则完全不作缩减。
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.coverage import check_prediction_cross_section
from case_studies.utils.notebook_contracts import _persistent_panel_entities
from case_studies.utils.persistent_panel import (
    PERSISTENT_PANEL_MODELS,
    eligible_persistent_entities,
)

LABEL = "fwd_ret_1d"
FOLDS = [
    {"fold": 0, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 10)},
    {"fold": 1, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
]
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
TRAIN = [dt.datetime(2019, 12, d, 16, 0) for d in range(2, 22)]
UNIVERSE = ("AAA", "BBB", "SPARSE")
SPEC = json.dumps(
    {
        "computation": {
            "cv": {
                "folds": [
                    {
                        "fold": f["fold"],
                        "train_start": "2019-12-02T16:00:00",
                        "train_end": "2019-12-21T16:00:00",
                        "val_start": f["val_start"].isoformat(),
                        "val_end": f["val_end"].isoformat(),
                    }
                    for f in FOLDS
                ]
            }
        }
    }
)


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in UNIVERSE
        ]
    ).write_parquet(labels / f"{LABEL}.parquet")
    return tmp_path


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _panel() -> pl.DataFrame:
    """完整面板，包含训练集和验证集，如 ``feature_panel_keys`` 的返回值。

    ``SPARSE`` 出现在 20 个训练日期中的 3 个日期，并出现在每个验证时段中。因此面板包含该实体，但构建器会拒绝它；这正是本修复要处理的情况：成员收到一个自身构建器不会接纳的实体名称，若按此差异扣减覆盖率，就会使用一个该成员无法达到的分母。
    """
    rows = [{"entity": sym, "session": ts} for ts in TRAIN for sym in ("AAA", "BBB")]
    rows += [{"entity": "SPARSE", "session": ts} for ts in TRAIN[:3]]
    rows += [{"entity": sym, "session": ts} for ts in SESSIONS for sym in UNIVERSE]
    return pl.DataFrame(rows)


def _predictions(symbols=UNIVERSE, sessions=SESSIONS) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": 0 if ts.day <= 10 else 1, "prediction": 0.5}
            for ts in sessions
            for sym in symbols
        ]
    )


def test_the_rule_admits_the_dense_entities_and_refuses_the_sparse_one():
    admitted = eligible_persistent_entities(_panel(), entity_col="entity", date_col="session")
    assert sorted(admitted.get_column("entity").to_list()) == ["AAA", "BBB"]


def test_ten_dates_is_the_floor_not_half_of_a_short_window():
    """``max(int(n * min_coverage), 10)``：五日期窗口的一半为 2，但下限为 10。"""
    short = pl.DataFrame(
        [{"entity": "AAA", "session": ts} for ts in TRAIN[:5]]
        + [{"entity": "BBB", "session": TRAIN[0]}]
    )
    admitted = eligible_persistent_entities(short, entity_col="entity", date_col="session")
    assert admitted.is_empty()


def test_only_the_persistent_panel_models_are_narrowed():
    """负向自检：此豁免不得扩展到 pca 以外的四个同类配置。"""
    assert set(PERSISTENT_PANEL_MODELS) == {"pca"}
    for config in ("ipca", "cae", "sae", "sdf"):
        assert (
            _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config=config)
            is None
        )
    assert _persistent_panel_entities(SPEC, _panel(), family="gbm", config="pca") is None
    assert _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca") == {
        0: ["AAA", "BBB"],
        1: ["AAA", "BBB"],
    }


def test_a_spec_without_a_training_window_narrows_nothing():
    """猜测训练窗口会根据无人声明的分母对成员扣减覆盖率。"""
    spec = json.dumps({"computation": {"cv": {"folds": [{"fold": 0, "val_start": "2020-01-06"}]}}})
    assert _persistent_panel_entities(spec, _panel(), family="latent_factors", config="pca") is None


def test_a_member_missing_only_the_refused_entity_is_whole(case_dir):
    """若按完整面板计算，覆盖率为 2/3；若按实际提供给它的面板计算，则为 1.0。"""
    delivered = _predictions(symbols=("AAA", "BBB"))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    unnarrowed = check_prediction_cross_section(delivered, "cs", LABEL, case_dir=case_dir)
    assert unnarrowed.coverage == pytest.approx(2 / 3)
    assert unnarrowed.never_scored == ("SPARSE",)

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert report.complete
    assert report.coverage == 1.0
    assert report.never_scored == ()


def test_a_session_lost_inside_an_admitted_entity_still_fails(case_dir):
    """用于区分总体缩减与数据缺口的情形。"""
    delivered = _predictions(symbols=("AAA", "BBB"), sessions=SESSIONS[:-2])
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert not report.complete
    assert report.coverage < 1.0
    assert report.partially_scored == ("AAA", "BBB")


def test_an_entity_the_builder_admitted_and_the_member_dropped_still_fails(case_dir):
    """按构建器接纳的实体进行缩减，不等于按成员恰好包含的实体进行缩减。"""
    delivered = _predictions(symbols=("AAA",))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    report = check_prediction_cross_section(
        delivered, "cs", LABEL, case_dir=case_dir, eligible_entities=admitted
    )
    assert not report.complete
    assert report.never_scored == ("BBB",)


def test_the_memo_cannot_go_stale_against_a_narrowing(case_dir):
    """说明本修复首版为何会悄然失效。

    首版将 ``reachable``（即缩减到面板后的 ``want``）按某个键进行记忆化，而该键手工枚举了 ``want`` 的输入，却遗漏了 ``eligible_entities``。因此，缩减后的调用读取了基于完整实体维度构建的缓存项，仍按刚刚被缩减去掉的分母计算成员覆盖率。代码正确、数值错误，也没有抛出异常：在 ``etfs``/``fwd_ret_5d`` 的测量中，即使缩减已正确生效，pca 覆盖率仍返回 83.0%。

    现在记忆化缓存的是 ``offered``，即面板中的不同键集合；它仅取决于面板，不受任何缩减影响。因此这是数据结构本身的属性，而非需要人工维护的清单，且两次调用的先后顺序不会影响结果。本测试断言两种调用顺序，因为手工维护的绕过逻辑会通过其中一种顺序，却在另一种顺序下失败。
    """
    import case_studies.utils.coverage as cov

    panel = _panel()
    delivered = _predictions(symbols=("AAA", "BBB"))
    admitted = _persistent_panel_entities(SPEC, _panel(), family="latent_factors", config="pca")

    def wide():
        return check_prediction_cross_section(
            delivered, "cs", LABEL, case_dir=case_dir, input_panel=panel
        ).accountable_coverage

    def narrow():
        return check_prediction_cross_section(
            delivered,
            "cs",
            LABEL,
            case_dir=case_dir,
            input_panel=panel,
            eligible_entities=admitted,
        ).accountable_coverage

    cov._clear_cross_section_cache()
    wide_first, narrow_second = wide(), narrow()
    cov._clear_cross_section_cache()
    narrow_first, wide_second = narrow(), wide()

    assert narrow_second == narrow_first == 1.0
    assert wide_second == wide_first == pytest.approx(2 / 3)


def test_the_guard_does_not_pull_torch_in():
    """覆盖率门控必须能在未安装 torch 的环境中导入。

    ``case_studies/utils/latent_factors/__init__.py`` 会有意无条件导入 ``torch``，以便在加载 ml4t 库之前由 torch 自带的 cudart 优先解析符号。因此，从该包中导入任何内容都需要 torch。CI 的 ``test-unit`` 仅安装所运行测试的导入依赖，特意不安装 torch，以保持每次提交检查快速；若将此规则放在 ``prepare_panel_data`` 旁边，门控和本文件在 CI 中都会无法导入，并在测试收集阶段报出 ``ModuleNotFoundError: No module named 'torch'``，而非报告实际测试失败。

    本测试检查“是否导入了 torch”，而非阻止导入：scipy 会检查 ``sys.modules['torch']``，并在遇到 ``None`` 占位值时抛出 ``AttributeError``。因此，过于粗暴的测试版本会因与此性质无关的原因失败。
    """
    import subprocess
    import sys

    # 门控采用延迟导入，因此探测时必须传入 pca 成员并*实际调用*；仅导入模块不会执行导入语句，无论该语句指向哪里，检查都会通过。该问题是在将导入语句改回依赖 torch 的包后，观察到本测试仍保持通过时发现的。
    probe = (
        "import sys, json, datetime as dt, polars as pl;"
        "from case_studies.utils.notebook_contracts import _persistent_panel_entities;"
        "train=[dt.datetime(2019,12,d,16,0) for d in range(2,22)];"
        "rows=[{'entity':e,'session':t} for t in train for e in ('AAA','BBB')];"
        "spec=json.dumps({'computation':{'cv':{'folds':["
        "{'fold':0,'train_start':'2019-12-02T16:00:00','train_end':'2019-12-21T16:00:00'}]}}});"
        "out=_persistent_panel_entities(spec, pl.DataFrame(rows),"
        " family='latent_factors', config='pca');"
        "assert out == {0: ['AAA','BBB']}, out;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False", (
        "importing the coverage guard pulled torch in; it must not reach the latent_factors "
        f"package. stdout={out.stdout!r} stderr={out.stderr[-400:]!r}"
    )

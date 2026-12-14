"""已声明菜单覆盖门控是唯一能发现未被任何笔记本请求的模型的检查。

每个执行笔记本都会检查自身请求的完整范围，因此无法发现某模型族成员未被任何笔记本请求的情况。此门控在模型分析阶段运行，即各模型族汇总之处，并将 `(family, label, config_name)` 与已发布的 YAML 菜单进行比较。

该检查位于 `case_studies.research` 中，而非某个案例研究专用模块，因为每个案例研究都需要它，且它们要防范的是同一问题。
"""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.research import configured_model_menu, require_declared_menu_coverage
from utils.paths import REPO_ROOT

# 路径锚定到 REPO_ROOT，而非当前工作目录。从其他目录运行 pytest 时，基于 cwd 的 glob 会得到空列表，导致六项参数化测试空洞地通过；本模块要防范的正是这个上层问题。
CASE_STUDIES = sorted(p.parts[-3] for p in (REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))
IDENTITY = ["family", "label", "config_name"]


@pytest.fixture(autouse=True)
def _read_the_committed_menus(monkeypatch):
    """`load_configs` 会遵循 ML4T_OUTPUT_DIR；本测试需要读取已提交的菜单。"""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)


def test_every_case_study_has_a_readable_menu():
    """无论该配置位于何处，读者无法解析它都属于缺陷。"""
    assert CASE_STUDIES, "no case studies discovered"
    for case_study in CASE_STUDIES:
        menu = configured_model_menu(case_study)
        assert menu.height > 0, case_study
        assert set(menu.columns) == set(IDENTITY), case_study
        assert menu.height == menu.unique().height, f"{case_study} declares a duplicate member"


def test_a_menu_that_declares_a_model_twice_is_refused(tmp_path, monkeypatch):
    """上方检查本身无法发现重复项，必须在读取配置时捕获重复。"""
    from case_studies.research import model_planning
    from utils import artifact_specs, modeling

    # `configured_model_menu` 会在函数体内部导入这些内容，因此必须将替身安装到其导入的模块上，而非 model_planning 本身。
    monkeypatch.setattr(
        model_planning, "registered_adapters", lambda kind: [SimpleNamespace(name="linear")]
    )
    monkeypatch.setattr(
        artifact_specs, "load_setup_config", lambda case_study: {"labels": {"primary": "fwd_ret"}}
    )
    monkeypatch.setattr(model_planning, "get_case_study_dir", lambda case_study: tmp_path)
    menu_dir = tmp_path / "config" / "training"
    menu_dir.mkdir(parents=True)
    (menu_dir / "fwd_ret.yaml").write_text("linear:\n  - ols\n  - ols\n")
    monkeypatch.setattr(
        modeling,
        "load_configs",
        lambda case_study, label, family: [{"config_name": "ols"}, {"config_name": "ols"}],
    )

    with pytest.raises(ValueError, match="declare a model more than once"):
        configured_model_menu("example")


def test_causal_dml_is_excluded_by_the_adapter_rule_not_a_list():
    """`causal_dml` 位于同一 YAML 文件中，但不属于预测模型族。"""
    for case_study in CASE_STUDIES:
        families = set(configured_model_menu(case_study).get_column("family"))
        assert "causal_dml" not in families, case_study
        assert families, case_study


def test_an_unknown_label_is_refused():
    with pytest.raises(ValueError, match="unknown labels"):
        configured_model_menu(CASE_STUDIES[0], labels=["fwd_ret_nonesuch"])


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_the_complete_menu_passes_its_own_coverage_check(case_study):
    declared = configured_model_menu(case_study)
    assert require_declared_menu_coverage(declared, case_study=case_study).is_empty()


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_missing_member_fails_closed_and_names_itself(case_study):
    declared = configured_model_menu(case_study)
    dropped = declared.row(0, named=True)
    short = declared.filter(
        ~(
            (pl.col("family") == dropped["family"])
            & (pl.col("label") == dropped["label"])
            & (pl.col("config_name") == dropped["config_name"])
        )
    )
    with pytest.raises(RuntimeError, match="omits declared models") as excinfo:
        require_declared_menu_coverage(short, case_study=case_study)
    # 仅比较数量无法发现此问题，因此错误消息必须指出具体成员。
    assert dropped["config_name"] in str(excinfo.value)
    assert case_study in str(excinfo.value)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_the_right_height_on_the_wrong_labels_still_fails(case_study):
    """说明覆盖率检查为何比较身份，而非行数。

    在单一标签下构建一个长度恰好等于完整菜单的计划，是已知的绕过方式；因此即使行数恢复一致，判定仍不得通过。
    """
    declared = configured_model_menu(case_study)
    labels = declared.get_column("label").unique().sort().to_list()
    if len(labels) < 2:
        pytest.skip(f"{case_study} declares one label; the swap needs two")
    dropped = declared.filter(pl.col("label") != labels[0])
    missing = declared.height - dropped.height
    # 使用菜单确实声明的记录补足相同行数，使数量检查能够通过。门控自身的 unique() 会将其去重；这正说明了问题所在：行数可以伪造一致，身份却无法伪装。
    padding = declared.filter(pl.col("label") == labels[1]).head(1)
    padded = pl.concat([dropped, *([padding] * missing)])
    assert padded.height == declared.height
    with pytest.raises(RuntimeError, match="omits declared models"):
        require_declared_menu_coverage(padded, case_study=case_study)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_member_no_menu_declares_fails_closed(case_study):
    declared = configured_model_menu(case_study)
    invented = pl.DataFrame(
        {
            "family": ["linear"],
            "label": [declared.get_column("label")[0]],
            "config_name": ["ridge_a_invented"],
        },
        schema={"family": pl.String, "label": pl.String, "config_name": pl.String},
    )
    with pytest.raises(RuntimeError, match="no menu declares"):
        require_declared_menu_coverage(pl.concat([declared, invented]), case_study=case_study)


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_a_stale_exclusion_fails_closed(case_study):
    """豁免项若在缺陷修复后仍残留，就会掩盖下一个问题。"""
    declared = configured_model_menu(case_study)
    with pytest.raises(ValueError, match="match no configured model"):
        require_declared_menu_coverage(
            declared, case_study=case_study, unfitted={("gbm", "leaves_no_such"): "gone"}
        )


def test_an_excluded_member_is_returned_with_its_reason_and_is_load_bearing():
    """sp500_equity_option_analytics 声明了 `nlinear`，但没有任何笔记本会拟合它。"""
    case_study = "sp500_equity_option_analytics"
    declared = configured_model_menu(case_study)
    without = declared.filter(
        ~((pl.col("family") == "deep_learning") & (pl.col("config_name") == "nlinear"))
    )
    unfitted = {("deep_learning", "nlinear"): "no notebook fits it"}
    excluded = require_declared_menu_coverage(without, case_study=case_study, unfitted=unfitted)
    assert set(excluded.get_column("config_name")) == {"nlinear"}
    assert excluded.height == 3
    assert excluded.get_column("reason").is_not_null().all()
    # 移除该豁免项后，同一总体必须检查失败：排除清单不是摆设。
    with pytest.raises(RuntimeError, match="omits declared models"):
        require_declared_menu_coverage(without, case_study=case_study)


def test_a_population_missing_the_identity_columns_is_refused():
    case_study = CASE_STUDIES[0]
    declared = configured_model_menu(case_study).drop("config_name")
    with pytest.raises(ValueError, match="missing"):
        require_declared_menu_coverage(declared, case_study=case_study)

"""共享模型请求接口的约定。

在 `case_studies.research.configs` 出现之前，三个案例研究在各自副本中实现了不同的行为。其中两个副本在配置名称拼写错误时会静默缩小总体，而不报错；本文件的第一项测试会检查这一问题。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest
import yaml

from case_studies.research import (
    Study,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    run_model_population,
    sweep_labels,
)


@pytest.fixture(scope="module")
def study() -> Study:
    return Study.open("etfs")


def test_unknown_configuration_name_raises(study: Study) -> None:
    """配置名称拼写错误时必须失败，不能静默缩小总体。"""
    with pytest.raises(ValueError, match="not declared"):
        load_model_configs(
            study,
            "linear",
            labels=["fwd_ret_21d"],
            config_names=["ols", "ridge_a1e6"],
        )


def test_selection_returns_exactly_the_named_configurations(study: Study) -> None:
    selected = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols", "ridge_a1000000.0"],
    )
    assert selected.get_column("config_name").to_list() == ["ols", "ridge_a1000000.0"]


def test_catalog_exposes_the_estimator_and_its_parameters(study: Study) -> None:
    """读者应看到 Ridge(alpha=...)，而非不透明的预设名称。"""
    catalog = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
    row = catalog.filter(pl.col("config_name") == "ridge_a1000000.0").row(0, named=True)
    assert row["model_class"] == "Ridge"
    assert row["params"] == "alpha=1000000.0"
    assert catalog.filter(pl.col("config_name") == "ols").row(0, named=True)["params"] == "defaults"


def test_labels_default_to_every_menu_declaring_the_family(study: Study) -> None:
    """总体范围应由训练菜单决定，而非由菜单旁边的常量决定。"""
    labels = declared_labels(study, "linear")
    assert set(labels) == {"fwd_ret_21d", "fwd_ret_5d"}
    everything = load_model_configs(study, "linear")
    assert set(everything.get_column("label").unique()) == set(labels)


def test_a_family_no_menu_declares_raises(study: Study) -> None:
    with pytest.raises(ValueError, match="declares"):
        declared_labels(study, "not_a_family")


def test_requests_carry_only_the_identity_columns(study: Study) -> None:
    """model_class 和 params 面向读者；将它们传给 study.model 会触发异常。"""
    catalog = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols"],
    )
    (request,) = model_requests(study, catalog, execution_tier="canonical")
    assert (request.family, request.label, request.config_name) == ("linear", "fwd_ret_21d", "ols")


def test_population_refuses_to_mix_execution_tiers(study: Study) -> None:
    catalog = load_model_configs(
        study,
        "linear",
        labels=["fwd_ret_21d"],
        config_names=["ols", "ridge_a1000000.0"],
    )
    canonical = model_requests(study, catalog[:1], execution_tier="canonical")
    preview = model_requests(
        study,
        catalog[1:],
        execution_tier="preview",
        preview_reductions={"max_folds": 1},
    )
    with pytest.raises(ValueError, match="mix execution tiers"):
        run_model_population(study, [*canonical, *preview], population_name="mixed")


def test_a_preview_cannot_supersede_a_snapshot(study: Study) -> None:
    """预览总体会随工作区一起丢弃，因此没有可延续的沿袭关系。"""
    catalog = load_model_configs(study, "linear", labels=["fwd_ret_21d"], config_names=["ols"])
    preview = model_requests(
        study,
        catalog,
        execution_tier="preview",
        preview_reductions={"max_folds": 1},
    )
    with pytest.raises(ValueError, match="cannot supersede"):
        run_model_population(
            study, preview, population_name="linear-preview", supersedes="6f061b802c3f"
        )


@pytest.mark.parametrize(
    "case_study",
    [
        "cme_futures",
        "crypto_perps_funding",
        "etfs",
        "fx_pairs",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "sp500_options",
        "us_equities_panel",
        "us_firm_characteristics",
    ],
)
@pytest.mark.parametrize("family", ["linear", "gbm", "tabular_dl", "deep_learning"])
def test_declared_labels_never_leaves_the_sweep(case_study: str, family: str) -> None:
    """扫描未拟合的标签，不得传给会拟合所有已声明标签的笔记本。

    `config/setup.yaml` 声明扫描会拟合哪些标签；训练菜单则声明各标签要拟合什么。`sp500_options` 保留了四个固定期限标签的完整菜单，供 `02_labels` 写入并由诊断笔记本读取，而 `setup.yaml` 已将这些标签从扫描中移除。因此，若默认使用菜单中的全部标签，就会拟合 140 个线性配置，而非 28 个，并将四个扫描范围之外的标签发布到 `12_backtest` 选取的总体中。
    """
    opened = Study.open(case_study)
    in_sweep = set(sweep_labels(opened))
    try:
        labels = declared_labels(opened, family)
    except ValueError:
        return  # 没有扫描标签声明此模型族，这属于有效结果
    assert set(labels) <= in_sweep, (
        f"{case_study} {family}: declared_labels returned labels outside the sweep: "
        f"{sorted(set(labels) - in_sweep)}"
    )
    assert labels, f"{case_study} {family}: declared_labels returned nothing"


def test_sp500_options_fits_only_the_label_its_sweep_declares() -> None:
    """促使制定该规则的案例；通过固定测试，避免菜单修改时悄然恢复旧问题。"""
    opened = Study.open("sp500_options")
    assert sweep_labels(opened) == ("ret_to_expiry",)
    assert declared_labels(opened, "linear") == ("ret_to_expiry",)
    assert load_model_configs(opened, "linear").height == 28
    assert set(load_model_configs(opened, "gbm").get_column("label")) == {"ret_to_expiry"}


def test_narrows_declared_catalog_catches_an_equal_sized_other_population() -> None:
    """仅凭行数不足以区分标准目录和另一组目录。

    `sp500_options` 保留的四个扫描外菜单，恰好与标准菜单拥有相同的 28 个线性配置。因此，仅比较数量会让 `LABELS=["fwd_ret_5d"]` 通过，并允许运行以标准总体名称发布完全不同的成员集合。
    """
    opened = Study.open("sp500_options")
    complete = load_model_configs(opened, "linear")
    other = load_model_configs(opened, "linear", labels=["fwd_ret_5d"])
    assert other.height == complete.height, "the fixture for this test needs equal sizes"
    assert not narrows_declared_catalog(opened, "linear", complete)
    assert narrows_declared_catalog(opened, "linear", other)


def test_narrows_declared_catalog_catches_a_configuration_subset() -> None:
    opened = Study.open("etfs")
    complete = load_model_configs(opened, "linear")
    subset = load_model_configs(opened, "linear", config_names=["ols"])
    assert not narrows_declared_catalog(opened, "linear", complete)
    assert narrows_declared_catalog(opened, "linear", subset)


def test_the_catalog_follows_the_study_not_the_output_root(tmp_path, monkeypatch) -> None:
    """打开 Study 后再设置 ML4T_OUTPUT_DIR，不应改变其菜单内容。

    未指定 workspace 的 `Study.open(case_study)` 会打开只读发布版本；`activate()` 会清除 ML4T_OUTPUT_DIR，以此表明状态。任何之后重新设置该变量的操作——测试集中 autouse 的 `restore_output_root` fixture 会在每次测试后恢复 session 级种子根目录——过去都会将 `load_model_configs` 重定向到该根目录下的 `<case_study>/config`。种子根目录包含 `tests/preset_patches.py` 缩减后的菜单，每个扫描模型族只有两个配置，而非完整菜单。因此，模块级 Study 在文件中的首项测试会读取完整目录，后续测试却都只读到两行。通过 `study.root` 读取，结果就取决于当前 Study 本身。
    """
    opened = Study.open("etfs")
    expected = load_model_configs(opened, "linear", labels=["fwd_ret_21d"])

    decoy = tmp_path / "decoy"
    shutil.copytree(
        Path(opened.root) / "config",
        decoy / "etfs" / "config",
    )
    shutil.copytree(Path(opened.root).parent / "config", decoy / "config")
    menu = decoy / "etfs" / "config" / "training" / "fwd_ret_21d.yaml"
    trimmed = yaml.safe_load(menu.read_text())
    trimmed["linear"] = trimmed["linear"][:2]
    menu.write_text(yaml.safe_dump(trimmed))
    assert len(trimmed["linear"]) < expected.height, "the decoy must be narrower than the menu"

    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(decoy))
    after = load_model_configs(opened, "linear", labels=["fwd_ret_21d"])
    assert after.get_column("config_name").to_list() == expected.get_column("config_name").to_list()

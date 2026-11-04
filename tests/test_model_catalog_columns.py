"""每个配置目录都要说明其所拟合的模型。

所有案例研究发布的配置目录中，每个 GBM 和 TabM 行的 `model_class` 都为空：25 个 LightGBM 预设中有 0 个、4 个 TabM 预设中有 0 个声明该字段，而 ridge 为 11 个中声明了 11 个。`CATALOG_COLUMNS` 包含该列，因此笔记本渲染目录时，读者看到的是空字段。

每个预设声明的值，就是运行登记在 `computation.model.class` 中的字符串。该值从运行器中读取，而非在此重复填写，因此目录和注册表会指向同一个对象；若运行器登记的值发生变化，而预设尚未同步，本测试就会失败。

这些测试与 `test_research_configs.py` 分开，因为它们需要从 `case_studies.utils.gbm` 和 `case_studies.utils.tabular_dl` 导入常量，而这两个模块都会在模块级导入 torch 和 lightgbm。该文件则运行于不包含这两个依赖的 `test-unit` 作业。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from case_studies.research import Study, load_model_configs

_GBM_CASE_STUDIES = (
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
)
_TABULAR_DL_CASE_STUDIES = tuple(
    case_study for case_study in _GBM_CASE_STUDIES if case_study != "nasdaq100_microstructure"
)


@pytest.mark.parametrize("case_study", _GBM_CASE_STUDIES)
def test_every_gbm_configuration_names_the_model_the_run_records(case_study: str) -> None:
    """目录与注册表必须为同一个对象使用相同名称。

    所有案例研究中的 GBM 行，其 `model_class` 都为空。因此，发布的配置表中该列为空，而它描述的运行却在 `computation.model.class` 中登记了 ``lightgbm.Booster``。从运行器中读取常量而非在此重复填写字符串，才会让两者保持关联：若运行器记录的值改变，而预设尚未同步，本测试就会失败。
    """
    from case_studies.utils.gbm import GBM_MODEL_CLASS

    catalog = load_model_configs(Study.open(case_study), "gbm")
    assert catalog.height > 0
    assert catalog.get_column("model_class").to_list() == [GBM_MODEL_CLASS] * catalog.height


@pytest.mark.parametrize("case_study", _TABULAR_DL_CASE_STUDIES)
def test_every_tabm_configuration_names_the_model_the_run_records(case_study: str) -> None:
    from case_studies.utils.tabular_dl import TABM_MODEL_CLASS

    catalog = load_model_configs(Study.open(case_study), "tabular_dl")
    assert catalog.height > 0
    assert catalog.get_column("model_class").to_list() == [TABM_MODEL_CLASS] * catalog.height


def test_the_tabular_dl_family_fits_two_models_and_the_catalog_separates_them() -> None:
    """`model_class` 在 `tabular_dl` 内区分了真实的模型差异，因此正确做法是声明该字段，而非删除该列。

    `tabpfn` 是同一家族中使用另一种模型拟合的预设：`_run_tabpfn_fold` 会构建 `TabPFNRegressor`，而 `_resolve_tabm_config` 会在标准路径拒绝它，正是因为它并非 TabM。目前没有训练菜单声明该预设，因此空列掩盖了配置目录中其他位置都未体现的差异。
    """
    from case_studies.utils.tabular_dl import TABM_MODEL_CLASS, TABPFN_MODEL_CLASS

    assert TABPFN_MODEL_CLASS != TABM_MODEL_CLASS
    preset_dir = Path(__file__).resolve().parents[1] / "case_studies" / "config" / "tabm"
    declared = {
        path.stem: (yaml.safe_load(path.read_text()) or {}).get("model_class")
        for path in sorted(preset_dir.glob("*.yaml"))
    }
    assert declared.pop("tabpfn") == TABPFN_MODEL_CLASS
    assert set(declared.values()) == {TABM_MODEL_CLASS}


def test_declaring_the_model_class_moves_no_training_identity() -> None:
    """目录中的列是面向读者的说明，不是拟合内容的声明。

    `computation` 会整体参与哈希，因此若将键加入其中，就会改变所有注册表中的已登记 GBM 和 TabM 行的身份，全域共涉及 268 次和 54 次运行。两个运行器都只会从预设读取固定字段，而 `model_class` 不在任一字段列表中，因此这 268 和 54 次运行的身份保持不变。

    本测试固定的是字段位置，而非字段值。预设中 `params` 下的所有内容都会传递给估计器：`gbm.py` 会将 `dict(config["params"])` 直接传给 `lgb.train`，`tabular_dl.py` 则会将其展开到 `computation.model.params`。因此，若将 `model_class` 声明在更低一层，既会改变身份，也会作为未知参数传给 LightGBM。
    """
    from case_studies.utils.tabular_dl import _build_tabm_training_spec

    config_root = Path(__file__).resolve().parents[1] / "case_studies" / "config"
    presets = sorted((config_root / "lgb").glob("*.yaml")) + sorted(
        (config_root / "tabm").glob("*.yaml")
    )
    assert len(presets) == 29
    for path in presets:
        preset = yaml.safe_load(path.read_text())
        assert preset["model_class"], path
        assert "model_class" not in (preset.get("params") or {}), path

    def _spec(config: dict) -> dict:
        return _build_tabm_training_spec(
            config,
            label_col="fwd_ret_21d",
            n_folds=3,
            feature_names=["a", "b"],
            eval_label_col=None,
            task_type="regression",
            class_values=None,
            runtime_spec={"device": "cpu", "num_threads": 1, "seed": 42},
            seed=42,
        )

    declared = yaml.safe_load((config_root / "tabm" / "tabm_s.yaml").read_text())
    declared["config_name"] = "tabm_s"
    undeclared = {key: value for key, value in declared.items() if key != "model_class"}
    assert _spec(declared) == _spec(undeclared)

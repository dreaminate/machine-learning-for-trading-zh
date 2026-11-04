"""`_patch_presets_for_testing` 会向预设副本写入哪些内容。

在 PatchTST 需要设置窗口后，表格结构才由扁平变为嵌套，而 `lookback` 位于 `params` 中。浅层的 `dict.update` 会替换整个区块，包括 `architecture`；`deep_learning.py` 会直接索引该字段且没有默认值，因此会构造出与预设名称不符的网络。虽然不会抛出异常，但运行实际拟合的将是另一个模型。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tests.preset_patches import (
    _TEST_PRESET_PATCHES,
    _patch_presets_for_testing,
    _spread,
    _trim_label_configs,
)


def _write(config_dir: Path, model_type: str, preset: dict) -> Path:
    model_dir = config_dir / model_type
    model_dir.mkdir(parents=True)
    path = model_dir / f"{model_type}.yaml"
    path.write_text(yaml.safe_dump(preset))
    return path


class TestNestedParams:
    def test_a_params_override_merges_and_keeps_its_siblings(self, tmp_path):
        path = _write(
            tmp_path,
            "patchtst",
            {
                "batch_size": 2048,
                "n_epochs": 100,
                "params": {
                    "architecture": "patchtst",
                    "d_model": 64,
                    "lookback": 60,
                    "n_heads": 4,
                    "patch_size": 16,
                },
            },
        )
        _patch_presets_for_testing(tmp_path)
        written = yaml.safe_load(path.read_text())

        assert written["params"]["lookback"] == 24
        assert written["params"] == {
            "architecture": "patchtst",
            "d_model": 64,
            "lookback": 24,
            "n_heads": 4,
            "patch_size": 16,
        }
        assert written["n_epochs"] == 2
        assert written["batch_size"] == 2048, "the batch is a production number and is not patched"

    def test_a_flat_entry_leaves_params_untouched(self, tmp_path):
        """nlinear 未声明 `params` 覆盖项，因此其参数区块必须完整保留。"""
        params = {"architecture": "nlinear", "dropout": 0.1, "lookback": 60}
        path = _write(tmp_path, "nlinear", {"n_epochs": 100, "params": dict(params)})
        _patch_presets_for_testing(tmp_path)
        written = yaml.safe_load(path.read_text())

        assert written["params"] == params
        assert written["n_epochs"] == 2


class TestTableShape:
    def test_every_params_override_is_a_dict(self):
        """若 `params` 下出现标量，就会悄然替换整个合并目标区块。"""
        for model_type, overrides in _TEST_PRESET_PATCHES.items():
            nested = overrides.get("params")
            assert nested is None or isinstance(nested, dict), model_type

    def test_no_entry_patches_architecture(self):
        """补丁器用于缩减工作量；改为指定另一个网络并不属于缩减工作量。"""
        for model_type, overrides in _TEST_PRESET_PATCHES.items():
            assert "architecture" not in (overrides.get("params") or {}), model_type


class TestTheTrimSpansTheMenu:
    """`_trim_label_configs` 会从扫描所用模型菜单中移除哪些配置。

    训练菜单是一条配置路径：线性模型族从 ``ols`` 开始，逐步提高 ridge 和 lasso 惩罚项，直到 ``enet_f0.85``；GBM 模型族则从默认配置开始，逐步增加叶节点数。这条路径开头的双配置组合必然包含无法区分的配置，夹具连续一年都选中了该组合：加密货币的 ``fwd_ret_8h`` 菜单共有 28 项，而 CI 比较的是 ``ols`` 与 ``ridge_a0.001``，两者的秩 IC 在注册表记录的所有位数上完全相同，因为如此小的惩罚项不会改变预测排序。
    """

    def _menu(self, tmp_path: Path, family: str, names: list[str]) -> Path:
        training = tmp_path / "training"
        training.mkdir(parents=True)
        path = training / "fwd_ret_8h.yaml"
        path.write_text(yaml.safe_dump({family: [{"name": n} for n in names]}))
        return path

    def test_the_kept_configs_are_the_ends_of_the_menu(self, tmp_path):
        path = self._menu(tmp_path, "linear", [f"c{i}" for i in range(28)])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["linear"]]
        assert kept == ["c0", "c27"]

    def test_the_head_two_are_not_what_survives(self, tmp_path):
        """本测试替代的回归情况：对实际加密货币菜单使用 `configs[:2]`。"""
        names = ["ols", "ridge_a0.001", "ridge_a0.01", "lasso_f0.015", "enet_f0.85"]
        path = self._menu(tmp_path, "linear", names)
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["linear"]]
        assert kept == ["ols", "enet_f0.85"]
        assert "ridge_a0.001" not in kept

    def test_a_menu_no_longer_than_the_budget_is_left_alone(self, tmp_path):
        path = self._menu(tmp_path, "gbm", ["default_mse", "leaves_63_huber"])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["gbm"]]
        assert kept == ["default_mse", "leaves_63_huber"]

    def test_an_untrimmed_family_keeps_every_config(self, tmp_path):
        """深度学习配置映射到专用笔记本，因此不适用该运行预算。"""
        path = self._menu(tmp_path, "deep_learning", ["lstm", "tcn", "nlinear", "patchtst"])
        _trim_label_configs(tmp_path)

        kept = [entry["name"] for entry in yaml.safe_load(path.read_text())["deep_learning"]]
        assert len(kept) == 4

    def test_the_spread_is_evenly_spaced_for_any_budget(self):
        assert _spread(list(range(9)), 3) == [0, 4, 8]
        assert _spread(list(range(9)), 1) == [0]
        assert _spread([7], 2) == [7]

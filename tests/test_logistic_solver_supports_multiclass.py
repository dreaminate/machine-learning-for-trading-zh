"""共享逻辑回归预设不得固定使用 `liblinear`，因为这些标签是多分类的。

四个案例研究会拟合 `logistic_l1_*` 预设，其方向标签包含三个取值（-1、0、1），而非两个。scikit-learn 1.8 会将多分类 `liblinear` 变成硬错误；#740 已将本仓库的最低版本提高到 1.7，因此再过一个版本，弃用项就会导致上述所有案例研究无法运行。

第二个原因是速度问题，这也是实际耗时的来源。`liblinear` 使用单线程坐标下降，在此数据上的复杂度约为 N^1.4。对 nasdaq100_microstructure 的 `fwd_dir_15m` 面板进行测量，C=100 时 L1 在 400k 行上耗时 144.4 秒，在 1.2M 行上耗时 716.9 秒；而 `saga` 在 `tol=1e-2` 时分别耗时 11.0 秒和 44.8 秒。按此推算，完整 16.9M 行数据下每个配置约需 8 小时，而 saga 约需 20 分钟；事实上，`06_linear` 曾运行 7 小时 23 分钟后被终止，当时恰好还剩这两个配置未完成。

本测试要拒绝的补救方案正是 `OneVsRestClassifier(liblinear)`。它能在完全保留目标函数的情况下消除弃用警告，因为 liblinear 多分类本就采用 one-vs-rest；因此这种方案仍会耗时 8 小时。

参考：ml4t/agent-workspace#1040。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PRESETS = Path(__file__).resolve().parents[1] / "case_studies" / "config" / "logistic"
# 根据惩罚项开始生效的区间设置两档容差，并分别进行测量。
#
# 弱惩罚（C >= 1）：saga 需要比坐标下降更宽松的容差才能收敛。在 1e-4 和 1e-3 时，所有测试规模都会达到迭代上限；在 1e-2 时，22 至 29 次迭代即可收敛，与 liblinear 在 1e-4 时所需次数相近。
#
# 强惩罚（C <= 0.1）：1e-2 虽能收敛，但系数只是接近零，而非恰为零；因此 `coef_ != 0` 会将这些系数视为非零。在 C=0.01 时，有 24 个精确零值，另有 52 个小于 1e-8 的值；而 liblinear 两类各有 40 个。在 1e-3 时，两种算法的计数相同；在所有已测 C 值上，saga 都比 liblinear 更稀疏。本扫描较小 C 区间的目的正是获得稀疏性，因此此区间使用更严格的容差。
LOOSE_TOL = 0.01
TIGHT_TOL = 0.001
# 惩罚项从此处开始强到足以使系数残留问题产生影响。
TIGHT_TOL_MAX_C = 0.1


def _c_of(preset: Path) -> float:
    return float(yaml.safe_load(preset.read_text())["params"]["C"])


def _presets() -> list[Path]:
    return sorted(PRESETS.glob("logistic_l1_*.yaml"))


def test_the_l1_presets_are_present() -> None:
    """若 glob 为空，门控就会不经检查直接通过。"""
    assert len(_presets()) >= 6, f"expected the six shared L1 presets, found {_presets()}"


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_no_l1_preset_pins_liblinear(preset: Path) -> None:
    params = yaml.safe_load(preset.read_text())["params"]
    assert params["solver"] != "liblinear", (
        f"{preset.name} pins liblinear, which scikit-learn 1.8 refuses for the three-class "
        "direction labels these presets are fitted on, and which does not finish on a "
        "16.9M-row panel. Use saga."
    )
    assert params["solver"] == "saga", (
        f"{preset.name} uses {params['solver']!r}. saga is the solver scikit-learn "
        "recommends for large-n L1 and the only one measured to converge here."
    )


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_each_l1_preset_sets_the_tolerance_saga_needs(preset: Path) -> None:
    """若保留默认值 1e-4，saga 在尝试过的任何迭代上限内都无法收敛。"""
    params = yaml.safe_load(preset.read_text())["params"]
    expected = TIGHT_TOL if _c_of(preset) <= TIGHT_TOL_MAX_C else LOOSE_TOL
    assert params.get("tol") == expected, (
        f"{preset.name} sets tol={params.get('tol')}, expected {expected}. At C<=0.1 the "
        "penalty binds and 1e-2 strands coefficients near zero rather than at zero, which "
        "blunts the sparsity the sweep exists to show; at C>=1 saga does not converge at "
        "any tolerance tighter than 1e-2."
    )
    assert params.get("max_iter", 0) >= 200, (
        f"{preset.name} caps iterations below the 22-29 saga needed plus headroom"
    )

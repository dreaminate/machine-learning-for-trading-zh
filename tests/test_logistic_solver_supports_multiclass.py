"""No shared logistic preset may pin `liblinear`, because these labels are multiclass.

Four case studies fit the `logistic_l1_*` presets, and their direction labels take three
values (-1, 0, 1) rather than two. scikit-learn 1.8 makes multiclass `liblinear` a hard
error, and #740 already moved this repo's floor to 1.7, so the deprecation is one release
away from breaking every one of them.

Speed is the second reason and it is the one that was actually costing time. `liblinear` is
single-threaded coordinate descent scaling about N^1.4 on this data. Measured on
nasdaq100_microstructure's `fwd_dir_15m` panel, L1 at C=100: 144.4 s at 400k rows and 716.9 s
at 1.2M, against 11.0 s and 44.8 s for `saga` at `tol=1e-2`. That extrapolates to roughly
eight hours per configuration at the full 16.9M rows against about twenty minutes - and
`06_linear` did run 7h23m before being killed with exactly these two configurations
unfinished.

`OneVsRestClassifier(liblinear)` is the fix this test is written to refuse. It silences the
deprecation while preserving the objective exactly, because liblinear multiclass already is
one-vs-rest - so it keeps the eight hours.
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

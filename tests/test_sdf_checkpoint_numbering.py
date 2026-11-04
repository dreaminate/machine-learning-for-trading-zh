"""SDF checkpoint 日程及相关两种编号方案的约定。

预设字段 `checkpoint_epochs` 使用条件阶段相对编号：模型配置只根据 `n_epochs_cond` 对其校验。运行发布的 checkpoint 标签使用全局编号：
`n_epochs_unc` 加上条件阶段 epoch。代码库中的所有预设都采用全局编号；canonical 路径会拒绝它们，而 preview 路径会通过，因为
`resolve_checkpoint_epochs` 静默丢弃了暴露编号不匹配的条目。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from case_studies.utils.latent_factors.common import resolve_checkpoint_epochs

REPO = Path(__file__).resolve().parents[1]
SHARED_PRESET = REPO / "case_studies" / "config" / "sdf" / "sdf.yaml"
CASE_STUDIES = (
    "cme_futures",
    "etfs",
    "sp500_equity_option_analytics",
    "us_equities_panel",
    "us_firm_characteristics",
)


def _shared_defaults() -> dict:
    return yaml.safe_load(SHARED_PRESET.read_text())


def _case_study_preset(case_study: str) -> dict:
    document = yaml.safe_load(
        (REPO / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    block = document["modeling"]["latent_factors"]["model_kwargs"]["sdf"]
    return {**_shared_defaults(), **block}


def _presets() -> list[tuple[str, dict]]:
    return [("config/sdf/sdf.yaml", _shared_defaults())] + [
        (case_study, _case_study_preset(case_study)) for case_study in CASE_STUDIES
    ]


def _published_labels(preset: dict) -> list[int]:
    """复现 SDF 分支中的 `_resolve_latent_checkpoints`。"""
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    physical = resolve_checkpoint_epochs(
        max(unc, cond),
        checkpoint_interval=None,
        checkpoint_epochs=[int(epoch) for epoch in preset["checkpoint_epochs"]],
    )
    labels = {epoch for epoch in physical if epoch <= unc}
    labels |= {unc + epoch for epoch in physical if epoch <= cond}
    return sorted(labels)


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_is_within_its_conditional_budget(name: str, preset: dict) -> None:
    """canonical 路径会把原始预设交给模型配置，由它根据 `n_epochs_cond` 校验。超出该预算的预设会在生产运行中失败，而不是在审阅中失败。"""
    cond = int(preset["n_epochs_cond"])
    declared = [int(epoch) for epoch in preset["checkpoint_epochs"]]
    assert max(declared) <= cond, f"{name}: {max(declared)} exceeds n_epochs_cond {cond}"


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_declares_exactly_the_schedule_that_runs(name: str, preset: dict) -> None:
    """声明列表必须与实际解析出的列表一致。

    仅断言发布的标签并不起作用；原因是 `include_final` 会追加 `max_epoch`，因此 `[256,512,768]`、
    `[256,512,768,1024]` 和 `[256,512,768,1024,1280]` 最终发布的标签完全相同。被截短的预设在日程中不可见，却仍会改变训练身份，
    因为进入 spec 的是声明列表。
    """
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    declared = [int(epoch) for epoch in preset["checkpoint_epochs"]]
    physical = resolve_checkpoint_epochs(
        max(unc, cond), checkpoint_interval=None, checkpoint_epochs=declared
    )
    assert declared == physical, name


@pytest.mark.parametrize(
    "name,preset", _presets(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_every_sdf_preset_publishes_the_full_conditional_horizon(name: str, preset: dict) -> None:
    """最终发布的标签必须是全局编号下条件阶段的终点。这是编号转换必须保持的性质。"""
    unc = int(preset["n_epochs_unc"])
    cond = int(preset["n_epochs_cond"])
    assert _published_labels(preset)[-1] == unc + cond, name


def test_out_of_range_checkpoint_is_refused_not_dropped() -> None:
    """静默过滤正是全局编号预设得以通过审阅的原因。"""
    with pytest.raises(ValueError, match=r"must be within 1\.\.1024"):
        resolve_checkpoint_epochs(
            1024, checkpoint_interval=None, checkpoint_epochs=[256, 512, 768, 1024, 1280]
        )


def test_in_range_checkpoints_resolve_unchanged() -> None:
    assert resolve_checkpoint_epochs(
        1024, checkpoint_interval=None, checkpoint_epochs=[256, 512, 768, 1024]
    ) == [256, 512, 768, 1024]


def test_beta_schedule_is_a_separate_budget_and_is_left_alone() -> None:
    """`beta_checkpoint_epochs` 根据 `beta_n_epochs` 而非 `n_epochs_cond` 校验，且当前已恰好达到预算。
    它与 `n_epochs_unc` 共享数值 256 只是巧合；若为此改编号，反而会破坏它。"""
    for name, preset in _presets():
        beta_total = int(preset["beta_n_epochs"])
        beta_epochs = [int(epoch) for epoch in preset["beta_checkpoint_epochs"]]
        assert max(beta_epochs) == beta_total, name
        assert (
            resolve_checkpoint_epochs(
                beta_total, checkpoint_interval=None, checkpoint_epochs=beta_epochs
            )
            == beta_epochs
        ), name

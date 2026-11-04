"""笔记本查找自身拟合结果时，必须构造该拟合登记时使用的身份。

``run_dl_cv`` 会通过 ``sequence_identity_params``（``deep_learning.py``）构造所有登记身份，并将结果作为 ``extra_params`` 传给
``build_training_spec``。笔记本若要查找已有拟合——用于跳过重新拟合，或在重新拟合后重建 checkpoint 曲线——就必须生成相同的
``training_hash``；将构造器字段抄成字面值会破坏这一点。``darts_forecasting.py`` 直接说明了后果：“any field in one and not the other means the lookup can never find the registration”。

这件事已经发生过，而且造成的失败并非缓存未命中后多做一次拟合。#620 将 ``device`` 纳入身份计算；``etfs/09_dl_lstm`` 和
``10_dl_tsmixer`` 手写的 lookup 字典却没有它。配置会完成训练，并以包含 device 的哈希登记；但训练后重建查询仍然找不到结果——
因此运行付出拟合成本后，仍以 "Training completed but registered checkpoints are incomplete" 失败。

``test_sequence_identity_roundtrip.py`` 固定了构造器写入身份的内容，并明确说明不会检查调用点，因为测试文件中的抄录内容拿来与构造器比较，
等于让文件与自身比较。此文件检查另一半：它读取笔记本源码，因此只有笔记本发生改动后才会通过。

此处检查参数由哪个函数产生，而非包含哪些字段。若断言字段清单，每次新增字段都要更新测试，这会在另一层重现同一种抄录缺陷。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BUILDER = "sequence_identity_params"
SPEC = "build_training_spec"


def _notebooks() -> list[Path]:
    """同时登记并查找 sequence 拟合结果的案例研究笔记本。

    登记时通过构造器调用 ``run_dl_cv``，而手写 lookup 调用 ``build_training_spec``。只执行其中一项的笔记本没有可供比较的配对调用。
    """
    return [
        path
        for path in sorted(REPO.glob("case_studies/*/[0-9]*.py"))
        if "run_dl_cv" in (source := path.read_text(encoding="utf-8")) and SPEC in source
    ]


def _builder_names(tree: ast.Module) -> set[str]:
    """返回模块中所有绑定到 ``sequence_identity_params`` 调用结果的名称。"""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) != BUILDER:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                bound.add(target.id)
    return bound


def _transcribed_lookups(path: Path) -> list[int]:
    """返回 ``build_training_spec`` 调用中身份值并非来自构造器的行号。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bound = _builder_names(tree)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) != SPEC:
            continue
        for keyword in node.keywords:
            if keyword.arg != "extra_params":
                continue
            value = keyword.value
            if isinstance(value, ast.Call):
                called = value.func
                name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", None)
                if name == BUILDER:
                    continue
            elif isinstance(value, ast.Name) and value.id in bound:
                continue
            offenders.append(node.lineno)
    return offenders


@pytest.mark.parametrize("path", _notebooks(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_the_lookup_identity_comes_from_the_builder(path: Path) -> None:
    offenders = _transcribed_lookups(path)
    assert not offenders, (
        f"{path.relative_to(REPO)} builds a lookup spec at line(s) {offenders} without going "
        f"through {BUILDER}, so any identity-bearing field the builder adds - device, among "
        "others - is missing from the hash it queries and the lookup can never find the "
        "registration."
    )


def test_the_check_finds_a_transcribed_dict(tmp_path: Path) -> None:
    """防护必须能在目标错误形态下失败，而不只是适用于当前代码形态。"""
    path = tmp_path / "09_dl_example.py"
    path.write_text(
        "spec = build_training_spec('deep_learning', 'lstm', 'y', "
        "extra_params={'batch_size': 512})\n",
        encoding="utf-8",
    )
    assert _transcribed_lookups(path) == [1]


def test_a_name_bound_to_the_builder_passes(tmp_path: Path) -> None:
    path = tmp_path / "09_dl_example.py"
    path.write_text(
        "params = sequence_identity_params(cfg, device=d)\n"
        "spec = build_training_spec('deep_learning', 'lstm', 'y', extra_params=params)\n",
        encoding="utf-8",
    )
    assert _transcribed_lookups(path) == []

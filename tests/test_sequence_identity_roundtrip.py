"""笔记本为 sequence 拟合生成的配置，必须与 ``run_dl_cv`` 用于登记的配置完全一致。

``run_dl_cv`` 会通过 ``sequence_identity_params`` 构造所有登记身份。笔记本若要查找已有拟合结果，就必须构造相同身份；唯一稳妥的方式是
调用同一个函数，而非抄录它的字段。抄录方式在新增字段前看似可行——``darts_forecasting.py`` 明确指出：“any field in one and not the other means the lookup
can never find the registration”。

这件事已经发生过。PR #620 将 ``device`` 纳入身份计算，而 etfs 的两本笔记本手写了不含该字段的查询 spec。问题并非缓存未命中后多做一次拟合：
配置会完成训练，并以包含 device 的哈希登记；但训练后重建查询仍然找不到结果，最终引发 "Training completed but registered checkpoints are incomplete"。

这些测试固定构造器的约定——哪些字段参与身份计算，哪些字段不参与——使得相关更改能在此处失败，而非等到生产笔记本运行时才暴露。

本测试有意**不**断言 ``etfs/09_dl_lstm`` 和 ``10_dl_tsmixer`` 当前实际传入了什么。若测试将构造器与此处抄录的调用参数比较，实际上是在让本文件
与自身比较：无论笔记本如何变化，测试都会保持绿色，因此无法发现它表面上要检查的漂移。验证这些调用确实到达登记逻辑的检查，应放在将它们改为使用
``sequence_identity_params`` 的提交中；届时测试变绿是因为笔记本改动，而非抄录内容发生变化。
"""

from __future__ import annotations

from typing import Any

import pytest

from case_studies.utils.deep_learning import sequence_identity_params

INPUT_DATA_SPEC = {"features": "abc123", "labels": "def456"}

TORCH_CONFIG: dict[str, Any] = {
    "family": "deep_learning",
    "config_name": "lstm_h64",
    "architecture": "lstm",
    "batch_size": 512,
    "params": {"lookback": 60, "hidden_size": 64},
}

DARTS_CONFIG: dict[str, Any] = {
    "family": "deep_learning",
    "config_name": "tsmixer",
    "architecture": "tsmixer",
    "params": {"lookback": 60},
}


def _canonical(config: dict[str, Any], device: str = "cuda") -> dict[str, Any]:
    params = sequence_identity_params(
        config,
        identity_params={"n_epochs": 20},
        input_data_spec=INPUT_DATA_SPEC,
        label_col="fwd_ret_21d",
        case_study="etfs",
        max_train_sequences=0,
        device=device,
    )
    assert params is not None
    return params


def test_the_device_is_part_of_the_identity() -> None:
    """同一配置的 CPU 拟合与 GPU 拟合并非同一次拟合。

    两者使用不同 kernel、归约顺序和非确定性特征。若共用同一哈希，已完成的 CPU 运行就会满足“已完成”检查，跳过 GPU 拟合，并将结果登记到
    实际没有使用的设备名下。
    """
    assert _canonical(TORCH_CONFIG, device="cpu") != _canonical(TORCH_CONFIG, device="cuda")
    assert _canonical(TORCH_CONFIG, device="cpu")["device"] == "cpu"
    assert _canonical(TORCH_CONFIG, device="gpu")["device"] == "cuda"


def test_the_device_index_is_not_part_of_the_identity() -> None:
    """``cuda:0`` 和 ``cuda:1`` 对数值来源作出的是相同声明。"""
    assert _canonical(TORCH_CONFIG, device="cuda:0") == _canonical(TORCH_CONFIG, device="cuda:1")


@pytest.mark.parametrize("config", [TORCH_CONFIG, DARTS_CONFIG], ids=["torch", "darts"])
def test_the_builder_is_the_only_thing_that_reproduces_itself(config: dict[str, Any]) -> None:
    """在两个 backend 上，使用相同参数调用两次都应得到一致结果。

    若缺少此项，上方测试可能在一个本身不稳定的构造器上通过；那会破坏所有查询，而不只是手写 spec 的查询。
    """
    assert _canonical(config) == _canonical(config)
    assert "device" in _canonical(config)


def test_an_undeclared_stride_writes_no_key_so_no_registered_run_rekeys() -> None:
    """`computation` 会整体参与哈希，因此写入值为零的新键也会改变所有哈希。

    只有 nasdaq100_microstructure 声明了 window stride。若给另外八个案例研究写入
    `train_sequence_stride: 0`，就会为一个它们都不会使用的字段重新生成所有已登记 sequence 运行的哈希；
    `reference/operating-rules.md` 将其称为本项目中代价最高的错误。
    """
    assert "train_sequence_stride" not in _canonical(TORCH_CONFIG)
    assert "train_sequence_stride" not in _canonical(DARTS_CONFIG)


def test_a_declared_stride_is_part_of_the_identity() -> None:
    """窗口间隔不同的两次拟合，应视为不同拟合。

    两者看到的训练集不同，因此不能共用 training_hash；声明 cap 所依据的也是同一原则。
    """
    for config in (TORCH_CONFIG, DARTS_CONFIG):
        strided = sequence_identity_params(
            config,
            identity_params={"n_epochs": 20},
            input_data_spec=INPUT_DATA_SPEC,
            label_col="fwd_ret_21d",
            case_study="etfs",
            max_train_sequences=0,
            train_sequence_stride=15,
            device="cuda",
        )
        assert strided is not None
        assert strided["train_sequence_stride"] == 15
        assert strided != _canonical(config)

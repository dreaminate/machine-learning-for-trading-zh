"""测试 ``data/download_all.py`` 的分发逻辑。

测试执行真实 ``main()`` 控制流，但把网络边界 ``run_download_script``（通过 shell
调用各下载器）替换为调用记录器，因此不启动子进程，也不访问网络。测试固定各模式
应分发的数据集，这一层曾在 #361 修正中静默失效：

- ``--free-only`` 必须跳过需要 API key 的宏观与 FX 数据集，同时保留核心数据、
  因子和公司特征下载；
- ``--skip-firm-characteristics`` 必须跳过约 1.5 GB 的学术数据；
- 公司特征下载器必须直接调用，不能只传 ``--convert``；旧行为会对尚未下载的数据
  执行转换；
- 每个被分发的脚本都必须携带选定的 ``--data-path``。
"""

from __future__ import annotations

import sys

import pytest

import data.download_all as da


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    """用调用记录器替换 ``run_download_script``，并禁用 dotenv 副作用。"""
    calls: list[tuple[str, list]] = []

    def _record(script_name, extra_args=None):
        calls.append((script_name, list(extra_args or [])))
        return True

    monkeypatch.setattr(da, "run_download_script", _record)
    monkeypatch.setattr(da, "load_dotenv", lambda *a, **k: None)
    return calls


def _run(monkeypatch, tmp_path, *cli):
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--data-path", str(tmp_path), *cli])
    da.main()


def _names(calls):
    return {name for name, _ in calls}


def test_free_only_dispatches_core_and_factors(recorder, monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "--free-only")
    names = _names(recorder)
    # 核心案例数据集、免费因子与公司特征
    assert {
        "etfs.py",
        "crypto.py",
        "prediction_markets.py",
        "cot.py",
        "ff_factors.py",
        "aqr_factors.py",
        "firm_characteristics.py",
    } <= names
    # free-only 模式不得分发需要 API key、付费或大体量的数据集
    assert "macro.py" not in names
    assert "fx_pairs.py" not in names
    assert "us_equities.py" not in names


def test_skip_firm_characteristics(recorder, monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "--free-only", "--skip-firm-characteristics")
    assert "firm_characteristics.py" not in _names(recorder)
    # 其余免费层数据仍应运行
    assert "etfs.py" in _names(recorder)


def test_firm_characteristics_invoked_without_convert(recorder, monkeypatch, tmp_path):
    """公司特征必须直接下载，不能只使用 ``--convert``。"""
    _run(monkeypatch, tmp_path, "--free-only")
    fc = [args for name, args in recorder if name == "firm_characteristics.py"]
    assert len(fc) == 1
    assert "--convert" not in fc[0]
    assert "--data-path" in fc[0]


def test_core_mode_adds_api_key_datasets(recorder, monkeypatch, tmp_path):
    """默认 core 模式还应分发使用免费 API key 的数据集。"""
    _run(monkeypatch, tmp_path)  # 不传 --free-only
    names = _names(recorder)
    assert "macro.py" in names
    assert "fx_pairs.py" in names
    # 但仍不分发仅属于 --all 的历史股票数据
    assert "us_equities.py" not in names


def test_every_dispatch_carries_selected_data_path(recorder, monkeypatch, tmp_path):
    """所有被分发脚本都必须显式收到数据根目录，不能自行猜测。"""
    _run(monkeypatch, tmp_path, "--free-only")
    for name, args in recorder:
        assert str(tmp_path) in args, f"{name} did not receive the data path: {args}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

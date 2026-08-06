"""测试 ``list_etfs``、``list_crypto_perps`` 与 ``list_fx_pairs``。

测试方式与 ``test_futures_loader.py`` 一致：各 loader 在 import 时绑定
``ML4T_DATA_PATH``，因此修改模块符号，而不是环境变量。

这些辅助函数从各数据集 parquet 中列举标的池，是数据清单与第 2 章 EDA notebook
判断“本地有哪些数据”的规范接口。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from data.crypto import loader as crypto_loader
from data.etfs import loader as etfs_loader
from data.exceptions import DataNotFoundError
from data.fx import loader as fx_loader


def _write_symbol_parquet(path: Path, symbols: list[str]) -> None:
    """写入只含 ``symbol`` 与占位数值列的最小 parquet。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": symbols, "close": [1.0] * len(symbols)}).write_parquet(path)


# -----------------------------------------------------------------------------
# list_etfs
# -----------------------------------------------------------------------------


@pytest.fixture
def etfs_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(etfs_loader, "ML4T_DATA_PATH", tmp_path)
    return tmp_path


def test_list_etfs_returns_sorted_unique_symbols(etfs_isolated) -> None:
    _write_symbol_parquet(
        etfs_isolated / "etfs" / "market" / "etf_universe.parquet",
        # 有意保持乱序并包含重复值
        ["SPY", "QQQ", "AGG", "SPY", "IWM"],
    )
    assert etfs_loader.list_etfs() == ["AGG", "IWM", "QQQ", "SPY"]


def test_list_etfs_raises_when_parquet_missing(etfs_isolated) -> None:
    with pytest.raises(DataNotFoundError, match="ETF Universe"):
        etfs_loader.list_etfs()


# -----------------------------------------------------------------------------
# list_crypto_perps
# -----------------------------------------------------------------------------


@pytest.fixture
def crypto_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(crypto_loader, "ML4T_DATA_PATH", tmp_path)
    return tmp_path


def test_list_crypto_perps_returns_sorted_unique_symbols(crypto_isolated) -> None:
    _write_symbol_parquet(
        crypto_isolated / "crypto" / "market" / "perps_1h.parquet",
        ["BTCUSDT", "ETHUSDT", "ADAUSDT", "BTCUSDT"],
    )
    assert crypto_loader.list_crypto_perps() == ["ADAUSDT", "BTCUSDT", "ETHUSDT"]


def test_list_crypto_perps_raises_when_parquet_missing(crypto_isolated) -> None:
    with pytest.raises(DataNotFoundError, match="Crypto Perpetuals"):
        crypto_loader.list_crypto_perps()


# -----------------------------------------------------------------------------
# list_fx_pairs
# -----------------------------------------------------------------------------


@pytest.fixture
def fx_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(fx_loader, "ML4T_DATA_PATH", tmp_path)
    return tmp_path


def test_list_fx_pairs_default_probes_daily(fx_isolated) -> None:
    _write_symbol_parquet(
        fx_isolated / "fx" / "market" / "daily.parquet",
        ["EUR_USD", "GBP_USD", "USD_JPY"],
    )
    assert fx_loader.list_fx_pairs() == ["EUR_USD", "GBP_USD", "USD_JPY"]


def test_list_fx_pairs_4h_uses_separate_parquet(fx_isolated) -> None:
    _write_symbol_parquet(
        fx_isolated / "fx" / "market" / "4h.parquet",
        ["AUD_JPY", "AUD_NZD"],
    )
    assert fx_loader.list_fx_pairs(frequency="4h") == ["AUD_JPY", "AUD_NZD"]


def test_list_fx_pairs_raises_when_parquet_missing(fx_isolated) -> None:
    with pytest.raises(DataNotFoundError, match="FX Pairs"):
        fx_loader.list_fx_pairs()


def test_list_fx_pairs_rejects_unknown_frequency(fx_isolated) -> None:
    with pytest.raises(ValueError, match="frequency must be"):
        fx_loader.list_fx_pairs(frequency="hourly")


# -----------------------------------------------------------------------------
# 从 data/__init__.py 重新导出
# -----------------------------------------------------------------------------


def test_list_helpers_are_exported_from_data_package() -> None:
    """三个 ``list_*()`` 辅助函数都必须支持 ``from data import ...``。

    这样数据清单调用方无需了解子模块布局。
    """
    import data

    assert hasattr(data, "list_etfs")
    assert hasattr(data, "list_crypto_perps")
    assert hasattr(data, "list_fx_pairs")
    assert "list_etfs" in data.__all__
    assert "list_crypto_perps" in data.__all__
    assert "list_fx_pairs" in data.__all__

"""专用期权核算身份包含结算制度保护条件。

该保护条件决定跨越公司行动持有的头寸，是按重述后的标的价格结算挂牌行权价，还是转入清算路径；两者记账的收益不同。若哈希规格未记录此条件，保护条件加入前完成的运行就可能在之后从注册表中返回，导致修正后的引擎仍提供修正前的数值。
"""

from __future__ import annotations

import pytest

from case_studies.sp500_options._htm_backtest import (
    SPLIT_GUARD_HIGH,
    SPLIT_GUARD_LOW,
    option_accounting_parameters,
)
from case_studies.utils.registry.specs import canonical_json, compute_hash


def _hash(spec: dict) -> str:
    return compute_hash(canonical_json(spec))


@pytest.fixture
def signal() -> dict:
    return {"n_roll": 4, "option_spread_fraction": 1.0}


def test_guard_band_is_part_of_the_identity(signal: dict) -> None:
    params = option_accounting_parameters(signal)
    assert params["settlement_regime_guard_low"] == SPLIT_GUARD_LOW
    assert params["settlement_regime_guard_high"] == SPLIT_GUARD_HIGH
    assert params["schema_version"] >= 2


def test_moving_the_band_moves_the_hash(signal: dict) -> None:
    params = option_accounting_parameters(signal)
    widened = dict(params, settlement_regime_guard_low=SPLIT_GUARD_LOW / 2)
    assert _hash(params) != _hash(widened)


def test_schema_version_moves_the_hash(signal: dict) -> None:
    params = option_accounting_parameters(signal)
    previous = dict(params, schema_version=1)
    assert _hash(params) != _hash(previous)

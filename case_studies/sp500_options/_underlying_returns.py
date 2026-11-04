"""遵循证券身份边界的标普 500 时点收益。

该沿袭规则与 `sp500_equity_option_analytics` 共用；后者会将相同的日线数据读入回测价格面板。规则位于
`case_studies/utils/sp500_price_lineage.py` 中，因此边界只需定义一次。
"""

from __future__ import annotations

from case_studies.utils.sp500_price_lineage import (
    reconcile_underlying_log_returns,
    validate_reconciled_returns,
)

__all__ = ["reconcile_underlying_log_returns", "validate_reconciled_returns"]

"""ML4T 公共工具：配置、路径、可视化样式与数据质量。

本包提供：
- 配置管理（utils.config）；
- 路径工具（utils.paths）；
- 可视化样式（utils.style）；
- 数据质量检查（utils.data_quality）。

用法：
    >>> from utils import ML4T_PATH, ML4T_DATA_PATH, DATA_DIR
    >>> from utils.paths import CHAPTERS, get_output_dir
    >>> from utils.style import COLORS
    >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
"""

from utils.config import (
    ALPACA_API_KEY,
    ALPACA_SECRET_KEY,
    CASE_STUDIES_DIR,
    DATABENTO_API_KEY,
    ML4T_DATA_PATH,
    ML4T_PATH,
    OANDA_API_KEY,
    REPO_ROOT,
)

# 向后兼容别名
DATA_DIR = ML4T_DATA_PATH

# Plotly：在 cell output 中同时写入 PNG，使 GitHub 能渲染 .ipynb 图形。
# 可用 PLOTLY_RENDERER 环境变量覆盖，例如 headless CI 使用 "json"。
try:
    import os as _os

    import plotly.io as _pio

    if not _os.environ.get("PLOTLY_RENDERER"):
        _pio.renderers.default = "plotly_mimetype+png"
except ImportError:
    pass

__all__ = [
    # 核心配置
    "ML4T_PATH",
    "ML4T_DATA_PATH",
    "DATA_DIR",  # 向后兼容
    "CASE_STUDIES_DIR",
    "REPO_ROOT",
    # API key
    "DATABENTO_API_KEY",
    "OANDA_API_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
]

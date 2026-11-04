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


# Plotly：在单元输出中包含 PNG，使 GitHub 能渲染 .ipynb 图表。
# 可用 PLOTLY_RENDERER 环境变量覆盖，例如无界面 CI 使用 "json"。
#
# "png" 部分通过 kaleido 生成，而 kaleido v1 驱动的 Chrome 并未随包提供。
# 在没有安装 Chrome 的环境中，例如 Docker 镜像或精简服务器，每次 `fig.show()`
# 都曾因 ChromeNotFoundError 失败（#432），使绘图 Notebook 无法运行，而不只是缺少 PNG。
# 因此，只有实际能找到 Chrome 时才请求 PNG，否则回退到 "plotly_mimetype"：
# 它在 Jupyter 中仍能交互渲染，在普通脚本中则不产生动作。
# 探测抛出异常时视为“没有 Chrome”，绝不能让它导致导入失败。
def _default_plotly_renderer() -> str:
    try:
        from importlib.metadata import version as _version

        major = int(_version("kaleido").split(".", 1)[0])
    except Exception:  # noqa: BLE001
        return "plotly_mimetype"

    # kaleido 0.x 自带 Chromium，不需要主机提供浏览器，因此不必探测系统 Chrome。
    # 错误地依赖这项探测，曾使 py312 容器发布的 Notebook 缺少 Plotly 图：
    # 探测失败后放弃生成 PNG，所有图都只保存为交互 JSON，没有对应图像。
    if major < 1:
        return "plotly_mimetype+png"

    try:
        from choreographer.browsers.chromium import Chromium

        if Chromium.find_browser(skip_local=False):
            return "plotly_mimetype+png"
    except Exception:  # noqa: BLE001
        pass
    return "plotly_mimetype"


try:
    import os as _os

    import plotly.io as _pio

    if not _os.environ.get("PLOTLY_RENDERER"):
        _pio.renderers.default = _default_plotly_renderer()
except ImportError:
    pass

__all__ = [
    # 核心配置
    "ML4T_PATH",
    "ML4T_DATA_PATH",
    "DATA_DIR",  # 向后兼容
    "CASE_STUDIES_DIR",
    "REPO_ROOT",
    # API 密钥
    "DATABENTO_API_KEY",
    "OANDA_API_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
]

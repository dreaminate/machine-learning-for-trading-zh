"""ML4T 可视化样式。

本模块定义全书图形统一使用的标准色板、Matplotlib rcParams、Plotly template
与图表辅助函数。

## 自动应用样式（Matplotlib）

从仓库根目录运行时会自动应用 ML4T 样式。Matplotlib 会先加载仓库根目录的
``matplotlibrc``，无需额外 import 或调用函数。

## 显式引用颜色

    from utils.style import COLORS
    ax.plot(x, y, color=COLORS['blue'])
    ax.axhline(0, color=COLORS['amber'], linestyle='--')

## Plotly

    import plotly.io as pio
    pio.templates.default = "ml4t"  # import 时自动注册
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# =============================================================================
# ML4T 色板
# =============================================================================
# 与 ml4t.io 网站视觉识别保持一致

COLORS = {
    # 主蓝色系，构成核心识别
    "blue": "#0a1628",  # 深蓝，用于主要强调和主数据
    "blue_light": "#152238",  # 较浅蓝，用于次要元素
    "slate": "#1a2d4a",  # 中蓝，用于第三级元素和网格线
    # 银灰色系，用于背景与文字
    "silver": "#F8F8F6",  # 浅银色，用于深色背景文字与高亮
    "silver_muted": "#e8e8e6",  # 低饱和银色，用于边框和弱化元素
    # 暖色强调色，用于高亮与重点
    "amber": "#D4A84B",  # 暖 amber，用于 CTA 和重要高亮
    "amber_light": "#E4B85B",  # 较浅 amber，用于 hover 状态
    "copper": "#C87533",  # copper，用于次级强调
    # 语义色，用于表达数据含义
    "positive": "#10b981",  # 成功绿色，用于盈利与上涨
    "negative": "#ef4444",  # 错误红色，用于亏损，应谨慎使用
    "neutral": "#334155",  # slate gray，用于中性元素
    # 背景色
    "bg_light": "#FAFAF9",  # 暖白色，用于 light mode
    "bg_dark": "#0a1628",  # 深蓝色，用于 dark mode
}

# 供印刷使用的灰度对应色
GRAYSCALE = {
    "blue": 0.10,  # 约 10% 灰度，接近黑色
    "slate": 0.25,  # 约 25% 灰度
    "amber": 0.65,  # 约 65% 灰度
    "silver": 0.97,  # 约 97% 灰度，接近白色
}

# =============================================================================
# Matplotlib 样式配置
# =============================================================================

_BASE_STYLE = {
    # 图形
    "figure.dpi": 100,
    "figure.figsize": (10, 6),
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    # 坐标轴
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.labelpad": 8,
    # 网格线
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linewidth": 0.5,
    # 刻度
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.pad": 4,
    "ytick.major.pad": 4,
    # 线条
    "lines.linewidth": 2,
    "lines.markersize": 6,
    # 图例
    "legend.frameon": False,
    "legend.fontsize": 10,
    # 字体：优先 DM Sans，缺失时回退到系统 sans-serif
    "font.family": ["sans-serif"],
    "font.sans-serif": ["DM Sans", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
}

ML4T_LIGHT_STYLE = {
    **_BASE_STYLE,
    "figure.facecolor": COLORS["bg_light"],
    "axes.facecolor": "white",
    "axes.edgecolor": COLORS["silver_muted"],
    "axes.labelcolor": COLORS["neutral"],
    "axes.titlecolor": COLORS["blue"],
    "xtick.color": COLORS["neutral"],
    "ytick.color": COLORS["neutral"],
    "grid.color": COLORS["silver_muted"],
    "text.color": COLORS["neutral"],
}

ML4T_DARK_STYLE = {
    **_BASE_STYLE,
    "figure.facecolor": COLORS["bg_dark"],
    "axes.facecolor": COLORS["blue_light"],
    "axes.edgecolor": COLORS["slate"],
    "axes.labelcolor": COLORS["silver"],
    "axes.titlecolor": COLORS["silver"],
    "xtick.color": COLORS["silver_muted"],
    "ytick.color": COLORS["silver_muted"],
    "grid.color": COLORS["slate"],
    "text.color": COLORS["silver"],
}

# =============================================================================
# 样式应用
# =============================================================================


def apply_ml4t_style(mode: Literal["light", "dark"] = "light") -> None:
    """同时向 Matplotlib 与 Plotly 应用 ML4T 样式。

    参数：
        mode: ``'light'``（默认）使用白色背景，``'dark'`` 使用蓝色背景。
    """
    if mode == "light":
        plt.rcParams.update(ML4T_LIGHT_STYLE)
    else:
        plt.rcParams.update(ML4T_DARK_STYLE)

    # 若 Plotly 可用，则应用相应 template
    import contextlib

    with contextlib.suppress(ImportError):
        _register_plotly_template()


# =============================================================================
# 色板辅助函数
# =============================================================================


def ml4t_palette(n: int = 5, categorical: bool = False) -> list[str]:
    """从 ML4T 色板返回颜色。

    参数：
        n: 返回颜色数量，最多 5 个。
        categorical: 为 True 时返回区分类别的离散颜色；为 False 时返回适用于
            顺序数据的蓝色渐变。

    返回：
        十六进制颜色字符串列表。
    """
    if categorical:
        colors = [
            COLORS["blue"],
            COLORS["amber"],
            COLORS["slate"],
            COLORS["copper"],
            COLORS["silver_muted"],
        ]
    else:
        colors = [
            COLORS["blue"],
            COLORS["slate"],
            COLORS["blue_light"],
            COLORS["silver_muted"],
            COLORS["silver"],
        ]
    return colors[:n]


def ml4t_diverging() -> list[str]:
    """返回从负值到正值的发散色板。

    适用于零点具有明确含义的数据，例如收益率或相关系数。

    返回：
        三种颜色组成的列表：``[negative, neutral, positive]``。
    """
    return [COLORS["negative"], COLORS["silver_muted"], COLORS["positive"]]


# =============================================================================
# 图表辅助函数
# =============================================================================


def annotate_peak(ax: Axes, x: object, y: object, label: str, offset: tuple = (10, 10)) -> None:
    """按 ML4T 样式标注峰值或谷值。

    参数：
        ax: Matplotlib 坐标轴。
        x, y: 标注点坐标。
        label: 标注文字。
        offset: 以 point 为单位的 ``(x, y)`` 偏移。
    """
    ax.annotate(
        label,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=9,
        color=COLORS["neutral"],
        arrowprops={
            "arrowstyle": "->",
            "color": COLORS["amber"],
            "connectionstyle": "arc3,rad=0.2",
        },
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": COLORS["silver"],
            "edgecolor": COLORS["silver_muted"],
        },
    )


def add_regime_shading(ax: Axes, periods: list[tuple], label: str = "Crisis") -> None:
    """为时间序列图添加市场状态区间底色。

    参数：
        ax: Matplotlib 坐标轴。
        periods: 定义市场状态区间的 ``(start, end)`` 列表。
        label: 图例标签。
    """
    for i, (start, end) in enumerate(periods):
        ax.axvspan(
            start,
            end,
            alpha=0.15,
            color=COLORS["amber"],
            label=label if i == 0 else None,
        )


def format_pct_axis(ax: Axes, axis: Literal["x", "y", "both"] = "y") -> None:
    """按 ML4T 样式将坐标轴格式化为百分比。

    参数：
        ax: Matplotlib 坐标轴。
        axis: 指定 ``'x'``、``'y'`` 或 ``'both'``。
    """
    from matplotlib.ticker import PercentFormatter

    formatter = PercentFormatter(xmax=1, decimals=0)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)


# =============================================================================
# Plotly template，仅在已安装 Plotly 时使用
# =============================================================================


def _register_plotly_template() -> None:
    """向 Plotly 注册 ML4T template。"""
    import plotly.graph_objects as go
    import plotly.io as pio

    template = go.layout.Template(
        layout=go.Layout(
            font=dict(
                family="DM Sans, DejaVu Sans, sans-serif",
                size=11,
                color=COLORS["neutral"],
            ),
            paper_bgcolor=COLORS["bg_light"],
            plot_bgcolor="white",
            title=dict(
                font=dict(size=14, color=COLORS["blue"]),
                x=0.5,
                xanchor="center",
            ),
            xaxis=dict(
                gridcolor=COLORS["silver_muted"],
                linecolor=COLORS["silver_muted"],
                tickfont=dict(size=10),
                title=dict(font=dict(size=11)),
                showgrid=True,
                gridwidth=0.5,
            ),
            yaxis=dict(
                gridcolor=COLORS["silver_muted"],
                linecolor=COLORS["silver_muted"],
                tickfont=dict(size=10),
                title=dict(font=dict(size=11)),
                showgrid=True,
                gridwidth=0.5,
            ),
            colorway=[
                COLORS["blue"],
                COLORS["amber"],
                COLORS["slate"],
                COLORS["copper"],
                COLORS["positive"],
                COLORS["negative"],
            ],
            legend=dict(
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor=COLORS["silver_muted"],
                borderwidth=1,
                font=dict(size=10),
            ),
            hoverlabel=dict(
                bgcolor="white",
                font_size=11,
                font_family="DM Sans, DejaVu Sans, sans-serif",
            ),
        )
    )
    pio.templates["ml4t"] = template


# import 模块时自动注册 Plotly template
_register_plotly_template()
HAS_PLOTLY = True


# =============================================================================
# 出版图样式：MIT Press 双轨输出（灰度印刷版 + 彩色网页版）
# =============================================================================
# 供 `~/ml4t/book/<ch>/figures/scripts/generate_figure_*.py` 使用；notebook
# 也可调用 `apply_book_style()` 获得相同视觉效果。
#
# 两条输出轨共用同一数据与脚本：
#   - "print"：以灰度为基准，使用语义填充和不同线型，输出顶层 PNG；
#   - "color"：叠加 ML4T 色板，输出到 `color/` 子目录。
# 灰度版是权威基准，图形必须在没有颜色时仍可辨读。

# 语义灰度填充的命名与 `visualization-style/SKILL.md` 一致。应按角色而非 hex
# 使用；印刷轨解析为灰度，彩色轨解析为 ML4T 色板。
GRAY_FILLS = {
    "primary": "#000000",  # 标题、主要数据序列和关键强调
    "secondary": "#808080",  # 第二序列；由 #404040 调亮以增强印刷对比
    "tertiary": "#c8c8c8",  # 第三序列及辅助元素
    "quaternary": "#e8e8e8",  # 仅用于第四序列，保持灰度可区分
    "muted": "#a8a8a8",  # 弱化内容与比较基准
    "border": "#666666",  # 连接线与数据侧坐标轴线
    "highlight": "#d9d9d9",  # 约 85% 白，用于强调区间填充
    "container": "#f2f2f2",  # 约 95% 白，用于阶段容器填充
    "foundation": "#b3b3b3",  # 约 70% 白，用于基础层填充
    "canvas": "#ffffff",  # 页面背景
}

COLOR_FILLS = {
    "primary": COLORS["blue"],  # #0a1628 navy，用于主要序列
    "secondary": COLORS["amber"],  # #D4A84B amber，用于第二序列
    "tertiary": COLORS["copper"],  # #C87533 copper，用于第三序列并与 navy 区分
    "quaternary": COLORS["slate"],  # #1a2d4a 中蓝，仅用于第四序列
    "muted": COLORS["silver_muted"],  # #e8e8e6
    "border": COLORS["neutral"],  # #334155
    "highlight": COLORS["amber_light"],
    "container": COLORS["bg_light"],
    "foundation": COLORS["silver"],
    "canvas": "#ffffff",
}

# `axes.prop_cycle` 使用的分类 cycler。印刷轨将 GRAY_CYCLER 与
# LINESTYLE_CYCLER 配对，使黑白输出仍可辨读；彩色轨只依靠色相，不搭配线型，
# 参见 apply_book_style。前四种颜色优先保证感知差异，因为多数图不超过四条序列；
# slate 放在最后，避免与 blue 相邻时看起来像第二种 navy。GRAY_CYCLER 沿用
# GRAY_FILLS 的明暗顺序，secondary 调整为 #808080 以增强印刷对比，同时确保
# 每条线在白底上足够清晰。
COLOR_CYCLER = [
    COLORS["blue"],  # navy，主要序列
    COLORS["amber"],  # gold，第二序列
    COLORS["copper"],  # orange，第三序列
    COLORS["positive"],  # green，第四序列
    COLORS["negative"],  # red，第五序列；语义色，应谨慎使用
    COLORS["slate"],  # navy，第六序列；仅序列数 >=6 时使用，与 blue 较接近
]
GRAY_CYCLER = ["#000000", "#808080", "#404040", "#a8a8a8", "#666666", "#c8c8c8"]
LINESTYLE_CYCLER = ["-", "--", ":", "-.", "-", "--"]
MARKER_CYCLER = ["o", "s", "^", "D", "v", "P"]

# =============================================================================
# 标准图形尺寸（Packt 嵌入宽度 = 5.833 英寸）
# =============================================================================
# 宽度固定为 5.833 英寸，即 Packt 手稿模板的排版宽度。高度按布局选择，避免面板
# 占用过多页面纵向空间。生成脚本应使用这些尺寸，不要为单张图临时定义 figsize。
PAGE_WIDTH = 5.833  # Packt 排版嵌入宽度，单位为英寸

FIGSIZE = {
    "single_wide": (PAGE_WIDTH, 2.6),  # 短时间序列或比较图
    "single": (PAGE_WIDTH, 3.4),  # 默认单面板，约 1.7:1
    "single_tall": (PAGE_WIDTH, 4.0),  # 细节较多的单面板
    "dual_h": (PAGE_WIDTH, 2.6),  # 两个横向并列面板
    "dual_h_tall": (PAGE_WIDTH, 3.2),  # 两个横向并列的较高面板
    "dual_v": (PAGE_WIDTH, 5.0),  # 两个纵向堆叠面板
    "triple_h": (PAGE_WIDTH, 2.2),  # 三个横向并列的较矮面板
    "triple_h_tall": (PAGE_WIDTH, 3.0),  # 三个横向并列的细节面板
    "grid_2x2": (PAGE_WIDTH, 4.0),  # 2 行 x 2 列，简单坐标轴
    "grid_2x3": (PAGE_WIDTH, 3.5),  # 2 行 x 3 列
    "grid_3x2": (PAGE_WIDTH, 5.5),  # 3 行 x 2 列，近方形网格
    "dashboard_2x2": (PAGE_WIDTH, 5.5),  # 带日期轴或旋转标签的 2x2
    "dashboard_2x3": (PAGE_WIDTH, 4.5),  # 带日期轴或旋转标签的 2x3
}


_BOOK_BASE_STYLE = {
    # 与仓库根目录 matplotlibrc 保持同步。自动应用的 matplotlibrc 覆盖默认运行；
    # 此字典供出版图脚本显式调用，并通过 ``apply_book_style()`` 在印刷轨与彩色轨
    # 之间切换。
    "figure.dpi": 100,
    "figure.figsize": FIGSIZE["single"],
    "figure.facecolor": COLORS["bg_light"],
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "savefig.facecolor": COLORS["bg_light"],
    "axes.facecolor": COLORS["bg_light"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": 9,
    "axes.labelpad": 4,
    "axes.linewidth": 0.75,
    "axes.grid": False,
    "axes.axisbelow": True,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "grid.linestyle": "--",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.handlelength": 2.0,
    "font.family": ["sans-serif"],
    "font.sans-serif": ["Source Sans 3", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9,
    "image.cmap": "cividis",
}


def _cycler(colors: list[str], linestyles: list[str] | None = None):
    """根据颜色和可选线型构建 prop_cycle；局部 import 可减少模块顶层开销。"""
    from cycler import cycler as cy

    cyc = cy(color=colors)
    if linestyles is not None:
        cyc = cyc + cy(linestyle=linestyles[: len(colors)])
    return cyc


BOOK_PRINT_STYLE = {
    # PRINT 轨用于纸质图书，因此将暖白背景恢复为纯白。
    **_BOOK_BASE_STYLE,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#000000",
    "axes.titlecolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "grid.color": "#cccccc",
    "text.color": "#000000",
}

BOOK_COLOR_STYLE = {
    # COLOR 轨用于网页、README 与 Google Drive，背景与网站的暖白 bg_light 一致。
    **_BOOK_BASE_STYLE,
    "axes.edgecolor": COLORS["neutral"],
    "axes.labelcolor": COLORS["neutral"],
    "axes.titlecolor": COLORS["neutral"],
    "xtick.color": COLORS["neutral"],
    "ytick.color": COLORS["neutral"],
    "grid.color": COLORS["silver_muted"],
    "text.color": COLORS["neutral"],
}


def apply_book_style(mode: Literal["print", "color"] = "print") -> None:
    """为出版图生成脚本设置 rcParams。

    在脚本开始时调用一次，或在双轨循环每次渲染前调用。``print`` 模式将
    prop_cycle 解析为带线型变化的灰度序列；``color`` 模式使用 ML4T 色板。
    """
    style = BOOK_PRINT_STYLE if mode == "print" else BOOK_COLOR_STYLE
    plt.rcParams.update(style)
    if mode == "print":
        plt.rcParams["axes.prop_cycle"] = _cycler(GRAY_CYCLER, LINESTYLE_CYCLER)
    else:
        plt.rcParams["axes.prop_cycle"] = _cycler(COLOR_CYCLER)


def save_dual(
    make_fig,
    output_basename: str,
    output_dir: str | Path,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """渲染并保存出版图的灰度与彩色两个版本。

    ``make_fig(palette, mode)`` 调用两次：分别传入 ``GRAY_FILLS``/``"print"``
    与 ``COLOR_FILLS``/``"color"``。灰度 PNG 保存到顶层默认路径
    ``output_dir/{basename}.png``；彩色 PNG 保存到
    ``output_dir/color/{basename}_color.png``。

    参数：
        make_fig: 可调用对象 ``(palette: dict, mode: str) -> matplotlib.Figure``。
            每次调用必须重新构建图形，调用方负责关闭。
        output_basename: 输出基础文件名，例如
            ``"figure_2_2_survivorship_bias"``，不含扩展名。
        output_dir: 章节的 ``figures/`` 目录。
        dpi: PNG 分辨率，默认 300。

    返回：
        ``(print_path, color_path)``，两者均为绝对路径。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    color_dir = output_dir / "color"
    color_dir.mkdir(parents=True, exist_ok=True)

    # 先生成印刷轨，它是标准工件
    apply_book_style("print")
    fig = make_fig(GRAY_FILLS, "print")
    print_path = output_dir / f"{output_basename}.png"
    fig.savefig(print_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 再生成彩色轨
    apply_book_style("color")
    fig = make_fig(COLOR_FILLS, "color")
    color_path = color_dir / f"{output_basename}_color.png"
    fig.savefig(color_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return print_path, color_path


# =============================================================================
# 出版图专用函数（旧版）
# =============================================================================

# 已弃用：样式现在由仓库根目录 matplotlibrc 自动应用
ML4T_STYLE = Path(__file__).parent.parent / "matplotlibrc"


def save_figure(
    fig,
    name: str,
    chapter: str | None = None,
    formats: list[str] | None = None,
    dpi: int = 150,
) -> None:
    """按 ML4T 约定保存图形。

    参数：
        fig: Matplotlib Figure 对象。
        name: 不含扩展名的基础文件名。
        chapter: 可选章节目录，例如 ``"06_alpha_factor_engineering"``。
        formats: 保存格式列表，默认 ``['png', 'pdf']``。
        dpi: 位图格式分辨率，默认 150。
    """
    formats = formats or ["png", "pdf"]

    if chapter:
        repo_root = Path(__file__).parent.parent
        output_dir = repo_root / chapter / "visualizations"
    else:
        output_dir = Path(".")

    output_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        output_path = output_dir / f"{name}.{fmt}"
        fig.savefig(output_path, format=fmt, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {output_path}")


def plot_fidelity_comparison(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    title: str = "Real vs Synthetic Distribution",
    n_samples: int = 1000,
    figsize: tuple = (12, 5),
    flatten_method: str = "mean",
    random_state: int = 42,
) -> plt.Figure:
    """使用 PCA 与 t-SNE 绘制标准化保真度比较图。

    图形兼容灰度输出：
    - 真实数据使用深色实心圆；
    - 合成数据使用 amber 色空心 X 标记。

    参数：
        real_data: 真实序列，形状可以是：
            - ``(n_samples, seq_len, n_features)``：三维时间序列；
            - ``(n_samples, n_features)``：二维表格数据。
        synthetic_data: 合成序列，形状与 real_data 相同。
        title: 图标题。
        n_samples: 可视化样本数；数据更多时执行子采样。
        figsize: 图形尺寸 ``(width, height)``。
        flatten_method: 将三维数据压缩为二维的方法：
            - ``"mean"``：沿时间维度求平均，默认；
            - ``"last"``：仅使用最后一个时间步；
            - ``"flatten"``：拼接全部时间步，得到高维向量。
        random_state: 保证可复现的随机种子。

    返回：
        Matplotlib Figure 对象。
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    np.random.seed(random_state)

    # 分别处理三维时间序列与二维表格数据
    if real_data.ndim == 3:
        if flatten_method == "mean":
            real_flat = real_data.mean(axis=1)
            synth_flat = synthetic_data.mean(axis=1)
        elif flatten_method == "last":
            real_flat = real_data[:, -1, :]
            synth_flat = synthetic_data[:, -1, :]
        elif flatten_method == "flatten":
            real_flat = real_data.reshape(real_data.shape[0], -1)
            synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)
        else:
            raise ValueError(f"Unknown flatten_method: {flatten_method}")
    else:
        real_flat = real_data
        synth_flat = synthetic_data

    # 为可视化执行子采样
    n_viz = min(n_samples, len(real_flat), len(synth_flat))
    idx_real = np.random.choice(len(real_flat), n_viz, replace=False)
    idx_synth = np.random.choice(len(synth_flat), n_viz, replace=False)

    real_sample = real_flat[idx_real]
    synth_sample = synth_flat[idx_synth]

    # PCA 仅在真实数据上拟合，再同时转换真实与合成数据
    n_features = real_sample.shape[1] if real_sample.ndim > 1 else 1
    n_pca = min(2, n_features, n_viz)
    pca = PCA(n_components=n_pca)
    pca.fit(real_sample)
    real_pca = pca.transform(real_sample)
    synth_pca = pca.transform(synth_sample)

    # t-SNE 在两类数据上联合拟合，以保证比较口径一致
    combined = np.vstack([real_sample, synth_sample])
    perplexity = min(40, max(2, n_viz // 4))
    n_tsne = min(2, n_features)
    tsne = TSNE(
        n_components=n_tsne, perplexity=perplexity, max_iter=1000, random_state=random_state
    )
    combined_tsne = tsne.fit_transform(combined)
    real_tsne = combined_tsne[:n_viz]
    synth_tsne = combined_tsne[n_viz:]

    # 创建坐标轴对齐的图形
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # 兼容灰度输出的样式常量
    real_color = COLORS["blue"]
    synth_color = COLORS["amber"]
    marker_size = 25
    alpha = 0.6

    # PCA 图；n_features < 2 时按一维情况处理
    pca_y_real = real_pca[:, 1] if n_pca >= 2 else np.zeros(len(real_pca))
    pca_y_synth = synth_pca[:, 1] if n_pca >= 2 else np.zeros(len(synth_pca))
    axes[0].scatter(
        real_pca[:, 0],
        pca_y_real,
        c=real_color,
        marker="o",
        s=marker_size,
        alpha=alpha,
        label="Real",
        edgecolors="none",
    )
    axes[0].scatter(
        synth_pca[:, 0],
        pca_y_synth,
        c=synth_color,
        marker="x",
        s=marker_size,
        alpha=alpha,
        label="Synthetic",
        linewidths=1.5,
    )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2" if n_pca >= 2 else "")
    axes[0].set_title("PCA Projection")
    axes[0].legend(loc="upper right", framealpha=0.9)

    # t-SNE 图；n_features < 2 时按一维情况处理
    tsne_y_real = real_tsne[:, 1] if n_tsne >= 2 else np.zeros(len(real_tsne))
    tsne_y_synth = synth_tsne[:, 1] if n_tsne >= 2 else np.zeros(len(synth_tsne))
    axes[1].scatter(
        real_tsne[:, 0],
        tsne_y_real,
        c=real_color,
        marker="o",
        s=marker_size,
        alpha=alpha,
        label="Real",
        edgecolors="none",
    )
    axes[1].scatter(
        synth_tsne[:, 0],
        tsne_y_synth,
        c=synth_color,
        marker="x",
        s=marker_size,
        alpha=alpha,
        label="Synthetic",
        linewidths=1.5,
    )
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2" if n_tsne >= 2 else "")
    axes[1].set_title("t-SNE Projection")
    axes[1].legend(loc="upper right", framealpha=0.9)

    fig.suptitle(title, fontsize=14, fontweight="semibold", y=1.02)
    plt.tight_layout()

    return fig


# =============================================================================
# 模块导出
# =============================================================================

__all__ = [
    # 色板
    "COLORS",
    "GRAYSCALE",
    # Matplotlib 样式
    "ML4T_LIGHT_STYLE",
    "ML4T_DARK_STYLE",
    # 样式应用
    "apply_ml4t_style",
    # 色板辅助函数
    "ml4t_palette",
    "ml4t_diverging",
    # 图表辅助函数
    "annotate_peak",
    "add_regime_shading",
    "format_pct_axis",
    # 出版图专用
    "ML4T_STYLE",
    "HAS_PLOTLY",
    "save_figure",
    "plot_fidelity_comparison",
]

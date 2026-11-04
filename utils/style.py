"""ML4T 可视化样式。

本模块定义全书图形统一使用的标准色板、Matplotlib rcParams、Plotly 模板
与图表辅助函数。

## 自动应用样式（Matplotlib）

从仓库根目录运行时会自动应用 ML4T 样式。Matplotlib 会先加载仓库根目录的
``matplotlibrc``，无需额外导入或调用函数。

## 显式引用颜色

    from utils.style import COLORS
    ax.plot(x, y, color=COLORS['blue'])
    ax.axhline(0, color=COLORS['amber'], linestyle='--')

## Plotly

    import plotly.io as pio
    pio.templates.default = "ml4t"  # 导入时自动注册
"""

from __future__ import annotations

import textwrap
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
    # 主蓝色系，核心视觉识别
    "blue": "#0a1628",  # 深蓝：主要强调和主要数据
    "blue_light": "#152238",  # 较浅蓝色：次要元素
    "slate": "#1a2d4a",  # 中蓝：第三层元素、网格线
    # 银色系，背景与文字
    "silver": "#F8F8F6",  # 浅银：深色背景上的文字、突出显示
    "silver_muted": "#e8e8e6",  # 柔和银色：边框、弱化元素
    # 暖色强调，突出显示与强调
    "amber": "#D4A84B",  # 暖琥珀色：行动按钮、重要强调
    "amber_light": "#E4B85B",  # 较浅琥珀色：悬停状态
    "copper": "#C87533",  # 铜色：次要强调
    # 语义色，表达数据含义
    "positive": "#10b981",  # 成功绿：利润、收益
    "negative": "#ef4444",  # 错误红：亏损，谨慎使用
    "neutral": "#334155",  # 石板灰：中性元素
    "recede": "#94a3b8",  # 浅石板灰：不应与数据争夺注意力的结构元素
    # 背景
    "bg_light": "#FAFAF9",  # 暖米白，浅色模式
    "bg_dark": "#0a1628",  # 深蓝，深色模式
}

# 供印刷使用的灰度对应色
GRAYSCALE = {
    "blue": 0.10,  # 约 10% 灰度，接近黑色
    "slate": 0.25,  # 约 25% 灰度
    "amber": 0.65,  # 约 65% 灰度
    "silver": 0.97,  # 约 97% 灰度，接近白色
}

# `axes.prop_cycle` 的分类颜色循环。印刷版将 GRAY_CYCLER 与 LINESTYLE_CYCLER 配对，
# 使黑白输出仍可辨读；彩色版只依靠色相，不配对线型，见 apply_book_style。
# 颜色顺序优先保证前四项的视觉区分，因为多数图不超过四个序列。
# GRAY_CYCLER 遵循 GRAY_FILLS 的视觉权重顺序，将第二项调为 #808080 以增强印刷对比，
# 同时让每项都足够深，能在白底上作为线条清楚显示。
#
# 第六项原本是 `slate`，但它近似另一种深蓝：与 `blue` 的 CIEDE2000 色差仅为 8.1，
# 页面转为灰度后，两者分别为 48 与 28。因此，每幅六序列图的第一与最后一条线看起来像同一条，
# 读者在第 03 阶段覆盖图和第 16 章期货回测的六个品种图中看到的就是这种情况。
# 固定色板中，只有 `recede` 能在彩色和灰度下同时与深蓝区分：CIEDE2000 为 50.1，
# 灰度为 160 对 28；彩色下它也与其余五色清楚区分，最近的是 `positive`，色差为 30.6。
# 它颜色较浅，因此视觉强调最弱，这是增加第六条序列的取舍；没有第七种颜色。
# 超过六条时，应配合线型使用，见 case_studies/utils/feature_engineering.py 中的 `_cycle`，
# 而不继续扩充这个列表。
COLOR_CYCLER = [
    COLORS["blue"],  # 深蓝：主要序列
    COLORS["amber"],  # 金色：第二序列
    COLORS["copper"],  # 橙色：第三序列
    COLORS["positive"],  # 绿色：第四序列
    COLORS["negative"],  # 红色：第五序列，具有语义含义，谨慎使用
    COLORS["recede"],  # 浅石板灰：第六序列，仅在序列数 >=6 时使用
]
GRAY_CYCLER = ["#000000", "#808080", "#404040", "#a8a8a8", "#666666", "#c8c8c8"]
LINESTYLE_CYCLER = ["-", "--", ":", "-.", "-", "--"]
MARKER_CYCLER = ["o", "s", "^", "D", "v", "P"]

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

    # 若 Plotly 可用，则应用相应模板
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
        # 采用颜色循环的前五项，使 Notebook 使用的分类色辅助函数与普通图形采用的循环保持一致。
        # 此列表原来第三项是 `slate`，三个类别就已有两个深蓝；第五项是 `silver_muted`，
        # 色值为 #e8e8e6，在页面上几乎看不见。
        colors = list(COLOR_CYCLER[:5])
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
        offset: 以磅为单位的 ``(x, y)`` 偏移。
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


SUBTITLE_SIZE = 9


def _wrap_text_to_axes(ax: Axes, text: object, minimum: int = 24) -> int:
    """将 *text* 分成足够多行，使其适合坐标区宽度。

    返回增加的行数，由调用方为这些行预留布局空间。

    换行位置根据实际绘制文字的尺寸确定，而非估算每英寸能容纳多少字符：
    渲染文字宽度与坐标区宽度之比，直接说明一行能容纳字符串的多少，
    并适用于实际生效的任意字体、字号和 DPI。
    这个比例是整段字符串的平均值，因此某行若包含一串特别宽的字符，仍可能略微超宽；
    第二遍会测量换行后的文字，再将其缩回边界内。
    """
    figure = ax.figure
    if figure is None or figure.canvas is None:
        return 0
    # 这里只获取渲染器，不执行绘制。`matplotlibrc` 为仓库中所有图启用 constrained layout；
    # 若此处绘制，布局引擎会在调用方添加图例或调用 `tight_layout` 之前运行，
    # 小图中的坐标区会被挤压，并将警告写入 Notebook 输出。测量只需要渲染器。
    renderer = getattr(figure.canvas, "get_renderer", None)
    if renderer is None:
        return 0
    renderer = renderer()
    axes_box = ax.get_window_extent(renderer)
    # 副标题应容纳在坐标区宽度内，也不能超出从其自身左边缘到图形边缘的可用空间，
    # 否则 `bbox="tight"` 会扩展画布。调用方随后运行 `tight_layout`，
    # 坐标区左边缘会为刻度标签向右移动，因此计算第二个边界时要为这一移动预留余量。
    limit = min(axes_box.width, (figure.bbox.x1 - axes_box.x0) * 0.92)
    if limit <= 0:
        return 0
    # 对多行 Text 调用 `get_window_extent` 会返回所有行的包围框，
    # 其宽度就是最宽一行的宽度，也正是需要确保能容纳的宽度。
    for _ in range(2):
        drawn = text.get_window_extent(renderer)
        if drawn.width <= limit:
            break
        longest = max(text.get_text().split("\n"), key=len)
        per_char = drawn.width / max(len(longest), 1)
        # `fill` 将输入视为一个段落，并合并上一轮加入的换行，
        # 因此这里重新为副标题换行，而不会在上次换行的基础上继续叠加。
        text.set_text(textwrap.fill(text.get_text(), max(minimum, int(limit / per_char))))
    return text.get_text().count("\n")


def add_message_title(
    ax: Axes,
    message: str,
    subtitle: str | None = None,
    source: str | None = None,
) -> None:
    """添加左对齐的描述性标题，可选副标题与来源说明。

    `message` 只描述图中展示的量、实体及其所在坐标轴，
    例如 "Classification error metrics"，到此为止，不作解读。
    解读应放在图表周围的 Markdown 中，便于读者讨论，也便于修正时无需重新运行。
    该规则于 2026-09-09 确定，参数名称早于该规则。
    `subtitle` 承载标题省略的限定信息，如指标、标的池、频率、时期；
    `source` 是左下角的小字说明。不加图号，出版方会单独编写图注。
    """
    extra_lines = 0
    if subtitle:
        note = ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=SUBTITLE_SIZE,
            color=COLORS["neutral"],
        )
        # 副标题原来只有一行，锚定在坐标区左边缘，却从未根据坐标区宽度测量。
        # 这里的图又都以 `savefig.bbox="tight"` 保存，因此超宽副标题既不溢出也不换行，
        # 而是扩展保存的画布来容纳自身。最终绘图区只占左侧四分之一，其余部分横贯一行灰字，
        # 看起来像渲染损坏，而不只是副标题较长。
        # us_firm_characteristics/03 的六幅图中，有三幅在一次运行中出现此问题，且没有警告。
        # 在此统一换行可消除整类问题，任何调用方都不会再触发，也无需根据无法获知的坐标区宽度估算字符数。
        extra_lines = _wrap_text_to_axes(ax, note)
    ax.set_title(
        message,
        loc="left",
        color=COLORS["blue"],
        fontweight="semibold",
        # 副标题位于主标题的留白区内，并以底部为锚点，因此换行后会向主标题方向增长。
        # `tight_layout` 会预留该留白区，在这里为这些行留出空间，才能避免图形与文字重叠。
        pad=(15 + extra_lines * (SUBTITLE_SIZE + 2)) if subtitle else 8,
    )
    if source:
        # `figure.text` 不参与布局，因此 constrained layout 不为它预留空间。
        # 在 18_transaction_costs/01_cost_taxonomy 的四幅图中，说明文字都覆盖了 x 轴标题和旋转的刻度标签。
        # `supxlabel` 参与布局，引擎会为它腾出空间；`x`/`ha` 使其保持在左下角。
        ax.figure.supxlabel(source, x=0.01, ha="left", fontsize=8, color=COLORS["neutral"])


def show_with_alt(fig: object, alt: str) -> None:
    """渲染带有屏幕阅读器替代文本的 *fig*，随后关闭图形。

    `plt.show()` 输出的 `<img>` 没有替代文本，nbconvert 会对此发出警告，
    屏幕阅读器也无法描述图像。替代文本应是一句说明图表展示内容的话，不应重复标题。
    """
    from IPython.display import display

    display(fig, metadata={"image/png": {"alt": alt}})
    plt.close(fig)


def show_plotly_with_alt(fig: object, alt: str) -> None:
    """渲染带有屏幕阅读器替代文本的 Plotly *fig*。

    `fig.show()` 和 `display(fig, metadata=...)` 都不会附上替代文本。
    Plotly 从 `_repr_mimebundle_` 返回自身元数据，IPython 优先使用它，而非调用方提供的元数据，
    因此替代文本被无提示地丢弃，PNG 在页面上显示为 "No description has been provided for this image"。
    直接输出 MIME 包，才能将替代文本保留下来。

    替代文本应是一句说明图表展示内容的话，不应重复标题。

    `_repr_mimebundle_` 通过 kaleido 渲染 PNG，后者驱动无界面浏览器。
    当浏览器关闭耗时超过三秒时，负载较高的机器就会出现这种情况，
    choreographer 会以 WARNING 级别记录 "Resorting to unclean kill browser."，
    papermill 则将其作为 stderr 流写入已执行 Notebook，放在正确渲染的图旁。
    该消息报告的是浏览器如何退出，与图本身无关，因此在这里减少该日志器的输出，
    无需每个调用 Notebook 分别处理。同一日志器的错误仍会输出。
    """
    import logging

    from IPython.display import publish_display_data

    logging.getLogger("choreographer").setLevel(logging.ERROR)

    bundle = fig._repr_mimebundle_()
    data, metadata = bundle if isinstance(bundle, tuple) else (bundle, {})
    publish_display_data(data=data, metadata={**metadata, "image/png": {"alt": alt}})


def label_line_ends(ax: Axes, xpad_points: int = 4, expand_right: float = 0.10) -> None:
    """在每条有标签曲线的最后一个有限值点直接标注，替代图例。

    序列数 <=5 时优先采用此方式，右边距会扩展以容纳标签。
    不要同时调用 ``ax.legend()``。各标签继承曲线颜色，
    因而灰度下仍可辨读：依靠位置与颜色对应，无需查找图例。
    """
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + (x1 - x0) * expand_right)
    for line in ax.get_lines():
        label = line.get_label()
        if not label or label.startswith("_"):
            continue
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any():
            continue
        ax.annotate(
            label,
            xy=(x[m][-1], y[m][-1]),
            xytext=(xpad_points, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=line.get_color(),
            fontsize=9,
            annotation_clip=False,
        )


def zero_line(ax: Axes, at: float = 0.0, axis: Literal["x", "y"] = "y") -> None:
    """在数据后方绘制细的中性色参考线，可表示零、基准值 1.0、均值或阈值。"""
    draw = ax.axhline if axis == "y" else ax.axvline
    draw(at, color=COLORS["neutral"], linewidth=0.8, linestyle="--", zorder=0.5)


def upper_triangle_mask(corr: object) -> np.ndarray:
    """隐藏对称矩阵冗余上三角部分的布尔掩码。

    用于相关系数或协方差热图：``sns.heatmap(corr, mask=upper_triangle_mask(corr),
    vmin=-1, vmax=1, center=0, cmap=...)``。
    """
    return np.triu(np.ones_like(np.asarray(corr), dtype=bool), k=1)


# Plotly 子图的规范面板标签字号。Plotly 将 subplot_titles 写成显式字号为 16 的注释，
# 显式值优先于模板的 annotationdefaults，因此模板无法在此调小它们。
# 结果是面板标签 16pt，大于 14pt 的整图标题。可显式调用 style_subplot_titles() 恢复层级：
# 标题 14 > 面板标签 13 > 正文 11。
SUBPLOT_TITLE_SIZE = 13


# Plotly 为每个子图标题注释设置的字号，也是下方识别特征的一部分。
# 若默认值变化，辅助函数会匹配不到任何项，而不会匹配错误项；
# 发生变化时，test_style_subplot_titles_restyles_panel_labels 会先失败。
_PLOTLY_SUBPLOT_TITLE_SIZE = 16


def _is_subplot_title(annotation: object) -> bool:
    """匹配 ``make_subplots`` 为 ``subplot_titles`` 创建的注释。

    Plotly 只会为子图标题同时设置这六项属性：
    无箭头、两个轴均引用 paper 坐标、水平居中、锚定底部、字号为 16。
    用 ``add_annotation`` 添加的图注或来源说明通常至少有一项不同，
    最常见的是字号，因为手写注释一般不选 16。

    若某个 ``add_annotation`` 调用恰好将六项都设为相同值，就无法与面板标签区分，也会被调整样式。
    图形并未记录哪些注释由 Plotly 创建，因此无法分辨这种情况；
    只需使用不同字号或锚点，即可避免被选中。
    """
    return (
        getattr(annotation, "showarrow", None) is False
        and getattr(annotation, "xref", None) == "paper"
        and getattr(annotation, "yref", None) == "paper"
        and getattr(annotation, "xanchor", None) == "center"
        and getattr(annotation, "yanchor", None) == "bottom"
        and getattr(getattr(annotation, "font", None), "size", None) == _PLOTLY_SUBPLOT_TITLE_SIZE
    )


def style_subplot_titles(fig: object, size: int = SUBPLOT_TITLE_SIZE) -> object:
    """使 ``make_subplots`` 的面板标签在层级上低于整图标题。

    Plotly 将子图标题注释硬编码为 16pt，高于正文和模板设置的 14pt 整图标题。
    应在构建子图之后调用::

        fig = make_subplots(rows=2, cols=2, subplot_titles=[...])
        ...
        style_subplot_titles(fig)

    只调整面板标签，``add_annotation`` 添加的注释保留自身字体，
    因此在图形构建的任何阶段调用都安全。它也只生效一次：
    调整后的标签不再具有 Plotly 的 16pt 字号，因此不再被选择器匹配；
    第二次即使用不同 ``size`` 调用，也不会再次调整。

    返回图形，以支持链式调用。
    """
    fig.update_annotations(  # type: ignore[attr-defined]
        font={"size": size, "color": COLORS["slate"]},
        selector=_is_subplot_title,
    )
    return fig


# =============================================================================
# Plotly 模板，仅在已安装 Plotly 时使用
# =============================================================================


def _register_plotly_template() -> None:
    """向 Plotly 注册 ML4T 模板。"""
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
            # 使用列表本身，不复制。这里原来第三项是 `slate`，因此普通 `go.Figure` 只需三条轨迹，
            # 就会有两条深蓝，与 Matplotlib 颜色循环的问题相同，而且提前一条序列出现。
            # 由同一列表推导，可避免两者再次出现差异。
            colorway=list(COLOR_CYCLER),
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
    # 将其设为默认值，使所有 Plotly 图继承 ML4T 字体、背景、网格线和颜色序列。
    # 这样色板适用于整个仓库，无需每个 Notebook 单独启用；
    # Matplotlib 通过 matplotlibrc 实现相同效果，这里是 Plotly 的对应做法。
    pio.templates.default = "ml4t"


# 导入模块时自动注册 Plotly 模板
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

# 语义灰度填充的命名与 `visualization-style/SKILL.md` 一致。应按角色而非十六进制色值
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
    "primary": COLORS["blue"],  # #0a1628 深蓝，用于主要序列
    "secondary": COLORS["amber"],  # #D4A84B 琥珀色，用于第二序列
    "tertiary": COLORS["copper"],  # #C87533 铜色，用于第三序列并与深蓝区分
    "quaternary": COLORS["slate"],  # #1a2d4a 中蓝，仅用于第四序列
    "muted": COLORS["silver_muted"],  # #e8e8e6
    "border": COLORS["neutral"],  # #334155
    "highlight": COLORS["amber_light"],
    "container": COLORS["bg_light"],
    "foundation": COLORS["silver"],
    "canvas": "#ffffff",
}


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
    """根据颜色和可选线型构建 prop_cycle；局部导入可减少模块顶层开销。"""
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

    # 先生成印刷版，它是规范产物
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
    - 合成数据使用琥珀色空心 X 标记。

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

    # constrained_layout 在求解布局时会为 suptitle 预留空间，tight_layout 做不到。
    # 在坐标区上方放置 suptitle 后再调用 tight_layout，会发出 "The figure layout has changed to tight" 警告，
    # 该警告会进入每个渲染此图的 Notebook 输出。
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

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

    fig.suptitle(title, fontsize=14, fontweight="semibold")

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
    "add_message_title",
    "show_with_alt",
    "label_line_ends",
    "zero_line",
    "upper_triangle_mask",
    "style_subplot_titles",
    "SUBPLOT_TITLE_SIZE",
    # 图书专用
    "ML4T_STYLE",
    "HAS_PLOTLY",
    "save_figure",
    "plot_fidelity_comparison",
]

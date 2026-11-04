"""为原本会屏蔽所有警告的笔记本提供警告策略。

在笔记本导入时调用 `warnings.filterwarnings("ignore")` 会屏蔽一切：它会隐藏第三方
噪声，也会一并屏蔽所有 `case_studies.*` 发出的诊断信息，使其无法到达执行结果的
读者。此时 `warnings.warn` 便不是有效的信息通道，基于它编写的检查无论是否触发
都不会报告任何内容。

本模块按名称屏蔽第三方警告，并让其他警告继续可见。每条屏蔽规则都会记录添加时
实测的依据，让后续读者能够区分测量结果和猜测。
"""

from __future__ import annotations

import re
import warnings

# 在已执行笔记本中观测到的第三方警告消息前缀。正则表达式锚定开头且忽略大小写，
# 这与 `filterwarnings` 编译该表达式的方式一致。类别有意保留为 `Warning`：`arch`
# 的 DataScaleWarning 直接继承 `Warning`，而非 `UserWarning`；若将过滤范围缩小为
# `UserWarning`，就无法捕获它。
#
# 2026-09-12 对三个未安装过滤器的案例研究渲染出的 `.ipynb` 计数
#（crypto_perps_funding、fx_pairs、us_equities_panel）：
#   219  arch/univariate/base.py  DataScaleWarning  "y is poorly scaled, ..."
_THIRD_PARTY_NOISE: tuple[str, ...] = (r"y is poorly scaled",)

# `filterwarnings` 会将 `module` 与调用 `warnings.warn` 的模块点分隔的 `__name__`
# 匹配，并从字符串开头匹配正则。结尾分组会阻止模式误匹配名称仅以相同字符串开头的
# 同级包，例如 `case_studies_notes`。
_CASE_STUDIES_MODULE = r"case_studies(\.|$)"


def apply_notebook_warning_policy() -> None:
    """屏蔽已知的第三方噪声，同时保留 `case_studies.*` 诊断信息的可见性。

    可重复调用。用于替换笔记本顶部直接调用的
    ``warnings.filterwarnings("ignore")``。
    """
    for message in _THIRD_PARTY_NOISE:
        warnings.filterwarnings("ignore", message=message)
    # 最后添加，以便最先匹配：`filterwarnings` 会将新规则插入过滤列表的最前面。
    # 否则，笔记本或库之后添加的宽泛屏蔽规则会优先于此规则。
    warnings.filterwarnings("default", module=_CASE_STUDIES_MODULE)


def is_case_studies_module(module_name: str) -> bool:
    """判断来自 `module_name` 的警告是否属于本策略要保留可见的内容。

    `module_name` 是点分隔的导入路径，与 `warnings` 用来匹配过滤器 `module` 的值
    相同。将其公开，使测试可以直接断言此模式，而无需重述。
    """
    return re.compile(_CASE_STUDIES_MODULE).match(module_name) is not None


# 已报告的诊断，以调用方传入的 `key` 为键。一次扫描会针对每种方案调用一次引擎函数；
# 同一诊断重复十二次，会淹没所在单元的输出。
_REPORTED: set[object] = set()


def reset_reader_warnings() -> None:
    """清除已报告诊断的记录，供重复运行同一条件的测试使用。"""
    _REPORTED.clear()


def warn_the_reader(
    message: str,
    *,
    source: str,
    key: object | None = None,
    category: type[Warning] = UserWarning,
    stacklevel: int = 3,
) -> bool:
    """通过两种通道发出诊断，并返回打印通道是否实际触发。

    单独使用 `warnings.warn` 无法触达阅读笔记本执行结果的人。大多数回测笔记本会在
    导入时调用 `warnings.filterwarnings("ignore")`，因此基于 `warnings.warn` 的检查
    无论是否触发都不会报告；每个调用方都会关闭的通道，就不是真正的通道。单独打印
    则无法触达库的调用方或测试；`pytest.warns` 和下游的 `catch_warnings` 都依赖
    warning 通道。因此每次都同时使用两种方式。

    打印的文本行格式为 `"  WARN <source>: <message>"`。两个空格的缩进和 `source`
    前缀，使读者浏览较长的渲染单元时能够区分引擎诊断与笔记本自身输出。

    `key` 用于去重。默认值为消息本身；当消息已包含区分不同发生情况所需的全部信息时，
    这正合适。如果消息中包含随每次调用而变化的值，而你只想按条件打印一行（而非每次
    调用打印一行），就传入粒度更粗的键。

    `category` 会原样传递，因为调用方若区分 `RuntimeWarning` 与 `UserWarning`，就有
    测试依赖这种区别，读者也有其他理由在意它。`stacklevel` 从本函数开始计数，所以
    原调用方若使用 `stacklevel=2`，此处应设为 3。

    若打印了该行则返回 True，若因重复而抑制则返回 False。两种情况下都会触发
    `warnings.warn`，因为 `warnings` 会按位置独立记录首次出现，测试也可能在统计它。
    """
    warnings.warn(message, category, stacklevel=stacklevel)
    marker = message if key is None else key
    if marker in _REPORTED:
        return False
    _REPORTED.add(marker)
    print(f"  WARN {source}: {message}")
    return True

"""GBM 训练运行保存的 LightGBM booster 所在路径。

本模块只处理路径，因此除标准库外不导入任何依赖。这样做并非为了代码整洁：
`case_studies/utils/model_analysis.py` 和 `case_studies/utils/insight_chapter.py`
都会解析这些路径，也都会在模块顶层导入 lightgbm 和 torch，涉及与目录定位毫无关系的
OpenMP 和 CUDA 加载顺序竞态。曾有一个布局表测试，为了调用三次
`joinpath` 必须安装数 GB 依赖；而 `test-unit` 未安装这两个库，因此测试在收集阶段失败。
"""

from __future__ import annotations

from pathlib import Path

# 按新到旧排序。第一种是训练阶段当前写入的路径
#（`case_studies/utils/gbm.py:2334`）；另外两种仍予保留，因为迁移前的运行日志中
# 仍使用它们。每项依次包含 run_log 下的首个路径片段，以及 training hash 之后的片段。
BOOSTER_LAYOUTS: tuple[tuple[str, ...], ...] = (
    ("training", "models", "boosters"),
    ("training", "boosters"),
    ("models", "boosters"),
)


def booster_dir(case_dir: Path, training_hash: str) -> Path | None:
    """返回本次运行实际存在的首个 `BOOSTER_LAYOUTS` 布局；否则返回 None。

    通过检查文件系统而不是读取声明，因此使用旧布局的案例研究不会受影响：
    不存在的目录不可能匹配。只有多个目录同时存在时，顺序才会决定优先项；
    迁移到一半时就可能出现这种情况。

    None 表示“本次运行未保存 booster”，调用方据此理解为“该模型族不生成重要性
    指标”。路径错误时也会返回 None，因此需要测试该布局表：加载器此前只检查了
    两种较旧的布局，所以在 `nasdaq100_microstructure` 中什么也没找到；该案例的
    50 次 GBM 运行均使用第一种布局，导致 `13_model_analysis` 根据相关系数回退值
    绘制特征图，而正文却在描述基于增益的重要性。
    """
    for parts in BOOSTER_LAYOUTS:
        candidate = case_dir.joinpath("run_log", parts[0], training_hash, *parts[1:])
        if candidate.is_dir():
            return candidate
    return None

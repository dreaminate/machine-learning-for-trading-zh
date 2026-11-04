"""持久 ID 面板使用的实体资格规则，以及适用该规则的模型。

规则放在此模块，而非 ``case_studies/utils/latent_factors/panel.py`` 中
:func:`~case_studies.utils.latent_factors.panel.prepare_panel_data` 旁边；虽然放在那里
读起来最自然，但有一个原因不允许这样做：该包的 ``__init__`` 会有意无条件导入
``torch``，使 torch 自带的 cudart 在 ml4t 库加载之前先完成符号解析。因此，导入该包
中的任何内容都需要 torch，而读取此规则的覆盖检查会在有意不安装 torch 的环境中运行——
CI 的 ``test-unit`` 只安装其运行测试的导入依赖，不安装其他内容。

因此，规则定义放在无此依赖的模块中，再由 ``panel.py`` 导入。定义仍只有一处，
也仍由构建器拥有；仅文件位置不同。
"""

from __future__ import annotations

import polars as pl

#: 面板由 ``prepare_panel_data``（而非 ``prepare_ragged_panel_data``）构建，因而
#: 适用下方规则的潜在因子模型。PCA 对稠密的 ``T x N`` 收益矩阵进行因子分解，
#: 因此，若某列大多缺失，它就无法提供与其他列可用的协方差；非规则面板构建器没有
#: 此要求，因为 IPCA、CAE、SAE 和 SDF 按设计都接受不平衡的日期横截面。
PERSISTENT_PANEL_MODELS: frozenset[str] = frozenset({"pca"})

#: 实体要进入持久面板，至少需要出现在训练窗口中多少比例的日期里。该数值既未经过
#: 调优，也不是质量门槛：若低于二分之一，因子估计窗口内的大多数日期都没有该实体。
DEFAULT_MIN_COVERAGE = 0.5


def eligible_persistent_entities(
    keys: pl.DataFrame,
    *,
    entity_col: str,
    date_col: str,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> pl.DataFrame:
    """按完整程度从高到低返回足以进入持久 ID 面板的实体。

    ``keys`` 是判断资格所依据窗口中的 ``(entity, date)`` 行；该窗口是当前折的训练
    窗口，而非整个数据集。因此，一个实体即使在研究开始一段时间后才上市，待滚动
    窗口越过其上市时间后仍可满足资格条件。

    返回包含 ``(entity_col, len)`` 的数据框，而不是实体名称列表，因为
    ``prepare_panel_data`` 会按此顺序使用 ``max_entities`` 截断结果；调用方若只需
    名称，读取对应列即可。

    这是该规则的唯一实现。覆盖防护（``notebook_contracts.undercovered_prediction_members``）
    也会读取它，因此成员是否覆盖充分是相对于其自身构建器会接纳的实体判断，而非相对于
    整个面板；两处逻辑不会发生偏离。
    """
    n_dates_total = keys[date_col].n_unique()
    min_dates = max(int(n_dates_total * min_coverage), 10)
    return (
        keys.group_by(entity_col)
        .len()
        .filter(pl.col("len") >= min_dates)
        .sort(["len", entity_col], descending=[True, False])
    )


__all__ = [
    "DEFAULT_MIN_COVERAGE",
    "PERSISTENT_PANEL_MODELS",
    "eligible_persistent_entities",
]

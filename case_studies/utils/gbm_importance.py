"""说明如何将一组 LightGBM 增益重要性转换为按排名排列的 top-N 特征列表。

本模块仅使用 Polars，不会连带导入 lightgbm 或 torch。这是有意保持的依赖边界，
而不只是为了代码整洁；理由与 `case_studies/utils/booster_paths.py` 仅依赖标准库相同：
负责排序特征重要性的两个模块——`case_studies/utils/insight_chapter.py` 和
`case_studies/utils/model_analysis.py`——在模块顶层导入 torch 和 lightgbm，这会引发与
数据帧排序无关的加载顺序竞争。曾有一个测试为了验证排序规则而不得不导入其中一个模块，
结果在 `test-unit` 的收集阶段失败，因为该环境未安装这两个依赖。
"""

from __future__ import annotations

import polars as pl


def top_features_by_gain(importance: pl.DataFrame, top_n: int) -> list[str]:
    """按重要性从高到低返回实际用于树分裂的 `top_n` 个特征。

    `importance` 必须包含 `feature` 列和 `importance_norm` 列；调用方希望纳入均值计算的每个
    (feature, booster) 组合占一行。两个调用方都满足这一要求，但它们传入的数据范围不同；这并
    不影响规则本身：`insight_chapter.load_gbm_feature_importance` 传入一个选定配置的各折，
    因此均值按折计算；`model_analysis.load_gbm_feature_importance` 传入该案例研究中的所有
    gbm 配置，因此均值按 (configuration, fold) 计算。**合并数据会改变下文缺陷出现的频率，**
    但不会改变正确结果：池中没有任何 booster 用于分裂的特征没有排名；并列时仍必须采用固定
    的决胜规则。

    普通的 ``sort(...).head(top_n)`` 缺少以下两项处理。

    **均值增益不是正的有限数时，无论 `top_n` 取多少，都排除该特征。** 某特征的增益恰为零，
    说明没有任何树用它进行分裂，因此它没有可报告的排名。下游的
    `12_gradient_boosting/12_case_study_insights` 会对共同特征报告
    `linear_rank - gbm_rank`。在单个选定的 ETFs booster 中，71 个特征有 25 个增益为零；
    top-50 的截断点落在这组特征中，因而有四个从未参与分裂的特征也被报告了排名差。将所有
    gbm 配置合并后，零增益特征几乎消失：2026-09-19 的测量显示，`nasdaq100_microstructure` 的
    88 个特征中只有一个为零增益，而 `model_analysis` 服务的另外三个案例研究中一个也没有。
    这是因为某个 booster 忽略的特征被另一个 booster 用于分裂。

    **排序结果完全确定。** Polars 的排序不稳定，而所有零增益特征彼此并列，因此多次加载同一
    个 booster 会得到不同的前 50 个特征：同一进程内加载三次，sp500_options 的结果对称
    差有四个特征，ETFs 有六个。以特征名作为并列时的排序键，使截断结果取决于 booster，而不
    取决于运行过程。

    **`is_finite` 并非多余的防御性检查；缺少它会导致筛选错误。** 调用方按每折自身的最大增益
    归一化。因此，若某折的 booster 没有执行任何分裂，所有特征都会因零除以零而得到 `NaN`，
    并传入此函数。`mean()` 会传播该值；polars 对 `NaN > 0` 返回 `True`，并将 NaN 排在所
    有浮点数之前。因此，单独使用 `> 0` 会保留本说明承诺要排除的特征，并把它们排在最前；
    随后的并列决胜还会让这些特征按字母顺序稳定排列。调用方不应传入没有有效分裂的折：
    `model_analysis.load_gbm_feature_importance` 现在会在归一化前丢弃这样的折，而
    `insight_chapter` 会拒绝整个运行。此处的处理适用于第三个调用方没有做上述两项处理的情况。
    2026-09-19 的测量显示，合并加载器服务的四个案例研究共 331 个 (configuration, fold)
    组合中，没有任何组合的最大增益为零，因此目前发布的结果都不会遇到此情形。
    """
    ranked = (
        importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_importance"))
        .filter(pl.col("mean_importance").is_finite() & (pl.col("mean_importance") > 0))
        .sort(["mean_importance", "feature"], descending=[True, False])
    )
    return ranked.head(top_n)["feature"].to_list()

"""潜在因子模型族声明的行为版本。

这些常量会记入潜在因子训练身份，以替代源文件摘要；不改变结果的修复不得更改它们，
会改变结果的修改则必须递增相应版本。它们放在一个不导入其他模块的文件中，使两个读取方
都能访问同一组值：构建解析后身份的 ``adapter.py``，以及构建旧版身份的 ``cv.py``。
这样二者无需互相导入。若各自维护一份版本值，就会分别判定模型版本；一旦两者不一致，
同一个拟合结果就会登记为两个身份。

``LATENT_ADAPTER_VERSION`` 覆盖所有模型共用的流程：本包的面板和数据折准备、CV 循环、
库适配层以及适配器本身。若修改仅涉及一个模型，只递增该模型对应的版本项；因此编辑
``sae.py`` 不会触发 IPCA 重新拟合，而被此机制取代的整文件摘要无法区分这种情况。

每个版本项都描述同名文件中的运行器。``sae`` 的版本为 2，因为
``run_sae_fold_with_library`` 曾遗漏 ``batch_size``，于是库将未提供的值解释为以整个面板
作为一个批次；修复前拟合的结果属于另一种计算，不能复用。
"""

from __future__ import annotations

LATENT_ADAPTER_VERSION = 1

LATENT_MODEL_VERSIONS = {
    "cae": 1,
    "ipca": 1,
    "pca": 1,
    "sae": 2,
    "sdf": 1,
}

_LATENT_MODELS = frozenset(LATENT_MODEL_VERSIONS)


def latent_model_version(model_name: str) -> int:
    """单个潜在因子模型声明的行为版本。"""
    try:
        return LATENT_MODEL_VERSIONS[model_name]
    except KeyError as exc:
        raise KeyError(f"no declared runner version for latent model {model_name!r}") from exc

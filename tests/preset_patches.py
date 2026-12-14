"""仅供测试使用的模型 preset 覆盖项。

有意不导入 pytest：tests/generate_intermediates.py 会作为独立脚本运行
（`uv run python tests/generate_intermediates.py`，无需安装 dev extra）并导入此模块；pytest 下的 tests/conftest.py 也会导入它。
此前这张表有两个副本，后来出现了偏差——一处修复后，另一处仍保留旧值，且没有任何错误提示。
"""

from pathlib import Path

import yaml

# 应用于复制后 preset YAML 的逐模型类型 overrides。
# 目标：尽量缩小工作负载，同时仍能运行训练循环并写入 registry。
_TEST_PRESET_PATCHES: dict[str, dict] = {
    "lgb": {"max_iterations": 2, "checkpoint_interval": 1},
    # DL 模型族：2 个 epoch，每个 epoch 都生成 checkpoint。
    "lstm": {"n_epochs": 2, "checkpoint_interval": 1},
    "tsmixer": {"n_epochs": 2, "checkpoint_interval": 1},
    "tcn": {"n_epochs": 2, "checkpoint_interval": 1},
    "nlinear": {"n_epochs": 2, "checkpoint_interval": 1},
    # PatchTST 还需要缩短窗口。它采用 channel-independent 结构，因此 encoder
    # 处理的是 `batch_size x n_features` 序列——在此 fixture 的 nasdaq 面板中为 2048 x 88；
    # 每条序列的计算开销由窗口长度决定。preset 默认窗口长度为 60，CPU runner 无法在 600s 单元格预算内完成两折拟合。
    # 窗口长度 24 可容纳两个 patch（preset 的 patch_size 为 16、stride 为 8），这是仍能实际执行 patching、而不退化为单个 patch 的最小窗口。
    # 这项精简在 research-boundary 转换中被遗漏：在该笔记本不再绑定此名称前，`tests/overrides.yaml` 为它配置了 `LOOKBACK: 24`；
    # 而 preview 精简无法设置此值——`_SEQUENCE_PREVIEW_FIELDS` 为 {folds, max_symbols, max_train_sequences}。
    "patchtst": {"n_epochs": 2, "checkpoint_interval": 1, "params": {"lookback": 24}},
    # TabDL：2 个 epoch。
    "tabm": {"n_epochs": 2, "checkpoint_interval": 1},
    # Latent factors：2 个 epoch。
    "cae": {"n_epochs": 2, "checkpoint_interval": 1},
    "sdf": {"n_epochs": 2, "checkpoint_interval": 1},
    "sae": {"n_epochs": 2, "checkpoint_interval": 1},
    # IPCA 的 ALS 在 fixture 横截面上需要比生产数据多得多的迭代——sp500_equity_option_analytics 的
    # 21 个资产面板在 K=2 时每折需 259-693 次——但无需为此修改 max_iter：固定版本的 ml4t-models 构建默认将 max_iter 设为 10,000，
    # 此路径也不会缩小该值。这里提高 factor_ridge/gamma_ridge：fixture 正好处于 K=2/K=3 的识别边界，
    # 在未正则化的 1e-6 默认值下，收敛对浮点运算路径非常敏感，导致两台机器上的结果稳定地发生分歧
    # （测量前后对比见 tests/overrides.yaml 中的 11b_ipca 条目）。正则化是改善条件数的修正，而不是增加计算预算。
    #
    # 该项不包含 n_epochs 或 checkpoint_interval，与上方八个条目不对称，这是有意为之。IPCA 每折通过 ALS 拟合一次，且只发布最终 checkpoint，
    # 因此没有可缩短的 epoch，也没有可设置 checkpoint 的间隔；同属这一类型的另一个模型 `pca` 则完全没有此处条目。
    # 这两个键曾从基于 epoch 的相邻配置中原样复制过来，并将 checkpoint_interval 设为 1；latent-factor adapter 会直接拒绝该值
    # （latent_factors/adapter.py:236-239），因为它对这些模型没有意义——经该 adapter 解析的每次 ipca 运行都会失败。不要为了与上方代码块对称而恢复它们。
    "ipca": {"factor_ridge": 1e-2, "gamma_ridge": 1e-2},
}


def _patch_presets_for_testing(config_dir: Path) -> None:
    """将精简工作负载的值写入复制后的 preset YAML，供测试使用。"""
    for model_type, overrides in _TEST_PRESET_PATCHES.items():
        model_dir = config_dir / model_type
        if not model_dir.exists():
            continue
        for preset_path in model_dir.glob("*.yaml"):
            preset = yaml.safe_load(preset_path.read_text())
            if preset is None:
                continue
            # 对 `params` 执行合并而不是替换：某个条目只精简一个架构参数时，不应连同该代码块中的其他配置一起丢弃。
            nested = overrides.get("params")
            preset.update({k: v for k, v in overrides.items() if k != "params"})
            if nested:
                preset["params"] = {**(preset.get("params") or {}), **nested}
            with open(preset_path, "w") as f:
                yaml.dump(preset, f, default_flow_style=False)


# training menu YAML 中每个 family 的最大 config 数（兼顾测试速度和覆盖完整性）。
# 仅应用于 sweep config 同质的模型族（linear、gbm）。
# DL、TabDL、latent 和 causal 模型族不做裁剪，因为每个 config 往往对应一本专用笔记本
# （例如 09_dl_lstm、10_dl_tsmixer）。
_MAX_CONFIGS_PER_FAMILY = 2
_TRIM_FAMILIES = {"linear", "gbm"}


def _spread(configs: list, keep: int) -> list:
    """按菜单顺序返回覆盖整个菜单的 ``keep`` 个 config。

    不是 ``configs[:keep]``。training menu 按一条路径排列——从 ``ols``、``ridge_a0.001``、``ridge_a0.01``，……一直到 ``enet_f0.85``——
    因此，最前面的两个条目惩罚强度差异最小；只保留菜单开头这部分，就必然保留无法区分的配置组合。crypto 的 ``fwd_ret_8h`` 菜单有 28 项，
    取前两项会留下 ``ols`` 和 ``ridge_a0.001``；两者在 registry 记录的所有统计量上都一致：rank IC 依据预测值排序，0.001 的惩罚强度不会改变排序。
    于是 fixture 中的模型比较没有可区分的结果，``11_ml_pipeline/07_case_study_insights`` 拒绝一个无法判定的第一名是正确的；
    正是这一拒绝导致 main 上的 ch11-12 失败。

    改为跨越整个菜单取样，则会保留 ``ols`` 和 ``enet_f0.85``：仍是两个 config 的预算，但用于选择规则能够区分的配置。
    """
    if keep >= len(configs):
        return list(configs)
    if keep == 1:
        return [configs[0]]
    step = (len(configs) - 1) / (keep - 1)
    return [configs[round(i * step)] for i in range(keep)]


def _trim_label_configs(cs_config_dir: Path) -> None:
    """将 sweep 模型族的 training menu YAML 裁剪至最多 _MAX_CONFIGS_PER_FAMILY 项。

    菜单位于 ``config/training/fwd_*.yaml``。此函数的早期副本使用 ``config/fwd_*.yaml`` 进行 glob，
    没有匹配到任何文件，却静默地让所有 sweep 模型族继续保留完整配置。
    """
    training_dir = cs_config_dir / "training"
    label_root = training_dir if training_dir.exists() else cs_config_dir
    for label_yaml in label_root.glob("fwd_*.yaml"):
        data = yaml.safe_load(label_yaml.read_text())
        if data is None or not isinstance(data, dict):
            continue
        trimmed = False
        for family, configs in data.items():
            if (
                family in _TRIM_FAMILIES
                and isinstance(configs, list)
                and len(configs) > _MAX_CONFIGS_PER_FAMILY
            ):
                data[family] = _spread(configs, _MAX_CONFIGS_PER_FAMILY)
                trimmed = True
        if trimmed:
            with open(label_yaml, "w") as f:
                yaml.dump(data, f, default_flow_style=False)

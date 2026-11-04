"""各模型族在 preview 层级下接受哪些缩减参数键。

这些集合是笔记本的 ``PREVIEW_REDUCTIONS`` 参数块与读取它的模型族解析器之间的约定，
因此会在运行开始前检查：``tests/test_pm_helpers.py`` 会读取这些集合，在测试收集阶段
就拒绝拼写错误的键，而不是等到冒烟运行四十分钟后才在单元超时时发现。

这些集合独立于执行约束的解析器保存在此处，因为五个模型族模块中有四个会在模块级
导入 ``torch``，而运行该检查的作业并未安装 torch。每个解析器都会从此处导入对应集合，
因此防护检查和解析器读取的是同一对象，彼此不会偏离。
"""

from __future__ import annotations

DML_PREVIEW_FIELDS = {"max_samples", "max_symbols", "n_folds", "n_placebo"}

GBM_PREVIEW_FIELDS = {
    "checkpoint_interval",
    "folds",
    "max_iterations",
    "max_symbols",
    "train_sample_frac",
}

LATENT_PREVIEW_FIELDS = {
    "folds",
    "max_iter",
    "max_symbols",
    "n_epochs",
    "n_epochs_cond",
    "n_epochs_moment",
    "n_epochs_unc",
    "n_factors",
}

LINEAR_PREVIEW_FIELDS = {"folds", "max_symbols", "train_sample_frac"}

SEQUENCE_PREVIEW_FIELDS = {
    "folds",
    "max_symbols",
    "max_train_sequences",
    "max_predict_sequences",
}

TABM_PREVIEW_FIELDS = {"checkpoint_interval", "folds", "max_symbols", "n_epochs"}

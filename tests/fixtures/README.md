# 测试 Fixtures

这里存放最小 results JSON 文件，会被 seed 到测试输出目录中，使下游 notebook（latent factors、DL、backtest 等）无需依赖上游 notebook 执行顺序，也能找到 baseline results。

这些 **不是真实结果**，只包含合理的 placeholder values，用于让 comparison/selection 代码路径可以执行而不崩溃。

由 `conftest.py::seeded_output_dir` fixture 负责 seed。

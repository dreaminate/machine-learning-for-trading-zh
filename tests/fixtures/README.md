<a id="test-fixtures"></a>

# 测试数据（Fixtures）

这里存放最小结果 JSON 文件，预置到测试输出目录中，使下游 Notebook（潜在因子、深度学习、回测等）无需依赖上游 Notebook 的执行顺序，也能找到基准结果。

这些**不是真实结果**，只包含合理的占位值，使比较与选择的代码路径能够执行而不崩溃。

由 `conftest.py::seeded_output_dir` fixture 负责预置。

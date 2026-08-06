# 共享工具

这里是所有章节和案例研究都会导入的库代码。Notebook 从仓库根目录运行，因此 `import utils` 和 `from utils.x import y` 无需安装即可解析。这些代码用于 **导入**，不是直接运行；命令行工具见 [`scripts/`](../scripts)。

**配置与路径。** `config.py` 加载并验证 `.env` 中的路径和设置（同时处理 CUDA 库路径）；`paths.py` 保存章节 registry，并解析章节、案例研究和输出目录，避免 notebook 硬编码位置。

**图表。** `style.py` 定义 ML4T 配色，以及 matplotlib / Plotly 默认设置，使全书图表保持一致视觉风格。

**数据。** `data_quality.py` 汇总覆盖范围、检查 OHLC 不变量，并为快速测试子集化 symbols；`downloading.py` 是 `data/` 下载脚本的共享骨架（参数解析、路径/YAML 解析、原子写入）；`artifact_specs.py` 加载每个案例研究的 YAML sidecar，用来描述市场数据、标签和特征。

**建模与交叉验证。** `modeling.py` 是主力模块：加载建模数据集、解析模型配置、准备 folds 并检测 schema；`cv_splits.py` 构建 walk-forward splits（calendar-aware、leakage-safe）；`predictions_cache.py` 缓存 long-form prediction frames，使教学 notebook 不必重复计算。

**可复现性。** `reproducibility.py` 在一个调用中设置 Python、NumPy 和 Torch（CPU + CUDA）随机种子；`storage_benchmarks.py` 提供第 2 章存储基准背后的合成数据和计时 harness。

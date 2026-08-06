# 读者脚本

这里放的是少数读者会从仓库根目录直接运行的独立命令行工具（`uv run python scripts/<name>.py`）。这些是你要 **执行** 的程序；notebook 依赖的可导入库代码在 [`utils/`](../utils) 中。

- **`verify_installation.py`**：安装后首先运行；它会导入核心依赖，并报告 CUDA、matplotlib 和 Plotly 是否可用。
- **`download_artifacts.py`**：拉取预计算模型预测和回测结果，使第 11-20 章案例研究 notebook 无需从零重新训练即可运行。
- **`sync_notebooks.py`**：从 Jupytext `.py` 源文件重新生成 notebook 的 `.ipynb`（或反向同步）；传入 `--check` 只报告哪些成对文件发生漂移。
- **`sanitize_notebook_paths.py`**：从已提交 notebook 输出和 metadata 中剥离机器特定绝对路径；如果有路径漏进提交，CI 会失败。
- **`notebook_provenance.py`**：pre-commit gate；它给每个已执行 notebook 盖上对应 `.py` 源文件的 git hash，并阻止提交过期或 test-mode 运行结果。

> 内部 registry 维护工具（backfills、schema migrations、一次性数据修复）有意不放在本仓库中；它们位于维护者单独的 workspace。

<a id="reader-scripts"></a>

# 读者脚本

这里放的是少数读者会从仓库根目录直接运行的独立命令行工具（`uv run python scripts/<name>.py`）。这些是你要 **执行** 的程序；notebook 依赖的可导入库代码在 [`utils/`](../utils) 中。

- **`verify_installation.py`**：安装后首先运行。它导入核心依赖，并报告 CUDA、matplotlib 和 Plotly 是否正常工作。
- **`download_artifacts.py`**：校验并安装已发布的注册表、模型文件、预测和回测结果，以便第 11-20 章利用缓存运行。
- **`create_experiment.py`**：将已安装的只读运行日志复制为可写实验，并通过 `ML4T_OUTPUT_DIR` 隔离。
- **`sync_notebooks.py`**：根据 Notebook 的 Jupytext `.py` 源文件重新生成 `.ipynb`，也支持反向转换；
  传入 `--check` 时，仅报告哪些文件对已不同步。

这就是该目录的全部内容：这里的每个工具都供读者运行。CI 强制执行的检查和修复已提交 Notebook
的工具位于 [`.github/scripts/`](../.github/scripts)。阅读本书不需要这些工具；提交拉取请求时可能用到，
检查失败时会说明需要运行哪一个：

- `notebook_provenance.py stamp <nb.ipynb> --executor <env> --production`：重新写入 Notebook 的执行溯源记录。
  若运行时确实覆盖了参数，应传入 `--parameters '{"MAX_SYMBOLS": 5}'`，而非 `--production`。
  两者必须提供一个，因为 Notebook 自身的 `metadata.papermill.parameters` 可能在其所描述的运行结束后仍然残留。
  对于已写入记录但此后 `.py` 源文件又发生变动的 Notebook、来自测试模式运行的 Notebook，
  以及溯源记录与已提交 Notebook 中 `injected-parameters` 单元不一致的情况，pre-commit 检查都会失败。
  未写入记录的 Notebook 会被报告，但在记录补全、检查切换为 `--strict` 之前，不会导致失败。
- `strip_empty_cell_tags.py`：当文件对同步检查报告 `.ipynb` 含有对应 `.py` 中不存在的空 `tags: []` 时运行。
- `sanitize_notebook_paths.py`：删除已提交 Notebook 输出中与具体机器有关的绝对路径。
  该工具目前也会改写源码，因此提交前应检查差异。
- `update_offerings.py`：根据 Maven 的公开日程改写根 README 中的课程、工作坊和免费课区块，
  防止活动结束后 README 仍保留过时日期。`--check` 只报告过时内容，不写入文件；
  `README Offerings` 工作流每天执行检查，发现变化时创建拉取请求。

> 内部注册表维护工具（数据回填、数据结构迁移、一次性数据修复）有意**不**放在本仓库中；它们位于维护者单独的工作区。

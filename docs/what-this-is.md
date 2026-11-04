<a id="what-this-repository-is-and-what-it-is-not"></a>

# 这个仓库是什么，又不是什么

在你投入时间之前，本页说明这些代码能做什么。内容分为四个层次，从“现在用一条命令就能运行”到“完全不作承诺”。先读一遍，可以避免为仓库无法支持的工作制定计划。

如果只读一句话：**本书案例研究所依据的结果可以下载，因此无需训练任何模型就能获取这些结果。** 章节 Notebook 则不同，其中许多会现场训练自己的模型，这正是它们的目的。超出这两类使用方式后，所需投入会逐步增加。

---

<a id="1-reproduce-directly"></a>

## 1. 直接复现

无需训练、无需 GPU、无需付费数据。

**章节 Notebook。** 27 章中的大多数使用免费数据集即可运行：

```bash
uv run python data/download_all.py --free-only
uv run python 01_process_is_edge/factor_regimes.py
```

免费下载内容包括约 1.5 GB 的公司特征面板；加上 `--skip-firm-characteristics` 可跳过该面板，其余核心 ETF、加密资产和因子数据合计约 70 MB。有些 Notebook 需要专用 Docker 镜像，有些需要授权数据集（见第 3 层）；各 Notebook 都会在开头说明。参见 [Docker 环境](../envs/README.md)和[数据指南](../data/README.md)。

**已发布的案例研究结果。** 产物发布包包含本书图表所依据的完整运行日志，因此分析 Notebook 会读取真实的已登记结果，无需重新训练来获取它们。其中一些 Notebook 仍会根据下载的产物重新计算下游量，包括成本级联、附加风险控制和投资组合统计量。因此，即使没有重新训练，生成的图也可能与书中印刷的图有所不同。参见下文“重新运行时需要预期的一件事”。

```bash
uv run python scripts/download_artifacts.py --cs etfs   # 33 MB
uv run python scripts/download_artifacts.py             # 全部九个案例，约 3.1 GB
```

以下是直接从发布包统计的内容：

| | 训练运行 | 预测集 | 回测 |
|---|---:|---:|---:|
| 全部九个案例研究 | 860 | 1,119 | 11,099 |
| 仅 `etfs` | 53 | 128 | 759 |

这些产物是模型分析和策略分析阶段的输入；这是从全新克隆的仓库得到真实结果的最短路径：

```bash
uv run python scripts/download_artifacts.py --cs etfs
uv run python case_studies/etfs/13_model_analysis.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="2-modify-with-reasonable-effort"></a>

## 2. 在合理投入下修改

要改变案例研究*做什么*，需要修改配置，而非代码。模型 Notebook 内部不保存超参数网格，而是读取三类文件：

| 文件 | 控制内容 |
|---|---|
| `case_studies/{cs}/config/setup.yaml` | 资产池、标签、决策频率、成本、回测参数扫描、GBM 设备 |
| `case_studies/{cs}/config/training/{label}.yaml` | 各模型家族运行哪些预设 |
| `case_studies/config/{model_type}/{preset}.yaml` | 实际超参数 |

对于梯度提升和线性模型家族，只需添加一个预设文件，并在训练菜单中列出它的名称：下次运行会训练该预设，以新的哈希值登记结果，分析 Notebook 便会将它与本书原有的运行结果一同读取。请在可写实验中操作，以保留下载的发布包原样。

深度模型、深度表格模型、潜在因子和因果阶段的分派范围更窄：它们按架构或固定模型名称选择，对于列表中无法识别的预设，会跳过而不训练。在假定新预设会运行之前，请检查你要使用的阶段。

完整流程见[运行 Notebook](running-notebooks.md#experimenting-without-changing-the-release-baseline)，其中包括哪些阶段会用自身常量覆盖预设值。请留意那张覆盖表：少数阶段会忽略你所修改预设中的部分值，表中逐一列出了这些阶段。

这里的合理投入，是指对一个案例研究中的单个模型家族进行数分钟到数小时的计算，而非运行完整流水线。

<a id="3-needs-substantial-infrastructure"></a>

## 3. 需要较多基础设施

以下工作有支持，也有文档，但并非一个周末的练习就能完成。请提前规划。

**从头到尾重新训练一个案例研究。** 作者机器上九个案例已发布的运行日志总计 73 GB，其中两个案例占据主要部分：

| 案例研究 | 已登记回测 | 运行日志大小 |
|---|---:|---:|
| `nasdaq100_microstructure` | 12,531 | 28 GB |
| `us_equities_panel` | 1,313 | 30 GB |
| `sp500_equity_option_analytics` | 2,931 | 7.7 GB |
| `etfs` | 2,415 | 2.5 GB |
| 其余五个 | 每个 525 至 2,536 | 224 MB 至 2.3 GB |

可下载的发布包是其中经过精简的部分，因此 `etfs` 安装后为 45 MB，而非 2.5 GB。复现完整的参数扫描需要相应的算力与磁盘空间，并持续数天。

**GPU 相关工作。** 深度学习章节，以及案例研究中的深度模型和深度表格模型家族，均面向 CUDA GPU 编写。多数也能在 CPU 上运行，但速度慢得多。有些完全不能在 CPU 上运行：当 PyTorch 无法识别 CUDA 设备时，`crypto_perps_funding` 的四个模型 Notebook（`07_gbm`、`08_tabular_dl`、`09_dl_lstm`、`10_dl_tcn`）会报错并停止；`us_firm_characteristics` 的深度模型 Notebook 标注为仅支持 GPU。GPU 上的梯度提升结果也无法与 CPU 运行结果做到逐比特一致。GPU 配置见[安装](installation.md)。

**AlgoSeek 数据。** 三个案例研究读取 AlgoSeek 数据：`nasdaq100_microstructure`、`sp500_options` 和 `sp500_equity_option_analytics`。它们所需的四个数据集均无需账号、API 密钥或许可申请即可获取。AlgoSeek 公开提供其中三个：NASDAQ-100 分钟 bars 和 S&P 500 期权链，可通过一个脚本转换为加载器读取的格式；NASDAQ-100 TAQ 逐笔数据只需解压。第四个数据集是 S&P 500 日频 bars，经 AlgoSeek 许可随本仓库分发，无需另行下载或配置。参见 [AlgoSeek 数据集](../data/README.md#algoseek-datasets)。这些案例研究中的其他内容都从原始数据重新构建。

<a id="4-not-promised"></a>

## 4. 不作承诺的内容

这是一本书的配套教学与演示仓库，不是研究平台，也不是生产交易系统。

- 这里没有任何策略被承诺能够盈利；部分策略特意展示了失败结果，因为失败本身就是要学习的内容。
- 第 25 章通过 Interactive Brokers、Alpaca 和 QuantConnect 的实际集成示例介绍实盘交易。这些是接口演示，不是应当直接投入资金使用的部署方案。
- 本仓库不提供从 Notebook 到运行中策略的开箱即用路径，不提供托管服务，也不作支持承诺。

---

<a id="one-thing-to-expect-when-you-re-run"></a>

## 重新运行时需要预期的一件事

在自己的机器上重新运行时，部分案例研究的数字会略有变化。程序库版本、硬件，以及使用 CPU 还是 GPU，都会对结果产生细微影响；CUDA GPU 上的梯度提升也不保证逐比特确定性。点估计会变化，本书的结论并不依赖最后一位数字。当仓库中的数字与纸质书不一致时，仓库提供的是当前值，书中提供的是写作时的值。

如果你发现的差异大到足以改变结论，值得报告：请提交 [issue](https://github.com/stefan-jansen/machine-learning-for-trading/issues)。

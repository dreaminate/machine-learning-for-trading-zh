<a id="chapter-25-live-trading-systems"></a>

# 第 25 章：实盘交易系统

从盈利回测转向实盘执行，是大多数算法交易项目失败的环节。问题不在于策略没有优势，而在于生产系统与研究环境存在细微差异，逐渐侵蚀收益。本章演示如何通过统一框架，在回测、模拟交易和实盘模式下运行完全相同的策略代码，从而消除这种差异。

<a id="learning-objectives"></a>

## 学习目标

完成本章后，你将能够：

1. 说明研究与生产之间的技术差异为何是主要失败原因之一，以及统一框架如何降低这一风险。
2. 设计双模式、事件驱动的交易架构，使确定性的策略逻辑在回测、模拟交易和实盘执行中保持不变。
3. 从资产覆盖、执行质量和运维负担等角度比较经纪商、交易所和托管平台部署方案。
4. 使用显式状态机对订单处理建模，支持部分成交、取消、拒绝和幂等崩溃恢复。
5. 验证完整流水线的技术一致性，覆盖原始数据、特征、预测、仓位规模和订单。
6. 通过上线前检查、影子交易、熔断开关和对账流程，规划分阶段实盘部署。

<a id="chapter-sections"></a>

## 章节内容

| 节 | 标题 | 核心思想 |
|---------|-------|-----------|
| 25.1 | 统一的研究到生产框架 | 回测和实盘模式使用相同策略代码，消除双流水线差异错误。 |
| 25.2 | 接入 Interactive Brokers | IBKR 通过 TWS/Gateway 连接管理和状态对账提供多资产覆盖。 |
| 25.3 | 接入 Alpaca | 通过 REST/WebSocket API，以较低部署门槛支持美国股票、ETF 和加密资产。 |
| 25.4 | QuantConnect 与托管平台 | 比较自托管和托管平台在速度、灵活性及知识产权暴露方面的取舍。 |
| 25.5 | 订单生命周期管理 | 实盘执行是有状态的异步过程，需要正式状态机和幂等恢复。 |
| 25.6 | 通过流水线验证确保技术一致性 | 对数据、特征、预测和订单分阶段进行一致性测试，以区分代码错误和市场变化。 |
| 25.7 | 运行就绪性 | 纵深防御安全控制弥合“代码可以运行”和“可以安全投入资金交易”之间的差距。 |

<a id="notebooks"></a>

## Notebook

<a id="251-the-unified-research-to-production-framework-notebooks-01-and-02"></a>

### 25.1 统一的研究到生产框架（Notebook 01 和 02）

*证明相同策略类在回测引擎和实盘引擎中会生成完全相同的信号。*

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 01 | [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) | 在相同 ETF 数据上，分别通过 `ml4t.backtest.Engine` 和 `ml4t.live.LiveEngine` 运行简单的双均线交叉策略，再比较信号，证明 9/9 完全一致。演示无需修改代码即可部署的主张。 |
| 02 | [`02_etfs_deployment_loop`](02_etfs_deployment_loop.ipynb) | 本章核心的七步部署周期演示：通过 `ml4t-data` 刷新 ETF 数据，重新计算仅含金融数据的特征子集，使用案例中的 α=10⁶ 正则化重新拟合 Ridge 回归器，持久化部署产物，预测实盘窗口，通过 `ml4t.backtest.Engine` 重放以生成离线参考记录，并将最新 top-K 投资组合连同运行记录一起暂存以供监控。 |

<a id="252-integrating-with-interactive-brokers-notebooks-03-and-12"></a>

### 25.2 接入 Interactive Brokers（Notebook 03 和 12）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 03 | [`03_ib_paper_trading_demo`](03_ib_paper_trading_demo.ipynb) | 通过 `IBBroker` 连接 IB TWS/Gateway，使用 `SafeBroker` 包装（影子模式、仓位/订单/每日亏损限制、持久化 `RiskState`、通过 `safe_broker.connect()` 执行启动对账），并运行动量策略。若无法连接 TWS，会明确失败并提示运维检查清单，不会静默回退。 |
| 12 | [`12_ib_basket_rebalance_demo`](12_ib_basket_rebalance_demo.ipynb) | 将 IB 单订单演示扩展为针对 20 只美国大盘股的完整每日再平衡工作流：通过 `SafeBroker.connect()` 与持久化状态文件进行启动对账，使用 `asyncio.gather` 和 `SafeBroker` 提交组合订单，成交后轮询状态，并汇总相对于前收盘价的滑点。需要连接实时 TWS 或 Gateway 模拟交易会话，不会静默回退。 |

<a id="253-integrating-with-alpaca-notebooks-04-and-05"></a>

### 25.3 接入 Alpaca（Notebook 04 和 05）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 04 | [`04_alpaca_paper_trading_demo`](04_alpaca_paper_trading_demo.ipynb) | 完整的 Alpaca 模拟交易工作流：凭据验证、SafeBroker 包装、ETF 动量策略和订单类型演示。在无界面 papermill 模式（`ML4T_HEADLESS_PAPERMILL=1`）下，Notebook 会自动切换 `LIVE_FEED=0`，并使用字典式 `MockBroker` 运行模拟路径；它根据结果记录成交状态（`filled` / `rejected` / `unsupported`），而非盲目记录为成交。 |
| 05 | [`05_alpaca_crypto_live_demo`](05_alpaca_crypto_live_demo.ipynb) | 将案例研究中的 19 个永续合约范围（Binance USDT）映射到 Alpaca USD 现货，其中 11 个交易对可交易，ADA、APT、ATOM、BNB、COMP、INJ、NEAR 和 SUI 不可交易；随后在可执行子集上将策略改写为动量 z-score 代理，并处理带时区的 UTC 资金费率时段。无界面 papermill 下会像 Notebook 04 一样自动切换 `LIVE_FEED`。 |

<a id="254-quantconnect-and-managed-platforms-notebook-06"></a>

### 25.4 QuantConnect 与托管平台（Notebook 06）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 06 | [`06_quantconnect_case_study`](06_quantconnect_case_study.ipynb) | 将预先计算的 46,466 条 ETF 预测（95 个代码、497 个日期，2024-01-02 至 2025-12-23）导出为兼容 QuantConnect 的 JSON，演示预测桥接模式，避免在 LEAN 中重新实现特征工程。 |

<a id="255-order-lifecycle-management-notebook-07"></a>

### 25.5 订单生命周期管理（Notebook 07）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 07 | [`07_order_state_machine`](07_order_state_machine.ipynb) | 使用包含 10 种状态和 19 种有效状态—事件转换的有限状态机实现订单生命周期，并记录和可视化审计轨迹。演示无效转换拒绝、PENDING_CANCEL → FILLED 竞态，以及成交加权平均价格计算。替换订单流程不在本例范围内，位于 `ml4t.live.safety`。 |

<a id="256-ensuring-technical-parity-through-pipeline-verification-notebooks-08-09-and-11"></a>

### 25.6 通过流水线验证确保技术一致性（Notebook 08、09 和 11）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 08 | [`08_pipeline_verification`](08_pipeline_verification.ipynb) | 在确定性的合成数据带上运行 5 项门控一致性测试和 1 项预期差异（特征预热），生成兼容 CI 的通过/失败摘要。使用固定的 `SYMBOL_OFFSETS` 代替进程随机哈希，确保不同机器上的数据带逐字节一致；若 Papermill 下无法运行异步实盘流水线，则输出 SKIP，而不是针对空实盘日志静默通过。 |
| 09 | [`09_crypto_funding_deployment_loop`](09_crypto_funding_deployment_loop.ipynb) | 演示跨两个场所的完整机器学习到实盘流水线：OKX 提供数据层（19 个永续合约研究范围中可用子集的 K 线和 8 小时资金费率），Alpaca 模拟交易则在 11 个美元计价现货交易对上提供执行层。使用第 12 章面板训练 LightGBM 三分类方向模型，然后运行一个部署周期：连接、训练、持久化、预测实盘横截面、暂存订单并写入运行记录。 |
| 11 | [`11_fx_deployment_loop`](11_fx_deployment_loop.ipynb) | 使用 IB 模拟交易同时作为数据层和执行层运行外汇部署循环：从路由订单的同一 TWS/Gateway 会话获取实时外汇 K 线，计算符合第 12 章外汇模式的动量/套息/美元因子特征，对交易对排序，并做多预测收益为正的 top-K 交易对，运行每日模拟再平衡循环。单一经纪商结构与 §25.6 中 OKX + Alpaca 分场所加密资产案例形成对比。 |

<a id="257-operational-readiness-notebooks-10-and-13"></a>

### 25.7 运行就绪性（Notebook 10 和 13）

| # | Notebook | 教学内容 |
|---|----------|-----------------|
| 10 | [`10_safety_risk_demo`](10_safety_risk_demo.ipynb) | 让 SafeBroker 的六项风险控制进入各自的失败场景：订单规模限制、仓位限制、速率限制、资产限制、重启后仍会持久化的熔断开关，以及使用 VirtualPortfolio 并携带加权平均成本基础的影子模式。重复订单过滤和价格偏差检查也可通过相同的 `LiveRiskConfig` 配置，但本章没有演示；每日亏损监控触发熔断的场景在 Notebook 13 中运行。 |
| 13 | [`13_runtime_safety_showcase`](13_runtime_safety_showcase.ipynb) | 在失败场景下验证运行时安全契约：通过 `max_data_staleness_seconds` 拒绝过时数据；模拟每日亏损超限时自动触发熔断（并验证重建 `SafeBroker` 后锁存状态仍存在）；通过 `SafeBroker.connect()` 与故意不一致的持久化状态文件执行启动对账；以及 `LiveEngine.runtime_status()` 健康状态转换（`stopped` → `ok` → `feed_silent`）。最后演示 `ml4t-live status` CLI。无需真实经纪商。 |

<a id="running-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行：生产模式
uv run python 25_live_trading/01_unified_framework_demo.py

# 测试模式（通过 Papermill 减少数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "25_live_trading"

# 无界面模式（不显示图形）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 25_live_trading/01_unified_framework_demo.py
```

<a id="required-environment-variables"></a>

## 必需的环境变量

实盘经纪商 Notebook 会从环境变量读取凭据（通常由 `.env` 加载）：

- `ALPACA_API_KEY` 和 `ALPACA_SECRET_KEY`：Notebook 02、04、05 和 09 进行 Alpaca 模拟交易及获取加密资产
  行情数据时需要。
- `127.0.0.1:7497` 上的 Interactive Brokers TWS 或 Gateway（模拟交易）：Notebook 03、11 和 12 需要。
  关闭 `Read-Only API` 标记并添加回环可信 IP。各 Notebook 的 CLIENT_ID 硬编码且彼此不同（03 使用 10，
  11 使用 11，12 使用 12），因此可以连续运行而不会发生套接字冲突。
- OKX REST API（`public` 端点，无需密钥）：Notebook 09 用于获取永续合约 K 线和资金费率。SDK 包含在
  `live` extra 中（`uv sync --extra live`）；其 PyPI 名称是 `python-okx`，而不是 `okx`。

<a id="deferred--environment-gated-notebooks"></a>

## 延后运行/受环境条件限制的 Notebook

| Notebook | 原因 | 运行方式 |
|----------|--------|------|
| `03_ib_paper_trading_demo` | 需要启动 IB Gateway，且必须处于美国股票常规交易时段（纽约时间周一至周五 09:30–16:00）。 | 在市场交易时段运行，并确保 TWS 可通过端口 7497 访问。 |
| `12_ib_basket_rebalance_demo` | 需要启动 IB Gateway，且状态文件对账必须干净（排练运行之间删除 `~/.ml4t/live_state/basket_demo_*.json`）。 | 与 Notebook 03 相同；重新运行前还要重置状态文件。 |
| `11_fx_deployment_loop` | 需要启动 IB Gateway；外汇每周交易 5 天，因此常规交易时段要求不适用。 | 按常规方式重新运行。 |
| `04_alpaca_paper_trading_demo` | 在无界面 Papermill 模式（`ML4T_HEADLESS_PAPERMILL=1`）下，Notebook 会自动切换 `LIVE_FEED=0` 并运行模拟路径，因为 Alpaca WebSocket 循环与 `nest_asyncio` 不兼容，且生产计时器无法取消内部流式任务。若要使用真实 WebSocket 行情，请在 Jupyter 中交互运行。 | 显式设置环境变量：`ML4T_HEADLESS_PAPERMILL=1 papermill 04_alpaca_paper_trading_demo.ipynb out.ipynb`。 |
| `05_alpaca_crypto_live_demo` | 无界面 Papermill 下会进行相同的 `LIVE_FEED` 自动切换。 | 同上。 |

<a id="dependencies"></a>

## 依赖

- **上游**：第 6 至 20 章提供案例研究预测，供 QuantConnect 导出和机器学习策略演示使用。
- **下游**：第 26 章（MLOps）在此处建立的部署模式基础上继续展开。

主要库：
- `ml4t-backtest`: backtest engine and strategy base class
- `ml4t-live` (>=0.1.0) - live engine, `SafeBroker` with enforced position/order/daily-loss caps, persisted `RiskState`, startup reconciliation, `VirtualPortfolio` for shadow mode, and the `ml4t-live` CLI (`status`, `shadow`)
- `alpaca-py`: Alpaca broker integration
- `ib_async`: Interactive Brokers connection
- `python-okx`: OKX exchange SDK (used by notebook 09)

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**进阶**

- [交易系统中的现有模型、挑战模型与影子评估](https://ml4trading.io/primer/champion-challenger-evaluation-and-shadow-mode-in-trading-systems/)
- [训练与服务偏差、时点连接和特征库](https://ml4trading.io/primer/training-serving-skew-point-in-time-joins-and-feature-stores/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Larry Harris** (2003). Trading and Exchanges: Market Microstructure for Practitioners. *Oxford University Press*.
- **Ananth Madhavan** (2002). [Market Microstructure: A Practitioner's Guide](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Christopher Schwarz et al.** (2022). [The 'Actual Retail Price' of Equity Trades](https://doi.org/10.2139/ssrn.4189239).

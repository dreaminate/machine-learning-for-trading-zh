<a id="chapter-21-reinforcement-learning-for-execution-and-hedging"></a>

# 第 21 章：用于执行与对冲的强化学习

本章说明强化学习为何只在金融中的某些场景里有用。核心在于区分预测与控制：监督学习预测可能发生什么；当行动会影响未来结果时，RL 决定下一步做什么。本章最有说服力的观点是，RL 的结构更适合执行、做市和对冲，而非广泛寻找 alpha，因为这些任务的目标更明确、反馈回路更紧密，奖励信号也更站得住脚。

<a id="learning-objectives"></a>

## 学习目标

- 将执行、做市和衍生品对冲问题表述为部分可观测马尔可夫决策过程，并以经济含义一致的方式设计状态、行动、奖励和约束
- 根据动作空间结构、样本效率需求和稳定性要求，为金融任务匹配基于价值的方法与 actor-critic 强化学习方法
- 在受控模拟和加密货币数据场景中，将强化学习执行策略与 TWAP 及 Almgren-Chriss 风格的执行计划进行基准比较，并审慎解读表面上的收益
- 在交易成本下，使用盈亏分布和尾部风险指标，将深度对冲结果与 delta 对冲及 Whalley-Wilmott 风格的基准进行比较
- 区分逆强化学习与行为克隆，并解释奖励推断能够和不能从观察到的交易行为中恢复什么
- 诊断决定模型能否部署的仿真到现实风险，包括非平稳性、奖励投机、市场冲击、部分可观测性、延迟以及基准错配

<a id="sections"></a>

## 章节

<a id="211-the-sequential-decision-making-paradigm-in-finance"></a>

### 21.1 金融中的序列决策范式

本节说明强化学习为何只在金融中的某些场景里有用。核心在于区分预测与控制：监督学习预测可能发生什么；当行动会影响未来结果时，RL 决定下一步做什么。本节最有说服力的观点是，RL 的结构更适合执行、做市和对冲，而非广泛寻找 alpha，因为这些任务的目标更明确、反馈回路更紧密，奖励信号也更站得住脚。

<a id="212-financial-markets-as-markov-decision-processes"></a>

### 21.2 将金融市场表述为马尔可夫决策过程

本节用 RL 所需的语言——状态、行动、奖励、转移和折扣——来表述金融交易问题。MDP 设定并非技术上的形式步骤，而是一种将市场假设、约束和经济目标纳入模型的决策。本节对部分可观测性的讨论尤其重要，因为它解释了为何状态构造、循环模型和智能体的私有信息在金融应用中如此关键。

- `rl_environments`
- `rl_calibration`

<a id="213-core-algorithms-from-dqn-to-actor-critic"></a>

### 21.3 核心算法：从 DQN 到 Actor-Critic

本节为读者提供实用的算法路线图，而非完整的 RL 综述。离散动作问题可以使用 DQN 等基于价值的方法；大多数现实的金融控制任务则需要能够处理连续动作的 actor-critic 方法。本节还介绍了风险敏感型变体，并阐明稳定性、样本效率和动作空间灵活性之间的实际权衡。

- [`algorithms_comparison`](01_algorithms_comparison.ipynb) — 在同一交易环境中，以相同的交互预算训练 DQN、PPO 和 A2C，并用相同的回合为它们评分。要点是，单一平均奖励无法说明策略是在交易，还是已经退化为只持有一个仓位；所选动作的分布则能揭示这一点。收益过程使用根据 BTCUSDT 小时 bar 拟合的 GARCH(1,1) 模型。

<a id="214-application-i-optimal-trade-execution"></a>

### 21.4 应用一：最优交易执行

本节将交易执行作为机构应用中最清晰的 RL 用例。它围绕实施差额、时机风险和市场冲击来构建问题，并将 RL 定位为 TWAP 和 Almgren-Chriss 等固定执行计划的动态替代方案，适用于流动性和波动率随时间变化的情形。读者需要把握的重点不是 RL 必然胜出，而是任何改进主张都高度依赖仿真器的真实性、奖励设计和审慎的基准比较。

- [`optimal_execution_ppo`](02_optimal_execution_ppo.ipynb) — 训练 PPO 智能体安排清仓节奏，并在相同的模拟路径上将其与 TWAP 和 Almgren-Chriss 执行计划比较，同时报告配对差异及其标准误。说明仿真器参数中哪些由市场数据拟合、哪些是代理值，以及校准采用的截断范围。
- [`crypto_execution_rl`](04_crypto_execution_rl.ipynb) — 回放记录下来的永续合约小时 bar，而非模拟路径，因此智能体状态可以包含永续合约相对现货的溢价，以及距离下一次资金费结算的小时数。构造面板时，确保决策所用的每项特征都来自已经收盘的 bar，并按日期划分训练回合与报告结果的回合。

<a id="215-application-ii-market-making"></a>

### 21.5 应用二：做市

本节说明为何做市是一个适合 RL 的问题：报价决策必须持续平衡价差收益、库存风险和逆向选择。经典的 Avellaneda-Stoikov 基准为读者提供有理论依据的参照；RL 框架则展示了自适应报价如何响应更丰富的市场状态，而无需完全指定解析假设。将本节视为学习到的库存感知行为示例最为恰当，不应据此宣称学习策略已经胜过解析基准。

- [`market_making_ppo`](03_market_making_ppo.ipynb) — 训练 PPO 智能体选择报价偏移和价差宽度，并与三条固定规则比较。环境中的所有报价，包括智能体和规则的报价，都以保留价格为中心。因此，这项比较隔离出的是：对于已经内置库存响应的环境，学习得到的偏移和自适应价差宽度带来了什么。成交概率会随报价与中间价的距离增加而下降，这便形成价差与成交率之间的权衡。

<a id="216-application-iii-deep-hedging-for-derivatives"></a>

### 21.6 应用三：衍生品深度对冲

本节将对冲目标从精确复制转向考虑交易摩擦的风险控制。交易成本、离散调仓和模型设定错误会削弱经典 delta 对冲；当目标明确设为期末盈亏的风险度量时，深度对冲便值得研究。将结果与 Whalley-Wilmott、表格型 Q-learning 和 delta 对冲比较很有价值，因为它教会读者审慎解读学得的对冲结果，而非假设神经网络方法必然优于经典基准。

- [`deep_hedging_pfhedge`](05_deep_hedging_pfhedge.ipynb) — 在离散调仓和比例交易成本下对卖出的看涨期权进行对冲。此时精确复制不可能实现，问题转为选择接受哪一种盈亏分布。它在相同的 Heston 路径上比较五种对冲方法：Black-Scholes delta、Whalley-Wilmott、基于 `pfhedge` 的深度对冲器、从零实现的同类方法，以及表格型 Q-learning。

<a id="217-inverse-reinforcement-learning-learning-from-observed-behavior"></a>

### 21.7 逆强化学习：从观察到的行为中学习

本节将本章的范围从优化已知奖励扩展到根据观察到的行为推断目标。它清楚地区分了逆 RL 和行为克隆，并展示为何奖励推断有时比直接模仿更有意义地泛化。对读者而言，本节的主要价值在于概念层面：它展现了从模仿走向目标发现的路径，同时也说明，可识别性、示范质量和模型假设会严格限制实际能够推断出的内容。

- [`inverse_reinforcement_learning`](06_inverse_reinforcement_learning.ipynb) — 将推断方向反过来：给定交易者的行为记录，什么目标能让这些行动显得合理？它在一个目标已知的规则所产生的示范数据上，将行为克隆与两种奖励推断方法比较，因此可以检验推断出的奖励，而不必盲信结果。

<a id="218-the-simulation-to-reality-gap"></a>

### 21.8 仿真与现实之间的差距

这是统领全章的审慎提醒。本节指出，非平稳性、市场冲击的反身性、延迟、不可靠的成交假设和奖励投机，才是部署金融 RL 的真正障碍，而不只是算法选择。通过强调仿真器保真度、离线 RL、离策略评估、分阶段部署和治理，本节将本章从一组颇有前景的应用案例，转变为对 RL 在实践中要成立所需条件的可信说明。

<a id="summary"></a>

### 小结

本章指出，在经济目标明确且依据现实假设进行评估的序列控制问题中，强化学习最有说服力。本章将应用案例与对基准、仿真设计和部署风险的审慎质疑结合起来。

- [`backtest_with_impact`](07_backtest_with_impact.ipynb) — 在流动性范围各异的真实美国股票上，使用同一个动量策略和同一美元金额的订单，并应用四种强度的平方根冲击模型。它分别针对高流动性组和低流动性组，衡量冲击成本扣除了多少账面收益，以及冲击成本有多频繁地使盈利变成亏损。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 21_rl_execution_hedging/<notebook>.py

# 测试模式（通过 Papermill 减少数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "21_rl_execution_hedging"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [马尔可夫链与马尔可夫性](https://ml4trading.io/primer/markov-chains-and-the-markov-property/)

**进阶**

- [MDP 与 Bellman 方程](https://ml4trading.io/primer/mdps-and-bellman-equations/)
- [马尔可夫决策过程与部分可观测性](https://ml4trading.io/primer/markov-decision-processes-and-partial-observability/)
- [奖励塑形与期望效用理论](https://ml4trading.io/primer/reward-shaping-and-expected-utility-theory/)
- [时序差分学习与 Bellman 方程](https://ml4trading.io/primer/temporal-difference-learning-and-bellman-equations/)

**高级**

- [分布式强化学习与关注尾部的动作选择](https://ml4trading.io/primer/distributional-rl-and-tail-aware-action-selection/)
- [策略梯度定理与 Actor–Critic 架构](https://ml4trading.io/primer/policy-gradient-theorem-and-actor-critic-architectures/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aaron J. Snoswell et al.** (2020). [Revisiting Maximum Entropy Inverse Reinforcement Learning: New Perspectives and Algorithms](https://doi.org/10.1109/SSCI47803.2020.9308391).
- **Adrian Millea** (2021). [Deep Reinforcement Learning for Trading—A Critical Survey](https://doi.org/10.3390/data6110119). *Data*.
- **Ben Hambly et al.** (2023). [Recent advances in reinforcement learning in finance](https://doi.org/10.1111/mafi.12382). *Mathematical Finance*.
- **Brian D Ziebart et al.** Maximum Entropy Inverse Reinforcement Learning.
- **Cong Zheng et al.** (2023). [Option Dynamic Hedging Using Reinforcement Learning](http://arxiv.org/abs/2306.10743).
- **David Byrd et al.** (2020). [ABIDES: Towards High-Fidelity Multi-Agent Market Simulation](https://doi.org/10.1145/3384441.3395986). *ACM*.
- **Hado van Hasselt et al.** (2015). [Deep Reinforcement Learning with Double Q-learning](https://doi.org/10.48550/arXiv.1509.06461).
- **H. Buehler et al.** (2019). [Deep hedging](https://doi.org/10.1080/14697688.2019.1571683). *Quantitative Finance*.
- **Igor Halperin** (2019). [QLBS: Q-Learner in the Black-Scholes(-Merton) Worlds](https://doi.org/10.48550/arXiv.1712.04609).
- **Igor Halperin et al.** (2025). [Chapter 6: Reinforcement Learning and Inverse Reinforcement Learning: A Practitioner’s Guide for Investment Management](https://doi.org/10.56227/25.1.41).
- **John Schulman et al.** (2017). [Proximal Policy Optimization Algorithms](https://doi.org/10.48550/arXiv.1707.06347).
- **Jonathan Ho and Stefano Ermon** (2016). [Generative Adversarial Imitation Learning](https://doi.org/10.48550/arXiv.1606.03476).
- **Lili Chen et al.** (2021). [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://doi.org/10.48550/arXiv.2106.01345).
- **Marco Avellaneda and Sasha Stoikov** (2008). [High-frequency trading in a limit order book](https://doi.org/10.1080/14697680701381228). *Quantitative Finance*.
- **Matthew Dixon and Igor Halperin** (2020). [G-Learner and GIRL: Goal Based Wealth Management with Reinforcement Learning](https://doi.org/10.48550/arXiv.2002.10990).
- **Michael Kearns and Yuriy Nevmyvaka** Machine Learning for Market Microstructure and High Frequency Trading.
- **Petter N. Kolm and Gordon Ritter** (2019). [Modern Perspectives on Reinforcement Learning in Finance](https://doi.org/10.2139/ssrn.3449401).
- **Richard S Sutton et al.** (2000). [Policy Gradient Methods for Reinforcement Learning with Function Approximation](http://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation.pdf). *MIT Press*.
- **Richard S. Sutton et al.** (2018). Reinforcement Learning: An Introduction. *A Bradford Book*.
- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.
- **Saurabh Arora and Prashant Doshi** (2021). [A survey of inverse reinforcement learning: Challenges, methods and progress](https://doi.org/10.1016/j.artint.2021.103500). *Artificial Intelligence*.
- **Shuo Sun et al.** (2023). [Reinforcement Learning for Quantitative Trading](https://doi.org/10.1145/3582560). *ACM Transactions on Intelligent Systems and Technology*.
- **Steve Y. Yang et al.** (2015). [Gaussian process-based algorithmic trading strategy identification](https://doi.org/10.1080/14697688.2015.1011684). *Quantitative Finance*.
- **Tuomas Haarnoja et al.** (2018). [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://doi.org/10.48550/arXiv.1801.01290).
- **Vijay Konda and John Tsitsiklis** (1999). [Actor-Critic Algorithms](https://papers.nips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *MIT Press*.
- **Volodymyr Mnih et al.** (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*.
- **Yadh Hafsi and Edoardo Vittori** (2025). [Optimal Execution with Reinforcement Learning](https://doi.org/10.48550/arXiv.2411.06389).
- **Yang Li et al.** (2025). [FlowHFT: Imitation Learning via Flow Matching Policy for Optimal High-Frequency Trading under Diverse Market Conditions](https://doi.org/10.48550/arXiv.2505.05784).
- **Yuriy Nevmyvaka et al.** (2006). [Reinforcement learning for optimized trade execution](https://doi.org/10.1145/1143844.1143929). *Association for Computing Machinery*.
- **Ziyu Wang et al.** (2016). [Dueling Network Architectures for Deep Reinforcement Learning](https://doi.org/10.48550/arXiv.1511.06581).

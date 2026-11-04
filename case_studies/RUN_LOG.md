<a id="the-run-log"></a>

# 运行日志

案例研究中的每次模型训练、预测集、因果效应估计和回测，都会记录在各案例独立的**运行日志**中。
运行日志是一份完全确定的实验档案：每个条目都通过完整配置的哈希按内容寻址，
其指向的每份产物都能根据该配置复现；没有身份不明的结果，也没有只能重新运行整个流程才能恢复的信息。

运行日志位于 `case_studies/{case_study}/run_log/`，包含三部分：

1. 为每次运行建立目录的 SQLite 索引（`registry.db`）。
2. 保存各次运行产物的文件系统子目录（`training/`、`predictions/`、`backtest/`）。
3. 一套一致的身份标识方案，通过三层 SHA-256 哈希将索引行与产物关联，并将各索引行相互关联。

第 6 章说明了运行日志为何是规范交易研究的核心。没有实验档案，就无法审计滚动前推结果、
在相同条件下比较超参数搜索，也无法重建从模型规格到投资组合损益的全过程。
本章将这一思路落实到九个案例研究中。

<a id="whats-in-this-document"></a>

## 本文内容

- 从案例研究定义到单组超参数的配置流程，以及如何由此生成哈希。
- 身份标识包含什么、有意排除什么，以及这些选择对重新运行 Notebook 或修改配置有何影响。
- 三层实体模型（训练运行 → 预测集 → 回测运行）与独立的因果运行表。
- `run_log/` 下的文件系统布局。
- 读者直接查询的八张表的 SQL 数据结构。
- 如何从 Notebook 查询运行日志。
- 模型 Notebook 如何写入运行日志，以及如何在副本中运行自己的配置。
- 如何将预计算的运行日志作为发布产物分发，使读者无需重新训练即可运行下游分析。

<a id="configuration-flow"></a>

## 配置流程

配置从最宽的范围（一个案例研究）逐步收敛到最窄的范围（使用特定超参数训练的一个模型）：

```
config/setup.yaml                       案例研究：标的池、频率、成本、
                                        标签、评估
    │
    ▼
config/training/{label}.yaml            训练清单：为这个标签训练
                                        哪些模型配置
    │
    ▼
case_studies/config/{model_type}/...    预设 YAML：每个命名配置
                                        对应的超参数
    │
    ▼
request.resolve()                       解析器：将预设绑定到磁盘上的标签与
                                        特征文件、各折日期，以及
                                        本次拟合必须预测的数据行
    │
    ▼
SHA-256(canonical_json(identity))[:12]  内容寻址哈希 → 注册表行
```

<a id="layer-1-case-study-setup-configsetupyaml"></a>

### 第 1 层：案例研究设置（`config/setup.yaml`）

每个案例研究只有一份 `setup.yaml`，用于定义交易问题。它是标的池、决策频率、执行默认值、
成本模型、主要与次要标签、滚动前推参数、第 16–19 章遍历网格，以及适用时的因果估计目标的权威来源。
设计意图是让 Notebook 在运行时读取它，而不各自保存这些值的副本；代码并未强制保证这一点。
已知例外包括：若干训练阶段保留的硬编码常量会覆盖刚加载的预设；共享 GBM 运行器在 CPU 上会替换种子；
在 `sp500_options` 中，`12_backtest.py` 和 `13_portfolio_management.py` 阶段会先使用硬编码的
`LIQUID_QUANTILE = 0.20` 预筛选，再应用配置中的遍历值。完整列表及各情况下的最终生效值见
[`docs/running-notebooks.md`](../docs/running-notebooks.md)。

```yaml
# case_studies/etfs/config/setup.yaml（节选）
strategy_id: etfs
universe:
  assets: [ACWI, AGG, GLD, QQQ, SPY, ...]
  n_assets: 100
decision:
  cadence: monthly_month_end
  snapshot: close
  execution_delay: next_bar_open
execution:
  initial_cash: 100_000
  share_type: integer
  allocator_lookback: 63
costs:
  class: material
  model: per_share_plus_spread
  per_share: 0.0035
  default_half_spread_usd: 0.02
  spread_convention: half_spread
labels:
  primary: fwd_ret_21d
  variants: [fwd_ret_5d]
  rebalance_step:            # 每个标签一项，必须提供，绝不推断
    fwd_ret_21d: 1
    fwd_ret_5d: 1
backtest:
  sweep:
    top_k_grid: {fwd_ret_21d: [10, 20], fwd_ret_5d: [10, 20]}
    cost_grid_bps: [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
    allocators: [{name: score_weighted, method: score_weighted}, ...]
evaluation:
  n_splits: 8
  train_size: 10Y
  val_size: 1Y
causal:
  treatment: skip_recent_6_1
  confounders: [vol_21d, vol_126d, regime, yield_curve_slope]
```

`costs` 区块因市场而异：ETF 与 NASDAQ 分钟 K 线声明按股收费加价差的模型，
期货声明每份合约佣金和以最小价格变动单位计的价差，加密资产声明 maker/taker 费率表，
股票面板声明单边成本的基点范围。应阅读各案例自己的文件，不要假设其结构相同。

<a id="layer-2-training-menus-configtraininglabelyaml"></a>

### 第 2 层：训练清单（`config/training/{label}.yaml`）

每个标签都有一份 YAML 文件，按模型族列出要训练的命名配置。
从这里向遍历任务中添加或移除模型：

```yaml
# case_studies/etfs/config/training/fwd_ret_21d.yaml
linear:
  - ols
  - ridge_a0.001
  - ridge_a0.01
  # ...
gbm:
  - default_mse
  - default_mae
  - leaves_7_mse
  # ...
deep_learning:
  - nlinear
  - lstm_h64
tabular_dl:
  - tabm_s
  - tabm_m
  - tabm_l
latent_factors:
  - pca
  - ipca
  - cae
  - sdf
  - sae
causal_dml:
  - dml
```

每个条目都是一个**配置名称**，解析后对应共享预设目录中的一份预设 YAML。

<a id="layer-3-preset-yamls-case_studiesconfigmodel_type"></a>

### 第 3 层：预设 YAML（`case_studies/config/{model_type}/`）

预设 YAML 保存一个命名配置的超参数，位于按模型类型组织的共享目录中。
因此，只要案例研究的训练清单列出了 `ridge_a0.1`，就能复用同一份预设：

```
case_studies/config/
├── ols/ols.yaml
├── ridge/ridge_a0.001.yaml      # 12 个 ridge alpha 值
├── ridge/ridge_a0.01.yaml
├── lasso/lasso_a0.01.yaml
├── elastic_net/enet_a0.01.yaml
├── logistic/logistic_l2_C1.0.yaml
├── lgb/default_huber.yaml       # 15 个 LightGBM 配置
├── lgb/leaves_15_huber.yaml
├── lstm/lstm_h64.yaml
├── tcn/tcn.yaml
├── tsmixer/tsmixer.yaml
├── nlinear/nlinear.yaml
├── tabm/tabm_s.yaml             # TabM 小型、中型、大型
├── pca/pca.yaml
├── ipca/ipca.yaml
├── cae/cae.yaml
├── sae/sae.yaml
├── sdf/sdf.yaml
└── dml/dml.yaml
```

预设只包含超参数。`family` 和 `library` 等元数据在加载时根据目录名推导。

```yaml
# case_studies/config/lgb/leaves_15_huber.yaml
checkpoint_interval: 50
max_iterations: 500
params:
  bagging_fraction: 0.8
  bagging_freq: 1
  feature_fraction: 0.7
  lambda_l1: 0.5
  lambda_l2: 5.0
  learning_rate: 0.05
  min_child_samples: 50
  num_leaves: 15
  objective: huber
  seed: 42
```

<a id="resolving-the-three-layers"></a>

### 解析这三层配置

这三层配置描述了一项计算，但尚未将它完全确定下来。`ridge_a1.0` 指定了估计器和惩罚项，
却没有说明当前有哪些特征列、滚动前推各折的边界在哪里，或哪些标的—日期组合同时具有特征行和标签。
对请求进行**解析**，就是查明这些信息：

```python
from case_studies.research import load_model_configs, model_requests, open_study

study = open_study("etfs")
configs = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
requests = model_requests(study, configs)
resolved = tuple(request.resolve() for request in requests)
```

`load_model_configs` 遍历训练清单，加载各份预设，并以 Polars 数据框返回声明的模型集合。
`model_requests` 将每行转换为一个请求。`resolve()` 读取标签和特征文件，根据案例的滚动前推参数
计算各折边界，确定本次拟合需要预测的数据行，并替换所有相对于数据定义的超参数：
例如，以各折某个量的一定比例表示的惩罚项，会变为每折实际使用的数值。
结果是一份**已解析规格**，完整、自洽地描述一次计算，不再需要查找其他信息。

解析只读取输入，耗时数秒，不进行拟合，也不写入任何内容。
因此，Notebook 可以先解析整个模型集合，在运行之前向读者展示每个成员将执行的计算。

<a id="identity"></a>

## 身份标识

已解析规格的规范 JSON 所对应的哈希，就是本次运行的身份标识。
`canonical_json` 对键排序并移除空白，因此，只要两份规格描述同一项计算，
无论它们如何构造，都会得到相同哈希。

<a id="what-the-identity-is-computed-from"></a>

### 身份标识的计算输入

包括所有可能改变数值结果的内容：

| 身份标识包含的内容 | 纳入原因 |
|---|---|
| 标签名称与标签文件的内容摘要 | 为相同标的重新定义标签，会改变模型拟合的对象 |
| 特征文件摘要与精确的特征列列表 | 新增、删除或重建特征会改变设计矩阵 |
| 任务类型，以及分类任务中的类别值 | 相同特征与标签既可用于回归，也可用于分类 |
| 每折训练与验证的起止日期 | 使用不同窗口的两次运行属于不同实验 |
| 每折的估计器类及其构造参数 | 依赖数据的惩罚项在每折会解析为不同数值，每个数值都会记录 |
| 预处理：缺失值填补器、缩放器及其设置 | 中位数填补与均值填补会产生不同拟合结果 |
| 检查点安排 | 每 50 棵树登记一次预测的 GBM，与只登记最终预测的 GBM，会产生不同的结果集合 |
| 该运行必须预测的精确 (symbol, timestamp, fold) 行的摘要，以及行数和折数 | 这是样本资格清单，使覆盖范围成为身份标识的一部分，而非事后补充 |
| 随机种子 | 两个种子对应两个实验 |
| 模型族运行器的计算实现：线性模型与 GBM 使用声明的版本，其他四类使用源文件内容摘要；以及所调用数值库的版本 | 拟合代码和库版本会改变结果 |
| 本次运行是正式运行还是预览，以及预览所采用的每一项规模缩减 | 只使用五分之一标的的运行，与完整运行的结果并不相同 |

<a id="what-it-deliberately-leaves-out"></a>

### 有意排除的内容

发起运行的 Notebook、当时仓库的 Git 提交、记录写入时间，以及拟合耗时。
这些信息作为溯源信息与记录一同保存，可在注册表中查看，但不参与哈希。
如果两次运行仅在这些信息上不同，它们就属于同一个结果，运行日志应如实体现这一点，
而不是每次从新提交重新运行 Notebook 时都累积一份副本。

<a id="what-follows-from-it"></a>

### 由此产生的行为

**重新运行 Notebook 的成本很低。** 每个身份标识都根据输入重新推导；注册表已经保存了对应记录，
运行器便返回存储的结果，无需再次拟合。中断的遍历任务从停止处恢复，中断的代价只涉及当时正在处理的配置。
在下一层也一样：如果一次拟合在完成第 0 至第 4 折后失败，恢复时会复用这五折，只拟合剩余各折。

**修改配置会新增结果，不会替换结果。** 修改预设、增加特征或移动折边界后，
受影响的运行会解析为新身份标识，并登记为新记录。原有记录保持原样，仍然完整且可查询，
因此实验结果会与已发布结果并存，不会覆盖它们。

**每个模型族都声明进入其身份标识的实现版本。** 参与标识的内容包括
`LINEAR_RUNNER_VERSION`、`GBM_RUNNER_VERSION`、共享折准备过程的 `FOLD_PREPARATION_VERSION`，
以及各折类型转换的 `PREPROCESSING_ID` / `GBM_PREPROCESSING_ID`。
因此，修改注释、日志行，或移动代码但不改变计算的重构，都不会使已登记结果失效；
只有递增相关版本，才会重新拟合该模型族。版本递增决定是否重新计算；
只要改动会影响数值，就必须递增，否则继续沿用的缓存就不再真实。
`tests/test_linear_identity.py`、`tests/test_gbm_identity.py` 和 `tests/test_folds.py`
保证声明与实际相符：每项测试固定其版本所描述的计算量，如果数值变化而版本未递增，测试就会失败。

表格深度学习、序列模型、潜在因子和因果推断使用以下按范围划分的声明：

| 模型族 | 实现身份标识 |
|---|---|
| 表格深度学习 | `case_studies/utils/tabular_dl.py` 中的运行器版本和持久化状态版本 |
| 序列模型 | `case_studies/utils/deep_learning.py` 中的运行器、准备过程、状态、后端和架构版本 |
| 潜在因子 | `case_studies/utils/latent_factors/adapter.py` 中的共享适配器版本及各模型版本 |
| 因果推断 | `case_studies/utils/causal.py` 中的运行器版本 |

只递增计算发生变化的那项声明。例如，仅涉及 TCN 的改动只递增 TCN 架构版本，不会使 LSTM 结果失效。
`tests/test_model_source_identity_versions.py` 固定声明的范围，并验证修改声明会改变训练身份标识；
模型适配器测试则覆盖其影响结果的行为。

训练运行下游的两个身份标识都基于训练身份构建，不从头计算；下一节给出其确切组成。

<a id="the-three-level-entity-model"></a>

## 三层实体模型

每次监督模型运行都经过三个层级，每层以 12 字符的 SHA-256 哈希标识：

```
training_run ─────► prediction_set ─────► backtest_run
   spec                predictions          daily_returns
```

| 层级              | 身份标识输入                                      | 关键产物                           |
|-------------------|---------------------------------------------------|------------------------------------|
| `training_run`    | `canonical_json(spec)`                            | `training/{hash}/spec.json`        |
| `prediction_set`  | `training_hash + checkpoint + split`              | `predictions/{hash}/predictions.parquet` |
| `backtest_run`    | `prediction_hash + canonical_json(strategy_spec)` | `backtest/{hash}/...`              |

训练到预测是**一对多**关系。一次训练运行可以产生多个预测集，每个 `(checkpoint, split)` 组合对应一个：

- **不同数据划分**：同一训练模型在滚动前推验证集和末尾留出集上计算预测。
- **不同检查点**：GBM 和深度学习模型在多个中间状态登记预测（每 50 棵树、每 5 个 epoch），使一次拟合产生一条学习曲线。
- **不同重算轮次**：重新评估同一模型的预测（例如新增指标）无需重新训练。

预测到回测也是一对多关系。一组滚动前推预测可供多个策略变体使用，
包括不同的 top-K 选择、配置方法、成本设置或风险叠加层，每个变体产生自己的回测运行。

<a id="hash-computation-in-detail"></a>

### 哈希计算细节

```python
training_hash   = SHA256(canonical_json(training_identity))[:12]
prediction_hash = SHA256(canonical_json({
    "training_hash": ..., "split": ..., "checkpoint_kind": ...,
    "checkpoint_value": ..., "identity_version": ...,
}))[:12]
backtest_hash   = SHA256(canonical_json({
    "prediction_hash": ..., "strategy": strategy_spec, "identity_version": ...,
}))[:12]
```

`identity_version` 是每个哈希的一部分，因此身份标识计算输入的变化也有版本记录：
按旧方案登记的结果仍可读取，并能与按当前方案登记的结果区分，不会发生无提示的冲突。

哈希空间为 12 个十六进制字符（48 位，约 2.8 × 10¹⁴ 个值），远大于任何单个案例研究实际使用的集合。
在这一规模下，哈希冲突不是实际需要担心的问题。

<a id="the-causal-side-table"></a>

## 独立的因果运行表

因果 DML 估计不适用上述监督学习流程。每个 `(case_study, label, treatment, confounders)` 配置
只产生一个处理效应估计，没有逐资产预测集，也没有下游回测。
这些结果保存在独立的 `causal_runs` 表中，以根据相同内容寻址方案推导的 `causal_hash` 为键。

一次因果运行记录估计的处理效应、HAC 标准误和 p 值、朴素的未控制混杂因素的对照效应、
由此推得的混杂偏差百分比，以及反驳检验的 p 值。第 15 章直接读取该表。

<a id="filesystem-layout"></a>

## 文件系统布局

```
case_studies/{case_study}/
├── config/
│   ├── setup.yaml                        案例研究定义
│   ├── training/{label}.yaml             每个标签的训练清单
│   └── cv/cv_config.json                 滚动前推参数
└── run_log/
    ├── registry.db                       SQLite 索引
    ├── training/{training_hash}/
    │   ├── spec.json                     规范训练规格（身份标识）
    │   └── coefficients.parquet | model.pt | ...   各模型族专属的权重
    ├── predictions/{prediction_hash}/
    │   └── predictions.parquet           timestamp, symbol, fold, y_true, y_score
    └── backtest/{backtest_hash}/
        ├── spec.json                     规范策略规格
        ├── daily_returns.parquet         策略每日净收益（唯一权威来源）
        ├── equity.parquet                累计净值
        ├── weights.parquet               每次再平衡时各资产的权重
        ├── trades.parquet                交易列表
        ├── fills.parquet                 已执行成交及成本归因
        └── portfolio_state.parquet       持仓、现金、保证金快照
```

`registry.db` 是目录索引。`training/`、`predictions/` 和 `backtest/` 子目录
保存每次运行产生的大型产物。目录索引很小，每个案例只有几 MB；
产物则较大，涉及高基数日内数据或面板数据的案例可达到 GB 级。

读者最需要了解的数据形式：

- `predictions.parquet` 采用长表形式，每个 `(timestamp, symbol,
  fold)` 一行，包含 `y_true`（已实现的连续标签）和 `y_score`（模型预测）列。
  第 16 章的 `Engine` 直接读取这一格式来驱动回测。
- `daily_returns.parquet` 是规范的策略损益：每个交易日一行，记录扣除成本后的净收益。
  它是第 16-20 章所有 Sharpe 比率、回撤和净值曲线的唯一权威来源。

<a id="database-schema"></a>

## 数据库结构

下面八张表供读者查询：运行、这些运行产生的预测，以及根据预测计算的指标。
`registry.db` 还包含十四张由接口代 Notebook 维护的表，记录正式模型集合、
让中断拟合得以恢复的逐次尝试执行账本、第 16 至 19 章写入的候选集与决策产物，
以及只允许对留出集评分一次的锁。九个案例研究使用相同的数据结构，
下文会指出一个有意保留的例外。

### `training_runs`

每次监督学习训练运行对应一行。

| 列名            | 类型 | 说明                                                          |
|-----------------|------|---------------------------------------------------------------|
| `training_hash` | TEXT | 规格的 12 字符 SHA-256 哈希（主键）                            |
| `family`        | TEXT | `linear`, `gbm`, `tabular_dl`, `deep_learning`, `latent_factors` |
| `label`         | TEXT | 目标变量，例如 `fwd_ret_21d`                                |
| `config_name`   | TEXT | 预设名称，例如 `leaves_15_huber`                            |
| `spec_json`     | TEXT | 规范 JSON 格式的完整规格                                      |
| `created_at`    | TEXT | 登记时的 ISO 8601 UTC 时间戳                                  |
| `git_commit`    | TEXT | 生成结果的代码所对应的短提交哈希                               |
| `entry_point`   | TEXT | 产生本次运行的 Notebook                                      |
| `started_at`    | TEXT | 训练开始时的 ISO 8601 UTC 时间戳                              |
| `elapsed_s`     | REAL | 训练实际耗时，单位为秒                                        |

### `prediction_sets`

训练运行产生的每个预测集对应一行。

| 列名               | 类型    | 说明                                                       |
|--------------------|---------|------------------------------------------------------------|
| `prediction_hash`  | TEXT    | 12 字符 SHA-256 哈希（主键）                               |
| `training_hash`    | TEXT    | 指向 `training_runs` 的外键                               |
| `checkpoint_value` | INTEGER | 树的数量、epoch 数，或 `final` 对应的 NULL                |
| `checkpoint_kind`  | TEXT    | `tree_limit`、`epoch` 或 `final`                        |
| `split`            | TEXT    | `validation` 或 `holdout`                               |
| `created_at`       | TEXT    | ISO 8601 UTC 时间戳                                       |

### `prediction_metrics`

跨滚动前推各折汇总的主要指标，每个预测集对应一行。

| 列名                 | 类型 | 说明                                                       |
|----------------------|------|------------------------------------------------------------|
| `prediction_hash`    | TEXT | 主键，同时是指向 `prediction_sets` 的外键                |
| `computed_at`        | TEXT | ISO 8601 UTC 时间戳                                       |
| `ic_mean`            | REAL | 在 IC 有定义的各折上计算的横截面 Spearman IC 均值           |
| `ic_std`             | REAL | 折级 IC 的标准差；若 IC 有定义的折少于两折，则为 0.0        |
| `ic_t`               | REAL | 用于诊断的折级 t 值：`ic_mean / (ic_std / √n_folds_ic)`。**无定义时为 NULL**：IC 有定义的折少于两折，或各折之间没有离散程度。统计推断应读取 `ic_t_hac`，它是日度 IC 序列的 HAC t 值，并附有 `ic_ci_lo` / `ic_ci_hi` |
| `n_folds`            | REAL | 预测集中包含的折数                                        |
| `n_folds_ic`         | REAL | 其中 IC 有定义的折数。低于 `n_folds` 表示只覆盖部分折：某些折的预测分数为常数，不参与任何 IC 统计 |
| `ic_n_days`          | REAL | 横截面 IC 有定义的验证**日期数**，即在日度层面衡量同一覆盖问题。若低于整个模型集合中的最大值，表示该行 `ic_mean` 是在更小且自行筛选出的日期集上取均值，不能与完整覆盖的结果比较。至少三个日期的 IC 有定义时，与日度 IC 不确定性列（`ic_se_hac`、`ic_ci_lo`、`ic_ci_hi`、`ic_t_hac`）一同写入 |
| `pct_positive`       | REAL | 在 IC 有定义的折中，IC > 0 的比例                          |
| `task_type`          | TEXT | `'regression'` 或 `'classification'`                    |
| `accuracy`           | REAL | 分类：指定阈值下的准确率；回归任务为 NULL                  |
| `balanced_accuracy`  | REAL | 分类：平衡准确率                                          |
| `auc_roc`            | REAL | 分类：ROC AUC                                             |
| `auc_pr`             | REAL | 分类：精确率—召回率曲线下面积                             |
| `log_loss`           | REAL | 分类：对数损失；分数不是概率时为 NULL                      |
| `brier_score`        | REAL | 分类：Brier 分数；分数不是概率时为 NULL                    |

IC 相对于连续收益计算：即使在分类预测集中，`predictions.parquet` 的 `y_true`
也始终是连续标签。因此，在相同目标期限上训练的回归与分类模型，其 IC 可以比较。
AUC、对数损失及各类准确率指标，则相对于模型训练时使用的二分类或三分类标签计算。

### `fold_metrics`

`prediction_metrics` 的逐折明细。

| 列名              | 类型 | 说明                                                       |
|-------------------|------|------------------------------------------------------------|
| `prediction_hash` | TEXT | 指向 `prediction_sets` 的外键                             |
| `fold_id`         | INTEGER | 折索引，从 0 开始                                      |
| `computed_at`     | TEXT | ISO 8601 UTC 时间戳                                       |
| `ic`              | REAL | 该折的横截面 Spearman IC                                  |
| `ic_std`          | REAL | 折内各再平衡日期之间的 IC 离散程度                         |
| `n_entities`      | REAL | 该折的不同实体（标的）数量                                |
| `rmse`, `mae`     | REAL | 回归指标                                                  |
| `accuracy`, `balanced_accuracy`, `auc_roc`, `auc_pr`, `log_loss`, `brier_score` | REAL | 分类指标 |
| `auc_class_-1`, `auc_class_0`, `auc_class_1` | REAL | 三分类方向标签的各类对其余类别 AUC |

主键：`(prediction_hash, fold_id)`。

### `causal_runs`

每个因果效应估计对应一行。

| 列名                   | 类型    | 说明                                                   |
|------------------------|---------|--------------------------------------------------------|
| `causal_hash`          | TEXT    | 12 字符 SHA-256 哈希（主键）                           |
| `label`                | TEXT    | 目标变量                                              |
| `treatment`            | TEXT    | 处理变量名称                                          |
| `confounders_json`     | TEXT    | 已排序的混杂因素 JSON 列表                             |
| `embargo`              | INTEGER | 训练与评估之间的隔离期数                              |
| `n_folds`, `n_obs`     | INTEGER | 交叉拟合折数、总观测数                                |
| `dml_effect`           | REAL    | 估计的处理效应（DML）                                 |
| `dml_se_hac`           | REAL    | DML 估计的 HAC 标准误                                 |
| `p_value_hac`          | REAL    | HAC p 值                                              |
| `naive_effect`         | REAL    | 不含控制变量的回归所得效应                            |
| `confounding_bias_pct` | REAL    | 推得的混杂偏差占朴素估计的百分比                      |
| `refutation_p`         | REAL    | 反驳检验的 p 值                                       |
| `spec_json`            | TEXT    | 规范 JSON 格式的因果规格                               |
| `notebook`             | TEXT    | 产生本次运行的 Notebook                               |
| `started_at`           | TEXT    | 估计开始时的 ISO 8601 UTC 时间戳                       |
| `elapsed_s`            | REAL    | 估计实际耗时，单位为秒                                |
| `git_commit`           | TEXT    | 短提交哈希                                            |
| `created_at`           | TEXT    | 登记时的 ISO 8601 UTC 时间戳                           |

### `backtest_runs`

每个 `(prediction_set, strategy_spec)` 组合对应一行。

| 列名              | 类型 | 说明                                                       |
|-------------------|------|------------------------------------------------------------|
| `backtest_hash`   | TEXT | 12 字符 SHA-256 哈希（主键）                               |
| `prediction_hash` | TEXT | 指向 `prediction_sets` 的外键                             |
| `spec_json`       | TEXT | 规范 JSON 格式的策略规格                                  |
| `stage`           | TEXT | `signal`、`allocation`、`cost_sensitivity` 或 `risk_overlay` |
| `created_at`      | TEXT | ISO 8601 UTC 时间戳                                       |
| `git_commit`      | TEXT | 短提交哈希                                                |
| `started_at`      | TEXT | 回测开始时的 ISO 8601 UTC 时间戳                           |
| `elapsed_s`       | REAL | 回测实际耗时，单位为秒                                    |

`stage` 列标记哪个章节产生了这次回测：

- `signal`：第 16 章，根据预测信号选择 top-K 并等权配置。
- `allocation`：第 17 章，叠加投资组合构建方法（均值—方差、层次风险平价、波动率倒数、强化学习）。
- `cost_sensitivity`：第 18 章，遍历成本参数网格进行回测，刻画成本前沿。
- `risk_overlay`：第 19 章，加入目标波动率、回撤控制或其他风险管理叠加层进行回测。

<a id="backtest_metrics-and-backtest_fold_metrics"></a>

### `backtest_metrics` 与 `backtest_fold_metrics`

标准回测绩效指标，按全样本汇总（`backtest_metrics`），并按滚动前推各折拆分
（`backtest_fold_metrics`）：

`sharpe`, `sortino`, `total_return`, `max_drawdown`, `cagr`, `volatility`,
`calmar`, `omega`, `stability`, `tail_ratio`, `win_rate`, `kurtosis`,
`skewness`, `var_95`, `cvar_95`, `n_periods`（逐折时为 `n_days`）,
`num_trades`, `total_commission`, `total_slippage`, `avg_turnover`.

`sp500_options` 案例的卖出跨式组合策略持有至到期，使用相互重叠、逐日盯市的持仓批次。
因此，它在 `backtest_metrics` 中增加七个期权批次核算专用列：
`mean_daily_return`、`cumulative_entry_cost`、`cumulative_exit_cost`、
`cumulative_hedge_cost`、`avg_cohorts_open`、`cohort_days_open`、`n_rebalance_dates`。

<a id="querying-the-run-log"></a>

## 查询运行日志

读取运行日志的标准方式是使用 `case_studies.utils.registry` 中的 Python API：

```python
from case_studies.utils.registry import (
    load_training_runs,
    load_prediction_sets,
    load_prediction_metrics,
    read_training_spec,
    read_predictions,
    read_backtest_returns,
)

# ETF 案例的全部 GBM 训练运行
runs = load_training_runs("etfs", family="gbm")

# 一个预测集的主要指标
metrics = load_prediction_metrics("etfs", prediction_hash="3fd4fec94687")

# 从磁盘读取完整规格
spec = read_training_spec("etfs", "3040ebdc3ea4")

# 直接读取预测 parquet
predictions = read_predictions("etfs", "3fd4fec94687")

# 读取一次回测的日度收益
returns = read_backtest_returns("etfs", backtest_hash="9c1f7d40bea2")
```

更高层的分析模块封装了常用查询：

```python
from case_studies.utils.analytics import (
    load_model_ic,
    load_classification_metrics,
    load_best_ic_per_family,
)

# 一个案例中所有线性、GBM、深度学习和潜在因子运行的验证 IC
ic_df = load_model_ic(case_studies=["etfs"], split="validation")

# 只读取分类任务的行
cls_df = load_classification_metrics(case_studies=["etfs"], split="validation")
```

<a id="how-a-model-notebook-writes-to-the-run-log"></a>

## 模型 Notebook 如何写入运行日志

无论属于哪个模型族，拟合已声明模型集合的 Notebook 都使用相同的五个调用：

```python
from case_studies.research import (
    load_model_configs, model_requests, open_study,
    resolved_model_plan, run_model_population,
)

study = open_study("etfs")                                    # 指定写入哪个副本
configs = load_model_configs(study, "linear", labels=["fwd_ret_21d"])
requests = model_requests(study, configs)
resolved = tuple(request.resolve() for request in requests)   # 绑定数据、各折和数据行
resolved_model_plan(resolved)                                 # 运行前检查
execution, population = run_model_population(
    study, resolved, population_name="etfs-linear-validation-v1"
)
```

`run_model_population` 依次拟合每个已解析请求。对于一个请求，它拟合每一折、拼接各折预测，
写入一条 `training_runs` 记录，并将拟合系数或权重保存到 `training/{hash}/`；
随后写入一条 `prediction_sets` 记录和 `predictions/{hash}/predictions.parquet`，
计算指标并写入 `prediction_metrics` 与 `fold_metrics`。
这些操作针对每个配置分别进行，不等到最后才统一写入，因此中断时能保留所有已完成的结果。

`execution.catalog_rows` 将这些注册表行作为 Polars 数据框返回，供 Notebook 展示。
`execution.diagnostics` 则逐配置说明结果来自新拟合还是注册表，以及复用了哪些折。

<a id="populations"></a>

### 模型集合

**模型集合（population）**是一份有名称且不可变的预测身份标识列表。
这些标识仅根据已解析规格即可计算，因此 `run_model_population` 会在首次拟合*之前*写下完整列表，
然后检查对应预测是否恰好全部存在且完整。

这一检查使下游比较有明确的对象。第 16 章回测的是一个模型集合，而非“注册表中碰巧存在的预测”，
因此不会在没有提示的情况下，将只完成一半的遍历与完整运行的遍历比较。
如果某个配置抛出异常，整个调用也会抛出异常：该集合名称下不会发布任何内容，
已完成的配置仍保留登记记录，重新运行时只拟合缺失部分。

一个模型集合名称始终对应同一组成员。在已存在的名称下运行另一组配置会抛出异常，
不会重新定义该名称的含义。

<a id="running-your-own-configurations"></a>

## 运行自己的配置

安装的运行日志是只读的。若要添加运行，应写入副本：工作区保存自己的 `registry.db`
和产物，读取相同的标签与特征，且不能修改已发布的副本。

```python
study = open_study("etfs", workspace="~/ml4t-experiments")
```

在此基础上，有四种改动方式，按改动程度由小到大排列：

1. **拟合已声明配置的子集。** 向 `load_model_configs` 传入
   `config_names=["ols", "ridge_a1.0"]`。如果某个名称未在该标签的训练清单中声明，就会抛出异常，
   不会无提示地拟合一个比请求更小的集合。
2. **添加配置。** 在 `case_studies/config/{model_type}/{name}.yaml` 中写入包含超参数的预设，
   并将 `{name}` 加入 `case_studies/{case_study}/config/training/{label}.yaml` 中对应模型族的列表。
   `family` 和 `library` 来自目录，因此 `config/lgb/` 中的文件按结构就属于 LightGBM 配置。
3. **修改已有配置。** 编辑其预设。已解析规格随之改变，结果会登记在新哈希下，与旧结果并存。
4. **拟合其他标签。** 每个标签都有自己的训练清单；没有清单文件的标签，在任何模型族下都没有已声明的集合。

为自己的运行指定独立的 `population_name`。所有下游步骤都读取注册表，而非 Notebook，
因此这样生成的预测可以在你的工作区内，参与和已发布预测相同的筛选与回测。

若要低成本试跑，打开研究时设置 `execution_tier="preview"`，并声明规模缩减方式：
`preview_reductions={"max_symbols": 20,
"train_sample_frac": 0.25}`。预览结果写入工作区中的 `.preview/`，且不能加入正式模型集合，
因此缩减运行不会被误认为完整运行。

实现相同操作的命令行方法，包括如何生成模型阶段需要的 `features/` 与 `labels/`，见
[在不改变发布基线的前提下开展实验](../docs/running-notebooks.md#experimenting-without-changing-the-release-baseline)。

<a id="scale"></a>

## 规模

九个案例研究的运行日志目前合计记录约：

- 880 次训练运行
- 1,070 个预测集
- 22 个因果效应估计
- 15,140 次回测运行，涵盖四个阶段
- 7,400 行折级预测指标
- 110,900 行折级回测指标

每个案例的 `registry.db` 只有几 MB；对于高基数案例（日内 NASDAQ-100、日频美国股票面板），
`training/`、`predictions/` 和 `backtest/` 下的磁盘产物达到 GB 级，
较小案例则为数百 MB。

<a id="distribution-as-release-artifacts"></a>

## 作为发布产物分发

多数读者不会从头重新训练每个模型。每个发布包都包含该案例已经验收的注册表，
以及全部已登记的训练、预测和回测产物。这样，第 11-20 章便能使用相同的已保存输入，
避免混用不同版本的注册表。

安装仓库后，运行：

```bash
uv run python scripts/download_artifacts.py
```

下载器在安装 `case_studies/{case_study}/run_log/` 之前，会校验压缩包及其中每份产物的校验和、
SQLite 完整性和外键。运行日志以只读基线形式安装；添加运行前，应先创建可写实验：

```bash
uv run python scripts/create_experiment.py \
  --cs etfs \
  --output /tmp/ml4t-etf-experiment
```

下载单个案例的产物：

```bash
uv run python scripts/download_artifacts.py --cs etfs
```

完整安装和实验步骤见 [`docs/running-notebooks.md`](../docs/running-notebooks.md)。

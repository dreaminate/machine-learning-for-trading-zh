<a id="chapter-5-strategy-definition---codebase-analysis"></a>

# 第 5 章：策略定义 - 代码库分析

**生成日期**：2026-01-25
**分析类型**：深度架构与模式审查

---

<a id="executive-summary"></a>

## 执行摘要

第 5 章展示了一个**成熟且架构完善**的教学型代码库，用于演示策略预先设定。代码质量很高，模式一致，文档充分，职责划分清楚。整体采用**假设驱动的探索研究**模式，而不是生产交易系统模式。

**总体质量**：★★★★☆（4/5）。已达到出版要求，仍有少量改进空间。

---

<a id="architecture-overview"></a>

## 架构总览

```
06_strategy_definition/
├── chapter/                    # 图书正文（按小节组织）
│   ├── draft.md               # 根据各小节自动生成
│   ├── summary.md             # 本章范围说明
│   ├── bibliography.md        # 学术参考文献
│   └── sections/              # 10 个小节文件（内容基准）
│
├── code/                      # 5 个 Jupytext notebook（约 4,500 行代码）
│   ├── 01_etf_momentum.py     # ETF 相关性、市场状态与轮动（858 行）
│   ├── 02_crypto_premium.py   # 资金费率均值回归（792 行）
│   ├── 03_algoseek_intraday.py # 市场微观结构探索（817 行）
│   ├── 04_aqr_factor_performance.py # 百年因子证据（1,395 行）
│   └── 05_strategy_term_sheet_template.py # Python dataclass（694 行）
│
├── term_sheets/               # 8 份完整的策略说明书
├── catalog/                   # 5 份 notebook 元数据 JSON 文件
├── figures/                   # 图书插图（生成图与 notebook 图表）
└── reviews/                   # 代码审查记录
```

<a id="pattern-hypothesis-driven-exploration"></a>

### 模式：假设驱动的探索研究

代码库遵循清晰的教学模式：

```
1. 数据契约（记录假设）
      ↓
2. 配置 Dataclass（冻结、版本化）
      ↓
3. 探索性分析（相关性、分布、市场状态）
      ↓
4. 事件研究（含冷却期和前瞻收益）
      ↓
5. 关键先验汇总（用于策略说明书）
```

---

<a id="code-quality-assessment"></a>

## 代码质量评估

<a id="strengths"></a>

### 优势

| 方面 | 评分 | 依据 |
|--------|-------|----------|
| **文档** | ★★★★★ | 每个 notebook 都说明目的、数据契约、假设与局限 |
| **类型安全** | ★★★★☆ | 关键函数使用冻结 dataclass 和类型提示 |
| **Polars 使用** | ★★★★★ | 正确使用 Lazy API 和 `.over()` 窗口；只在接口边界使用 pandas |
| **时间处理** | ★★★★★ | 使用基于时间的 join 而非 shift；处理时区并设置容差参数 |
| **时点正确性** | ★★★★☆ | 使用滚动 z-score、宏观数据滞后，并明确提示前视偏差 |

<a id="patterns-observed"></a>

### 观察到的模式

<a id="1-configuration-dataclasses-excellent"></a>

#### 1. 配置 Dataclass（优秀）

```python
@dataclass(frozen=True)
class EtfExplorationConfig:
    """ETF 动量探索配置（第 2 章）。"""
    start_date_str: str = "2007-01-01"
    trading_days_per_year: int = 252
    momentum_formation_days: int = 126  # 6 个月
    skip_month_days: int = 21  # 跳过最近 1 个月
    # 其余参数略
```

**作用**：配置不可变且有文档说明，是 notebook 参数的单一事实来源。

<a id="2-time-based-forward-returns-production-quality"></a>

#### 2. 基于时间的前瞻收益

```python
def _compute_forward_returns_hourly(
    df: pl.DataFrame,
    *,
    price_col: str,
    horizons_hours: tuple[int, ...],
    group_col: str,
    ts_col: str,
    tolerance_hours: int = 2,
) -> pl.DataFrame:
```

**模式**：使用带容差的 `join_asof`，而不是 `.shift()`，以正确处理时间缺口。

<a id="3-event-study-with-proper-cooldown"></a>

#### 3. 带正确冷却期的事件研究

```python
def event_study_with_cooldown(
    df: pl.DataFrame,
    regime_col: str = "regime",
    cooldown_hours: int = 24,
) -> pl.DataFrame:
```

**模式**：采用有状态抽稀，与上一个保留事件比较，而不是与上一个原始事件比较。

<a id="4-strategy-term-sheet-as-python-dataclass"></a>

#### 4. 使用 Python Dataclass 定义策略说明书

```python
@dataclass
class StrategyTermSheet:
    name: str
    version: str
    status: Literal["Draft", "Review", "Approved"]
    classification: Literal["Price-Based", "Fundamental", "Structural", "ML-Enhanced"]
    hypothesis: FalsifiableHypothesis
    blueprint: ImplementationBlueprint
    feasibility: FeasibilityGate
    validation: ValidationPlan
```

**作用**：统一文档结构，支持导出 JSON/YAML，也便于版本控制。

---

<a id="component-inventory"></a>

## 组件清单

<a id="notebooks-5"></a>

### Notebook（5 个）

| Notebook | 用途 | 数据来源 | 行数 | 质量 |
|----------|---------|--------------|-------|---------|
| `01_etf_momentum` | 相关性、市场状态与轮动 | ETF 标的池、FRED | 858 | ★★★★★ |
| `02_crypto_premium` | 资金费率均值回归 | Binance Premium/OHLCV | 792 | ★★★★★ |
| `03_algoseek_intraday` | 市场微观结构探索 | AlgoSeek NASDAQ100 | 817 | ★★★★☆ |
| `04_aqr_factor_performance` | 百年因子证据 | AQR、Fama-French | 1,395 | ★★★★★ |
| `05_strategy_term_sheet_template` | 交互式策略说明书 | 无 | 694 | ★★★★★ |

<a id="term-sheets-8"></a>

### 策略说明书（8 份）

| 策略说明书 | 分类 | 状态 |
|------------|----------------|--------|
| `etf_momentum__rotational_momentum.md` | 价格型 | 完成 |
| `crypto_premium__premium_funding_reversal.md` | 结构型 | 完成 |
| `nasdaq100_reversal__intraday_orderflow_reversal.md` | 结构型 | 完成 |
| `us_factors__cross_sectional_factor_momentum.md` | 价格型 | 完成 |
| `futures_carry__term_structure_momentum.md` | 结构型 | 完成 |
| `fx_momentum__cross_sectional_momentum.md` | 价格型 | 完成 |
| `algoseek_sp500__options_volatility_alpha.md` | 结构型 | 完成 |
| `etf_momentum.md` | 价格型 | 旧版（改用 `etf_momentum__rotational_momentum.md`） |

<a id="chapter-sections-10"></a>

### 章节小节（10 个）

```
00_preamble.md
01_the_strategy_specification_problem.md
02_a_map_of_strategies_and_edges.md
03_the_strategy_term_sheet.md
04_filling_the_term_sheet.md
05_minimum_specification_feasibility.md
06_validation_plan_and_failure_conditions.md
07_where_ideas_come_from.md
08_evidence_discipline_and_the_factor_zoo.md
09_key_takeaways.md
```

---

<a id="data-flow-architecture"></a>

## 数据流架构

```
                    ┌─────────────────┐
                    │     数据层      │
                    │ (utils, DATA_DIR)│
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│   ETF 标的池   │  │  加密货币溢价  │  │   AlgoSeek    │
│   + FRED      │  │   + OHLCV     │  │   分钟 Bar    │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────────────────────────────────────────┐
│                  探索研究 Notebooks                │
│        （相关性、市场状态、事件研究、统计）          │
└───────────────────────┬───────────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│                    策略说明书                       │
│           （假设、蓝图、可行性、验证方案）            │
└───────────────────────────────────────────────────┘
                        │
                        ▼
                      后续章节
              （第 7 章特征、第 17 章回测）
```

---

<a id="statistical-methods-used"></a>

## 使用的统计方法

<a id="factor-analysis-04_aqr_factor_performancepy"></a>

### 因子分析（`04_aqr_factor_performance.py`）

| 方法 | 实现 | 质量 |
|--------|----------------|---------|
| Newey-West HAC t 统计量 | `calculate_mean_return_tstat()` | ★★★★★ |
| Lo（2002）Sharpe 标准误 | `calculate_sharpe_stats()` | ★★★★★ |
| 最大回撤 | `calculate_max_drawdown()` | ★★★★☆ |
| 滚动相关系数 | Polars 原生 `pl.rolling_corr()` | ★★★★★ |

这里要区分 Harvey 等（2016）的平均收益 t 统计量（用于因子发现），以及 Lo（2002）的 Sharpe ratio 显著性检验（用于绩效评估）。

<a id="momentum-analysis-01_etf_momentumpy"></a>

### 动量分析（`01_etf_momentum.py`）

| 方法 | 实现 | 质量 |
|--------|----------------|---------|
| 横截面五分位排序 | `.rank("ordinal").over("timestamp")` | ★★★★★ |
| 6-1 动量（跳过最近 1 个月） | 使用 `.shift()` 向量化实现 | ★★★★★ |
| 收益率曲线市场状态筛选 | FRED 数据，滞后 2 个工作日 | ★★★★★ |
| 轮动模拟 | 按月循环（用于教学） | ★★★★☆ |

<a id="event-studies-02_crypto_premiumpy-03_algoseek_intradaypy"></a>

### 事件研究（`02_crypto_premium.py`、`03_algoseek_intraday.py`）

| 方法 | 实现 | 质量 |
|--------|----------------|---------|
| 滚动 z-score | 符合时点要求（168 小时窗口） | ★★★★★ |
| 事件冷却期 | 分组执行有状态抽稀 | ★★★★★ |
| 前瞻收益 | 带容差的时间 join | ★★★★★ |
| 缩尾处理 | 全局分位数（仅用于探索） | ★★★★☆ |

---

<a id="improvement-recommendations"></a>

## 改进建议

<a id="priority-1-minor-code-improvements"></a>

### 优先级 1：小型代码改进

1. **为 notebook 添加 `__all__` 导出列表**，以支持潜在模块复用：
   ```python
   __all__ = ["EtfExplorationConfig", "calculate_momentum_score"]
   ```

2. **把通用工具抽到共享模块**：
   - `_compute_forward_returns_*` 函数出现在多个 notebook 中
   - `_event_cooldown_filter` 存在重复
   - 可以放入 `utils/exploration.py`

3. **为旧版策略说明书 `etf_momentum.md` 添加 catalog 条目，或将其移除**：
   - 当前 `etf_momentum.md` 与 `etf_momentum__rotational_momentum.md` 并存
   - 容易混淆哪一份是规范版本

<a id="priority-2-documentation-enhancements"></a>

### 优先级 2：文档增强

1. **在 README.md 中添加 notebook 执行顺序**：
   ```markdown
   ## 执行顺序
   1. 01_etf_momentum.py（ETF 数据探索）
   2. 02_crypto_premium.py（加密货币案例研究）
   ...
   ```

2. **记录策略说明书命名约定**：
   - 格式：`{dataset}__{strategy_type}.md`
   - 示例：`etf_momentum__rotational_momentum.md`、`crypto_premium__premium_funding_reversal.md`

<a id="priority-3-testing-coverage"></a>

### 优先级 3：测试覆盖

1. **为统计函数添加单元测试**：
   - `calculate_mean_return_tstat()`：用已知值验证
   - `calculate_sharpe_stats()`：检验 Lo（2002）标准误计算
   - `_event_cooldown_filter()`：检验边界情况

2. **添加数据契约验证测试**：
   - 验证 Parquet schema 与文档中的契约一致
   - 检查预期字段和数据类型

---

<a id="risk-areas"></a>

## 风险区域

<a id="low-risk-acceptable"></a>

### 低风险（可接受）

| 范围 | 观察 | 应对方式 |
|------|-------------|------------|
| pandas 接口边界 | Matplotlib/scipy 需要 pandas | 只在接口边界做最小范围转换 |
| 全局缩尾处理 | 使用全样本分位数 | 已注明仅用于探索研究 |
| 轮动模拟中的循环 | 为便于理解而按月循环 | 教学场景可以接受 |

<a id="medium-risk-monitor"></a>

### 中等风险（需要关注）

| 范围 | 观察 | 应对方式 |
|------|-------------|------------|
| 策略说明书重复 | `etf_momentum.md` 与 `etf_momentum__*.md` 并存 | 明确规范版本 |
| 硬编码参数 | notebook 正文中存在部分阈值 | 移入配置 dataclass |
| 类型提示不完整 | 辅助函数未完整标注类型 | 在生产复用前补齐 |

---

<a id="dependency-analysis"></a>

## 依赖分析

<a id="external-dependencies"></a>

### 外部依赖

```python
# 核心依赖
polars          # 主要 DataFrame 工具
numpy           # 数值运算
pandas          # 仅用于接口边界转换
plotly          # 可视化

# 领域依赖
scipy.stats     # 统计检验
IPython.display # Jupyter 渲染

# ML4T
utils           # DATA_DIR、路径
ml4t.data.providers  # AQR, Fama-French
```

<a id="internal-dependencies"></a>

### 内部依赖

```
05_strategy_term_sheet_template.py
    ↓ 导出
StrategyTermSheet（dataclass）
    ↓ 供以下文件使用
term_sheets/*.md（通过 to_markdown() 生成）
```

---

<a id="alignment-with-book-standards"></a>

## 与图书标准的对齐

| 标准 | 符合程度 | 说明 |
|----------|------------|-------|
| Polars 优先 | ✅ 完全符合 | 除可视化接口边界外不使用 pandas |
| 冻结配置 dataclass | ✅ 完全符合 | 所有 notebook 都使用该模式 |
| 基于时间的 join | ✅ 完全符合 | 前瞻收益不使用 `.shift()` |
| 数据契约文档 | ✅ 完全符合 | 每个 notebook 都有契约表 |
| 只向 `figures/` 输出 | ✅ 完全符合 | 不临时保存其他文件 |
| 章节正文不嵌入代码 | ✅ 完全符合 | 通过 notebook 名称引用 |
| TEST 模式支持 | ⚠️ 部分符合 | 并非所有 notebook 都有显式 TEST guard |

---

<a id="summary"></a>

## 总结

第 5 章展示了**优秀的教学型代码架构**：

1. **职责清晰**：数据契约 -> 配置 -> 分析 -> 汇总
2. **统计方法得当**：Newey-West HAC、Lo Sharpe 标准误、基于时间的前瞻收益
3. **遵守时点纪律**：滚动 z-score、宏观数据滞后处理
4. **产物可版本化**：策略说明书采用结构化文档

**建议动作**：
- 抽取通用工具以减少重复
- 澄清策略说明书的规范命名
- 为统计函数添加单元测试

**总体判断**：完成少量清理后即可出版。

---

*分析记录：Claude Code `/development:analyze`*

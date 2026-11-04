# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3.12 (BSTS, quiet)
#     language: python
#     name: bsts-quiet
# ---

# %% [markdown]
# <a id="fed-announcement-event-study-with-bsts"></a>
#
# # 使用 BSTS 研究美联储公告事件
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t-py312`
# **章节参考**：BSTS 理论和事件研究方法见第 15.5 节。
#
# > **需要使用 `ml4t-py312` 镜像。**`tfcausalimpact`（基于 TensorFlow-Probability 的
# > BSTS 软件包）不支持主 `ml4t` 镜像所用的 Python 版本，因此本 notebook 改在
# > `py312` 镜像中运行：
# >
# > ```bash
# > docker compose --profile py312 run --rm py312 \
# >     /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 使用**贝叶斯结构时间序列（BSTS）**事件研究，衡量美联储公告对债券 ETF 的因果影响。我们将展示反事实构造、控制变量选择，以及如何通过安慰剂检验进行验证，覆盖完整的事件研究流程。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - LO1：使用 BSTS 模型构造由数据驱动的反事实。
# - LO2：选择适当的控制序列，避免溢出污染。
# - LO3：衡量累积效应并解读后验可信区间。
# - LO4：使用安慰剂检验验证事件研究结果。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **上游**：ETF Universe 数据（第 3 章）、宏观数据（第 5 章）。
# - **下游**：策略评估（第 16 章）、风险事件（第 19 章）。
# - **相关内容**：[`01_library_overview`](01_library_overview.ipynb)（库选择）、[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)（时间序列）。
#
# <a id="key-concepts"></a>
#
# ## 关键概念
# 1. **反事实构造**：构建“合成孪生序列”，表示原本可能发生的情况。
# 2. **控制序列选择**：选择相关但不受影响的时间序列。
# 3. **因果影响衡量**：计算实际结果与反事实之间的差异。
# 4. **安慰剂验证**：确认模型不会检出假阳性。
#
# **预备条件**：通过 [`01_library_overview`](01_library_overview.ipynb) 了解相关软件库；准备第 2 章数据流程生成的 ETF OHLCV 数据。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""使用 BSTS 衡量 FOMC 公告对债券 ETF 的因果影响。"""

import importlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.patches import Patch

from data.etfs.loader import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

_saved_stderr_fd = os.dup(2)
_null_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null_fd, 2)
try:
    tf = importlib.import_module("tensorflow")
    CausalImpact = importlib.import_module("causalimpact").CausalImpact
finally:
    os.dup2(_saved_stderr_fd, 2)
    os.close(_null_fd)
    os.close(_saved_stderr_fd)

tf.config.set_visible_devices([], "GPU")
tf.get_logger().setLevel("ERROR")


# %%
# 生产默认值；CI 会由 Papermill 注入覆盖参数。

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# <a id="window-length-justification-brodersen-et-al-2015"></a>
#
# ### 窗口长度的依据（Brodersen 等，2015）
#
# **前置期（60 个交易日，约 3 个月）**：
# - 足以学习稳定的控制变量关系。
# - 时间足够短，可避免跨越市场状态变化（美联储政策周期约为 6 个月）。
# - 本 notebook 只报告 60 日基准；由于 BSTS 的 MCMC 拟合是主要瓶颈，前置期 pre_days ∈ {45, 60, 90}、后置期 post_days ∈ {10, 20, 30} 的敏感性扫描留给读者完成。
#
# **后置期（20 个交易日，约 1 个月）**：
# - 给债券市场重新定价留出 2–3 周。
# - 捕捉政策向收益率传导的完整过程。
# - 在捕捉影响与避免后续事件污染之间取得平衡。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 本 notebook 中的定义 |
# |---|---|
# | 分析单位 | IEF 与控制 ETF 面板中的一个交易日 |
# | 处理变量 | 事件日期当天的 FOMC 公告（离散事件） |
# | 结果变量 | 后置 20 个交易日内 IEF 的累积异常对数收益率 |
# | 控制变量 | 纳入 BSTS 反事实模型的 VEA、EFA、DBC 日对数收益率 |
# | 效应修饰变量 | 无——针对每个 FOMC 日期分别进行事件研究 |
# | 效应识别假设 | 前置期内控制变量与 IEF 同步变动，且后置期内*不受 FOMC 事件影响* |
# | 主要失败模式 | 控制变量溢出（美联储冲击美元和全球风险；国际 ETF 并非不受影响）；安慰剂日期受其他宏观发布污染；日线数据混合了公告前后的交易 |
# | 估计目标 | 可归因于 FOMC 事件的累积异常对数收益率，并报告 BSTS 后验可信区间 |
#
# 面板由参数单元中的 `TARGET_ETF` 和 `CONTROL_ETFS` 指定。本表描述的是生产默认值——以 VEA、EFA 和 DBC 为控制变量的 IEF——也是已提交版本运行所研究的设定；改变这些参数后，分析单位、结果变量和控制变量也会随之变化。
#
# FOMC 决议在市场收盘前公布。因此，事件日的收盘到收盘收益率既包含公告前的当日交易，也包含公告后的市场反应。这一时序属于估计目标的定义，并不意味着公告发生时已经知道事件日的完整收益率。
#
# <a id="control-selection-rationale"></a>
#
# ### 控制变量的选择依据
#
# 美联储决议可能影响美国金融市场整体。将 SPY 或 VNQ 用作控制变量存在问题，因为它们也可能对同一公告作出反应。这里的依据是国际市场和大宗商品这两类资产，而非某些特定代码，因此 `CONTROL_ETFS` 应涵盖两类资产。默认设置和 CI 运行替换使用的面板都包含两个国际市场控制变量和一个大宗商品控制变量。默认值如下：
# - **国际 ETF**（VEA、EFA）：通过全球风险因子与目标资产相关，但受 FOMC 直接影响较小（FOMC 的目标是美国政策利率）。
# - **大宗商品**（DBC）：会受美元影响，但传导机制不同。
#
# **注意：控制变量确实可能受到影响**：这组控制变量只是*看似合理*，并非真正不受影响。FOMC 公告会通过跨境资本流动和美元融资渠道影响美元、全球风险偏好、全球收益率和大宗商品。下方的安慰剂检验和逐事件溢出检验可界定剩余污染的程度；更保守的设计会使用非美国主权债券 ETF，或采用不含 ETF 控制变量且前置期更长的局部水平模型。

# %% tags=["parameters"]
# 生产默认值；CI 会由 Papermill 注入覆盖参数。
SEED = 42
PRE_PERIOD_DAYS = 60
POST_PERIOD_DAYS = 20
START_DATE = "2020-01-01"
END_DATE = "2024-06-01"
TARGET_ETF = "IEF"
# 控制 ETF：国际市场 + 大宗商品（选择依据见上方说明）。
CONTROL_ETFS = ["VEA", "EFA", "DBC"]
# 零表示使用所有已配置日期；CI 会注入较小的正数限制。
MAX_FOMC_EVENTS = 0
MAX_PLACEBO_DATES = 0

# %%
set_global_seeds(SEED)
tf.random.set_seed(SEED)

# 选定的 FOMC 公告日期。
FOMC_EVENTS = [
    ("2023-03-22", "25bp hike amid banking stress"),
    ("2023-07-26", "25bp hike"),
    ("2023-11-01", "Hold decision"),
    ("2024-03-20", "Hold, revised projections"),
]

# 没有 FOMC 公告的选定交易日。
PLACEBO_DATES = [
    "2023-02-15",
    "2023-04-12",
    "2023-05-10",
    "2023-06-07",
    "2023-08-16",
    "2023-09-13",
    "2023-10-11",
    "2023-12-06",
    "2024-01-17",
    "2024-02-14",
    "2024-04-10",
    "2024-05-08",
]

if MAX_FOMC_EVENTS > 0:
    FOMC_EVENTS = FOMC_EVENTS[:MAX_FOMC_EVENTS]
if MAX_PLACEBO_DATES > 0:
    PLACEBO_DATES = PLACEBO_DATES[:MAX_PLACEBO_DATES]

# %% [markdown]
# <a id="1-load-etf-price-data"></a>
#
# ## 1. 加载 ETF 价格数据
#
# 需要加载目标 ETF 及其控制变量的日价格；默认以 IEF 为目标，以 VEA、EFA 和 DBC 为控制变量。数据来自整理好的 ETF Universe（教材数据流程）。

# %%

tickers = [TARGET_ETF] + CONTROL_ETFS

print(f"Loading {tickers} from curated ETF universe...")
print(f"Date range: {START_DATE} to {END_DATE}")

# 加载并筛选数据。
df = load_etfs(symbols=tickers, start_date=START_DATE, end_date=END_DATE).select(
    ["symbol", "timestamp", "close"]
)

# 在 CausalImpact 要求的 pandas 数据边界处，将数据透视为宽格式。
raw_prices = (
    df.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)

# %% [markdown]
# 目标 ETF 和控制变量均使用日对数收益率，因此将后置期的点效应相加得到累积异常对数收益率。若改用对数价格*水平值*进行设定，累加的就会是以“对数点-日”为单位的水平差异，而不是上文定义的估计目标。

# %%
data = np.log(raw_prices).diff().dropna()

# %%
# 确认所有必需列均存在。
missing = [t for t in tickers if t not in data.columns]
if missing:
    raise ValueError(f"Curated ETF data is missing required symbols: {missing}")
DATA_AVAILABLE = True
print(f"Loaded data shape: {data.shape}")
print(f"Date range: {data.index.min()} to {data.index.max()}")
print(data.tail())

# %% [markdown]
# <a id="2-bsts-event-study-functions"></a>
#
# ## 2. BSTS 事件研究函数
#
# 事件研究流程分为三个阶段：
# 1. **计算窗口**：根据事件日期定义前置期和后置期。
# 2. **BSTS 估计**：运行 `tfcausalimpact` 贝叶斯结构时间序列模型。
# 3. **分发汇总**：将各事件的结果汇总为可比较的摘要。
#
# `tfcausalimpact`（Willian Fuks，2025）是原始 Google R 软件包的 TFP 移植版，目前仍在积极维护。它实现了 BSTS，并提供下方使用的后验结果列。

# %% [markdown]
# <a id="the-analysis-window"></a>
#
# ### 分析窗口
#
# 计算前置期和后置期，并筛选分析窗口内的数据。


# %%
def _compute_analysis_window(data, target, controls, event_date, pre_days, post_days):
    """按交易日索引位置精确计算前置期和后置期窗口。"""
    event_dt = pd.to_datetime(event_date).normalize()
    cols = [target] + controls
    available = data[cols].dropna()
    # 将索引统一为不带时区的日历日期，使带时区或非午夜时间戳的行情仍能匹配不带时区的日历事件日期。这样，后续切片和比较都使用相同的日历日期尺度。
    cal_index = available.index
    if cal_index.tz is not None:
        cal_index = cal_index.tz_localize(None)
    available = available.set_axis(cal_index.normalize(), axis=0)
    idx = available.index

    event_pos = idx.searchsorted(event_dt)
    if event_pos >= len(idx):
        return None, None, None, f"Event date {event_date} is after the data range"
    if idx[event_pos] != event_dt:
        return None, None, None, f"Event date {event_date} is not a trading day in the data"

    pre_start_pos = max(0, event_pos - pre_days)
    post_end_pos = min(len(idx), event_pos + post_days)

    analysis_data = available.iloc[pre_start_pos:post_end_pos]
    pre_period_data = analysis_data[analysis_data.index < event_dt]
    post_period_data = analysis_data[analysis_data.index >= event_dt]

    if len(pre_period_data) < 20 or len(post_period_data) < 3:
        return None, None, None, f"Insufficient pre/post data for {event_date}"

    pre_period = [str(pre_period_data.index.min().date()), str(pre_period_data.index.max().date())]
    post_period = [
        str(post_period_data.index.min().date()),
        str(post_period_data.index.max().date()),
    ]

    return analysis_data, pre_period, post_period, None


# %% [markdown]
# <a id="running-bsts-with-tfcausalimpact"></a>
#
# ### 使用 `tfcausalimpact` 运行 BSTS
#
# 该贝叶斯 BSTS 引擎忠实于原始 Google R 软件包。它提供后验可信区间——对参数的概率陈述——而非频率学派置信区间。


# %% [markdown]
# <a id="extracting-the-posterior-effect"></a>
#
# #### 提取后验效应
#
# 统一不同版本 `tfcausalimpact` 的列名差异。

# %%
TFP_EFFECT_COLUMNS = {
    "point": ["point_effects_means", "point_effects", "point_effect"],
    "cum_mean": [
        "post_cum_effects_means",
        "post_cum_effects",
        "point_effect_cumulative",
    ],
    "cum_lower": ["post_cum_effects_lower", "point_effect_cumulative_lower"],
    "cum_upper": ["post_cum_effects_upper", "point_effect_cumulative_upper"],
}


# %%
def _extract_tfp_effect_stats(impact_data, post_start):
    """提取效应估计值，并根据可信区间判断显著性。

    显著性取决于后置期累积效应的 95% 可信区间是否排除零。点估计为正的样本行比例不是贝叶斯后验，因此不能用于有效的显著性检验。
    """
    post_impact = impact_data.loc[pd.to_datetime(post_start) :]

    def _resolve(key, reducer):
        for name in TFP_EFFECT_COLUMNS[key]:
            if name in post_impact.columns:
                series = post_impact[name].dropna()
                if not series.empty:
                    return reducer(series)
        return None

    impact_mean = _resolve("point", lambda s: float(s.mean()))
    cumulative = _resolve("cum_mean", lambda s: float(s.iloc[-1]))
    cum_lower = _resolve("cum_lower", lambda s: float(s.iloc[-1]))
    cum_upper = _resolve("cum_upper", lambda s: float(s.iloc[-1]))

    required = [impact_mean, cumulative, cum_lower, cum_upper]
    if any(value is None for value in required):
        raise KeyError(f"Unsupported tfcausalimpact inference columns: {list(impact_data.columns)}")

    significant = (
        cum_lower is not None and cum_upper is not None and (cum_lower > 0 or cum_upper < 0)
    )

    return {
        "impact_mean": impact_mean,
        "cumulative_impact": cumulative,
        "cumulative_lower": cum_lower,
        "cumulative_upper": cum_upper,
        "significant": significant,
    }


# %% [markdown]
# <a id="the-bsts-runner"></a>
#
# #### BSTS 运行器
#
# 执行 BSTS 推断，并统一输出格式，供后续验证使用。


# %%
def _run_bsts(
    analysis_data,
    pre_period,
    post_period,
    event_date,
    pre_period_data,
    post_period_data,
):
    """通过 tfcausalimpact 运行一次 BSTS 事件研究。"""
    ci_data = analysis_data.copy()
    ci_data.index = pd.to_datetime(ci_data.index)
    ci = CausalImpact(ci_data, pre_period, post_period)

    summary = ci.summary()
    report = ci.summary(output="report")

    impact_data = ci.inferences
    if impact_data is None:
        raise RuntimeError("tfcausalimpact returned no inference data")

    effect_stats = _extract_tfp_effect_stats(impact_data, post_period[0])

    return {
        "library": "tfcausalimpact",
        "event_date": event_date,
        "pre_period": pre_period,
        "post_period": post_period,
        "pre_days": len(pre_period_data),
        "post_days": len(post_period_data),
        "impact_mean": effect_stats["impact_mean"],
        "cumulative_impact": effect_stats["cumulative_impact"],
        "cumulative_lower": effect_stats["cumulative_lower"],
        "cumulative_upper": effect_stats["cumulative_upper"],
        "significant": effect_stats["significant"],
        "summary": summary,
        "report": report,
        "ci_object": ci,
    }


# %% [markdown]
# <a id="the-event-study-dispatcher"></a>
#
# ### 事件研究分发器


# %%
def run_event_study(data, target, controls, event_date, pre_days=60, post_days=20):
    """以 `target` 为目标、`controls` 为控制变量运行 BSTS 事件研究。"""
    analysis_data, pre_period, post_period, error = _compute_analysis_window(
        data,
        target,
        controls,
        event_date,
        pre_days,
        post_days,
    )
    if error:
        raise ValueError(error)

    event_dt = pd.to_datetime(event_date)
    pre_data = analysis_data[analysis_data.index < event_dt]
    post_data = analysis_data[analysis_data.index >= event_dt]

    return _run_bsts(
        analysis_data,
        pre_period,
        post_period,
        event_date,
        pre_data,
        post_data,
    )


# %% [markdown]
# <a id="3-spillover-validation"></a>
#
# ## 3. 溢出验证
#
# 反事实由控制变量构造，因此若某个控制变量对公告作出反应，部分效应就会进入用于比较的反事实。本节对每个控制变量分别使用相同的 BSTS 设定，将其作为目标、其余控制变量作为预测变量；若某控制变量自身后置期的区间不包含零，就将其标记出来。
#
# **检验能看到什么、看不到什么。**每个控制变量都相对于其余控制变量评估，因此只有当某个控制变量的变动与其他控制变量*不同*时才会触发标记。若美联储公告通过相同的美元和全球风险渠道推动三个控制变量，它也会同步推动各自的预测变量，因此三个控制变量都不会被标记——但这恰好是最会影响目标资产反事实的污染。应将无标记结果解读为“控制变量之间没有差异化响应”，而不是“控制变量没有受到影响”。若要回答更强的后一个问题，需要一组完全没有合理理由会受到美国政策利率影响的控制变量；“控制变量的选择依据”中的注意事项说明了这样做的代价。


# %%
def validate_control_spillover(data, controls, event_date, pre_days=60, post_days=20):
    """检查控制序列是否对干预作出响应（溢出）。

    如果某个控制序列自身 BSTS 后置期累积效应的 95% 可信区间排除了零，就将其标记为受到污染。
    """
    spillover_results = {}

    for control in controls:
        other_controls = [c for c in controls if c != control]

        if len(other_controls) < 1:
            raise ValueError("Spillover validation requires at least two controls")

        result = run_event_study(data, control, other_controls, event_date, pre_days, post_days)
        impact = result["impact_mean"]
        significant = result["significant"]
        spillover_results[control] = {
            "impact": impact,
            "significant": significant,
            "has_spillover": significant,
        }

    return spillover_results


# %%
if DATA_AVAILABLE:
    print("\n" + "=" * 60)
    print("SPILLOVER VALIDATION (PER EVENT)")
    print("=" * 60)
    print("Checking whether control series respond to each FOMC event.")
    print(
        "Rule: a control is flagged when its post-period cumulative-effect "
        "95% credible interval excludes zero."
    )
    print(
        "We report control validity per event because a spillover verdict does "
        "not transfer across announcement dates."
    )

    spillover_per_event = {}
    event_control_status = []

# %%
if DATA_AVAILABLE:
    for event_date, description in FOMC_EVENTS:
        spillover = validate_control_spillover(
            data, CONTROL_ETFS, event_date, PRE_PERIOD_DAYS, POST_PERIOD_DAYS
        )
        spillover_per_event[event_date] = spillover

        contaminated_for_event = []
        for control, result in spillover.items():
            has_spillover = result["has_spillover"]
            if has_spillover:
                contaminated_for_event.append(control)
            event_control_status.append(
                {
                    "event_date": event_date,
                    "control": control,
                    "mean_daily_effect": result["impact"],
                    "significant_ci": result["significant"],
                    "status": "SPILLOVER" if has_spillover else "OK",
                }
            )
        if contaminated_for_event:
            print(f"  {event_date}: spillover on {contaminated_for_event} ({description})")
        else:
            print(f"  {event_date}: no spillover ({description})")

# %%
if DATA_AVAILABLE:
    spillover_df = pd.DataFrame(event_control_status)
    display(spillover_df)

    # 汇总规则：若某控制变量在任一 FOMC 事件中出现溢出，就将其标记为“警示”。下游代码会使用 `spillover_warnings`。
    spillover_warnings = sorted(
        {row["control"] for row in event_control_status if row["status"] == "SPILLOVER"}
    )

    if spillover_warnings:
        print(f"\nControls flagged on at least one event: {spillover_warnings}")
        print(
            "Event estimates can be re-estimated without the affected controls "
            "for those events, or the events marked as not credible."
        )
    else:
        print("\nNo interval-based spillover flag on any event.")
else:
    spillover_warnings = []
    spillover_df = pd.DataFrame()
    spillover_per_event = {}
    event_control_status = []

# %% [markdown]
# <a id="4-analyze-key-fomc-events"></a>
#
# ## 4. 分析重要 FOMC 事件
#
# 分析债券 ETF 对选定美联储公告的反应。

# %%
if DATA_AVAILABLE:
    event_results = []

    print("\n" + "=" * 60)
    print("FOMC EVENT ANALYSIS")
    print("=" * 60)

    for event_date, description in FOMC_EVENTS:
        result = run_event_study(
            data,
            TARGET_ETF,
            CONTROL_ETFS,
            event_date,
            pre_days=PRE_PERIOD_DAYS,
            post_days=POST_PERIOD_DAYS,
        )

        result["description"] = description
        event_results.append(result)

# %%
if DATA_AVAILABLE:
    event_rows = [
        {
            "event_date": r["event_date"],
            "description": r["description"],
            "mean_daily_effect": r["impact_mean"],
            "cum_impact": r["cumulative_impact"],
            "cum_lower": r["cumulative_lower"],
            "cum_upper": r["cumulative_upper"],
            "significant": r["significant"],
        }
        for r in event_results
    ]
    event_df = pd.DataFrame(event_rows)
    display(event_df)
else:
    print("Skipping event analysis - required ETF data not available")
    event_results = []
    event_df = pd.DataFrame()

# %% [markdown]
# 图表以对数收益率为单位报告估计目标。跨过零的区间无法将事件反应与后验不确定性区分开；不跨零的区间仍以不存在溢出这一假设为条件。

# %%
if not event_df.empty:
    _event_values = event_df["cum_impact"].to_numpy()
    _event_errors = np.vstack(
        [
            _event_values - event_df["cum_lower"].to_numpy(),
            event_df["cum_upper"].to_numpy() - _event_values,
        ]
    )
    _event_colors = [
        COLORS["amber"] if flag else COLORS["blue"] for flag in event_df["significant"]
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _event_bars = ax.bar(event_df["event_date"], _event_values, color=_event_colors, width=0.65)
    for bar, flag in zip(_event_bars, event_df["significant"], strict=True):
        bar.set_hatch("//" if flag else "")
    ax.errorbar(
        event_df["event_date"],
        _event_values,
        yerr=_event_errors,
        fmt="none",
        color=COLORS["neutral"],
        capsize=4,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_ylabel("Cumulative abnormal log return")
    ax.set_xlabel("FOMC announcement date")
    ax.set_title(
        "Cumulative abnormal log return around each FOMC announcement",
        loc="left",
        color=COLORS["blue"],
        fontweight="bold",
    )
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["amber"], hatch="//", label="Interval excludes zero"),
            Patch(facecolor=COLORS["blue"], label="Interval includes zero"),
        ],
        frameon=False,
    )
    show_with_alt(
        fig,
        "Bar chart with one bar per FOMC announcement date, showing the cumulative abnormal "
        "log return the BSTS counterfactual assigns to that event, each with a vertical "
        "credible-interval bar. Bars whose interval excludes zero are drawn in amber with "
        "diagonal hatching, the rest in blue, and a legend states which is which.",
    )

# %% [markdown]
# **解读**：上方的 FOMC 事件结果展示了在根据控制变量构造反事实后，目标 ETF（默认为 IEF）在利率决议后是否出现显著变动。因果影响估计捕捉的是公告带来的*额外*变动，即相关资产预测之外的部分。是否能将事件响应与全市场风险区分开，应由不确定性区间判断，而不应依据对各日期的宏观叙事。包含零的可信区间表示模型无法将事件效应与噪声区分开。

# %% [markdown]
# <a id="5-placebo-test-validation"></a>
#
# ## 5. 安慰剂检验验证
#
# 在 12 个没有美联储公告的日期上运行相同分析。如果其中任一日期出现“显著”的累积影响，就意味着模型设定有误。安慰剂日期很少，因此经验比率只能作为粗略诊断，而非精确的第一类错误率估计：单个被标记的窗口就会使比率大幅变化；其分母也不是列出的 12 个日期，而是通过下方 FOMC 筛选的日期数，具体数量会与比率一起打印。因此，我们将其报告为*安慰剂假阳性率*，而不是多重检验的 FDR。
#
# **注意：安慰剂日期可能受宏观事件污染**：“没有 FOMC 公告”是必要条件，但还不够。干净的美联储/债券事件研究安慰剂日期还应避开 CPI 公布、就业数据、美国财政部再融资公告、FOMC 会议纪要、银行业压力新闻以及其他会影响利率曲线的宏观数据发布。下方的 12 个日期没有对此进行筛选，仅作示例；若要达到发表标准，应先依据宏观日历排除清单筛选，再计算比率。

# %%
if DATA_AVAILABLE:
    placebo_results = []

    print("\n" + "=" * 60)
    print("PLACEBO TESTS")
    print("=" * 60)
    print(f"Testing {len(PLACEBO_DATES)} placebo dates with no Fed announcement.")

    for placebo_date in PLACEBO_DATES:
        result = run_event_study(
            data,
            TARGET_ETF,
            CONTROL_ETFS,
            placebo_date,
            pre_days=PRE_PERIOD_DAYS,
            post_days=POST_PERIOD_DAYS,
        )

        placebo_results.append(result)

# %% [markdown]
# 只有当安慰剂日期的后置窗口内没有本 notebook 研究的公告时，该日期才是真正的安慰剂。窗口长达 20 个交易日，而 FOMC 每 6 到 8 周召开一次会议，因此某个日期虽没有公告，也可能恰好位于下一次会议前两周；此时所谓“假阳性”其实是真实效应，只是测量起点错了。下方筛选依据 `FOMC_EVENTS`，也就是本 notebook 纳入的四个事件日期；它没有筛选上方注意事项提到的更广泛宏观日历，因此该检查判定为干净的窗口，只能说明其中没有这四个日期，除此之外不能说明更多。


# %%
def post_window_events(date, index, post_days, event_dates):
    """查找 `date` 对应研究的后置期内出现的 FOMC 日期。"""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    pos = idx.searchsorted(pd.to_datetime(date))
    window = idx[pos : pos + post_days]
    return [d for d in event_dates if pd.to_datetime(d) in window]


# %%
if DATA_AVAILABLE and placebo_results:
    _fomc_dates = [d for d, _ in FOMC_EVENTS]
    placebo_df = pd.DataFrame(
        [
            {
                "placebo_date": r["event_date"],
                "mean_daily_effect": r["impact_mean"],
                "cum_impact": r["cumulative_impact"],
                "cum_lower": r["cumulative_lower"],
                "cum_upper": r["cumulative_upper"],
                "significant": r["significant"],
                "window_events": ", ".join(
                    post_window_events(r["event_date"], data.index, POST_PERIOD_DAYS, _fomc_dates)
                ),
            }
            for r in placebo_results
        ]
    )
    placebo_df["clean_window"] = placebo_df["window_events"] == ""

    clean = placebo_df[placebo_df["clean_window"]]
    n_false_positives = int(clean["significant"].sum())
    n_total = len(clean)
    placebo_false_positive_rate = n_false_positives / n_total if n_total else None
    n_contaminated = len(placebo_df) - n_total

    if n_contaminated:
        print(
            f"{n_contaminated} of {len(placebo_df)} placebo windows contain an FOMC date "
            f"from this notebook's own event list; the rate below excludes them."
        )
    if n_total:
        print(
            f"Placebo false-positive rate: "
            f"{n_false_positives}/{n_total} = {placebo_false_positive_rate:.1%}"
        )
    else:
        print("No placebo window is clear of this notebook's FOMC dates; no rate to report.")
elif DATA_AVAILABLE:
    placebo_false_positive_rate = None
    placebo_df = pd.DataFrame()
else:
    placebo_results = []
    placebo_false_positive_rate = None
    placebo_df = pd.DataFrame()

# %% [markdown]
# 合理的设计不应经常在没有 FOMC 公告的日期上得到不包含零的可信区间。该图同时展示假阳性数量及各安慰剂估计的不确定性。

# %%
if not placebo_df.empty:
    _placebo_values = placebo_df["cum_impact"].to_numpy()
    _placebo_errors = np.vstack(
        [
            _placebo_values - placebo_df["cum_lower"].to_numpy(),
            placebo_df["cum_upper"].to_numpy() - _placebo_values,
        ]
    )
    _placebo_colors = [
        COLORS["negative"] if flag else COLORS["blue"] for flag in placebo_df["significant"]
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _placebo_bars = ax.bar(
        placebo_df["placebo_date"], _placebo_values, color=_placebo_colors, width=0.7
    )
    for bar, flag, clean in zip(
        _placebo_bars, placebo_df["significant"], placebo_df["clean_window"], strict=True
    ):
        bar.set_hatch("//" if flag else "")
        if not clean:
            # 包含 FOMC 日期的窗口不属于安慰剂；图表仍会显示它，以便读者看到筛选结果，并用轮廓标出，而非像计入统计的日期那样填色。
            bar.set_alpha(0.35)
            bar.set_edgecolor(COLORS["neutral"])
            bar.set_linewidth(1.5)
    ax.errorbar(
        placebo_df["placebo_date"],
        _placebo_values,
        yerr=_placebo_errors,
        fmt="none",
        color=COLORS["neutral"],
        capsize=3,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("Cumulative abnormal log return")
    ax.set_xlabel("Placebo date")
    ax.set_title(
        "Cumulative abnormal log return around each placebo date",
        loc="left",
        color=COLORS["blue"],
        fontweight="bold",
    )
    show_with_alt(
        fig,
        "Bar chart with one bar per placebo date, showing the cumulative abnormal log return "
        "the same BSTS specification assigns to a date with no FOMC announcement, each with a "
        "vertical credible-interval bar. Bars whose interval excludes zero are drawn in red "
        "with diagonal hatching, the rest in blue, and bars for windows that contain one of "
        "the notebook's FOMC dates are faded and outlined because they are excluded from the "
        "false-positive rate.",
    )

# %% [markdown]
# <a id="6-results-summary"></a>
#
# ## 6. 结果总结

# %%
n_events_significant = sum(1 for r in event_results if r.get("significant", False))
# 比率按筛选后的窗口计算，因此旁边报告的计数也必须对应这些窗口。
n_placebo_screened = int(placebo_df["clean_window"].sum()) if not placebo_df.empty else 0
n_placebo_significant = (
    int(placebo_df.loc[placebo_df["clean_window"], "significant"].sum())
    if not placebo_df.empty
    else 0
)

results_summary = {
    "library_used": "tfcausalimpact",
    "target_etf": TARGET_ETF,
    "control_etfs": CONTROL_ETFS,
    "pre_period_days": PRE_PERIOD_DAYS,
    "post_period_days": POST_PERIOD_DAYS,
    "events_analyzed": len(event_results),
    "events_significant": n_events_significant,
    "placebo_tests_run": len(placebo_results),
    "placebo_windows_clear_of_fomc": n_placebo_screened,
    "placebo_false_positives": n_placebo_significant,
    "placebo_false_positive_rate": placebo_false_positive_rate,
    "spillover_warnings": spillover_warnings if "spillover_warnings" in dir() else [],
}

pfpr_str = (
    f"{placebo_false_positive_rate:.1%}" if placebo_false_positive_rate is not None else "N/A"
)

# %%
print("\n" + "=" * 60)
print("SUMMARY: FED ANNOUNCEMENT BSTS EVENT STUDY")
print("=" * 60)

print(f"""
CONFIGURATION:
  Pre-period: {PRE_PERIOD_DAYS} trading days (~3 months)
  Post-period: {POST_PERIOD_DAYS} trading days (~1 month)
  Target: {TARGET_ETF}
  Controls: {", ".join(CONTROL_ETFS)}

VALIDATION:
  Spillover check: {"FLAG: " + str(spillover_warnings) if spillover_warnings else "No interval-based flag"}
  Placebo tests: {len(placebo_results)} run, {n_placebo_screened} clear of the FOMC dates
  Placebo false-positive rate: {pfpr_str}

EVENT RESULTS:
  Events analyzed: {len(event_results)}
  Significant impacts: {n_events_significant}

INTERPRETATION GUIDANCE:
  - Interpret event results only when placebo false positives are rare
    and no interval-based control spillover is detected
  - Passing these diagnostics does not prove that controls are unaffected
  - Credible intervals capture posterior uncertainty
  - Consider sensitivity to window length choices
""")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **BSTS 根据事件前目标变量与控制变量之间的关系构造反事实**，并报告事件后的差距及其后验不确定性。
# 2. **累积估计目标的单位是收益率**，因为模型使用日对数收益率；将后置期的点效应相加，就得到累积异常对数收益率。
# 3. **安慰剂检验和将控制变量作为目标的检验是诊断工具，而非证明**。通过区间规则并不能证明全球控制变量未受影响。
# 4. **日频时序仍有限制**。事件日的收盘到收盘收益率混合了下午公告前后的交易。
# 5. **只有窗口内没有目标事件，安慰剂日期才是真正的安慰剂。**这里的日期只针对本 notebook 研究的四个公告进行筛选，没有针对其他事件筛选；部分窗口仍包含 CPI 公布、就业数据和再融资公告，而且前置期和后置期长度只使用了一种设定，尚未进行检验。
#
# 时间序列因果发现请继续阅读 `07_tigramite_time_series`。BSTS 的识别假设和事件研究解读见第 15.5 节。

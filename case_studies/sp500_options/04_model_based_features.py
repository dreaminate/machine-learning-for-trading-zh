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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="sp-500-options-features-that-are-model-outputs"></a>
#
# # 标普 500 期权：模型输出特征
#
# `03_financial_features` 写入的每一列都是在查看数据前就固定的规则——一个窗口、一个差值，或一个日期内排名。本 notebook 写入另外四列模型输出：其中两列是*拟合后*的波动率模型对次日波动率的预测，另两列则是该预测与期权市场对同日波动率的定价之差。
#
# 两个模型负责产生这些预测，二者都按重拟合计划估计：使用某个交易时段当时可用的历史进行拟合，在随后一个月或一个季度内保持参数固定，再根据届时可用的历史重新拟合。生成的任何数值都不会使用已看到其所描述交易时段的参数。
#
# 使用的两个模型是：
#
# 1. **GJR-GARCH**：一种方差递推，每日方差是前一日方差与前一日收益平方的加权和；若前一日收益为负，其平方项还会获得额外权重。五个参数通过最大似然估计。
# 2. **随机波动率模型**：对数方差本身遵循不可直接观测的随机游走。它唯一的自由参数是该随机游走每一步的标准差，通过马尔可夫链蒙特卡洛估计；随后用粒子滤波恢复每日不可观测的波动率。
#
# **学习目标**。完成本 notebook 后，你将能够：
#
# - 使用某个时点可用的历史拟合波动率模型，在之后的日期上向前运行而不重新估计，并按计划重拟合，从而确保模型对每个日期产生的数值都未使用该日期的信息，无论是训练期还是之后的日期。
# - 逐日向前传递一组候选值，并根据每日收益重新加权，从而恢复模型无法直接观测的量的每日估计。
# - 将模型波动率预测与期权市场隐含波动率之差写成特征，并说明该差值为正意味着什么。
# - 衡量拟合特征在参数被替换时移动了多远，并据此判断重拟合频率是否值得。
# - 检验特征能否按实际交易结果对横截面进行排序，并校正连续头寸在时间上重叠对检验的影响。
#
# **读取**：通过加载器读取跨式组合报价面板和标的日线数据；读取 `features/financial.parquet`（由 [`03_financial_features`](03_financial_features.ipynb) 写入），用于提供 walk-forward 切分所依托的日历，并作为 F 节比较新列的基准；从 [`02_labels`](02_labels.ipynb) 读取主要标签，该标签仅由 F 节使用。
#
# **写入**：`features/model_based.parquet`，每个日期和股票一行，并在旁边写入一个小型 JSON 文件。不包含 `fold` 列：某个数值使用哪些数据拟合，由 `setup.yaml` 中的重拟合计划决定，而非由哪个折读取它决定。
#
# **书中参考**：第 9 章第 9.3 节（波动率特征）
#
# **前置条件**：[`02_labels`](02_labels.ipynb)、
# [`03_financial_features`](03_financial_features.ipynb)

# %%
"""标普 500 期权：基于 GJR-GARCH 和粒子滤波 SV 模型的模型特征。"""

import hashlib
import logging
from datetime import date, timedelta

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt
import yaml
from arch import arch_model
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.temporal import (
    garch11_conditional_volatility,
    refit_boundaries,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

apply_notebook_warning_policy()
logging.getLogger("pymc").setLevel(logging.ERROR)

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 七项设置决定本 notebook 中随机波动率部分的计算量，每项都在准确性与耗时之间取舍。
#
# 马尔可夫链蒙特卡洛步骤估计一个全市场共用参数，因此无需对每只股票运行：它只对训练窗口内期权报价日期最多的 10 只股票运行，并将这 10 个估计值取平均。该步骤的成本随股票池大小线性增加——每次重拟合对 10 只股票运行需要数分钟，而对所有股票运行则需数天——对 10 个结果取平均可避免某一家公司的波动率单独决定该参数。每次拟合在采样器稳定期间丢弃最初 2,000 个抽样，保留之后的 2,000 个抽样，并使用从不同初值启动的 4 条链，因为判断采样器是否收敛的唯一可靠证据是独立启动的链彼此一致。目标接受率使采样器采取小而谨慎的步长：该模型的随机游走参数化条件数很差，采样器的常规设置会产生已知出错的发散转移。对首次拟合未通过 C.2 节收敛检查的股票，重试设置用于第二次、耗时更长的尝试。
#
# 粒子滤波器会在每只股票的历史序列中逐步传递 1,000 个不可观测波动率的候选值。这个数量决定滤波器对状态估计的精细程度：数量过少时，估计会出现与市场无关的噪声。
#
# 随机种子会传递到每一次随机抽样。C.2 节解释了为什么要将种子与股票代码组合使用，而不是直接使用种子。

# %% tags=["parameters"]
SEED = 42
SV_POOL_SIZE = 10  # 每次重拟合时用于估计波动率的波动率（vol-of-vol）参数的股票数
SV_N_PARTICLES = 1000  # 粒子滤波器传递的候选波动率状态数
SV_DRAWS = 2000  # 每只股票保留的后验抽样数
SV_TUNE = 2000  # 采样器调整期间丢弃的抽样数
SV_CHAINS = 4  # 独立启动的链数
SV_TARGET_ACCEPT = 0.99  # 目标接受率；数值越高，步长越小、越稳妥
SV_RETRY_DRAWS = 4000  # 对未通过收敛检查的股票进行第二次尝试时使用的抽样数
SV_RETRY_TUNE = 4000
# sigma_eta 的重估频率，单位为交易时段。`None` 表示“使用 `setup.yaml` 中的值”，正式运行即如此；上方的同类参数降低每次采样运行的成本，而此设置降低运行次数——当 notebook 从每折三次运行改为按计划重拟合时，真正增长的正是这个项。显式设置该值的运行不属于正式运行——它不在 `notebook_provenance.PRODUCTION_SAFE_PARAMETERS` 中——因此缩减版渲染不能被标记为正式运行。
SV_REFIT_EVERY_OVERRIDE = None
# 保留的股票按观测数从多到少排列。0 表示正式运行，不作缩减。上方设置让单次采样运行更便宜；此设置则缩小面板，这是冒烟运行所需的：没有它，缩减版运行仍会对所有股票拟合 GARCH，因此这个 notebook 的预览成本会与完整运行相同。
MAX_SYMBOLS = 0

# %%
CASE_DIR = get_case_study_dir("sp500_options")
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"

STRATEGY_ID = "sp500_options"
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-models-read"></a>
#
# ### 模型读取什么
#
# 两个面板和一个特征文件。跨式组合面板对每个股票、每个日期记录一条收盘报价，合约为最接近目标期限的平值跨式组合，并包含两条腿求解得到的隐含波动率；日线面板包含标的经拆股和股息调整后的收盘价，两个模型都在这些价格上拟合。`financial.parquet` 提供 walk-forward 切分所依据的日历——它必须与本案例研究其余部分使用的日历一致——而 F 节会将其中各列作为新特征的比较基准。

# %%
prices = load_sp500_options_straddles()
features = pl.read_parquet(FEATURES_DIR / "financial.parquet")
if MAX_SYMBOLS > 0:
# 仅在真正进入模型的股票集合上进行筛选，即跨式组合面板与特征矩阵的交集，而不能只看其中之一。若只从跨式组合面板中选择报价最多的股票，在缩减后的特征矩阵中其中许多没有特征：在 CI 测试夹具上，报价最多的 14 个跨式组合标的中，只有 7 个也属于第 03 阶段写出的 22 个标的；这低于 F 节横截面 IC 所需的 10 只股票下限，因此每个日期都会被跳过，notebook 最终报错。
    #
    # `top_entities` 及其名称并列排序规则，与 `05_evaluation` 用于缩减股票集合的规则相同，因此缩减版 04 和 05 会使用同一股票池。
    common = pl.Series(sorted(set(prices["symbol"].unique()) & set(features["symbol"].unique())))
    kept_symbols = top_entities(
        prices.filter(pl.col("symbol").is_in(common)), MAX_SYMBOLS, entity_col="symbol"
    )
    prices = prices.filter(pl.col("symbol").is_in(kept_symbols))
    features = features.filter(pl.col("symbol").is_in(kept_symbols))
    print(
        f"Reduced run: {len(kept_symbols)} of {len(common)} symbols carrying both quotes and features"
    )
underlying = load_sp500_daily_bars(symbols=prices["symbol"].unique().sort().to_list())

print(f"Straddle quotes:  {prices.height:,} rows, {prices['symbol'].n_unique()} symbols")
print(f"Underlying bars:  {underlying.height:,} rows, {underlying['symbol'].n_unique()} symbols")
print(f"Feature calendar: {features['timestamp'].n_unique():,} sessions")

# %% [markdown]
# <a id="the-walk-forward-split"></a>
#
# ### Walk-forward 切分
#
# `generate_cv_splits` 将日历划分为若干折。每折包括模型拟合用的训练窗口和评分用的验证窗口；相邻折之间留有足够宽的间隔，确保在训练期最后一个日期开仓的头寸已于验证窗口开始前平仓。该间隔是 `setup.yaml` 中声明的标签缓冲期，根据本案例研究所卖跨式组合到期所需的时长设置。留出窗口也在同一文件中声明，没有任何折会延伸到留出期。
#
# `hold_sessions` 表示到期对应多少个 NYSE 交易时段。下方使用它两次：用于将日波动率年化，并为 F 节的标准误设置回看长度，以覆盖重叠头寸造成的序列相关。

# %%
_setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
_eval = load_evaluation_config(STRATEGY_ID)
holdout_start = str(_eval["holdout_start"])
holdout_end = str(_eval["holdout_end"])
label_buffer = str(_setup["labels"]["buffer"])
# 缓冲期的计数单位。`ret_to_expiry` 在到期日确定结果，因此 `setup.yaml` 将 `labels.buffer_unit: calendar` 声明为日历日；`generate_cv_splits` 默认按 sessions 计数，未传入该声明的调用方会静默地产生与 `utils/modeling.py` 使用边界不同的折。
label_buffer_unit = resolve_label_buffer_unit(STRATEGY_ID, str(_setup["labels"]["primary"]), _setup)
LABEL_HORIZON_TRADING_DAYS = int(_setup["features"]["hold_sessions"])
PERIODS_PER_YEAR = int(_eval["periods_per_year"])
# 重拟合计划在 setup.yaml 声明而不写在此处，因为它是制品定义的一部分：不同计划会以相同名称产生不同列；`05_evaluation` 及其后的阶段也会读取同一文件，以说明自己使用的是何种数据。
_schedule = _setup["model_based"]
GARCH_BURNIN = int(_schedule["garch"]["burnin"])
GARCH_REFIT_EVERY = int(_schedule["garch"]["refit_every"])
SV_BURNIN = int(_schedule["stochastic_volatility"]["burnin"])
SV_REFIT_EVERY = int(SV_REFIT_EVERY_OVERRIDE or _schedule["stochastic_volatility"]["refit_every"])
SV_CALIBRATION_WINDOW = int(_schedule["stochastic_volatility"]["calibration_window"])
# GARCH 规格也从此处读取而不在此重写，理由与计划相同。`o=1` 是本案例研究相对于共享 GARCH(1,1)-Normal 默认值声明的偏离；setup.yaml 说明标的的哪项性质构成依据。
GARCH_KW = {k: _schedule["garch"][k] for k in ("mean", "vol", "p", "o", "q", "dist", "rescale")}
cv_folds = generate_cv_splits(
    features.select("timestamp"),
    case_study_id=STRATEGY_ID,
    label_buffer=label_buffer,
    buffer_unit=label_buffer_unit,
)
data_start = features["timestamp"].min()
holdout_train_end = (date.fromisoformat(holdout_start) - timedelta(days=1)).isoformat()

# 此处读取折仅为一个目的：F 节在验证窗口上评估新列，此处折划分才有意义。C 至 E 节都不使用折；数值的拟合样本由重拟合计划决定，而非由折决定；因此 `model_based.parquet` 也不含 fold 列。
print(f"Label buffer between training and validation: {label_buffer} ({label_buffer_unit})")
print(f"Holding period: {LABEL_HORIZON_TRADING_DAYS} NYSE sessions")
print(f"\nGARCH: {GARCH_BURNIN}-session burn-in, refit every {GARCH_REFIT_EVERY}")
print(
    f"SV:    {SV_BURNIN}-session burn-in, refit every {SV_REFIT_EVERY}, "
    f"calibrated on the trailing {SV_CALIBRATION_WINDOW}"
)
print(f"\nCross-validation folds, used by section F only: {len(cv_folds)}")
for fold in cv_folds:
    print(
        f"  Fold {fold['fold']}: train {fold['train_start'].date()}..{fold['train_end'].date()}, "
        f"validation {fold['val_start'].date()}..{fold['val_end'].date()}"
    )
print(f"  Holdout: {holdout_start}..{holdout_end}, no parameter estimated inside it")

# %% [markdown]
# 将数值写到留出期会带来一个容易忽略的后果。本 notebook 打印或绘制的每项汇总值——均值、离散度、中位数——本来都会把留出期行也纳入计算；在留出期上算出的数值，也就是从留出期读出的信息。模型可以在留出期生成数值，但 notebook 不得查看它们。
#
# 分界线画在数值从描述文件形状转为描述文件内容之处。面板包含多少行、涉及多少股票、覆盖哪些日期，属于形状；这些由加载器和折窗口确定，并完整展示，因为不看它们就无法理解 notebook 其余内容。任何根据数据值计算的内容——均值、离散度、中位数、列为空值的次数、分期统计——都须经过此处定义的筛选。


# %%
HOLDOUT_START = date.fromisoformat(holdout_start)


def before_holdout(frame: pl.DataFrame) -> pl.DataFrame:
    """返回留出期开始前日期对应的行。"""
    return frame.filter(pl.col("timestamp") < HOLDOUT_START)


# %% [markdown]
# <a id="the-universe-the-models-are-fitted-across"></a>
#
# ### 模型拟合所覆盖的股票池
#
# 股票池规模并非始终不变。标普 500 成分会更替，期权会挂牌或退市；只有在某日有接近目标期限的跨式组合报价时，该股票代码才会出现。下表逐年列出：当年的交易时段数、至少有过一次报价的股票代码数、单日报价数的中位数，以及单日最稀疏时的报价数。
#
# 最后两项是 F 节横截面检验的基础：秩相关所含信息不可能多于参与排序的股票数；检验接受的最小横截面数必须不低于单日最稀疏时的数量。面板延伸至留出年，但基于前述原因，不展示该年的覆盖率。

# %%
coverage_by_year = (
    before_holdout(prices)
    .group_by(["timestamp", pl.col("timestamp").dt.year().alias("year")])
    .agg(pl.col("symbol").n_unique().alias("quoted"))
    .group_by("year")
    .agg(
        pl.len().alias("sessions"),
        pl.col("quoted").median().round(0).cast(pl.Int64).alias("median_quoted_per_day"),
        pl.col("quoted").min().alias("thinnest_day"),
    )
    .join(
        before_holdout(prices)
        .group_by(pl.col("timestamp").dt.year().alias("year"))
        .agg(pl.col("symbol").n_unique().alias("symbols_in_year")),
        on="year",
    )
    .select("year", "sessions", "symbols_in_year", "median_quoted_per_day", "thinnest_day")
    .sort("year")
)
coverage_by_year


# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合特征为何不同
#
# `03_financial_features` 中的特征是过去价格的函数：3 月 3 日的 21 时段已实现波动率，只使用截至 3 月 3 日的 21 个交易时段收益，不使用其他数据。文件中的其他内容都不会影响它。
#
# 此处的特征既是过去价格的函数，*也是*由价格估计出的参数的函数。因此，数据通过两条路径进入该数值，二者的截止时间都必须不晚于该数值所描述的交易时段：一是**条件集**，即用于计算数值的观测；二是**参数**，即用于估计 theta 的观测。若用 2017–2021 年拟合的参数计算 3 月 3 日条件波动率，结果看起来会与用 2017–2019 年拟合参数计算的一样。前者实际上读取了未来四年的数据，后者则没有。
#
# 下方的递推关闭了第一条信息路径，本 notebook 一直都正确处理了这一点；曾经开放的是第二条路径。参数过去是按交叉验证折估计的，即每次使用该折的完整训练窗口拟合，再**从同一窗口的起点开始**向前运行模型。因此，训练行使用了由其自身未来数据估计出的参数——对于折中最早的行，参数甚至读取了数年后的数据——而每个验证行使用的参数却只基于其过去。模型在一版数据列上拟合、在另一版上评分。整个过程不会触发任何报错，也不可能触发：每折内部的行彼此一致，制品又没有记录参数估计窗口。
#
# <a id="b-the-refit-schedule"></a>
#
# ## B. 重拟合计划
#
# 取代折拟合的是一个计划。每个区段先经过一段完全不产生数值的预热期；到期后，用截至该时点的全部数据拟合参数，参数只用于随后一个月，不用于更早的交易时段。下一次重拟合时，再用届时可用的全部数据重新拟合。因此，对每个 $t$，交易时段 $t$ 的数值都由估计数据截至 $t$ 或更早的参数产生，训练行也不例外。
#
# 这意味着文件中不再有多轮折拟合。每个交易时段只产生**一个**条件波动率，而非每折一个；`model_based.parquet` 每个股票—交易时段一行，不含 `fold` 列。后续无论哪个折选中该交易时段，读取的都是同一数值；这使模型跨折训练时，特征列具有相同含义。
#
# 该计划在 `setup.yaml` 的 `model_based:` 下声明，并在本 notebook 开头读取，因为它是制品*本身*定义的一部分：不同的计划会在相同列名下产生不同的数值列。
#
# 下图用一条线概括了核心主张。对于日历上的每个交易时段，图中将生成其数值的参数所见到的最后一个交易时段与该交易时段本身进行比较，显示参数信息有多新。每次重拟合时阶梯向上跳，期间保持平坦；并且始终位于对角线下方，这正是要验证的性质：生成某个数值的拟合没有读取该时段的数据。右侧的平坦区是留出期，此时滚动停止重估，并持续使用封口前最后一次拟合的参数。

# %%
_calendar = sorted(features["timestamp"].unique().to_list())
# `freeze_after` 是遍历允许使用的最大**排他**拟合终点，因此它等于留出期之前的交易时段数，而不是最后一个交易时段的索引。若传入该索引，就会禁止那次使用全部留出期前数据且不含其他数据的拟合——也就是封口时可用的最佳估计——改为在它前一次重拟合处冻结，平白丢弃最多一个月完全可用的历史数据。
FREEZE_AFTER = next(
    (i for i, session in enumerate(_calendar) if session >= HOLDOUT_START), len(_calendar)
)

_blocks = refit_boundaries(len(_calendar), GARCH_BURNIN, GARCH_REFIT_EVERY)
_steps = []
# 每个区块首次采用新参数的交易时段。不是每个输出数值的交易时段，也不是冻结区块的首个交易时段：冻结区块会重新应用前一区块使用的估计值，因此边界处没有变化；若将其计为重拟合，就会把参数未变化的交易时段纳入 D 节度量，稀释测量结果。
_refit_sessions: list = []
_frozen_fit_end = None
for _fit_end, _emit_end in _blocks:
    if _fit_end > FREEZE_AFTER:
        if _frozen_fit_end is None:
            continue
        _effective = _frozen_fit_end
    else:
        _effective = _fit_end
        _frozen_fit_end = _fit_end
        _refit_sessions.append(_calendar[_fit_end])
    for _i in range(_fit_end, _emit_end):
        _steps.append((_calendar[_i], _calendar[_effective - 1]))

# 这里以断言而非文字描述这一性质：某个数值所用参数见过的最后一个交易时段，绝不会晚于该数值所对应的交易时段。
assert _steps, "the refit schedule emits no session at all"
assert all(fit_end < session for session, fit_end in _steps), (
    "a session is described by parameters that had already seen it"
)
print(f"Calendar sessions: {len(_calendar):,}")
print(f"  Burn-in, no value on any segment: {GARCH_BURNIN}")
print(f"  Last session any parameter is fitted on: {_calendar[FREEZE_AFTER - 1]}")
print(f"  Refits before the holdout: {sum(1 for f, _ in _blocks if f <= (FREEZE_AFTER or 0))}")
print(f"  Sessions emitted: {len(_steps):,}")
# 此处按日历计算。区段会基于其自身观测进行重拟合，因此若某区段开始挂牌晚于整个面板的起点，其首次重拟合日期就会与此处不同；上图展示日历层面的计划，D 节则按区段分类。
print(f"  Refits on the full calendar: {len(_refit_sessions):,}")

# %%
fig, ax = plt.subplots(figsize=(11, 3.6))
_x = [session for session, _ in _steps]
_y = [fit_end for _, fit_end in _steps]
ax.plot(_x, _x, color=COLORS["neutral"], linestyle=":", linewidth=1.0, label="the session itself")
ax.step(
    _x,
    _y,
    where="post",
    color=COLORS["blue"],
    linewidth=1.2,
    label="last session the parameters saw",
)
ax.axvline(HOLDOUT_START, color=COLORS["negative"], linestyle="--", linewidth=1.2)
ax.set(xlabel="Session the value is for", ylabel="Last session its parameters saw")
ax.legend(loc="upper left", frameon=False, fontsize=8)
add_message_title(
    ax,
    "Every value's parameters stop before the session it describes",
    subtitle=(
        f"GARCH schedule: {GARCH_BURNIN}-session burn-in, refit every {GARCH_REFIT_EVERY}. "
        f"The red rule marks the holdout at {holdout_start}, past which the walk stops refitting"
    ),
)
show_with_alt(
    fig,
    "Line chart whose horizontal axis is the session a feature value is for and whose vertical "
    "axis is the last session the parameters behind that value were estimated from. A dotted "
    "diagonal marks where the two would be equal. A blue staircase runs below that diagonal for "
    "the whole sample, stepping up at each monthly refit and flat in between, so the vertical "
    "gap between the two lines is the age of the parameters and is never negative. A dashed red "
    "vertical rule marks the start of the holdout, after which the staircase stops rising and "
    "runs flat to the end, showing that no parameter is re-estimated once the holdout opens.",
)

# %% [markdown]
# 数值会写入留出期，这是有意为之：后续阶段必须能够在留出期对模型进行评分；如果波动率列在该处未定义，就无法做到。图中右侧的平坦区说明这样做是安全的——生成这些数值的参数是在封口前拟合的，红色界线右侧没有任何数据参与拟合。

# %% [markdown]
# <a id="the-returns-both-models-read"></a>
#
# ### 两个模型共同读取的收益
#
# 两个模型都基于标的的日对数收益拟合，并将其乘以 100，使典型交易日的数值接近 1 而非一个很小的分数——优化器和采样器在该尺度下表现更好；写出任何结果前会还原这一缩放。
#
# 股票代码不等于公司身份。退市后，某个代码可能被重新分配；公司也可能以同一代码重组。因此，加载器会分配一个**证券身份**——`sec_id` 列——当股票代码背后的序列发生变化时，证券身份也会随之变化。跨越这种变化的收益是代码重新分配造成的伪象，而非投资者实际经历的市场变动，因此会被剔除；下方每个模型每次仅在一个 **(symbol, security identity)** 配对上拟合。任何内容——收益、拟合参数集合或滤波后的波动率状态——都不会在配对之间传递。为简洁起见，本 notebook 下文将每个配对称为一个*区段*。
#
# 每个区段至少需要 100 个收益观测，才值得用任一模型进行拟合。

# %%
reconciled_returns = reconcile_underlying_log_returns(underlying)
identity_boundaries = reconciled_returns.filter(pl.col("identity_boundary"))

returns_df = (
    reconciled_returns.with_columns((pl.col("clean_log_return") * 100).alias("log_ret_pct"))
    .filter(pl.col("log_ret_pct").is_not_null())
    .select(["timestamp", "symbol", "sec_id", "log_ret_pct"])
)

print(f"Returns: {returns_df.height:,} rows, {returns_df['symbol'].n_unique()} symbols")
print(f"Returns spanning a security identity change, dropped: {identity_boundaries.height:,}")

# %%
segment_returns: dict[tuple[str, int], pd.Series] = {}
for segment in returns_df.partition_by(["symbol", "sec_id"], maintain_order=True):
    symbol = segment["symbol"].item(0)
    sec_id = int(segment["sec_id"].item(0))
    segment_pd = segment.sort("timestamp").to_pandas().set_index("timestamp")
    if len(segment_pd) >= 100:
        segment_returns[(symbol, sec_id)] = segment_pd["log_ret_pct"]

print(
    f"Segments with at least 100 returns: {len(segment_returns)} "
    f"across {len({key[0] for key in segment_returns})} symbols"
)

# %% [markdown]
# <a id="c-one-section-per-model"></a>
#
# ## C. 每个模型单独成节
#
# ### C.1 GJR-GARCH
#
# GARCH 模型将今日方差写成前一日方差与前一日收益平方的加权和。GJR 变体（Glosten、Jagannathan 和 Runkle，1993）增加第三项，仅当昨日收益为负时才触发：
#
# $$h_t = \omega + \alpha \varepsilon_{t-1}^2 + \gamma \varepsilon_{t-1}^2 \mathbf{1}[\varepsilon_{t-1} < 0] + \beta h_{t-1}$$
#
# 增加该项是因为同等幅度的下跌比上涨更能提高后续波动率——股票指数期权正是围绕这种不对称性定价；这也是对称 GARCH 会在空头波动率头寸亏损时低估波动率的原因。
#
# 每次重拟合都使用当时可用的收益，通过最大似然估计四个参数和一个常数均值项。随后固定这些参数逐日向前运行递推；每天只读取前一日的方差和收益平方，直到下一次重拟合替换参数。每个区段每 21 个交易时段拟合一次，使用截至当时已有的全部数据，绝不使用超出该拟合参数所代表时段范围的数据。
#
# 递推由 `garch11_conditional_volatility` 执行，而非交给拟合库；这里需要说明原因，因为这类数据泄漏不会被代码审查发现。若将拟合结果交还给 `arch` 并要求它过滤更长的序列，它会重新计算用于裁剪方差路径的边界，并从传入序列的残差估计这些边界——该序列此时已包含更晚日期。这样，裁剪范围就会依赖未来数据。递推所需的一切——尺度、初始值和裁剪边界——都只从训练收益中推导并传入。


# %% [markdown]
# 拟合本身。对方差递推模型进行最大似然估计是困难的优化问题，优化器有时会在未收敛时停止；出现这种情况时，会从它停止的位置以更严格的容差重启，而不是从随机点开始，因此第二次尝试可复现，也不会丢弃第一次的进展。仍未收敛的区段会被记录并排除，绝不使用。


# %%
def fit_garch_with_retry(train_returns: pd.Series):
    """拟合一次 GJR-GARCH；若优化器未收敛，则以确定性方式重试。"""
    model = arch_model(train_returns, **GARCH_KW)
    result = model.fit(disp="off", show_warning=False)
    retried = result.convergence_flag != 0
    if retried:
        result = model.fit(
            starting_values=result.params.to_numpy(),
            disp="off",
            show_warning=False,
            tol=1e-9,
            options={"maxiter": 2_000, "ftol": 1e-9},
        )
    return result, retried


# %%
def summarize_garch_fit(result, train_returns: pd.Series, retried: bool) -> dict:
    """为优化器结果生成一条完整的诊断记录。"""
    persistence = (
        result.params.get("alpha[1]", 0)
        + result.params.get("beta[1]", 0)
        + result.params.get("gamma[1]", 0) / 2
    )
    return {
        "converged": result.convergence_flag == 0,
        "retried": retried,
        "convergence_flag": int(result.convergence_flag),
        "persistence": float(persistence),
        "log_likelihood": float(result.loglikelihood),
        "fit_start": train_returns.index.min(),
        "fit_end": train_returns.index.max(),
        "n_fit": len(train_returns),
        "error_type": None,
        "error_message": None,
    }


# %% [markdown]
# 这是本节开头的单元格。递推需要的三个量不是参数，容易被忽略：拟合库选定的尺度、在尚无历史可用于计算时方差序列的起始值，以及方差裁剪所用的上下界。这里仅根据训练残差推导这三者，并原样传递给后续步骤，从而保证向前计算只依赖训练窗口。


# %%
def training_garch_filter_state(result, train_returns: pd.Series) -> tuple[float, float, tuple]:
    """仅使用训练数据推导尺度、初始化值和固定边界。"""
    fit_scale = float(result.model.scale)
    mu = float(result.params.get("mu", result.params.get("Const", 0.0)))
    train_residuals = train_returns.to_numpy(dtype=float) * fit_scale - mu
    backcast = float(result.model.volatility.backcast(train_residuals))
    train_bounds = result.model.volatility.variance_bounds(train_residuals)
    static_bounds = (
        float(train_bounds[:, 0].min()),
        float(train_bounds[:, 1].max()),
    )
    return fit_scale, backcast, static_bounds


# %%
def failed_garch_diagnostic(train_returns: pd.Series, retried: bool, exc: Exception) -> dict:
    """为符合条件但拟合出错的运行生成一条保持分母口径的诊断记录。"""
    return {
        "converged": False,
        "retried": retried,
        "convergence_flag": None,
        "persistence": None,
        "log_likelihood": None,
        "fit_start": train_returns.index.min(),
        "fit_end": train_returns.index.max(),
        "n_fit": len(train_returns),
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


# %% [markdown]
# 前面四部分合在一起构成一次向前遍历。`walk_forward_feature` 先经过预热期，使用截至第一个重拟合交易时段的全部数据拟合，在随后一个月内生成特征，再使用截至下一次重拟合时段的全部数据重新拟合，并以此继续直到区段结束。`fit` 接收训练前缀，返回五个参数和递推所需的另外三个非参数量；`apply` 接收拟合结果及收益前缀，并在其上执行滤波，只保留当前区块的行。
#
# 有两点值得说明，因为它们使这次遍历具有因果性，而不只是形式上向前遍历。估计窗口会扩展，因此拟合所用的最后一个观测在区段中的索引为 `len(train) - 1`；下方诊断记录将其写为 `fit_end`，B 节断言这个位置不晚于参数所代表的交易时段。`freeze_after` 会在留出期前的最后一个交易时段停止重估：留出期仍会获得数值，这些数值由留出期开始前拟合的最后一组参数生成。若在留出期交易时段上重拟合出的系数，就是用留出期估计出的参数，无论其周围的递推看起来多么因果。
#
# 若某个区块的优化器未收敛，该区块就保持为空，而不会填入上个月的参数，并且会被计数。记录在引发拒绝前写入，因此从某个区块中退出的区段仍保留在分母中。


# %%
class GarchBlockRejected(RuntimeError):
    """优化器结果不应用于生成数据块时抛出。"""


def garch_walk_segment(
    ret_series: pd.Series,
    burnin: int,
    refit_every: int,
    freeze_after: int | None,
) -> tuple[pd.Series, list[dict]]:
    """按重拟合计划对一个区段进行滤波，返回数值和每次拟合对应的一条记录。"""
    diagnostics: list[dict] = []
    observations = ret_series.to_numpy(dtype=float).reshape(-1, 1)

    def fit(train: np.ndarray) -> dict:
        # 遍历使用扩展窗口，因此训练前缀始终从区段的首个收益开始，其长度是拟合所能看到的最后一个交易时段之后的位置索引。
        train_returns = ret_series.iloc[: len(train)]
        try:
            result, retried = fit_garch_with_retry(train_returns)
        except Exception as exc:
            # 在重新引发异常前写入记录，因此优化器报错的区块仍保留在分母中，而不会从中消失。`walk_forward_feature` 会将该区块留空，并在下一个边界重拟合。
            failure = failed_garch_diagnostic(train_returns, False, exc)
            failure["emit_start"] = ret_series.index[len(train)]
            diagnostics.append(failure)
            raise
        record = summarize_garch_fit(result, train_returns, retried)
        # 这是本次拟合所代表的首个交易时段。遍历按区段自身的观测安排计划，因此该值不是 `calendar[fit_end]`：开始较晚或缺少日历中某些交易时段的区段，其重拟合日期会与相邻区段不同。正因如此，D 节按区段依据该值对变动分类。
        record["emit_start"] = ret_series.index[len(train)]
        if not record["converged"]:
            diagnostics.append(record)
            raise GarchBlockRejected(f"optimizer flag {record['convergence_flag']}")
        fit_scale, backcast, static_bounds = training_garch_filter_state(result, train_returns)
        record.update(
            {
                "fit_scale": fit_scale,
                "backcast": backcast,
                "variance_lower_bound": static_bounds[0],
                "variance_upper_bound": static_bounds[1],
            }
        )
        diagnostics.append(record)
        return {
            "mu": float(result.params.get("mu", result.params.get("Const", 0.0))),
            "omega": float(result.params["omega"]),
            "alpha": float(result.params["alpha[1]"]),
            "gamma": float(result.params["gamma[1]"]),
            "beta": float(result.params["beta[1]"]),
            "scale": fit_scale,
            "backcast": backcast,
            "bounds": static_bounds,
        }

    def apply(model: dict, prefix: np.ndarray) -> np.ndarray:
        # `arch` 使用缩放后的收益进行估计，因此 mu、omega 和边界都采用缩放后的单位，递推也必须在该单位下运行。除以相同的缩放因子后，波动率恢复为百分比单位，随后再进行年化。
        scale = model["scale"]
        sigma = (
            garch11_conditional_volatility(
                prefix[:, 0] * scale,
                mu=model["mu"],
                omega=model["omega"],
                alpha=model["alpha"],
                gamma=model["gamma"],
                beta=model["beta"],
                backcast=model["backcast"],
                bounds=model["bounds"],
            )
            / scale
        )
        return (sigma / 100 * np.sqrt(PERIODS_PER_YEAR)).reshape(-1, 1)

    values = walk_forward_feature(
        observations,
        timestamps=ret_series.index.to_numpy(),
        burnin=burnin,
        refit_every=refit_every,
        fit=fit,
        apply=apply,
        n_features=1,
        window=None,
        freeze_after=freeze_after,
        on_fit_error="skip",
    )
    return pd.Series(values[:, 0], index=ret_series.index), diagnostics


# %% [markdown]
# 这次遍历会针对每个区段的完整历史各运行一次。现在不再有多轮计算：每个交易时段只有一个条件波动率，由该时段之前拟合的最后一组参数生成；之后无论哪个折选取该时段，读取的都是同一个数值。
#
# 短于预热期的区段不会生成任何数值，并会被计数。这描述的是区段本身，而不是错误——若某个股票代码只在面板结束前 18 个月才开始挂牌，就无法为其大部分存续时间拟合波动率模型——下方的覆盖率报告会呈现这一点。


# %%
def count_before(index: pd.Index, boundary: pd.Timestamp) -> int:
    """统计严格早于 *boundary* 的条目数。

    ``walk_forward_feature`` 将该值用作 ``freeze_after``：它是允许使用的最大排他式拟合结束位置，确保封口前的最后一次估计使用其之前的所有交易时段，而不使用之后的任何时段。
    """
    return int(index.searchsorted(boundary, side="left"))


# %%
garch_results = []
garch_diagnostics = []
garch_short = 0

for (symbol, sec_id), ret_series in segment_returns.items():
    freeze_after = count_before(ret_series.index, pd.Timestamp(HOLDOUT_START))
    cond_vol, segment_diagnostics = garch_walk_segment(
        ret_series,
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        freeze_after=freeze_after,
    )
    for record in segment_diagnostics:
        garch_diagnostics.append({"symbol": symbol, "sec_id": sec_id, **record})
    emitted = cond_vol.dropna()
    if emitted.empty:
        garch_short += 1
        continue
    garch_results.append(
        pl.DataFrame(
            {
                "timestamp": emitted.index.values,
                "symbol": symbol,
                "sec_id": sec_id,
                "garch_cond_vol": emitted.values,
            }
        )
    )

print(f"Segments emitting a GARCH value: {len(garch_results)} of {len(segment_returns)}")
print(f"  Segments that never clear the {GARCH_BURNIN}-session burn-in: {garch_short}")
print(f"  Fits attempted across every segment and refit: {len(garch_diagnostics):,}")


# %%
def validate_segment_feature_panel(frame: pl.DataFrame, value_col: str) -> None:
    """校验身份来源、输出唯一性和数值覆盖情况。"""
    if frame.is_empty():
        raise RuntimeError(f"No {value_col} features were generated")

    key_cols = ["timestamp", "symbol"]
    duplicate_keys = int(frame.select(key_cols).is_duplicated().sum())
    if duplicate_keys:
        raise RuntimeError(f"{value_col} contains {duplicate_keys} duplicate output keys")

    identity_cols = ["timestamp", "symbol", "sec_id"]
    valid_identities = returns_df.select(identity_cols).unique()
    unknown_identities = (
        frame.select(identity_cols).unique().join(valid_identities, on=identity_cols, how="anti")
    )
    if not unknown_identities.is_empty():
        raise RuntimeError(
            f"{value_col} contains {unknown_identities.height} rows outside its security segment"
        )

    invalid_values = frame.filter(pl.col(value_col).is_null() | ~pl.col(value_col).is_finite())
    if not invalid_values.is_empty():
        raise RuntimeError(f"{value_col} contains {invalid_values.height} invalid values")

    print(
        f"  Coverage guard: {frame.select(['symbol', 'sec_id']).unique().height} "
        f"segments, {frame['symbol'].n_unique()} symbols, unique output keys"
    )


# %%
if not garch_results:
    raise RuntimeError("No GARCH fit produced a feature panel")
garch_df = pl.concat(garch_results).with_columns(pl.col("timestamp").cast(pl.Date))
validate_segment_feature_panel(garch_df, "garch_cond_vol")
print(f"\nGARCH panel: {garch_df.height:,} rows, {garch_df['symbol'].n_unique()} symbols")
print(f"  Date range: {garch_df['timestamp'].min()} to {garch_df['timestamp'].max()}")
print(
    "  Mean annualized conditional volatility before the holdout: "
    f"{before_holdout(garch_df)['garch_cond_vol'].mean():.4f}"
)

# %% [markdown]
# <a id="what-the-burn-in-costs-this-panel"></a>
#
# #### 预热期对该面板的代价
#
# 预热期并非没有代价，在本案例研究中代价也不低。日历总计 1,238 个交易时段，但股票代码只有在其标的有接近目标期限的跨式组合报价时才会出现在日历中，因此区段的中位长度远短于整个日历，最短的区段甚至短于预热期本身。未达到 252 个收益观测的区段完全不会产生 GARCH 数值；较晚才达到该长度的区段，只会在其生命周期的后续部分产生数值。
#
# 使用该列前应先查看下方两个数值：达到预热期要求的区段数，以及标的实际交易的时段中带有数值的比例。与此处其他所有度量一样，二者都在留出期之前计算。第二个数值较低，说明在这种形状的面板上，逐股票拟合波动率模型能覆盖到什么程度；这不是一个应调到看起来更好的参数——252 已经是能让 GJR 递推中的杠杆项仍有信息可供估计的最短预热期。

# %%
_eligible = before_holdout(returns_df).select(["timestamp", "symbol", "sec_id"])
_covered = before_holdout(garch_df).select(["timestamp", "symbol", "sec_id"])
_segment_lengths = (
    _eligible.group_by(["symbol", "sec_id"]).agg(pl.len().alias("n")).sort("n", descending=True)
)
coverage = {
    "segments_eligible": _segment_lengths.height,
    "segments_with_a_value": _covered.select(["symbol", "sec_id"]).unique().height,
    "rows_eligible": _eligible.height,
    "rows_with_a_value": _covered.height,
    "median_segment_sessions": int(_segment_lengths["n"].median()),
    "p10_segment_sessions": int(_segment_lengths["n"].quantile(0.10)),
}
print(
    f"Segments clearing the {GARCH_BURNIN}-session burn-in: "
    f"{coverage['segments_with_a_value']} of {coverage['segments_eligible']} "
    f"({coverage['segments_with_a_value'] / coverage['segments_eligible']:.1%})"
)
print(
    f"Sessions carrying a GARCH value: {coverage['rows_with_a_value']:,} of "
    f"{coverage['rows_eligible']:,} ({coverage['rows_with_a_value'] / coverage['rows_eligible']:.1%})"
)
print(
    f"Segment length before the holdout: median {coverage['median_segment_sessions']} sessions, "
    f"tenth percentile {coverage['p10_segment_sessions']}"
)

# %% [markdown]
# <a id="figure-f2-one-series-per-symbol-and-where-it-starts"></a>
#
# ### 图 F2. 每只股票一条序列，以及序列从何处开始
#
# 按照旧设计，这张图会为每一折绘制一条线，因为被两折覆盖的日期会为同一只股票带来两个条件波动率——相同的收益经过两套不同参数计算，线条之间的垂直距离就表示本 notebook 现在已消除的问题有多大。现在只有一条线，因为每个日期只有一个数值。
#
# 更值得绘制的是序列从何处开始。在同一坐标轴上，将历史最长的股票与区段长度处于中位数的股票对照：前者在预热期后不久开始，并贯穿整个样本；后者开始得晚得多，代表横截面中大多数股票的情况。点线标记任何区段最早可能产生数值的交易时段。
#
# 这些线在留出期处停止。留出期之后仍会写入数值，但本 notebook 的任何汇总都不会读取它们。

# %%
_drawn = before_holdout(garch_df)
_lengths = _drawn.group_by("symbol").len().sort(["len", "symbol"], descending=[True, False])
_longest = _lengths["symbol"][0]
_median = _lengths["symbol"][_lengths.height // 2]
fig, ax = plt.subplots(figsize=(11, 3.6))
for _symbol, _color in ((_longest, COLORS["blue"]), (_median, COLORS["copper"])):
    _path = _drawn.filter(pl.col("symbol") == _symbol).sort("timestamp")
    ax.plot(
        _path["timestamp"].to_list(),
        _path["garch_cond_vol"].to_list(),
        color=_color,
        linewidth=1.0,
        label=f"{_symbol} ({_path.height} sessions)",
    )
ax.axvline(_calendar[GARCH_BURNIN], color=COLORS["neutral"], linestyle=":", linewidth=0.9)
ax.axvline(HOLDOUT_START, color=COLORS["negative"], linestyle="--", linewidth=1.2)
ax.set(xlabel="Date", ylabel="Annualized conditional volatility")
ax.legend(loc="upper left", frameon=False, fontsize=8)
add_message_title(
    ax,
    "One value per session, and most symbols get one for only part of the sample",
    subtitle=(
        "The longest segment against the median one. The dotted rule is the earliest session any "
        f"segment can carry a value; the red rule marks the holdout at {holdout_start}"
    ),
)
show_with_alt(
    fig,
    "Line chart of annualized conditional volatility against date for two symbols, the one with "
    "the longest history and the one at the median length. Each symbol is drawn as a single "
    "continuous line rather than one line per fold, because every session now carries exactly "
    "one value. The longer series begins shortly after a dotted vertical rule marking the end of "
    "the burn-in and runs the width of the chart; the median-length series begins much later and "
    "covers only the right-hand part of it, which is the shape most of the cross-section has. "
    "Both are spiky, sitting near 0.2 for long stretches with sharp excursions above 1.0, the "
    "largest clustered around March 2020. A dashed red rule marks the holdout, which neither "
    "line crosses.",
)

# %% [markdown]
# <a id="c2-stochastic-volatility"></a>
#
# ### C.2 随机波动率
#
# GARCH 模型将今日方差完全确定为昨日收益的函数。随机波动率模型则不再如此：对数方差遵循自身的随机游走，没有任何观测能直接测得它，而收益围绕该方差生成。
#
# $$h_{t} = h_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, \sigma_\eta^2)$$
# $$r_t \sim \mathcal{N}(0, \exp(h_t))$$
#
# 唯一的自由参数 $\sigma_\eta$ 表示波动率水平在相邻两日之间允许漂移多远。参数较小时，波动率变化缓慢；参数较大时，波动率可以跳变，以适应单日的大幅收益。
#
# 该模型在两方面都比 GARCH 更耗计算量，且两者都会影响后续流程。它的似然没有闭式解，因为每个不可观测的 $h_t$ 都必须积分消去；因此，$\sigma_\eta$ 通过马尔可夫链蒙特卡洛从后验分布抽样估计，而不是通过最大化某个函数估计。固定 $\sigma_\eta$ 后，还需要第二种算法恢复每日的 $h_t$：粒子滤波器会逐步传递一组候选值，并根据每日收益重新加权。
#
# 此处的拆分遵循与 GARCH 相同的原则。$\sigma_\eta$ 描述的是股票波动率的行为，而不是任何一家公司的特性，因此每次重拟合时只用一小组股票估计一次；随后在该次重拟合所覆盖的交易时段内，对所有区段进行滤波时都固定使用这个参数。
#
# <a id="which-symbols-the-parameter-is-estimated-on"></a>
#
# #### 用哪些股票估计该参数
#
# 根据*校准窗口内*的期权覆盖率选择股票池——即重拟合日前一年内有跨式组合报价的日期最多的股票，而不是按整个样本期的覆盖率选择。按整个样本期覆盖率选择会造成的正是本 notebook 要避免的数据泄漏：哪些股票之后仍保持流动，是来自未来的信息。


# %%
def option_coverage_in_window(
    option_panel: pl.DataFrame,
    identity_panel: pl.DataFrame,
    start_date: date,
    end_date: date,
) -> pl.DataFrame:
    """统计单个训练窗口内每种身份对应的期权报价日期数。"""
    in_training = pl.col("timestamp").is_between(start_date, end_date, closed="both")
    return (
        option_panel.filter(in_training)
        .select(["timestamp", "symbol"])
        .unique()
        .join(
            identity_panel.select(["timestamp", "symbol", "sec_id"]).unique(),
            on=["timestamp", "symbol"],
            how="inner",
        )
        .group_by(["symbol", "sec_id"])
        .agg(pl.len().alias("n_option_days"))
    )


# %%
def return_coverage_in_window(
    return_panel: pl.DataFrame, start_date: date, end_date: date
) -> pl.DataFrame:
    """统计训练窗口内每种身份符合条件的收益观测数。"""
    return (
        return_panel.filter(pl.col("timestamp").is_between(start_date, end_date, closed="both"))
        .group_by(["symbol", "sec_id"])
        .agg(pl.len().alias("n_return_days"))
        .filter(pl.col("n_return_days") >= 252)
    )


# %%
def select_sv_pool(
    option_panel: pl.DataFrame,
    identity_panel: pl.DataFrame,
    return_panel: pl.DataFrame,
    train_start: date,
    train_end: date,
    pool_size: int,
) -> list[tuple[str, int]]:
    """根据训练窗口内的期权覆盖率和收益资格筛选区段。"""
    start_date, end_date = pd.Timestamp(train_start).date(), pd.Timestamp(train_end).date()
    option_coverage = option_coverage_in_window(option_panel, identity_panel, start_date, end_date)
    return_coverage = return_coverage_in_window(return_panel, start_date, end_date)
    selected = (
        option_coverage.join(return_coverage, on=["symbol", "sec_id"], how="inner")
        .sort(
            ["n_option_days", "n_return_days", "symbol", "sec_id"],
            descending=[True, True, False, False],
        )
        .head(pool_size)
    )
    if selected.height < pool_size:
        raise RuntimeError(
            f"Only {selected.height} security segments have 252 training observations"
        )
    return [(row["symbol"], int(row["sec_id"])) for row in selected.iter_rows(named=True)]


# %% [markdown]
# 采样器和滤波器都需要随机数，而最直接的供数方式——在循环中推进同一个随机数生成器——会使每个区段的结果取决于它之前有多少个区段。这样一来，在股票池中增加一只股票，就会改变循环中排在它之后的所有股票的滤波路径，但这些变化都不会体现在差异文件中。根据区段自身身份推导每条随机数流的种子，就能消除这种依赖：无论同一次运行中还包含什么，某个区段得到的随机数都相同。


# %%
def stable_segment_seed(base_seed: int, namespace: str, symbol: str, sec_id: int) -> int:
    """根据模型和证券身份推导稳定的 32 位无符号种子。"""
    payload = f"{base_seed}|{namespace}|{symbol}|{sec_id}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "big")


# %% [markdown]
# <a id="estimating-the-parameter"></a>
#
# #### 估计参数
#
# 股票池中的每只股票都提供其校准窗口内的收益；采样器返回的是 $\sigma_\eta$ 的后验分布，而非单个点值。滤波器使用的估计值，是对每只股票的后验均值等权取平均，因此第二次较长重试产生更多抽样的股票，不会比首次就收敛的股票占更大权重。
#
# 即使蒙特卡洛采样器尚未收敛，也可能返回抽样结果，而这些结果看起来与普通抽样无异。以下四项检查决定是否使用某只股票的后验分布；若某只股票在一次较长的重试后仍未通过检查，notebook 会停止，而不会悄悄将其排除：
#
# - **R-hat** 比较链间方差与链内方差。若各链探索的是同一分布，其值为 1；下方门槛会拒绝明显高于 1 的结果。
# - **有效样本量**，分别考察后验分布的主体和尾部。连续抽样之间存在相关性，因此 2,000 次抽样相当于少于 2,000 个独立抽样；只有等效独立抽样至少达到 400 次，门槛才会允许使用后验均值。
# - **发散**是采样器积分器已知计算错误的步进。只要出现任何发散，就意味着后验分布中有一部分从未被探索到。
# - **达到最大树深度的次数**表示采样器在完成一条轨迹前耗尽了允许的步数，因此实际获得的抽样不具代表性。


# %%
def fit_sv_calibration_symbol(
    train_returns: np.ndarray,
    n_draws: int,
    n_tune: int,
    n_chains: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """对单个证券区段的 SV 校准后验分布进行抽样并计算诊断值。"""
    with pm.Model():
        sigma_eta = pm.Exponential("sigma_eta", lam=2)
        h0 = pm.Normal("h0", mu=0, sigma=1)
        innovations = pm.Normal("innovations", mu=0, sigma=1, shape=len(train_returns) - 1)
        h = pm.Deterministic(
            "h",
            pt.concatenate([h0[None], h0 + sigma_eta * pt.cumsum(innovations)]),
        )
        volatility = pm.Deterministic("volatility", pm.math.exp(h / 2))
        pm.Normal("obs", mu=0, sigma=volatility, observed=train_returns)
        trace = pm.sample(
            n_draws,
            tune=n_tune,
            chains=n_chains,
            cores=n_chains,
            progressbar=False,
            random_seed=seed,
            target_accept=SV_TARGET_ACCEPT,
        )

    return trace.posterior["sigma_eta"].values.flatten(), summarize_sv_trace(trace)


# %%
def summarize_sv_trace(trace) -> dict[str, float]:
    """从一个通过门槛的轨迹候选结果中提取所有硬性诊断量。"""
    sample_stats = trace.sample_stats
    if "reached_max_treedepth" in sample_stats:
        max_treedepth_hits = int(sample_stats["reached_max_treedepth"].values.sum())
    else:
        max_treedepth_hits = int((sample_stats["tree_depth"].values >= 10).sum())
    return {
        "rhat": float(az.rhat(trace, var_names=["sigma_eta"], method="rank")["sigma_eta"].item()),
        "ess_bulk": float(
            az.ess(trace, var_names=["sigma_eta"], method="bulk")["sigma_eta"].item()
        ),
        "ess_tail": float(
            az.ess(trace, var_names=["sigma_eta"], method="tail")["sigma_eta"].item()
        ),
        "divergences": int(sample_stats["diverging"].values.sum()),
        "max_treedepth_hits": max_treedepth_hits,
    }


# %%
def sv_diagnostics_pass(diagnostics: dict[str, float]) -> bool:
    """判断单个 SV 后验是否通过所有校准硬性门槛。"""
    return bool(
        diagnostics["rhat"] <= 1.01
        and diagnostics["ess_bulk"] >= 400
        and diagnostics["ess_tail"] >= 400
        and diagnostics["divergences"] == 0
        and diagnostics["max_treedepth_hits"] == 0
    )


# %%
def run_sv_calibration_attempt(
    train_data: pd.Series,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    attempt: int,
) -> tuple[np.ndarray | None, dict[str, float] | None, dict]:
    """运行一次 SV 校准尝试并保留失败证据。"""
    try:
        pool, diagnostics = fit_sv_calibration_symbol(
            train_data.to_numpy(), draws, tune, chains, seed
        )
        return pool, diagnostics, {"attempt": attempt, "draws": draws, "tune": tune, **diagnostics}
    except Exception as exc:
        record = {
            "attempt": attempt,
            "draws": draws,
            "tune": tune,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return None, None, record


# %%
def accepted_sv_calibration(
    symbol: str,
    train_data: pd.Series,
    n_draws: int,
    n_tune: int,
    n_chains: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float], list[dict]]:
    """重试一次；只有所有 SV 诊断均通过才予以接受。"""
    pool, diagnostics, first = run_sv_calibration_attempt(
        train_data, n_draws, n_tune, n_chains, seed, 1
    )
    attempts = [first]
    if pool is None or diagnostics is None or not sv_diagnostics_pass(diagnostics):
        print(
            f"    {symbol}: initial SV gate failed; retrying with "
            f"{SV_RETRY_TUNE:,} tune + {SV_RETRY_DRAWS:,} draws"
        )
        pool, diagnostics, retry = run_sv_calibration_attempt(
            train_data, SV_RETRY_DRAWS, SV_RETRY_TUNE, n_chains, seed, 2
        )
        attempts.append(retry)
    if pool is None or diagnostics is None:
        raise RuntimeError(f"SV retry failed for {symbol}: {attempts}")
    if not sv_diagnostics_pass(diagnostics):
        raise RuntimeError(f"SV convergence gate failed after retry for {symbol}: {attempts}")
    return pool, diagnostics, attempts


# %%
def sv_training_window(
    segment_returns: dict[tuple[str, int], pd.Series],
    segment_key: tuple[str, int],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    calibration_window: int,
) -> pd.Series:
    """返回某区段拟合窗口内尾部的校准窗口。"""
    if segment_key not in segment_returns:
        raise RuntimeError(f"Missing returns for SV calibration segment {segment_key}")
    returns = segment_returns[segment_key]
    train_data = returns[(returns.index >= train_start) & (returns.index <= train_end)].tail(
        calibration_window
    )
    if len(train_data) < calibration_window:
        raise RuntimeError(
            f"SV calibration segment {segment_key} has only {len(train_data)} training observations"
        )
    return train_data


# %%
def sv_calibration_diagnostic(
    symbol: str,
    sec_id: int,
    train_data: pd.Series,
    pool: np.ndarray,
    diagnostics: dict[str, float],
    attempts: list[dict],
) -> dict:
    """记录一个已接受区段的校准结果及其完整审计轨迹。"""
    segment_mean = float(np.mean(pool))
    return {
        "symbol": symbol,
        "sec_id": sec_id,
        "fit_start": train_data.index.min(),
        "fit_end": train_data.index.max(),
        "n_fit": len(train_data),
        "sigma_eta": segment_mean,
        "retried": len(attempts) == 2,
        "attempts": attempts,
        **diagnostics,
    }


# %% [markdown]
# 估计窗口的两个端点都由调用方传入。若默认设置为使用截至某个截止点的全部数据，就会悄悄把滚动校准窗口变成扩展窗口——这会改变参数的估计数据以及重拟合成本，却不会反映在任何数值中。


# %%
def calibrate_sigma_eta(
    pool_segments: list[tuple[str, int]],
    segment_returns: dict[tuple[str, int], pd.Series],
    train_start: date,
    train_end: date,
    calibration_window: int,
    n_draws: int = 500,
    n_tune: int = 300,
    n_chains: int = 2,
) -> tuple[float, list[dict]]:
    """在一个训练窗口内估计各区段等权的 sigma_eta。"""
    diagnostics = []
    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end)
    calibration_namespace = f"calibration:{train_start_ts.date()}:{train_end_ts.date()}"
    for symbol, sec_id in pool_segments:
        segment_key = (symbol, sec_id)
        train_data = sv_training_window(
            segment_returns, segment_key, train_start_ts, train_end_ts, calibration_window
        )
        seed = stable_segment_seed(SEED, calibration_namespace, symbol, sec_id)
        pool, diag, attempts = accepted_sv_calibration(
            symbol, train_data, n_draws, n_tune, n_chains, seed
        )
        record = sv_calibration_diagnostic(symbol, sec_id, train_data, pool, diag, attempts)
        diagnostics.append(record)
        print(
            f"    {symbol}: sigma_eta={record['sigma_eta']:.4f}, "
            f"R-hat={diag['rhat']:.4f}, bulk ESS={diag['ess_bulk']:.0f}, "
            f"tail ESS={diag['ess_tail']:.0f}, divergences={diag['divergences']}, "
            f"attempts={len(attempts)}"
        )
    if not diagnostics:
        raise RuntimeError("All SV calibration fits failed")
    pooled = float(np.mean([record["sigma_eta"] for record in diagnostics]))
    print(f"  Pooled sigma_eta: {pooled:.4f} ({len(diagnostics)} successful segments)")
    return pooled, diagnostics


# %% [markdown]
# <a id="recovering-the-daily-volatility"></a>
#
# #### 恢复每日波动率
#
# 固定 $\sigma_\eta$ 后，滤波器逐日遍历一个区段的收益，并传递 1,000 个不可观测对数方差的候选值。每天执行三步：根据每个候选值生成当日收益的可能性为其评分；根据评分结果抽取新一组候选值，使更能解释该收益的候选值出现得更频繁；再将每个候选值向前推进一个随机游走步长。
#
# 写出的数值是当日收益评分**之前**的候选波动率均值——即以截至昨日的收益为条件的期望。这与 GARCH 条件方差使用的信息集相同，因此两个列可以比较；也因此，策略可以在某日作出决策时使用该日的数值。


# %%
def particle_filter_sv(
    returns: np.ndarray,
    sigma_eta: float,
    n_particles: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """使用截至 t-1 的信息返回年化单步前瞻波动率。"""
    rng = np.random.default_rng(seed)
    T = len(returns)
    particles = rng.normal(0, 1, size=n_particles)
    predicted_vol = np.empty(T)
    for t in range(T):
        # 单步前瞻预测：E[exp(h_t/2) | r_{1:t-1}]
        # （粒子表示观测 r_t 之前的预测分布）
        predicted_vol[t] = np.mean(np.exp(particles / 2))

        log_w = -0.5 * particles - 0.5 * returns[t] ** 2 * np.exp(-particles)
        log_w -= log_w.max()
        w = np.exp(log_w)
        w_sum = w.sum()
        if w_sum == 0:
            w[:] = 1.0 / n_particles
        else:
            w /= w_sum

        cumsum = np.cumsum(w)
        positions = (rng.random() + np.arange(n_particles)) / n_particles
        indices = np.searchsorted(cumsum, positions).clip(0, n_particles - 1)
        particles = particles[indices]

        particles += rng.normal(0, sigma_eta, size=n_particles)
    return predicted_vol / 100 * np.sqrt(PERIODS_PER_YEAR)


# %% [markdown]
# <a id="the-same-schedule-as-garch-at-a-quarter-of-the-cadence"></a>
#
# #### 与 GARCH 使用相同计划，但每季度重拟合一次
#
# $\sigma_\eta$ 不是逐股票的量，因此不会按区段分别向前计算。每次重拟合时，都会在主交易时段日历上，用截至该次重拟合日期期权报价日期最多的一组股票估计一次；随后对每个区段进行滤波时，按其各交易时段使用当时有效的估计值。
#
# 这里每季度重拟合一次，而 GARCH 每月重拟合一次；原因在于计算成本，而非统计特性。每次重拟合都要为股票池中的每只股票运行一个四链采样器，采样器对每个观测值保留一个潜在状态；若按月重拟合，该成本就会增加到三倍，而估计的只是一个描述股票市场整体波动率、而非单家公司波动率的标量参数。校准窗口取滚动的一年，这也是本 notebook 中唯一滚动而非扩展的估计窗口——若使用扩展窗口，最后一次重拟合的成本将是第一次的五倍，同样只是为了估计一个标量参数。
#
# `refit_boundaries` 执行的计划计算与 `walk_forward_feature` 内部为 GARCH 执行的计算相同；此处直接调用它，因为被拟合的对象并不是随后应用该模型的那些序列之一。


# %%
def sigma_eta_schedule(
    calendar: list[date],
    burnin: int,
    refit_every: int,
    calibration_window: int,
    freeze_after: int | None,
) -> list[dict]:
    """在每次重拟合时估计 sigma_eta，并标明每个估计适用于哪些交易时段。"""
    schedule: list[dict] = []
    frozen: float | None = None
    frozen_from: date | None = None
    for fit_end, emit_end in refit_boundaries(len(calendar), burnin, refit_every):
        fit_end_date = calendar[fit_end - 1]
        if freeze_after is not None and fit_end > freeze_after:
            if frozen is None:
                continue
            schedule.append(
                {
                    "fit_end": frozen_from,
                    "emit_start": calendar[fit_end],
                    "emit_end": calendar[emit_end - 1],
                    "sigma_eta": frozen,
                    "pool_symbols": None,
                    "retried": None,
                    "frozen": True,
                }
            )
            continue
        window_start = calendar[max(0, fit_end - calibration_window)]
        pool = select_sv_pool(
            prices, reconciled_returns, returns_df, window_start, fit_end_date, SV_POOL_SIZE
        )
        print(f"\n--- sigma_eta through {fit_end_date}: {len(pool)} pool symbols ---")
        estimate, records = calibrate_sigma_eta(
            pool,
            segment_returns,
            window_start,
            fit_end_date,
            calibration_window=calibration_window,
            n_draws=SV_DRAWS,
            n_tune=SV_TUNE,
            n_chains=SV_CHAINS,
        )
        frozen, frozen_from = estimate, fit_end_date
        schedule.append(
            {
                "fit_end": fit_end_date,
                "emit_start": calendar[fit_end],
                "emit_end": calendar[emit_end - 1],
                "sigma_eta": estimate,
                "pool_symbols": len(pool),
                "retried": sum(record["retried"] for record in records),
                "frozen": False,
            }
        )
    return schedule


# %% [markdown]
# 有了计划后，就按区块对每个区段进行滤波。滤波器从区段的首个可用收益开始，而不是从区块起点开始，因为粒子群需要经过一段观测才能集中到有用的范围；每个区块只保留该区块自身交易时段的结果，并丢弃前期运行结果。
#
# 每个区块都从区段的首个收益重新运行滤波器，这使某个交易时段的数值始终是在同一个 $\sigma_\eta$ 下、由该时段自身过去数据决定，而不是跨参数变化拼接出的路径。随机种子根据区段身份推导，因此各区块共享的前缀完全相同，只有尾部会变化。


# %%
def filter_sv_segment(
    ret_series: pd.Series,
    schedule: list[dict],
    symbol: str,
    sec_id: int,
) -> pd.Series:
    """对一个区段进行粒子滤波，每个区块使用其交易时段当时有效的 sigma_eta。"""
    values = pd.Series(np.nan, index=ret_series.index, dtype=float)
    for block in schedule:
        emit_start, emit_end = pd.Timestamp(block["emit_start"]), pd.Timestamp(block["emit_end"])
        prefix = ret_series[ret_series.index <= emit_end]
        if prefix.empty:
            continue
        path = particle_filter_sv(
            prefix.to_numpy(dtype=float),
            block["sigma_eta"],
            SV_N_PARTICLES,
            seed=stable_segment_seed(SEED, "sv-walk", symbol, sec_id),
        )
        block_rows = (prefix.index >= emit_start) & (prefix.index <= emit_end)
        values.loc[prefix.index[block_rows]] = path[block_rows]
    return values


# %%
sv_schedule = sigma_eta_schedule(
    _calendar,
    burnin=SV_BURNIN,
    refit_every=SV_REFIT_EVERY,
    calibration_window=SV_CALIBRATION_WINDOW,
    freeze_after=FREEZE_AFTER,
)
sv_calibration = pl.DataFrame(sv_schedule)
assert all(block["fit_end"] < block["emit_start"] for block in sv_schedule), (
    "a sigma_eta estimate speaks for a session it was fitted on"
)
print(
    f"\nsigma_eta refits: {sum(not b['frozen'] for b in sv_schedule)} estimated, "
    f"{sum(b['frozen'] for b in sv_schedule)} carried across the holdout"
)

# %%
sv_results = []
sv_short = 0
for (symbol, sec_id), ret_series in segment_returns.items():
    filtered = filter_sv_segment(ret_series, sv_schedule, symbol, sec_id).dropna()
    if filtered.empty:
        sv_short += 1
        continue
    sv_results.append(
        pl.DataFrame(
            {
                "timestamp": filtered.index.values,
                "symbol": symbol,
                "sec_id": sec_id,
                "sv_vol": filtered.values,
            }
        )
    )
print(f"Segments emitting an SV value: {len(sv_results)} of {len(segment_returns)}")
print(f"  Segments no block reaches: {sv_short}")

# %%
if not sv_results:
    raise RuntimeError("No stochastic-volatility filter produced a feature panel")
sv_df = pl.concat(sv_results).with_columns(pl.col("timestamp").cast(pl.Date))
validate_segment_feature_panel(sv_df, "sv_vol")
print(f"\nSV panel: {sv_df.height:,} rows, {sv_df['symbol'].n_unique()} symbols")
print(
    f"  Mean annualized volatility before the holdout: {before_holdout(sv_df)['sv_vol'].mean():.4f}"
)

# %% [markdown]
# <a id="d-fit-stability-across-refits"></a>
#
# ## D. 重拟合间的拟合稳定性
#
# 只有当估计值发生变化时，每月重拟合才值得付出相应成本；这也会带来风险：若估计值在相邻重拟合间大幅波动，那么同一列的含义会在单个折内部变化，而不是在折与折之间变化。这比旧设计更糟，也更难察觉。
#
# 按与此问题的直接相关程度，依次考察三项：优化器的收敛频率，它限定了这些结果能描述面板的多少部分；拟合参数是否会在相邻重拟合间变化；以及参数改变时特征值是否随之变化。最后一项才是真正重要、且不能由第二项回答的问题。

# %%
garch_fits = pl.DataFrame(garch_diagnostics).with_columns(
    pl.col("fit_end").cast(pl.Date), pl.col("emit_start").cast(pl.Date)
)
fit_summary = (
    garch_fits.group_by(pl.col("fit_end").dt.year().alias("year"))
    .agg(
        pl.len().alias("fits_attempted"),
        pl.col("converged").sum().alias("converged"),
        pl.col("retried").sum().alias("retried"),
        pl.col("persistence").median().alias("median_persistence"),
        pl.col("n_fit").median().cast(pl.Int64).alias("median_window_sessions"),
    )
    .sort("year")
)
fit_summary

# %% [markdown]
# <a id="figure-f3-do-the-fitted-parameters-move-as-the-window-grows"></a>
#
# ### 图 F3. 估计窗口变长时，拟合参数会变化吗？
#
# 值得关注的 GARCH 参数是**持久性** $\alpha + \gamma/2 + \beta$：今日方差延续到明日的比例。该值越低，波动率冲击衰减越快；当它趋近于 1 时，冲击将不再衰减；达到 1 时，模型所隐含的长期方差不再存在。虚线标出这一边界。
#
# 每个重拟合日历年绘制一个箱线图，纳入该年中所有已收敛区段的拟合持久性。估计窗口逐步扩展，因此样本后期的重拟合使用的历史比前期更长；更长的窗口包含更多不同波动率状态，而单一参数集只能通过提高持久性来吸收这些状态。这是重拟合计划的属性，而非年份本身的属性，因此上表在中位持久性旁列出了窗口长度中位数。

# %%
_persist = garch_fits.filter(pl.col("converged") & pl.col("persistence").is_not_null())
_years = sorted(_persist.filter(pl.col("fit_end") < HOLDOUT_START)["fit_end"].dt.year().unique())
_samples = [
    _persist.filter(pl.col("fit_end").dt.year() == y)["persistence"].to_list() for y in _years
]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.boxplot(_samples, tick_labels=[str(y) for y in _years], showfliers=False)
ax.axhline(1.0, color=COLORS["negative"], linestyle="--", linewidth=1)
ax.set(xlabel="Year the refit was made in", ylabel=r"Persistence $\alpha + \gamma/2 + \beta$")
add_message_title(
    ax,
    "A longer estimation window raises persistence and narrows its spread",
    subtitle=(
        "Fitted GARCH persistence per converged segment, one box per year of refits, before the "
        "holdout. Above the dashed line a shock would never decay"
    ),
)
show_with_alt(
    fig,
    "Box plot of fitted GARCH persistence, alpha plus gamma over two plus beta, with one box per "
    "calendar year in which refits were made, covering the years before the holdout. The boxes "
    "sit high on the scale with medians in the upper eighties to upper nineties, and the spread "
    "narrows from the earliest year to the latest as the expanding estimation window lengthens. "
    "A dashed red line at 1.0 marks where a volatility shock would never decay; the upper "
    "whiskers reach it in every year.",
)

# %% [markdown]
# 旧设计可以通过比较同一日期在两折中的数值来提出问题；现在每个日期只有一个数值，因此必须换一种问法。等价的指标是重拟合边界处的跳变幅度：比较参数被替换的交易时段前后某区段条件波动率的变化，与区块内普通单日变动的幅度。若重拟合没有带来变化，前者不会大于后者。
#
# 这种问法更直接。旧设计中相减的两个数值属于同一天，但使用了不同参数，因此比较结果只能视为折身份影响程度的上界。现在，这个差值真实存在于文件中：读取该列的人会在这个交易时段看到这一跳变。

# %%
# 按区段而非日历交易时段分类。`garch_walk_segment` 根据每个区段自身的观测安排重拟合计划，因此开始挂牌较晚或缺少某些交易时段的区段，其重拟合日期会不同于相邻区段；若按共享日历分类，就会把普通变动误当作重拟合、把重拟合误当作普通变动。仅标记已收敛拟合，因为被拒绝区块不会输出数值，也就没有可分类的变动。
_refit_marks = (
    garch_fits.filter(pl.col("converged"))
    .select(
        "symbol",
        "sec_id",
        pl.col("emit_start").cast(pl.Date).alias("timestamp"),
        pl.lit(True).alias("is_refit_session"),
    )
    .unique()
)


# 只有当两行属于该区段连续的两个交易时段时，变动才是单时段变动。`garch_df` 仅保留已输出行，因此被拒绝区块会造成最长达 `refit_every` 个时段的缺口；普通 `diff()` 会跨过缺口，将缺口后的首个数值与 22 个交易时段之前的数值比较，并将其计作重拟合跳变，把一个月累积的变动计入分子。区段自身的交易时段编号来自遍历所用的收益面板，因此检查基于区段实际拥有的交易时段，而非整个日历。
def one_session_moves(
    panel: pl.DataFrame,
    session_numbers: pl.DataFrame,
    refit_marks: pl.DataFrame,
) -> pl.DataFrame:
    """输出波动率的一交易时段绝对变动，并标记是否发生在重拟合时段。

    仅保留前驱行是该区段紧邻前一个交易时段的行，从而避免将被拒绝区块留下的缺口纳入比较。
    """
    return (
        panel.join(session_numbers, on=["timestamp", "symbol", "sec_id"], how="left")
        .sort(["symbol", "sec_id", "timestamp"])
        .with_columns(
            pl.col("garch_cond_vol").diff().abs().over(["symbol", "sec_id"]).alias("move"),
            pl.col("session_no").diff().over(["symbol", "sec_id"]).alias("session_gap"),
        )
        .join(refit_marks, on=["symbol", "sec_id", "timestamp"], how="left")
        .with_columns(pl.col("is_refit_session").fill_null(False))
        .drop_nulls("move")
        .filter(pl.col("session_gap") == 1)
    )


_session_numbers = returns_df.select(
    "timestamp",
    "symbol",
    "sec_id",
    pl.col("timestamp").rank("ordinal").over(["symbol", "sec_id"]).alias("session_no"),
)
_moves = one_session_moves(before_holdout(garch_df), _session_numbers, _refit_marks)
# 大约每 21 个交易时段才有一个时段采用新参数，因此若比率的样本集包含其余 20 个时段，就会拿一个总体与自身比较；无论重拟合情况如何，都会得到约 1.0。这里直接断言二者已分开，而非依赖上述构造逻辑。
assert 0 < _moves["is_refit_session"].sum() < _moves.height, (
    "the refit sessions are not a proper subset of the sessions carrying a value"
)
_at_refit = _moves.filter(pl.col("is_refit_session"))["move"]
_within = _moves.filter(~pl.col("is_refit_session"))["move"]
refit_jump = float(_at_refit.median())
ordinary_move = float(_within.median())
persistence_iqr = float(
    np.median(
        [np.subtract(*np.percentile(sample, [75, 25])) for sample in _samples if len(sample) > 1]
    )
)
print(f"Median move across a refit session:      {refit_jump:.4f} ({_at_refit.len():,} sessions)")
print(f"Median move on any other session:        {ordinary_move:.4f} ({_within.len():,} sessions)")
print(f"Ratio: {refit_jump / ordinary_move:.2f}x")
print(f"\nTypical within-year interquartile range of persistence: {persistence_iqr:.3f}")
print(f"Estimated sigma_eta by refit: {sv_calibration['sigma_eta'].round(4).to_list()}")

# %% [markdown] tags=["results"]
# 按上方单元格生成的顺序，解读三项结果。
#
# **限制该列的是覆盖率，而非收敛性。** 优化器几乎能在所有输入区块上收敛；面板覆盖范围受限，是因为只有一部分区段长度足够，能够进入拟合。应关注“预热期对该面板的代价”下方的两个百分比，其中第二项——带有数值的合格交易时段占比——决定读取 `garch_cond_vol` 的模型实际能看到多少横截面。
#
# **参数确实在变化，且方向符合重拟合计划的解释。** 随着重拟合推进到样本后期，中位持久性上升、分布范围收窄，因为估计窗口逐渐扩展，更长的窗口包含的状态多于单一参数集能够区分的数量。上表旁列出的窗口长度中位数，说明这是重拟合计划的属性，而非年份的属性。
#
# **特征值会在重拟合时变化，文件现在记录了这种变化。** 上方打印的比率比较了重拟合交易时段前后的跳变与区块内普通单日变动。旧设计中也存在同样且更大的差异，但它分布在不同折之间，而非不同交易时段之间：两折为同一天赋予不同数值，模型看到哪一个取决于选择该行的折。读取当前列时，每个交易时段只有一个数值，每次重拟合对应一次跳变，二者都清晰可见。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出
#
# 写出四列：两列是模型生成的波动率；另外两列分别是同一股票、同一日期的平值隐含波动率减去各模型预测值，即**方差风险溢价**，表示期权市场对未来一个月波动率的定价高于基于标的自身历史拟合的模型预期多少。正值表示卖出该跨式组合可获得溢价；它是否足以覆盖卖出成本，是本案例研究后续部分要回答的问题。
#
# 两个波动率列按区段和交易时段合并，报价面板按股票代码和日期合并。若模型覆盖某只股票的某个日期，但期权面板当天没有报价，就保留该行，并将两个溢价列置空，而不是删除该行：此处仍定义了波动率列，后续阶段可能会使用它们。
#
# GARCH 和 SV 列对每个区段并非从同一交易时段开始。GARCH 需要该区段先通过预热期；SV 则需要重拟合区块开启，而区块是在日历层面开启，并非逐区段开启。合并会保留任一模型生成的所有行，因此某个交易时段可能只有其中一个列有值。

# %%
temporal = (
    garch_df.join(
        sv_df.select(["timestamp", "symbol", "sec_id", "sv_vol"]),
        on=["timestamp", "symbol", "sec_id"],
        how="full",
        coalesce=True,
    )
    .join(prices.select(["timestamp", "symbol", "iv_atm"]), on=["timestamp", "symbol"], how="left")
    .with_columns(
        (pl.col("iv_atm") - pl.col("garch_cond_vol")).alias("garch_vrp"),
        (pl.col("iv_atm") - pl.col("sv_vol")).alias("sv_vrp"),
    )
    .drop(["iv_atm", "sec_id"])
    # 截止到留出期的最后一个交易时段。遍历会覆盖每个区段的完整收益历史，而标的日线面板的历史数据超过评估窗口终点；按折键组织的旧设计受各折窗口限制，因此无需明确处理这一点。
    # 留出期之后的行描述的是本案例研究任何阶段都不评估的交易时段；如果特征制品的时间范围宽于读取它的时期，每个使用方都必须自行协调这一差异。
    .filter(pl.col("timestamp") <= pl.lit(date.fromisoformat(holdout_end)))
    .sort(["timestamp", "symbol"])
)
assert temporal["timestamp"].max() <= date.fromisoformat(holdout_end), (
    "the artifact reaches past the last session the holdout covers"
)

# %% [markdown]
# 下游 notebook 按列名和数据类型读取此文件，因此二者都在此固定，并在写入前检查。列名被悄悄更改，或数据类型从 32 位提升为 64 位，这类变化可能直到三本 notebook 之后才以连接结果出现空值的形式暴露。


# %%
MODEL_BASED_SCHEMA = {
    "timestamp": pl.Date,
    "symbol": pl.String,
    "garch_cond_vol": pl.Float64,
    "sv_vol": pl.Float64,
    "garch_vrp": pl.Float64,
    "sv_vrp": pl.Float64,
}


def validate_public_temporal_schema(frame: pl.DataFrame) -> None:
    """公共 schema、顺序或键发生偏移时，在写入前失败。"""
    if frame.columns != list(MODEL_BASED_SCHEMA):
        raise RuntimeError(f"Unexpected model_based columns: {frame.columns}")
    if dict(frame.schema) != MODEL_BASED_SCHEMA:
        raise RuntimeError(f"Unexpected model_based schema: {frame.schema}")
    duplicate_keys = int(frame.select(["timestamp", "symbol"]).is_duplicated().sum())
    if duplicate_keys:
        raise RuntimeError(f"Combined temporal panel contains {duplicate_keys} duplicate keys")


# %%
validate_public_temporal_schema(temporal)

feature_cols = [c for c in temporal.columns if c not in ("timestamp", "symbol")]
print(f"Columns written: {feature_cols}")

per_year = (
    temporal.group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg(
        pl.len().alias("rows"),
        pl.col("symbol").n_unique().alias("symbols"),
    )
    .join(
        # 某列没有数值的频率属于数据度量，而非文件形状，因此与此处其他度量一样，在留出期之前计数。
        before_holdout(temporal)
        .group_by(pl.col("timestamp").dt.year().alias("year"))
        .agg(
            *[
                pl.col(c).null_count().alias(f"null_{c}")
                for c in ("garch_cond_vol", "sv_vol", "garch_vrp")
            ]
        ),
        on="year",
        how="left",
    )
    .sort("year")
)
per_year

# %% [markdown]
# 每年的行数和股票代码数描述写出数据的形状。三个空值计数属于度量值，因此在留出期之前计算。
#
# `null_garch_vrp` 统计溢价列没有数值的情况；当标的有交易、但跨式组合面板当天没有报价时，就会发生这种情况。现在两个波动率列也可能为空，而这是本 notebook 要揭示的变化，并非缺陷：区段必须先通过自身的预热期才会有 GARCH 数值；若始终未达到要求，则完全没有数值。按照逐折设计，每轮计算的每一行都有数值，因为每轮从折起点开始，参数此前已经读取过整个窗口——该列之所以完整，是因为它使用了自身未来的数据拟合。读取这些列的模型必须处理空值，但如何处理由后续阶段决定，本阶段不替它作出选择。
#
# <a id="e1-writing-the-file"></a>
#
# ### E.1 写出文件
#
# parquet 文件旁会写出一个小型 JSON 文件，记录 parquet 内容的哈希、行数、所含列和键，以及生成它的每项输入各自的哈希。因此，两次运行若产生不同数值，就会得到不同哈希；后续阶段可据此判断模型训练时使用的特征是否与当前磁盘上的特征一致。哈希针对内容而非文件字节计算，因此以不同的行顺序重新写入相同数值不会改变哈希。
#
# 此处按读取时的内容对跨式组合面板和标的日线数据计算哈希。`financial.parquet` 不会重新计算哈希：`03_financial_features` 已在其旁边写入哈希，沿用该哈希才能形成连续的溯源链。

# %%
record = write_model_based(
    temporal,
    FEATURES_DIR / "model_based.parquet",
    keys=["timestamp", "symbol"],
    feature_columns=feature_cols,
    time_column="timestamp",
    # 不含折列：两个波动率模型都基于覆盖整个面板的重拟合计划，因此仅凭键即可标识一行。显式传入 None，而不依赖默认值，可确保 `expected_folds` 被拒绝，而不是被悄悄忽略。
    fold_column=None,
    written_by="case_studies/sp500_options/04_model_based_features.py",
    inputs={
        "features/financial.parquet": read_digest(FEATURES_DIR / "financial.parquet")["digest"],
        "load_sp500_options_straddles": value_digest(
            prices.select(["timestamp", "symbol", "iv_atm"])
        ),
        "load_sp500_daily_bars": value_digest(returns_df),
    },
    # 计划写入配套文件，因为它决定这些数值的含义。两次运行若只有 `refit_every` 不同，生成的同名列就会不同；若不记录计划，磁盘上的数据采用了哪个计划，就只能从 setup.yaml 的 Git 历史中追溯。
    metadata={
        "refit_schedule": {
            "garch": {
                "burnin": GARCH_BURNIN,
                "refit_every": GARCH_REFIT_EVERY,
                "window": "expanding",
            },
            "stochastic_volatility": {
                "burnin": SV_BURNIN,
                "refit_every": SV_REFIT_EVERY,
                "calibration_window": SV_CALIBRATION_WINDOW,
                "window": "rolling",
            },
            "frozen_from": str(_calendar[FREEZE_AFTER - 1]) if FREEZE_AFTER else None,
        },
        "garch_burnin_coverage": coverage,
    },
)
print(f"Wrote model_based.parquet: {temporal.height:,} rows, digest {record['digest']}")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 无论这四列最终是否有用，都会将它们写入；在全部特征中决定模型使用哪些特征，是第 05 阶段的工作。本节只提出一个更窄的问题，因此放在生成这些列的模型旁边。仅考察验证日期：按其中一列对股票排序，是否也能按策略实际获得的收益排序？与第 03 阶段已写入的特征相比，排序效果是否更好？
#
# 度量指标是**信息系数**——在单日有报价的股票横截面中，计算特征与该日开仓头寸结果之间的秩相关。每个日期得到一个相关系数，由此形成待检验的序列。第 03 阶段的特征也在完全相同的行上执行同一流程，因此“增量”由图表展示，而非由文字宣称。留出期数据完全不参与。

# %%
label_col = _setup["labels"]["primary"]
primary_label_df = pl.read_parquet(LABELS_DIR / f"{label_col}.parquet")
print(f"Label: {label_col}, {primary_label_df.height:,} rows")

# %% [markdown]
# 仅限制在验证日期还不够，因为决定某行是否包含留出期信息的是头寸何时*结算*，而非何时开仓。验证窗口最后几周卖出的跨式组合可能到窗口结束后才到期；若到期日在留出期开始之后，那么无论头寸在哪天开仓，其结果都属于留出期观测。
#
# 因此，应按行使用每个跨式组合自身的日历到期天数进行截断，而不是从所有行中减去一个统一期限——合约存续期逐行不同，统一减去同一个期限对任何一行都不准确。下方的计数是核查结果，而非修正操作：分隔每折训练窗口与验证窗口的标签缓冲期，已经使最后一个验证窗口在留出期开始前足够早地结束；计算到期时间的目的在于确认这一点，而不是假定它成立。


# %%
def seal_incremental_label_endpoints(
    frame: pl.DataFrame, holdout_start_date: date
) -> tuple[pl.DataFrame, int, date | None]:
    """移除实际结算终点进入留出期的验证标签。"""
    if frame["dte_calendar"].null_count():
        raise RuntimeError("Incremental evaluation contains null dte_calendar")
    with_endpoint = frame.with_columns(
        (pl.col("timestamp") + pl.duration(days=pl.col("dte_calendar"))).alias("label_endpoint")
    )
    purged_rows = with_endpoint.filter(pl.col("label_endpoint") >= holdout_start_date).height
    retained = with_endpoint.filter(pl.col("label_endpoint") < holdout_start_date)
    return retained, purged_rows, retained["label_endpoint"].max()


# %% [markdown]
# 每折都提供自己的验证窗口。现在不再需要按计算轮次筛选——每个交易时段只有一个数值——因此这里筛选的是这些窗口的并集，而不是拼接各折的切片。当两折的验证窗口重叠时，重叠部分的交易时段只评分一次；逐折版本无法做到这一点。
#
# 留出期完全不参与。

# %%
_validation_windows = [(_fold["val_start"].date(), _fold["val_end"].date()) for _fold in cv_folds]
temporal_eval = temporal.filter(
    pl.any_horizontal(
        [
            pl.col("timestamp").is_between(_start, _end, closed="both")
            for _start, _end in _validation_windows
        ]
    )
)

eval_data = temporal_eval.join(
    primary_label_df.select(["timestamp", "symbol", label_col, "dte_calendar"]),
    on=["timestamp", "symbol"],
    how="inner",
)
eval_data, n_endpoint_purged_rows, max_retained_label_endpoint = seal_incremental_label_endpoints(
    eval_data,
    date.fromisoformat(holdout_start),
)
print(
    f"Validation rows scored: {eval_data.height:,} "
    f"({eval_data['symbol'].n_unique()} symbols)\n"
    f"Rows dropped because the position resolved inside the holdout: "
    f"{n_endpoint_purged_rows:,}\n"
    f"Latest date any retained position resolves on: {max_retained_label_endpoint}"
)

# %% [markdown]
# <a id="two-corrections-the-test-needs"></a>
#
# ### 检验所需的两项校正
#
# **重叠。** 该策略中相邻头寸会同时持有：本周五开仓的头寸到下周五新头寸开仓时仍未结束，二者的结算都受到相同市场变动影响。仅这一点就会使头寸结果相关，因此每日 IC 序列存在自相关；而普通标准误——它假设每天都是全新的证据——会过小。Newey–West 标准误通过向过去回看足够长的距离来吸收这种相关性；回看距离在此根据 `setup.yaml` 中的持有期设定，而非人为挑选。下表并列报告两种标准误，因此校正带来的变化可直接看到，而非仅靠文字宣称。
#
# **多重检验。** 四个特征针对同一个标签进行筛选。以常规显著性水平分别检验四项并报告其中通过的一项，即使实际上不存在可发现的结果，也会比该显著性水平所暗示的更频繁地得到发现。Benjamini–Hochberg 方法会根据每个 p 值所属检验家族的大小进行调整；发现数量由调整后的数值确定。未调整的 p 值仍保留在表中，因为它们反映各项单独估计的强度，但不用于作出发现判定。


# %%
def summarize_temporal_ic(temporal_ic: dict[str, dict]) -> tuple[pl.DataFrame, int]:
    """对整个检验家族应用 BH-FDR 校正并构建时序 IC 表。"""
    feature_names = list(temporal_ic)
    p_values = [float(temporal_ic[feature]["p_value"]) for feature in feature_names]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)
    summary = pl.DataFrame(
        {
            "feature": feature_names,
            "ic_mean": [temporal_ic[feature]["mean_ic"] for feature in feature_names],
            "naive_se": [temporal_ic[feature]["naive_se"] for feature in feature_names],
            "hac_se": [temporal_ic[feature]["hac_se"] for feature in feature_names],
            "hac_tstat": [temporal_ic[feature]["t_stat"] for feature in feature_names],
            "hac_pval": p_values,
            "fdr_pval": [float(value) for value in fdr_result["adjusted_p_values"]],
            "significant_fdr05": [bool(value) for value in fdr_result["rejected"]],
        }
    ).sort(pl.col("ic_mean").abs(), descending=True)
    return summary, int(fdr_result["n_rejected"])


# %% [markdown]
# 某个日期至少有 10 只股票获得报价时才计分。只有三四只股票的秩相关会受哪些股票恰好有跨式组合报价所左右；由这类日期构成的序列看似包含证据，实际却没有。
#
# `cross_sectional_ic_series` 返回按日期排序的序列，这一点比看起来更重要：`compute_ic_hac_stats` 将行顺序视为时间顺序，并不会排序；Polars 的 `group_by` 和 `partition_by` 也都不按键顺序返回分组。若直接把分组拼成的序列传入，序列相关校正就会基于日历的任意排列计算。

# %%
MIN_SYMBOLS_PER_DATE = 10


def compute_temporal_ic(frame: pl.DataFrame, features: list[str], target: str) -> dict[str, dict]:
    """对样本支持充分的每个特征计算经 HAC 校正的 IC 统计量。"""
    temporal_ic = {}
    for feature in features:
        ic_series = cross_sectional_ic_series(
            frame,
            frame,
            pred_col=feature,
            ret_col=target,
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=MIN_SYMBOLS_PER_DATE,
        ).drop_nulls("ic")
        if ic_series.height < 10:
            continue
        hac_stats = compute_ic_hac_stats(
            ic_series,
            ic_col="ic",
            label_horizon=LABEL_HORIZON_TRADING_DAYS,
        )
        required = [hac_stats.get(key, float("nan")) for key in ("mean_ic", "t_stat", "p_value")]
        if all(np.isfinite(value) for value in required):
            temporal_ic[feature] = hac_stats
    return temporal_ic


# %%
def evaluate_incremental_temporal_features(
    frame: pl.DataFrame, features: list[str], target: str
) -> tuple[pl.DataFrame, int]:
    """评估时序检验家族并返回经过 BH 校正的 IC 表。"""
    if len(frame) < 20:
        raise RuntimeError(f"Incremental evaluation has only {len(frame)} overlapping rows")
    temporal_ic = compute_temporal_ic(frame, features, target)
    if not temporal_ic:
        raise RuntimeError("No temporal feature had enough non-null observations for IC")
    summary, discoveries = summarize_temporal_ic(temporal_ic)
    print(f"Discoveries at q < 0.05: {discoveries} of {len(temporal_ic)} features")
    return summary, discoveries


# %%
ic_summary, n_temporal_discoveries_fdr05 = evaluate_incremental_temporal_features(
    eval_data, feature_cols, label_col
)
ic_summary

# %% [markdown]
# <a id="the-stage-03-features-on-the-same-rows"></a>
#
# ### 在相同行上评估第 03 阶段特征
#
# “增量”只有相对于基准才有意义，因此 `03_financial_features` 写入的特征会针对相同标签，在相同日期和股票上执行同一流程。该文件标记为头寸元数据而非特征的列——头寸估值所用的价格——会被排除，因为价格不是信号；纳入价格只会扩大基准范围，而没有人提议据此交易。

# %%
_metadata_cols = set(_setup["features"]["metadata"])
financial_cols = [
    c
    for c in features.columns
    if c not in {"timestamp", "symbol", "instrument_id"} | _metadata_cols
]
financial_panel = features.select(["timestamp", "symbol", *financial_cols])
if financial_panel.select(["timestamp", "symbol"]).is_duplicated().any():
    raise RuntimeError("financial.parquet carries more than one row per symbol and date")

financial_eval = eval_data.select(["timestamp", "symbol", label_col]).join(
    financial_panel, on=["timestamp", "symbol"], how="inner"
)
financial_ic = compute_temporal_ic(financial_eval, financial_cols, label_col)
if not financial_ic:
    raise RuntimeError("No stage-03 feature had enough support to score on the validation rows")
financial_abs_ic = np.abs([stats["mean_ic"] for stats in financial_ic.values()])
IC_BAND_PERCENTILE = 90
print(
    f"Stage-03 features scored on the same rows: {len(financial_ic)} of {len(financial_cols)}\n"
    f"Their absolute mean IC: median {np.median(financial_abs_ic):.4f}, "
    f"{IC_BAND_PERCENTILE}th percentile "
    f"{np.percentile(financial_abs_ic, IC_BAND_PERCENTILE):.4f}, "
    f"largest {financial_abs_ic.max():.4f}"
)

# %% [markdown]
# <a id="figure-f4-what-the-screen-found"></a>
#
# ### 图 F4. 筛选结果
#
# 上表完整列出了四个新列的结果，但表格不适合呈现这些信息：判断某项估计是否可与零区分，意味着要同时记住四个数值。将估计值及其区间绘出后，只需看区间是否跨过零。
#
# 灰色带表示第 03 阶段特征的分布范围：其中 90% 的特征绝对平均 IC 落在带内。某个新列若落在带内，就不比本案例研究已有特征更擅长单独排序，无论其自身 p 值如何。实心标记表示发现，空心标记表示未发现；判定依据是调整后的 $q$ 值，而非原始 p 值：图中同时检验四个特征时，原始 p 值较小还不足以构成发现。

# %%
_ic_ordered = ic_summary.sort("ic_mean")
fig, ax = plt.subplots(figsize=(8, 3.2))
_y = np.arange(_ic_ordered.height)
_band = float(np.percentile(financial_abs_ic, IC_BAND_PERCENTILE))
ax.axvspan(-_band, _band, color=COLORS["silver_muted"], alpha=0.35, zorder=0)
ax.errorbar(
    _ic_ordered["ic_mean"].to_numpy(),
    _y,
    xerr=1.96 * _ic_ordered["hac_se"].to_numpy(),
    fmt="none",
    ecolor=COLORS["neutral"],
    elinewidth=1.0,
    capsize=3,
)
ax.scatter(
    _ic_ordered["ic_mean"].to_numpy(),
    _y,
    s=45,
    facecolor=[
        COLORS["blue"] if significant else "white"
        for significant in _ic_ordered["significant_fdr05"].to_list()
    ],
    # 空心标记采用线条颜色描边，因此即使与基准带重叠，未发现项仍然清晰可见，不会融入其中。
    edgecolor=COLORS["blue"],
    linewidths=1.4,
    zorder=3,
)
ax.axvline(0.0, color=COLORS["negative"], linestyle="--", linewidth=1)
ax.set_yticks(_y)
ax.set_yticklabels(_ic_ordered["feature"].to_list())
ax.set(xlabel="Mean cross-sectional IC (95% Newey-West interval)")
add_message_title(
    ax,
    "An interval crossing zero is a column that did not rank the cross-section",
    subtitle=(
        f"Mean cross-sectional IC against {label_col} on validation dates; a filled marker is a "
        "discovery. The band holds nine in ten of the stage-03 features on the same rows"
    ),
)
show_with_alt(
    fig,
    "Dot-and-interval chart of the mean cross-sectional information coefficient against "
    f"{label_col} for the four model-based columns, each with a 95 percent Newey-West "
    "interval, ordered sv_vrp, garch_cond_vol, garch_vrp and sv_vol from top to bottom. Every "
    "point sits within about 0.01 of zero and every interval crosses the dashed zero rule, so "
    "no marker is filled and none of the four is a discovery. A shaded band from about -0.013 "
    "to +0.013 marks where nine in ten of the stage-03 features fall on the same rows, and all "
    "four markers sit inside it, so these columns do not separate themselves from the features "
    "already written.",
)

# %% [markdown] tags=["results"]
# 筛选使用了 **124,689** 条验证行，覆盖 **487** 只股票；没有任何行因头寸在留出期内结算而被删除——各折训练窗口与验证窗口之间的标签缓冲期，已使最后一个头寸于 **2020-12-11** 结算，与留出期相隔三周。
#
# **四列均未**通过检验家族阈值。它们中绝对平均 IC 最大的是粒子滤波波动率，数值为 **0.010**；其 Newey–West 标准误约为该值的两倍，因此估计值小于其周围的噪声。四列都落在第 03 阶段特征的九成覆盖带内，该带达到 **0.0128**；这些特征的绝对平均 IC 中位数为 **0.0074**，最大值为 **0.0349**。对于此标签和期限，两类单一特征对横截面的排序能力都较弱，这四列也不例外。
#
# 重叠校正的影响清晰可见：比较上表中的两列标准误即可。若忽略该校正，图中每个区间都会按该比率缩小；对于如此小的估计值，这将决定结果是报告为没有发现，还是报告为发现。

# %% [markdown]
# 本节能说明什么、不能说明什么。未能拒绝 IC 为零，并不等于证明 IC 为零：区间较宽，而且单独不具排序能力的列，仍可能包含模型与其他特征结合后会使用的信息。单特征筛选也不能最终判定增量价值——这需要分别评估包含和不包含这些列的模型，而本 notebook 和下一个 notebook 都没有进行这项消融。
#
# 本节确实说明了这四列与案例研究已有特征相比处于什么位置：在相同行上采用相同方法衡量；并说明生成这些特征时，任何参数都未见过其评分所针对的日期。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 是首个读取 `model_based.parquet` 的 notebook。它会将这四列与第 03 阶段特征一同筛选，并决定全部特征中哪些进入后续流程。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **拟合特征有两条信息路径需要关闭，而不是一条。** 条件集决定计算数值使用哪些观测；参数决定估计 theta 使用哪些观测。若关闭第一条而让第二条保持开放，就会产生一列：验证行具有因果性，训练行则没有；但从数值上无法区分二者。B 节的计划关闭了第二条路径，而阶梯图可用于核查这一点，比审计生成特征的代码成本更低。
#
# 2. **用重拟合计划而非交叉验证折来限定估计值。** 折会限定评分行的估计范围，却不会限定训练行的估计范围；同一交易时段在不同折中也会有不同含义。计划以相同方式限定每一行，因此制品可以为每个交易时段保存一个数值，完全不需要折列。
#
# 3. **向前计算所需的一切都应从训练窗口推导，包括通常由库代为计算的部分。** 把拟合结果交还给波动率库并要求它过滤更长序列时，库会悄悄从更长序列重新计算初始化值和裁剪边界。与一个没有明显症状的数据泄漏相比，明确写出递推所需的二十行代码更值得。
#
# 4. **描述市场而非单个资产特性的参数，应在每次重拟合时只估计一次，并由所有区段共享。** 这样一来，逐股票运行需耗费数分钟的采样器才足以负担；这也解释了为何逐股票模型每月重拟合一次，该参数却每季度重拟合一次。重拟合频率根据参数描述的对象及计算成本确定，并写在 `setup.yaml` 中，而不是隐藏在循环里。
#
# 5. **使用采样器返回的结果前，先检查它是否收敛。** 从始终未混合的链中得到的抽样，看起来与已混合链的抽样完全一样。此处由 R-hat、后验主体和尾部的有效样本量以及发散次数这四项决定是否通过；未通过就会停止运行，而非降低门槛。
#
# 6. **用实际交易结果检验特征，并根据头寸重叠情况校正检验。** 该策略中相邻头寸的大部分持有期重叠，因此未经校正的标准误会小得多；同时筛选多个特征时，决定是否构成发现的是检验家族校正，而非单项 p 值。
#
# <a id="known-limitations"></a>
#
# ### 已知限制
#
# - 粒子滤波器的输出是有限数量候选状态的期望值，因此本身带有蒙特卡洛噪声。1,000 个候选值可以让这种噪声远低于序列的日常变化，但无法将其消除；更换随机种子也会使序列略有不同。
# - 两个模型都只读取标的收益。它们都不读取期权波动率面，因此只有标的发生变动后，模型才能响应市场定价的变化——这正是两个溢价列旨在衡量的滞后，也是它们反应较慢的原因之一。
# - 区段只有在通过自身预热期后才会有波动率数值；若始终未达到 252 个收益观测，则完全不会有数值。这在该面板中并非罕见边缘情况：区段中位长度远短于整个日历；C.1 节的覆盖率报告衡量了该列的实际覆盖范围。旧设计之所以没有这一缺口，只是因为它使用每折的整个窗口拟合参数，再向过去生成该折的数值。
# - 溢价列还要求该日期存在跨式组合报价；没有报价时，溢价列为空。读取这些列的模型必须处理这一情况；如何处理由后续阶段决定，本阶段不替它作出选择。

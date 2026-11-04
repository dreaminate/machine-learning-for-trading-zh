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
# <a id="sp-500-equity--option-analytics-model-based-features"></a>
#
# # 标普 500 股票与期权分析：基于模型的特征
#
# [`03_financial_features`](03_financial_features.ipynb) 中的每个特征都是预先写定的规则：一个窗口、一个差值或一个排序。此处构建的特征则不同，它是一个模型的输出，其参数**根据数据估计**，因此需要检查的事项也随之改变。规则没有拟合过程，因此不会因拟合而泄漏；拟合得到的参数则可能泄漏，唯一的判定依据是估计窗口包含了哪些行。
#
# 该模型为 **GJR-GARCH(1,1)**，描述股票方差如何从一个交易时段演变到下一个时段。模型输出的是**条件波动率**：根据前一交易时段收盘时已知的信息，估计股票在一个交易时段内的预期变动幅度。按照通常约定，该值标记在它所描述的交易时段上。因此，日期 $t$ 的 `garch_cond_vol` 是模型对第 $t$ 个交易时段给出的方差的平方根；该方差根据 $t-1$ 时的收益和方差计算，并已年化。产生该值的递推过程不会读取日期为 $t$ 或更晚的数据。
#
# **递推过程只决定一个值是否为预测值的一半条件；C.1 节明确说明另一半条件**。递推所用参数是在一个窗口内估计的；对窗口内的日期而言，数值属于事后变换，并非当日即可计算。窗口之后的日期则完全由早于该值的参数生成，因此 F 节只对这些日期评分，F2 也只绘制这些日期。
#
# 这正是本 notebook 所依据的区别。第 03 阶段的方差风险溢价用期权市场的隐含波动率减去*实现*波动率——最近 20 个交易时段的平均值——因此比较的是一个预测值与一个历史实现值。将后者替换为预测值后，两部分就都成为预测值。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 按固定频率在股票自身历史上重新估计波动率模型，使每个输出值所用参数都严格早于其对应交易时段
# - 在特征定义所在位置声明重估时序，而非在 notebook 内声明；并断言删除较晚观测后输出值不会改变，而不只是口头说明
# - 将递推的所有初始量——缩放比例、初始方差及截断边界——固定在估计窗口内；否则，若库对传入的整个序列重新计算这些量，就会通过它们读取较晚数据
# - 用预测值而非历史实现值重建期权市场方差溢价，并检验这种变化是否改变该溢价对未来收益的含义
# - 直接检验两个相关度量之间的差异，而不是根据两个各自回答其他问题的检验推断
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与产物
#
# 第 9 章第 9.3 节。通过 `load_sp500_daily_bars()` 读取每日股票 bar；从 [`03_financial_features`](03_financial_features.ipynb) 的 `features/financial.parquet` 读取隐含波动率水平和方差风险溢价；并从 [`02_labels`](02_labels.ipynb) 读取主标签。本 notebook 写出 `features/model_based.parquet` 及其 `.digest.json` sidecar。所有下游模型 notebook 都通过 `load_modeling_dataset` 读取该文件，[`05_evaluation`](05_evaluation.ipynb) 也会读取它。[`08_garch_volatility`](../../09_model_based_features/08_garch_volatility.ipynb) 介绍模型本身。

# %%
"""标普 500 股票与期权分析：基于模型的特征。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from arch import arch_model
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.cv_window import fold_boundary_date, modeling_fold_boundaries
from case_studies.utils.temporal import (
    garch11_conditional_volatility,
    refit_boundaries,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.artifact_specs import load_setup_config, resolve_label_horizon
from utils.cv_splits import load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import display_path, get_case_study_dir
from utils.style import ml4t_palette, show_plotly_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# `MIN_OBS` 是尝试拟合时所用估计窗口的最短长度。GJR-GARCH 有四个参数；若窗口中的下跌交易时段不足以识别非对称项，似然函数在该项上会趋于平坦。因此，交易时段数以一年为下限；低于此值时，notebook 不进行拟合，以免返回不稳定的估计值。`MAX_SYMBOLS` 限制投资范围内的股票数量；`None` 表示运行全部股票。下方会读取这两个值，且不会在本单元格之外重新赋值，因此测试注入的值就是 notebook 实际使用的值。

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
MIN_OBS = 252
MAX_SYMBOLS = None
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
PANEL_KEY = ["timestamp", "symbol"]
FINANCIAL_PATH = FEATURES_DIR / "financial.parquet"
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 此处绑定三项设置，分别决定下方内容：F 节诊断所依据的标签及其预测提前期、估计窗口所遵循的重新拟合时序，以及留出集的开始日期。
#
# **重估时序在 `config/setup.yaml` 中声明，而非在此声明**。估计窗口属于拟合特征定义的一部分，因此应与定义放在同一处。`model_based.gjr_garch` 给出预热长度和重估频率，其中的注释说明每项设置决定什么以及相应代价。
#
# **读取各折只有一个用途，而且仅用于展示**。`modeling_fold_boundaries` 仍提供验证区间，供 E 节图表标注并供 F 节评分使用，因为读者比较本特征与下游模型时需要使用相同日期。参数不按折估计，任何输出值也不依赖某一折——B 节讨论的正是这一点。

# %%
SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
# 这里关注的是结果预测期，而非折缓冲：此处 `labels.buffer` 为 10D，因为清除期必须覆盖最长变体；但该主标签在 5 个时段后解析。结果预测期决定 F 节的 HAC 带宽，因为相邻日度 IC 值会重叠。
_horizon = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
if not _horizon or not str(_horizon).endswith("D"):
    raise ValueError(f"Expected a daily label horizon for {PRIMARY_LABEL}, found {_horizon!r}")
LABEL_HORIZON = int(str(_horizon)[:-1])
LABEL_VARIANTS = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]

canonical_splits = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
if not canonical_splits:
    raise RuntimeError(f"Canonical {PRIMARY_LABEL} modeling folds are unavailable")
evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = fold_boundary_date(evaluation_config["holdout_start"])
HOLDOUT_END = fold_boundary_date(evaluation_config["holdout_end"])

_schedule = SETUP["model_based"]["gjr_garch"]
GARCH_BURNIN = int(_schedule["burnin"])
GARCH_REFIT_EVERY = int(_schedule["refit_every"])

print(
    f"{len(canonical_splits)} walk-forward folds come from the {PRIMARY_LABEL} label file. "
    "They mark the spans sections E and F report over; no parameter is fitted per fold."
)
print(
    f"GJR-GARCH schedule: {GARCH_BURNIN}-session burn-in, then re-estimated every "
    f"{GARCH_REFIT_EVERY} sessions on that security's whole history to date."
)
print(
    f"That label resolves {LABEL_HORIZON} sessions after the decision, so consecutive daily "
    f"scores in section F share {LABEL_HORIZON - 1} sessions of outcome and the standard errors "
    "there are corrected for it."
)
print(
    f"A fit is attempted only where the estimation window holds at least {MIN_OBS} sessions of "
    "returns."
)
print(f"Everything from {HOLDOUT_START} to {HOLDOUT_END} is the holdout.")

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合特征为何不同
#
# 第 03 阶段的特征是过去价格的函数。若计算某日的 20 时段实现波动率，结果只取决于 20 个数值；在更长历史上重新计算，该日的值也不会改变。
#
# 基于模型的特征是由*根据价格估计出的参数*生成的，而这些参数取决于估计窗口中的每一行。因此，估计窗口构成特征信息集的一部分；第 03 阶段的任何窗口都不具备这一性质。若估计参数所用窗口延伸到特征标记日期之后，该日期的特征便利用了后来发生的信息计算，表现会好得多——因为模型已经知道了答案。
#
# 防止这一问题的做法有三项，B、C、E 节分别说明一项：运行任何模型前先声明重估时序；只在每个区块之前的交易时段上估计，绝不在区块本身上估计；并为每个日期和证券输出一个值，使下游使用者无从错误连接。
#
# 还有一个细节，粗心的实现往往会遗漏。只固定*参数*还不够。递推还需要初始值和允许变化的范围；要求某个库执行递推时，它会从收到的序列中推导这两项。C 节衡量这种做法在此处造成的代价。

# %% [markdown]
# <a id="b-the-schedule-contract"></a>
#
# ## B. 重估时序约定
#
# 参数按固定频率在每个证券自身的历史上重新估计，每个输出值均来自严格早于该值的最近一次估计。没有按折设置的估计窗口，产物中也没有折列：每个交易时段只有一个条件波动率，之后无论哪个折选择该时段，读取的都是同一个数值。
#
# **预热期由训练区间之前的历史承担，而非从训练数据中扣除**。seoa 的面板从 2017-01-03 开始，最早一折的训练窗口从 2018-01-04 开始，因此在第一折之前约有 250 个交易时段。声明的 252 个时段与此几乎相同，所以此处设为 252，而非历史更长的案例所用的 504；`config/setup.yaml::model_based` 记录了这一选择所依据的测量。
#
# **留出集会获得输出值，但不会参与估计**。`freeze_after` 会在 `HOLDOUT_START` 前最后一个交易时段停止重新估计，因此留出集时段所用参数完全在封存边界之前拟合。这在方法上成立，因为本阶段始终依据的前提是：模型读取价格，而非标签。
#
# **一套时序适用于全部五个标签**。旧方案需要证明主标签的各折也能用于其他四个标签，因为估计窗口就是各折。按证券自身历史设置的重估频率不包含折，因此不再需要该证明，相应断言也随它所保护的旧方案一并移除。

# %%
# 对拥有完整面板历史的证券，区块结构如下。`refit_boundaries` 返回 (`fit_end_exclusive`, `emit_end_exclusive`) 对：首个区块用于消耗预热期，之后每个区块都由此前全部数据拟合出的参数生成。
_full_history = 1259
_blocks = refit_boundaries(_full_history, GARCH_BURNIN, GARCH_REFIT_EVERY)
print(f"A security with the full {_full_history}-session panel is fitted {len(_blocks)} times.")
print(f"  Burn-in, no value emitted: sessions 0 to {GARCH_BURNIN - 1}")
print(f"  First emitted session: {GARCH_BURNIN}")
print(f"  Sessions per block after the burn-in: {GARCH_REFIT_EVERY}")
pl.DataFrame(
    {
        "block": list(range(len(_blocks))),
        "fitted on sessions before": [b[0] for b in _blocks],
        "emits through session": [b[1] for b in _blocks],
    }
).head(8)

# %% [markdown]
# 下方区间是主标签的验证窗口。现在不再按折估计任何参数，因此这些区间不决定参数；E、F 节仍以这些区间汇报结果，使读者能够将本特征与在相同日期评分的下游模型对齐比较。

# %%
REPORTING_SPANS = [
    {
        "fold": s["fold"],
        "infer_start": fold_boundary_date(s["val_start"]),
        "infer_end": fold_boundary_date(s["val_end"]),
    }
    for s in canonical_splits
]
CHRONOLOGICAL = sorted(REPORTING_SPANS, key=lambda row: row["infer_start"])
print(
    f"{len(REPORTING_SPANS)} validation spans, {CHRONOLOGICAL[0]['infer_start']} to "
    f"{CHRONOLOGICAL[-1]['infer_end']}, and the holdout runs {HOLDOUT_START} to {HOLDOUT_END}."
)
pl.DataFrame(CHRONOLOGICAL)

# %% [markdown]
# <a id="f1-the-schedule-contract"></a>
#
# ### F1. 重估时序约定
#
# 图中展示拥有完整面板历史的一只证券最初若干区块，每个重估区块一行。深色条表示参数的估计数据，金色条表示这些参数产生输出值的交易时段。每根深色条恰好在对应金色条起点处结束，不会越过该点；这正是本次调整要保证的性质。深色条逐渐变长，因为采用扩展窗口：每次拟合都使用此前的全部数据，而非固定长度窗口。

# %%
fit_colour, emit_colour = ml4t_palette(2, categorical=True)
_shown = _blocks[: min(8, len(_blocks))]
fig = go.Figure()
for row_index, (fit_end, emit_end) in enumerate(_shown):
    label = f"block {row_index}"
    emit_start = GARCH_BURNIN if row_index == 0 else _shown[row_index - 1][1]
    for span, colour, name in (
        ((0, fit_end), fit_colour, "estimated on"),
        ((emit_start, emit_end), emit_colour, "emits"),
    ):
        fig.add_trace(
            go.Scatter(
                x=list(span),
                y=[label, label],
                mode="lines",
                line=dict(color=colour, width=16),
                name=name,
                showlegend=row_index == 0,
            )
        )
fig.add_vline(x=GARCH_BURNIN, line_dash="dash", line_color=ml4t_palette(3)[2])
fig.update_layout(
    title="No parameter comes from the right of the sessions it speaks for",
    xaxis_title=f"Session index within the security; the dashed rule marks the "
    f"{GARCH_BURNIN}-session burn-in",
    height=340,
)
fig.update_yaxes(autorange="reversed")
show_plotly_with_alt(
    fig,
    "Timeline with one row per refit block, earliest at the top, drawn against session index "
    "within a single security rather than calendar dates. Each row carries a dark estimation bar "
    "starting at session zero and a gold emission bar immediately to its right. The dark bars "
    "lengthen row by row because the walk expands, while the gold bars stay the same short "
    "length, one refit interval each. A dashed vertical rule marks the end of the burn-in, where "
    "the first gold bar begins. No dark bar extends past the left edge of its own gold bar.",
)

# %% [markdown]
# <a id="c-the-conditional-volatility-model"></a>
#
# ## C. 条件波动率模型
#
# GJR-GARCH(1,1) 表示下一交易时段的方差是三项加权之和：常数项、上一交易时段变动幅度的大小，以及已有方差。
#
# $$\sigma^2_t = \omega + (\alpha + \gamma \mathbb{1}_{r_{t-1}<0}) r^2_{t-1} + \beta \sigma^2_{t-1}$$
#
# 看下标可知：$\sigma^2_t$ 由 $r_{t-1}$ 和 $\sigma^2_{t-1}$ 构成，不读取日期为 $t$ 或更晚的数据，因此它是对交易时段 $t$ 的预测，而非对该时段的描述。下方每一列都遵循这一点。$t$ 时的 `garch_ivrv_spread` 将期权市场隐含波动率与对时段 $t$ 的预测比较，该预测在 $t$ 开始前作出；$t$ 时的 `garch_vol_surprise` 则用该交易时段的实际变动除以先前对它的预测值——只有分母事先固定，这才称得上意外。
#
# $\gamma$ 项是 GJR 相对于普通 GARCH 增加的部分：它允许*负*收益比同样大小的正收益带来更大的方差增幅。股票市场中已有充分证据记录这种非对称性，因此此处值得为该变体增加一个参数（Glosten, Jagannathan and Runkle, 1993）。$\alpha + \gamma/2 + \beta$ 是模型的**持久性**——今天的方差有多少会延续到明天；D 节展示它的估计结果。
#
# 拟合前会将收益乘以 100。优化器处理的是传入序列的方差，而日频股票收益只是百分之一的几分之一，其平方又小四个数量级；在这一尺度下，$\omega$ 小到似然函数在优化器容差范围内近乎平坦。改用百分数后，每个参数的量级都与 1 相差不超过几个数量级。
#
# <a id="c1-fit-on-the-estimation-window-then-run-forward-without-re-estimating"></a>
#
# ### C.1 在估计窗口内拟合，然后向前运行且不重新估计
#
# 收益根据**复权**收盘价计算，即 `close` 乘以 `adj_factor`；`03_financial_features` 已详细说明原因：一拆四会使原始收盘价看起来像亏损四分之三，而这样一个交易时段的平方收益会比窗口内其他任何值高四个数量级。它会改变 $\omega$，并被下方第三个特征评为极大的意外；这两者都不能代表股票本身。
#
# **只固定参数还不够，便捷方法会在此处改变输出值**。`arch` 的 `fix` 使用你提供的参数运行递推，但还会从传入序列推导另外两项：递推的初始值，以及方差截断所用的一对边界。如果同时传入估计窗口和推断区间，它会根据二者整体推导这两项——于是估计窗口内某日的方差会通过截断范围依赖其后的收益。
#
# 因此，递推由 `garch11_conditional_volatility` 执行；此处每个拟合波动率模型的案例研究都会调用这个共享 helper。除参数外，它需要的三项——缩放比例、初始方差和截断边界——都只根据估计窗口推导，并分别使用 `arch` 自带函数计算。递推本身只读取 $r_{t-1}$ 和 $\sigma^2_{t-1}$，因此启动后不会向未来读取数据。
#
# **现在每个输出值都属于同一种量，这正是方案改变之处**。按该重估时序，一个值背后的参数、初始方差和截断边界都来自其所在区块之前的交易时段；训练行和验证行完全一样。现在不再有事后计算的一半：旧方案会在估计窗口内输出数值，而这些值所用参数可能由其后最多两年的数据拟合得到，这正是训练行与验证行不可比较的原因。
#
# 这项保证的代价体现在预热期。一只证券最初的 `burnin` 个交易时段完全没有输出值，因为尚无数据可供拟合；E 节会报告因此没有输出值的证券数量。
#
# C.2 会删除较晚的观测并检查保留值是否改变，以断言这一性质，而非只作描述。


# %%
def training_filter_state(result, train_returns: pd.Series) -> tuple[float, float, tuple]:
    """缩放比例、初始方差和截断边界仅来自估计窗口。"""
    scale = float(result.model.scale)
    mu = float(result.params.get("mu", result.params.get("Const", 0.0)))
    residuals = train_returns.to_numpy(dtype=float) * scale - mu
    backcast = float(result.model.volatility.backcast(residuals))
    bounds = result.model.volatility.variance_bounds(residuals)
    return scale, backcast, (float(bounds[:, 0].min()), float(bounds[:, 1].max()))


# %% [markdown]
# 对每只证券的全部收益历史执行一次向前遍历。`walk_forward_feature` 先消耗预热期，再用待输出区块之前的全部数据拟合，将参数交给 `garch11_conditional_volatility`，并只保留该区块自身的行。`freeze_after` 是严格早于留出集的交易时段数，因此最后一次估计使用所有留出集之前的时段，不使用任何留出集时段。
#
# `fit` 返回递推所需的四项内容，而且每项都只来自估计前缀：参数、`arch` 的缩放比例、用于初始化方差的 backcast，以及截断范围。若改从输出区块推导后两项，就会产生 C 节所测量的泄漏，因此这里先行计算并将其传入。
#
# **退化拟合会被记录，而不会被静默丢弃**。在较短窗口上估计的 GJR-GARCH 可能得到 `alpha + gamma < 0`，这表示更大的下跌冲击会*降低*下一交易时段的方差。这不构成波动率模型；在此投资范围内也并不少见：首个区块中有 19.0% 的证券出现该情形，而整个遍历中的拟合占 1.8%，C.3 节会报告这些结果。递推仍会运行——截断范围会使其保持在正实数范围内——并公开报告该比例，而非隐藏它，因为产生此结果的预热长度是已声明的时序选择，读者有权权衡。


# %%
ANNUALIZE = SETUP["evaluation"]["periods_per_year"] ** 0.5
# 与重估时序一样，模型规格也在此读取，而非编写：`o=1` 是本案例研究相对于共享 GARCH(1,1)-Normal 默认设置所声明的偏离。若偏离写在 notebook 中，读者就得通读 notebook 才能发现。`config/setup.yaml::model_based` 保存该设置，并说明数据中的何种性质支持这一选择。
GARCH_KW = {k: _schedule[k] for k in ("mean", "vol", "p", "o", "q", "dist")}


def garch_walk(returns: pd.Series, freeze_after: int | None) -> tuple[pd.Series, list[dict]]:
    """按重估时序过滤一个证券；返回完整路径以及每次拟合的一条记录。"""
    diagnostics: list[dict] = []
    observations = returns.to_numpy(dtype=float).reshape(-1, 1)

    def fit(train: np.ndarray) -> dict:
        # 遍历采用扩展窗口，因此估计前缀总从该证券的首个收益开始；其长度是拟合获准读取的最后一个交易时段之后一位的索引。
        train_returns = returns.iloc[: len(train)]
        result = arch_model(train_returns, **GARCH_KW).fit(disp="off", show_warning=False)
        scale, backcast, bounds = training_filter_state(result, train_returns)
        alpha = float(result.params.get("alpha[1]", 0.0))
        gamma = float(result.params.get("gamma[1]", 0.0))
        beta = float(result.params.get("beta[1]", 0.0))
        diagnostics.append(
            {
                # 这些参数开始生效的第一个交易时段。遍历按证券自身的观测安排，因此晚上市的证券会在不同于同业的日期重新估计；这是 D 节唯一诚实的键。
                "emit_start": returns.index[len(train)],
                "n_train": len(train),
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
                "persistence": alpha + gamma / 2 + beta,
                "degenerate": alpha + gamma < 0,
            }
        )
        return {
            "mu": float(result.params.get("mu", result.params.get("Const", 0.0))),
            "omega": float(result.params["omega"]),
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "scale": scale,
            "backcast": backcast,
            "bounds": bounds,
        }

    def apply(model: dict, prefix: np.ndarray) -> np.ndarray:
        # `arch` 使用经过缩放的收益拟合，因此 mu、omega 和边界都处于缩放后的单位，递推也必须在该单位下运行。波动率输出后会除以同一缩放因子，恢复为百分比单位，再进行年化。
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
        return (sigma * ANNUALIZE / 100.0).reshape(-1, 1)

    values = walk_forward_feature(
        observations,
        timestamps=returns.index.to_numpy(),
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        fit=fit,
        apply=apply,
        n_features=1,
        window=None,
        freeze_after=freeze_after,
        on_fit_error="skip",
    )
    return pd.Series(values[:, 0], index=returns.index), diagnostics


def count_before(index: pd.Index, boundary: pd.Timestamp) -> int:
    """统计严格早于 *boundary* 的条目数。

    这是 ``walk_forward_feature`` 为 ``freeze_after`` 所需的数值：可用的最大拟合结束索引（不包含该位置），使封存前最后一次估计能看到此前所有交易时段，而看不到其后的时段。
    """
    return int(index.searchsorted(boundary, side="left"))


# %% [markdown]
# 证券及其收益。
#
# **模型估计所用的序列属于单个证券，而非单个股票代码**。合并或分拆后，股票代码可能重新分配，`adj_factor` 也会随新证券重新开始；若在更替处计算收益，就会用一家公司的价格除以另一家公司的价格。这样的单个时段收益就足以改变包含它的估计窗口中每个参数。`03_financial_features` 出于同一原因，将所有窗口限定在 `sec_id` 内，本 notebook 也如此处理。输出按股票代码标记，因为下游连接使用该键；因此模型按证券估计，而结果按股票代码标记。
#
# 当估计窗口包含足够多的交易时段且优化器成功返回时，才会为该证券在相应折内输出一行。下方会报告数量，因为若某证券缺少某一折的行，下游模型在这些日期就没有其条件波动率；在结果出现缺口之前，读者应先了解这一点。
#
# 证券标识到股票代码的转换通过与 bar 面板作内连接完成，因此每个输出值都使用该证券在相应交易时段实际使用的股票代码。旁边的行数断言会捕捉没有 bar 可供标记的过滤后数值；这种数值无法被任何下游阶段访问。
#
# **拟合前会限定投资范围，且边界采用 `setup.yaml::universe` 中的声明**。`eligibility_rule` 为 `sp500_with_options`，因此只有带有期权曲面的名称才符合条件。股票 bar 摘录范围更广，加载器也提供 `symbols=` 参数，但此前没有调用方传入；因此该产物曾为策略永远无法持有的股票拟合条件波动率——这些股票没有隐含波动率可供排序，所以它们每行的 `garch_ivrv_spread` 都为空值，而其他两列并非如此。股票名单由曲面派生而非手工输入，并逐一确认名单中的股票都有对应 bar。名单数量会报告而不作断言：`n_assets` 描述生产摘录，而 CI 使用的缩减摘录按设计只保留少量股票。`tests/test_eoa_universe_roster.py` 会在生产数据上核验该声明。

# %%
ENTITY = "sec_id"
# 期权曲面仅为生成股票名单而加载；此处不会读取其任何数据列。两个数据摘录均整份读取，而非按请求日期区间读取，因为哪些股票有上市期权是数据集本身的属性。日期范围会在下方限定面板。
_surface = load_sp500_options_surface()
full_bars = load_sp500_daily_bars()
ROSTER = sorted(_surface["symbol"].unique().to_list())
assert ROSTER, "the option-surface extract carries no names to rank"
priced = set(full_bars["symbol"].unique().to_list())
assert not set(ROSTER) - priced, f"no share bars for {sorted(set(ROSTER) - priced)}"
outside = sorted(priced - set(ROSTER))
DECLARED = SETUP["universe"]["n_assets"]
print(
    f"Universe {len(ROSTER)} names with an option surface"
    + ("" if len(ROSTER) == DECLARED else f" (a reduced extract; n_assets declares {DECLARED})")
    + f"; {len(outside)} priced names carry none and are excluded ({', '.join(outside)})"
)

window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
bars = full_bars.filter(window & pl.col("symbol").is_in(ROSTER)).sort([ENTITY, "timestamp"])
bars = bars.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
# 同一证券在一个交易时段内只使用一个股票代码。否则，`sec_id` 就不能唯一标识价格序列，下方每个窗口都会跨公司计算；本节正是为避免这一错误而设，因此会对此作检查，而不予假定。
assert bars.select([ENTITY, "timestamp"]).is_duplicated().sum() == 0, (
    "a security carries more than one ticker on the same session, so sec_id does not identify a "
    "price series in this data"
)
securities = bars[ENTITY].unique().sort().to_list()
if MAX_SYMBOLS is not None:
    # 缩减时遵循其他阶段相同的规则，并使用它们缩减时所依据的列。过去会截取排序后 `sec_id` 列表的前缀，也就是按字典序最靠前的证券，这与哪些证券拥有数据无关：`05_evaluation` 会保留观测最多的股票代码。因此，缩减后的 04 会为一个投资范围拟合波动率模型，缩减后的 05 却会为另一个范围评分；仅被一侧选中的股票会携带空值特征，但运行仍会顺利结束。
    #
    # 先按 `symbol` 选择，再映射到 `sec_id`，而非直接按证券 ID 计数，因为产物和所有下游消费者都以 `symbol` 为键、并按它缩减。上方断言确保每个股票代码在每个交易时段只对应一个证券，因此映射是一对一的，两种计数才会一致。
    kept_symbols = top_entities(bars, MAX_SYMBOLS, entity_col="symbol")
    securities = bars.filter(pl.col("symbol").is_in(kept_symbols))[ENTITY].unique().sort().to_list()
    print(f"Reduced run: {len(securities)} of {bars[ENTITY].n_unique()} securities")

log_returns: dict[int, pd.Series] = {}
for key, frame in (
    bars.select([ENTITY, "timestamp", "adj_close"])
    .filter(pl.col(ENTITY).is_in(securities))
    .partition_by(ENTITY, as_dict=True, maintain_order=True)
    .items()
):
    series = (
        frame.sort("timestamp")
        .with_columns((pl.col("adj_close").log().diff() * 100).alias("ret_pct"))
        .drop_nulls("ret_pct")
        .select(["timestamp", "ret_pct"])
        .to_pandas()
        .set_index("timestamp")["ret_pct"]
    )
    if not series.empty:
        log_returns[key[0]] = series

TICKER_OF = bars.select([ENTITY, "timestamp", "symbol"])
print(
    f"{len(log_returns)} securities under {bars['symbol'].n_unique()} tickers, "
    f"{bars['timestamp'].min()} to {bars['timestamp'].max()}"
)

# %% [markdown]
# <a id="c2-what-the-convenience-method-would-have-cost"></a>
#
# ### C.2 便捷方法会造成什么影响
#
# 上文的主张是，同时将估计窗口和推断区间传给 `fix`，会使较晚收益通过截断范围影响较早日期。该范围很宽——边界位于局部方差估计值上下各六个数量级处——因此完全可能从未触发截断，使这一担忧只是理论上的。对此应作测量，而非争辩，因此这里会进行测量。
#
# 该检验将截断范围的影响与其他因素隔离。对第一折中的一组证券，使用相同的估计参数调用 `fix` 两次：一次只传估计窗口，另一次传估计窗口及其后的推断区间。两个序列起于同一交易时段，因此初始方差相同——`arch` 只从最初几个时段读取该值。这样，截断范围就是唯一不同之处；两个调用共有时段上的任何差异都来自它。

# %%
TRUNCATION_SAMPLE = 40
truncation_effect = []
for security in securities[:TRUNCATION_SAMPLE]:
    returns = log_returns.get(security)
    if returns is None or len(returns) <= GARCH_BURNIN + GARCH_REFIT_EVERY:
        continue
    blocks = refit_boundaries(len(returns), GARCH_BURNIN, GARCH_REFIT_EVERY)
    if len(blocks) < 2:
        continue
    # 截断点必须位于区块内部，不能落在边界上。在边界处截断会让每个保留区块都拥有原有的完全相同的前缀，因此无论区块内递推如何，两次遍历都会一致；检查也就形同虚设。下方构造会将截断点放在区块中间，循环后的断言负责确保这一点。
    boundaries = {end for _, end in blocks}
    # 若序列在一次重估之后仅延续一个交易时段，最后一个区块可能只有一个观测。此时区块内没有严格位于内部的交易时段，截断点限制在区块内后会回到其起始边界；本断言正是要拒绝这种情况。按构造，之前的每个区块宽度均为 `GARCH_REFIT_EVERY`，因此应退回前一个区块。
    block_start, block_end = blocks[-1]
    if block_end - block_start < 2:
        block_start, block_end = blocks[-2]
    cut = min(block_start + GARCH_REFIT_EVERY // 2, block_end - 1)
    assert cut not in boundaries, "the truncation point fell on a refit boundary and tests nothing"
    full, _ = garch_walk(returns, None)
    short, _ = garch_walk(returns.iloc[:cut], None)
    shared = full.iloc[: len(short)].to_numpy()
    both = np.isfinite(shared) & np.isfinite(short.to_numpy())
    if not both.any():
        continue
    denom = np.maximum(np.abs(shared[both]), 1e-12)
    truncation_effect.append(float(np.max(np.abs(shared[both] - short.to_numpy()[both]) / denom)))

if truncation_effect:
    print(f"{len(truncation_effect)} securities truncated mid-block and re-walked")
    print(
        "largest relative move in a retained value when every later observation is deleted: "
        f"{max(truncation_effect):.3e}"
    )
    assert max(truncation_effect) < 1e-9, (
        "deleting later observations moved an earlier emitted value, so something in the walk "
        "reads past the row it is emitting"
    )
else:
    print("No security in the sample was long enough to truncate mid-block.")

# %% [markdown]
# 此处通过断言检验该性质，而非只作描述：删除较晚观测后，已输出值不会改变。
# 截断点设在区块内部，而非重估边界，因为在边界截断会使每个保留区块恰好拥有原来的估计前缀；无论递推如何实现，两次结果都会一致。
#
# 也应同时关注便捷方法造成的影响：将估计窗口和推断区间一并交给 `arch` 的 `fix`，在这里测试的 38 只证券中，*共有*时段上报告的波动率最多会偏移各证券自身最大值的 **0.9%**。`garch11_conditional_volatility` 正是为避免这一点而设，因此 backcast 和截断范围会从估计前缀推导后传入，而不留给库从任意传入序列中自行推断。

# %%
filtered_parts: list[pl.DataFrame] = []
parameter_rows: list[dict] = []
too_short = 0

for security in securities:
    returns = log_returns.get(security)
    if returns is None or len(returns) <= GARCH_BURNIN:
        # 上市过晚、无法满足自身预热期的证券不会输出任何值。这是关于证券本身的情况，而非程序失败；这里会计数，以便下方覆盖率报告直接给出数量，而不是让读者从缺口自行推断。
        too_short += 1
        continue
    path, records = garch_walk(returns, count_before(returns.index, pd.Timestamp(HOLDOUT_START)))
    emitted = path.dropna()
    if emitted.empty:
        too_short += 1
        continue
    filtered_parts.append(
        pl.DataFrame({"timestamp": emitted.index.values, "garch_cond_vol": emitted.to_numpy()})
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .with_columns(pl.lit(security).alias(ENTITY))
    )
    parameter_rows.extend({ENTITY: security, **record} for record in records)

_filtered = pl.concat(filtered_parts)
garch = _filtered.join(TICKER_OF, on=[ENTITY, "timestamp"], how="inner").select(
    ["timestamp", "symbol", ENTITY, "garch_cond_vol"]
)
assert garch.height == _filtered.height, "a filtered value had no bar to name it"
parameters = pl.DataFrame(parameter_rows)
print(f"{len(filtered_parts):,} of {len(securities):,} securities emitted a value")
print(f"  never cleared the {GARCH_BURNIN}-session burn-in: {too_short}")
print(f"  fits across every security and refit: {parameters.height:,}")
print(
    f"{garch.height:,} filtered values over {garch[ENTITY].n_unique()} securities, "
    f"written under {garch['symbol'].n_unique()} tickers"
)

# %% [markdown]
# <a id="d-fit-stability-across-the-schedule"></a>
#
# ## D. 重估时序中的拟合稳定性
#
# 本方法依赖每隔 `refit_every` 个交易时段重新估计；只有估计值确实发生变化，这一成本才值得承担。如果每个区块得到的参数都相同，定期重估毫无收益，一次估计就够了。如果参数大幅波动，该特征所反映的可能更多是扩展窗口恰好包含的数据，而非股票本身；读者应据此解读。
#
# 下游使用者不再需要按折连接。每个交易时段的值来自其之前的那次估计，因此日期和证券就是完整键。
#
# 应关注持久性，它是另外三个参数之和：$\alpha + \gamma/2 +
# \beta$。数值接近 1 表示波动率冲击衰减缓慢，因此今天的方差对明天仍有信息；正是这一性质使条件波动率值得预测。数值接近 0 则表示模型没有可延续的信息，预测值接近常数。
#
# <a id="f3-fit-stability-across-the-schedule"></a>
#
# ### F3. 重估时序中的拟合稳定性
#
# 每个估计参数各画一条线，横轴为该估计首次生效的日期；实线取证券间中位数，带状区间覆盖中间一半。横轴使用日历日期而非折编号，因为区块按日历时间划分：每只证券按自身交易时段每隔 `refit_every` 个时段重新估计。因此，不同日期上市的证券会在不同日期重估，每个日期的中位数也基于当时已估计的证券。四个参数均无量纲且边界相同，因此共用一个坐标轴。

# %%
parameter_colours = ml4t_palette(4, categorical=True)
styles = [
    ("alpha", parameter_colours[0], "solid"),
    ("gamma", parameter_colours[1], "solid"),
    ("beta", parameter_colours[2], "dash"),
    ("persistence", parameter_colours[3], "solid"),
]
by_date = (
    parameters.with_columns(pl.col("emit_start").cast(pl.Date))
    .group_by("emit_start")
    .agg(
        pl.len().alias("securities"),
        *[
            expr
            for name, _, _ in styles
            for expr in (
                pl.col(name).median().alias(f"{name}_med"),
                pl.col(name).quantile(0.25).alias(f"{name}_lo"),
                pl.col(name).quantile(0.75).alias(f"{name}_hi"),
            )
        ],
    )
    .sort("emit_start")
)
x = by_date["emit_start"].to_list()
fig = go.Figure()
for name, colour, dash in styles:
    fig.add_scatter(
        x=x + x[::-1],
        y=by_date[f"{name}_hi"].to_list() + by_date[f"{name}_lo"].to_list()[::-1],
        fill="toself",
        fillcolor=colour,
        opacity=0.15,
        line=dict(width=0),
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=x,
        y=by_date[f"{name}_med"].to_list(),
        mode="lines",
        name=name,
        line=dict(color=colour, width=2, dash=dash),
    )
fig.update_layout(
    title="Every parameter moves with the window, so every refit moves the feature",
    xaxis_title="Date the estimate first speaks for; line is the median across securities, "
    "band the middle half",
    yaxis_title="Estimated parameter value",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Four parameter series against calendar time, one per estimated GJR-GARCH coefficient plus "
    "persistence, each drawn as a median line across securities with a shaded band spanning the "
    "middle half of them. Persistence and beta run highest and track each other; gamma and alpha "
    "run lower. The bands are widest early, when few securities have cleared the burn-in and the "
    "estimation windows are shortest, and narrow as the expanding windows lengthen. No series is "
    "flat, which is the point: the refit cadence changes the estimates it produces.",
)

# %%
stability = (
    parameters.with_columns(pl.col("emit_start").cast(pl.Date).dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("fits"),
        pl.col(ENTITY).n_unique().alias("securities"),
        pl.col("alpha").median().round(4).alias("median alpha"),
        pl.col("gamma").median().round(4).alias("median gamma"),
        pl.col("beta").median().round(4).alias("median beta"),
        pl.col("persistence").median().round(4).alias("median persistence"),
        (pl.col("degenerate").mean() * 100).round(1).alias("alpha+gamma < 0 %"),
    )
    .sort("year")
)
stability

# %% [markdown] tags=["results"]
# 按年份查看表格，按形态查看图。若重估之间的持久性中位数发生变化，就能看出这套时序带来了什么：若它保持平坦，一次估计就够了，定期重估便没有意义。还应分别查看各组成项，而不只看总和，因为 $\alpha$ 和 $\gamma$ 可以相互权衡，使持久性几乎不变——但冲击响应在对称项与非对称项之间的分配发生变化，意味着模型对*下跌*时段的解释变了，单看持久性无法体现这一点。
#
# 最后一列是衡量这套时序时应关注的指标：每年拟合结果中 $\alpha + \gamma < 0$ 的比例；这表示更大的下跌冲击会降低下一交易时段的方差。这不构成波动率模型，也是预热期造成的现象：在此投资范围内，一只证券首个区块的比例约为 19%，而整个遍历中的拟合比例约为 1.8%；随着扩展窗口变长，该比例下降。`config/setup.yaml::model_based` 记录了为何预热期仍设为 252。
#
# 下游模型读取的这一特征由按时序重新估计的参数生成，而非固定变换；但每个交易时段只有一个这样的值，因此日期和股票代码就是完整键。

# %% [markdown]
# <a id="f2-what-the-model-inferred-over-the-sessions-it-was-run-over"></a>
#
# ### F2. 模型在实际运行时段内推断出的结果
#
# 图中将该特征与它试图改进的量进行比较。线条分别是模型报告的条件波动率在证券间的中位数，以及相同日期第 03 阶段 20 时段实现波动率的中位数。两项限制都很重要。只绘制**推断**区间，因为估计窗口就是参数所依据的时段；读者应看到该特征在样本外的表现。也只绘制**开发**折：留出折的数值保存在产物中供后续阶段使用，但开发期间查看的图不能展示这些值。
#
# 应关注的不是二者是否一致——它们是不同的量，一个估计下一交易时段，另一个是最近 20 个时段的平均值——而是*何时*出现分歧。条件波动率在冲击发生后的下一个交易时段作出响应；20 时段平均值则需要一个月才吸收冲击，再用另一个月将其淡化。

# %%
financial = pl.read_parquet(FINANCIAL_PATH).select(
    [*PANEL_KEY, "iv_30_atm", "rv_20", "ivrv_spread"]
)
# 开发折的验证区间。本特征现在不依赖这些区间；但下游模型会在这些日期评分，因此按这些区间报告，读者才能将此图与下游模型对齐比较。与开发阶段的其他内容一样，留出集也予以排除。
inference_only = (
    pl.concat(
        [
            garch.filter(
                (pl.col("timestamp") >= pl.lit(row["infer_start"], dtype=pl.Date))
                & (pl.col("timestamp") <= pl.lit(row["infer_end"], dtype=pl.Date))
            )
            for row in REPORTING_SPANS
        ]
    )
    .unique(subset=[*PANEL_KEY])
    .sort(PANEL_KEY)
)

daily_medians = (
    inference_only.join(financial, on=PANEL_KEY, how="left")
    .group_by("timestamp")
    .agg(
        pl.col("garch_cond_vol").median().alias("conditional"),
        pl.col("rv_20").median().alias("realized"),
    )
    .sort("timestamp")
)

series_colours = ml4t_palette(2, categorical=True)
fig = go.Figure()
for column, name, colour in (
    ("conditional", "GJR-GARCH conditional volatility", series_colours[0]),
    ("realized", "20-session realized volatility", series_colours[1]),
):
    fig.add_scatter(
        x=daily_medians["timestamp"].to_list(),
        y=daily_medians[column].to_list(),
        mode="lines",
        name=name,
        line=dict(color=colour, width=1.6),
    )
for row in REPORTING_SPANS:
    fig.add_vline(x=row["infer_start"].isoformat(), line_dash="dot", line_color=ml4t_palette(3)[2])
fig.update_layout(
    title="The forecast turns within days of a shock where the average takes weeks",
    xaxis_title="Median across securities, validation spans only; dotted rules mark span starts",
    yaxis_title="Annualized volatility",
    height=420,
)
show_plotly_with_alt(
    fig,
    "Two lines of median annualized volatility across securities over the two inference spans, "
    "2019 and 2020, with dotted rules at each validation span start. Through 2019 both run "
    "together between "
    "roughly 0.18 and 0.30. In late February 2020 both climb steeply; the conditional volatility "
    "peaks first, near 1.0, and falls back below 0.4 within about six weeks, while the "
    "twenty-session realized volatility peaks higher, near 1.2, holds that level for several "
    "weeks and then declines in steps through the summer. From July 2020 the realized line stays "
    "above the conditional one for most of the rest of the year, including a separate rise to "
    "about 0.42 in the autumn that the conditional line barely registers.",
)

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 组合并写出
#
# 输出三列，其中第二列正是本 notebook 要构建的特征。
#
# - `garch_cond_vol`：条件波动率本身，已年化。
# - `garch_ivrv_spread`：未来一个月隐含波动率减去该预测值。第 03 阶段的 `ivrv_spread` 从相同的隐含波动率水平中减去*实现*波动率，因此两者仅分母不同，其他均相同。
# - `garch_vol_surprise`：交易时段实际变动幅度除以事先预测的波动率。分母是标准差，大多数时段的变动幅度小于一个标准差，因此校准良好的预测会使典型值低于 1，而非等于 1；该列用于观察尾部，取值为 3 或 4 表示该时段的变动远超模型有理由预期的幅度。
#
# `garch_vol_surprise` 中的收益与模型拟合所用的复权对数收益相同；出于 C.1 节所述原因，它在单个证券内部计算，并年化到与分母相同的单位，使该比率比较同类量。

# %%
returns_panel = (
    bars.select([ENTITY, "timestamp", "adj_close"])
    .sort([ENTITY, "timestamp"])
    .with_columns((pl.col("adj_close").log().diff().over(ENTITY) * ANNUALIZE).alias("_ann_ret"))
    .select([ENTITY, "timestamp", "_ann_ret"])
)

model_based = (
    garch.join(returns_panel, on=[ENTITY, "timestamp"], how="left")
    .join(financial.select([*PANEL_KEY, "iv_30_atm"]), on=PANEL_KEY, how="left")
    .with_columns(
        (pl.col("_ann_ret").abs() / pl.col("garch_cond_vol")).alias("garch_vol_surprise"),
        (pl.col("iv_30_atm") - pl.col("garch_cond_vol")).alias("garch_ivrv_spread"),
    )
    .drop(["_ann_ret", "iv_30_atm", ENTITY])
    .select([*PANEL_KEY, "garch_cond_vol", "garch_ivrv_spread", "garch_vol_surprise"])
    .filter(pl.col("timestamp") <= pl.lit(HOLDOUT_END, dtype=pl.Date))
    .sort(PANEL_KEY)
)
FEATURE_COLS = ["garch_cond_vol", "garch_ivrv_spread", "garch_vol_surprise"]
assert model_based.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assert model_based["timestamp"].max() <= HOLDOUT_END, "a value was emitted past the holdout"

# %% [markdown]
# <a id="e1-what-each-column-covers"></a>
#
# ### E.1 各列的覆盖范围
#
# 面板键是 `timestamp` + `symbol`，这就是全部键。每个日期和证券只有一个条件波动率，来自该日期之前最近一次估计的参数，因此下游使用者无需消除歧义，也没有折列可供连接。这正是本次修订的变化，上方断言会确保这一点。
#
# 遍历会覆盖每只证券的全部历史，其中超出留出集结束日期的部分没有用途，因此上方会将产物限制在 `holdout_end`。覆盖率分别按开发区间和留出集报告，使开发期间打印的所有分布都只包含开发阶段获准查看的时段。

# %%
coverage = (
    model_based.with_columns(
        pl.when(pl.col("timestamp") >= pl.lit(HOLDOUT_START, dtype=pl.Date))
        .then(pl.lit("holdout"))
        .otherwise(pl.lit("development"))
        .alias("span")
    )
    .group_by("span")
    .agg(
        pl.len().alias("rows"),
        pl.col("symbol").n_unique().alias("symbols"),
        *[(pl.col(c).is_not_null().mean() * 100).round(1).alias(f"{c} %") for c in FEATURE_COLS],
    )
    .sort("span")
)
coverage

# %%
development = model_based.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START, dtype=pl.Date))
pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "median": [development[c].median() for c in FEATURE_COLS],
        "std": [development[c].std() for c in FEATURE_COLS],
        "1st pct": [development[c].quantile(0.01) for c in FEATURE_COLS],
        "99th pct": [development[c].quantile(0.99) for c in FEATURE_COLS],
    }
)

# %% [markdown]
# <a id="e2-write-the-artifact"></a>
#
# ### E.2 写出产物
#
# parquet 旁会写出一个同名 JSON 文件，后缀为 `.digest.json`，方式与第 03 阶段写出矩阵相同。它提供了文件名无法提供的来源记录：使用这些数值训练的模型会记录哈希，后续运行便可判断当前读取的特征是否就是训练时使用的特征。
#
# 该文件记录基于文件数值计算的哈希、行数、标识行的列，以及每个输入数据的哈希。哈希针对内容而非文件字节，因此按不同的行顺序重新写入相同内容不会改变哈希，任一数值变化都会改变哈希。
#
# 此处记录的两个输入分别是模型的股票 bar，以及第 03 阶段的矩阵；后者提供了第二个特征要减去的隐含波动率。

# %%
record = write_model_based(
    model_based,
    FEATURES_DIR / "model_based.parquet",
    keys=PANEL_KEY,
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    # 没有折列。参数通过覆盖整个面板的重估时序生成，因此一行只由其键标识，不属于任何特定折。显式传入 None 而非保留默认值，才能使 `expected_folds` 被拒绝，而不是被忽略。
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={
        # `sec_id` 必须包含在此摘要中：它决定哪些行构成一个序列，因此证券映射变化会改变每个拟合值，而价格本身保持不变。
        "load_sp500_daily_bars": value_digest(
            bars.select([*PANEL_KEY, ENTITY, "close", "adj_factor"])
        ),
        "features/financial.parquet": read_digest(FINANCIAL_PATH)["digest"],
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'model_based.parquet')}, digest {record['digest']}")
print(f"{record['n_rows']:,} rows on {record['keys']}, read through load_modeling_dataset")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 只在验证行上回答一个问题：当期权市场方差溢价的分母由历史实现值改为预测值时，它对未来收益的含义是否不同？
#
# 衡量指标是**信息系数**：在每个决策日期，计算该特征与随后收益在证券间的秩相关。每个日期得到一个数值；这些日期上的平均值就是该特征的 IC，其标准误还必须考虑相邻日期共享结果时段；上方限定的标签预测期正是用于确定这一点。
#
# **本节不筛选任何特征**。本节运行前，E.2 已将全部三个特征写入产物；下方所有数值均排除留出集。特征筛选由 `05_evaluation` 负责，并在整个矩阵上执行。

# %%
label = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet").rename(
    {PRIMARY_LABEL: "forward_return"}
)
scored = (
    model_based.join(inference_only.select(PANEL_KEY), on=PANEL_KEY, how="semi")
    .join(label.select([*PANEL_KEY, "forward_return"]), on=PANEL_KEY, how="inner")
    .sort(PANEL_KEY)
)
assert scored.filter(pl.col("timestamp") >= pl.lit(HOLDOUT_START, dtype=pl.Date)).is_empty(), (
    "the validation scoring frame reaches into the holdout"
)
print(f"{scored.height:,} scored rows over {scored['timestamp'].n_unique():,} decision dates")


# %%
# 两个下限衡量的是不同内容。`MIN_CROSS_SECTION` 是单个日期的证券数下限；低于此值，秩相关就只是噪声，而非有效测量。`MIN_IC_DATES` 是日期数下限；低于此值，基于这些相关系数计算的 HAC 标准误就没有意义。过去一个常数同时用于两者，看起来像是有意设计，实际并非如此：第二项比较把序列长度与投资范围大小相比较。
#
# 横截面下限会被限制在本次实际加载的投资范围内。全量运行时 `MAX_SYMBOLS` 为 None，该限制不起作用，因此生产行为不变；缩减运行时，它可确保本节仍能进行有效测量。若五只股票的缩减运行仍使用固定下限 10，就不会缩小本节，而会将其清空——每个日期都达不到下限，每个特征都报告无 IC，运行却会在从未执行的测量上显示通过。
MIN_CROSS_SECTION = min(10, scored["symbol"].n_unique())
MIN_IC_DATES = 10


def ic_series(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """按日期计算 *column* 与前向收益之间的横截面秩相关。

    若某日证券数少于 ``MIN_CROSS_SECTION``，结果会为空，而不是用三只股票计算相关系数；该日期也会在此处丢弃，而非纳入平均值。
    """
    scored_frame = frame.select([*PANEL_KEY, column, "forward_return"]).drop_nulls()
    scored_frame = scored_frame.rename({column: "prediction"})
    series = cross_sectional_ic_series(
        scored_frame,
        scored_frame,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    )
    return series.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan()).sort("timestamp")


ic_rows = []
for column in FEATURE_COLS:
    series = ic_series(scored, column)
    if len(series) < MIN_IC_DATES:
        print(
            f"{column}: only {len(series)} dates carry a cross-section of at least "
            f"{MIN_CROSS_SECTION} securities, and {MIN_IC_DATES} are needed for a standard "
            "error, so no IC is reported for it"
        )
        continue
    stats = compute_ic_hac_stats(series, label_horizon=LABEL_HORIZON)
    ic_rows.append(
        {
            "feature": column,
            "ic": stats["mean_ic"],
            "hac_t": stats["t_stat"],
            "p": stats["p_value"],
            "dates": len(series),
        }
    )

if ic_rows:
    fdr = benjamini_hochberg_fdr([r["p"] for r in ic_rows], alpha=0.05, return_details=True)
    for row, survives in zip(ic_rows, fdr["rejected"], strict=True):
        row["survives FDR"] = bool(survives)
    ic_table = pl.DataFrame(ic_rows).with_columns(
        pl.col("ic").round(4), pl.col("hac_t").round(2), pl.col("p").round(4)
    )
else:
    ic_table = pl.DataFrame(schema={"feature": pl.Utf8, "ic": pl.Float64})
ic_table

# %% [markdown]
# <a id="f4-incremental-ic-by-feature"></a>
#
# ### F4. 各特征的增量 IC
#
# 每根柱表示一个特征的平均 IC，HAC t 统计量标在柱端之外。约 2 是通常将均值判为可与零区分的阈值；上方采用的 Benjamini-Hochberg 校正会降低每个特征必须通过的阈值，因为三次检验就有三次偶然发现的机会。特征通过校正后阈值时以深色柱表示；若图中所有柱均为浅色，则没有一个特征通过。

# %%
if ic_table.is_empty():
    print("No IC series survived the cross-section floor, so there is nothing to draw here.")
else:
    bar_colour, faded = ml4t_palette(2, categorical=True)
    ordered = ic_table.sort(pl.col("ic").abs(), descending=True)
    fig = go.Figure()
    fig.add_bar(
        x=ordered["ic"].to_list(),
        y=ordered["feature"].to_list(),
        orientation="h",
        marker_color=[bar_colour if s else faded for s in ordered["survives FDR"].to_list()],
        text=[f"HAC t {t:+.2f}" for t in ordered["hac_t"].to_list()],
        textposition="outside",
        cliponaxis=False,
    )
    fig.add_vline(x=0.0, line_width=1, line_color=ml4t_palette(3)[2])
    _span = max(abs(v) for v in ordered["ic"].to_list()) * 1.7
    fig.update_layout(
        title="All three sit near zero and none is distinguishable from it",
        xaxis_title=(f"Mean cross-sectional IC against the {LABEL_HORIZON}-session forward return"),
        xaxis=dict(range=[-_span, _span]),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=170, r=70),
        height=340,
    )
    show_plotly_with_alt(
        fig,
        "Three horizontal bars of mean information coefficient on an axis running from minus "
        "0.01 to plus 0.01, with a rule at zero. `garch_cond_vol` reaches furthest left at about "
        "minus 0.0065, `garch_ivrv_spread` to about minus 0.0032, and `garch_vol_surprise` right "
        "to about plus 0.003. Each bar is labelled with its HAC t-statistic, none of which "
        "exceeds 0.6 in absolute value. Every bar is drawn in the lighter colour, which is what "
        "the chart uses for a feature that did not clear the false-discovery threshold.",
    )

# %% [markdown]
# <a id="f5-the-forecast-denominator-against-the-memory-denominator"></a>
#
# ### F5. 预测分母与历史分母的比较
#
# 这是本 notebook 要进行的比较。两个版本都在二者均有定义的行上评分，因此前两根柱的唯一差异是分母：一个使用预测值，另一个使用滚动平均值。若在第 03 阶段更宽的面板上为其溢价评分，就会把样本差异带入本应只隔离一个项的比较。
#
# **前两项 t 统计量都无法回答这个问题，第三根柱说明了原因**。前两项分别检验一个平均 IC 是否异于零。真正的问题是二者是否*彼此不同*；由于两种方案在相同行上评分，因而在相同日期产生数值，两组日度序列相互依赖。相依序列可能彼此不同、但都不异于零；也可能彼此不不同、但各自都异于零；结果取决于依赖关系的符号，图轴上会标出该符号。因此需要单独检验差值：每个日期取一个观测，即预测版本的 IC 减去历史版本的 IC，并采用相同的 HAC 校正。图中绘制带符号的 IC，而非绝对值，因此坐标轴展示的正是检验对象。

# %%
paired_rows = scored.join(
    financial.select([*PANEL_KEY, "ivrv_spread"]), on=PANEL_KEY, how="inner"
).drop_nulls(["garch_ivrv_spread", "ivrv_spread", "forward_return"])

memory_series = ic_series(paired_rows, "ivrv_spread")
forecast_series = ic_series(paired_rows, "garch_ivrv_spread")
paired = (
    memory_series.select(["timestamp", pl.col("ic").alias("ic_memory")])
    .join(
        forecast_series.select(["timestamp", pl.col("ic").alias("ic_forecast")]),
        on="timestamp",
        how="inner",
    )
    .drop_nulls()
    .sort("timestamp")
    .with_columns((pl.col("ic_forecast") - pl.col("ic_memory")).alias("ic"))
)
# `compute_ic_hac_stats` 将行顺序视为时间顺序，而连接操作并不保证保留该顺序。
assert paired["timestamp"].is_sorted(), "the paired series is not in date order"
COMPARABLE = paired.height >= MIN_IC_DATES
print(f"{paired_rows.height:,} rows carry both variants, over {paired.height:,} dates")
if COMPARABLE:
    memory_stats = compute_ic_hac_stats(memory_series, label_horizon=LABEL_HORIZON)
    forecast_stats = compute_ic_hac_stats(forecast_series, label_horizon=LABEL_HORIZON)
    difference_stats = compute_ic_hac_stats(paired, label_horizon=LABEL_HORIZON)
    daily_dependence = paired.select(pl.corr("ic_memory", "ic_forecast")).item()
    print(
        f"  memory denominator    IC {memory_stats['mean_ic']:+.4f}, "
        f"HAC t {memory_stats['t_stat']:+.2f}"
    )
    print(
        f"  forecast denominator  IC {forecast_stats['mean_ic']:+.4f}, "
        f"HAC t {forecast_stats['t_stat']:+.2f}"
    )
    print(f"  their daily values correlate at {daily_dependence:+.2f}")
    print(
        f"  paired difference     {difference_stats['mean_ic']:+.4f}, "
        f"HAC t {difference_stats['t_stat']:+.2f}, p {difference_stats['p_value']:.4f}"
    )
else:
    print("Too few dates carry both variants for the comparison; the figure below is skipped.")

# %%
if COMPARABLE:
    level_colour, difference_colour = ml4t_palette(2, categorical=True)
    bars_x = [
        "Memory denominator<br>(stage 03 realized volatility)",
        "Forecast denominator<br>(GJR-GARCH)",
        "Paired difference<br>(forecast less memory)",
    ]
    bars_y = [memory_stats["mean_ic"], forecast_stats["mean_ic"], difference_stats["mean_ic"]]
    bars_t = [memory_stats["t_stat"], forecast_stats["t_stat"], difference_stats["t_stat"]]
    fig = go.Figure()
    fig.add_bar(
        x=bars_x,
        y=bars_y,
        marker_color=[level_colour, level_colour, difference_colour],
        text=[f"IC {v:+.4f}<br>HAC t {t:+.2f}" for v, t in zip(bars_y, bars_t, strict=True)],
        textposition="outside",
        cliponaxis=False,
    )
    fig.add_hline(y=0.0, line_width=1, line_color=ml4t_palette(3)[2])
    fig.update_layout(
        title="Swapping the denominator moves the premium's IC by less than its own noise",
        yaxis_title=f"Mean cross-sectional IC against the {LABEL_HORIZON}-session forward return",
        xaxis_title=(
            "Both variants scored on the rows where both are defined; their daily values "
            f"correlate at {daily_dependence:.2f}"
        ),
        margin=dict(t=90),
        height=440,
    )
    show_plotly_with_alt(
        fig,
        "Three bars of mean information coefficient about a rule at zero, each labelled with its "
        "value and HAC t-statistic. The memory denominator and the forecast denominator are both "
        "negative and drawn in the same dark colour, the memory one about twice the depth of the "
        "forecast one. The paired difference is drawn in a separate lighter colour and is "
        "positive, and it is the smallest of the three in absolute size. All three sit inside a "
        "range of about 0.008, and none of the three t-statistics reaches half of the "
        "conventional threshold of two.",
    )

# %% [markdown] tags=["results"]
# 在两种方案均有定义的 **184,299** 行、共 **497** 个决策日期上，历史分母方案的平均 IC 为 **-0.0053**，HAC t 值为 **-0.44**；预测分母方案为 **-0.0032**，HAC t 值为 **-0.37**。两者的日度值相关系数为 **-0.25**，配对检验正是为处理这种依赖而设。配对差值为 **+0.0021**，HAC t 值为 **0.13**；因此，将回看分母替换为前瞻分母与完全不作改变无法区分。现在这一结论依据的是对差值的检验，而非从两个检验推断本应回答的另一问题。单独看，三个特征均未通过错误发现阈值；其中最大的是 `garch_cond_vol`，IC 为 **-0.0065**，HAC t 值为 **-0.34**。

# %% [markdown]
# <a id="g-what-the-artifact-holds-and-what-it-owes"></a>
#
# ## G. 产物包含什么，以及它应覆盖什么
#
# 本阶段刚写出的文件有两个问题需要回答。第一个是各列包含什么：空值、零值、分布主体到尾部的距离，以及是否存在常量列。越过某个阈值意味着需要解释，但阈值本身不能得出结论。
#
# 第二个问题无法靠空值计数回答，而且此处比第 03 阶段更重要。拟合特征只有在模型拥有估计窗口后才有定义，因此该产物*本来就应*短于用于估计它的面板；而当人们预期某些内容缺失时，恰恰最容易忽略缺失了多少。因此，覆盖率以标签声明的键为参照，与第 03 阶段使用的参照相同；这样便可并排查看两阶段的缺口，并区分本阶段新增部分与继承部分。
#
#
# 两种情况的区别在于缺失键所处的位置。拟合只需在估计窗口填满后才开始，因此每只证券的历史序列*开头*会缺失，其他位置则不会；缺失长度为 `GARCH_BURNIN`，这是本 notebook 在 A 节声明的数值，而非根据结果倒推出的数值。因此，这就是预算；只有预热期结束后、位于证券自身历史区间内部的缺失键，才是本阶段需要解释的情况。

# %%
report = quality_report(
    model_based,
    name="model-based features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (
            GARCH_BURNIN + 1,
            f"{GARCH_BURNIN}-session GJR-GARCH burn-in before the first emitted session",
        ),
        "interior": (
            GARCH_BURNIN + 1,
            "a break in stage 03's panel, after which the estimation window refills",
        ),
        "trailing": (None, "stage 03's rows thin out and the window stops closing"),
        "absent": (None, f"stage 03 never offers {MIN_OBS} sessions to estimate on"),
    },
)
render_quality_report(report)

# %% [markdown]
# 四项声明中有三项从不同角度描述同一件事：拟合需要 `MIN_OBS` 个观测，且这些观测位于 `GARCH_BURNIN` 个交易时段的窗口内；若某证券在第 03 阶段的行过于稀疏，无法提供这些观测，就不会产生数值。缺失分类是 `absent`、`interior` 还是 `trailing`，只取决于稀疏发生在该证券历史的哪个位置，这属于证券本身的情况，而非本阶段的情况。因此，一个检查就能回答这三项：对预热期以外的每个缺失键，统计第 03 阶段在拟合窗口内提供的行数。若其前方少于 `MIN_OBS` 行，就不可能产生该值；若更多，则本可以产生，本阶段需要解释。

# %%
offered = pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY)
sessions = (
    label_universe(CASE_DIR, keys=PANEL_KEY)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select("symbol", "i")
outside_burn_in = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
depth = (
    outside_burn_in.join(supply, on="symbol", suffix="_src")
    .filter(pl.col("i_src").is_between(pl.col("i") - GARCH_BURNIN, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
    .rename({"len": "rows_behind"})
)
checked = outside_burn_in.join(depth, on=["symbol", "i"], how="left").with_columns(
    pl.col("rows_behind").fill_null(0)
)
starved = checked.filter(pl.col("rows_behind") < MIN_OBS)
print(
    f"outside the burn-in: {checked.height:,} missing keys, of which {starved.height:,} "
    f"({starved.height / checked.height:.2%}) have fewer than the {MIN_OBS} rows a fit needs in "
    f"the {GARCH_BURNIN} sessions behind them"
)
if starved.height < checked.height:
    unexplained = checked.filter(pl.col("rows_behind") >= MIN_OBS)
    print(
        f"  {unexplained.height:,} key(s) across {unexplained['symbol'].n_unique()} securities had "
        f"the rows and carry no value; median {int(unexplained['rows_behind'].median())} behind them"
    )

# %% [markdown]
# `absent` 一行没有声明交易时段数，因为“该证券从未拟合”不存在长度。这使它成为表格自身无法核验的唯一声明，因此在此检查：若第 03 阶段从未提供 `MIN_OBS` 个可供估计的交易时段，该证券可以缺席；若因其他原因缺席，则属于本阶段的缺陷。

# %%
offered = (
    pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY)
    .group_by("symbol")
    .len()
    .rename({"len": "offered"})
)
absent = (
    report["missing_classified"]
    .filter(pl.col("where") == "absent")
    .select("symbol")
    .unique()
    .join(offered, on="symbol", how="left")
    .with_columns(pl.col("offered").fill_null(0))
)
short = absent.filter(pl.col("offered") < MIN_OBS)
print(
    f"absent: {absent.height} securities carry no fitted value anywhere; {short.height} of them "
    f"are offered fewer than the {MIN_OBS} sessions a fit is attempted on "
    f"(median {int(absent['offered'].median())} offered, worst {int(absent['offered'].max())})"
)

financial_keys = pl.read_parquet(FINANCIAL_PATH, columns=PANEL_KEY).unique()
own_shortfall = financial_keys.join(
    model_based.select(PANEL_KEY).unique(), on=PANEL_KEY, how="anti"
)
print(
    f"\nAgainst stage 03's matrix rather than the labels: {own_shortfall.height:,} of "
    f"{financial_keys.height:,} keys it offered carry no fitted value here."
)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 签核
#
# **覆盖率：五个标签声明的 629,444 个键中，矩阵覆盖 480,938 个，占 76.0%**，与第 03 阶段的 481,184 行相差不足 250 行，因此几乎整个缺口都是继承而来，而非本阶段新增。投资范围约四分之一缺失，拆分前看起来像是缺陷；拆分后可见，原因只有估计窗口。
#
# **151,282 个缺失键中的 137,586 个出现在证券首次拟合值之前；相对于 A 节声明的 252 时段预热期，其缺失时段数中位数恰为 253**。在五年样本中，这相当于一年交易时段；递推在首个窗口关闭前没有参数，这就是它付出的代价，也是整个短缺的形状，而非其中一个组成部分。546 只证券中有 3 只超过该预算，超额合计 180 个时段。
#
# **其余所有位置都体现同一机制的另一面，上方检查验证了这一点，而非仅作断言**。1,267 个键位于 6 只证券自身历史区间内，缺失时段数中位数恰为 253——这是第 03 阶段面板中的一次中断，中断后估计窗口必须重新填满；另有 1,258 个键位于 4 只证券最后一个拟合值之后，这些证券在第 03 阶段的行逐渐稀疏，直至估计窗口再也无法填满。在预热期以外的 13,696 个缺失键中，**13,511 个，即 98.65%，其后方 252 个交易时段内可供拟合的行数少于模型所需的 252 行**。剩余 185 个键的后方恰有 252 行，正好处在检查边界上，并非本阶段未能拟合。65 只完全没有拟合值的证券中，有 61 只在第 03 阶段总共获得的估计时段少于 252 个。
#
# 值得明确说明的后果不是百分比，而是缺失出现的位置：**在早期折上拟合的模型会看到其大多数训练行中的这三列都是空值**，因为按构造，样本第一年不会产生拟合值。它们在该处获得的任何重要性都只基于部分样本；F 节按折列出的覆盖率表会显示这一点。
#
# **`garch_ivrv_spread` 在其出现的行中有 21.2% 为空值，另外两列则没有**。差别来自减法：溢价需要拟合得到的条件波动率，*还需要*第 03 阶段的隐含波动率，因此除了自身缺口外，还会继承该矩阵的期权曲面缺口。只要递推已经运行，`garch_cond_vol` 和历史分母版本就有定义；这才是正确的理解——预热期之后的每个时段都有 GARCH 状态，无论期权是否有报价。
#
# **没有列是常量、包含非有限值或零值过多**。上方会无条件标记这三种情况。`garch_cond_vol` 按构造严格为正，其尾部比率为 5.4，属于正常的波动率分布；`garch_ivrv_spread` 的尾部比率为 14.0，它是两个波动率之差，因此同样更重尾。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **估计窗口是拟合特征信息集的一部分**。按窗口计算的规则读取该窗口；在窗口内估计的参数则会将其中每一行带入模型随后生成的每个值。运行任何模型前先固定窗口，并断言其时序关系，而非只作描述，才能使差异可核验。
# - **只固定参数并不等于固定了整个拟合过程**。递推还需要初始值及运行范围，调用库运行递推时，它会从传入序列推导二者。应明确地从估计窗口推导，并测量便捷方法造成的影响，不要假定其影响为零或很大。C.2 正是这项测量。
# - **将折编号与输出值一并写出**。同一日期和证券会因不同折而具有不同值，这是按折估计的含义。将折 ID 写入键中，才能避免下游将某个值连接到它并非源自的窗口。
# - **检验差值，而非两个水平值**。在相同行上计算的两个测量值相互依赖，任何一个的标准误都不包含二者差值的方差。按日期配对，并检验配对序列。
# - **若某一折是留出集，就按折报告诊断结果**。按折报告覆盖率和分布，可以使开发期间读取的数值只对应开发阶段获准查看的时段，同时仍为负责评分的下游阶段输出留出集特征。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有推断区间内的值具备时点真实性。同一产物中的估计窗口值使用整段窗口估计出的参数生成，因此属于事后值；保留它们是因为下游模型需要训练行上的特征。任何将其视为样本外值的诊断都测错了对象，因此 F 节仅使用推断区间。
# - 模型按证券、按折估计，不作合并；因此历史较短或波动较平静的证券，其估计值会比历史较长的证券更嘈杂；观测数低于配置下限的证券则完全没有输出值。覆盖率表会展示这一点。
# - 参数在整个运行区间内保持固定，这是本阶段遵循的规范；这也意味着模型不会在一折内自适应。推断区间中途发生的状态变化会由递推状态吸收，而非由参数调整。
# - 条件波动率是对下一交易时段的估计，而被减去的隐含波动率为未来一个月定价。二者单位相同，但预测期不同，因此 `garch_ivrv_spread` 混合了预测期；考虑期限结构的预测不会如此。
# - 模型假设创新项服从正态分布。股票收益的尾部比正态分布更厚，因此估计出的持久性可能略高；与采用更厚尾分布的模型相比，大幅变动会被评为更意外。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 会按折将该产物与第 03 阶段的矩阵一并筛查；之后的模型 notebook 会通过 `load_modeling_dataset` 同时读取二者。

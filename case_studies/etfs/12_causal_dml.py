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
# <a id="etf-momentum-a-causal-estimate-not-a-forecast"></a>
#
# # ETF 动量：因果估计，而非预测
#
# 从 [`06_linear`](06_linear.ipynb) 到 [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 的所有模型都在回答同一个问题：
# 给定这只基金今天的特征，它将获得怎样的收益。本 notebook 要问的是另一个问题。跳过最近一期的动量——`skip_recent_6_1`，即跳过最近一个月、
# 计算六个月收益——是该特征矩阵中的一列。**如果两只其他方面都相同的基金只在这一列上不同，它们接下来 21 日的收益会相差多少？**
#
# 这不是预测模型所估计的内容，而两者之间的差别很重要。动量会随波动率和风险偏好周期变化，远期收益也会如此。用收益对动量做回归，会将所有这些
# 影响都吸收到动量系数中。双重机器学习会将它们分开：拟合一个以混杂因素为条件预测收益的灵活模型，再拟合另一个以同一组混杂因素为条件预测处理变量的
# 模型，并根据两个模型都无法解释的部分估计效应。剩下的就是混杂因素无法解释的动量与收益之间的关系。
#
# **混杂因素在 `config/setup.yaml` 中声明，而不在此处选择**：21 日和 126 日实现波动率、一个市场状态指标以及收益率曲线斜率。它们都会同时
# 影响处理变量和结果变量，因此属于混杂因素，而非控制变量。
#
# **学习目标**
#
# - 说明因果估计目标为模型规格增加了哪些预测规格不包含的内容。
# - 在拟合之前，从已解析的身份中读取分析样本、时间结构和反驳检验设计。
# - 对照 Driscoll-Kraay 标准误和分块置换 p 值，并说明两者不一致时应如何解读。
# - 说明为何因果结果行要与每个预测集分开登记，并且不用于模型选择。
#
# **书中参考**：第 15 章第 15.6 节（跨数据集因果证据）。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 提供处理变量和混杂因素，
# [`04_model_based_features`](04_model_based_features.ipynb) 提供面板其余部分，
# [`05_evaluation`](05_evaluation.ipynb) 提供本分析不得越过的留出边界。
#
# **写入内容**：在 `causal_runs` 中为主标签写入一行，包含效应估计值、Driscoll-Kraay 标准误、朴素比较值和反驳检验 p 值；其哈希身份由估计目标、
# 分析样本和反驳检验设计共同决定。[`13_model_analysis`](13_model_analysis.ipynb) 会将该行作为因果证据读取，并排除在预测模型比较之外。**它不参与选择**：
# 模型选择依据是 [`14_backtest`](14_backtest.ipynb) 中的验证集回测 Sharpe，因果估计值不是候选模型。

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# DML 在三项假设成立时估计因果效应，本 notebook 不检验其中任何一项：
#
# 1. **条件可忽略性**：处理变量与结果变量之间的每条后门路径都被已声明的混杂因素阻断；不存在同时驱动二者的未观测第三因素。
# 2. **重叠性**：给定混杂因素后，每只基金都有可能具有任意水平的处理变量。
# 3. **SUTVA**：一只基金的动量不会改变另一只基金的收益。
#
# 第 4 节的反驳检验提供的是关于估计器的间接证据，而非关于上述假设的证据。它考察在破坏处理变量的时间顺序后，估计结果是否仍然成立；伪造的估计结果
# 往往无法通过该检验——但通过检验并不等于这些假设成立。
#
# **研究设计的局限。**这是在固定 ETF 研究范围和已物化特征面板上进行的稳定性分析。`regime` 和 `yield_curve_slope` 使用最终版 FRED 数值，而非时点版本，
# 并按记录的特征时间戳使用。本分析不主张这些宏观观测在同一收盘时点已可获知。因此，结果仅适用于这一回顾性面板；本分析的用途也仅限于此。

# %%
"""解析、估计并登记 ETF 因果 DML 规格。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import ExecutionTier, causal_supersedes, open_study, primary_label
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
RANDOM_SEED = 42
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
# 执行层级由显式声明，而不根据是否设置缩减参数推断。此前推断层级会让缩减运行写入案例研究自己的产物目录，也就是生产路径。
# `WORKSPACE` 是另一项必要设置：预览运行没有其他写入位置。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 增加因果运行器的语义版本会改变本 notebook 的因果身份，登记写入也会因此拒绝同一标签的第二个当前身份。这里指定需要退役的身份：其 126 区块拟合的
# 反驳检验 p 值是根据原始安慰剂效应而非 t 统计量计算的。第 2 节会说明该比较的做法，以及为何区块长度需要单独考虑。
# 这个哈希来自已提交源码，因此对每位读者都不正确，因为读者被 git 忽略的 `run_log/` 中完全没有因果结果。`causal_supersedes` 会根据当前登记表解析该值，
# 并在没有待退役对象时不提供它，因此同一声明对两种情况都适用。改为通过运行时覆盖值传入则不行：来源门控要求实际执行的 notebook 是干净的已提交版本，
# 仅通过覆盖值传入的内容不会被写入来源记录。
# 本次运行将退役该身份：分块置换反驳检验现在比较 HAC t 统计量，而非原始效应，因此 `CAUSAL_RUNNER_VERSION` 及所有因果身份都发生变化。这里列出的行保存了根据
# 缩小后的安慰剂效应计算的 p 值；本次运行会取代它们而非修正它们，因为变化的是统计量，而非算术过程。以下信息于 2026-09-10 从各登记表中每个标签当前的规范身份读取。
SUPERSEDES_CAUSAL: str = "aa9ef9f7264a"

# %% [markdown]
# <a id="1-declaring-the-request"></a>
#
# ## 1. 声明请求
#
# 这里不声明估计目标的任何内容。处理变量、混杂因素和方法来自 `config/setup.yaml`；折数、安慰剂次数和随机种子来自共享的 `causal_dml` 配置。本单元声明的是
# 要对哪个标签估计效应，以及采用哪个执行层级。
#
# 非零的折数、样本数、标的数或安慰剂次数上限表示**预览**：这是一种缩减运行，写入临时工作区，并排除在规范证据之外。规范运行不能设置这些上限；
# 预览则必须逐项声明——否则，未设置 `max_samples` 的预览运行可能解析出完整样本，这与该层级的用途相反。

# %%
set_global_seeds(RANDOM_SEED)

tier = ExecutionTier(EXECUTION_TIER)
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)
label = LABEL or primary_label(study)

REDUCTION_PARAMETERS = {
    "max_symbols": MAX_SYMBOLS or None,
    "n_folds": CV_FOLDS or None,
    "max_samples": MAX_SAMPLES or None,
    "n_placebo": N_PLACEBO or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare its reductions")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")

request = study.causal(
    method="dml",
    label=label,
    config_name="dml",
    execution_tier=tier,
    preview_reductions=reductions,
    overrides={},
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, label, labels=[label], execution_tier=tier.value
    ),
)
print(f"{CASE_STUDY_ID}: causal DML on {label}, tier {tier.value}")

# %% [markdown]
# <a id="2-what-resolving-the-request-settles"></a>
#
# ## 2. 解析请求后确定的内容
#
# **解析**会查明声明中尚未确定的所有内容：加载标签和特征产物，检查处理变量及全部混杂因素是否存在，根据面板实际观测频率计算各折边界和禁运期，
# 并确定效应估计所基于的确切基金日期组合。解析过程不进行拟合，因此可以在投入任何计算成本前查看所有内容。
#
# 需要重点查看三项：
#
# - **估计目标。**结果变量、处理变量、混杂因素、结果变量对应的期限，以及 `holdout_endpoint_cutoff`——即留出集开始前结果已经完成的最后一个决策日期。
#   此日期之后的所有行都会被剔除。截止点是针对**每只基金**，根据该基金自身的观测数量计算，而非按日历时长倒推；因为在每周 5 个交易日的情况下，
#   21 日缓冲期约为 15 个交易日，若按日历日扣除，会使最后几行保留样本的收益在留出集期间才结束。
# - **时间控制。**交叉拟合按完整决策时间戳分组，而非按行分组，因此同一日期不会被拆到折边界两侧，横截面也得以保持完整。禁运期至少等于结果变量的期限，
#   这样训练折就不会包含验证行仍在累积的收益。
# - **反驳检验设计。**安慰剂检验在每只基金内部置换**连续区块**，而非逐行置换，因此会将处理变量的一部分序列相关性保留在零分布中，而非被打乱消除。
#   保留多少取决于区块长度；表格后的小节会讨论这一点——它决定该零分布是否能代表其表面含义。
#
# 所有内容都会纳入哈希身份，因此在不同样本、不同禁运期或不同安慰剂设计下得到的估计会登记在此结果旁边，而非覆盖它。

# %%
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]

print(f"Outcome:     {estimand['outcome']} over {estimand['outcome_horizon']}")
print(f"Treatment:   {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
print(f"Last admissible decision date: {estimand['holdout_endpoint_cutoff'][:10]}")
print(f"Identity:    {resolved.identity}")

# %%
_settled = pl.DataFrame(
    {
        "field": [
            "cross_fitting_folds",
            "embargo_periods",
            "fold_unit",
            "observation_cadence",
            "placebo_method",
            "placebo_block_size",
            "placebo_block_basis",
            "label_buffer_steps",
            "treatment_window_steps",
            "placebo_draws",
            "analysis_rows",
            "analysis_timestamps",
            "analysis_key_digest",
        ],
        "value": [
            str(computation["cv"]["n_folds"]),
            str(computation["cv"]["embargo_periods"]),
            computation["cv"]["fold_unit"],
            computation["refutation"]["observation_cadence"],
            computation["refutation"]["method"],
            str(computation["refutation"]["block_size"]),
            computation["refutation"]["block_size_basis"],
            str(computation["refutation"]["label_buffer_steps"]),
            str(computation["refutation"]["treatment_window_steps"]),
            str(computation["refutation"]["n_placebo"]),
            f"{computation['analysis_population']['n_rows']:,}",
            f"{computation['analysis_population']['n_timestamps']:,}",
            computation["analysis_population"]["key_digest"],
        ],
    }
)
# 完整显示每一行和每个值。polars 会省略超过十行的数据框中间部分——区块长度和决定其长度的尺度就在其中——也会截断超过默认宽度的值，而安慰剂方法名称就在这类值中。
with pl.Config(tbl_rows=_settled.height, fmt_str_lengths=60):
    print(_settled)

# %% [markdown]
# <a id="what-the-block-size-has-to-cover"></a>
#
# ### 区块长度需要覆盖什么
#
# 分块置换会在区块所覆盖的时长内保留序列相关性；这里有两个相关性来源。标签收益彼此重叠：21 日远期收益的相邻两行共享 21 天中的 20 天，
# 这正是 `label_buffer_steps` 衡量的内容。处理变量的重叠程度更高：`skip_recent_6_1` 等于 `close.shift(21) / close.shift(126) - 1`，
# 因此它读取 126 个交易日前的价格，相隔一个月的两个数值也远非独立。
#
# 区块覆盖两者中较长的时长，`placebo_block_basis` 会标明是哪一项决定了区块长度。这个字段并非装饰：区块长度相同、但依据不同尺度确定时，
# 零分布保留的内容也不同；如果只看数值，读者无法区分二者。
#
# **区块长度足以覆盖处理变量的时间窗口时，并非每行都能被移动。**如果某只基金的历史数据缺口短于两个区块，就没有可供置换的位置；因此这些行会保持
# 观测值原样，不会为零分布贡献变化。这样会使安慰剂分布比原本更窄，但方向是*保守的*——p 值会偏向 1，而非偏向 0；只要冻结比例不为零，运行就会发出警告。
# 这是较长区块带来的代价，而且方向正确：反驳检验拒绝不足只会使结论较弱，不会造成虚假结论。
#
# **两代之前登记的一个估计使用了两个尺度中较短的那个。**该估计将处理变量按 21 个观测一组进行置换，但处理变量的构造窗口为 126，
# 相当于对一列高度相关的数值进行近似独立的打乱。这会缩窄安慰剂分布，令经验 p 值显示的反驳程度超过证据所支持的程度。该估计被后续运行退役，而非修正——
# 拟合对于其声明的区块长度是有效的，错误在于区块长度选择；退役它的是本次运行所取代的那次运行，而非本次运行。
#
# **上方的 `SUPERSEDES_CAUSAL` 指定了这一后继身份**，也就是 126 区块拟合结果；本次运行退役它的原因不同：反驳检验现在比较 HAC t 统计量，而非原始效应。
# 对处理变量做区块置换会使其与控制变量脱离，因此其残差保留了几乎全部方差，而该方差是第二阶段效应的分母。每个安慰剂效应都除以一个大于观测结果分母的数值，
# 这缩窄了安慰剂分布，使反驳检验更容易被判定为通过。第 4 节会在了解此前两个零分布都过窄、且原因互不相关的情况下，解读当前诊断结果。

# %% [markdown]
# <a id="3-estimating-and-registering"></a>
#
# ## 3. 估计并登记
#
# `run()` 会根据上面的交叉拟合和禁运设置，拟合两个干扰变量模型；再根据残差估计效应、执行安慰剂抽样，并登记一行结果——**只有在**拟合返回有限效应值和有限
# 标准误之后才会登记。若处理变量或混杂因素缺失，或分析样本为空，流程会在写入任何内容前失败。
#
# 登记通过解析器自身的路径完成，而非使用便捷包装器，这不是风格选择。包装器写入的结果行没有 `identity_version`；`CausalResult.one` 解析所用的
# `current_causal_identities` 集合以及歧义检查，都会跳过这类行。这样的行虽然写入并存在表中，却无法回答任何问题。在本 notebook 改用该方式之前，它唯一的一行结果
# 就属于这种情况。
#
# **第二次运行本 notebook 不会进行拟合。**身份会根据输入重新推导，登记表中已有匹配的行，缓存会返回结果。因此，下方报告的所有内容都从已登记行中读回，
# 而非取自拟合的返回值：读者重跑本 notebook 时必须看到相同数值，而缓存命中的运行没有安慰剂抽样可供展示。
#
# `SUPERSEDES_CAUSAL` 指明本次运行要退役的因果身份。一个标签只会解析到一个当前身份，因此代码变更后的重新拟合会产生第二个身份；登记表会拒绝写入，
# 直到明确告知它要取代哪个身份。若没有对象要退役，就将其留空；尝试写入时产生的错误会给出应填写的哈希。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the registered causal result for {label} is incomplete")
# 比较的是纳入身份的计算规格，而非完整规格。`provenance` 会记录登记该行的运行所对应的提交，因此比较完整规格就等于断言此后没有任何提交；
# 这并非估计结果本身的性质。
if result.spec["computation"] != resolved.spec["computation"]:
    raise RuntimeError(f"the registered causal computation for {label} differs from the resolved")
if request.resolve().run().hash != result.hash:
    raise RuntimeError("re-resolving the same request changed its identity")

metrics = result.metrics
print(f"Registered causal identity: {result.hash}")

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 以下四个数值均从已登记行中读回。
#
# `naive_effect` 是将混杂因素以线性形式纳入、但未进行正交化时处理变量的系数。`dml_effect` 是在结果变量和处理变量都减去混杂因素的灵活模型预测值后得到的
# 同一数量。两者之差表示调整使估计值移动了多少；`confounding_bias_pct` 会对该差值归一化——以 DML 估计值为分母，因此当该估计值接近零时，百分比不稳定，
# 即使两个原始效应都很小，也可能超过整个估计值。应当阅读原始效应值。
#
# `dml_se_hac` 是 Driscoll-Kraay 标准误：它允许残差在同一日期的不同基金之间相关，也允许同一基金的残差随时间相关。这里两种相关性都很重要。面板中的每只 ETF
# 都受到同一市场影响，而彼此重叠的 21 日标签会使相邻残差在构造上相关，因此普通标准误会小得多。

# %% tags=["results"]
summary = pl.DataFrame(
    {
        "quantity": [
            "observations",
            "naive effect",
            "DML effect",
            "Driscoll-Kraay SE",
            "t statistic",
            "p-value (Driscoll-Kraay)",
            "confounding bias %",
            "refutation p (block permutation)",
            "successful placebo draws",
            "refutation class",
        ],
        "value": [
            f"{metrics['n_obs']:,}",
            f"{metrics['naive_effect']:+.4f}",
            f"{metrics['dml_effect']:+.4f}",
            f"{metrics['dml_se_hac']:.4f}",
            f"{metrics['dml_effect'] / metrics['dml_se_hac']:+.2f}",
            f"{metrics['p_value_hac']:.4f}",
            f"{metrics['confounding_bias_pct']:+.1f}",
            "not run" if metrics["refutation_p"] is None else f"{metrics['refutation_p']:.4f}",
            str(metrics["refutation_n_successful"]),
            str(metrics["refutation_class"]),
        ],
    }
)
summary

# %% [markdown]
# <a id="the-estimate-against-zero-and-against-the-unadjusted-one"></a>
#
# ### 估计值与零、以及未调整估计值的比较
#
# 该区间是基于 Driscoll-Kraay 标准误计算的常规双侧 95% 区间。朴素系数以一个点标出，因为没有为它登记可比较的标准误——它的作用是显示调整将估计值移动了
# 多远，而非用于检验。

# %%
effect = float(metrics["dml_effect"])
se = float(metrics["dml_se_hac"])
naive = float(metrics["naive_effect"])
low, high = effect - 1.96 * se, effect + 1.96 * se

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=[low, high],
        y=["DML", "DML"],
        mode="lines",
        line=dict(color=COLORS["blue"], width=4),
        name="95% Driscoll-Kraay interval",
    )
)
fig.add_trace(
    go.Scatter(
        x=[effect],
        y=["DML"],
        mode="markers",
        marker=dict(color=COLORS["blue"], size=12),
        name=f"DML effect ({effect:+.4f})",
    )
)
fig.add_trace(
    go.Scatter(
        x=[naive],
        y=["Naive OLS"],
        mode="markers",
        marker=dict(color=COLORS["neutral"], size=12, symbol="diamond"),
        name=f"Naive OLS ({naive:+.4f})",
    )
)
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["negative"])
fig.update_xaxes(title_text=f"Effect of {estimand['treatment']} on {estimand['outcome']}")
fig.update_layout(
    title=(
        "The adjusted effect's interval spans zero"
        if low < 0 < high
        else "The adjusted effect's interval excludes zero"
    ),
    height=340,
    width=800,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig,
    "Horizontal interval plot of the causal effect of skip-recent momentum on the 21-day forward "
    "return, with a dashed line at zero. Counted from the registered row: DML effect "
    f"{effect:+.4f} with a 95% Driscoll-Kraay interval from {low:+.4f} to {high:+.4f}, and the "
    f"unadjusted OLS coefficient at {naive:+.4f}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **这两种诊断在不同假设下回答同一个问题，并且现在都处理了相同的相关性结构。**Driscoll-Kraay 标准误允许残差在同一日期的不同基金之间相关，
# 以及同一基金的残差随时间相关；分块置换则会重现其区块长度能够覆盖的相关性。第 2 节的表格说明区块长度由哪个尺度决定：是处理变量的构造窗口，而非标签
# 期限——二者取较长者。此前该标签的某个估计使用了较短尺度，因此其安慰剂分布过窄、置换 p 值过小，两个诊断无法比较，当时唯一值得引用的是协方差估计值。此处
# 两者可以比较。
#
# **与标准误相比，估计值较小，说明数据无法定位该效应。**应阅读表中的两个原始效应值，而非偏差百分比：调整会移动估计值，移动幅度具有信息量；但只要区间仍覆盖零，
# 方向和大小就没有解释意义。
#
# **因果结果行不是模型候选项，也不能变成候选项。**它不包含预测集，不会进入任何模型群体，[`14_backtest`](14_backtest.ipynb) 也不会读取它。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它作为预测模型系列旁边的独立结果报告，并明确排除在模型排名之外，因为“哪个模型对横截面排序最好”与
#“这个特征是否会改变收益”是两个不同问题，用同一张表回答二者就等于两个都没有回答。
#
# **已知局限。**上面的三项识别假设无法检验，反驳检验也不涉及它们。混杂因素集合是预先声明而非通过发现得到的，因此如果存在未观测因素同时驱动动量和收益，
# 其影响就会留在估计值中，而这里没有任何方法能揭示它。宏观混杂因素使用的是最终版数据，而非时点版本。此外，分块置换只能保留其区块长度覆盖的相关性，
# 无法保留更细尺度的相关性；因此它提供的是关于序列结构的证据，而非混杂因素集合是否完整的证据。

# %% [markdown]
# **下一步**：[`13_model_analysis`](13_model_analysis.ipynb) 会汇总所有模型系列已发布的模型群体，将此因果结果行作为独立证据并列呈现，并说明
# [`14_backtest`](14_backtest.ipynb) 采用的选择规则。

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
# <a id="nasdaq-100-microstructure---order-flow-causal-dml-estimation"></a>
#
# # NASDAQ-100 微观结构 - 订单流：因果 DML 估计
#
# 带符号成交量占比是否会*导致*未来 15 分钟收益，还是观察到的价格冲击已可由价差和波动率解释？
# 本笔记本在一分钟观测网格上，对 NASDAQ-100 股票的 `signed_vol_share` 应用双重机器学习（DML）。
#
# DML 分两个阶段将处理效应与混杂因素分离。第一阶段用混杂因素预测结果，并用同一组混杂因素单独预测处理变量；
# 该阶段采用交叉拟合，避免任何观测参与对自身的预测。第二阶段将结果残差对处理变量残差回归，
# 由此衡量混杂因素无法解释的那部分处理变量。这一剩余部分正是因果主张所需的量。
#
# **处理变量**是带符号成交量占比：根据 Lee-Ready 规则，将成交价高于当时买卖报价中间价的交易归为买方发起交易后，
# 这些交易量占该 bar 总成交量的比例。**混杂因素**包括 bar 收盘时的相对买卖价差，用来代表交易该标的的成本；
# 五分钟实现波动率，用来代表当前噪声水平；以及截至当前向前回看一个月的累计收益，用来代表该 bar 所继承的较慢趋势。
#
# **学习目标**
#
# - 说明因果估计目标增加了预测型规格所不包含的什么信息。
# - 在拟合任何模型之前，从已解析身份中读出分析样本、时间结构和反证设计。
# - 解释为什么该面板的 embargo 和置换区块长度按标签期限而非 bar 设定，以及误读“period”会造成什么代价。
# - 将置换反证结果与参数化标准误对照阅读，并在二者不一致时说明应相信哪一个。
# - 说明为什么因果结果行要与每个预测集分开注册，以及它为何不参与选择。
#
# **书籍对应内容**：第 15 章第 15.6 节（跨数据集的因果证据）。
#
# **前置要求**：[`03_financial_features`](03_financial_features.ipynb) 提供处理变量和混杂因素，
# [`04_model_based_features`](04_model_based_features.ipynb) 提供面板的其余部分，
# [`05_evaluation`](05_evaluation.ipynb) 则确定本分析不得越过的留出边界。
#
# **写入内容**：在 `causal_runs` 中为主标签写入一行，记录估计值、Newey-West 标准误、朴素对照和反证 p 值；
# 该行使用由估计目标、分析样本和反证设计推导出的哈希身份。
# [`13_model_analysis`](13_model_analysis.ipynb) 将此行作为因果证据读取，并将其排除在预测比较之外。
# **本笔记本不进行选择**：模型选择依据是验证集回测 Sharpe，在 [`14_backtest`](14_backtest.ipynb) 中完成；因果估计不是候选项。

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# DML 在以下三个假设成立时估计因果效应；本笔记本不会检验其中任何一个：
#
# 1. **条件可忽略性**：处理变量与结果之间的每条后门路径都被已声明的混杂因素阻断；不存在同时驱动二者的未观测因素。
# 2. **重叠性**：给定混杂因素后，每个标的都可能具有任一水平的处理变量。
# 3. **SUTVA**：一只股票的订单流不会改变另一只股票的收益。
#
# 第 3 节的反证检验提供的是有关估计器的间接证据，而不是有关这些假设的证据。
# 它会打乱处理变量的时间对应关系，再检查估计值是否仍成立；虚假的估计通常经不起这一检验，但通过检验并不代表这些假设成立。

# %%
"""解析并估计 NASDAQ-100 微观结构因果 DML 规格，然后注册结果。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl

from case_studies.research import ExecutionTier, causal_supersedes, open_study, primary_label
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
RANDOM_SEED = 42
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
# 显式声明，而不是根据是否设置了缩减项来推断运行层级。此前推断层级会让缩减运行写入案例研究自己的产物目录，也就是正式运行使用的路径。
# WORKSPACE 是另一半配置：预览运行需要有单独的写入位置。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 本次运行要替换的因果身份（如有）。每个标签只会解析到一个当前身份，因此代码变化后重新拟合会产生第二个身份；
# 在告知注册表要替换哪一个之前，注册表会拒绝该结果。本案例研究尚未注册因果运行，因此没有可替换的记录，声明留空即可；
# 首次重新拟合时抛出的错误会指出应填入此处的哈希。`causal_supersedes` 会根据当前注册表解析该值；
# 如果没有可替换的记录，就不传入该值。因此，对于 git 忽略的 `run_log/` 中完全没有因果结果的读者，同一声明也适用。
SUPERSEDES_CAUSAL: str = ""

# %% [markdown]
# <a id="1-declaring-the-request"></a>
#
# ## 1. 声明请求
#
# 此处不定义估计目标。处理变量、混杂因素和方法来自 `config/setup.yaml`；验证折数量、安慰剂数量和随机种子来自共享的
# `causal_dml` 配置。此单元声明的是要估计哪个标签上的效应，以及使用哪种执行层级。
#
# 非零的验证折、样本、标的或安慰剂上限意味着这是一次**预览**：缩减后的运行会写入临时工作区，并排除在规范证据之外。
# 规范运行不能携带这些上限；预览必须逐项声明它们——否则，若预览没有设置 `max_samples`，解析时会使用完整样本总体，这与预览层级的目的相反。
#
# **规范运行不设上限；在这个面板上，这就是全部差别。** 本笔记本改造之前，会自行构造规格，并手动应用
# `max_samples: 50000`（来自 `case_studies/config/dml/dml.yaml`）——这大约只覆盖一分钟面板中约 115 个标的的一个交易日。
# `resolve_causal_request` 会有意忽略该键，因此下方的规范估计会使用所有符合条件的行。
# 结果应与此前手动设上限的估计有明显差异，而非只有舍入误差：在 `sp500_equity_option_analytics` 中，移除该上限使拟合样本从 37,240 行增至 376,871 行，并使点估计符号反转。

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
# **解析**会找出声明中尚未确定的所有内容：加载标签和特征产物，检查处理变量与每个混杂因素是否存在，
# 根据面板实际观测频率计算验证折边界和 embargo，并确定估计所覆盖的精确标的—时间戳组合。
# 解析不会进行拟合，因此无需承担计算成本即可查看这些内容。
#
# 其中有三项值得阅读；在这个面板上，前两项就是本笔记本讨论的核心。
#
# - **测量得到而非预先声明的观测频率。** `observation_cadence` 根据数据实际间隔得出，此处为一分钟。
#   `decision.bar_frequency` 在 `setup.yaml` 中为十五分钟，表示策略多久*采取一次行动*，而不是观测间隔。
#   若按决策频率计算 embargo 和置换区块长度，结果会是一个 period，而不是十五个；打印在表中的一个 period 看起来完全正常，却是错误的。
# - **按标签期限确定的时间控制项。** 标签向前看十五分钟，而面板每分钟观测一次，因此一行的结果会与后续十四行的结果重叠。
#   `embargo_periods` 是训练区块与其后的验证区块之间保留的间隔：若短于标签期限，训练区块末尾的行会在验证窗口内才得到结果，
#   拟合时就已经看到了部分评分数据。`holdout_endpoint_cutoff` 在留出边界处应用同一逻辑——最后一个允许的决策时点要比边界早一个标签期限，
#   因为时间戳刚好落在边界内的 bar，其结果会延伸到边界之外。
# - **反证设计。** `block_size` 表示安慰剂置换处理变量时，每次共同移动多少个连续决策时点；`block_size_basis` 则说明区块长度由何者决定：
#   标签缓冲区或处理变量自身的构造窗口，取其中较长者。若区块短于重叠长度，序列相关性仍会保留，安慰剂分布便会窄于数据所支持的范围，
#   得出的 p 值看似构成反证，实际却不是。
#
# 所有这些内容都会纳入哈希身份。因此，使用不同分析样本、embargo 或安慰剂设计得到的估计会并列注册，而不会覆盖当前记录。

# %%
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]

print(f"Outcome:     {estimand['outcome']} over {estimand['outcome_horizon']}")
print(f"Treatment:   {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
print(f"Last admissible decision time: {estimand['holdout_endpoint_cutoff']}")
print(f"Identity:    {resolved.identity}")

# %% tags=["results"]
_settled = pl.DataFrame(
    {
        "setting": [
            "observation cadence",
            "label horizon",
            "embargo",
            "cross-fitting folds",
            "fold unit",
            "placebo method",
            "placebo block",
            "block basis",
            "placebo draws",
            "analysis rows",
            "decision times",
            "nuisance model",
        ],
        "value": [
            str(computation["refutation"]["observation_cadence"]),
            str(estimand["outcome_horizon"]),
            f"{computation['cv']['embargo_periods']} periods",
            str(computation["cv"]["n_folds"]),
            str(computation["cv"]["fold_unit"]),
            str(computation["refutation"]["method"]),
            f"{computation['refutation']['block_size']} periods",
            str(computation["refutation"]["block_size_basis"]),
            str(computation["refutation"]["n_placebo"]),
            f"{computation['analysis_population']['n_rows']:,}",
            f"{computation['analysis_population']['n_timestamps']:,}",
            str(computation["model"]["class"]),
        ],
    }
)
_settled

# %% [markdown]
# 在一分钟观测频率下，embargo 和置换区块都是 16 个 period，因为它们处理的是同一段标签重叠。是 16 而不是 15：依据是
# `labels.buffer`，本案例研究将其设为比十五分钟期限多一个 bar，以确保训练行不会看到留出行评分所用结果的任何部分。
# `block_size_basis` 表示两个候选因素中哪一个决定区块长度——此处为 `label_buffer`，因为处理变量自身的构造窗口为一个 bar，
# 短于标签的覆盖范围，因此安慰剂需要保留标签缓冲区。运行记录了所有这些值：该行规格中的 `cv.embargo_periods`、
# `refutation.block_size` 和 `refutation.label_buffer_steps` 均为 16。

# %% [markdown]
# <a id="3-estimating-and-registering"></a>
#
# ## 3. 估计并注册
#
# `run()` 使用交叉拟合和上述 embargo 拟合两个辅助模型，根据残差估计效应，运行安慰剂抽样，并注册一行结果——
# **只有在**拟合返回有限效应和有限标准误之后才会注册。若缺少处理变量、混杂因素，或分析样本为空，则会在写入任何内容之前失败。
#
# 注册时使用解析器自身的路径，而不是便捷包装函数；这并非风格选择。`register_causal_run` 写入的行不带
# `identity_version`，而 `current_causal_identities`——`CausalResult.one` 用于解析结果并执行歧义检查的集合——会跳过这类行。
# 这样的行虽然写入了表中，却不提供任何答案；`13_model_analysis` 不会显示任何因果证据，即便 `causal_runs` 表中已有记录。
# 本笔记本是整个代码库中最后一个仍使用那条注册路径的笔记本。
#
# **第二次运行本笔记本时不会进行拟合。** 身份会根据输入重新推导，注册表中已有匹配的行，缓存会返回结果。
# 因此，下方报告的所有数值都从已注册行中读回，而不是来自拟合的返回值：读者重新运行本笔记本也应看到相同数值；
# 命中缓存的运行没有安慰剂抽样可供展示。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the registered causal result for {label} is incomplete")
# 比较带身份的计算内容，而非整个规格。`provenance` 记录注册该行的运行所对应的提交，因此比较整个规格就等于要求此后没有任何新提交；
# 这并不是估计值本身应具备的性质。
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
# 下方所有数值都从已注册的结果行中读回。
#
# `naive_effect` 是将混杂因素以线性形式纳入、但不进行正交化时处理变量的系数。`dml_effect` 是从结果和处理变量中分别扣除混杂因素的灵活预测后得到的同一效应。
# 二者的差值反映调整带来的变化；`confounding_bias_pct` 以 DML 估计值为基准对该变化标准化。
# 若 DML 估计值接近零，即使两个原始效应都很小，该百分比也会不稳定并可能超过 100%。应阅读原始效应。
#
# `dml_se_hac` 是 Newey-West 标准误，其滞后阶数按标签期限设定，而非由数据推断。若交由程序推断，它会退回到只依据样本量的规则；
# 对存在重叠的标签而言，这会导致滞后阶数不足，并报告偏大的 t 统计量。
#
# 反证 p 值是置换检验的 p 值；若返回有限效应的安慰剂抽样数少于最低要求，它会显示为 `not run`。
# 这是缺失测量，并非 p 值为 1：注册表将其存为 NULL，因此此表会如实表示，而不会为未执行的检验打印数值。

# %% tags=["results"]
summary = pl.DataFrame(
    {
        "quantity": [
            "observations",
            "naive effect",
            "DML effect",
            "Newey-West SE",
            "t statistic",
            "p-value (Newey-West)",
            "confounding bias %",
            "refutation p (block permutation)",
            "successful placebo draws",
            "refutation class",
        ],
        "value": [
            f"{metrics['n_obs']:,}",
            f"{metrics['naive_effect']:+.3e}",
            f"{metrics['dml_effect']:+.3e}",
            f"{metrics['dml_se_hac']:.3e}",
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
# <a id="the-observed-t-statistic-against-its-placebos"></a>
#
# ### 观测 t 统计量与安慰剂结果对照
#
# 置换检验要回答的是：将处理变量按区块打乱后——保留面板结构，但破坏处理变量与结果的对应关系——同一估计器有多常得到这么大的 HAC t 统计量。
# 它比较 t 统计量而非效应，因为打乱后的处理变量无法再由控制变量预测：其残差保留了几乎全部方差，而该方差是第二阶段效应的分母，
# 所以每个安慰剂效应都除以比观测效应更大的数。两种显著性判断回答不同问题，结果可能不一致。Newey-West p 值询问在误差服从参数模型时，
# 效应是否可与零区分；置换 p 值无需这种模型，但其拒绝能力受实际运行的抽样次数限制。
# 若置换检验不支持参数检验，就应对参数标准误保持怀疑：它依赖误差分布假设，而置换检验不需要该假设。

# %%
# 图中按 t 统计量绘制分布；上方的 p 值也是在该尺度上计算的。若绘制原始效应，就会把较窄的分布与一个并非由该分布计算出的 p 值放在一起：
# 置换后的处理变量无法由控制变量预测，因此其残差保留原有方差，第二阶段会除以更大的数；无论是否存在可发现的信号，每个安慰剂效应都会被压向零。
# 用每次抽样自身的标准误对其归一化，才能消除这一影响。
placebo_t = np.asarray(metrics.get("placebo_t_stats") or [], dtype=float)
if placebo_t.size:
    observed_t = float(metrics["dml_effect"]) / float(metrics["dml_se_hac"])
    fig = go.Figure()
    fig.add_histogram(
        x=placebo_t, nbinsx=30, name="Placebo t-statistics", marker_color=COLORS["blue"]
    )
    fig.add_vline(
        x=observed_t,
        line_color=COLORS["amber"],
        line_width=2,
        annotation_text="observed",
    )
    fig.update_layout(
        title="Observed t-statistic against its block-permutation placebos",
        xaxis_title="HAC t-statistic",
        yaxis_title="Placebo replications",
    )
    show_plotly_with_alt(
        fig,
        "Histogram of block-permutation placebo HAC t-statistics with the observed DML "
        "t-statistic marked, showing where the estimate falls in the null distribution.",
    )
    print(
        f"Placebo t-statistics: {placebo_t.size} draws, "
        f"mean {placebo_t.mean():+.3f}, sd {placebo_t.std():.3f}. "
        f"Observed {observed_t:+.3f}."
    )
else:
    print(
        "No placebo t-statistics are stored on this row, so there is no null distribution "
        "to show. A row registered before the refutation moved onto the t scale carries "
        "placebo effects only, and its stored p-value is not comparable with this figure."
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **按标签期限而不是 bar 设定 embargo。** 在一分钟网格上，十五分钟标签会与后续十四个观测值重叠。
#    若 embargo 按 bar 而不是标签期限计数，大部分重叠仍会留在训练区块中；得到的效应部分来自模型读取自身训练窗口。
#    因此，解析器会从数据中测量观测频率，而不依赖声明的决策频率。
#
# 2. **将留出边界提前一个标签期限封住。** 标签向前看时，只按留出日期筛选并不够：最后一个纳入的 bar 会在边界之后才得到结果。
#    `holdout_endpoint_cutoff` 就是扣除该期限后的边界，它由程序计算而非手动填写。
#
# 3. **缩减项应声明，而非手动应用。** 本笔记本过去自行应用的上限，现在改为预览缩减项，规范运行会拒绝该项；运行层级也会明确声明，而非根据是否设置上限推断。
#    有上限的估计与完整估计因此不会混淆，因为它们属于不同层级，在不同位置以不同身份写入。
#
# 4. **两种显著性判断不可互换。** 参数标准误假设了误差模型；置换检验不作此假设，但其拒绝能力受运行次数限制。
#    应同时报告二者；若结果不一致，应因此怀疑参数检验，而不是将差异平均掉。
#
# **已知局限。** 仅凭这些数据无法检验上述三个识别假设；反证提供的是有关估计器的间接证据，而非有关这些假设的证据。
# 效应按 `signed_vol_share` 的单位测量；若要将其转换成可交易的量，需要该变量的离散程度，[`17_costs`](17_costs.ipynb) 会提供这一信息。
# 该估计只描述本案例研究纳入的留出期之前的面板，不代表 NASDAQ-100 的一般订单流特征。

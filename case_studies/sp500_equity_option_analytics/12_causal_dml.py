# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     notebook_metadata_filter: -papermill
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
# <a id="sp-500-equityoption---iv-rv-spread-causal-dml-sensitivity-analysis"></a>
#
# # 标普 500 股票与期权——隐含与已实现波动率差：因果 DML 敏感性分析
#
# 对已观测混杂因素进行调整后，隐含波动率与已实现波动率之差同未来股票收益之间的负相关关系是否仍然存在？
# 本 notebook 在一个回溯性面板上对 `ivrv_spread` 应用 DML；该面板取自当前成分股名单，并使用每日频率的期权衍生特征。
#
# **处理变量的依据**：IV-RV 差反映期权定价偏差——当隐含波动率高于已实现波动率时，期权价格“偏贵”。已实现波动率（20 日）、股票动量（21 日）和风险逆转偏度（25-delta、30 日）都会混杂这一关系，因为三者都与投资者的恐慌情绪和持仓状况共同变化。
#
# 估计目标、分析样本、交叉拟合结构和反证检验设计由共享因果请求解析，而非在此组装。该请求会确认处理变量及所有混杂因素均存在，排除结果窗口延伸至留出期的观测，保留完整的决策时点面板，采用禁运间隔进行交叉拟合，并将安慰剂分块设计记录在因果身份中。本 notebook 检查解析结果、运行请求并报告结果。
#
# **学习目标**：
# - 让留出集不进入探索性因果分析
# - 从已解析的规格中读取估计目标及其时间控制
# - 将调整后的估计值与朴素 OLS 及分块置换零分布进行比较
#
# **书中参考**：第 15 章第 15.7 节（案例研究中的因果证据）
#
# **前置条件**：`03_financial_features.py`、`04_model_based_features.py`

# %% [markdown]
# <a id="identifying-assumptions"></a>
#
# ## 识别假设
#
# 只有满足以下三个假设，DML 才能识别因果效应：
# 1. **条件可忽略性**：不存在未观测混杂因素；处理变量与结果之间的所有后门路径都被已观测混杂因素阻断。
# 2. **重叠性（正值性）**：在给定混杂因素的条件下，每个个体接受任何处理水平的概率都非零。
# 3. **SUTVA**：一个个体所接受的处理不会影响其他个体的结果。
#
# 这些假设无法通过数据检验。下方反证检验只能提供间接证据，不能证明这些假设成立。

# %%
"""按配置估计并登记股票—期权案例的因果 DML 规格。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from case_studies.research import ExecutionTier, causal_supersedes, open_study
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
FORCE_RETRAIN = False
# 运行层级应显式声明，而非根据是否设置缩减来推断：即使运行已缩减，若仍在案例研究自身的产物目录中打开数据，结果也会写入生产路径。WORKSPACE 是另一半——预览模式没有其他写入位置。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
# `b47bd0ec208a` 不是此处声明的哈希。它是 2026-08-26 的封顶拟合结果——37,240 行，占本请求解析面板的 9.9%——当时使用的规格没有 `identity_version`，因此 `current_causal_identities` 不会返回它，也没有读者能解析到它。它被搁置而非取代；若在此命名它，写入会因声明了一个并非当前版本的前序记录而失败。`18f777683c40` 是随后生成的完整面板记录，且目前仍为当前版本，因此本次运行取代的是它。
#
# 该值必须通过注册表解析，而不能在运行时提供：`run-production-notebook.sh` 执行时不传入任何参数覆盖，因此仅通过覆盖参数给出的哈希无法被记录。`causal_supersedes` 会在读者的克隆环境中收起该声明，因为克隆里完全没有因果记录；所以只提交一个值对两种情况都适用。
# 若填错，拟合和全部 100 次安慰剂重拟合完成并付出计算成本后，注册操作仍会拒绝写入。
# 本次运行要取代的记录：分块置换反证检验现在比较 HAC t 统计量而非原始效应，因此 `CAUSAL_RUNNER_VERSION` 已变更，所有因果身份也随之变化。此处列出的记录保存了基于收缩后安慰剂效应计算的 p 值；本次运行会取代它们，而非修正它们，因为改变的是统计量，不是算术。该信息于 2026-09-10 从每个注册表中各标签当前的规范身份读取。
SUPERSEDES_CAUSAL: str = "18f777683c40"

# %% [markdown]
# <a id="resolve-the-estimand-and-analysis-population"></a>
#
# ## 解析估计目标和分析样本
#
# 折数、样本量、标的数或安慰剂数量限制只要有一项非零，就会将运行标记为预览。相关限制会记录在身份中，并排除在规范证据之外，因此已发布的估计不会在不知情的情况下使用缩减样本。

# %%
setup = yaml.safe_load((get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

if FORCE_RETRAIN:
    raise ValueError("an identical complete causal request is reused; change the request to refit")

REDUCTION_PARAMETERS = {
    "max_symbols": MAX_SYMBOLS or None,
    "n_folds": CV_FOLDS or None,
    "max_samples": MAX_SAMPLES or None,
    "n_placebo": N_PLACEBO or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")

study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)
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
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]
# 随机种子从身份中生成，而非来自 notebook 参数。估计所依赖的种子由 `dml.yaml` 指定，并包含在已解析规格及其哈希中；若将种子作为旁边的参数，读者就能拨动一个实际上不起作用的旋钮；更糟的是，拨动它不会改变身份，却会在一个并未使用该种子拟合的结果下重新加载缓存。干扰项估计器和安慰剂置换都会显式使用这一种子；全局设置则覆盖工具链中其他使用进程级随机种子的部分。
set_global_seeds(int(resolved.spec["seed"]))

print(f"Case study: {CASE_STUDY_ID}")
print(f"Treatment: {estimand['treatment']}")
print(f"Outcome: {estimand['outcome']} (horizon {estimand['outcome_horizon']})")
print(f"Confounders: {', '.join(estimand['confounders'])}")
print(f"Execution tier: {tier.value} | seed {resolved.spec['seed']}")
print(f"Last admissible outcome endpoint: {estimand['holdout_endpoint_cutoff']}")

# %% [markdown]
# > **范围**：这是开发期敏感性分析，不是留出集评估。请求会排除结果窗口可能延伸至 `holdout_endpoint_cutoff` 之后的所有观测，并保留完整横截面，因此折和禁运间隔都不会切穿决策时点。
#
# > **样本范围**：来源股票池是当前成分股名单，而非按时点记录的 S&P 500 成分。名单日期之前已被移出指数的公司不在其中。因此，该估计描述的是开发期内这份回溯性名单，不适用于历史指数成分过程，也不能推广到未来的 S&P 500 成分股总体。

# %% [markdown]
# <a id="1-inspect-the-temporal-controls"></a>
#
# ## 1. 检查时间控制
#
# 三个量决定了该估计如何测量，它们回答的是不同问题。
#
# **禁运间隔**将某折的训练窗口与测试窗口分开，确保训练期内计算的标签在测试开始时已不再延续。`labels.buffer` 设置该间隔；声明的间隔刻意长于它所保护的结果窗口，因此它并不代表结果窗口的长度。**结果窗口**是单个结果保持开放的时长，也决定 Driscoll–Kraay 带宽的大小：若带宽短于相邻结果之间的重叠长度，标准误就会被低估。**置换分块大小**表示安慰剂检验必须保留的依赖尺度：若打乱的区块短于该尺度，相关观测就会被拆开，安慰剂结果也会退化为独立抽样——这种置换太容易通过，因此不能证明任何结论。
#
# **有两个尺度会约束分块大小，而分块必须覆盖二者。**一个是结果窗口。另一个是处理变量自身的持续性：`ivrv_spread` 用隐含波动率减去 20 个交易时段的滚动已实现波动率，因此相邻取值共享大部分输入；无论标签如何，这些取值在整个滚动窗口内都会保持依赖。此处较长的是处理变量的持续性；`causal.treatment_window`（在 `config/setup.yaml` 中）会与生成该变量的派生定义一并声明窗口长度，因为任何规则都无法仅凭列名推断其构造窗口。
#
# 表格会并列显示运行实际使用的分块大小及其必须覆盖的两个尺度。该信息读取自已解析的规格，而非 `setup.yaml`，因此展示的是运行时实际值，而不是文件中的请求值。

# %%
pl.DataFrame(
    {
        "label": [resolved.spec["label"]],
        "cross_fitting_folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "fold_unit": [computation["cv"]["fold_unit"]],
        "label_buffer_steps": [computation["refutation"]["label_buffer_steps"]],
        "label_horizon_steps": [computation["refutation"]["label_horizon_steps"]],
        "treatment_window_steps": [computation["refutation"]["treatment_window_steps"]],
        "placebo_method": [computation["refutation"]["method"]],
        "placebo_block_size": [computation["refutation"]["block_size"]],
        "block_size_basis": [computation["refutation"]["block_size_basis"]],
        "placebo_draws": [computation["refutation"]["n_placebo"]],
        "analysis_rows": [computation["analysis_population"]["n_rows"]],
        "analysis_timestamps": [computation["analysis_population"]["n_timestamps"]],
        "analysis_key_digest": [computation["analysis_population"]["key_digest"]],
    }
)

# %% [markdown]
# <a id="2-estimate-or-reload-the-causal-result"></a>
#
# ## 2. 估计或重新加载因果结果
#
# 只有拟合返回有限的效应估计和 HAC 标准误后，结果才会登记。若处理变量、混杂因素或有效分析样本缺失，则会在写入任何因果结果行之前失败。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError(f"the causal result for {label} is incomplete")
# 比较带有身份的计算，而非整个规格。`provenance` 记录登记结果的运行所处的 git 提交，因此在之后任何一次提交后重跑，完整规格比较都会失败——它等于断言此后没有任何提交，而这并非因果估计本身的属性。
if result.spec["computation"] != computation:
    raise RuntimeError(f"the registered causal computation for {label} differs")
reloaded = request.resolve().run()
if reloaded.hash != result.hash:
    raise RuntimeError(f"reloading the causal request for {label} changed its identity")

print(f"Registered causal identity: {result.hash}")

# %% [markdown]
# <a id="3-statistical-assessment"></a>
#
# ## 3. 统计评估
#
# 混杂偏差定义为：
#
# $$\text{Bias \%} = \frac{\hat{\theta}_{\text{naive}} - \hat{\theta}_{\text{DML}}}{|\hat{\theta}_{\text{DML}}|} \times 100$$
#
# 正值表示朴素回归系数比调整后系数更大；解读符号时应同时查看两个系数。
#
# 两项诊断回答不同问题。Driscoll–Kraay 推断检验在考虑面板依赖后，调整系数是否仍可与零区分。分块置换检验则在打乱处理与结果的时间对应关系、同时保留各实体处理变量的短期依赖后，检查该效应的大小是否异常。两项检验都无法验证无未观测混杂这一假设。
#
#
# 下方有两个样本数量，它们并非同一个总体。**分析样本**是请求解析出的所有行：符合估计目标且未越过留出期截止点的行。**交叉拟合观测数**是带有折外残差的子集，系数正是基于该子集计算的——按定义，若某行不在任何一折的验证窗口内，它就不会对系数计算产生贡献。
#
# 反证结论由 p 值**和**成功完成的安慰剂重拟合次数共同决定，因为仅凭 p 值无法判断这些抽样是否有可能拒绝原假设。
#
# **解读反证结果时，应结合运行在上方打印的警告**；该警告报告了置换无法移动的处理变量行占比。当某个标的的连续区段太短、不足以容纳两个区块时，该行会被冻结；20 个交易时段的区块需要 40 个连续有效时段才有可置换空间。因此，日频期权面板中被冻结的比例会很高：每次报价中断都会开始一个新分段。被冻结的行在每次安慰剂抽样中都保留观测到的处理值，使安慰剂分布向观测估计值靠拢，并使 p 值**偏向 1**。这种偏差不利于拒绝原假设，所以在冻结比例很高时通过反证检验，意味着检验实际上比数字表面显示的更严格——这与人们通常会根据冻结比例作出的解读相反，也正是应检查而非假定的原因。

# %%
metrics = result.metrics
dml_effect = metrics["dml_effect"]
se_hac = metrics["dml_se_hac"]
refutation_p = metrics["refutation_p"]

print(f"Analysis population: {computation['analysis_population']['n_rows']:,} rows")
print(f"Cross-fitted observations: {metrics['n_obs']:,}")
print(f"Naive OLS effect:  {metrics['naive_effect']:+.6f}")
print(f"Adjusted (DML):    {dml_effect:+.6f}  (HAC SE {se_hac:.6f})")
print(f"95% interval:      [{dml_effect - 1.96 * se_hac:+.6f}, {dml_effect + 1.96 * se_hac:+.6f}]")
print(f"Confounding bias:  {metrics['confounding_bias_pct']:+.2f}%")
print(f"p-value (HAC):     {metrics['p_value_hac']:.4f}")
print(f"  Significant at 5%: {'Yes' if metrics['p_value_hac'] < 0.05 else 'No'}")
print(
    f"Refutation:        {metrics['refutation_class']} "
    f"(p={refutation_p:.4f}, {metrics['refutation_n_successful']} successful draws)"
)

# %% [markdown]
# **解释**：DML 系数是经过调整的条件估计值，并不能证明改变 IV-RV 差会改变收益。其因果解释仍取决于上文的识别假设。比较朴素系数与调整后系数，可以观察已观测混杂因素如何改变估计关联。
#
# 将此结果与 S&P 500 Options 案例研究比较，可以看到为何必须针对每一对处理变量和结果评估混杂，而不能仅凭市场整体作出推断。
#
# > **何时应对较大的 DML 校正保持警惕？**朴素估计到 DML 估计的放大倍数超过 5 倍时，应仔细检查。可能原因包括：
# > (1) 干扰项模型过拟合，剔除了与结果相关的变异；
# > (2) 类似弱工具变量的现象，即处理变量残差的方差很低；
# > (3) 存在朴素 OLS 完全遗漏的巨大真实混杂。
# > 反证检验有助于区分 (3) 与 (1–2)：如果安慰剂也显示效应膨胀，DML 校正可能不可靠。

# %% [markdown]
# <a id="permutation-distribution"></a>
#
# ### 置换分布
#
# 将调整后估计值与实体内处理变量分块置换所得的安慰剂抽样分布进行比较；比较基于 t 统计量，而非效应值本身。置换会使处理变量脱离混杂因素，因此第二阶段留下的残差保留其方差，每个安慰剂效应值的分母都比观测效应值更大。按效应值尺度看，这会使安慰剂分布向零收缩，无论是否存在真实效应；改为用每次抽样自身的标准误对其缩放，就能消除这一现象。

# %%
placebo_t_arr = np.asarray(metrics.get("placebo_t_stats") or [], dtype=float)
if placebo_t_arr.size == 0:
# 注册表会将安慰剂抽样结果与 p 值一同保存，因此此处数组为空，表示该行写入时这一列尚不存在，而非反证检验没有运行。应明确说明是哪一种情况，而不是显示空坐标轴。
    print(
        "This causal row predates the stored placebo t-statistics, which are the scale the "
        "p-value is computed on; the p-value above is the test."
    )
else:
    observed_t = dml_effect / se_hac
    fig, ax = plt.subplots(figsize=FIGSIZE["single"])
    ax.hist(
        placebo_t_arr,
        bins=30,
        color=COLORS["silver_muted"],
        edgecolor=COLORS["neutral"],
        linewidth=0.5,
        label="Placebo t-statistics",
    )
    ax.axvline(
        observed_t,
        color=COLORS["negative"] if observed_t < 0 else COLORS["positive"],
        linewidth=2,
        label=f"Observed t-statistic ({observed_t:+.2f})",
    )
    relation = "outside" if refutation_p < 0.05 else "inside"
    add_message_title(
        ax,
        f"The adjusted estimate falls {relation} the central placebo range",
        subtitle=(
            f"Within-entity permutation in blocks of "
            f"{computation['refutation']['block_size']} sessions"
        ),
    )
    ax.set_xlabel("Driscoll-Kraay t-statistic")
    ax.set_ylabel("Count")
    ax.legend()
    plt.show()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **不会读取留出集**：请求会剔除结果窗口可能延伸至留出期截止点之后的所有观测，因此探索性因果诊断不会影响或消耗最终评估窗口。
#
# 2. **应结合考虑面板依赖的标准误解读系数，而非与零相比**：DML 估计值表示 IV-RV 差每增加一个年化单位对应的五日收益；其旁边的 Driscoll–Kraay 标准误同时考虑了序列相关和横截面相关。
#
# 3. **在相同的行上比较朴素 OLS 与 DML**：`confounding_bias_pct` 表示二者差值占调整估计值的比例。两个估计值都基于交叉拟合观测计算——即上方报告的两个数量中较小的那个，而非分析样本总量——因此它们的差异来自调整，而不是样本。
#
# 4. **估计目标是身份的一部分**：处理变量、混杂因素、时间结构和反证设计都会进入规格哈希，因此使用不同分块大小、安慰剂数量、随机种子、折数或总体的运行会登记为独立结果，而不会覆盖之前的结果。
#
# 5. **反证检验提供的是有关时间关系的证据，而非混杂因素的证据**：因果解释仍需要条件可忽略性、重叠性和 SUTVA，而这里的任何检验都无法确立这些假设。

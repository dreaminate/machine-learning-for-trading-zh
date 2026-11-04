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
# <a id="causal-dml-for-us-firm-characteristics"></a>
#
# # 美国公司特征的因果 DML
#
# 本笔记本考察在控制四项已观测风险特征后，12 至 2 个月动量能否预测下个月收益。它使用扩展窗口双重机器学习（DML），并确保每个决策月份中的所有公司都落在每个折边界的同一侧；最终的 2016 年留出期完全不参与分析。估计结果和两项不确定性检验的结果均从本次运行登记的行中读取。
#
# **学习目标**
#
# - 使用较早决策月份上拟合的干扰模型，对动量和收益进行残差化。
# - 在完全相同的折外样本上，将调整后的效应与朴素 OLS 进行比较。
# - 使用面板稳健推断，以及考虑实体身份的区块置换反证检验。
# - 区分条件因果估计与“已观测到所有混杂因素”的证明。
#
# **书中对应内容：**第 15 章，跨数据集因果证据。
#
# **前置内容：**`03_financial_features` 和 `04_evaluation`。

# %%
"""面向面板数据、并将最终留出期排除在分析之外的因果 DML。"""

import warnings

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import causal_supersedes, open_study, primary_label
from utils.modeling import load_configs
from utils.style import COLORS, add_message_title

# `matplotlibrc` 会为本仓库的每幅图启用 constrained layout，而 `add_message_title` 又通过 `tight_layout` 预留标题边距；二者同时使用时，每幅图都会产生警告。该警告来自内核自己的临时模块，因此会把 `/tmp/ipykernel_<pid>/` 路径写入提交的单元格输出；清理器无法改写该路径，因而拒绝盖章。这里按警告消息筛选，而不是直接使用 `filterwarnings("ignore")`，这样与分析有关的警告仍会传达给读者。
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
LABEL = ""
CONFIG_NAME = ""
# 本次运行要替代的因果身份，以纯哈希表示。该身份的来源组成部分是 `CAUSAL_RUNNER_VERSION`，即 `case_studies/utils/causal.py` 中声明的整数；系统不会对文件本身计算哈希。因此，只有手动提高该常量，估计器修改才会改变身份；若修改使登记值变化却没有提高常量，下次运行就会命中缓存，并在新代码下返回旧数值。提高常量后，同一拟合会解析为新身份；同一标签若同时存在两个当前身份，`CausalResult.one` 就无法解析。注册过程会拒绝写入，而不是把歧义留给下游笔记本数小时后再遇到，因此重新拟合时必须在此说明要替代哪个身份。留空表示拟合后该标签必须恰好只保留一个当前身份。Papermill 会将参数作为字符串传递，因此此处类型为 str，而不是映射。
# 本次运行替代的旧值：区块置换反证检验现在比较 HAC t 统计量，而非原始效应，因此 CAUSAL_RUNNER_VERSION 及所有因果身份均已更新。此处列出的行包含基于收缩后的安慰剂效应计算的 p 值；本次运行会替代这些行，而不是纠正它们，因为变化的是统计量，而非算术。该值于 2026-09-10 从各注册表中每个标签当前的标准身份读取。
SUPERSEDES_CAUSAL: str = "96b84e61bab8"

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-the-request"></a>
#
# ## 1. 请求
#
# 因果请求包含三个名称：方法、作为结果变量的收益标签，以及承载 DML 预算的配置。分析所需的其他内容都来自案例自身的声明，并会在下方解析，而非在此处选择。
#
# 该标签是策略章节实际交易所用的标签，配置则是案例为其声明的第一个配置。**这里不使用其 `max_samples`。** 标准请求会解析完整的已声明总体；样本行数上限只能通过 `preview_reductions` 传给解析器，而标准请求不能携带该参数，因此解析后的规格相应记录 `max_samples: 0`。预设仍声明了一个上限，因为案例中有六个 DML 阶段尚未迁移到这条路径，并将其作为各自的默认值读取。对本笔记本而言，该设置会改变分析样本规模：若启用上限，估计将使用最靠近当前时点且完整纳入上限的决策月份——面板最后两年——而不是使用全部样本。

# %%
label = LABEL or primary_label(study)
config_name = CONFIG_NAME or str(load_configs(CASE_STUDY_ID, label, "causal_dml")[0]["config_name"])
request = study.causal(
    method="dml",
    label=label,
    config_name=config_name,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    # 声明的替代哈希只有在此注册表已有该标签的当前身份时才有意义。读者的克隆仓库中没有任何因果记录；若指定了不存在的前序身份，注册时就会失败，而此时模型拟合和全部安慰剂重拟合的成本都已产生。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
    supersedes=causal_supersedes(
        study,
        SUPERSEDES_CAUSAL,
        label,
        labels=[label],
        execution_tier=EXECUTION_TIER,
    ),
)
resolved = request.resolve()
print(f"{request.method} | label {label} | configuration {config_name}")
print(f"Causal identity: {resolved.identity}")

# %% [markdown]
# <a id="2-what-the-resolver-decided"></a>
#
# ## 2. 解析器的决策
#
# 解析时会读取面板、按留出集边界封住样本，并在拟合任何模型前固定估计所依赖的所有量。其中两项描述样本：封存后的分析框架包含多少行（`n_rows`）和多少个时间戳（`n_timestamps`）。封存按公司分别进行，因此观测数不超过缓冲期的公司不会贡献样本，也不会使所有公司的边界一起后移。
#
# `holdout_endpoint_cutoff` 是各公司封存截止点中最宽松的一个；各公司分别按自身边界封存时，记录这一标量是诚实的概括：没有公司保留自身截止点当日或之后的行，而且这些截止点都不会晚于该值。

# %%
spec = resolved.spec
estimand = spec["computation"]["estimand"]
population = spec["computation"]["analysis_population"]
cv = spec["computation"]["cv"]
design = pl.DataFrame(
    {
        "outcome": [estimand["outcome"]],
        "treatment": [estimand["treatment"]],
        "confounders": [", ".join(estimand["confounders"])],
        "n_rows": [population["n_rows"]],
        "n_timestamps": [population["n_timestamps"]],
        "folds": [cv["n_folds"]],
        "embargo_periods": [cv["embargo_periods"]],
        "holdout_endpoint_cutoff": [estimand["holdout_endpoint_cutoff"][:10]],
    }
)
design

# %% [markdown]
# <a id="the-embargo-the-permutation-block-and-the-outcome-horizon-answer-different-questions"></a>
#
# ### 禁运期、置换区块和结果期限回答不同问题
#
# **禁运期（embargo）**将一个折中的训练月份与测试月份隔开，避免训练期末尚未确定的标签也进入测试评分。**置换区块**决定安慰剂检验要保留多大尺度的序列相关性：若打乱的区块短于该尺度，就会拆开相依观测，使安慰剂样本退化为近似独立抽样；这种置换太容易通过，因此不能说明任何问题。**结果期限**表示标签在自身时间戳之后多久才确定，并设定 Newey-West 带宽下限，因为这就是相邻结果发生重叠的区间长度。
#
# 这里三者是彼此独立的数值，下表会按面板自身的观测单位分别列出。`labels.buffer` 为 `1M`，即月度面板中的一个观测期。
# 此标签的 `labels.horizons` 声明为 `0D`：数据发布将一个月收盘时观测到的特征与随后一个月取得的收益配对，并按收益实际发生的月份标记该行日期，因此结果在行所带时间戳上已经实现，标签之间没有任何重叠。`label_horizon_steps` 显示 1 而不是 0，因为步数下限为一个观测期——短于一个 bar 的期限仍覆盖其内实现结果的那个 bar——因此该列表示下限，而 `0D` 声明才表示没有重叠。没有重叠时，带宽由样本量规则决定。
#
# 区块大小不属于上述任一时长。处理变量是从十二个月前累计到两个月前的收益，因此无论结果标签如何，它在自身完整构造窗口内都存在自相关；`block_size_basis` 记录区块大小依据的是哪一项。`config/setup.yaml` 中的 `causal.treatment_window` 会显式声明该窗口，而不是通过推断得到，因为猜测某列对应窗口列表中的哪一项，可能让一个看起来合理的数字实际错误。
#
# **若按标签缓冲期设定区块，区块就会过短。** 此处缓冲期为一个月；用一个月区块置换十二个月动量，近似于将动量与时间独立打乱，因此 p 值不再具有其表面含义，基于它登记的反证结果也会比看起来更弱。手工组装登记调用会产生类似问题：若包装器没有写入 `identity_version`，而 `current_causal_identities` 要求该字段，这些记录就无法被任何请求解析。此处解析请求可同时避免这两种问题：区块大小和身份都由共享代码统一决定，供每个运行 DML 的案例使用。
#
# 观测频率也会记录下来，使公司历史中的缺口能够结束一个区块，而不会被跨越后参与置换。

# %%
refutation_design = pl.DataFrame(
    {k: [v] for k, v in spec["computation"]["refutation"].items() if not isinstance(v, dict)}
)
refutation_design.select(
    "block_size",
    "block_size_basis",
    "label_buffer_steps",
    "label_horizon_steps",
    "treatment_window_steps",
    "n_placebo",
    "observation_cadence",
)

# %% [markdown]
# <a id="3-fit-refute-and-register"></a>
#
# ## 3. 拟合、反证并登记
#
# 每折使用较早月份训练，并在禁运期之后的较晚月份评分。Driscoll-Kraay 推断按月汇总第二阶段得分，因此允许同一决策时点上公司之间存在一般形式的依赖。朴素比较只使用与折外 DML 残差完全相同的行。之后，安慰剂检验会按连续区块置换每家公司的处理变量历史并重新拟合，这是该调用中耗费最大的部分。
#
# 因果 DML 使用独立的注册表，因为它估计的是处理效应，而非横截面预测分数。所有会改变估计结果的内容都包含在上方打印的身份中：折和禁运期结构、安慰剂设计及其随机种子、结果期限、案例声明的配置，以及封存后的样本。任何一项不同，都会形成不同身份，而不是覆盖同一行。若在已有该身份的注册表上重新运行，笔记本会从注册表读取记录，而不会重新拟合。

# %%
result = resolved.run()
metrics = result.metrics
if not result.complete:
    # 若安慰剂重拟合大多失败，登记结果中的 p 值将为空值，下方所有数值格式化时也会遇到空值。停止流程比格式化更重要：该行已写入注册表，因此下次运行会从缓存读取，而不会重新计算缺失的反证结果。
    raise ValueError(
        f"causal identity {result.hash} registered an incomplete result - "
        f"n_obs={metrics.get('n_obs')}, effect={metrics.get('dml_effect')}, "
        f"refutation_p={metrics.get('refutation_p')}. Delete the row and re-run rather "
        "than reading it."
    )
# 抽样次数是独立于结果完整性的另一项信息；该字段随一次迁移才加入，因此在字段存在前写入的行无论当时运行如何，都会在此处记录为 None。若将该字段列为完整性必需项，就会把这些旧行判为不完整；因此，由此计算的两个数值——p 值下限和判定结果——在此应报告为不可用，而不是基于空值进行计算。
draws = metrics.get("refutation_n_successful")
placebo_p_floor = 1.0 / (draws + 1) if draws is not None else None
# 空 p 值可能来自 COMPLETE 行，因此上方的停止逻辑不会捕获它：按约定，不要求安慰剂检验的配置即使没有 p 值也算完整（research/causal.py 中 `requested == 0`）。若此时尝试格式化 p 值，图形坐标轴绘制完、结果行登记后，才会在图形副标题中抛出错误。这与上方抽样次数代码所避免的问题相同，因此这里也用同样方式处理。
refutation_p = metrics["refutation_p"]
refutation_clause = (
    "no permutation test was run"
    if refutation_p is None
    else f"permutation p {refutation_p:.3f} over "
    + (f"{draws} successful refits" if draws is not None else "an unrecorded draw count")
)
print(f"Registered causal identity: {result.hash} ({result.execution_tier})")

# %% [markdown]
# <a id="4-adjusted-and-naive-estimates-use-the-same-sample"></a>
#
# ## 4. 调整估计与朴素估计使用相同样本
#
# 两个估计值之间的差异衡量了结果对已观测混杂因素集合的敏感性；它并不能证明条件可忽略性、重叠性或无干扰假设成立。

# %%
effect_table = pl.DataFrame(
    {
        "estimate": ["Naive OLS", "DML adjusted"],
        "monthly_effect": [metrics["naive_effect"], metrics["dml_effect"]],
        "basis_points": [metrics["naive_effect"] * 10_000, metrics["dml_effect"] * 10_000],
        "observations": [metrics["n_obs"], metrics["n_obs"]],
    }
)
effect_table

# %% [markdown]
# <a id="5-read-the-estimate-against-its-own-uncertainty"></a>
#
# ## 5. 结合估计本身的不确定性解读结果
#
# 下方区间为 DML 系数加减 1.96 个 Driscoll-Kraay 标准误；它是对该标准误的正态近似解读，**并非**登记的 `p_hac` 所隐含的区间：该 p 值基于第二阶段的期间数计算 Student-t 分布，而注册表没有保存期间数，因此读者无法从该行精确反推区间。在当前期间数下，二者数值接近，但含义并不相同；图中区间依据实际记录的量绘制。朴素估计也位于同一坐标轴上，因为它使用相同的行，因此两者的距离反映调整幅度，而非样本差异。两者都是以基点表示的月度效应。
#
# 图中的每个数值都从已登记行中读取，因此无论本次运行实际拟合了模型，还是由注册表返回结果，重新绘制都会得到相同图形。安慰剂抽样本身不会持久化——该行只记录经验 p 值和成功重拟合次数——因此反证结果以这两个数值报告，而不绘制无法在重跑时复现的直方图。

# %%
effect_bps = metrics["dml_effect"] * 10_000
half_width = 1.96 * metrics["dml_se_hac"] * 10_000
lo, hi = effect_bps - half_width, effect_bps + half_width
separable = lo > 0 or hi < 0

fig, ax = plt.subplots(figsize=(9, 3))
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax.hlines(0, lo, hi, color=COLORS["blue"], linewidth=3)
ax.scatter([effect_bps], [0], color=COLORS["blue"], zorder=3, label="DML adjusted")
ax.scatter(
    [metrics["naive_effect"] * 10_000],
    [0],
    color=COLORS["copper"],
    marker="D",
    zorder=3,
    label="Naive OLS",
)
ax.set(xlabel="Monthly treatment effect (basis points)", yticks=[])
ax.legend(frameon=False, loc="upper left")
add_message_title(
    ax,
    (
        "Adjusting moves the estimate, and its own standard error separates it from zero"
        if separable
        else "Adjusting moves the estimate, but its own standard error does not separate it from zero"
    ),
    subtitle=(
        f"effect +/-1.96 Driscoll-Kraay standard errors, [{lo:+.1f}, {hi:+.1f}] bps; "
        + refutation_clause
    ),
)
fig.tight_layout(rect=(0, 0, 1, 0.82))
fig.show()

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 本次运行的结果
#
# 所有数值集中在一个单元格中，因此重新运行时，本笔记本发布的结果会一并更新。`placebo_p_floor` 等于 1 除以成功安慰剂抽样次数加 1，是该规模置换检验所能报告的最小 p 值。`refutation_class` 根据 p 值和抽样次数共同推导，因此若抽样次数不足以产生拒绝结果，就不会将其报告为“未能拒绝”。

# %% tags=["results"]
pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "observations": [metrics["n_obs"]],
        "dml_bps_per_month": [metrics["dml_effect"] * 10_000],
        "naive_bps_per_month": [metrics["naive_effect"] * 10_000],
        "se_hac_bps": [metrics["dml_se_hac"] * 10_000],
        "p_hac": [metrics["p_value_hac"]],
        "confounding_bias_pct": [metrics["confounding_bias_pct"]],
        "placebo_p": [metrics["refutation_p"]],
        "placebo_p_floor": [placebo_p_floor],
        "placebo_block_months": [spec["computation"]["refutation"]["block_size"]],
        "refutation_class": [metrics["refutation_class"]],
    }
)

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# - 这是开发阶段对动量信号进行的稳健性诊断。预测和策略筛选属于下游任务，依据的证据也不同。
# - 应结合 Driscoll-Kraay 标准误解读系数，而不是只与零比较：该标准误允许时间方向上的依赖，也允许同一决策月各公司之间存在依赖；对如此宽的面板使用 IID 标准误则无法做到这一点。
# - 朴素 OLS 和调整后估计使用相同的折外行，因此二者差距衡量的是对已观测混杂因素集合的敏感性，而不是两个估计器使用了不同数量的观测。
# - 无论估计值多极端，置换检验的 p 值都不能低于其下限；因此，落在下限处的数值是界限，而非测量值。区块置换会扰动处理变量的时间顺序，但不会扰动混杂因素。
# - 区块长度覆盖处理变量自身的构造窗口，因此安慰剂检验保留的是 12 至 2 个月动量所带有的依赖结构；p 值可解读为关于时间顺序的陈述。这改变的是数值的含义，并不保证数值一定变化：置换检验可能因合理或不合理的原因报告相同数值；决定所提供的是哪种检验的是区块设计，而非 p 值本身。
# - 应将反证结果与系数自身的不确定性一起解读，而非孤立看待。若按 Driscoll-Kraay 标准误，估计值与零无法区分，那么无论安慰剂检验结果如何，它都无法提供太多信息。
# - 控制 Beta、IdioVol、LME 和 Variance 并不能证明条件可忽略性、重叠性或无干扰假设成立。上述流程全部止于 2016 年留出期之前。

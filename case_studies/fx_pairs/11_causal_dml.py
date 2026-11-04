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
# <a id="causal-dml---fx-momentum"></a>
#
# # 因果 DML：外汇动量
#
# 双重机器学习会在灵活调整已配置的波动率和价格状态变量后，估计指定动量处理变量所关联的效应。这是因果
# 估计目标，而非预测模型配置，因此其结果与预测目录和回测选择保持分离。
#
# 共享请求会验证处理变量和每个混杂变量都存在，排除结果预测期延伸至留出集的样本，在缩减样本量时保留完整
# 时间戳面板，使用带清除间隔的交叉拟合拟合干扰项模型，并将区块安慰剂设计记录在因果身份中。
#
# **学习目标**
#
# - 在估计前检查处理变量、混杂变量、时间安排和反证设计。
# - 运行与直接 Python 调用方相同的因果请求。
# - 将因果证据与预测模型族比较和选择分开。
#
# **书中参考**：第 15 章第 15.4 节
#
# **前置条件**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %% [markdown]
# <a id="the-question-this-asks-and-why-it-is-not-the-question-the-rest-of-the-case-study-asks"></a>
#
# ## 本节提出的问题，以及它为何不同于案例其余部分的问题
#
# 此处其他建模 notebook 都提出预测问题：根据当前可观测的信息，下一期收益的最佳预测是什么？即使模型中的每个
# 变量都只是其他因素的代理变量，只要模型能持续预测，这个答案就有用，因为预测不要求知道关系为何成立，只要求
# 它能持续成立。
#
# 本 notebook 提出的是另一个问题：**如果处理变量发生变化而其他因素保持不变，结果会怎样**？这是关于干预而
# 非关联的主张，不能靠提高拟合程度回答。模型可能因为动量和收益都受第三个因素驱动，而能很好地根据动量预测收益；
# 但它对改变动量会带来什么影响的判断仍可能完全错误。
#
# 这一区分决定了结果可以用于什么。预测结果凭样本外表现获得保留，并按验证期 Sharpe 与其他配置比较。因果估计
# 根本不是这一比较的候选项——它不与梯度提升配置竞争，不能进入回测，也不会进入选择流程。它回答的是章节叙述所
# 依据的市场结构问题；正确估计它的价值在于判断该叙述是否成立。
#
# <a id="what-double-machine-learning-does-about-confounding"></a>
#
# ### 双重机器学习如何处理混杂
#
# 困难在于动量并非随机分配。强动量期和弱动量期在波动率、趋势状态和流动性方面存在系统性差异，而这些差异也会
# 影响收益。若直接用处理变量回归结果，就会将这些影响都归因于处理变量。
#
# 经典做法是将混杂变量作为控制项纳入模型，但只有在模型假定的函数形式能描述它们与结果之间的关系时才有效。
# 双重机器学习分两步消除这一要求。首先分别只根据混杂变量预测结果和处理变量，可使用不要求任何关系呈线性的
# 灵活模型。随后用两者各自剩余的部分估计效应，即混杂变量无法解释的结果部分和处理变量部分。混杂变量驱动的
# 内容在估计效应前已从两侧剔除。
#
# 干扰项预测采用**交叉拟合**：用于计算某观测残差的模型不会在该观测上拟合。否则，灵活模型会过拟合自身的
# 训练行，使这些行的残差过小；效应估计会因此产生偏差，而且干扰项模型越灵活，偏差越大。金融面板中相邻行
# 并不像横截面观测那样相互独立，因此清除间隔会将同一思想延伸到时间维度。
#
# <a id="what-the-refutation-is-for"></a>
#
# ### 反证检验的用途
#
# 因果估计无法像预测那样验证，因为反事实从未被观测到——没有留出的真实值可供评分。可行的做法是将同一估计器
# 用于已知答案应为零的数据，并检查返回结果是否确实为零。
#
# 这就是区块安慰剂检验。对处理变量进行打乱，以破坏它与结果之间的真实关系；然后重新运行完整估计，并记录所报
# 告的效应。重复多次后，就会得到“处理变量不起作用”这一零假设下的效应分布；报告的 p 值正是依据此分布计算。
#
# 打乱按**区块**进行，而非逐行进行；区块大小也属于因果身份，原因值得说明：逐行打乱会同时破坏序列自相关和
# 它与结果之间的关系；若用不切实际的干净数据检验估计器，它通过的检验就毫无意义。区块大小经过设定，以保留
# 使真实序列难以处理的依赖关系，从而让安慰剂成为公平的对照。

# %%
"""估计并登记已配置的外汇因果 DML 规格。"""

import polars as pl
import yaml

from case_studies.research import ExecutionTier, causal_supersedes, open_study
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
CV_FOLDS = 0
MAX_SAMPLES = 0
N_PLACEBO = 0
FORCE_RETRAIN = False
# 执行层级是显式参数，不根据是否设置了某项缩减来推断。
# 推断层级会使缩减运行仍可能就地打开案例自身的产物目录——这正是正式运行路径。WORKSPACE 是另一项必要设置：
# 预览运行需要独立的位置来写入结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
# 本次运行会逐标签取代三个身份。`CausalResult.one` 会将一个标签解析为唯一的规范身份，因此若未说明要替换哪个
# 身份，注册表就会拒绝第二次写入。
#
# 这些拟合*修正*了安慰剂区块长度：改为按处理变量窗口确定，而非按标签缓冲区确定。2026-08-21 的区块长度
# 为 1/5/21 的拟合曾测得一种已经破坏了本应保留的依赖关系的安慰剂。该修正发生在两代之前，不是此次哈希变化
# 的原因。
#
# 读者的克隆中没有任何因果记录，因此针对不含这些记录的注册表，`causal_supersedes` 会隐藏这些哈希，读者会
# 登记首个身份。解析必须依据注册表进行，而不能把默认值留空：
# `run-production-notebook.sh` 执行时不覆盖任何参数，因此仅在运行时提供的值无法被记录下来。
# 本次运行取代的内容：区块置换反证现在比较 HAC t 统计量，而非原始效应，因此 CAUSAL_RUNNER_VERSION 发生变化，
# 所有因果身份也随之变化。此处列出的记录包含基于收缩后安慰剂效应计算的 p 值；本次运行取代这些记录而非修正
# 它们，因为变化的是统计量，而非算术计算。以下身份于 2026-09-10 从各注册表当前的规范身份中逐标签读取。
SUPERSEDES_CAUSAL: str = (
    '{"fwd_ret_1d": "22bbd3a1e04c", "fwd_ret_5d": "66e5787d22e8", "fwd_ret_21d": "633664501fda"}'
)

# %% [markdown]
# <a id="resolve-the-estimand-and-analysis-population"></a>
#
# ## 解析估计目标和分析样本
#
# 折数、样本量、货币对数量或安慰剂次数上限中任一项非零，都会将运行声明为预览。这些设置会写入身份，
# 并从规范证据中排除。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
# 本案例声明的标签，以及本次运行拟合的标签。规范运行中二者相同；只要 PRIMARY_LABEL 缩小范围，二者就会不同。
#
# 这一区分决定如何读取 `SUPERSEDES_CAUSAL`。该声明为每个已声明标签指定一个要取代的身份，并会依据标签集合
# 校验以发现拼写错误——若哈希绑定到不存在的标签，就不会取代任何身份，且会在拟合已经产生开销之后的登记阶段
# 才失败。若改为依据本次运行的标签校验，任何缩小范围的运行都会失败，因为只拟合一个标签、却为三个标签命名，
# 看起来与拼写错误完全相同。依据已声明集合校验既能发现拼写错误，也允许缩小范围的运行读取其实际拟合标签对应
# 的条目。
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"].get("variants", [])]
labels = [PRIMARY_LABEL] if PRIMARY_LABEL else list(DECLARED_LABELS)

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
requests = {
    label: study.causal(
        method="dml",
        label=label,
        config_name="dml",
        execution_tier=tier,
        preview_reductions=reductions,
        overrides={},
        supersedes=causal_supersedes(
            study,
            SUPERSEDES_CAUSAL,
            label,
            labels=DECLARED_LABELS,
            execution_tier=tier.value,
        ),
    )
    for label in labels
}
resolutions = {label: request.resolve() for label, request in requests.items()}

# 随机种子来自已解析规格，而非 notebook 常量。估计所依赖的种子来自 `dml.yaml`，并纳入身份哈希。因此，若在此
# 设置一个只传给 `set_global_seeds` 的常量，就会出现一个不会改变身份编号的调节项：修改它后身份不变，系统仍会
# 返回基于配置种子拟合的缓存结果，却没有任何提示。从已解析值设置种子，才能使 notebook 报告的种子与结果实际
# 使用的种子一致。
RANDOM_SEED = int(resolutions[labels[0]].spec["seed"])
if any(int(resolved.spec["seed"]) != RANDOM_SEED for resolved in resolutions.values()):
    raise RuntimeError(
        "the configured labels resolved to different seeds, so one global seed cannot describe "
        f"them: {sorted({int(r.spec['seed']) for r in resolutions.values()})}"
    )
set_global_seeds(RANDOM_SEED)

computations = {label: resolved.spec["computation"] for label, resolved in resolutions.items()}
computation = computations[labels[0]]

estimand = computation["estimand"]
print(f"Labels: {', '.join(labels)}")
print(f"Treatment: {estimand['treatment']}")
print(f"Confounders: {', '.join(estimand['confounders'])}")
print(f"Execution tier: {tier.value}")
print(f"Seed (from the resolved identity): {RANDOM_SEED}")
for horizon, values in computations.items():
    print(
        f"  {horizon}: outcome horizon {values['estimand']['outcome_horizon']}, "
        f"last admissible endpoint {values['estimand']['holdout_endpoint_cutoff']}"
    )

# %% [markdown]
# <a id="inspect-temporal-controls"></a>
#
# ## 检查时间控制
#
# 交叉拟合会按完整决策时间戳对观测分组，清除间隔至少与结果预测期一样长。
#
# 这是将横截面中显而易见的规则扩展到面板数据。按时间戳分组可确保一个交易周期的所有货币对观测都落在同一折；
# 否则，某折中的干扰项模型可能用另一货币对同一交易周期的结果为当前货币对计算残差。清除间隔会删除折边界两侧
# 结果窗口与边界重叠的行，因为在最后一个训练周期计算的 21 周期前向收益，仍会在最初的验证周期内实现——折边界
# 分隔的是决策时间，而非这些决策被评分时所用的结果窗口。
#
# 安慰剂会在每个货币对内部置换连续区块，而非打乱各行，因为相邻行之间有两种不同的依赖关系，区块必须同时覆盖
# 二者。重叠标签会在结果预测期内连接各行；处理变量自身的构造也会连接各行：`mom_skip_recent` 是从 `t-252`
# 到 `t-21` 的收益，因此每个值覆盖 231 个交易周期，相邻值会重叠其中 230 个。`setup.yaml` 中的
# `causal.treatment_window` 声明为 252，即任一数值读取的最早价格位置。它是该表达式中三个数值里最大的一个，
# 因而无论如何解读算式，都能覆盖 231 个交易周期的依赖。区块长度取该窗口和标签缓冲区中的较大者。
#
# 下表会将本次运行使用的区块长度与其必须覆盖的两个尺度并列显示，以便检查而非盲目信任该选择。在公开 issue #623
# 之前，区块长度只按标签缓冲区设置：面对依赖跨度达 231 个交易周期的处理变量，却使用 1、5 和 21 个交易周期的
# 区块。这已接近独立打乱，破坏了置换原本要保留的依赖关系，缩窄安慰剂分布，并使 `refutation_p` 看起来比证据
# 实际支持的结果更强。

# %%
pl.DataFrame(
    {
        "label": list(computations),
        "cross_fitting_folds": [c["cv"]["n_folds"] for c in computations.values()],
        "embargo_periods": [c["cv"]["embargo_periods"] for c in computations.values()],
        "fold_unit": [c["cv"]["fold_unit"] for c in computations.values()],
        # 区块必须覆盖的两个尺度，以及最终由其中哪一个决定区块长度。该信息从已解析规格读取，而非从 setup.yaml
        # 读取，因此表格显示的是本次运行实际使用的设置，而非文件要求的设置。`label_horizon_steps` 是结果
        # 预测期，也是 HAC 带宽据以设定的尺度；`label_buffer_steps` 是交叉验证间隔，且有意声明得更长。
        # 二者是不同数量，不能仅依据其中任一个设置区块长度。
        "label_buffer_steps": [
            c["refutation"]["label_buffer_steps"] for c in computations.values()
        ],
        "label_horizon_steps": [
            c["refutation"]["label_horizon_steps"] for c in computations.values()
        ],
        "treatment_window_steps": [
            c["refutation"]["treatment_window_steps"] for c in computations.values()
        ],
        "placebo_method": [c["refutation"]["method"] for c in computations.values()],
        "placebo_block_size": [c["refutation"]["block_size"] for c in computations.values()],
        "block_size_basis": [c["refutation"]["block_size_basis"] for c in computations.values()],
        "analysis_rows": [c["analysis_population"]["n_rows"] for c in computations.values()],
        "analysis_timestamps": [
            c["analysis_population"]["n_timestamps"] for c in computations.values()
        ],
        "analysis_key_digest": [
            c["analysis_population"]["key_digest"] for c in computations.values()
        ],
    }
)

# %% [markdown]
# <a id="estimate-or-reload-the-causal-result"></a>
#
# ## 估计或重新加载因果结果
#
# 只有拟合返回有限效应和 HAC 标准误后才会登记结果。若缺少处理变量、混杂变量或有效分析样本，会在写入任何因果
# 记录之前失败。

# %% tags=["results"]
results = {}
for label, resolved in resolutions.items():
    result = resolved.run()
    if not result.complete:
        raise RuntimeError(f"the causal result for {label} is incomplete")
    # 比较影响身份的计算内容，而非完整规格。`provenance` 记录登记该结果的运行所处的 git commit，因此完整规格比较
    # 会在任何提交之后的重跑中失败——这相当于断言此后没有发生过提交，而这并非因果估计本身的性质。
    if result.spec["computation"] != resolved.spec["computation"]:
        raise RuntimeError(f"the registered causal computation for {label} differs")
    reloaded = requests[label].resolve().run()
    if reloaded.hash != result.hash:
        raise RuntimeError(f"reloading the causal request for {label} changed its identity")
    results[label] = result

if len({result.hash for result in results.values()}) != len(labels):
    raise RuntimeError("two configured labels resolved to one causal identity")

for label, result in results.items():
    print(f"Registered causal identity, {label}: {result.hash}")
print("Effect estimates and their interpretation are reported in 12_model_analysis.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 处理变量、混杂变量、时间结构和反证设置都属于估计目标的一部分。
# - 无效规格会在修改登记表之前失败。
# - 因果结果与预测检查点和回测候选项保持区分。

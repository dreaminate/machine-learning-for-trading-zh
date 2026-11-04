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
# <a id="cme-futures-tabular-deep-learning"></a>
#
# # CME 期货：表格数据深度学习
#
# TabM 对与线性模型、梯度提升模型相同的时点特征行应用参数高效的神经网络集成。已声明配置改变模型容量，同时沿用 `05_evaluation` 规定的前向验证折和标签约定。
#
# 共享运行器会发布每个已声明训练轮次检查点的拟合权重及其准确验证覆盖范围。`13_backtest` 中的等权验证回测会评估所有检查点，并按夏普比率选择。
#
# 前置要求：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="why-a-neural-network-on-a-feature-table-at-all"></a>
#
# ## 为什么要在特征表格上使用神经网络？
#
# 深度学习凭借图像、音频和文本建立了声誉，因为这些输入具有网络可以利用的结构：相邻像素彼此关联，词语有顺序，模型结构也围绕这些特性设计。
# 人工构造的特征表格没有这些属性。列顺序可以任意调整而不改变含义；既没有卷积可以利用的局部结构，也没有供循环网络遍历的序列。
#
# 对这类输入，梯度提升树仍是需要超越的基准；它们经常胜过神经网络，因此“表格数据深度学习”仍是活跃研究领域，而非已有定论。树可以不经预处理处理混合尺度，
# 几乎不费代价地忽略无关列，还能依据阈值切分——这恰好对应许多真实特征关系的形态：变量超过某个水平才会产生影响，低于该水平则不会。
#
# 因此本阶段要检验的是一个具体问题，而非预设结论：在当前面板和这些特征上，神经网络能否发现 `07_gbm` 中树模型未发现的内容？
# 本阶段读取相同的时点特征行，并沿用相同的验证折和标签约定，因此比较可以隔离出模型家族的影响。
#
# <a id="what-tabm-is-doing-differently"></a>
#
# ### TabM 的不同之处
#
# 提高神经网络可靠性的直接办法是训练多个网络再取平均，以降低初始化和优化器搜索路径带来的方差。显而易见的代价是，训练 k 个模型需要 k 倍的计算量和内存。
#
# TabM 是一种参数高效的集成方法：它训练的行为类似多个模型，但大部分权重由这些模型共享，因此取平均的成本接近单个模型。
# 这在当前小面板上比在大数据集上更重要，因为最可能出问题的不是偏差而是方差——小型、含噪特征表上的单个网络可能因初始化不同而落在完全不同的位置，
# 这些结果之间的差异甚至可能超过正在测量的优势。
#
# 已声明配置中的 `varies model capacity` 是对同一问题的另一半回应。容量决定在拟合训练行与向样本外泛化之间如何取舍；在含噪面板上，最佳容量通常远小于直觉所想。
# 声明多个容量并交由回测选择，可以避免凭猜测作决定。
#
# 与 `07_gbm` 比较时有一点值得说明：神经网络需要标准化特征，树模型则不需要。因此，尽管两种模型读取相同的列，它们实际接收的输入并不完全相同；
# 结果差异部分来自预处理，而不完全是模型家族本身造成的。这一点不可避免——混合尺度的特征若不标准化，神经网络无法训练——但在将差异完全归因于模型表达能力之前，
# 应先了解这一点。
#
# <a id="why-every-checkpoint-is-published"></a>
#
# ### 为什么发布每个检查点
#
# 神经网络拟合过程是一条轨迹，而非单个模型：它会经过一系列状态，最终保留哪一个状态与选择模型结构同样重要。运行器会发布每个已声明训练轮次检查点对应的拟合权重及验证覆盖率，
# `13_backtest` 会像选择其他配置一样，按夏普比率从中作出选择。
#
# 发布所有检查点，而非挑出一个，才是诚实的做法。根据验证集表现挑选最佳训练轮次，再报告该模型的验证表现，相当于在要报告的数值内部进行了选择；
# 即使是人工挑选，而非搜索程序挑选，也不改变这一点。预先声明检查点，就会将这种选择纳入同一筛选流程和同一试验次数统计；下游计算 Deflated Sharpe 时必须据此校正，
# 因此这些试验次数并非免费。

# %%
"""拟合已声明的 CME 期货 TabM 模型集合。"""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    model_request_catalog,
    open_study,
    product_universe_table,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_catalog,
    run_resolved_model_requests,
)
from case_studies.research import SUPERSEDES_LIVE, supersedes_for_run

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 表示本次运行要延续以该模型集合名称发布的版本谱系。
# `SUPERSEDES_LIVE` 可以表达这一意图而不必填写哈希：若重新运行后的成员发生变化，必须说明要取代的版本；直接填写哈希时，则必须与登记表每次发布后更新的值一致。
# `supersedes_for_run` 会对照登记表解析该声明，并在提供它会遭到拒绝的情况下将其留空——例如读者的干净检出目录、调用方自选的 `POPULATION_NAME` 或预览运行。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE
# 拟合所用设备。留空表示使用该模型集合发布时所用的设备。
DEVICE: str = ""
# 本次运行要发布到的模型集合。留空表示发布到标准集合；采用其他设备运行时不得这样做。
POPULATION_NAME: str = ""

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的运行请求
#
# 两个已配置的收益期限都会显示在同一请求表中。预览运行若限制训练轮数或验证折，必须通过 `PREVIEW_REDUCTIONS` 设置；这会改变运行身份，并将输出排除在标准目录之外。
#
# 将运行缩减记录在身份中，而非仅用标志位，是避免之后把缩减运行误认为正式运行的关键。预览若只训练两个轮次，而非按照已声明计划训练，仍会生成真实预测集和真实指标；
# 数值本身不会表明它们只来自部分工作。由于缩减参数参与哈希计算，缩减运行的行不会与标准行解析成相同身份，不能替代标准结果，也不会进入回测读取的目录。
#
# 另一种方案是设置布尔值来标记“这是预览运行”；只要有人查询登记表时没有检查该标记，它就会失效，导致排行榜悄然出错，而非明显报错。
#
# **TabM 在 GPU 上运行，请求会明确声明这一点，而非继承默认值。** 若不设置覆盖值，共享适配器会回退到字面值 `"cuda"`；该值写在 `case_studies/utils/tabular_dl.py` 中，
# 若设备不可用，`resolve_torch_device` 会抛出 `CUDA was requested but is unavailable`，而不会悄悄改用 CPU。把设备写在请求中，读者就能直接看到这一要求。
# 有无该覆盖值时，已解析规格的哈希相同，因此这里只是明确写出已发布运行原本采用的配置。
#
# 同一网络在 GPU 和 CPU 上训练时，求和顺序不同，最终权重也会不同；因此设备属于拟合模型本身，必须纳入计算身份，而不能只作为附属信息。
# `PUBLISHED_DEVICE` 是本模型集合拟合时所用设备，标准模型集合不接受其他设备。没有 NVIDIA 显卡的读者可设置 `DEVICE="cpu"`，并传入自定义 `POPULATION_NAME`，
# 将同一网格拟合到自己的模型集合中；该集合的行不会进入回测读取的目录。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r}, which is not the {PUBLISHED_DEVICE!r} this "
        f"population was published on, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

population_name = POPULATION_NAME or "cme_futures-tabular_dl-validation-v1"

study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog("tabular_dl", labels=ALL_LABELS)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
universe = product_universe_table()
universe

# %%
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行并验证
#
# 共享 TabM 适配器会强制执行折内预处理、固定随机种子训练、拟合状态持久化、检查点成员关系以及预测资格要求。
#
# **折内预处理是列表中最容易出错的一项。** 网络需要标准化输入，也就是减去均值、除以尺度；二者都是估计值。若在整个面板上估计，再应用到每一折，就会发生泄漏：
# 训练行会用一个已反映验证期的均值居中，最终预测也就建立在模型本不该拥有的数据摘要上。这种泄漏很小且不可见——预测数据框上的断言无法发现，因为泄漏量只是两个不会出现在输出中的数值。
# 因此适配器会在每个训练折内重新拟合缩放器。
#
# **固定随机种子的训练让结果可重复，而非仅是一次随机抽样。** 相同配置使用不同种子会得到不同结果；在这么大的面板中，这种差异可能与回测试图衡量的配置差异相当。
# 固定种子不会让模型更好；它使结果可归因于配置而非随机抽样，这是比较配置的前提。
#
# 这也是为何种子属于已解析规格，而非笔记本常量。若种子只传给训练调用，它就会变成一个改变了、却不改变身份的旋钮：修改种子后，登记表仍会返回旧种子拟合的结果，
# 笔记本却声称使用了新种子。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=supersedes_for_run(
            study,
            population_name=population_name,
            declared=SUPERSEDES_POPULATION,
            execution_tier=EXECUTION_TIER,
        ),
    )
else:
    if WORKSPACE is None or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("label", "config_name", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("TabM execution returned a partial prediction")
catalog

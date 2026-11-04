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
# <a id="causal-inference-library-decision-guide"></a>
#
# # 因果推断程序库选择指南
#
# **第 15 章：使用机器学习进行因果估计**
# **Docker 镜像**：`ml4t`
# **章节参考**：方法选择指南见第 15.1 节（表 15.1）。
#
# <a id="purpose"></a>
#
# ## 目的
# 第 15 章使用五个 Python 程序库，它们之间并非相互竞争。本 notebook 将因果问题映射到适合回答该问题的程序库，并展示各库要求的 API 输入：处理变量、结果变量、控制变量和因果图。
#
# <a id="why-the-estimates-below-are-not-a-benchmark"></a>
#
# ## 为什么下方的估计值不能作为基准比较
#
# 多个程序库使用同一组合成样本，这很容易让人想要对结果进行排名，但四项差异使这种比较不成立：
#
# 1. **问题不同。** 效应估计（EconML、DoWhy、CausalML）从因果结构出发，量化某种效应；结构发现（Tigramite、causal-learn）则从数据出发，提出一种结构。
# 2. **处理变量类型不同。** EconML 和 DoWhy 可直接处理连续处理变量；CausalML 则针对二元和离散干预设计。
# 3. **估计目标不同。** **Estimand（估计目标）**是分析要估计的量。为了适配 CausalML 而将连续处理变量二值化，会使估计目标从边际效应变为高组与低组之间的差异。
# 4. **假设不同。** 每个程序库对数据生成过程以及剩余混杂因素都有不同要求。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - LO1：根据因果问题选择适合的程序库。
# - LO2：将表 15.1 中的选择指南应用于自己的问题。
# - LO3：读懂各程序库要求的 API，并确定哪个参数用于传入控制变量。
# - LO4：区分效应估计与结构发现。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：无（合成数据具有已知的数据生成过程）。
# - **后续内容**：每个程序库都有对应的 notebook：
#   - EconML：[`03_econml_dml`](03_econml_dml.ipynb)、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)。
#   - DoWhy：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)。
#   - BSTS：[`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb)。
#   - Tigramite：[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)。
#   - causal-learn：[`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb)。
#
# <a id="libraries-covered"></a>
#
# ## 涵盖的程序库
# **效应估计**：已知因果结构：
# 1. **EconML**（Microsoft）：适用于连续或二元处理变量的双重机器学习（DML）和元学习器。
# 2. **DoWhy**（Microsoft/Amazon）：显式因果图、效应识别和反驳检验。
#
# **结构发现**：提出因果图：
# 3. **Tigramite**：用于时间序列的 PCMCI。
# 4. **causal-learn**（CMU）：适用于同期和滞后结构的 PC、FCI、GES、LiNGAM 和 Granger 方法。
#
# **另有提及**：CausalML（处理二元处理变量，本章不使用）；tfp-causalimpact（用于事件研究的贝叶斯结构时间序列，在 `06_fed_announcement_bsts` 中使用）。
#
# **预备条件**：无。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 本 notebook 中的定义 |
# |---|---|
# | 单位 | 合成观测（已知 DGP 生成的 1,000 个独立同分布行中的一个） |
# | 处理变量 | `momentum`（连续变量），部分由 `volatility` 和 `regime` 驱动 |
# | 结果变量 | `returns`（连续变量），由处理变量和混杂因素驱动；真实平均处理效应（ATE）绑定到下方的 `TRUE_ATE` |
# | 控制变量（EconML 中的 W） | `volatility`、`regime`，二者都会混杂处理变量与结果之间的关系 |
# | 效应修饰变量（X） | 无；此处目标是常数 ATE，而 `04_dml_crypto_regime` 使用 X 表示市场状态异质性 |
# | 效应识别假设 | 合成 DGP 完全可观测，因此按设计不存在未观测混杂 |
# | 主要失败模式 | 效应识别本身没有失败模式；本 notebook 只是 API 冒烟测试，并非实证发现 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""因果推断程序库选择指南：为问题选择合适的因果推断程序库。"""

import warnings
from importlib.metadata import PackageNotFoundError, version

import networkx as nx
import numpy as np
import pandas as pd

from utils.reproducibility import set_global_seeds

# 此处按类别和模块分别屏蔽两条第三方程序库导入时的警告：DoWhy 0.14 会编译包含未转义反斜杠的正则表达式和文档字符串；pydot 则调用了已被 pyparsing 重命名的方法。收敛和数值警告仍会显示。
warnings.filterwarnings("ignore", category=SyntaxWarning, module=".*dowhy")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydot")

# networkx 3.x 移除了 nx.algorithms.d_separated；DoWhy 0.14 仍会调用它。
# 因此，在导入 DoWhy 之前，将重命名后的替代方法绑定到旧名称。
if not hasattr(nx.algorithms, "d_separated"):
    nx.algorithms.d_separated = nx.d_separation.is_d_separator


# %% tags=["parameters"]
# 生产默认值——Papermill 会在 CI 测试时注入覆盖值
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="check-library-availability"></a>
#
# ## 检查程序库是否可用
#
# 若程序库能够成功导入，即视为可用。版本号从已安装发行包的元数据获取，而非从程序库本身读取，因为这五个程序包中有三个没有版本属性。

# %%
lib_checks = [
    ("EconML", "econml", "econml"),
    ("DoWhy", "dowhy", "dowhy"),
    ("CausalML", "causalml", "causalml"),
    ("Tigramite", "tigramite", "tigramite"),
    ("causal-learn", "causallearn", "causal-learn"),
]

libraries = {}
for name, module_name, dist_name in lib_checks:
    try:
        __import__(module_name)
    except ImportError:
        libraries[name] = None
        continue
    try:
        libraries[name] = version(dist_name)
    except PackageNotFoundError:
        libraries[name] = "installed"

status_df = pd.DataFrame(
    [
        {"Library": k, "Version": v or "not installed", "Available": v is not None}
        for k, v in libraries.items()
    ]
).set_index("Library")
status_df

# %% [markdown]
# <a id="generate-common-demonstration-data"></a>
#
# ## 生成共用演示数据
#
# 同一组合成数据会经过所有程序库，以便并列展示各自的 API 调用。`volatility` 和 `regime` 同时影响处理变量和结果变量，因此构成混杂因素：若不加调整，直接用 `momentum` 回归 `returns`，估计结果会同时包含它们的影响和处理变量本身的影响。

# %%
n = 1000

# 混杂因素
volatility = rng.exponential(0.02, n)
regime = rng.binomial(1, 0.6, n)

# 处理变量（momentum）——受混杂因素影响
momentum = 0.5 * regime - 2 * volatility + rng.normal(0, 0.1, n)

# 结果变量（returns）——受混杂因素和处理变量共同影响
TRUE_ATE = 0.02  # momentum 的系数，是下方所有估计器共同估计的目标
returns = TRUE_ATE * momentum + 0.1 * regime - 3 * volatility + rng.normal(0, 0.02, n)

df = pd.DataFrame(
    {
        "momentum": momentum,
        "returns": returns,
        "volatility": volatility,
        "regime": regime,
    }
)

print(f"Test data: {df.shape[0]:,} obs, true ATE = {TRUE_ATE}")
df.head()

# %% [markdown]
# 处理变量中几乎没有独立变异：剔除 `volatility` 和 `regime` 的影响后，`momentum` 剩余部分就是其自身的噪声项。这一点而非效应大小，决定了各估计器能够多精确地测量 ATE，因此下方每个估计值都会附带区间。

# %% [markdown]
# <a id="1-econml-microsoft"></a>
#
# ## 1. EconML（Microsoft）
#
# EconML 可拟合**双重机器学习**（DML）：一个模型根据控制变量预测结果变量，另一个根据控制变量预测处理变量，再利用两者的残差估计处理效应。它可以处理连续或二元处理变量，并能建模异质效应，因此适用于研究效应大小及其变化规律的问题。
#
# 已知调整变量集合但尚未绘制因果图时，可以使用该方法。

# %%
if libraries["EconML"]:
    from econml.dml import LinearDML
    from sklearn.ensemble import GradientBoostingRegressor

    Y = df["returns"].to_numpy()
    T = df["momentum"].to_numpy()
    W = df[["volatility", "regime"]].to_numpy()  # 用于残差化的控制变量

    dml = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
        model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
        cv=3,
        random_state=SEED,
    )
    dml.fit(Y, T, W=W)

    econml_ate = float(dml.ate())
    econml_lo, econml_hi = (float(b) for b in dml.ate_interval(alpha=0.05))
    print(f"EconML ATE: {econml_ate:.6f}  95% CI [{econml_lo:.6f}, {econml_hi:.6f}]")
else:
    econml_ate = econml_lo = econml_hi = None
    print("EconML not available")

# %% [markdown]
# 在 EconML 的 DML 接口中，混杂变量应作为 `W` 输入，用于残差化；它们不是用于建模处理效应异质性的效应修饰变量 `X`。若只估计经调整的 ATE，这一区别不会改变答案；但若要判断效应是否随市场状态变化，区别就很重要。`04_dml_crypto_regime` 使用了 `X`。
#
# `cv=3` 会随机切分样本；由于此处各行按构造相互独立同分布，因此该做法有效。对于时间序列，切分必须遵守时间顺序，否则结果模型会从未来数据中学习；`03_econml_dml` 则采用 walk-forward 方法。

# %% [markdown]
# <a id="2-dowhy-microsoftamazon"></a>
#
# ## 2. DoWhy（Microsoft/Amazon）
#
# DoWhy 要求预先提供因果图，先据此推导估计目标，然后才进行估计。显式写出因果图正是其关键：调整变量集合由明确陈述的假设推导而来，而非任意选择；同时，也为反驳检验提供了可扰动的对象。
#
# 当假设必须清晰且可检验时，应使用该方法；这也是大多数研究场景的要求。

# %%
if libraries["DoWhy"]:
    from dowhy import CausalModel

    # 指定因果图
    causal_graph = """
    digraph {
        volatility -> momentum;
        volatility -> returns;
        regime -> momentum;
        regime -> returns;
        momentum -> returns;
    }
    """

    model = CausalModel(
        data=df,
        treatment="momentum",
        outcome="returns",
        graph=causal_graph,
    )

    identified_estimand = model.identify_effect()
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
    )

    dowhy_ate = float(estimate.value)
    dowhy_lo, dowhy_hi = (float(b) for b in np.asarray(estimate.get_confidence_intervals()).ravel())
    print(f"DoWhy ATE: {dowhy_ate:.6f}  95% CI [{dowhy_lo:.6f}, {dowhy_hi:.6f}]")
else:
    dowhy_ate = dowhy_lo = dowhy_hi = None
    print("DoWhy not available")

# %% [markdown]
# <a id="estimand-vs-estimator"></a>
#
# ### Estimand 与 estimator
#
# **Estimand** 是目标量，**estimator** 则是为其计算数值的过程。两个程序库可能因使用不同估计器估计同一个目标量而报告不同数值，也可能是因为它们针对不同的目标量；只有前一种情况涉及准确度比较。
#
# | 估计目标 | 描述 | 程序库 |
# |---|---|---|
# | $E[Y \mid do(T = t+1)] - E[Y \mid do(T = t)]$ | 连续处理变量的边际效应 | EconML、DoWhy |
# | $E[Y \mid do(T = 1)] - E[Y \mid do(T = 0)]$ | 二元处理效应，高组相对于低组 | CausalML |
#
# 若当前数据无法识别某个估计目标，任何估计器都无法恢复它。对混杂比较拟合灵活模型，只会对错误的问题给出精确答案。

# %% [markdown]
# <a id="3-other-libraries-referenced-in-the-chapter"></a>
#
# ## 3. 本章提及的其他程序库
#
# **CausalML**（Uber）使用 S、T、X 和 R 学习器进行增量效应估计，尤其适用于实验和营销中常见的二元或离散干预。它也可以处理连续处理变量，但这并非该程序库的主要用途。第 15 章处理连续处理变量和事件研究，因此选择指南中会列出 CausalML，但不提供完整示例；增量效应场景见 [CausalML 文档](https://causalml.readthedocs.io/)。
#
# **tfp-causalimpact** 拟合贝叶斯结构时间序列模型，需要结果序列的事前时段来构造反事实；此处的横截面样本不具备该数据。`06_fed_announcement_bsts` 会将其应用于美联储公告事件。

# %% [markdown]
# <a id="4-library-comparison-summary"></a>
#
# ## 4. 程序库比较总结
#
# 下表列出本章提及的所有程序库及其使用位置。


# %%
def build_library_comparison():
    """构造程序库比较表，展示第 15 章涉及的内容。"""
    comparison_data = [
        {
            "Library": "EconML",
            "Use": "Effect estimation",
            "Treatment": "Continuous/Binary",
            "Key Feature": "DML, metalearners",
            "Notebook": "03_econml_dml, 04_dml_crypto_regime",
        },
        {
            "Library": "DoWhy",
            "Use": "Effect estimation",
            "Treatment": "Continuous/Binary",
            "Key Feature": "Graph, identification, refutation",
            "Notebook": "02_dowhy_causal_graph",
        },
        {
            "Library": "CausalML",
            "Use": "Uplift/CATE",
            "Treatment": "Binary/discrete (focus)",
            "Key Feature": "S/T/X/R learners",
            "Notebook": "(not used in this chapter)",
        },
        {
            "Library": "tfp-causalimpact",
            "Use": "Event study",
            "Treatment": "Binary event",
            "Key Feature": "BSTS counterfactual",
            "Notebook": "06_fed_announcement_bsts",
        },
        {
            "Library": "Tigramite",
            "Use": "Time-series discovery",
            "Treatment": "N/A",
            "Key Feature": "PCMCI",
            "Notebook": "07_tigramite_time_series",
        },
        {
            "Library": "causal-learn",
            "Use": "Discovery",
            "Treatment": "N/A",
            "Key Feature": "PC, FCI, GES, LiNGAM, Granger",
            "Notebook": "08_neural_causal_discovery",
        },
    ]
    return pd.DataFrame(comparison_data).set_index("Library")


comparison_df = build_library_comparison()
comparison_df

# %% [markdown]
# Tigramite 和 causal-learn 用于学习因果图；EconML 和 DoWhy 则在确定因果图或调整变量集合后量化效应。因此，结构发现是在效应估计之前进行，而不是取代估计；发现结果是一组需要检验的假设，而非可以直接相信的结构。
#
# 本章提及的两种结构发现方法并非通过程序库调用。NOTEARS 会在可微无环约束下进行连续优化，以学习同期因果图；本章根据 Zheng 等（2018）在 `08_neural_causal_discovery` 中直接实现了该方法，causal-learn 并未提供它。Granger 因果检验在该 notebook 中用作预测基线。causal-learn 则提供 VAR-LiNGAM 拟合，可根据非高斯残差恢复滞后和同期结构。

# %% [markdown]
# <a id="5-selection-guide"></a>
#
# ## 5. 选择指南
#
# 第 15.1 节以表格整理了方法选择，这里将其复现。首先要问因果图是否已知，因为这决定了问题属于效应估计还是结构发现。
#
# | 因果图已知？ | 处理变量类型 | 方法 | 程序库 |
# |---|---|---|---|
# | 是 | 二元或连续 | 后门调整 | DoWhy |
# | 是 | 连续 | DML | EconML |
# | 是 | 某一时点的二元处理 | BSTS | tfp-causalimpact |
# | 是 | 二元或离散的增量效应 | 元学习器 | CausalML |
# | 否 | 不适用 | PCMCI | Tigramite |
# | 否 | 不适用 | VAR-LiNGAM | causal-learn |
# | 否 | 不适用 | NOTEARS | 在 `08_neural_causal_discovery` 中实现 |
#
# 解读表格上半部分：DoWhy 和 EconML 都需要能够识别效应的调整变量集合，区别在于提供方式。DoWhy 接收因果图并据此推导调整集合；EconML 则直接接收控制变量，并使用机器学习模型拟合。二者都无法绕过效应识别假设，因此“没有因果图”意味着应先做结构发现，而非优先选择某个效应估计器。
#
# 解读表格下半部分：方法按同期结构和滞后结构划分，而非按横截面和时间序列划分。PCMCI 和 VAR-LiNGAM 都会分析时间滞后依赖，`08_neural_causal_discovery` 会在相同股票范围上运行二者；NOTEARS 则用于发现单个横截面内部的结构。

# %% [markdown]
# <a id="6-effect-estimates-and-what-they-support"></a>
#
# ## 6. 效应估计及其支持的结论
#
# 此处 EconML 和 DoWhy 估计的是同一个 estimand，因此二者的估计值以及它们与已知真实 ATE 之间的比较均有意义。每个估计值都附有置信区间，最后一列则标明区间是否覆盖真实值。

# %%
rows = [
    {
        "Method": "True ATE",
        "Estimate": TRUE_ATE,
        "95% CI": "-",
        "Abs. error": 0.0,
        "Covers true ATE": "-",
    }
]
if econml_ate is not None:
    rows.append(
        {
            "Method": "EconML (DML)",
            "Estimate": econml_ate,
            "95% CI": f"[{econml_lo:.4f}, {econml_hi:.4f}]",
            "Abs. error": abs(econml_ate - TRUE_ATE),
            "Covers true ATE": bool(econml_lo <= TRUE_ATE <= econml_hi),
        }
    )
if dowhy_ate is not None:
    rows.append(
        {
            "Method": "DoWhy (Backdoor)",
            "Estimate": dowhy_ate,
            "95% CI": f"[{dowhy_lo:.4f}, {dowhy_hi:.4f}]",
            "Abs. error": abs(dowhy_ate - TRUE_ATE),
            "Covers true ATE": bool(dowhy_lo <= TRUE_ATE <= dowhy_hi),
        }
    )

estimates_df = pd.DataFrame(rows).set_index("Method")
estimates_df

# %% [markdown]
# 应先看覆盖列，再看误差列。绝对误差同时包含抽样噪声和偏差，单个估计值无法区分两者，因此估计值与真实 ATE 的差距本身并不能证明调整失败。置信区间反映估计器对自身精度的判断：只要区间覆盖真实值，即使点估计相距较远，也与真实值相容。区间未覆盖并不能作相反推断：即使调整完全正确，设计为在 20 个样本中覆盖 19 次的区间仍会有一次漏掉真实值，因此一次未覆盖本身不能说明问题。区间是否校准，需要通过重复抽样评估，而本 notebook 只展示一次抽样。
#
# 单次样本最多只能支持上述结论。两个模型都在相同的 1,000 个观测值上拟合，因此误差会共同变化；一次抽样无法支持任何排名。CausalML 若将处理变量二值化，回答的就是另一个问题，因此其数值不可比较，表中也未列出。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# <a id="choosing-a-library"></a>
#
# ### 如何选择库
#
# 1. **问题决定方法家族。** 给定结构后的效应估计：EconML、DoWhy、CausalML。结构发现：Tigramite、causal-learn。
# 2. **处理变量决定家族内的工具。** 连续处理：EconML DML 或 DoWhy。二元或离散处理的 uplift：CausalML 或 EconML。单个有明确日期的事件：BSTS。
# 3. **数据形态决定结构发现方法。** 多变量序列中的滞后依赖：PCMCI 或 VAR-LiNGAM。横截面内的同期结构：NOTEARS。
#
# <a id="methodological-notes"></a>
#
# ### 方法说明
#
# - **不同估计目标不能直接比较。** 连续处理的 ATE 与二值化处理的 uplift 估计回答不同问题。
# - **先发现，再估计。** 发现的图是一项假设；后续估计器会继承发现步骤中的错误。
# - **两者可以结合。** 在 DoWhy 中指定图、再用 EconML 估计是常见模式；DoWhy 可以直接调用 EconML 估计器。
#
# <a id="going-deeper"></a>
#
# ### 深入学习
#
# 本笔记本展示 API 的调用形式。后续笔记本补充这里略过的部分：按时间拆分、考虑面板结构的标准误、反驳检验和敏感性分析。
# - **DML**：[`03_econml_dml`](03_econml_dml.ipynb)、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)
# - **BSTS 事件研究**：[`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb)
# - **DoWhy 反驳检验**：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)
# - **时间序列结构发现**：[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)
# - **NOTEARS 与 VAR-LiNGAM**：[`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb)

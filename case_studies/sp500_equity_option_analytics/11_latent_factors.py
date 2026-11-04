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
# <a id="option-analytics-five-ways-to-say-the-cross-section-moves-together"></a>
#
# # 期权分析：描述横截面共同变动的五种方法
#
# 到目前为止，每个模型都根据某只股票自身的特征预测该股收益。潜在因子模型族从另一个出发点切入：假设一周内任何一只股票的大部分变化，都来自它所暴露的少数共同变动。那么需要估计的对象就是这些变动及每只股票对它们的暴露，再据此推出预测。
#
# **这一思路可以用多种估计方法实现，本案例研究拟合其中五种。**它们分别在不同的 notebook 中发布，而不是合并发布，因为这些方法在可使用的信息和拟合目标上各不相同；若混在一张表中，恰好会掩盖值得关注的区别：
#
# | Notebook | 模型 | 暴露来自 | 拟合目标 |
# | --- | --- | --- | --- |
# | [`11a_pca`](11a_pca.ipynb) | `pca` | 仅使用收益面板 | 刻画该面板 |
# | [`11b_ipca`](11b_ipca.ipynb) | `ipca` | 对特征作线性映射 | 刻画该面板 |
# | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | `cae` | 对特征应用网络 | 刻画该面板 |
# | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | `sdf` | 无暴露——定价核 | 为横截面定价 |
# | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | `sae` | 对特征应用网络 | 刻画该面板 *并*进行预测 |
#
# **先纵向阅读第三列，再横向阅读第四列。**前三行只在一个映射的函数形式上不同，因此构成清晰的序列：无条件、线性、非线性。第四行提出的是不同问题，而非不同形式。第五行则是在第三行的损失函数中加入远期收益，因此 `11c` 和 `11e` 是该模型族中唯一受控的一对。
#
# **本 notebook 不对它们排序。**它读取同组 notebook 发布的五个模型群组，检查它们合起来是否覆盖训练菜单声明的所有模型，并将验证 IC 并列展示，以便一次查看整个模型族。模型选择会在 [`14_backtest`](14_backtest.ipynb) 中依据验证回测夏普率，在每个模型的每个检查点之间进行，而非依据此处展示的 IC。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明五种估计方法的共同点，以及它们在哪两个维度上存在差异。
# - 检查分散在多个 notebook 中的模型族是否覆盖其声明菜单，并在未覆盖时发现这一点。
# - 阅读模型族层面的 IC 比较，而不将其当作选择结果。
#
# **书中参考**：第 14 章（潜在因子模型），第 14.2 至 14.6 节。
#
# **前置条件**：五个同组 notebook 均已运行并发布模型群组。本 notebook 只读取注册表，不进行拟合。
#
# **写出内容**：无。本 notebook 只读展示五个 sibling notebook 登记的内容。

# %%
"""将已发布的五个潜在因子模型群组作为一个模型族视图读取。"""

import re

import plotly.graph_objects as go
import polars as pl

from case_studies.research import PredictionCatalog, configured_model_menu, open_study
from case_studies.utils.notebook_contracts import declared_population_members
from utils.paths import REPO_ROOT
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-does-the-familys-split-cover-its-menu"></a>
#
# ## 1. 该模型族的拆分是否覆盖了菜单？
#
# 在一个 notebook 中拟合的模型族不会悄然漏掉模型：notebook 会加载菜单并拟合其中列出的模型。若模型族拆分到五个 notebook 中，就可能发生漏项，因为每个 notebook 只命名自己发布的模型，而没有任何检查会核对这些模型的并集。如果训练菜单新增了模型，却没有 notebook 发布它，该模型就永远不会被拟合；下游唯一的迹象只是模型族看起来比实际更小。
#
# 因此，此处会检查这些模型的并集。每个同组 notebook 都会在参数单元格中声明 `MODEL_NAME`；这些 notebook 是从仓库中以**源文件**形式读取的，而不是从案例研究的数据目录读取，因为 `ML4T_OUTPUT_DIR` 会重定向后者，届时 glob 将找不到任何文件。若 glob 结果为空，代码会直接报错，而不是报告所有已声明模型都无人认领——这代表两种不同故障，否则它们看起来会完全一样。

# %%
notebook_dir = REPO_ROOT / "case_studies" / CASE_STUDY_ID
siblings = sorted(notebook_dir.glob("11[a-z]_*.py"))
if not siblings:
    raise RuntimeError(f"no latent-factor sibling notebooks found under {notebook_dir}")

claimed: dict[str, str] = {}
for path in siblings:
    match = re.search(r'^MODEL_NAME\s*=\s*"([^"]+)"', path.read_text(), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{path.name} declares no MODEL_NAME in its parameters cell")
    claimed[match.group(1)] = path.name

menu = configured_model_menu(CASE_STUDY_ID).filter(pl.col("family") == "latent_factors")
declared_models = set(menu.get_column("config_name"))
if declared_models != set(claimed):
    raise RuntimeError(
        f"the training menus declare {sorted(declared_models)} but the notebooks publish "
        f"{sorted(claimed)}; unclaimed {sorted(declared_models - set(claimed))}, "
        f"unmenued {sorted(set(claimed) - declared_models)}"
    )
pl.DataFrame(
    {"config_name": sorted(claimed), "published_by": [claimed[name] for name in sorted(claimed)]}
)

# %% [markdown]
# <a id="2-what-the-five-populations-hold"></a>
#
# ## 2. 五个模型群组包含什么
#
# `PredictionCatalog` 是整个案例研究共同读取的注册表，因此本表中的行与 [`13_model_analysis`](13_model_analysis.ipynb) 读取的行相同，而不是对这些数据的第二次推导。
#
# 各模型的 `checkpoints` 数量从这里开始不同。PCA 和 IPCA 是求解得到的：每折产生一个结果，因此各发布一个检查点。两个自编码器按声明的轮次安排训练。随机贴现因子模型除了发布计划中的轮次，还会发布其库通过读取验证集捕获的状态——这就是它的检查点数显得特殊的原因，也因此 [`11d`](11d_stochastic_discount_factor.ipynb) 将两类检查点分开。

# %% [markdown]
# **注册表保存所有代际，因此本视图必须说明所指的是哪一代。**模型群组不可变：使用修正后的估计器重新拟合相同配置时，会发布一个取代旧快照的新快照，二者仍都可读取。`PredictionCatalog.table()` 不会据此筛选——它会将已退役成员与当前成员一并返回——因此直接从注册表汇总整个模型族，会对每个重新拟合过的配置重复计数；由于被取代的集合也完整，`all_complete` 仍会通过。
#
# 这五个名称分别解析到当前生效的快照，即各自链条中没有被其他快照取代的那个成员；若链条发生分叉，则拒绝继续，而不是猜测。此 notebook 报告的就是这些成员。这里使用名称而非哈希，因此重新拟合后的版本无需修改本 notebook 就会被纳入。
#
# **将注册表筛选到模型群组成员，并不等于检查这些成员是否都已存在。**模型群组会在成员完成拟合前创建，因此中断运行会使某个成员从注册表中缺失，而不是以不完整状态留在其中；下方的 `all_complete` 只根据已到达的行计算，所以仍会通过。下方计算的差集方向相反：检查注册表是否列出了模型群组中不存在的成员。

# %% tags=["results"]
catalog = (
    PredictionCatalog(study)
    .table(include_preview=EXECUTION_TIER == "preview")
    .filter((pl.col("family") == "latent_factors") & (pl.col("split") == "validation"))
)
if catalog.is_empty():
    raise RuntimeError(
        "no latent-factor validation rows are registered; run the five sibling notebooks first"
    )

# 这五个名称会在本研究正在读取的注册表中解析。预览运行和干净克隆不会发布任何模型群组
# ——`activate()` 会创建一个空的预览注册表——而这
# 与已声明名称无法解析是不同状态；后者表示谱系损坏。
# `declared_population_members` 会区分这两种状态；前一种会被报告，之后视图只依赖
# 目录；后一种会在模型族已有登记行时拒绝继续。
declared, population_notes = declared_population_members(
    study,
    # 使用本研究正在读取的注册表，而不是打开本研究时所在的案例目录。在预览模式下二者不同：
    # `study.root` 仍指向规范目录，该目录确实会发布模型群组，
    # 因此查询该目录触发了谱系损坏分支——解析器随后在预览注册表中找不到任何已声明
    # 名称，并在下方注释所说可容忍的状态下拒绝继续。
    # 记录于 2026-09-06，冒烟任务 59。
    study.storage_root(EXECUTION_TIER),
    {model: f"{CASE_STUDY_ID}-{model}-validation-v1" for model in sorted(declared_models)},
    produced={model: catalog.height for model in declared_models},
)
for note in population_notes:
    print(note)

if declared:
    current_members: set[str] = set().union(*declared.values())
    absent = sorted(current_members - set(catalog["prediction_hash"].to_list()))
    if absent:
        raise RuntimeError(
            f"{len(absent)} member(s) of the populations in force are not in the catalog: "
            f"{', '.join(absent[:5])}. A population is published before its members finish "
            "fitting, so an interrupted run leaves the summary below short without saying so."
        )
    retired = (
        catalog.height - catalog.filter(pl.col("prediction_hash").is_in(current_members)).height
    )
    catalog = catalog.filter(pl.col("prediction_hash").is_in(current_members))
    print(
        f"{catalog.height} prediction sets in the five populations in force; "
        f"{retired} superseded rows in the catalog are excluded"
    )
    if catalog.is_empty():
        raise RuntimeError(
            "the current latent-factor populations name no prediction set in the catalog"
        )
else:
    print(f"{catalog.height} registered latent-factor prediction sets, none of them declared")

coverage = (
    catalog.group_by("config_name")
    .agg(
        labels=pl.col("label").n_unique(),
        checkpoints=pl.col("checkpoint_value").n_unique(),
        prediction_sets=pl.len(),
        all_complete=pl.col("complete").all(),
        scored_dates=pl.col("ic_n_days").max(),
    )
    .sort("config_name")
)
if not coverage.get_column("all_complete").all():
    raise RuntimeError("a partial latent-factor prediction set cannot pass to backtesting")
coverage

# %% [markdown]
# <a id="3-the-family-side-by-side"></a>
#
# ## 3. 并列比较模型族
#
# 每个模型、每个标签对应一个点：该模型在该标签的所有已发布检查点中达到的最高验证 IC。**这是一种选择，但此处只为绘图而作。**拥有 10 个检查点的模型有 10 次机会达到高点，而只有一个检查点的模型只有一次，因此图中的模型并非处于同等条件；列内的纵向跨度比列间的排序更能说明问题。
#
# 这张图关注的是整体形态：以期权曲面为条件来估计暴露，是否会改变模型族的表现；以及其中是否有任何模型在任何目标上超过零。观察图形可以回答这两个问题；对模型排序则无法回答。
#
# **此处的 `peak_ic` 是 `ic_mean` 的最大值；对该模型族而言，这一均值按折而非按日计算。**注册表的指标层说明了这一口径，并指出哪个统计量用于推断：基于折的 `ic_t` 是诊断指标；用于推断的统计量是 `ic_t_hac`，它根据每日 IC 序列及其置信区间计算。此处两种读法确实可能不一致——`cme_futures/12_model_analysis` 记录了同一模型族中的一个案例：按 `ic_mean` 排序会选中一个 SDF 检查点，但其按日汇总的 HAC 区间跨越零。
#
# `PredictionCatalog` 不包含 `ic_mean_daily` 或 `ic_t_hac`，因此若不扩展该接口，图表就无法切换到这些指标。应将其视为按一种统一口径比较模型族，而非进行选择：下游没有任何环节依据它作选择，`14_backtest` 则根据验证回测夏普率作出选择。

# %% tags=["results"]
peaks = (
    catalog.group_by("config_name", "label")
    .agg(
        peak_ic=pl.col("ic_mean").max(),
        checkpoints=pl.col("checkpoint_value").n_unique(),
    )
    .sort("config_name", "label")
)
peaks

# %%
model_order = ["pca", "ipca", "cae", "sdf", "sae"]
present_models = [name for name in model_order if name in set(peaks.get_column("config_name"))]
present_models += sorted(set(peaks.get_column("config_name")) - set(present_models))
labels_present = sorted(set(peaks.get_column("label")))

fig = go.Figure()
for index, label in enumerate(labels_present):
    rows = peaks.filter(pl.col("label") == label)
    ordered = pl.DataFrame({"config_name": present_models}).join(rows, on="config_name", how="left")
    fig.add_trace(
        go.Bar(
            x=ordered.get_column("config_name").to_list(),
            y=ordered.get_column("peak_ic").to_list(),
            name=label,
            marker_color=[COLORS["blue"], COLORS["slate"], COLORS["recede"]][index % 3],
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Highest validation IC reached")
fig.update_xaxes(title_text="Model, in the order the notebooks introduce them")
fig.update_layout(
    barmode="group",
    title="Conditioning the exposures on the option surface",
    height=460,
    width=900,
    margin=dict(t=90),
)
# 每根柱位于零点哪一侧，是当前数据帧中的事实，因此替代文本会统计这一点，
# 而不预先断言下一次运行未必重现的形态。
above = (
    peaks.filter(pl.col("peak_ic") > 0).group_by("config_name").agg(n=pl.len()).sort("config_name")
)
counted = "; ".join(
    f"{row['config_name']} above zero on {row['n']}" for row in above.iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Grouped bar chart of the highest validation information coefficient each model reached, one "
    "group of bars per model in the order the notebooks introduce them and one bar per label "
    f"within each group, with a dashed zero line. Counted from the frame, of the {len(labels_present)} "
    f"labels: {counted or 'no model is above zero on any label'}.",
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 观察要点
#
# **刻画面板的三种模型构成一个序列，应合在一起阅读。**PCA 完全看不到期权曲面；IPCA 将其线性映射为暴露；条件自编码器则通过网络完成映射。以此横截面为条件所带来的效果，体现在第一根柱与后两根柱的差距上；非线性在此基础上的增益，则体现在第二根柱与第三根柱的差距上。两种差距都没有预设，图中会分别呈现。
#
# **剩下的两种模型分别从不同方向跳出了这一序列。**随机贴现因子模型将问题从*这些变量如何共同变动*改为*什么为它们定价*，因此它的柱子不是沿同一维度继续前进一步。监督式自编码器保留条件自编码器的架构，并将远期收益加入损失函数，因此这两者是该模型族中唯一仅相差一个项的模型对。
#
# **此处的高柱并非信号，柱子数量也不代表排名。**IC 衡量预测能否排列横截面；评估只覆盖两个折，而且多日收益彼此重叠，使相邻日期之间存在依赖。每个同组 notebook 都在各自的数值旁报告 HAC 统计量，并对它作出相同说明：它是诊断指标，不是检验。哪些模型最终进入策略，由 [`14_backtest`](14_backtest.ipynb) 根据考虑成本和换手后的验证回测夏普率决定。
#
# **已知局限。**各同组 notebook 中的所有注意事项也适用于此处，因此不再重复：只有两个折，其中一个在 2020 年验证；因子数量是预先声明而非搜索得到；IC 未针对序列相关性作调整。此外，本视图还有两项特有局限。按各检查点峰值汇总会偏向发布更多检查点的模型，如上所述。五种模型分别由五个 notebook 拟合，因此无法保证它们使用了相同代码版本——各模型群组带有自己的训练身份，因而可以检查这一点，而不必依赖假设。
#
# **下一步**：[`12_causal_dml`](12_causal_dml.ipynb) 将从预测转向另一个问题：某个特征发生变化会怎样影响收益，而不是多个特征共同预测什么。[`13_model_analysis`](13_model_analysis.ipynb) 会将此模型族与监督式模型并列比较。

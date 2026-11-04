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
# <a id="crypto-perpetuals-the-baseline-that-turns-a-ranking-into-a-book"></a>
#
# # 加密货币永续合约：将排序转化为持仓组合的基准
#
# 模型 notebook 生成了排序结果。每个配置会在每八小时一次的资金费率结算时点为可见合约评分并排序。但排序本身不是投资组合；此前的结果都没有说明读者实际持有该组合会获得什么收益。
#
# 本 notebook 构建并运行一种最简单、由排序支持的投资组合。**入场规则**会将某个时间戳的评分转换为持仓集合——例如买入得分最高的五个合约、卖出得分最低的五个合约——并为每个仓位赋予相同权重。这里有意采用等权，因为这是唯一不会额外引入信息的仓位配置方式；因此此处两个配置之间的差异只来自排序本身。[`14_portfolio_management`](14_portfolio_management.ipynb) 才会开始变化仓位配置。
#
# **资金费率是本案例研究的核心，并且会在回测过程中实际结算。**永续期货永不到期，因此没有交割日迫使其价格向现货靠拢。交易所改为使用**资金费率**：每八小时，多头向空头支付与永续合约和指数之间价差成比例的金额；当价差为负时，付款方向反转。无论价格如何变动，持仓者都可能收到或支付这笔现金流。因此，即使价格预测错误，仓位仍可能有收益；仅基于价格计算的权益曲线并非永续合约仓位的收益，而是另一种量。回测会在每个时间戳先对带入该时点的仓位结算官方费率，再执行该时点的交易；使用的费率也属于结果身份的一部分。
#
# **此处不进行任何选择。**每个已声明配置都会得到一个基准结果，并写入登记表；配置之间的排序在 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 中查看。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 对某个策略明确决策时点、成交时点、持仓时长和下次允许决策的时点，并检查四者是否与标签构建所用预测期一致。
# - 说明为什么每侧都要求持有十个合约的多空规则无法用于只有 19 个合约的投资范围，并查看共享选择器从已声明网格中删除了哪些成员。
# - 将冻结预测集合中的每个成员都按同一入场规则回测，并为每个结果登记实际用于结算的资金费率数据。
# - 将等权回测视为后续仓位配置、成本和风险变体的比较基准，而非独立候选策略。
#
# **书中参考**：第 16 章（策略模拟）。
#
# **前置条件**：模型 notebook [`06_linear`](06_linear.ipynb) 至 [`10_dl_tcn`](10_dl_tcn.ipynb) 已登记完整的验证预测集合。
#
# **写入内容**：每个预测集和入场规则对应一条 `stage='signal'` 回测记录，写入 `run_log/registry.db`；按每种入场规则分组成一个不可变模型集合，并为每个标签生成一个候选集。[`14_portfolio_management`](14_portfolio_management.ipynb) 会读取这些候选集。

# %%
"""对每个已声明的加密货币永续合约预测集运行等权基准。"""

from datetime import UTC, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    freeze_official_model_population,
    preview_prediction_candidates,
)
from case_studies.research import (
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    get_rebalance_step,
    load_backtest_prices_for,
)
from case_studies.utils.coverage import CoverageError, check_prediction_coverage
from case_studies.utils.sweep_config import get_entry_schemes_for
from utils.artifact_specs import load_setup_config
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"
# 本次运行要替代的 `crypto-validation-predictions-v1` 模型集合代次（若存在）。在已存在的名称下重新声明不同成员时，必须说明要替代哪个代次，否则会被拒绝：各模型 notebook 都使用同一参数，而本 notebook 发布的是它们共同提供成员的案例级清单。首次运行或重跑时成员未变，均保持为空；若被拒绝，错误信息会给出应填写的哈希。
SUPERSEDES_POPULATION: str = ""
# 基准网格会为每个（标签、入场规则）发布一个模型集合，因此若运行要替换这些集合，无法像模型集合那样用单个值指定代次。这里按集合名称逐项声明，并使用 `live` 而非哈希：本次运行要延续每个名称当前发布的代次；这是运行时属性，不会变化，而哈希是固定写入源码的常量，登记表每次发布都会更新。若某个名称还没有代次，则解析为空并发布第一代，因此列出全部 12 个名称没有副作用。
SUPERSEDES_BACKTESTS: dict[str, str] = {
    "crypto-signal-fwd_ret_8h-ew_top3-v1": "live",
    "crypto-signal-fwd_ret_8h-ew_top5-v1": "live",
    "crypto-signal-fwd_ret_8h-quintile_ls-v1": "live",
    "crypto-signal-fwd_ret_24h-ew_top3-v1": "live",
    "crypto-signal-fwd_ret_24h-ew_top5-v1": "live",
    "crypto-signal-fwd_ret_24h-quintile_ls-v1": "live",
    "crypto-signal-fwd_dir_8h-ew_top3-v1": "live",
    "crypto-signal-fwd_dir_8h-ew_top5-v1": "live",
    "crypto-signal-fwd_dir_8h-quintile_ls-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-ew_top3-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-ew_top5-v1": "live",
    "crypto-signal-fwd_dir_8h_3c-quintile_ls-v1": "live",
}
# 上游缩减运行实际拟合的交叉验证折。规范运行保持为空，并按 `config/setup.yaml` 声明的全部交叉验证折评估。预览运行若只拟合了子集，按构造就没有其余折的行；下方覆盖检查会将这一缩减本身误报为预测集不完整。因此运行会明确声明所用折的子集，而覆盖检查仍与 `setup.yaml` 的窗口比较，而非与数据框中碰巧存在的内容比较。
PREVIEW_FOLDS: list[int] = []
# 每个标签向下游提供的候选集也有独立的代次名称；每个标签一个。按与上方相同的方式声明，原因也相同。
SUPERSEDES_CANDIDATES: dict[str, str] = {
    "crypto-signal-fwd_ret_8h": "live",
    "crypto-signal-fwd_ret_24h": "live",
    "crypto-signal-fwd_dir_8h": "live",
    "crypto-signal-fwd_dir_8h_3c": "live",
}
# 预览运行针对每个标签进行回测的预测集数量上限。预览运行读取模型 notebook 写入自身工作区的预测；它要证明的是整个流程可以执行，而非网格覆盖范围足够宽。因此应显式限制数量，而不应使用缩减拟合碰巧留下的所有预测集。该值仅用于预览运行；规范运行只回测已声明的模型集合。
PREVIEW_MAX_PREDICTIONS = 4

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
setup = load_setup_config("crypto_perps_funding")
labels = list(LABELS) if LABELS else list(ALL_LABELS)

# %% [markdown]
# <a id="1-the-population-this-notebook-backtests"></a>
#
# ## 1. 本 notebook 回测的模型集合
#
# **模型集合**是在生成结果前预先写下、带有名称且不可变的结果清单。各模型 notebook 都发布了自己的结果集合；下方调用会根据训练菜单重新推导完整的案例级清单，并在一个名称下登记，因此后续回测以声明为准，而非依赖登记表中碰巧存在的内容。若某个配置已声明却缺失，或虽存在但不完整，下方第二个单元会立即报错，不会悄悄基于更小的集合生成基准。
#
# 冻结步骤仅用于规范运行。预览运行会在私有工作区中回测模型 notebook 自己写入的预测；它不会读取已发布的模型集合，也不会重新声明该集合。

# %%
CANONICAL_RUN = EXECUTION_TIER == "canonical"
if PREVIEW_FOLDS and CANONICAL_RUN:
    raise ValueError(
        "PREVIEW_FOLDS narrows the coverage gate and a canonical run may not narrow it: "
        "the published prediction sets must cover every fold setup.yaml declares"
    )
if CANONICAL_RUN:
    prediction_population = freeze_official_model_population(
        study, supersedes=SUPERSEDES_POPULATION or None
    )
    print(
        f"declared population {prediction_population.name}: "
        f"{len(prediction_population.members)} prediction sets"
    )

# %% [markdown]
# 实际回测的是目录；规范运行时，该目录是**读取回来的已声明模型集合**，而非从登记表筛选得到的子集。冻结模型集合的意义就在于此：查询会返回符合一组条件的所有登记记录；登记表不可变，因此被替代代次的行仍在表中，且 `complete` 仍为真。若只按 `split`、`label` 和 `complete` 筛选，就会同时返回两个代次；网格会将已退役标识与当前标识相比较，并把胜者传给所有下游阶段。读取模型集合则不会混入旧代次，因为它是本 notebook 运行前声明的固定哈希清单。
#
# 成员关系检查是另一半。如果已声明成员在登记表中没有对应行，就表示模型集合引用了模型 notebook 从未生成的结果；此处必须报错，不能基于悄然缩小的集合生成基准。

# %% tags=["results"]
if CANONICAL_RUN:
    declared = list(prediction_population.members)
    catalog = (
        study.predictions.table()
        .filter(pl.col("prediction_hash").is_in(declared))
        .filter(pl.col("label").is_in(labels))
    )
    # 这里根据完整声明检查每个成员是否有登记行，而非对目录检查。目录已缩小到所请求的标签，因此缩小运行若与目录比较，会将其他标签的成员误报为缺失；若在缩小运行时跳过检查，又会让所请求标签的缺失成员悄悄通过，而本检查正是为了发现这一点。按完整声明检查，两种运行都适用：未登记的模型集合成员就是模型 notebook 从未生成的声明结果。
    registered = set(
        study.predictions.table()
        .filter(pl.col("prediction_hash").is_in(declared))
        .get_column("prediction_hash")
        .to_list()
    )
    absent = set(declared) - registered
    if absent:
        raise RuntimeError(
            f"{len(absent)} declared population members have no registry row, "
            f"first {sorted(absent)[0]}"
        )
    if catalog.filter(pl.col("split") != "validation").height:
        raise RuntimeError("the declared model population contains a non-validation member")
else:
    catalog = preview_prediction_candidates(study, labels=labels, limit=PREVIEW_MAX_PREDICTIONS)
if catalog.is_empty():
    raise RuntimeError("no validation prediction sets to backtest")

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("the validation prediction catalog contains incomplete members")
if catalog.get_column("identity_status").n_unique() != 1:
    raise RuntimeError("the validation prediction catalog mixes identity versions")

catalog.group_by("family", "label").agg(
    configurations=pl.col("config_name").n_unique(),
    prediction_sets=pl.len(),
    checkpoints=pl.col("checkpoint_value").n_unique(),
).sort("family", "label")

# %% [markdown]
# 梯度提升模型的预测集数量远多于配置数量，因为每个提升模型会在自身训练过程中的十个检查点上评分；每个检查点都作为独立配置回测，而非同一配置的变体。线性模型只有一个状态，因此每个配置只贡献一个预测集。
#
# <a id="2-the-decision-clock"></a>
#
# ## 2. 决策时钟
#
# 四个时点共同定义一笔交易；只有它们与模型所拟合的标签一致，回测才有意义。本案例研究在 `config/setup.yaml` 的 `decision` 部分声明了这些时点：
#
# - **信息截止时点**是资金费率结算前的快照。特征只根据结算前已可观测的数据计算，因此模型不会读取与其交易决策同时发生的付款信息。
# - **成交时点**就是资金费率时间戳。引擎在该 bar 执行，而非下一根 bar，因此资金费率结算所针对的持仓，正是决策所要求建立的持仓。
# - **持仓期**由标签自身的预测期决定：三个八小时标签持有八小时，`fwd_ret_24h` 持有二十四小时。
# - **下一次决策**在一个*再平衡步长*之后进行。步长按八小时资金费率网格中的时隙计数，用于避免持仓期重叠：二十四小时仓位不能在下一次结算时重新决策，否则第二笔交易会落在第一笔交易的窗口内，因此 `fwd_ret_24h` 前进三个时隙，八小时标签前进一个。
#
# 下方单元会从预测集中读取各决策时点，在面板结算索引中定位这些时点，并报告相邻决策之间相隔多远。
#
# **此处只报告，不作判断，因为它能判断的一件事不值得再作断言。**要求步进后的间隔必须恰好等于 `step`，会将两种情况一并拒绝；其中一种不可能发生，另一种也不该由此单元判断：
#
# - *间隔小于 `step`* 会导致结果错误，因为持仓期重叠的两笔仓位会将同一段收益计算两次。但此处不可能出现这种情况。`decision_timeline` 返回唯一的（fold, timestamp）组合，因此每折内的时隙是严格递增的整数；无论模型如何预测，时隙 *i* 与 *i + step* 之间的距离至少为 `step`。引擎是否遵守传入的步长，取决于 `get_rebalance_step` 的使用方，而非预测集写入时的键；此单元无法检查这一点。
# - *间隔大于 `step`* 表示该模型系列预测了面板中每个结算时点。这是完整性主张，应由上一个单元正确检查；而对整个模型系列而言，该主张按构造就是错误的——下下段会解释原因。
#
# **步长以面板自身时钟计，而非按日历时间计算八小时。**只要面板连续，两种读法就一致；面板不连续时二者才会不同，而此面板确实存在缺口：`features/financial.parquet` 从 2021-08-27 开始有一段 57 天缺失，这是溢价指数数据源中断所致。按面板结算索引而非日历定位决策，也会拒绝面板中根本不存在的时间戳；`holding_slots` 会在计算前对此报错。
#
# **此单元有意不断言面板中的每个结算时点都存在决策。**序列模型只会在历史回看窗口已完整、且观测足够密集、可作为序列读取的时点预测；因此其合格键并非该折中的每个（实体、日期）组合。`deep_learning.py::locked_sequence_expected_keys` 对此有明确说明，`utils/sequence_dataset.py::GAP_POLICY_ID` 也为该规则命名并记录版本。要求步进距离恰好等于 `step`，等于断言某个模型系列的合格集就是完整面板网格：对横截面模型系列这是同义反复，对序列模型系列则按构造不成立。
#
# 此单元原本试图表达的主张，已经在上一个单元依据更可靠的来源检查过。此处的 `complete` 有严格定义：`registry/completeness.py` 只有在实际写入的键摘要与该配置声明的合格键摘要一致，且不存在重复、缺失、多余、空值或非有限评分时，才将成员标记为完整。若模型的预测步长超过其实际可预测范围，就会在上方单元失败；该检查会指出缺失的键，而非只报告结算数量。在此重复一个更弱的版本，只会在更弱检查本身出错时触发。
#
# 即便如此，也不能只读取一个预测集合并用它代表整个标签。`prediction_coverage.actual_key_digest` 会记录每个成员实际写入的键：摘要相同表示预测键相同，每个不同摘要都代表一个需单独检查的网格。对于同一标签，本案例研究存在多个网格——在相同决策时点上，序列模型生成的面板比横截面模型更稀疏——因此下表会分别报告各网格相对于完整面板的覆盖率，并在 `panel_settlements_skipped` 中显示这种稀疏程度，而非将其静默忽略。


# %%
def decision_grids(label: str) -> pl.DataFrame:
    """返回某标签各个预测键集合及其代表成员。"""
    members = catalog.filter(pl.col("label") == label)
    if members.get_column("decision_key_digest").null_count():
        blank = members.filter(pl.col("decision_key_digest").is_null())
        raise RuntimeError(
            f"{label}: {blank.height} of {members.height} prediction sets record no decision-key "
            f"digest, so the keys they were written at are unknown and cannot be checked; "
            f"first {blank.item(0, 'prediction_hash')}"
        )
    return (
        members.group_by("decision_key_digest")
        .agg(
            prediction_sets=pl.len(),
            families=pl.col("family").unique().sort(),
            reference=pl.col("prediction_hash").min(),
        )
        .sort("prediction_sets", "decision_key_digest", descending=[True, False])
    )


# %%
def declared_gap_policy(reference: str) -> str | None:
    """返回某预测网格成员拟合时使用的缺口策略；若未声明则返回 None。

    序列模型系列会在训练规格中写入 `computation.preprocessing.gap_policy`，以具名且带版本的规则说明允许读取哪些窗口；横截面模型系列则完全不包含预处理部分。读取该声明，而非根据系列名称判断，可以确保第五个模型系列加入时仍然正确；该值保存在拟合登记所用的规格中，因此不会与所描述的运行不一致。
    """
    spec = Result.open(study, reference, include_preview=not CANONICAL_RUN).spec()
    training_hash = spec.get("training_hash")
    if not training_hash:
        return None
    training = Result.open(study, training_hash, include_preview=not CANONICAL_RUN).spec()
    return ((training.get("computation") or {}).get("preprocessing") or {}).get("gap_policy")


def decision_timeline(prediction_hash: str) -> pl.DataFrame:
    """返回某预测集实际写入数据的不同 fold 和决策时间戳。"""
    return (
        Result.open(study, prediction_hash, include_preview=not CANONICAL_RUN)
        .load()
        .select("fold", "timestamp")
        .unique()
        .sort("fold", "timestamp")
    )


# %%
def decision_clock() -> pl.DataFrame:
    """返回特征面板所包含的每个结算时点及其时隙编号，即决策所使用的时钟。

    使用特征面板而非标签文件：模型只能在存在特征的时点作出决策。此处二者相差一段 57 天的溢价指数中断；标签文件中没有该缺口，因为前向收益只根据价格计算。
    """
    panel = (
        pl.read_parquet(
            get_case_study_dir("crypto_perps_funding") / "features" / "financial.parquet"
        )
        .select("timestamp")
        .unique()
        .sort("timestamp")
    )
    return panel.with_row_index("slot")


CLOCK = decision_clock()
CLOCK_DTYPE = CLOCK.schema["timestamp"]


def on_clock_dtype(frame: pl.DataFrame) -> pl.DataFrame:
    """统一时间戳的数据类型，避免连接时静默地匹配不到任何行。

    本案例研究的 778 个预测产物中有 200 个——即所有 `deep_learning` 预测集——时间戳精度为微秒；其余 578 个为毫秒，二者都使用 UTC。序列模型路径会将数据框往返转换为 pandas；其 `datetime64[ns]` 返回 Polars 时精度变为 `us`，而面板文件存储的精度是 `ms`。两者表示的是同一时刻。

    **这种差异是有意保留的，不得在源头统一。**`artifact_digest.value_digest` 会受时间单位影响，但不受时区影响——相同两个时刻按 `ms` 计算的摘要为 `1cc433614b1d12f9`，按 `us` 计算则为 `963d16e17fb4eb7f`；无论时间戳是否带 UTC，摘要都相同。`computation.expected_prediction_keys.digest` 会基于该列计算，因此重写存储单位会改变每个已登记序列运行的 `training_hash`；而 `_MIGRATABLE_FIELDS` 只覆盖 `computation.source_identity`。为解决表面差异而重新生成登记表键，是此处代价最高的错误。

    因此，应在每个连接位置分别标准化，当前函数正是如此。它还会将无时区值标记为其实际对应的 UTC，而非删除所有时区；必须先执行时区替换再转换类型，因为将无时区列直接转换为带时区的数据类型会改变时刻，而非仅添加标记。目前没有任何产物缺少时区——`_timestamps_as_utc` 已于 2026-08-28 修复时区问题，同时有意保留单位差异——但此分支仍需保留，因为时区丢失正是 pandas 往返转换造成的。
    """
    dtype = frame.schema["timestamp"]
    if dtype == CLOCK_DTYPE:
        return frame
    stamp = pl.col("timestamp")
    if getattr(dtype, "time_zone", None) is None:
        stamp = stamp.dt.replace_time_zone("UTC")
    return frame.with_columns(stamp.cast(CLOCK_DTYPE))


# %%
def holding_slots(timeline: pl.DataFrame, step: int) -> list[int]:
    """返回每折内相隔 `step` 个时隙的决策之间各不相同的时钟距离。"""
    located = on_clock_dtype(timeline).join(CLOCK, on="timestamp", how="left")
    if located.get_column("slot").null_count():
        stray = located.filter(pl.col("slot").is_null()).get_column("timestamp")
        raise RuntimeError(
            f"{stray.len()} decisions sit at timestamps the feature panel does not hold, "
            f"first {stray.min()}"
        )
    return (
        located.sort("fold", "slot")
        .with_columns(pl.col("slot").shift(-step).over("fold").alias("exit"))
        .drop_nulls("exit")
        .select((pl.col("exit") - pl.col("slot")).alias("advanced"))
        .get_column("advanced")
        .unique()
        .sort()
        .to_list()
    )


def skipped_settlements(timeline: pl.DataFrame) -> int:
    """统计每折自身区间内，面板包含但该预测网格没有决策的结算时点。

    `holding_slots` 返回不同的步进距离，只说明是否存在间隔，不说明它在面板中造成多少损失。本函数会汇总缺失结算数量，使预测网格的稀疏程度以数值形式显示在表格中，而非让读者从步进距离列表中推断。

    每折按区间长度减去决策数量计算，刻意不从步进距离推算：对相邻决策对累计 `advance - step`，会把一个缺失结算重复计算 `step` 次；因此 `step` 为 3 的 `fwd_ret_24h` 网格会将实际缺口报告为三倍。本函数完全不使用步长，因为要回答的是面板中缺失了多少次结算，这与再平衡频率无关。

    只统计每折区间内部的缺失。若某折的决策开始过晚或结束过早，属于另一项问题；下方覆盖报告会通过与声明窗口比较，将其列为 `missing_sessions`。若仅根据网格自身首尾决策计算区间，就无法发现这类缺失。
    """
    located = on_clock_dtype(timeline).join(CLOCK, on="timestamp", how="left")
    per_fold = located.group_by("fold").agg(
        (pl.col("slot").max() - pl.col("slot").min() + 1 - pl.len()).alias("skipped")
    )
    return int(per_fold.get_column("skipped").sum())


def holding_periods(timeline: pl.DataFrame, step: int) -> list[timedelta]:
    """返回下表所需的值：相隔 `step` 个时隙的决策之间不同的日历时间间隔。"""
    return (
        timeline.with_columns(pl.col("timestamp").shift(-step).over("fold").alias("exit"))
        .drop_nulls("exit")
        .select((pl.col("exit") - pl.col("timestamp")).alias("held"))
        .get_column("held")
        .unique()
        .sort()
        .to_list()
    )


def _utc(moment):
    """无论源产物使用何种时区表示，都统一为 UTC，以便在下方汇总。

    上方 `on_clock_dtype` 已说明计数方式及时间单位差异的原因；这里对表格打印的标量执行相同标准化，而非对连接使用的列标准化。无时区值会按其实际 UTC 解释，而非删除所有时区信息；后者会掩盖差异，而非解决它。
    """
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


# %% tags=["results"]
decision = setup["decision"]
intervals = []
for label in labels:
    step = get_rebalance_step("crypto_perps_funding", label)
    horizon = study.labels.get(label).definition.horizon.upper()
    if not horizon.endswith("H") or not horizon.removesuffix("H").isdigit():
        raise RuntimeError(f"unsupported crypto label horizon {horizon!r}")
    for grid in decision_grids(label).iter_rows(named=True):
        timeline = decision_timeline(grid["reference"])
        advanced = holding_slots(timeline, step)
        intervals.append(
            {
                "label": label,
                "grid": grid["decision_key_digest"][:12],
                "families": "/".join(grid["families"]),
                "prediction_sets": grid["prediction_sets"],
                "information_cutoff": decision["snapshot"],
                "fill": decision["execution_delay"],
                "outcome_horizon": horizon,
                "rebalance_step_slots": step,
                # 记录上方时钟检查确认的日历时间间隔。在连续面板区间内为一种间隔；在面板缺口处还会出现第二种、更大的间隔。表中会显示二者的差异，而非只作文字描述。
                "calendar_gaps": [str(gap) for gap in holding_periods(timeline, step)],
                "decision_times": timeline.height,
                # 面板包含、但该预测网格未在其上作出决策的结算时点数。横截面模型系列为零；序列模型系列在回看窗口无法填满的时点为非零，这是面板而非模型自身的属性。此处将其打印出来，确保跨系列比较 Sharpe 时考虑到这一点。
                "panel_settlements_skipped": skipped_settlements(timeline),
                "first_decision": _utc(timeline.get_column("timestamp").min()),
                "last_decision": _utc(timeline.get_column("timestamp").max()),
            }
        )
pl.DataFrame(intervals).sort("label", "grid")

# %% [markdown]
# <a id="every-decision-the-declaration-asks-for"></a>
#
# ### 检查声明所要求的每个决策时点
#
# 上方的间隔检查读取相邻决策之间的距离，因此无法发现缺失的决策时点。某折即使提前结束，甚至完全缺失，只要其余决策间隔正确，检查仍会通过；于是一个只覆盖其声明期间一半的预测集也可能通过。流水线中的其他检查也有同样局限：完整性检查会将一个配置的键数与同类配置比较，而拟合前的上游错误可能同时影响所有配置。
#
# `check_prediction_coverage` 则直接与声明对照：包括 `config/setup.yaml` 中的折边界及其包含的结算时点。它检查实际折是否与声明折一致、每个声明时点是否都有数据行，以及声明的折是否覆盖整个窗口。
#
# 覆盖检查所依据的结算时点集合，与上方时钟检查回答的是同一个问题，结果也应一致。若不另行指定，筛选器会从标签产物获取时点；而前向收益在溢价指数中断时仍可计算，基于该指数的特征却不可用，因此标签文件声明了 2,189 个验证结算时点，超过面板实际包含的数量。将面板作为决策时间轴传入，可避免因模型未在其不可见的时点预测而被误报为不完整。该轴只会缩小范围，不会扩大范围：若某时间戳在面板中存在、但标签文件中没有，它仍不算有效结算时点。
#
# **对逐行读取的模型而言，面板是合适的时间轴；但对回看 60 个时点的模型而言，面板仍然过宽。**序列模型还受到面板无法表达的第二种限制：缺口之后没有足够回看历史，因此不能在该时点决策，正如上段所述。若进一步缩小时间轴会更一致，但此处无法这样做——说明序列模型可在哪些时点决策的资格清单，在规格中被压缩成摘要和行数 `expected_prediction_keys`，而不是可供本 notebook 直接用作时间轴的键列表。
#
# 因此，每个网格都会运行覆盖检查，并读取其报告，而非一概抛错。成员未声明 `gap_policy` 的网格按逐行预测处理，其时间轴就是完整面板，覆盖不足属于错误并会触发异常。成员声明了缺口策略的网格，已在上方 `complete` 检查中按正确基准完成比较：实际键与其配置声明的合格键逐摘要匹配，而非与整个面板比较。因此，此处会在策略旁报告覆盖不足。这里的区别仅在于报告而非抛错；没有跳过任何网格，也没有不测量的网格。
#
# **在同一批 16 个结算时点移除了两项异常后，序列网格在此究竟得到哪些保证，哪些没有？**已保证：决策时间戳必须存在于面板中，否则 `holding_slots` 会拒绝；每个网格的折结构仍由上方覆盖检查核验；实际写入键必须与声明键一致，由 `complete` 检查。未保证的是：声明的键本身是否正确。`GAP_POLICY_ID` 是登记时写入规格的模块常量，而 `locked_sequence_expected_keys` 会在同一数据集上运行与写入预测相同的代码，因此二者可能以相同方式出错。由此，`complete` 只能检查两条代码路径是否彼此一致，不能验证规则本身；其 docstring 指出的残余风险是：“若留出集基于第二个版本的规则生成并登记，它仍可能通过校验，但实际结果错误且表面无异常。”此处删除的两项异常检查都无法捕获这一问题，其中一项甚至不会触发。真正针对案例而非用规则自检的检查位于 `tests/test_sequence_dataset.py`。

# %% tags=["results"]
coverage = [
    (
        grid,
        declared_gap_policy(grid["reference"]),
        check_prediction_coverage(
            Result.open(study, grid["reference"], include_preview=not CANONICAL_RUN).load(),
            "crypto_perps_funding",
            label,
            case_dir=study.root,
            decision_axis=CLOCK.get_column("timestamp"),
            folds=PREVIEW_FOLDS or None,
            # 在下方读取报告，而不在此处抛错：相对于面板时间轴的缺口是否属于错误，取决于该网格成员自身的声明。
            raise_on_gap=False,
        ),
    )
    for label in labels
    for grid in decision_grids(label).iter_rows(named=True)
]
# 已声明的缺口策略只解释一种缺口，不解释其他缺口。`missing_sessions` 表示某模型系列预测的声明时点少于面板包含的时点，这正是回看窗口造成的情况；`missing_fold`、`undeclared_fold`、`out_of_window` 和 `unaccounted_window` 表示折的几何结构有误，任何策略都不允许这种情况，而上方完整性检查也无法发现——预期键和实际键即使共同采用了错误的折分配，仍会满足该检查。
EXPLAINED_BY_A_GAP_POLICY = frozenset({"missing_sessions"})
for _grid, _gap_policy, _report in coverage:
    if _gap_policy is None:
        _report.raise_if_incomplete()
        continue
    unexplained = [gap for gap in _report.gaps if gap.kind not in EXPLAINED_BY_A_GAP_POLICY]
    if unexplained:
        raise CoverageError(
            f"{_report.case_study}/{_report.label}/{_report.split} grid "
            f"{_grid['decision_key_digest'][:12]} declares gap_policy {_gap_policy!r}, which "
            f"explains a session a lookback cannot reach and nothing else; "
            + "; ".join(str(gap) for gap in unexplained)
        )
pl.DataFrame(
    [
        {
            "label": report.label,
            "grid": grid["decision_key_digest"][:12],
            "families": "/".join(grid["families"]),
            "declared_folds": report.declared_folds,
            "declared_sessions": report.expected_sessions,
            "observed_sessions": report.observed_sessions,
            "gap_policy": gap_policy or "",
        }
        for grid, gap_policy, report in coverage
    ]
).sort("label", "grid")

# %% [markdown]
# <a id="3-which-entry-rules-the-universe-can-support"></a>
#
# ## 3. 投资范围能够支持哪些入场规则
#
# `config/setup.yaml` 为本阶段声明了两个维度。**top-k** 维度做多得分最高的 k 个合约、做空得分最低的 k 个。**分位数组**维度将横截面切分为等量分组，并交易两端的分组；分成五组时，即做多最高的五分之一、做空最低的五分之一。
#
# 两种规则都构建多空组合，而同一合约不能同时位于多头和空头一侧，因此 top-k 规则在每个交易时点都需要 `2k` 个不同合约报价。本例的投资范围有 19 个永续合约，且面板不平衡——合约上市后才进入面板，所以早期时点少于 19 个。声明网格中的 k 为 3、5、10；每侧持有 10 个需要 20 个合约，而全样本最多只有 19 个，因此该网格项不是策略表现差，而是横截面无法满足这一请求。
#
# `get_entry_schemes_for` 会执行这一算术检查，并返回可行项。应明确查看被移除了哪些项：某规则从网格中静默消失，看起来就像从未声明过。
#
# **可行不等于每个决策时点都能填满仓位。**选择器根据投资范围声明的 19 个合约，判断某规则是否至少有机会执行。某个具体时间戳能否填满，是另一个问题，且答案随时间变化：配置器会在每个时点计算 `min(k, n/2)`，因此即使规则被选择器保留，横截面稀疏时实际持有数量仍会少于目标。下图会区分这两个问题；可行性表和回测结果本身都不报告实际填仓程度。

# %%
n_assets = int(setup["universe"]["n_assets"])
declared = setup["backtest"]["sweep"]
schemes_by_label = {}
for label in labels:
    schemes = get_entry_schemes_for(
        "crypto_perps_funding", label, n_assets=n_assets, long_short=True
    )
    if not schemes:
        raise RuntimeError(f"no feasible entry rule remains for {label}")
    schemes_by_label[label] = schemes

feasibility = pl.DataFrame(
    [
        {
            "label": label,
            "axis": "top_k",
            "requested": f"k={k}",
            "contracts_needed": 2 * int(k),
            "runs": any(scheme.get("top_k") == int(k) for scheme in schemes_by_label[label]),
        }
        for label in labels
        for k in declared["top_k_grid"][label]
    ]
    + [
        {
            "label": label,
            "axis": "quantile",
            "requested": f"{q} groups",
            "contracts_needed": 2 * int(q),
            "runs": any(scheme.get("n_quantiles") == int(q) for scheme in schemes_by_label[label]),
        }
        for label in labels
        for q in declared["quantile_grid"][label]
    ]
).sort("label", "axis", "requested")
feasibility

# %% [markdown]
# <a id="how-thin-the-panel-actually-gets"></a>
#
# ### 面板实际有多稀疏
#
# 上方计数表示所有合约都已上市时的投资范围。决定某天能否填满仓位的是*当时*有多少合约在报价，这是一个随时间变化的序列而非常数。图中将该序列与声明网格要求的两个门槛进行比较。
#
# 图中统计的是某标签决策网格中最宽网格的合约数，也就是大多数预测集共同使用的网格。更稀疏的网格会比市场实际可交易范围更窄；这反映的是该模型自身的覆盖率，而非市场可交易范围。

# %%
widest_grid = decision_grids(labels[0]).row(0, named=True)
breadth = (
    Result.open(study, widest_grid["reference"], include_preview=not CANONICAL_RUN)
    .load()
    .group_by("timestamp")
    .len()
    .sort("timestamp")
)

# %%
fig_breadth = go.Figure(
    go.Scatter(
        x=breadth.get_column("timestamp").to_list(),
        y=breadth.get_column("len").to_list(),
        mode="lines",
        line={"color": COLORS["blue"], "width": 1.5},
        name="Contracts scored",
    )
)
for k, style in ((5, "dot"), (10, "dash")):
    fig_breadth.add_hline(
        y=2 * k,
        line={"color": COLORS["amber"] if k == 10 else COLORS["neutral"], "dash": style},
        annotation_text=f"needed for k={k} a side",
        annotation_position="top left",
    )
fig_breadth.update_layout(
    title={
        "text": "The panel never supports a ten-a-side long-short book"
        "<br><sup>Contracts scored at each eight-hour decision, validation period</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Decision timestamp",
    yaxis_title="Contracts scored",
    showlegend=False,
)
show_plotly_with_alt(
    fig_breadth,
    "Line chart of the number of perpetual contracts scored at each eight-hour decision over the "
    "validation period, with two horizontal reference lines at ten and twenty contracts marking "
    "what a five-a-side and a ten-a-side long-short book need. The series starts at fourteen "
    "contracts in January 2022 and ends at nineteen, and it never touches the twenty line, so "
    "the ten-a-side rule is never fillable. It drops below the ten line in two separate "
    "episodes rather than trending: to five between 2 October and 2 November 2022, and to eight "
    "between 9 April and 10 May 2023, ninety-three decisions each and 186 of 2,189 in total. "
    "Across those the five-a-side rule truncates to whatever the cross-section holds rather "
    "than failing.",
)

# %% [markdown]
# <a id="4-running-the-grid"></a>
#
# ## 4. 运行网格
#
# `run_backtests` 接收选定目录中的行和一种入场规则，将每项解析为完整策略规格，计算该规格对应的标识，然后才执行。解析阶段会加入案例研究的具体设置：`config/backtest/base.yaml` 中的引擎配置、手续费计划、成交时点、价格序列，以及仅本案例研究使用的官方资金费率——按价格覆盖的确切 symbol-时间戳键连接。所有内容都会纳入结果标识的哈希，因此资金费率数据发生变化的运行属于不同结果，而非仅数值变化的同一结果。
#
# 每个标签的价格只加载一次，然后传入回测。引擎边界本身也会加载价格，且读取相同数据行，但若由其加载，就会对每个配置重复加载。
#
# 每次调用都会发布一个不可变模型集合，其中恰好包含即将生成的回测结果；之后还会检查每个成员都存在且完整。重跑 notebook 时会重新推导相同标识，发现结果已登记后直接返回已存结果，而不会重新执行，因此第二次运行只需读取数据。

# %%
config = get_backtest_config("crypto_perps_funding")
print(
    f"Costs: {config.commission_bps:.1f} bps commission and "
    f"{config.slippage_bps:.1f} bps slippage per leg, on {config.initial_cash:,.0f} of capital"
)

# %%
executions = []
for label in labels:
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=0
    )
    label_rows = catalog.filter(pl.col("label") == label)
    for scheme in schemes_by_label[label]:
        signal = {key: value for key, value in scheme.items() if key != "name"}
        signal_population = f"crypto-signal-{label}-{scheme['name']}-{POPULATION_SUFFIX}"
        execution = run_backtests(
            study,
            predictions=label_rows,
            signal=signal,
            prices=prices,
            chapter="ch16",
            # 模型集合按定义属于规范数据，无论当前执行档位如何都会写入共享登记表。因此预览运行不指定集合名称，下方阶段直接读取本次执行结果。
            population_name=signal_population if CANONICAL_RUN else None,
            # 声明内容是名称而非哈希，因此必须先根据登记表解析，再传给 `create`：`create` 会将传入值与当前有效代次比较，不匹配就拒绝写入；而字符串 "live" 不是哈希。`population_supersedes` 会将其解析为当前最新代次，并在提交必然会被拒绝的情况下不提供该值——例如干净克隆、预览运行，或尚无代次的名称——从而让读者仍可发布第一代。
            supersedes=(
                population_supersedes(
                    study,
                    name=signal_population,
                    declared=SUPERSEDES_BACKTESTS.get(signal_population),
                )
                if CANONICAL_RUN
                else None
            ),
        )
        executions.append((label, scheme["name"], execution))
        print(
            f"{label} / {scheme['name']}: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="the-candidate-set-each-label-hands-on"></a>
#
# ### 各标签交给下游的候选集
#
# **候选集**是下游阶段获准进行选择的模型集合。登记表中存在某结果并不代表它已加入候选集：结果写入时就会出现在登记表中，而候选集则是单独声明哪些成员可参与比较。每个标签有一个候选集，包含该标签两种入场规则下的所有基准结果；[`14_portfolio_management`](14_portfolio_management.ipynb) 会按名称打开候选集，而非接收哈希列表。
#
# 候选集同样属于规范数据——`CandidateSet.create` 会拒绝预览成员——因此预览运行不会改动流水线中具名的模型集合，下游阶段会直接读取其回测目录。

# %%
signal_candidate_members: dict[str, list[str]] = {}
for label in labels:
    members = [
        result
        for member_label, _, execution in executions
        if member_label == label
        for result in execution.results
    ]
    candidate_set_name = f"crypto-signal-{label}"
    if CANONICAL_RUN:
        candidates = CandidateSet.create(
            study,
            candidate_set_name,
            members,
            supersedes=candidate_set_supersedes(
                study,
                name=candidate_set_name,
                declared=SUPERSEDES_CANDIDATES.get(candidate_set_name),
            ),
        )
        signal_candidate_members[label] = list(candidates.members)
        print(f"{candidates.name}: {len(candidates.members)} members")
    else:
        signal_candidate_members[label] = [result.hash for result in members]
        print(f"{candidate_set_name} (preview): {len(members)} members, not frozen")

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 回测结果
#
# 每个标签和入场规则一行，从登记表重新读取，而非使用循环返回的对象。`sharpe` 是按加密货币市场每年 365 天计算的日均收益与标准差之比；各配置的中位数和分布范围描述模型集合，评分大于零的配置数则表示其中有多少配置总体盈利。`avg_turnover` 是平均每次再平衡时被替换的组合比例，也是佣金和滑点计费的依据。
#
# 下表只包含本次运行刚登记的行，并按哈希定位，不会包含登记表中的所有信号阶段行。登记表会保留所有历史代次，因此若读取范围更宽，就会把已退役代次的回测与当前代次一并报告：notebook 曾在仅执行 262 个 `fwd_ret_8h` 回测后，渲染出每条规则有 346 个回测的结果；下方的每个中位数和分布范围都是在两个代次的合并结果上计算的。

# %% tags=["results"]
swept = [result.hash for _, _, execution in executions for result in execution.results]
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(swept)
)
if results.height != len(swept):
    raise RuntimeError(
        f"{len(swept)} backtests were executed and {results.height} read back from the registry"
    )
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the signal-stage backtest catalog contains incomplete members")

signal_grid = (
    results.with_columns(
        entry_rule=pl.when(pl.col("signal_method") == "equal_weight_top_k")
        .then(
            pl.lit("top-")
            + pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k")
            + pl.lit(" a side")
        )
        .otherwise(pl.col("signal_method"))
    )
    .group_by("label", "entry_rule")
    .agg(
        backtests=pl.len(),
        median_sharpe=pl.col("sharpe").median(),
        min_sharpe=pl.col("sharpe").min(),
        max_sharpe=pl.col("sharpe").max(),
        above_zero=(pl.col("sharpe") > 0).sum(),
        median_turnover=pl.col("avg_turnover").median(),
        median_trades=pl.col("num_trades").median(),
    )
    .sort("label", "entry_rule")
)
signal_grid

# %% [markdown]
# **`entry_rule` 表示请求的规则，而非每个决策时点实际交易的数量。**标签名称从登记规格中的 `strategy.signal.top_k` 读取，因此 `top-5 a side` 一行按请求的组合规模命名。配置器在每个决策时点采用 `min(k, n/2)`，因此名称高估实际仓位规模的频率取决于 `k`，而不仅是面板宽度：
#
# - **`top-5 a side` 在 186 个决策时点缩小仓位**——即两段横截面少于 10 个合约的时期，因为每侧持有 5 个需要 10 个标的，而面板在第一段只有 5 个、第二段只有 8 个。
# - **`top-3 a side` 在 93 个时点缩小仓位**——仅发生在只有 5 个合约的时期。面板有 8 个合约时，`min(3, 4)` 等于 3，因此每侧持有 3 个的组合能按名称填满。
# - 分位数组规则按当前报价合约的比例取样，没有固定宽度可低于，因此不受此限制影响。
#
# 四个标签的计数相同：它们都在相同的八小时决策网格上预测；`fwd_ret_24h` 只改变持仓时长，不改变开仓时点。`fwd_ret_24h` 有 2,187 个决策，其他标签有 2,189 个，因为较长的预测期会移除每折最后两个时点。
#
# 这是解读表格时的注意事项，而非结果缺陷。同一标签下的所有配置在相同日期使用相同横截面，因此即使规则名称高估了实际持仓规模，各行之间仍可比较。

# %% [markdown]
# <a id="the-spread-the-baseline-produces"></a>
#
# ### 基准结果的分布
#
# 每个标签一个面板，每种入场规则一个分布，包含该标签声明的所有配置。零线是参照：零线以下的点表示某个配置按其排序构建等权组合，并扣除声明成本和实际支付的资金费率后，在验证期内亏损。
#
# 应关注分布*宽度*而非极值。同一面板中的所有配置都在相同时间戳处理相同合约，因此面板内的分布范围反映固定仓位规模时改变模型所带来的影响；后续阶段必须超过这一水平，额外的复杂度才值得。面板最高点是多次抽样中的最大值，其中有多少来自抽样而非模型本身，将由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 处理。

# %%
panel_labels = [label for label in labels if results.filter(pl.col("label") == label).height]
fig_spread = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=panel_labels,
)
rules = sorted(set(results.get_column("signal_method")))
for row, label in enumerate(panel_labels, start=1):
    for rule, color in zip(rules, (COLORS["blue"], COLORS["amber"]), strict=False):
        panel = results.filter((pl.col("label") == label) & (pl.col("signal_method") == rule))
        fig_spread.add_trace(
            go.Box(
                x=panel.get_column("sharpe").to_list(),
                name=rule,
                marker_color=color,
                boxpoints="all",
                jitter=0.4,
                pointpos=0,
                marker={"size": 3, "opacity": 0.5},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
    fig_spread.add_vline(
        x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
fig_spread.update_xaxes(title_text="Annualized validation Sharpe", row=len(panel_labels), col=1)
fig_spread.update_layout(
    title="Equal-weight baseline Sharpe by label and entry rule",
    height=260 * len(panel_labels),
    width=1000,
    legend_title="Entry rule",
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_spread,
    "Box plots with every configuration overlaid as a point, one panel per prediction label and "
    "one box per entry rule within each panel, showing annualized validation Sharpe. Each panel "
    "carries a dashed vertical line at zero. The distributions straddle zero in every panel and "
    "the two entry rules overlap heavily within each label, so neither rule separates from the "
    "other and no label separates from the rest.",
)

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 观察要点
#
# **等权基准是测量工具，而非候选策略。**它的作用是让后续阶段每次只改变一项因素，从而归因差异。仓位规模在 `14_portfolio_management` 中变化，成本假设在 [`16_costs`](16_costs.ipynb) 中变化，退出覆盖规则在 [`15_risk_management`](15_risk_management.ipynb) 中变化；三者都使用相同排序、相同时间戳和相同资金费率。若同时改变模型*和*仓位规模，就无法判断差异来自哪一项。
#
# **资金费率结算被纳入结果标识，因此后续比较才成立。**此处不会在生成权益曲线后再补加资金费率。若这样做，登记收益和资金费率调整后收益会成为两个不同序列，却共享同一个哈希；下游每个阶段都必须额外判断读取的是哪一个。由于结算在引擎内部完成，登记的收益、换手率和回撤都描述同一个组合。
#
# **横截面无法填满的网格项属于声明问题，而非回测结果。**`setup.yaml` 中的每侧 10 个合约规则不会运行，因此 notebook 会记录请求数量与实际执行数量。另一种做法是让引擎按可用数量持仓、却仍称之为每侧 10 个合约；这样会产生名实不符的结果。
#
# **只有两个折，横截面也不足 20 个合约。**上方每个 Sharpe 都基于两个验证年份估计，而且面板在样本初期比末期更窄。因此，面板内的分布较宽可能与模型无关；差异若与该分布范围相当，就不能视为有效证据。
#
# **已知局限。**基准对所有合约收取统一佣金和滑点，而交易所公布的费率表会区分最大型合约与其他合约；`16_costs` 会改变该假设并进行评估，而非将其视为事实。仓位严格持有标签预测期，没有退出条件；`15_risk_management` 会放宽这一设定。此外，案例研究运行到本 notebook 时，验证折已被反复查看多次，因此此处所有数值都来自多次查看过的验证数据。
#
# **下一步**：[`14_portfolio_management`](14_portfolio_management.ipynb) 保持排序和入场规则不变，调整分配给每个入选仓位的资金规模。

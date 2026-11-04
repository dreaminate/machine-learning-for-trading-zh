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
# <a id="cme-futures-feasibility-analysis"></a>
#
# # CME 期货：可行性分析
#
# 在构建交易策略之前，值得先问问数据是否足以支撑策略。本笔记本只做这一件事：不拟合模型，也不作预测。
#
# 待检验的策略见 `config/setup.yaml`。它交易芝加哥商品交易所的期货合约，每周对合约排序，买入排名最高的合约，卖出排名最低的合约。
# 该文件声明交易哪些产品、多久调整一次仓位、假定的交易成本，以及历史数据如何划分为模型拟合期和测试期。本笔记本逐项对照数据检查这些假设，
# 并报告检查结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 统计策略每个调仓日有多少合约报价，并将其与多空两侧需要配置的仓位数比较
# - 使用交易所公布的各合约最小价格变动单位，估算跨越买卖价差的成本，而不是从价格数据反推变动单位
# - 从一张图中读出大于交易成本的价格变动所占比例
# - 衡量信号能持续提供信息的时间，并据此判断周度调仓是否足够频繁
# - 检查走步划分是否适合现有样本，并确保测试期未被读取
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
#
# 第 6 章第 6.2–6.6 节。本笔记本读取 CME 结算价格、`config/setup.yaml` 和交易所合约规格，不写入任何内容。

# %%
"""CME 期货案例研究——可行性分析。"""

import re
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from pandas.tseries.holiday import GoodFriday

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from utils.config import REPO_ROOT
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
START_DATE = "2011-01-01"
END_DATE = "2025-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都在 `config/setup.yaml` 中声明。本笔记本直接读取这些值，而不另行重复填写，因此两者不会出现不一致。这里有四组关键设置，
# 下方各节分别检验其中一项。
#
# **历史数据如何划分。** 样本从 2011 年开始，到 2025 年末结束。最后两年作为*留出集*：设计策略时不查看这段历史，
# 这样最终在留出集上评估时，结果就不是对已在同一数据上调优过的选择再做一次演练。本笔记本中的所有计算都使用更早的数据，称为开发期。
# `holdout_start` 标明两者的分界点。
#
# **策略交易什么。** `setup.yaml` 列出 30 种 CME 产品，分属七个板块。策略同时持有多头和空头；它考虑的最大组合规模是每侧 10 种产品，
# 因此每个调仓日都至少要有 20 种产品报价。第 B.2 节会据此检验资产池广度；这个门槛来自策略后续要搜索的组合规模网格，
# 并非另加的假设。
#
# **交易成本如何假定。** 跨越买卖价差的成本按最小价格变动单位数计算：大多数产品为 1 个，`setup.yaml` 中列为流动性较差的产品为 2 个。
# 第 B.3 节会将其换算为可跨产品比较的成本。
#
# **预测什么。** 策略预测未来 5 个交易时段的收益，另有一个变体预测未来 21 个交易时段的收益。主要预测期限为 5 个交易时段，
# 它同时决定调仓频率，以及训练数据与验证数据之间必须留出的间隔。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
PRODUCT_GROUPS = SETUP["universe"]["product_groups"]
DECLARED_PRODUCTS = sorted(p for g in PRODUCT_GROUPS.values() for p in g)
POSITIONS_PER_SIDE = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BREADTH_FLOOR = 2 * POSITIONS_PER_SIDE
SPREAD_TICKS = SETUP["costs"]["spread_ticks"]
ILLIQUID = set(SETUP["costs"]["illiquid_products"])
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(re.search(r"(\d+)d$", name).group(1)) for name in LABELS)
PRIMARY_HORIZON = int(re.search(r"(\d+)d$", PRIMARY_LABEL).group(1))

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {len(DECLARED_PRODUCTS)} products in {len(PRODUCT_GROUPS)} sectors")
print(
    f"  Up to {POSITIONS_PER_SIDE} positions long and {POSITIONS_PER_SIDE} short, so at least "
    f"{BREADTH_FLOOR} products must be quoted to fill both sides"
)
print(
    f"Assumed spread: {SPREAD_TICKS['liquid']} minimum price increment for most products, "
    f"{SPREAD_TICKS['illiquid']} for the {len(ILLIQUID)} listed as less liquid"
)
print(
    f"Forecast horizons: {' and '.join(f'{h} sessions' for h in HORIZONS)} ahead; "
    f"{PRIMARY_HORIZON} sessions is the primary horizon and sets the rebalancing frequency"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-a-futures-contract-is"></a>
#
# ### 什么是期货合约
#
# 期货合约约定在未来某个固定日期，按今天商定的价格买入或卖出固定数量的资产——例如一桶原油、一蒲式耳玉米或一篮子股票。
# 芝加哥商品交易所挂牌交易股票指数、利率、能源、金属、货币、农作物和畜牧业期货，并作为清算所介于每笔交易的买卖双方之间。
# 因此，这类组合具有实际可操作性：玉米仓位和黄金仓位属于同类工具，以相同方式交易，并由同一交易对手方清算。
#
# 每种产品会同时挂牌多个交割月份。离交割最近的合约称为**近月合约**，也是本策略交易的合约，因为几乎所有交易都集中在这里。
# 近月合约会到期，因此持仓超过几周就必须平仓，并在下一个交割月重新建仓。这称为**展期**。
#
# <a id="why-the-roll-matters-and-what-carry-is"></a>
#
# ### 为什么展期重要，以及什么是 carry
#
# 展期并非没有成本，其成本或收益可以提前观察。若下一个交割月的价格高于近月，每次展期都要卖出较便宜的合约、买入较贵的合约，
# 多头仓位会因此抵消一部分标的价格本身带来的收益；若下一个交割月价格较低，展期则会增加收益。这种影响的大小和方向称为 **carry**；
# 关键在于，只看今天的价格就能读出它，无需预测。
#
# 这正是截面期货策略具有可行性的原因。按 carry 对 30 种产品排序，做多排名靠前的产品、做空靠后的产品，押注的是已经可观测到的差异，
# 而不是任何单一市场的涨跌方向。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易时资产池是否存在？** 仓位每周调整一次，因此这些日期都必须有足够多的产品报价，才能同时填满多头和空头。
# 2. **典型价格变动带来的收益是否超过捕捉它的成本？** 每次往返交易都要两次跨越买卖价差，而玉米和股票指数的价差并不相同。
# 3. **历史数据是否足以进行诚实的评估？** 样本需要足够长，能够多次划分训练期和验证期，同时保持留出集不被触碰。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 资产池与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看资产池
#
# 加载器为每种产品、交割月份和交易时段返回一行数据。交割月份按距到期的远近编号，因此 `tenor == 0` 是近月合约，`tenor == 1` 是次近月合约。
# 第 B.4 节使用两者；其他部分只使用近月合约。
#
# 加载结果包含两个价格列，分别回答不同问题。`raw_close` 是交易所实际公布的结算价，也就是实际交易会采用的价格。`adj_close` 是*回溯调整后的价格*：
# 每次序列从一个交割月展期到下一个交割月时，都会调整较早的历史价格，使合约间跳变不再表现为价格变动。因此，回溯调整后的价格的差值代表收益，
# 而不是展期产生的伪变动，所以本笔记本用它衡量价格变动。还需注意一个特性：累计调整足够多后，回溯调整后的价格可能降至零或负值，
# 此时根据它计算百分比变化就失去了意义。下方所有除以该价格的运算都对此作了保护。

# %%
futures = load_cme_futures(products=DECLARED_PRODUCTS, start_date=START_DATE, end_date=END_DATE)
front = (
    futures.filter(pl.col("tenor") == 0)
    .select(["product", "session_date", "raw_close", "adj_close"])
    .sort(["product", "session_date"])
)
research = front.filter(pl.col("session_date") < pl.lit(HOLDOUT_START).str.to_date())

# 双向检查。若只检查已声明产品是否缺失，就无法发现归档数据中存在、但 `setup.yaml` 未声明的产品；它会悄然加入每个截面和每次排名。
# 上方的加载范围限定为已声明产品，因此这里断言这一限制没有排除任何内容：两组产品完全相同。
archive = set(load_cme_futures(start_date=START_DATE, end_date=END_DATE)["product"].unique())
missing = sorted(set(DECLARED_PRODUCTS) - set(research["product"].unique().to_list()))
undeclared = sorted(archive - set(DECLARED_PRODUCTS))
assert not missing, f"declared in setup.yaml but absent from the data: {missing}"
assert not undeclared, f"carried by the archive but not declared in setup.yaml: {undeclared}"
print(
    f"{research['product'].n_unique()} products, {len(research):,} settlements, "
    f"{research['session_date'].min()} to {research['session_date'].max()}"
)

# %% [markdown]
# 下表列出这 30 种产品，以及每份合约对应的交易承诺。交易所为每种产品公布一份规格；在根据价格计算任何内容前，值得先了解其中六个字段，
# 因为本笔记本中的所有成本数值都由这些字段推导而来。
#
# **合约规模。** 每份期货合约对应固定数量的标的，报价是该数量中每一个单位的价格。玉米合约对应 5,000 蒲式耳，按每蒲式耳报价；
# 澳元合约对应 A$100,000，按每澳元报价；E-mini S&P 500 合约对应指数的 50 倍，按指数点报价。因此，玉米这一列的单位是蒲式耳，
# 澳元这一列的单位是货币单位，S&P 这一列的单位是每个指数点对应的美元。该字段的作用就是把报价转换为金额。
#
# **最小价格变动单位**，即 *tick size*。报价能够变化的最小幅度。玉米每蒲式耳按四分之一美分变动，E-mini S&P 按四分之一指数点变动，
# 10 年期美国国债按面值百分之一的 1/64 变动。
#
# **Tick value。** 一个合约变动一个最小价格单位对应的美元金额，即最小变动单位乘以合约规模。交易所会单独公布这一数值，值得弄清楚为什么
# 两者并非总能直接相乘。玉米每蒲式耳的最小变动为四分之一美分，合约规模为 5,000 蒲式耳，因此一个最小变动对应合约价值变动 1,250——
# 但这是 1,250 美分而非 1,250 美元，因为玉米按每蒲式耳美分报价。交易所公布的 tick value 以美元计，下表展示了换算结果。谷物和畜牧业产品以美分报价；
# 美国国债合约报价采用面值百分比，而不是面值的小数。无论哪种方式，报价单位都是合约规模所计单位的百分之一，相差 100 倍。将公布的 tick value
# 除以最小变动单位与合约规模的乘积，可以逐个产品还原这个倍数，下方单元格会进行此检查。确认结果恰为 1 或 100，才能保证表中的合约价值以美元而非美分计。
#
# **合约价值**，也称 *notional value*，即一份合约的实际名义价值：结算价换算为每单位美元价格后乘以合约规模。表中统一采用留出期开始前的
# 最后一次结算价，因此不依赖本笔记本不得读取的数据。值得注意的是该列的跨度：一份玉米合约约对应 $24,000 的名义金额，
# 一份 NASDAQ-100 合约约对应 $340,000。因此，按每份合约美元金额报价的成本在不同产品中含义不同；下文所有成本都改为相对于合约价值表示。
#
# **初始保证金**及其对应的杠杆。持有期货合约不必支付合约价值，而是向清算所缴纳一笔保证金，随后每日根据价格变动结算盈亏。
# 保证金约为合约价值的几个百分点，两者之比就是该仓位的杠杆：下方的 2 年期美国国债合约仅需约 $1,300 保证金，
# 就能控制约 $206,000 的国债。这个比值并不代表仓位有多激进。交易所根据合约价格的波动幅度设定保证金，
# 因此价格波动最小的合约杠杆最高；2 年期国债的 158 倍杠杆，按日风险看比数字所暗示的更接近 8 倍杠杆的白银。
# 对本策略而言，这意味着需要筹集的资金是保证金的倍数，而不是所排名合约价值的倍数。
#
# 此处使用的保证金率来自 CME 公布的费率表，近似处理的部分也记录在本案例研究 README 的“保证金模型”一节：四种股指合约共用一个费率，
# 四种能源合约共用另一个费率，因此表中对应行的杠杆相同。这些费率可用于估算持仓成本的数量级，但并非经纪商报价。
#
# **交割月份。** 一种产品每年挂牌多少个合约，就决定该产品的仓位每年需要展期多少次。能源产品每年 12 个月都挂牌，因此持仓一年要展期 12 次。
# 货币、股指和美国国债每年挂牌 4 个合约，均匀分布在全年，因此每年展期 4 次。金属、农产品和畜牧业产品的次数大多介于两者之间，
# 并遵循各自的交割和销售季节周期。每次展期都要支付两次价差，并获得或付出 carry；因此这一列将每次展期获得的 carry 换算为年度 carry。
#
# 最后一列是每种产品在本样本中首次结算的日期。除 E-mini Russell 2000 于 2017 年加入外，其余产品从样本开端就已存在；
# 因此资产池规模随时间变化，而非固定不变。第 B.2 节将进一步分析这一点。

# %%
specs = yaml.safe_load((REPO_ROOT / "data/futures/market/futures_specs.yaml").read_text())
unticked = sorted(set(research["product"].unique().to_list()) - set(specs["products"]))
assert not unticked, f"no contract specification for: {unticked}"
listed = {p: specs["products"][p] for p in DECLARED_PRODUCTS}

ticks = pl.DataFrame(
    {
        "product": list(listed),
        "name": [p["name"] for p in listed.values()],
        "contract_size": [int(p["multiplier"]) for p in listed.values()],
        "tick": [p["tick_size"] for p in listed.values()],
        "tick_value": [p["tick_value"] for p in listed.values()],
        "margin_pct": [p["initial_margin_pct"] for p in listed.values()],
        "months_listed": [len(p["contract_months"]) for p in listed.values()],
    }
).with_columns(
    (pl.col("tick") * pl.col("contract_size") / pl.col("tick_value")).round(6).alias("quote_scale")
)
scales = set(ticks["quote_scale"].to_list())
assert scales <= {1.0, 100.0}, f"unexpected quote scale, expected 1 or 100: {sorted(scales)}"

sectors = pl.DataFrame(
    {
        "product": [p for g in PRODUCT_GROUPS.values() for p in g],
        "sector": [s for s, g in PRODUCT_GROUPS.items() for _ in g],
    }
)
REFERENCE_DATE = research["session_date"].max()
reference = research.filter(pl.col("session_date") == REFERENCE_DATE)
assert reference.height == len(DECLARED_PRODUCTS), (
    f"{reference.height} of {len(DECLARED_PRODUCTS)} products settle on {REFERENCE_DATE}"
)

universe = (
    reference.select("product", "raw_close")
    .join(ticks, "product")
    .join(sectors, "product")
    .join(research.group_by("product").agg(pl.col("session_date").min()), "product")
    .with_columns(
        (pl.col("raw_close") / pl.col("quote_scale") * pl.col("contract_size")).alias("value")
    )
    .with_columns(
        pl.col("value").round().cast(pl.Int64).alias("contract_value_usd"),
        (pl.col("value") * pl.col("margin_pct")).round().cast(pl.Int64).alias("margin_usd"),
        (1 / pl.col("margin_pct")).round(1).alias("leverage"),
        pl.when(pl.col("months_listed") == 12)
        .then(pl.lit("monthly"))
        .when(pl.col("months_listed") == 4)
        .then(pl.lit("quarterly"))
        .otherwise(pl.format("{} per year", pl.col("months_listed")))
        .alias("delivery_months"),
        pl.col("session_date").alias("first_session"),
    )
    .select(
        "sector",
        "product",
        "name",
        "contract_size",
        "tick",
        "tick_value",
        "contract_value_usd",
        "margin_usd",
        "leverage",
        "delivery_months",
        "first_session",
    )
    .sort(["sector", "product"])
)
print(
    f"Contract values are computed from the settlements of {REFERENCE_DATE}, "
    f"the last session before the holdout begins"
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width, tbl_width_chars=250):
    display(universe)

# %% [markdown]
# <a id="b2-how-many-products-are-quoted-when-the-strategy-rebalances"></a>
#
# ### B.2 策略调仓时有多少产品报价
#
# 策略每周在最后一个结算日调整仓位。这些日期就是**调仓日**，也只有在这些日期上资产池规模才重要。若只对整个样本计一个总数，
# 就会掩盖截面策略必须回答的问题：*在需要从中作出选择的那一刻，所有产品是否都在场？*
#
# 按一周中任意一天统计同样会掩盖这个问题，尤其会掩盖最糟的情况。每周最后一个交易时段通常是周五，但遇到假期时可能是周四；
# 假期正是结算文件只包含部分资产池产品的时段。因此，下方统计取每周最后一个交易时段（无论是星期几），并与最大组合需要的 20 种产品比较。

# %%
decisions = research.group_by(pl.col("session_date").dt.truncate("1w")).agg(
    pl.col("session_date").max().alias("decision_date")
)
breadth = (
    research.join(decisions, left_on="session_date", right_on="decision_date")
    .group_by("session_date")
    .agg(pl.col("product").n_unique().alias("n_products"))
    .sort("session_date")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["session_date"], breadth["n_products"], color=COLORS["blue"], linewidth=1.2)
ax.axhline(BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="both sides can be filled")
ax.set_ylim(0, len(DECLARED_PRODUCTS) + 2)
ax.set_ylabel("Products quoting on the rebalancing date")
ax.legend(frameon=False, fontsize=8, loc="lower right")
add_message_title(
    ax,
    "A handful of holiday weeks leave too few products to trade",
    subtitle="Products settling on the last session of each week, when the strategy rebalances",
)
show_with_alt(
    fig,
    "Line chart of products quoting on each rebalancing date from 2011 to 2024. The line sits "
    "flat at 29 until mid-2017, when it steps to 30 as the E-mini Russell 2000 first settles, "
    "and holds there. A dozen narrow downward spikes interrupt it, most reaching the high teens "
    "or low twenties and the deepest falling to 8. A dashed horizontal rule at 20 marks the "
    "breadth at which both sides of the book can still be filled; only the spikes cross it.",
)

# %% [markdown]
# <a id="b3-what-crossing-the-spread-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 跨越价差的成本，以及价格变动的价值
#
# 每笔交易都要支付卖方报价与买方报价之间的差额——即买卖价差——而且要支付两次：入场时一次，离场时一次。`setup.yaml` 假定大多数产品的价差为一个最小价格变动单位，
# 流动性较差的产品为两个；对于近月合约几乎连续交易的市场，这是一种常见假设。
#
# 要把这一假设换算为成本，需要知道最小价格变动单位本身；本笔记本从交易所公布的合约规格读取，而不是从结算价推断。数据中可以看到原因：
# 有些产品公布的结算价不在自身的最小变动网格上，因为结算价是时段结束时计算得出的数值，而非实际成交价。若从这些结算价推断最小变动单位，
# 得出的数值会小于交易所公布值，也就会低估真实交易成本。出现这种情况的产品列在下方。

# %%
between = (
    research.join(ticks, "product")
    .with_columns((pl.col("raw_close") / pl.col("tick")).alias("in_ticks"))
    .with_columns((pl.col("in_ticks") - pl.col("in_ticks").round()).abs().alias("offset"))
    .filter(pl.col("offset") > 1e-6)  # 位于变动网格上的价格，其相除结果精确到约 1e-12
    .group_by("product")
    .agg(pl.col("offset").min())
    .sort("product")
)
print(
    f"{between.height} of {research['product'].n_unique()} products settle off their own "
    f"increment grid ({', '.join(between['product'])}), the smallest offset "
    f"{between['offset'].min():.2f} of an increment"
)

# %% [markdown]
# 最小变动单位由规格固定后，假定价差就能换算为合约价值的基点成本，每种产品各有一个数值。一个基点是百分之一的百分之一；
# 以此方式表示成本，才能将玉米与股票指数进行比较。

# %%
illiquid, liquid = SPREAD_TICKS["illiquid"], SPREAD_TICKS["liquid"]
spread = pl.when(pl.col("product").is_in(ILLIQUID)).then(illiquid).otherwise(liquid)
cost = (
    research.group_by("product")
    .agg(pl.col("raw_close").median().alias("price"))
    .join(ticks, "product")
    .with_columns((spread * pl.col("tick") / pl.col("price") * 1e4).alias("spread_bps"))
    .sort("spread_bps")
)
COST_BPS = float(cost["spread_bps"].median())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(cost["product"], cost["spread_bps"], color=COLORS["blue"], width=0.7)
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
ax.set_ylabel("Round-trip spread (bps)")
ax.tick_params(axis="x", labelsize=6, rotation=90)
ax.legend(frameon=False, fontsize=8)
add_message_title(
    ax,
    "The same universe spans an order of magnitude in what a trade costs",
    subtitle="The assumed spread over the median settlement price, one bar per product",
)
show_with_alt(
    fig,
    "Bar chart of round-trip spread in basis points, one bar per product, sorted from cheapest "
    "to dearest. The equity index and currency contracts sit lowest at roughly half a basis "
    "point, the bars rise gradually through the metals and energy products, and the grains and "
    "livestock occupy the expensive tail, with corn highest at several times the median. A "
    "dashed horizontal rule marks the universe median, which about half the products sit below.",
)

# %% [markdown]
# 这些成本相差一个数量级，因此把一条统一成本线画在原始收益上，并不能回答任何具体产品的问题：足以覆盖股指价差的价格变动，未必足以覆盖玉米的价差。
# 因此，在比较之前先将每次变动除以对应产品自己的价差。经过这一标准化后，无论各产品实际成本如何，盈亏平衡点都在 1。
#
# 下方图表应从右侧读起：横轴上每个倍数对应的曲线值，是变动幅度至少达到该倍数的比例。曲线与 1 相交处，表示大于交易成本的价格变动所占比例。
#
# 需要明确这张图不表示什么：它展示的是开发期内所有产品、所有时段的价格变动幅度分布，不考虑方向。它不是策略收益：这里没有正负方向，
# 没有等待一天后入场的规则，也没有只取调仓日的限制。策略能否挑出那些方向有利的变动，是第 7 章之后要回答的问题；这里仅判断变动是否足够大、值得尝试。

# %%
returns = (
    research.with_columns(
        pl.when(pl.col("adj_close").shift(h).over("product") > 0)
        .then(pl.col("adj_close").pct_change(h).abs().over("product"))
        .alias(f"h{h}")
        for h in HORIZONS
    )
    .join(cost.select("product", "spread_bps"), "product")
    .with_columns(pl.col(f"h{h}") * 1e4 / pl.col("spread_bps") for h in HORIZONS)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    multiple, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="break-even on the spread")
ax.set_xscale("log")
ax.set_xlim(0.02, 2_000)
ax.set_xlabel("Size of the move as a multiple of the product's own spread (log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Almost every move at either horizon is larger than the spread it crosses",
    subtitle="Absolute price moves, each divided by the spread of the product it belongs to",
)
show_with_alt(
    fig,
    "Survival curves on a logarithmic x axis showing the fraction of absolute price moves at "
    "least as large as a given multiple of the product's own spread. Two curves, one for the "
    "5-session horizon and one for 21 sessions, both start at 1.0 and stay flat out to a "
    "multiple of about 3 before falling away, the 21-session curve staying above the 5-session "
    "one throughout. A dashed vertical rule at a multiple of 1 marks break-even on the spread; "
    "both curves are still at essentially 1.0 where it crosses.",
)

# %% [markdown]
# <a id="b4-how-long-the-carry-signal-stays-informative"></a>
#
# ### B.4 carry 信号能维持多久的信息性
#
# 只有当某个调仓日的数据到下一个调仓日仍包含信息时，每周调仓所付出的换手成本才值得。如果排名在两个周五之间完全变化，
# 策略付出成本交易的就只是噪声。
#
# 排名依据的是 carry；此处将其衡量为期限结构斜率，即次近月相对于近月的价格。斜率为正表示下一个合约更贵，因此每次展期都会让多头付出成本。
#
# “这种信息性可以维持多久？”由**自相关**回答：比较今天的斜率与若干个交易时段后的斜率之间的相关性。将自相关对交易时段数作图，
# 可以看到信号与自身过去的关系衰减得有多快。对于策略设计，关键是 5 个交易时段处的相关性，因为这正好是一个调仓间隔。
#
# 相关性先在每种产品内部计算，再跨产品求平均。把 30 种产品串接成一条长序列再计算相关性，当然也会得到一个数，但这个数是错的：
# 在每个产品历史结束、下一个产品开始的 29 个位置上，它都把黄金与铜进行比较。阴影带显示结果在产品之间的变化程度；
# 零值附近的灰色带则表示若斜率完全不含信息，自相关可能落入的范围。

# %%
research_window = pl.col("session_date") < pl.lit(HOLDOUT_START).str.to_date()
term = (
    futures.filter((pl.col("tenor") <= 1) & research_window)
    .pivot(on="tenor", index=["product", "session_date"], values="raw_close")
    .rename({"0": "near", "1": "deferred"})
    .drop_nulls()
    .filter(pl.col("near") > 0)
    .sort(["product", "session_date"])
    .with_columns(((pl.col("deferred") - pl.col("near")) / pl.col("near")).alias("slope"))
)
acf = panel_acf(term, entity_col="product", value_col="slope", max_lags=max(HORIZONS))

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.fill_between(acf["lag"], acf["acf_p10"], acf["acf_p90"], color=COLORS["blue"], alpha=0.15)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6)
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    label="range expected from no information",
)
ax.set_xlabel("Sessions between the two observations")
ax.set_ylabel("Correlation of the term-structure slope with itself")
ax.legend(frameon=False, fontsize=8, loc="upper right")
add_message_title(
    ax,
    "Carry changes slowly enough that a weekly rebalance still acts on it",
    subtitle="Averaged within each product, shaded from the 10th to the 90th percentile",
)
show_with_alt(
    fig,
    "Bar chart of the autocorrelation of the term-structure slope against the number of "
    "sessions between the two observations, from 0 to 21. The bars start at 1.0 and decay "
    "smoothly, passing roughly 0.5 near the one-week mark and still standing near 0.2 at 21 "
    "sessions. A grey band shows the 10th-to-90th-percentile spread across products, widening "
    "with distance, and a shaded horizontal strip around zero marks the range expected from no "
    "information; every bar stays clear of it.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本
#
# 前三节的图表可归纳为两个数值。第一个是 5 个交易时段的中位价格变动除以中位价差，表示典型变动比典型往返价差大多少。
# 第二个是超过所属产品自身价差的变动比例，也就是上方曲线与盈亏平衡线的交点。
#
# 这两个数值都不能说明策略已覆盖总成本。价差只是其中一部分；佣金和每次展期支付的滑点需要结合仓位规模计算，并在第 16 章的回测中纳入。
# 这两个数值能排除的是设计一开始就不成立的情况，即典型价格变动小于捕捉它的成本。

# %%
multiple = pl.col(f"h{PRIMARY_HORIZON}")
median_move_bps, beats_own_spread = (
    returns.drop_nulls(f"h{PRIMARY_HORIZON}")
    .select(
        (multiple * pl.col("spread_bps")).median().alias("mid"),
        (multiple > 1).mean().alias("share"),
    )
    .row(0)
)
print(
    f"Round-trip spread {cost['spread_bps'][0]:.2f} bps on {cost['product'][0]} to "
    f"{cost['spread_bps'][-1]:.2f} bps on {cost['product'][-1]}, median {COST_BPS:.2f} bps"
    f" | median {PRIMARY_HORIZON}-session move {median_move_bps:.1f} bps, ratio "
    f"{median_move_bps / COST_BPS:.0f}x, share beating their own spread {beats_own_spread:.3f}"
)

# %% [markdown] tags=["results"]
# 这 30 种产品的往返价差中位数为 1.13 个基点，范围从 E-mini Nasdaq-100 的 0.43 个基点到玉米的 5.80 个基点。
# 五个交易时段绝对变动的中位数为 121.2 个基点，约为中位价差的 100 倍；超过所属产品价差的价格变动占比为 0.991。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述三节提供了证据。本节将这些证据与 `setup.yaml` 中记录的选择结合起来，并说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 调仓频率
#
# `setup.yaml` 规定在周五结算时调仓，并在周一开盘时执行。第 B.3 节支持采用这一频率而不是更慢的频率：5 个交易时段内的价格变动已经能够轻松覆盖价差，
# 因此这一选择不是由成本迫使的。第 B.4 节从另一角度支持它，表明 carry 在相同时间间隔内尚未衰减消失。频率更高会更频繁地交易几乎没变的信号；
# 频率更低则会让部分信号闲置。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会让我们重新审视这一设计
#
# 可行性研究只有在某些结果会使我们停止推进时才有用。本笔记本能发现的一种情况是成本不可行：若大多数资产的假定价差都大于典型价格变动，
# 那么按排名交易所付出的成本会超过试图捕捉的变动，任何模型都无法解决这一点。第 B.5 节提供了检验这一情况的度量。
#
# 该设计的其他失败方式属于策略结果，而非数据属性，应在回测中衡量。`19_strategy_analysis` 会检查验证集 Sharpe 比率的置信区间是否完全高于零，
# 以及留出集相对于同产品等权组合的差值置信区间是否完全低于零。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# `setup.yaml` 按 carry 和动量为产品排序，并同时持有排名靠前和靠后的产品。持有排名靠后的产品意味着做空期货；在这个市场中不会产生额外成本，
# 因为无需借入股票，所以空头仓位的持有成本与多头一样低。每个仓位配置多少资金在此处有意留空，后续将比较七种配置规则来决定——
# 等名义金额、按排名得分比例分配、按产品近期波动率缩放，以及根据估计的协方差矩阵得出权重。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 走步验证结构
#
# <a id="d1-how-much-evaluation-has-to-spend"></a>
#
# ### D.1 评估样本有多少
#
# 一张日频价格面板看起来很大，但每周只行动一次的策略不能把每行都当作一个独立机会。它实际拥有的是调仓日。从这个角度看，
# 三个数字描述了样本：共有多少交易时段、其中多少是调仓日，以及典型调仓日有多少种产品可用。

# %%
print(
    f"Sessions {research['session_date'].n_unique():,} | rebalancing dates {len(decisions):,} "
    f"| products per rebalancing date {breadth['n_products'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 交叉验证折
#
# 模型在一段历史数据上拟合，再在其后的一段数据上评估；随后训练和评估窗口向前移动并重复此过程。每个先训练、后验证的组合称为一**折**；
# 这种评估方式称为**走步验证**，因为数据始终沿时间前进方向划分。
#
# 一个细节决定评估是否诚实。预测标签是未来 5 个交易时段的收益，因此训练区块末尾附近日期的标签会用到区块结束后的价格。
# 若紧接训练期的下一天就开始验证，模型评估时会部分接触到已见过的数据。解决方法是在两者之间留出足以覆盖预测期限的间隔，这称为**清除期**。
# 间隔宽度由 `labels.buffer` 在 `setup.yaml` 中指定；较长的 21 时段变体会声明自己的间隔，后续使用它的笔记本据此划分数据。
#
# 下方三个断言验证了图表无法证明的内容。与以年计的训练区块相比，清除间隔只有几个交易时段，图上无法看清；只有断言能确认它至少与预测期限等宽。
# 另外两个断言检查折数是否等于 `setup.yaml` 中声明的数量，以及验证窗口是否都未进入留出集。随后，图表直接绘制划分器返回的边界，
# 而不是重新计算，因此图示与实际折划分不会不一致。
#
# `generate_cv_splits` 按时间顺序为折编号，因此折 0 最早，最大编号是留出集之前的最后一折。图表按从早到晚的顺序绘制，并标出折号，
# 所以日期越晚、标签编号越大；后续各阶段打印的也是这些编号。
#
# 划分器接收完整样本，包括留出集，并根据 `evaluation.holdout_start` 自行应用留出边界；后续各阶段也都这样处理。若先裁剪数据，
# 大多数折的首个训练日期会向后移动几个交易时段，图表就会显示一个流程实际从未用于训练的窗口。

# %%
splits = generate_cv_splits(
    front.select("session_date").rename({"session_date": "timestamp"}),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(s["val_end"] for s in splits)
sessions = research["session_date"].unique().sort().to_numpy()
purge = min(int(((sessions > s["train_end"]) & (sessions < s["val_start"])).sum()) for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge >= PRIMARY_HORIZON, "the purge gap is narrower than the primary label horizon"

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
add_message_title(
    ax,
    "Each fold trains, pauses, then validates, and none reaches the holdout",
    subtitle="Training, purge and validation blocks exactly as the splitter returns them",
)
show_with_alt(
    fig,
    "Horizontal timeline with one row per fold, folds 0 to 4, spanning 2011 to 2026. Each row "
    "shows a long dark training block, a narrow unshaded purge gap, then a shorter amber "
    "validation block. The blocks step forward and the training window lengthens from fold to "
    "fold, so the validation blocks tile successive periods without overlapping. A shaded band "
    "on the right marks the holdout, which no fold's blocks reach.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本交接什么
#
# 什么也不交接。哪些产品可交易由交易所挂牌情况决定；某产品在给定日期要么有结算价、要么没有，因此后续笔记本无需读取资格规则。
# 下一本笔记本会基于本笔记本加载的同一批价格构建标签。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置的说明
#
# 每项设置占一行，列出其依据，以及读者使用自己的数据时何种情况应作出不同选择。
#
# | 设置 | 依据 | 何时应作出不同选择 |
# |---|---|---|
# | `universe.n_products` | B.2，每个调仓日有报价的产品数 | 资产池广度低于策略多空任一侧所需的持仓数 |
# | `decision.cadence` | B.3 价格变动幅度；B.4 carry 的持续时间 | 价格变动不再超过价差，或 carry 在一个调仓间隔内衰减 |
# | `costs.spread_ticks` | B.3，合约规格中的各产品最小价格变动单位 | 交易所调整最小变动单位，或产品的流动性等级发生变化 |
# | `evaluation.n_splits` | D.1 调仓日期；D.2 折边界 | 这些折已无法适配开发期 |
#
# 资产池广度图提出了一个单靠它无法回答的问题。若可用产品数低于 20，只有发生在普通交易日才是问题；若每年都发生在同一个假期，
# 而结算文件只包含当日实际交易的部分资产池，那么这属于已知且可预测的缺失，而非市场流动性变差。因此，下方列出低于门槛的每个日期、
# 其星期几以及是否为耶稣受难日。图中广度上升的日期也以相同方式确定，即从最后加入产品的首次结算日读取，而不是从坐标轴估读。
#
# 低于门槛的日期中有两个是普通周五，应与假期分开，因为它们完全不是市场本身造成的缺失。结算文件缺失与交易清淡的区别在于缺失的**形态**：
# 交易清淡时，流动性最差的合约会先消失，但近月仍保留；若文件未加载，则某产品的所有期限都会同时缺失。下方检查会测量这种形态，
# 并进一步查看每个日期缺失了哪些板块。结算任务覆盖的是清算场所，而非风险因子，因此预期各板块会整块缺失，只有一个例外：股指组跨越多个场所，
# E-mini Dow 属于 CBOT，而其他三个属于 CME；它也是两个日期中唯一只缺失部分产品的组——一个日期只缺 Dow，另一个日期则缺另外三个。
# 两个日期的各项指标都不符合交易清淡的特征，因此 `setup.yaml` 将它们列入 `universe.excluded_sessions`，构建标签和特征的笔记本会将其剔除。
# 本笔记本保留这些日期，因为它负责诊断该面板；若先移除这些广度异常，再画广度图，就什么也看不出来。

# %%
listings = (
    research.group_by("product").agg(pl.col("session_date").min().alias("listed")).sort("listed")
)
newest = listings.row(-1, named=True)
modal_before = breadth.filter(pl.col("session_date") < newest["listed"])["n_products"].mode().max()
modal_after = breadth.filter(pl.col("session_date") >= newest["listed"])["n_products"].mode().max()

thin = breadth.filter(pl.col("n_products") < BREADTH_FLOOR).sort("session_date")
good_friday = set(
    GoodFriday.dates(str(breadth["session_date"].min()), str(breadth["session_date"].max())).date
)
thin_lines = "\n".join(
    f"  {d} {d:%a} breadth {n:>2} " + ("Good Friday" if d in good_friday else "regular session")
    for d, n in zip(thin["session_date"], thin["n_products"], strict=True)
)

# 两个普通周五要对照完整的三个期限面板来测量，而非只看近月，这样“所有期限都缺失”是由本单元格验证得出，而非预先假设。
TENORS = futures["tenor"].n_unique()
gap_lines = []
for gap_date in [date.fromisoformat(str(d)) for d in SETUP["universe"]["excluded_sessions"]]:
    day = futures.filter(pl.col("session_date") == gap_date)
    absent = sorted(set(DECLARED_PRODUCTS) - set(day["product"].unique().to_list()))
    tenors_per_present = day.group_by("product").agg(pl.col("tenor").n_unique().alias("t"))
    partial = tenors_per_present.filter(pl.col("t") < TENORS).height
    absent_set = set(absent)
    whole, part = [], []
    for sector, members in PRODUCT_GROUPS.items():
        gone = sorted(p for p in members if p in absent_set)
        if not gone:
            continue
        if len(gone) == len(members):
            whole.append(sector)
        else:
            part.append(f"{sector} ({', '.join(gone)})")
    gap_lines.append(
        f"  {gap_date} {gap_date:%a} {len(absent)} of {len(DECLARED_PRODUCTS)} products absent, "
        f"each at all {TENORS} tenors; {partial} of the {len(day['product'].unique())} present "
        f"are short a tenor\n"
        f"    sectors losing every product: {', '.join(sorted(whole))}\n"
        f"    sectors losing only part: {', '.join(sorted(part)) if part else 'none'}"
    )

print(
    f"universe.n_products {SETUP['universe']['n_products']}, products per rebalancing date "
    f"{breadth['n_products'].min()} to {breadth['n_products'].max()}, most often {modal_before} "
    f"before {newest['product']} first settles {newest['listed']} and {modal_after} after\n"
    f"below the floor of {BREADTH_FLOOR} on {thin.height} of {len(breadth)} rebalancing dates, "
    f"{sum(d in good_friday for d in thin['session_date'])} of them Good Friday:\n"
    f"{thin_lines}\n"
    f"the two ordinary Fridays, against the full panel:\n" + "\n".join(gap_lines) + "\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, "
    f"last validation ends {last_val.date()}, holdout untouched\n"
    f"labels.buffer {LABEL_BUFFER}, narrowest purge gap {purge} sessions against the "
    f"{PRIMARY_HORIZON}-session primary horizon"
)

# %% [markdown] tags=["results"]
# 直到 E-mini Russell 2000 于 2017-07-10 首次结算前，资产池一直有 29 种产品，之后增至 30 种；某个耶稣受难日曾降至最低的 8 种。
# 在 678 个调仓日中，有 7 天低于 20 种产品的门槛：5 个耶稣受难日，另有 2 个普通周五。
#
# 这两个周五的问题是结算文件缺失，而非市场交易清淡；上方的测量结果说明了这一点。2020-02-28，面板中 30 种产品有 18 种完全缺失；
# 2014-06-13，另外 12 种缺失；两组没有重叠，合在一起正好覆盖全部资产池。每次缺失都是完整的——缺失产品在三个期限上都没有结算价，
# 而不是只缺远月、保留近月——并且板块是整块消失的。两次唯一出现部分缺失的板块都是股指，且符合对其他缺失的解释：
# 2020-02-28 保留三种 CME 合约、缺少 CBOT 合约；2014-06-13 则相反。每个日期缺失的都是一个交易场所，
# 这反映了结算任务的组织方式，而非交易兴趣变淡。缺失的产品在相邻交易时段都正常交易。因此，这两个日期所属面板是文件缺失；
# `setup.yaml` 将它们列入 `universe.excluded_sessions`，而 `02_labels`、`03_financial_features` 和 `04_model_based_features` 会在计算前将其剔除，
# 因为若某个日期只剩半个资产池，在该日期内部计算的百分位就无法与其他日期比较。
#
# 生成了 5 折，最后一个验证窗口于 2023-12-21 结束；训练区块与其后验证窗口之间最窄的间隔为 5 个交易时段，正好等于主要标签的预测期限。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在策略实际交易的日期统计资产池。** 若一周中任何一天都计入平均，就会把假期时无法填满多空两侧的交易时段平均掉；而这些时段恰恰决定设计能否奏效。
# 2. **从合约规格读取最小价格变动单位，而非从价格数据推断。** 结算价是计算值，其中一些并不落在自身的最小变动网格上，
#    因此从结算价推断出的变动单位会低估真实交易所需跨越的幅度。
# 3. **比较价格变动和成本前，先将所有产品换算到同一尺度。** 将每个变动除以其所属产品的价差，就能让盈亏平衡点统一落在 1；
#    当成本相差一个数量级时，用一条成本线覆盖原始收益无法做到这一点。
# 4. **先在每个实体内计算面板自相关，再取平均。** 将不同实体串成一个序列，会把它们之间的拼接边界也纳入测量。
# 5. **保护所有分母。** 回溯调整后的价格序列中的累计展期调整可能超过价格，使价格降至零；以非正数为基数计算的百分比变化并非收益。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 此处成本只计算买卖价差。佣金和每次展期支付的滑点都需要仓位规模才能计算，并在第 16 章的回测中纳入。
# - 价差取自合约规格中的假设值，并非根据报价测得；结算数据不包含买价或卖价。
#
# **下一步**：基于本开发期构建各声明预测期限的标签。

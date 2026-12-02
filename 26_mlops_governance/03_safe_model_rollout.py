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
# <a id="safe-model-rollout-a-promotion-gate-a-challenger-has-to-clear"></a>
#
# # 安全的模型发布：候选模型必须通过晋级门槛
#
# **第 26 章：MLOps 与治理**
# **执行环境**：本地 `uv`，仅使用 CPU
# **书中位置**：第 26 章第 26.4 节
# **前置条件**：第 25 章的部署验证，以及第 26.2–26.3 节的监控流程。
#
# **学习目标**：
# - 不投入资金，让候选模型与已部署模型并行运行，并评估候选模型会持有的投资组合。
# - 将晋级规则写成评估开始前就固定的阈值，使决策由规则作出，而非由查看结果的人决定。
# - 检查候选模型交易的投资组合是否仍与其将要替换的模型属于同一类型，而非只看它是否取得更好的数字。
# - 读懂候选模型未通过的晋级门槛，并指出要达到哪些条件才能通过。
#
# **影子模式**使用实时数据运行候选模型、记录其生成的交易，但不给它投入资金。这是利用模型未见数据进行评估的最低成本方式；代价是时间：影子窗口必须足够长，统计结果才有意义。
#
# 此处已部署模型是案例研究中的普通最小二乘拟合，候选模型是同一网格中的 Ridge 拟合。两个角色在计算任何性能数值前就已指定，且两个模型都从已保存的预测集读取，因此该比较不受 Notebook 偶然执行顺序的影响。
#
# 下方门槛有六项标准，候选模型必须全部通过。不宜部署的模型也可能满足其中任意一项；只凭一个数字决定晋级，迟早会把噪声当成改进。

# %%
"""安全的模型发布：在固定晋级门槛下以影子模式评估候选模型。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# **比较对象。** `INCUMBENT_CONFIG` 和 `CANDIDATE_CONFIG` 使用注册表中保存的名称，指定案例研究线性网格中的两个配置。预测哈希按内容寻址，案例研究重新拟合后会变化；配置名称则不会。因此，若 Notebook 固定写入哈希，上游发生任何变化后它就无法继续运行。
#
# **评估时段。** `HISTORICAL_START` 和 `HISTORICAL_END` 界定评估开始前仅用于描述两个模型的历史区间。`ROLLOUT_START` 和 `ROLLOUT_END` 界定影子评估所取的年份，`SHADOW_SESSIONS` 指定候选模型使用其中多少个交易时段：63 个交易时段约为一个季度，短到交易团队愿意等待，长到 Sharpe 估计不完全是噪声。本例不会读取案例研究的留出集。
#
# **交易内容。** `TOP_K` 是每个交易时段多空组合每一侧持有的标的数量。两侧各持有 100 个标的的组合，每个交易时段至少需要 200 个标的参与排序；否则两条交易腿会选到相同资产，所有价差将趋近于零。下方的构建逻辑会对此报错，而不会静默继续。
#
# **晋级条件。** 六个阈值都在此处预先固定，然后才逐项评估。
#
# `MIN_SHARPE_IMPROVEMENT` 是最小效应量，表示年化 Sharpe 至少要提高多少，才值得承担替换在用模型的成本和风险。阈值由对换模收益的判断确定，先于数据评估。
#
# `MAX_P_VALUE` 检验另一件事：观测到的改善能否与噪声区分开。这里要衡量的是同一批交易时段上两个 Sharpe 比率之差的不确定性。单独看任一组合，用 63 个交易时段估算年化 Sharpe 的标准误都接近 `sqrt(252/63)`，约为 2。但两个组合若对同一组标的给出相近排名，大部分噪声便是共有的，做差时会相互抵消。因此检验对两条日收益序列同时重采样，始终将同一天的收益配对，重采样次数由 `N_BOOTSTRAP` 指定。噪声可能使增幅越过最小效应量；有统计显著性的增幅也可能小到不值得换模。两项条件都要满足。
#
# `MIN_OBSERVATION_SESSIONS` 是门槛作出决策所需的最短窗口，从而避免候选模型仅凭表现良好的两周就提前晋级。
#
# `MIN_SIGNAL_CORRELATION` 和 `MIN_POSITION_AGREEMENT` 用于判断候选模型是否仍属于同一类模型。如果候选模型的评分与现有模型不相关，或持有的组合大多不同，它可能表现更好，但它属于另一种策略：用它替换现有模型会改变交易团队承担的敞口，这应由人作出决定，而不应只看 Sharpe 比较。
#
# `MAX_DRAWDOWN_RATIO` 限定候选模型的最大峰谷回撤可比现有模型差多少。候选模型可能是通过承担更多风险来改善 Sharpe；该标准用于发现这种情况。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
INCUMBENT_CONFIG = "ols"
CANDIDATE_CONFIG = "ridge_a100.0"
HISTORICAL_START = "2010-01-01"
HISTORICAL_END = "2014-12-31"
ROLLOUT_START = "2015-01-01"
ROLLOUT_END = "2015-12-31"
SHADOW_SESSIONS = 63
TOP_K = 100
MIN_SHARPE_IMPROVEMENT = 0.20
MAX_P_VALUE = 0.10
N_BOOTSTRAP = 2_000
MIN_OBSERVATION_SESSIONS = 63
MIN_SIGNAL_CORRELATION = 0.30
MIN_POSITION_AGREEMENT = 0.30
MAX_DRAWDOWN_RATIO = 1.25
TRADING_DAYS_PER_YEAR = 252
MIN_SESSIONS_PER_YEAR = 240
SEED = 42

# %%
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import Markdown, display

from case_studies.utils.uncertainty import compute_paired_uncertainty
from utils.paths import get_case_study_dir, registry_readonly_uri
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
REGISTRY_DB = Path(os.environ.get("ML4T_REGISTRY_SNAPSHOT", CASE_DIR / "run_log" / "registry.db"))

INCUMBENT = f"linear/{INCUMBENT_CONFIG}"
CANDIDATE = f"linear/{CANDIDATE_CONFIG}"


# %% [markdown]
# <a id="1-fix-who-is-deployed-and-who-is-applying"></a>
#
# ## 1. 固定已部署模型和申请晋级的候选模型
#
# 在计算任何统计量前先分配角色，并将两个模型都解析为注册表中该配置对应的确切预测集。先分配角色，才能使 Notebook 后续内容构成真正的检验：看到数值后才挑选的挑战者不再是候选模型，而是已经选出的结果。


# %%
@dataclass(frozen=True)
class PredictionIdentity:
    """注册表中记录的某个配置的验证预测。"""

    config_name: str
    training_hash: str
    prediction_hash: str


# %% [markdown]
# 通过 URI 中的 `mode=ro` 和连接上的 `PRAGMA query_only` 以只读方式打开数据库。评估候选模型需要读取案例研究结果记录，不应能够写入；SQLite 会按要求强制执行只读限制。
#
# 此处 URI 不得添加 `immutable=1`，因为它表示另一种保证：数据库在打开期间不会变化。每次参数搜索都会写入该注册表；不可变连接会跳过锁，并忽略预写日志，因此只读取最近写入之前主文件中的内容——可能是已被取代的行，也可能会将某张表误判为不存在。只有下载的产物包注册表满足这一保证：`scripts/download_artifacts.py` 会验证其目录树，之后该目录不可写；此时也必须设置该标志，因为除非明确告知文件不可变，WAL 读取器就必须创建 `-shm` 旁文件。`registry_readonly_uri` 会检查目录是否仍可写，并据此在两种模式间作出选择。


# %%
def open_registry_readonly(path: Path) -> sqlite3.Connection:
    """以只读、仅查询模式打开 SQLite 连接。"""
    connection = sqlite3.connect(registry_readonly_uri(path), uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


# %% [markdown]
# 仅有注册表行还不够：预测文件必须实际存在于磁盘上。如果某行对应的 parquet 从未写入，Notebook 会先成功解析模型角色，随后才在其他位置失败，届时问题原因已不再明显。


# %%
def load_prediction_identity(config_name: str) -> PredictionIdentity:
    """根据线性配置解析磁盘上的验证预测文件。"""
    query = """
        SELECT tr.config_name, tr.training_hash, ps.prediction_hash
        FROM training_runs tr
        JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
        WHERE tr.family = 'linear'
          AND tr.label = ?
          AND tr.config_name = ?
          AND ps.split = 'validation'
        ORDER BY tr.created_at DESC
    """
    predictions_dir = CASE_DIR / "run_log" / "predictions"
    with open_registry_readonly(REGISTRY_DB) as connection:
        rows = connection.execute(query, (PRIMARY_LABEL, config_name)).fetchall()
    for row in rows:
        if (predictions_dir / row[2] / "predictions.parquet").is_file():
            return PredictionIdentity(*row)
    raise RuntimeError(
        f"{CASE_STUDY_ID} has no validation predictions on disk for linear/{config_name} "
        f"on {PRIMARY_LABEL}."
    )


# %% [markdown]
#
# %%
incumbent = INCUMBENT
candidate = CANDIDATE
INCUMBENT_IDENTITY = load_prediction_identity(INCUMBENT_CONFIG)
CANDIDATE_IDENTITY = load_prediction_identity(CANDIDATE_CONFIG)

identity_summary = pd.DataFrame(
    [
        {
            "role": role,
            "configuration": identity.config_name,
            "training_hash": identity.training_hash,
            "prediction_hash": identity.prediction_hash,
        }
        for role, identity in (
            ("incumbent", INCUMBENT_IDENTITY),
            ("candidate", CANDIDATE_IDENTITY),
        )
    ]
)
identity_summary


# %% [markdown]
# <a id="2-reconstruct-historical-context-and-shadow-streams"></a>
#
# ## 2. 重建历史背景和影子模式序列
#
# 交易成本使用每条交易腿配置范围的中点。两个模型都应用同一成本规则。


# %%
def load_cost_bps(setup_path: Path) -> float:
    """以基点为单位加载交易成本区间的中点。"""
    setup = yaml.safe_load(setup_path.read_text())
    low, high = setup["costs"]["per_leg_cost_bps_range"]
    return float((low + high) / 2)


# %% [markdown]
# 加载预测时保留规范的 `symbol` 和 `timestamp` 结构，并在拼接前标记每个模型。


# %%
def load_run_predictions(run_hash: str, model_label: str) -> pl.LazyFrame:
    """加载一个内容寻址的预测集。"""
    from case_studies.utils.registry import read_predictions

    frame = read_predictions(CASE_STUDY_ID, run_hash, case_dir=CASE_DIR)
    score_col = "prediction" if "prediction" in frame.columns else "y_score"
    actual_col = "actual" if "actual" in frame.columns else "y_true"
    return frame.lazy().select(
        pl.col("timestamp").cast(pl.Date).alias("timestamp"),
        "symbol",
        pl.col(score_col).alias("score"),
        pl.col(actual_col).alias("actual"),
        pl.lit(model_label).alias("model"),
    )


# %% [markdown]
# 两个模型序列应用完全相同的请求日期区间。


# %%
def load_predictions(start: str, end: str) -> pd.DataFrame:
    """加载两个配置在同一时间区间内的预测序列。"""
    date_filter = (pl.col("timestamp") >= pl.lit(pd.Timestamp(start).date())) & (
        pl.col("timestamp") <= pl.lit(pd.Timestamp(end).date())
    )
    frames = [
        load_run_predictions(INCUMBENT_IDENTITY.prediction_hash, INCUMBENT).filter(date_filter),
        load_run_predictions(CANDIDATE_IDENTITY.prediction_hash, CANDIDATE).filter(date_filter),
    ]
    result = pl.concat(frames).collect().to_pandas()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    return result


# %% [markdown]
# 覆盖检查要求两个模型覆盖相同的已观察交易时段，并且覆盖请求日历区间的绝大部分。


# %%
def validate_coverage(frame: pd.DataFrame, start: str, end: str) -> None:
    """当模型序列未覆盖请求区间时，以拒绝方式停止。"""
    coverage = frame.groupby("model")["timestamp"].agg(["min", "max", "nunique"])
    assert coverage["min"].nunique() == 1 and coverage["max"].nunique() == 1

    observed_start = coverage["min"].iloc[0]
    observed_end = coverage["max"].iloc[0]
    requested_start = pd.Timestamp(start)
    requested_end = pd.Timestamp(end)
    expected_sessions = MIN_SESSIONS_PER_YEAR * (requested_end.year - requested_start.year + 1)
    assert requested_start <= observed_start <= requested_start + pd.Timedelta(days=7)
    assert requested_end - pd.Timedelta(days=7) <= observed_end <= requested_end
    assert coverage["nunique"].min() >= expected_sessions


# %% [markdown]
# 两个模型都转换为相同类型的投资组合：每个交易时段做多评分最高的 `TOP_K` 个标的，每个权重为 `1/TOP_K`；做空评分最低的 `TOP_K` 个标的，权重相同，因此多头和空头两侧的美元金额相等。交易成本按换手率计收，换手率相对于该模型自身的上期组合计算，因此每个模型只承担自身再平衡的成本，不会为另一个模型的再平衡付费。
#
# 该组合必须满足以下三个条件，才能符合其定义；任一条件不满足都会明确报错，而不会静默退化：
#
# - **至少对 `2 * TOP_K` 个标的进行排序。** 少于该数量时，两条交易腿会选择到同一批资产，且空头权重会被多头权重覆盖。组合不再是美元中性组合，所有价差都会趋近于零，下方门槛也会将其判定为候选模型没有优势。
# - **同一交易腿中不能重复出现标的。** 权重会累加到字典中，同一标的的第二行会覆盖第一行：组合持有的标的少于 `TOP_K` 个，每个权重仍为 `1/TOP_K`，而收益计算会将重复行计入两次。
# - **同一标的不能同时出现在两条交易腿中。** 同时做多和做空的标的净敞口为零，却仍分别占用两侧的一个名额。


# %%
def build_portfolio_stream(predictions: pd.DataFrame, top_k: int, cost_bps: float) -> pd.DataFrame:
    """根据预测排名构建日频多空净收益。"""
    rows: list[dict[str, object]] = []
    previous_weights: dict[str, dict[str, float]] = {}

    for (model_name, timestamp), frame in predictions.groupby(["model", "timestamp"], sort=True):
        ranked = frame.sort_values("score")
        if ranked["symbol"].nunique() < 2 * top_k:
            raise ValueError(
                f"{model_name} on {timestamp:%Y-%m-%d} ranks {ranked['symbol'].nunique()} "
                f"symbols, fewer than the {2 * top_k} a top-{top_k} against bottom-{top_k} "
                f"book needs. Lower TOP_K or widen the universe."
            )
        short = ranked.head(top_k)
        long = ranked.tail(top_k)
        for leg_name, leg in (("short", short), ("long", long)):
            if leg["symbol"].nunique() != top_k:
                raise ValueError(
                    f"{model_name} on {timestamp:%Y-%m-%d}: the {leg_name} leg holds "
                    f"{leg['symbol'].nunique()} distinct symbols across {len(leg)} rows."
                )
        if set(short["symbol"]) & set(long["symbol"]):
            raise ValueError(f"{model_name} on {timestamp:%Y-%m-%d}: long and short legs overlap.")
        weights = {symbol: -1 / top_k for symbol in short["symbol"]}
        weights.update({symbol: 1 / top_k for symbol in long["symbol"]})
        previous = previous_weights.get(model_name, {})

        turnover = 0.5 * sum(
            abs(weights.get(symbol, 0.0) - previous.get(symbol, 0.0))
            for symbol in set(weights) | set(previous)
        )
        rows.append(
            {
                "model": model_name,
                "timestamp": timestamp,
                "net_return": float(long["actual"].mean() - short["actual"].mean())
                - turnover * cost_bps / 10_000,
                "long_assets": set(long["symbol"]),
                "short_assets": set(short["symbol"]),
            }
        )
        previous_weights[model_name] = weights

    return pd.DataFrame(rows).sort_values(["model", "timestamp"]).reset_index(drop=True)


# %% [markdown]
# <a id="describe-both-models-before-the-evaluation-starts"></a>
#
# ### 在评估开始前描述两个模型
#
# 此处的信息系数是每个交易时段的模型评分与其预测收益之间的秩相关，先逐个交易时段计算，再在历史区间内取平均。使用秩相关而非普通相关，是因为多空组合只使用排序；逐时段计算，是因为模型要在同一日期内对各标的进行排序，而逐时段相关所表达的正是这种比较。
#
# 这里仅描述两个模型，不作任何决策：模型角色已在上文指定，下方门槛只根据影子窗口进行评分。


# %%
historical_predictions = load_predictions(HISTORICAL_START, HISTORICAL_END)
rollout_predictions = load_predictions(ROLLOUT_START, ROLLOUT_END)
validate_coverage(historical_predictions, HISTORICAL_START, HISTORICAL_END)
validate_coverage(rollout_predictions, ROLLOUT_START, ROLLOUT_END)

historical_daily_ic = (
    pl.from_pandas(historical_predictions)
    .group_by(["model", "timestamp"])
    .agg(pl.corr("score", "actual", method="spearman").alias("ic"))
    .filter(pl.col("ic").is_finite())
    .to_pandas()
)
historical_ic_context = (
    historical_daily_ic.groupby("model", as_index=False)["ic"]
    .mean()
    .rename(columns={"ic": "mean_daily_spearman_ic"})
    .assign(role=lambda frame: frame["model"].map({incumbent: "incumbent", candidate: "candidate"}))
    .sort_values("model")
    .reset_index(drop=True)
)
historical_ic_context[["role", "model", "mean_daily_spearman_ic"]]


# %% [markdown]
# <a id="3-run-the-candidate-without-capital"></a>
#
# ## 3. 不投入资金运行候选模型
#
# 影子窗口是两个模型在发布年份中共同覆盖的最初 `SHADOW_SESSIONS` 个交易时段。交易时段 $t$ 收盘后生成的评分，会与 `fwd_ret_1d` 配对；`02_labels` 将其定义为*复权收盘价*之间的前向收益，因此评分对应的是该收盘价到下一次收盘价之间的变动。不会用生成预测的同一根 K 线来评分，否则就等于让模型使用它不可能实际成交的价格。
#
# 另一个必须说明的不匹配发生在交易执行端。案例研究在收盘时作出决策，并在下一次开盘时入场；收盘到收盘标签包含隔夜变动，而下一次开盘入场无法获得这部分收益。因此，下方所有收益都是基于标签对该组合收益的代理，而非实际测量值。
#
# 这一不匹配也会影响模型之间的比较，而不仅是收益水平。两个模型持有不同标的，因此承受的隔夜变动也不同；将这部分收益从两者中去除，并不会使两者的结果以相同幅度变化。因此，门槛中的 Sharpe 差异是两个代理指标之间的差异。若要测量实际结果，需要使用开盘价并据此构建标签；这属于修改案例研究标签，而非本 Notebook 的改动范围。


# %%
rollout_dates = sorted(rollout_predictions["timestamp"].unique())
shadow_dates = rollout_dates[:SHADOW_SESSIONS]
assert len(shadow_dates) == SHADOW_SESSIONS

shadow_predictions = rollout_predictions[rollout_predictions["timestamp"].isin(shadow_dates)].copy()
shadow_stream = build_portfolio_stream(shadow_predictions, TOP_K, load_cost_bps(SETUP_PATH))
shadow_pivot = shadow_stream.pivot(
    index="timestamp", columns="model", values="net_return"
).reset_index()

assert len(shadow_pivot) == SHADOW_SESSIONS
shadow_pivot.head()


# %% [markdown]
# 年化 Sharpe 将日频均值与标准差之比乘以一年交易时段数的平方根。标准差使用样本标准差，这是基于 63 个观测值进行估计时应采用的形式。


# %%
def annualized_sharpe(returns: pd.Series) -> float:
    """根据日频收益计算年化 Sharpe。"""
    standard_deviation = returns.std(ddof=1)
    if standard_deviation == 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * returns.mean() / standard_deviation)


# %% [markdown]
# 回撤是复合净收益从峰值到谷值的最大损失。


# %%
def max_drawdown(returns: pd.Series) -> float:
    """计算收益序列的最大回撤。"""
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


# %% [markdown]
# <a id="measure-how-far-the-candidate-has-moved-from-the-incumbent"></a>
#
# ### 衡量候选模型相对于现有模型的变化
#
# 门槛使用两项指标。*信号相关性*是两个模型评分的秩相关，先在每个交易时段内计算，再取平均；它说明两者在一般交易日中是否以相同方式排列标的。*持仓一致度*是某个交易时段中两个组合共同持有的标的占任一组合所持标的并集的比例；它说明选取排名最高和最低的标的后，两者是否形成相同敞口。
#
# 逐交易时段计算相关性再取平均，而不是把所有标的和时段合并后计算单个相关性，才能使该指标描述排序情况。合并计算的相关性主要受两个模型的评分水平是否跨日同步变动影响；两个模型的每日评分水平即使高度同步，也仍可能在每个交易时段内给出不同的标的排序，而多空组合只使用这种排序。
#
# 这两项并非同一种测量。两个模型的排序几乎相同，仍可能在包含 100 个标的的交易腿边界处选出不同名称；秩相关性中等时，若两者在极值处意见一致，组合也仍可能高度重叠。


# %%
shadow_pair = shadow_predictions.pivot_table(
    index=["timestamp", "symbol"], columns="model", values="score"
).dropna()
per_session_rank_correlation = shadow_pair.groupby("timestamp").apply(
    lambda frame: frame[incumbent].corr(frame[candidate], method="spearman"),
    include_groups=False,
)
signal_correlation = float(per_session_rank_correlation.mean())

shadow_positions = shadow_stream.pivot(
    index="timestamp", columns="model", values=["long_assets", "short_assets"]
)
position_agreement = []
for timestamp in shadow_positions.index:
    incumbent_assets = (
        shadow_positions.loc[timestamp, ("long_assets", incumbent)]
        | shadow_positions.loc[timestamp, ("short_assets", incumbent)]
    )
    candidate_assets = (
        shadow_positions.loc[timestamp, ("long_assets", candidate)]
        | shadow_positions.loc[timestamp, ("short_assets", candidate)]
    )
    position_agreement.append(
        len(incumbent_assets & candidate_assets) / len(incumbent_assets | candidate_assets)
    )


# %% [markdown]
# <a id="score-the-shadow-books"></a>
#
# ### 评估影子组合
#
# 这些是每个组合本应获得的收益。由于没有投入资金，此处没有实际收益；回撤则是窗口内复合净收益从峰值到谷值的最大跌幅。


# %%
shadow_stats = pd.DataFrame(
    [
        {
            "model": model,
            "shadow_sharpe": annualized_sharpe(shadow_pivot[model]),
            "shadow_total_return": (1 + shadow_pivot[model]).prod() - 1,
            "shadow_max_drawdown": max_drawdown(shadow_pivot[model]),
        }
        for model in (incumbent, candidate)
    ]
)
shadow_stats


# %% [markdown]
# <a id="test-the-difference-on-paired-sessions"></a>
#
# ### 用同一批交易日检验 Sharpe 差异
#
# 配对检验按连续交易时段组成的块重采样，两个组合使用同一组索引。每次都在同一批日期上比较两个模型，并记录 Sharpe 差。各次差值的离散程度衡量了此次比较的不确定性。这里采用双侧 p 值：将重采样差值减去它们的均值后，统计其中距零至少与观测差值一样远的比例。


# %%
paired_test = compute_paired_uncertainty(
    shadow_pivot[candidate].to_numpy(),
    shadow_pivot[incumbent].to_numpy(),
    periods_per_year=TRADING_DAYS_PER_YEAR,
    label=PRIMARY_LABEL,
    n_boot=N_BOOTSTRAP,
    seed=SEED,
)
print(
    f"Sharpe difference {paired_test['sharpe_diff']:+.3f}, paired 95% interval "
    f"[{paired_test['sharpe_diff_ci95_lo']:+.3f}, {paired_test['sharpe_diff_ci95_hi']:+.3f}], "
    f"p = {paired_test['p_value']:.3f} "
    f"(block length {paired_test['bootstrap_block_length']:.0f} sessions)"
)
print(
    "Daily return correlation between the two books: "
    f"{shadow_pivot[candidate].corr(shadow_pivot[incumbent]):.3f}"
)


# %% [markdown]
# <a id="4-apply-the-promotion-gate"></a>
#
# ## 4. 应用晋级门槛
#
# 六个阈值在设置单元中已经固定，当时还没有上面的结果。晋级要同时满足全部六项，因为任何一项都可能发现其他标准漏掉的问题：Sharpe 的提高可能换来了更大风险，也可能落在估计噪声以内；有时收益改善确实存在，但模型执行的策略已经偏离交易团队批准的策略。


# %%
@dataclass(frozen=True)
class PromotionCriteria:
    """候选模型离开影子模式必须通过的标准。"""

    min_sharpe_improvement: float = MIN_SHARPE_IMPROVEMENT
    max_p_value: float = MAX_P_VALUE
    min_observation_sessions: int = MIN_OBSERVATION_SESSIONS
    min_signal_correlation: float = MIN_SIGNAL_CORRELATION
    min_position_agreement: float = MIN_POSITION_AGREEMENT
    max_drawdown_ratio: float = MAX_DRAWDOWN_RATIO


# %% [markdown]
# 每个观测值都与事先声明的阈值比较。六行都通过，模型才能晋级。下表列出了完整依据，可以直接看到哪一项决定了结果，以及它离阈值还有多远。


# %%
criteria = PromotionCriteria()
candidate_row = shadow_stats.loc[shadow_stats["model"] == candidate].iloc[0]
incumbent_row = shadow_stats.loc[shadow_stats["model"] == incumbent].iloc[0]
sharpe_improvement = float(candidate_row["shadow_sharpe"] - incumbent_row["shadow_sharpe"])
drawdown_ratio = float(
    abs(candidate_row["shadow_max_drawdown"]) / max(abs(incumbent_row["shadow_max_drawdown"]), 1e-6)
)
mean_position_agreement = float(np.mean(position_agreement))


# %% [markdown]
# 审计表保留了观测值、固定要求和逐行结果，用于解释最终决策。


# %%
promotion_checks = pd.DataFrame(
    [
        (
            "Sharpe improvement",
            sharpe_improvement,
            criteria.min_sharpe_improvement,
            sharpe_improvement >= criteria.min_sharpe_improvement,
        ),
        (
            "Sharpe difference p-value",
            paired_test["p_value"],
            criteria.max_p_value,
            paired_test["p_value"] <= criteria.max_p_value,
        ),
        (
            "Observation sessions",
            len(shadow_dates),
            criteria.min_observation_sessions,
            len(shadow_dates) >= criteria.min_observation_sessions,
        ),
        (
            "Signal correlation",
            signal_correlation,
            criteria.min_signal_correlation,
            signal_correlation >= criteria.min_signal_correlation,
        ),
        (
            "Position agreement",
            mean_position_agreement,
            criteria.min_position_agreement,
            mean_position_agreement >= criteria.min_position_agreement,
        ),
        (
            "Drawdown ratio",
            drawdown_ratio,
            criteria.max_drawdown_ratio,
            drawdown_ratio <= criteria.max_drawdown_ratio,
        ),
    ],
    columns=["criterion", "observed", "required", "passed"],
)
promotion_checks


# %% [markdown]
# 晋级决定直接读取表中六行的结果。案例数据重建后重新运行，报告就会反映新数据实际产生的决定。
#
# 读最终决定之前，先看信号相关性和持仓一致度。两者都很高，表明这个候选模型只是对现有模型的小幅调整。这也是常见情形：这两项检查主要用来识别出自不同模型家族的候选模型，对这里相近的两个模型不会构成障碍。
#
# 两个组合在此窗口内都亏损。两个负 Sharpe 之间仍然可能存在 Sharpe 改善，但这并不能证明任一模型值得部署。此门槛不判断现有模型是否应该继续运行；这是另一个问题，晋级门槛并不适合回答。


# %%
promotion_passed = bool(promotion_checks["passed"].all())
failed = promotion_checks.loc[~promotion_checks["passed"], "criterion"].tolist()

display(
    Markdown(
        f"""
**Decision: {"promote" if promotion_passed else "hold in shadow"}.**
Over {len(shadow_dates)} shadow sessions, `{incumbent}` records an annualized Sharpe of
{incumbent_row["shadow_sharpe"]:.2f} and `{candidate}` records
{candidate_row["shadow_sharpe"]:.2f}, a difference of {sharpe_improvement:+.2f} against a
required {criteria.min_sharpe_improvement:.2f}.
{
            "Every criterion is met, so the candidate leaves shadow mode."
            if promotion_passed
            else "Unmet: " + ", ".join(failed) + ". The candidate receives no capital."
        }
"""
    )
)


# %% [markdown]
# <a id="5-look-at-what-the-gate-decided-on"></a>
#
# ## 5. 查看门槛所依据的结果
#
# 两幅图回答不同的问题。第一幅给出两个组合在影子窗口中的实际表现，便于读者先了解汇总统计量的来源。第二幅将观测到的 Sharpe 差及其配对区间与晋级阈值并列。晋级判断关注的是差值能否过关，单看期末哪条曲线更高无法回答这个问题。


# %%
shadow_growth = shadow_pivot.assign(
    **{
        incumbent: (1 + shadow_pivot[incumbent]).cumprod() - 1,
        candidate: (1 + shadow_pivot[candidate]).cumprod() - 1,
    }
)

# %% [markdown]
# 第一个面板展示两个影子组合扣除成本后的复合收益。


# %%
def draw_shadow_panel(ax) -> None:
    """绘制两个组合在影子窗口内的累计净收益。"""
    ax.plot(
        shadow_growth["timestamp"],
        shadow_growth[incumbent],
        color=COLORS["neutral"],
        label=f"{incumbent} (incumbent)",
    )
    ax.plot(
        shadow_growth["timestamp"],
        shadow_growth[candidate],
        color=COLORS["blue"],
        linestyle="--",
        label=f"{candidate} (candidate)",
    )
    add_message_title(
        ax,
        "Cumulative shadow return, incumbent against candidate",
        subtitle=(
            f"{SHADOW_SESSIONS} sessions from {ROLLOUT_START}; "
            f"top-{TOP_K} against bottom-{TOP_K}, net of costs"
        ),
    )
    ax.set_xlabel("Shadow date")
    ax.set_ylabel("Cumulative net return (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    format_pct_axis(ax)
    ax.legend()


# %% [markdown]
# 第二幅图把观测到的 Sharpe 改善与晋级阈值直接比较。误差线是上面报告的配对区间；如果它延伸到零以下，数据就不能排除候选模型表现更差的可能。


# %%
def draw_hurdle_panel(ax) -> None:
    """将观测到的 Sharpe 改善幅度与固定晋级门槛进行比较并绘图。"""
    interval = (paired_test["sharpe_diff_ci95_lo"], paired_test["sharpe_diff_ci95_hi"])
    ax.barh(
        ["Observed lift"],
        [sharpe_improvement],
        xerr=[[sharpe_improvement - interval[0]], [interval[1] - sharpe_improvement]],
        color=COLORS["blue"],
        ecolor=COLORS["neutral"],
        capsize=6,
        height=0.45,
    )
    ax.axvline(
        criteria.min_sharpe_improvement,
        color=COLORS["negative"],
        linestyle="--",
        linewidth=1.5,
        label=f"Required: {criteria.min_sharpe_improvement:.2f}",
    )
    ax.annotate(
        f"{sharpe_improvement:.3f}",
        (sharpe_improvement, 0.3),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        color=COLORS["blue"],
    )
    add_message_title(
        ax,
        "Observed Sharpe difference against the required threshold",
        subtitle=(
            "Candidate minus incumbent, annualized over the shadow window, "
            "with its paired 95% interval"
        ),
    )
    ax.set_xlabel("Annualized Sharpe improvement")
    low = min(0.0, interval[0])
    high = max(criteria.min_sharpe_improvement, interval[1])
    margin = 0.1 * (high - low)
    ax.set_xlim(low - margin, high + margin)
    ax.axvline(0.0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_ylim(-0.7, 0.7)
    ax.legend(loc="upper right")


# %% [markdown]
# 上半图按日期展示影子窗口内的累计净收益。灰色实线代表现有模型，蓝色虚线代表候选模型，纵轴为百分比。下半图的横条标出候选模型的年化 Sharpe 增幅，误差线给出上文计算的配对 bootstrap 置信区间。细竖线表示零，竖直虚线标出晋级所需的最小增幅。


# %%
# 每根横向柱形需要三分之一高度，而不是一半。
fig, axes = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [3, 1]},
    constrained_layout=True,
)
draw_shadow_panel(axes[0])
draw_hurdle_panel(axes[1])
show_with_alt(
    fig,
    "Two stacked panels. Upper: cumulative net return over the shadow window for the "
    "incumbent as a solid grey line and the candidate as a dashed blue line, both as "
    "percentages against a date axis. Lower: a single horizontal bar giving the candidate's "
    "annualized Sharpe improvement over the incumbent, annotated with its value, with an "
    "error bar spanning its paired-bootstrap 95% interval, a thin vertical line at zero and a "
    "dashed vertical line at the threshold promotion requires.",
)


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 在评估运行前写下晋级规则。查看结果后再选择的阈值就不再是真正的阈值；只有 Notebook 中先定义规则、后读取结果的执行顺序能确保二者不混淆。
# 2. 分别检查改善幅度是否值得换模、观测到的差异能否与噪声区分。最小效应量回答前一个问题。后一个问题要检验配对差值：两个组合若对同一批标的给出近似排名，其估计误差也大多相同。两者 Sharpe 差的噪声远小于任一 Sharpe 的噪声，不配对的检验很难看出这种差异。
# 3. 检查候选模型是否仍属于同一策略。候选模型评分与现有模型相关、投资组合与现有组合重叠，才可称为模型升级；若不满足这些条件，即使同样的数字更好，也代表不同的风险敞口，应由人决定是否采用。
# 4. 让每个模型承担自身的换手成本。候选模型可能通过更频繁交易取得更好的毛收益，却得到更差的净收益；晋级门槛必须评估净收益。
# 5. 让候选模型留在影子模式本身就是一个完整结果。任何一项标准未满足，就无需进入分阶段发布或 A/B 测试；候选模型可继续无资金运行，直到满足条件或被撤回。
#
# **已知限制**
#
# - 从已存储验证预测中截取的影子窗口，并不等同于实盘影子模式。候选模型没有经历订单排队、成交或数据源中断，而影子模式正是为发现这些问题而存在。
# - 此处所有收益都来自收盘到收盘标签，而案例研究在下一次开盘时入场。由于两个模型持有的标的不同、承受的隔夜变动也不同，因此两者的收益水平和收益差异都只是代理值。
# - 63 个交易时段只是单一标的范围内一年的一个季度。这里给出的晋级阈值结构有合理依据，但尚未校准；交易团队应根据自身历史晋级情况及其结果设置阈值。
# - 该投资组合是按排名等权构建的简单多空组合，并采用每条交易腿固定成本。它不是案例研究回测的策略，不能将此处收益当作该策略的收益。
# - 持仓一致度以两个模型所持标的的并集为基准，因此一个模型做多、另一个模型做空同一标的，也会被计为持有一致。
#
# **下一步**：参见 `04_circuit_breakers`，了解保护通过晋级、可进入实盘运行的模型的控制措施。

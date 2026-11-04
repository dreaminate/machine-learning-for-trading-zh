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

# %% [markdown] tags=[]
# <a id="mechanism-plausibility-checks-for-feature-triage"></a>
#
# # 特征筛查的机制合理性检查
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.5 节 - 从相关性到因果性
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 为特征评估实现一组**轻量级证伪检验**。
# 这些检验用于补充第 7.3 节基于相关性的 IC 分析，检查特征与结果之间的关联
# 是否与提出的机制*一致*。
#
# **注意**：这些检查不能识别因果效应。它们是由机制推理指导的稳健性诊断，
# 每次只检验一组特征-结果关系，无法识别多变量混杂。
# 正式因果识别将在第 15 章介绍。
#
# 我们先做一个**特征 × 期限扫描**，扩展 [`07_multiple_testing`](07_multiple_testing.ipynb) 中的 ETF 结果；该扫描在 5 日期限下没有特征通过 BH-FDR。
# 将搜索范围扩大到 10 个特征 × 3 个期限，并对全部 30 项检验校正后，只有长回看期动量特征（252d 和 12-1）通过，而且它们都出现在 5 日期限下。
# 它们的最大 IC 出现在 21 日期限，但未通过校正阈值；对于 92 只 ETF、14 年数据而言，这一结果弱于教材中的研究结论（Jegadeesh 和 Titman，1993；Asness 等，2013），但这是诚实的结果。
# 随后，我们对扫描选出的两个特征执行三项诊断检查：
#
# - **12-1 Momentum**（跳过最近一个月的 12 个月收益率）：通过筛查，但有可执行的注意事项——它携带真实的横截面信息（滞后期 0 最强），不预测国债收益，却集中在低波动率状态。
# - **Short-term reversal**（取反的 1 日收益）：未通过筛查——21 日期限下没有显著 IC，且唯一一个显著单元未通过第 4.1 节的标签平移检查。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 执行多特征、多期限 IC 扫描，定位信号所在区域
# 2. 使用 DAG 术语陈述假设机制，包括混杂因素、中介变量和碰撞变量
# 3. 实现时点安慰剂检验：平移特征并检查 IC 半衰期
# 4. 执行共同驱动因素检查：不相关的结果不应出现效应
# 5. 评估市场状态异质性：检查不同 VIX 状态下 IC 的稳定性
# 6. 将结果解释为筛查决策：proceed（继续）、revise（修订）或 stop（停止）
#
# <a id="book-reference"></a>
#
# ## 对应正文
#
# 第 7.5 节在 `etfs` 资产池上使用 21 日前瞻收益标签，
# 对两个特征执行三项核心检查。本 notebook 生成正文示例引用的
# 特征扫描热力图和双特征诊断结果。
#
# **前置知识**：[`05_signal_evaluation`](05_signal_evaluation.ipynb) 与
# [`06_ic_inference`](06_ic_inference.ipynb) 介绍 IC 分析；
# [`07_multiple_testing`](07_multiple_testing.ipynb) 说明为什么需要扩展预测期限。

# %% tags=[]
"""用于特征筛查的机制合理性检查。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.multitest import multipletests

from data import load_etfs, load_macro
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 时会激活 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2010-01-01"
# 置换次数为 B 时，检验能分辨的最小 p 值是 1/(B+1)。B=200 时，该下限为 0.005，粗于本 notebook 报告的显著性水平。
N_PERMUTATIONS = 1000
# 根据章节目录解析，而非当前工作目录：运行器会将 cwd 设为章节目录，
# 因此使用仓库相对路径的字面量会让产物多写入一层目录。
OUTPUT_DIR = get_chapter_dir(7) / "output"

# %% tags=[]
set_global_seeds(SEED)


# %% [markdown] tags=[]
# <a id="motivation-why-expand-the-search"></a>
#
# ## 动机：为什么要扩大搜索范围？
#
# [`07_multiple_testing`](07_multiple_testing.ipynb) 的多重检验扫描发现，
# 在 ETF 5 日期限下，13 个短回看期特征中没有一个通过 BH-FDR 校正。
# 可能有两种解释：特征确实没有信息，或对于包含 100 个资产的资产池而言，
# 5 日期限太短，无法体现横截面预测能力。跨资产动量在月度及更长期限已有充分证据
# （Asness、Moskowitz 与 Pedersen，2013），但在周频基本不存在。
#
# 为区分这两种解释，这里对 10 个特征和 3 个期限（5 日、21 日、63 日）进行扫描。
# 该扫描用于判断哪些特征-期限组合包含信号，并从中选择两个特征
# 进行后续的机制合理性检查。

# %% [markdown] tags=[]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 使用完整 ETF 资产池，其中约有 92 个非债券资产，并从 FRED 宏观数据加载 VIX，
# 用于按市场状态分组。分析资产池排除国债 ETF，
# 但保留 IEF 作为共同驱动因素对照。

# %% tags=[]
etfs = load_etfs()

END_DATE = date(2024, 1, 1)

etfs = etfs.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).sort(["symbol", "timestamp"])

print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %% tags=[]
# 加载 VIX，用于按市场状态分组
vix_raw = load_macro(series=["vixcls"])
vix = vix_raw.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).drop_nulls(subset=["vixcls"])

print(f"VIX: {len(vix):,} observations")
print(f"VIX range: {vix['vixcls'].min():.1f} to {vix['vixcls'].max():.1f}")

# %% tags=[]
# 计算 Treasury 的 21 日前瞻收益（共同驱动因素对照）
TREASURY_SYMBOL = "IEF"  # 7—10 年期美国国债 ETF
LABEL_HORIZON = 21  # 日

treasury_fwd = (
    etfs.filter(pl.col("symbol") == TREASURY_SYMBOL)
    .sort("timestamp")
    .with_columns(
        (pl.col("close").shift(-LABEL_HORIZON) / pl.col("close")).log().alias("treasury_fwd_return")
    )
    .select(["timestamp", "treasury_fwd_return"])
    .drop_nulls()
)

# 在此处明确报错，而不是让错误静默传到后续单元；参见上方说明。
if treasury_fwd.is_empty():
    raise ValueError(
        f"No {TREASURY_SYMBOL} rows between {START_DATE} and {END_DATE}, so the "
        f"shared-driver control cannot be built and the analysis frame would be empty. "
        f"Universe contains: {sorted(etfs['symbol'].unique().to_list())}"
    )

# %% [markdown] tags=[]
# <a id="compute-features-and-labels"></a>
#
# ### 计算特征和标签
#
# 共同驱动因素对照采用内连接语义，因此若缺少国债序列，分析不会只是变弱——数据会变为空，后续所有统计量都会在空数据上计算。
# 因此，下方加载会立即明确报错，而不是等到后续单元因某个缺失字段而报错。
#
# 我们计算 10 个特征，涵盖四类（动量、反转、趋势、波动率），并计算三个期限（5d、21d、63d）的前瞻收益。所有特征
# 只使用时点 $t$ 已有的数据（无前视）。12-1 动量遵循学术惯例，跳过最近一个月，以避免受到短期反转的污染。

# %% tags=[]
# 从分析资产池中排除国债/债券 ETF
TREASURY_SYMBOLS = ["IEF", "TLT", "SHY", "AGG", "BND", "TIP", "GOVT", "BNDX", "VGSH"]

analysis = (
    etfs.filter(~pl.col("symbol").is_in(TREASURY_SYMBOLS))
    .with_columns(
        # 用于计算波动率的日收益率
        pl.col("close").pct_change().over("symbol").alias("daily_ret"),
    )
    .with_columns(
        # ── 动量特征 ──
        (pl.col("close") / pl.col("close").shift(21).over("symbol")).log().alias("mom_21d"),
        (pl.col("close") / pl.col("close").shift(63).over("symbol")).log().alias("mom_63d"),
        (pl.col("close") / pl.col("close").shift(126).over("symbol")).log().alias("mom_126d"),
        (pl.col("close") / pl.col("close").shift(252).over("symbol")).log().alias("mom_252d"),
        # 12-1：跳过最近一个月，采用 Jegadeesh-Titman 惯例
        (pl.col("close").shift(21).over("symbol") / pl.col("close").shift(252).over("symbol"))
        .log()
        .alias("mom_12_1"),
        # 过去 126 日年化波动率
        (pl.col("daily_ret").rolling_std(126).over("symbol") * np.sqrt(252)).alias("vol_126d"),
        # ── 反转特征 ──
        (pl.col("close").shift(1).over("symbol") / pl.col("close")).log().alias("rev_1d"),
        (pl.col("close").shift(5).over("symbol") / pl.col("close")).log().alias("rev_5d"),
        # ── 趋势 ──
        (
            (pl.col("close") - pl.col("close").rolling_mean(200).over("symbol"))
            / pl.col("close").rolling_mean(200).over("symbol")
        ).alias("dist_200ma"),
        # ── 波动率 ──
        (
            pl.col("daily_ret").rolling_std(20).over("symbol")
            / pl.col("daily_ret").rolling_std(60).over("symbol")
        ).alias("rvol_ratio"),
        # ── 前瞻收益（标签）──
        (pl.col("close").shift(-5).over("symbol") / pl.col("close")).log().alias("fwd_5d"),
        (pl.col("close").shift(-21).over("symbol") / pl.col("close")).log().alias("fwd_21d"),
        (pl.col("close").shift(-63).over("symbol") / pl.col("close")).log().alias("fwd_63d"),
    )
)

# %% tags=[]
# 风险调整特征及标签别名（需要上一步生成的 vol_126d）
analysis = analysis.with_columns(
    (pl.col("mom_126d") / pl.col("vol_126d")).alias("adj_mom_126d"),
    pl.col("fwd_21d").alias("forward_return"),
)

# %% tags=[]
# 合并 VIX，用于按市场状态分组
analysis = analysis.join(vix, on="timestamp", how="left").drop_nulls(subset=["vixcls"])

# 合并 Treasury 前瞻收益，用于共同驱动因素检查
analysis = analysis.join(treasury_fwd, on="timestamp", how="left").drop_nulls(
    subset=["treasury_fwd_return"]
)

n_symbols = analysis["symbol"].n_unique()
n_dates = analysis["timestamp"].n_unique()
print(f"Analysis panel: {len(analysis):,} rows, {n_symbols} symbols, {n_dates:,} dates")
if n_dates > 0:
    print(f"Cross-section size: ~{len(analysis) // n_dates} assets per date")
else:
    print("Cross-section size: N/A (no dates after join)")

# %% [markdown] tags=[]
# 下方的置换辅助函数按日期预先计算并标准化两侧的排名。重新标记不会改变排名，置换也不会改变向量的均值或标准差，因此置换后两组排名的 Spearman IC，
# 等于两组标准化排名向量点积除以样本数。除浮点误差外，这与通用相关系数函数的结果一致，且速度快一个数量级以上；这很重要，因为循环会对每个置换的每个日期各运行一次。

# %% [markdown] tags=[]
# <a id="cross-sectional-ic-function"></a>
#
# ## 横截面 IC 函数
#
# 在每个日期上计算各特征与前瞻收益之间的 Spearman 秩相关，
# 得到 IC 时间序列。该框架与第 7.3 节一致。


# %% tags=[]
def _contiguous_groups(sorted_keys: np.ndarray) -> list[np.ndarray]:
    """对于已按键排序的数组，返回每组连续相同键值对应的行索引。"""
    if len(sorted_keys) == 0:
        return []
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    return np.split(np.arange(len(sorted_keys)), starts[1:])


def block_permutation_null(
    df: pl.DataFrame,
    feature_col: str,
    baseline_ic: float,
    seed: int,
    n_permutations: int,
) -> tuple[np.ndarray, float, float]:
    """按标签期限分块构造横截面 IC 的置换原假设分布。

    如果在每个日期分别独立打乱资产，就相当于假设逐日期 IC 相互独立，因此原假设均值的离散程度会按 sigma/sqrt(n_dates) 缩小。
    标签是按日采样、期限为 LABEL_HORIZON 天的前瞻收益；相邻日期共享除一天外的全部收益，因此收益与逐日期 IC 都有很强的自相关，真实离散程度远大于此。
    每个 LABEL_HORIZON 个交易时段抽取一次资产重新标记，并在整个区块内固定，与 ``05_signal_evaluation`` 的做法一致。

    返回 ``(null_ics, perm_p, perm_resolution)``。p 值按 ``(r + 1) / (B + 1)`` 计算，因此置换检验的 p 值不可能恰好为零：
    观测到的分配本身也是原假设下的一种排列；若进行 B 次置换，可分辨的最小值为 ``1 / (B + 1)``。
    """
    perm_df = df.drop_nulls([feature_col, "forward_return"]).sort(["timestamp", "symbol"])
    dates_arr = perm_df["timestamp"].to_numpy()
    symbol_codes = perm_df["symbol"].cast(pl.Categorical).to_physical().to_numpy()
    n_symbols = int(symbol_codes.max()) + 1
    feat_arr_p = perm_df[feature_col].to_numpy()
    ret_arr_p = perm_df["forward_return"].to_numpy()

    # 每个日期的排名都已预先计算并标准化；参见上方说明。
    def _z(v: np.ndarray) -> np.ndarray | None:
        sd = v.std()
        return (v - v.mean()) / sd if sd > 0 else None

    date_groups = [idx for idx in _contiguous_groups(dates_arr) if len(idx) >= 20]
    feat_ranks, ret_ranks, syms_by_date = [], [], []
    for idx in date_groups:
        fz = _z(stats.rankdata(feat_arr_p[idx]))
        rz = _z(stats.rankdata(ret_arr_p[idx]))
        if fz is None or rz is None:
            continue
        feat_ranks.append(fz)
        ret_ranks.append(rz)
        syms_by_date.append(symbol_codes[idx])

    rng = np.random.default_rng(seed)
    null_ics = []
    for _ in range(n_permutations):
        ic_per_date = []
        block_keys = None
        for i, f_ranks in enumerate(feat_ranks):
            # 只有跨越区块边界时才重新标记
            if i % LABEL_HORIZON == 0:
                block_keys = rng.permutation(n_symbols)
            # 整个区块使用同一键向量，因此资产到资产的映射在区块内保持一致
            order = np.argsort(block_keys[syms_by_date[i]], kind="stable")
            ic_per_date.append(float(f_ranks @ ret_ranks[i][order]) / len(f_ranks))
        if ic_per_date:
            null_ics.append(np.mean(ic_per_date))

    null_ics = np.array(null_ics)
    n_at_least = int(np.sum(np.abs(null_ics) >= abs(baseline_ic)))
    return null_ics, (n_at_least + 1) / (len(null_ics) + 1), 1.0 / (len(null_ics) + 1)


def compute_cross_sectional_ic(
    df: pl.DataFrame, feature_col: str, outcome_col: str, min_obs: int = 20
) -> tuple[float, float, list[float]]:
    """在每个时间戳计算横截面 IC（Spearman）。

    返回：(mean_ic, t_stat, ic_series)
    """
    groups = df.select("timestamp", feature_col, outcome_col).partition_by(
        "timestamp", as_dict=True
    )

    ic_values = []
    for _key, group in groups.items():
        if len(group) < min_obs:
            continue
        feature = group[feature_col].to_numpy()
        outcome = group[outcome_col].to_numpy()
        if np.std(feature) < 1e-10 or np.std(outcome) < 1e-10:
            continue
        ic, _ = stats.spearmanr(feature, outcome)
        if not np.isnan(ic):
            ic_values.append(ic)

    if not ic_values:
        return np.nan, np.nan, []

    ic_array = np.array(ic_values)
    mean_ic = np.mean(ic_array)
    std_ic = np.std(ic_array, ddof=1)
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_array))) if std_ic > 0 else np.nan

    return mean_ic, t_stat, ic_values


# %% [markdown] tags=[]
# <a id="feature--horizon-scan"></a>
#
# ## 特征 × 期限扫描
#
# 使用 HAC 调整推断，对 10 个特征和 3 个前瞻收益期限（5 日、21 日、63 日）
# 执行扫描。热力图显示出清晰形态：回看期较长的动量特征（126 日以上）
# 包含显著横截面信息，而短期特征在各期限上基本都是噪声。

# %% tags=[]
SCAN_FEATURES = [
    ("mom_21d", "21d Momentum"),
    ("mom_63d", "63d Momentum"),
    ("mom_126d", "126d Momentum"),
    ("mom_252d", "252d Momentum"),
    ("mom_12_1", "12-1 Momentum"),
    ("adj_mom_126d", "Risk-Adj. Mom."),
    ("rev_1d", "1d Reversal"),
    ("rev_5d", "5d Reversal"),
    ("dist_200ma", "Dist. 200d MA"),
    ("rvol_ratio", "Vol Ratio 20/60"),
]

SCAN_HORIZONS = [("fwd_5d", "5d"), ("fwd_21d", "21d"), ("fwd_63d", "63d")]

# %% tags=[]
# 扫描每个特征 × 期限组合的 IC 和 HAC t 统计量
scan_rows = []
for feat_col, feat_label in SCAN_FEATURES:
    for hz_col, hz_label in SCAN_HORIZONS:
        sub = analysis.drop_nulls(subset=[feat_col, hz_col])
        _, _, ic_series = compute_cross_sectional_ic(sub, feat_col, hz_col)
        if len(ic_series) < 50:
            # 即使扫描结果为空也保留此键，使下方校正在空结果上失败，
            # 而不是因缺少列而失败。
            scan_rows.append(
                {
                    "feature_col": feat_col,
                    "feature": feat_label,
                    "horizon": hz_label,
                    "ic": np.nan,
                    "t_hac": np.nan,
                    "p_hac": None,
                }
            )
            continue
        hac = compute_ic_hac_stats(ic_series, label_horizon=int(hz_label[:-1]))
        scan_rows.append(
            {
                "feature_col": feat_col,
                "feature": feat_label,
                "horizon": hz_label,
                "ic": round(hac["mean_ic"], 4),
                "t_hac": round(hac["t_stat"], 2),
                "p_hac": hac["p_value"],
            }
        )

scan_df = pl.DataFrame(scan_rows, schema_overrides={"p_hac": pl.Float64})

# %% [markdown] tags=[]
# <a id="correcting-the-scan-for-multiple-testing"></a>
#
# ### 对扫描结果进行多重检验校正
#
# 上方扫描并非一次检验，而是网格中的每个单元各进行一次检验。在常规显著性水平下，如此规模的网格仅凭噪声就会产生一到两个假阳性——下方会打印该数量——
# 因此逐格查看 `|t| > 2` 会导致错误；[`07_multiple_testing`](07_multiple_testing.ipynb) 正是为避免这一问题而设。我们使用 Benjamini-Hochberg 控制整个网格的错误发现率，
# 并根据校正后的决策而非原始阈值标记显著性。

# %% tags=[]
scan_valid = scan_df.drop_nulls("p_hac")
bh_reject, bh_qvalues = multipletests(scan_valid["p_hac"].to_numpy(), alpha=0.05, method="fdr_bh")[
    :2
]
scan_df = scan_df.join(
    scan_valid.select("feature", "horizon").with_columns(
        q_bh=pl.Series(bh_qvalues), sig_bh=pl.Series(bh_reject)
    ),
    on=["feature", "horizon"],
    how="left",
)

n_raw = int((scan_df["p_hac"] < 0.05).sum())
n_bh = int(scan_df["sig_bh"].fill_null(False).sum())
print(f"Tests in the scan: {len(scan_valid)}")
print(f"Significant at raw p < 0.05:        {n_raw}")
print(f"Significant after BH FDR control:   {n_bh}")
print(f"Expected false positives if all 30 were null: {0.05 * len(scan_valid):.1f}")

# %% tags=[]
# 热力图：按特征 × 期限展示 HAC t 统计量
feat_labels = [f[1] for f in SCAN_FEATURES]
hz_labels = [h[1] for h in SCAN_HORIZONS]

# 构建热力图矩阵
z_matrix = []
text_matrix = []
for feat_label in feat_labels:
    row_z = []
    row_text = []
    for hz_label in hz_labels:
        match = scan_df.filter((pl.col("feature") == feat_label) & (pl.col("horizon") == hz_label))
        t_val = match["t_hac"][0] if len(match) > 0 else np.nan
        ic_val = match["ic"][0] if len(match) > 0 else np.nan
        sig_bh = (
            bool(match["sig_bh"][0]) if len(match) > 0 and match["sig_bh"][0] is not None else False
        )
        row_z.append(t_val if not np.isnan(t_val) else 0)
        # 星号表示对全部 30 个单元进行 BH 校正后的决策，而不是 |t| > 2
        sig = "*" if sig_bh else ""
        row_text.append(f"IC={ic_val:.3f}<br>t={t_val:.1f}{sig}" if not np.isnan(t_val) else " - ")
    z_matrix.append(row_z)
    text_matrix.append(row_text)

# %% tags=[]
fig = go.Figure(
    data=go.Heatmap(
        z=z_matrix,
        x=hz_labels,
        y=feat_labels,
        text=text_matrix,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorscale="RdBu",
        zmid=0,
        zmin=-5,
        zmax=5,
        colorbar=dict(title="HAC t-stat"),
    )
)
fig.update_layout(
    title="Cross-sectional IC and HAC t-statistic by feature and horizon",
    xaxis_title="Forward Return Horizon",
    height=450,
    width=760,
    # 特征名称较长，若不留左侧边距，显示时会被裁切
    margin=dict(l=150),
    yaxis=dict(autorange="reversed"),
)
show_plotly_with_alt(
    fig,
    alt=(
        "A heatmap of ten candidate features against three forward-return horizons, each "
        "cell annotated with its mean IC and HAC t-statistic and shaded on a "
        "red-to-blue diverging scale centred on zero. Most of the grid is pale, meaning "
        "t-statistics near zero. The darkest blue cells sit in the shortest-horizon "
        "column, on the two longest momentum features, and a handful of mid-blue cells "
        "appear elsewhere. Three cells carry an asterisk marking survival of the "
        "false-discovery correction, and all three are in that shortest-horizon column: "
        "the two long-lookback momentum features and the one-day reversal. Two cells at "
        "the top of the grid are faintly red, marking small negative ICs."
    ),
)

# %% [markdown] tags=[]
# **扫描结果。** 应看带星号的单元，而不是只看 $|t| > 2$ 的单元。通过原始显著性检验的单元数是通过全网格校正单元数的两倍；而通过校正的数量
# 接近这么多零假设检验仅凭随机性就会产生的发现数——校正后的表格上方会打印这两个计数。
#
# 1. **所有通过校正的单元都位于最短期限**：包括两个长回看期动量特征和 1 日反转。下方标签平移检查会排除第三个，只剩两个可进入后续分析。
# 2. **21 日期限的单元未通过校正**，尽管整个网格中最大的两个 IC 都出现在该期限。对这样规模的网格而言，t 值仅在 2 左右还不够。
#    这是诚实的解读，也*弱于*本章后续示例所需的证据；下方深入分析仍会继续考察 21 日期限的 12-1 动量，但要说明其证据是效应较大、显著性处于临界边缘，而非明确显著。
# 3. **期限最长时信号会减弱。** 与 200 日移动平均线的距离具有剩余特征中最大的 t 值，动量特征则低于它——这与动量效应是月度而非季度效应相符。
# 4. **短回看期和非动量特征始终是噪声。** 短期动量、风险调整动量、5 日反转和波动率比率在任何期限下的 t 值都未达到 2。
#
# 注意校正改变了什么：若只看网格中 $|t| > 2$ 的单元，就会确认两倍数量的发现，其中包括两个出现在本章其余部分所用期限上的结果。
# 此处的校正不是形式上的步骤——它剔除了其中一半。
#
# 留下的模式与跨资产动量的成熟研究结论一致：这一效应需要较长回看期（6–12 个月），并出现在月度及更长期限。

# %% [markdown] tags=[]
# <a id="a-significant-cell-that-does-not-hold-up-under-a-shift-of-its-label"></a>
#
# ### 标签平移后无法成立的显著单元
#
# 在信任扫描结果前，有一个单元值得再检查：5 日期限下的 1 日反转。用对数价格写出两个量，令 $p_t = \log P_t$：
#
# $$\text{rev1d}_t = p_{t-1} - p_t \qquad \text{fwd5d}_t = p_{t+5} - p_t$$
#
# 两者都包含 $-p_t$。第 $t$ 日收盘价中的任何噪声——例如买卖价差过宽、报价陈旧或异常跳点——都会以*相同*符号进入特征和标签，
# 因而即使不存在反转效应，也会在二者之间引入正协方差。特征与标签共享了同一个端点。
#
# 这不是假设情形。检查方法是将标签向后平移一天，使其覆盖 $p_{t+6} - p_{t+1}$：持有期仍为 5 天，且不再共享端点。
#
# **这项检查能说明什么、不能说明什么。** 它是对收益窗口进行*平移*，而不是单独移除共享价格。从 $p_{t+5} - p_t$ 改为
# $p_{t+6} - p_{t+1}$ 时，会删除 $t \to t+1$ 这一个交易时段，**并加入 $t+5 \to t+6$ 这一个交易时段**，此外还会移除共享的 $p_t$。
# 至少有四种原因可能造成接下来看到的下降：
#
# 1. 共享端点噪声抬高了原始统计量；
# 2. 真实效应集中在现在被排除的 $t \to t+1$ 时段；
# 3. 新加入的 $t+5 \to t+6$ 时段产生的收益抵消了其余部分；
# 4. 抽样波动；原始 $t$ 值本来就不大。
#
# **这项检验无法区分上述任何一种原因。** 一次比较同时改变了多个因素，不能据此归因；唯一诚实的解读是，统计量随窗口变化而变化。
#
# 这一下降也没有说明信号是否可交易。根据第 $t$ 日收盘价计算的信号，会在 $t+1$ 日*开盘*执行，这是本仓库采用的标签约定；因此这两个收盘到收盘标签都不是策略实际能获得的收益。
# 要区分上述四种原因，需要本 notebook 未执行的测量：使用第 $t$ 日的独立价格（报价中点而非最后成交价）隔离端点噪声、逐个交易时段归因，以及为可交易收益构造开盘到开盘标签。
# 这些都属于第 16 章的执行假设。
#
# 这项检查已经足以支持当前决策：**将 5 日标签向后平移一个交易时段后，该单元不再显著。** 无论上述四种解释中哪一种成立，依赖具体选取哪五个交易时段的结果都不适合作为依据。
# 在重新测量前不应相信这一结果——但这并不证明反转效应不存在。

# %% tags=[]
shared_endpoint = analysis.with_columns(
    # 同为 5 日跨度，但从 t+1 起算：与 rev_1d 不共享价格
    (pl.col("close").shift(-6).over("symbol") / pl.col("close").shift(-1).over("symbol"))
    .log()
    .alias("fwd_5d_from_t1"),
)

endpoint_rows = []
for label_col, label_desc in [
    ("fwd_5d", "p(t+5) - p(t)   [shares p(t) with the feature]"),
    ("fwd_5d_from_t1", "p(t+6) - p(t+1) [no shared endpoint]"),
]:
    sub = shared_endpoint.drop_nulls(subset=["rev_1d", label_col])
    _, _, ic_series_ep = compute_cross_sectional_ic(sub, "rev_1d", label_col)
    hac_ep = compute_ic_hac_stats(ic_series_ep, label_horizon=5)
    endpoint_rows.append(
        {
            "label": label_desc,
            "mean_ic": f"{hac_ep['mean_ic']:+.4f}",
            "t_hac": f"{hac_ep['t_stat']:+.2f}",
            "p_hac": f"{hac_ep['p_value']:.4f}",
            "n_dates": len(ic_series_ep),
        }
    )

display(pl.DataFrame(endpoint_rows))

# %% [markdown] tags=[]
# 去除共享端点后，同一面板、相同 5 日持有期（向后平移一个交易日）的 1 日反转 t 统计量约减半；上表显示，它从明确显著变为不显著。
#
# 因此，扫描中的短期限反转单元未能通过自身的稳健性检查；下方深入分析会把 1 日反转视为接近零的基准，而非需要解释的信号。需要明确，这*并不*意味着 1 日反转在此面板中不存在，也不是可交易性结论。二者都需要上方提到的测量。
# **一般规律：结束于 $t$ 的特征与始于 $t$ 的标签共享一个价格，该价格中的共同噪声会在二者间引入协方差，无论是否存在真实效应。这是构造本身的性质，无需查看数据即可证明——也正因如此，不能反过来从数据判断构造本身。若某单元未通过此检查，并不能证明其机制真的起作用；它说明该单元必须重新测量后才能采信。**

# %% [markdown] tags=[]
# <a id="feature-selection-for-diagnostic-deep-dive"></a>
#
# ### 选择特征进行机制深入分析
#
# 选择两个特征进行机制合理性检查，以展示不同筛选结果：
#
# - **12-1 Momentum**：扫描中 21 日期限下 IC 最大的特征。它遵循 Jegadeesh-Titman 惯例，跳过最近一个月，以便将动量与短期反转区分开。要检查的是：它能否通过机制检验，还是信号由混杂因素驱动？
# - **1-day Reversal**：在相同期限下，其 IC 与零无法区分，而且在不同 VIX 状态间符号会翻转。它唯一显著的单元位于 5 日期限，正是上方标签平移检查所剖析的单元。
#   我们预计机制检查会将其判为 STOP；有用之处在于看*哪一项*检查捕捉到问题，因为时点安慰剂和共同驱动因素对照都不是为检查特征与标签的构造方式而设计的。

# %% tags=[]
# 选出特征用于深入诊断
FEATURES = {
    "mom_12_1": "12-1 Momentum",
    "rev_1d": "1-day Reversal",
}

# %% [markdown] tags=[]
# <a id="mechanism-hypotheses"></a>
#
# ## 机制假设
#
# 运行诊断前，先陈述各特征的假设因果机制，为后续结果解读提供结构。
#
# <a id="feature-a-12-1-momentum"></a>
#
# ### 特征 A：12-1 Momentum
#
# 12-1 动量信号（从 $t-252$ 到 $t-21$ 的收益）被归因于行为上的反应不足：投资者吸收信息较慢，因此过去的赢家会继续上涨。另一种解释是，动量代理了
# 风险偏好/风险规避状态，而非编码及时的横截面信息。
#
# ```
#        波动率状态（VIX）
#             /        \
#            v          v
#     12-1 Momentum -->?  前瞻收益
# ```
#
# <a id="feature-b-1-day-reversal"></a>
#
# ### 特征 B：1-day Reversal
#
# 取反的 1 日收益。假设机制是由市场微观结构驱动的均值回归：暂时的价格偏离会在几天内反转。到 21 日期限时，这一机制应当失效——效应衰减得太快。
#
# ```
#       微观结构摩擦
#             |
#             v
#       1 日收益  -->?  21 日前瞻收益
# ```

# %% [markdown] tags=[]
# <a id="why-run-these-checks"></a>
#
# ### 为什么要做这些检查？
#
# 这些检查只需几分钟，而完整模型流水线需要跨越多个章节。
# 其主要价值是**尽早识别无效特征**，例如反转特征正确得到 STOP；
# 同时生成**与决策直接相关的诊断**，例如动量在不同市场状态下的集中性
# 会影响第 12 章之后的建模选择。
#
# **REVISE 是预期结果，并不代表失败。** 在有效市场中，横截面 IC 本就较小——上方扫描所得的量级很常见——而 HAC 调整后的显著性检验较为保守。
# 很少有单个特征能干净地通过全部三项双变量检查。诊断信息——特征*在哪里*、*何时*有效——比筛查标签更重要。

# %% [markdown] tags=[]
# <a id="baseline-ic-hac-adjusted"></a>
#
# ## 基准 IC（HAC 调整后）
#
# 这里与原始 p 值一并报告这两个单元在全网格 BH 校正下的决策。若不同时报告校正结果、只报告原始 p 值，本节就会把扫描自身校正已判为不显著的单元称作“显著”。
#
# 查找时按特征列连接，而非按显示标签连接：扫描表和深入分析表对同一特征使用了不同的显示名称，因此按标签连接会在其中一个特征上静默地返回空结果——
# 这正是此表要防止的隐性遗漏。
#
# 报告两个特征在 21 日期限下经 HAC 调整的 IC，
# 作为后续诊断检查所检验的基准。

# %% tags=[]
baseline = {}
for feat_col, feat_label in FEATURES.items():
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    ic, t, series = compute_cross_sectional_ic(sub, feat_col, "forward_return")
    hac = (
        compute_ic_hac_stats(series, label_horizon=LABEL_HORIZON)
        if series
        else {"t_stat": np.nan, "p_value": np.nan}
    )
    baseline[feat_col] = {"ic": ic, "t": t, "series": series, "hac": hac}


def _bh_for(feat_col: str) -> tuple[str, str]:
    # 按特征列而非显示标签连接；详见上方说明。
    row = scan_df.filter(
        (pl.col("feature_col") == feat_col) & (pl.col("horizon") == f"{LABEL_HORIZON}d")
    )
    if len(row) == 0:
        raise KeyError(f"{feat_col} at {LABEL_HORIZON}d is not in the scan grid")
    if row["q_bh"][0] is None:
        return "n/a", "n/a"
    return f"{row['q_bh'][0]:.4f}", "yes" if row["sig_bh"][0] else "no"


_bh = {f: _bh_for(f) for f in FEATURES}

print(
    pl.DataFrame(
        {
            "feature": list(FEATURES.values()),
            "mean_ic": [f"{baseline[f]['ic']:.4f}" for f in FEATURES],
            "t_naive": [f"{baseline[f]['t']:.2f}" for f in FEATURES],
            "t_hac": [f"{baseline[f]['hac']['t_stat']:.2f}" for f in FEATURES],
            "p_hac_raw": [f"{baseline[f]['hac']['p_value']:.4f}" for f in FEATURES],
            "q_bh_grid": [_bh[f][0] for f in FEATURES],
            "survives_bh": [_bh[f][1] for f in FEATURES],
        }
    )
)

# %% [markdown] tags=[]
# 12-1 动量在网格中的 IC 最大，且在这两个特征中的原始 p 值较小，但它**未通过全网格 BH 校正**——记录该决策的列明确显示了这一点，扫描对同一单元的结论也相同。
# 原始 $p$ 是选择后得到的数值：这个特征和期限是根据扫描结果选出来的，因此必须为产生该选择的全部比较付出代价，BH 校正就是这笔代价。无论采用哪种解读，反转 IC 都与零无法区分。
#
# 动量的朴素 t 统计量高于 HAC 调整后的统计量，因为前者忽略了 IC 序列的自相关。这两种校正相互独立，而且都需要应用：HAC 扩大单项检验的区间，BH 则根据其余检验设定该检验必须通过的阈值。
#
# 无论如何，深入分析仍会继续考察 12-1 动量，因为本章需要一个完整示例，而且这是扫描得到的最强候选。它展示的是**效应较大、但显著性处于临界边缘**的情形；
# 这在横截面股票研究中很常见，也比使用一个毫无歧义的结果更适合演示诊断方法。

# %% [markdown] tags=[]
# <a id="reusable-diagnostic-functions"></a>
#
# ## 可复用的诊断函数
#
# 将各项证伪检验提取为可复用函数，以便系统地对两个特征应用相同检查。


# %% tags=[]
def run_timing_placebo(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    lags: list[int] | None = None,
) -> tuple[pl.DataFrame, str, str]:
    """按递增滞后期将特征向后平移，并重新计算 IC。

    在每个滞后期上使用 HAC 调整推断。报告 IC 半衰期作为诊断，
    而不使用固定衰减阈值。

    返回：(lag_results_df, result_label, interpretation_msg)
    """
    if lags is None:
        lags = [0, 5, 21, 42, 63, 126, 252]

    lag_rows = []
    for lag in lags:
        col_name = f"{feature_col}_lag{lag}"
        lagged = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias(col_name)
        ).drop_nulls(subset=[col_name])
        ic, _, ic_series = compute_cross_sectional_ic(lagged, col_name, outcome_col)
        hac = (
            compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)
            if ic_series
            else {"t_stat": np.nan}
        )
        lag_rows.append({"lag": lag, "ic": ic, "t_hac": hac["t_stat"]})

    lag_df = pl.DataFrame(lag_rows)

# IC 半衰期：|IC| 首次降至滞后期 0 时 |IC| 的 50% 所对应的最小滞后期
    ic_0 = lag_df.filter(pl.col("lag") == 0)["ic"][0]
    half_target = abs(ic_0) * 0.5
    half_life = None
    ics = lag_df["ic"].to_list()
    lag_vals = lag_df["lag"].to_list()
    for i in range(1, len(lag_vals)):
        if abs(ics[i]) <= half_target and abs(ics[i - 1]) > half_target:
            frac = (abs(ics[i - 1]) - half_target) / (abs(ics[i - 1]) - abs(ics[i]))
            half_life = lag_vals[i - 1] + frac * (lag_vals[i] - lag_vals[i - 1])
            break

    # 评估 lag 0 的 IC 是否同时具有 HAC 显著性和有意义的衰减
    t_0 = lag_df.filter(pl.col("lag") == 0)["t_hac"][0]
    sig_0 = abs(t_0) > 2.0 if not np.isnan(t_0) else False

# 检查 IC 是否在远端滞后期（>= 42d，远超任何回看期）上升。
# 只有上升幅度足够大时才标记；相邻滞后期的噪声不计入。
    distant = [(lag_vals[i], abs(ics[i])) for i in range(1, len(ics)) if lag_vals[i] >= 42]
    ic_increases = any(abs_ic > abs(ic_0) * 1.5 for _, abs_ic in distant)

    if sig_0 and half_life is not None:
        result = "PASS"
        msg = f"IC half-life ≈ {half_life:.0f}d (HAC t₀={t_0:.1f})"
    elif not sig_0 and abs(ic_0) < 0.005:
        result = "STOP"
        msg = f"No timely signal (IC₀={ic_0:.4f}, HAC t₀={t_0:.1f})"
    elif ic_increases:
        result = "STOP"
        msg = f"IC increases at distant lags (HAC t₀={t_0:.1f})"
    elif half_life is not None:
        result = "CAUTION"
        msg = (
            f"IC decays (half-life ≈ {half_life:.0f}d) but marginal significance (HAC t₀={t_0:.1f})"
        )
    else:
        ic_range = [abs(ic) for ic in ics]
        result = "CAUTION"
        msg = (
            f"IC persists without clear decay; |IC| range "
            f"[{min(ic_range):.4f}, {max(ic_range):.4f}] (HAC t₀={t_0:.1f})"
        )

    return lag_df, result, msg


# %% [markdown] tags=[]
# <a id="shared-driver-check"></a>
#
# ### 共同驱动因素检查
#
# 下方检查使用季度滚动窗口的秩相关来构造 IC 序列。相邻窗口的数据仅有一天不同，因此有效样本量远小于窗口数。对该序列进行 HAC 调整只能处理部分影响，
# 接近显著性边界的 t 统计量仍应谨慎解读。该检查用于判断共同外生因子（国债收益）或置换对照能否解释观察到的特征—结果相关性。


# %% tags=[]
def run_shared_driver_check(
    df: pl.DataFrame,
    feature_col: str,
    baseline_ic: float,
    n_permutations: int = 200,
    seed: int = 42,
) -> tuple[dict, str]:
    """执行共同驱动因素（Treasury）检查与置换对照。

    Treasury 检查采用带 HAC 推断的横截面均值方法：
    在每个日期计算特征横截面均值，再将日度特征均值序列与 Treasury 前瞻收益计算相关系数。
    这样可以避免逐资产时间序列回归，并生成适合 HAC 调整的单一 IC 序列。

    返回：(metrics_dict, result_label)
    """
    # 共同驱动因素检查：特征横截面均值与 Treasury 前瞻收益
    daily_mean_feat = (
        df.group_by("timestamp")
        .agg(pl.col(feature_col).mean().alias("mean_feature"))
        .sort("timestamp")
    )
    tsy_series = (
        df.select("timestamp", "treasury_fwd_return").unique(subset=["timestamp"]).sort("timestamp")
    )
    shared = daily_mean_feat.join(tsy_series, on="timestamp", how="inner").drop_nulls()

    # 使用滚动秩相关构造 IC 序列以进行 HAC 推断；重叠问题见上方说明。
    feat_arr = shared["mean_feature"].to_numpy()
    tsy_arr = shared["treasury_fwd_return"].to_numpy()
    WINDOW = 63
    tsy_ic_series = []
    for i in range(WINDOW, len(feat_arr)):
        f_w = feat_arr[i - WINDOW : i]
        t_w = tsy_arr[i - WINDOW : i]
        if np.std(f_w) > 1e-10 and np.std(t_w) > 1e-10:
            rho, _ = stats.spearmanr(f_w, t_w)
            if not np.isnan(rho):
                tsy_ic_series.append(rho)

    if tsy_ic_series:
        hac_tsy = compute_ic_hac_stats(tsy_ic_series, label_horizon=LABEL_HORIZON)
        ic_tsy = hac_tsy["mean_ic"]
        t_tsy = hac_tsy["t_stat"]
    else:
        ic_tsy, t_tsy = np.nan, np.nan
    tsy_pass = abs(t_tsy) < 2.0 if not np.isnan(t_tsy) else True

    # 置换对照：按标签期限进行分块置换。
    null_ics, perm_p, perm_resolution = block_permutation_null(
        df, feature_col, baseline_ic, seed=seed, n_permutations=n_permutations
    )
    perm_signal = perm_p < 0.05

    metrics = {
        "ic_treasury": ic_tsy,
        "t_treasury": t_tsy,
        "tsy_pass": tsy_pass,
        "perm_p": perm_p,
        "perm_resolution": perm_resolution,
        "perm_signal": perm_signal,
        "null_std": float(np.std(null_ics)),
        "n_rolling_windows": len(tsy_ic_series),
        "n_permutations": len(null_ics),
    }

    # 只有 Treasury 这一项决定本项检查结果；置换对照只并列报告，不参与判定。详见上方说明。
    #
    # 因此，此处 PASS 表示“无法由 Treasury 驱动因素解释”；对没有信号的特征而言，这一结论虽为真，却没有信息量。应结合旁边的置换 p 值解读，单独看任何一个数值都没有意义。
    result = "PASS" if tsy_pass else "STOP"

    return metrics, result


# %% [markdown] tags=[]
# 共同驱动因素检查的结果针对共同驱动因素本身，只有 Treasury 这一项与之相关。置换对照回答的是另一个问题——*是否存在任何信号？*——因此与检查结果并列报告，但不参与该检查的结论。
# 此函数早期版本也写明了这一点，却仍以置换结果作为门槛，结果把实际问题在于没有信号的特征误标为存在共同驱动混杂。

# %% [markdown] tags=[]
# <a id="regime-heterogeneity"></a>
#
# ### 市场状态异质性
# 按 VIX 状态分组，检验信号有效性是否随市场状态变化。


# %% tags=[]
def run_regime_heterogeneity(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    vix_low: float = 15,
    vix_high: float = 22,
) -> tuple[list[dict], str, str]:
    """按 VIX 市场状态分组并评估 IC 异质性。

    这是异质性诊断，不是混杂检验。它检查特征-结果关联是否随市场状态变化，
    但不能区分混杂与真实效应修饰。

    在各分区使用 HAC 调整推断。决策逻辑如下：
    - PASS：IC 符号不变，幅度变化小于 2 倍
    - CAUTION：符号稳定但幅度变化超过 2 倍；或符号翻转，
      但反向分区不显著（HAC |t| < 2）
    - STOP：符号翻转且反向分区显著，同时无条件 IC ≈ 0

    返回：(regime_results, result_label, interpretation_msg)
    """
    partitions = [
        ("Low VIX", df.filter(pl.col("vixcls") < vix_low)),
        ("Mid VIX", df.filter((pl.col("vixcls") >= vix_low) & (pl.col("vixcls") <= vix_high))),
        ("High VIX", df.filter(pl.col("vixcls") > vix_high)),
    ]

    # 使用 HAC 计算无条件 IC
    ic_unc, _, ic_series_unc = compute_cross_sectional_ic(df, feature_col, outcome_col)
    hac_unc = (
        compute_ic_hac_stats(ic_series_unc, label_horizon=LABEL_HORIZON)
        if ic_series_unc
        else {"t_stat": np.nan}
    )
    unc_sign = np.sign(ic_unc) if ic_unc != 0 else 0
    unc_sig = abs(hac_unc["t_stat"]) > 2.0 if not np.isnan(hac_unc["t_stat"]) else False

    regime_results = []
    for name, partition_df in partitions:
        ic, _, ic_series = compute_cross_sectional_ic(partition_df, feature_col, outcome_col)
        hac = (
            compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)
            if ic_series
            else {"t_stat": np.nan}
        )
        regime_results.append(
            {"regime": name, "ic": ic, "t_hac": hac["t_stat"], "n": len(partition_df)}
        )

    # 结合 HAC 显著性评估符号稳定性
    valid = [r for r in regime_results if not np.isnan(r["ic"])]
    has_significant_opposite = False
    has_nonsig_opposite = False

    for r in valid:
        if r["ic"] != 0 and np.sign(r["ic"]) != unc_sign:
            if not np.isnan(r["t_hac"]) and abs(r["t_hac"]) > 2.0:
                has_significant_opposite = True
            else:
                has_nonsig_opposite = True

    signs = [np.sign(r["ic"]) for r in valid if r["ic"] != 0]
    all_same_sign = len(set(signs)) <= 1 if signs else False

    if all_same_sign:
        ic_vals = [abs(r["ic"]) for r in valid if r["ic"] != 0]
        magnitude_ratio = (
            max(ic_vals) / min(ic_vals) if ic_vals and min(ic_vals) > 1e-6 else float("inf")
        )
        if magnitude_ratio < 2.0:
            result = "PASS"
            msg = "IC maintains sign and magnitude across VIX regimes"
        else:
            result = "CAUTION"
            msg = f"IC sign stable but magnitude varies {magnitude_ratio:.1f}x"
    elif has_significant_opposite and not unc_sig:
        result = "STOP"
        msg = "IC flips sign (HAC sig.) and unconditional IC ≈ 0 - aggregation artifact"
    elif has_significant_opposite and unc_sig:
        result = "CAUTION"
        msg = "IC flips sign (HAC sig.) but unconditional IC is itself significant"
    else:
        result = "CAUTION"
        msg = "IC changes sign in one regime but not significantly (HAC)"

    return regime_results, result, msg


# %% [markdown] tags=[]
# <a id="run-all-checks-on-both-features"></a>
#
# ## 对两个特征运行全部检查
#
# 分别对 12-1 动量和 1 日反转应用各项合理性检查，并汇总结果形成对比评分卡。所有 t 统计量均使用 Newey-West（HAC）标准误，
# 以计入重叠 IC 序列中的序列依赖。

# %% [markdown] tags=[]
# <a id="timing-placebo"></a>
#
# ### 时点安慰剂检查
#
# 对回看期为 $L$ 的滚动窗口特征，平移 $\Delta$ 后的版本与原特征大约共享 $(L - \Delta)/L$ 的输入，因此 IC 持续性存在机械下限。
# 所以应把 IC-滞后期曲线作为**诊断**，观察信息随时间变旧时 IC 如何变化，而不应用固定衰减阈值；应更重视超出回看窗口的滞后期。
#
# 对回看期约为 231 个交易日的 12-1 动量，将滞后期网格延伸至 252 日，使最远滞后期完全超出回看窗口。

# %% tags=[]
timing = {}

    # 12-1 Momentum：针对约 231 日的长回看期使用扩展滞后期网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["mom_12_1", "forward_return"]),
    "mom_12_1",
    lags=[0, 5, 21, 42, 63, 126, 252],
)
timing["mom_12_1"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['mom_12_1']}: {result} - {msg}")

    # 1-day Reversal：针对 1 日的短回看期使用细粒度滞后期网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["rev_1d", "forward_return"]),
    "rev_1d",
    lags=[0, 1, 2, 5, 10, 21],
)
timing["rev_1d"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['rev_1d']}: {result} - {msg}")

# %% tags=[]
# 并列展示时点安慰剂结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    lag_df = timing[feat_col]["lag_df"]
    fig.add_trace(
        go.Bar(
            x=[f"+{lag}d" for lag in lag_df["lag"].to_list()],
            y=lag_df["ic"].to_list(),
            marker_color=COLORS["blue"],
            showlegend=False,
        ),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

fig.update_layout(
    height=350,
    title="Mean IC against how stale the feature is, for two features",
)
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.update_xaxes(title_text="Feature Lag", row=1, col=1)
fig.update_xaxes(title_text="Feature Lag", row=1, col=2)
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels sharing a vertical IC axis, showing what happens to each "
        "feature's mean IC as the feature is deliberately made stale. The left panel, "
        "12-1 momentum, has tall bars at every lag from zero out to 252 days: the tallest "
        "is at lag zero, and the rest sit between about two thirds and nine tenths of it "
        "with no clear downward trend. The right panel, one-day reversal, has bars so "
        "short they are barely distinguishable from the dashed zero line at every lag, "
        "including lag zero."
    ),
)

# %% [markdown] tags=[]
# 12-1 动量 IC 在滞后期 0 最强，并如图所示，直到测试的最远滞后期才缓慢衰减。这种持续性部分来自机械重叠：回看期约为一年，移位后的特征与原特征仍共享大部分输入数据。
# 关键诊断是 IC 在滞后期 0 达到峰值——最新版本的特征最有信息；即使完全陈旧的版本（滞后期 252d，已超出回看期）仍保留一些剩余预测能力。反转 IC 在所有滞后期都接近零，没有及时信息可供衰减。

# %% [markdown] tags=[]
# <a id="shared-driver-check-results"></a>
#
# ### 共同驱动因素检查结果
#
# 检验各特征的横截面均值是否能预测 Treasury（IEF）的 21 日前瞻收益。
# 对 12-1 动量而言，因风险偏好/风险规避动态而与 Treasury 同步是合理可能性；
# 因此，非零 Treasury IC 只会提示共同驱动因素风险，而不能严格证伪该机制。

# %% tags=[]
n_perms = N_PERMUTATIONS

nc = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return", "treasury_fwd_return"])
    metrics, result = run_shared_driver_check(
        sub, feat_col, baseline[feat_col]["ic"], n_permutations=n_perms
    )
    nc[feat_col] = {"metrics": metrics, "result": result}
    m = metrics
    print(
        f"{FEATURES[feat_col]}: {result}\n"
        f"  Treasury IC={m['ic_treasury']:.4f} (HAC t={m['t_treasury']:.2f})\n"
        f"  Block-permutation p={m['perm_p']:.4f} "
        f"(B={m['n_permutations']}, finest resolvable p={m['perm_resolution']:.4f}, "
        f"null sd={m['null_std']:.4f})"
    )

# %% [markdown] tags=[]
# 该行只应解读 **Treasury** 列。两个特征的横截面均值都无法预测 Treasury 前瞻收益，因此都没有显示本检查旨在识别的共同驱动因素混杂。
#
# 置换列会并列报告，但不参与这一结论，因为它回答的是另一个问题——*这里是否存在任何信号？*——而时点检查已经报告了这一点。
# 若以该结果作为共同驱动因素检查的门槛，就会把实际问题在于没有信号的特征误标为存在混杂。
#
# 置换列有两点值得查看。第一，p 值按 $(r+1)/(B+1)$ 计算，并与 $B$ 次置换所能分辨的最小值一并打印；置换 p 值不可能恰好为零，因为观测到的分配本身就是原假设下的一种排列。
# 第二，原假设采用与标签期限相同长度的**分块置换**，因此其离散程度反映了这组数据实际的持续性。若在每个日期内独立打乱，原假设分布会窄得多，并几乎拒绝任何结果；
# `05_signal_evaluation` 已在自己的面板上量化了这一差距。

# %% [markdown] tags=[]
# <a id="regime-heterogeneity-vix-regimes"></a>
#
# ### 市场状态异质性（VIX 状态）
#
# 只有当反向符号分区满足 HAC $|t| > 2$，**并且**无条件 IC 本身不显著时，
# 符号翻转才标记为 STOP。在检验力较低的子样本中，符号相反的小 IC
# 可能只是噪声，而不是真实异质性。这里预先规定这一判定标准。

# %% [markdown] tags=[]
# 下方的市场状态切分点采用三分位数。改用中位数切分或四分位数，解读在定性上仍然相同，因为该诊断关注的是符号是否稳定，而不是精确的切分边界。

# %% tags=[]
VIX_LOW_THRESHOLD = 15
VIX_HIGH_THRESHOLD = 22

cond = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    regime_results, result, msg = run_regime_heterogeneity(
        sub, feat_col, vix_low=VIX_LOW_THRESHOLD, vix_high=VIX_HIGH_THRESHOLD
    )
    cond[feat_col] = {"regimes": regime_results, "result": result, "msg": msg}
    print(f"\n{FEATURES[feat_col]}: {result} - {msg}")
    for r in regime_results:
        print(f"  {r['regime']:10s}: IC={r['ic']:+.4f} (HAC t={r['t_hac']:+.2f}, n={r['n']:,})")

# %% tags=[]
# 并列展示条件化结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    regimes = cond[feat_col]["regimes"]
    ic_unc = baseline[feat_col]["ic"]
    x_labels = [r["regime"] for r in regimes] + ["Unconditional"]
    y_values = [r["ic"] for r in regimes] + [ic_unc]
    colors = [COLORS["blue"]] * len(regimes) + [COLORS["amber"]]

    fig.add_trace(
        go.Bar(x=x_labels, y=y_values, marker_color=colors, showlegend=False),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

fig.update_layout(
    height=350,
    title="Mean IC by volatility regime, for two features",
)
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels sharing a vertical IC axis, each showing a feature's mean IC in "
        "the low, middle and high volatility terciles, with the unconditional IC beside "
        "them in amber. For 12-1 momentum the bars fall steeply from low to high "
        "volatility, the low-volatility bar standing about five times the "
        "high-volatility one, and the unconditional bar sits between the low and middle "
        "values. For one-day reversal the pattern runs the other way and crosses zero: "
        "the low-volatility bar hangs below the axis, the middle one is slightly "
        "positive, the high-volatility one is the tallest of the three, and the "
        "unconditional bar is almost invisible."
    ),
)

# %% [markdown] tags=[]
# 两个面板以相反方向未通过同一检查。动量的无条件 IC 是对表现差异很大的市场状态取平均，因此一个数值会低估其在平静市场中的强度、高估其在动荡市场中的强度。
# 反转的无条件 IC 接近零，并非因为特征不起作用，而是其符号在不同市场状态间翻转、相互抵消。两种情况下，整体 IC 都是混合不同状态造成的假象；
# 在合并样本上训练的模型被要求用一个系数拟合两种不同关系。

# %% [markdown] tags=[]
# <a id="publication-figure-artifact"></a>
#
# ### 出版图表中间产物
#
# 书中的评分卡图读取紧凑中间产物，因此修改格式时无需重新执行
# ETF/VIX 数据准备或置换检验。

# %% tags=[]
FIGURE_7_10_LAGS = [0, 1, 5, 21, 63, 126, 252]
FIGURE_7_10_FEATURES = {"mom_12_1": "12-1 Momentum", "rev_1d": "1-day Reversal"}


def _figure_7_10_timing(df: pl.DataFrame, feature_col: str) -> np.ndarray:
# shift().over("symbol") 的结果依赖行顺序；先在每个 symbol 内按时间排序，
# 确保滞后值与正确的较早记录对齐。
    df = df.sort(["symbol", "timestamp"])
    lag_ics = []
    for lag in FIGURE_7_10_LAGS:
        shifted = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias("_shifted")
        ).drop_nulls(subset=["_shifted", "forward_return"])
        lag_ics.append(compute_cross_sectional_ic(shifted, "_shifted", "forward_return")[0])
    return np.array(lag_ics)


def _figure_7_10_regime(df: pl.DataFrame, feature_col: str) -> np.ndarray:
    regimes = [
        df.filter(pl.col("vixcls") < VIX_LOW_THRESHOLD),
        df.filter(
            (pl.col("vixcls") >= VIX_LOW_THRESHOLD) & (pl.col("vixcls") <= VIX_HIGH_THRESHOLD)
        ),
        df.filter(pl.col("vixcls") > VIX_HIGH_THRESHOLD),
    ]
    return np.array(
        [compute_cross_sectional_ic(regime, feature_col, "forward_return")[0] for regime in regimes]
    )


def _figure_7_10_permutation(
    df: pl.DataFrame, feature_col: str, baseline_ic: float
) -> tuple[np.ndarray, float, float]:
# 使用与上方共同驱动因素检查相同的原假设分布，原因见上方说明。
    return block_permutation_null(
        df, feature_col, baseline_ic, seed=SEED, n_permutations=N_PERMUTATIONS
    )


def write_figure_7_10_artifact() -> Path:
    artifact_data: dict[str, np.ndarray | float] = {"common_lags": np.array(FIGURE_7_10_LAGS)}
    for feature_col in FIGURE_7_10_FEATURES:
        sub = analysis.drop_nulls(subset=[feature_col, "forward_return", "vixcls"])
        baseline_ic = compute_cross_sectional_ic(sub, feature_col, "forward_return")[0]
        perm_ics, perm_p, perm_resolution = _figure_7_10_permutation(sub, feature_col, baseline_ic)
        artifact_data[f"baseline__{feature_col}"] = baseline_ic
        artifact_data[f"timing__{feature_col}"] = _figure_7_10_timing(sub, feature_col)
        artifact_data[f"regime__{feature_col}"] = _figure_7_10_regime(sub, feature_col)
        artifact_data[f"perm__{feature_col}"] = perm_ics
        artifact_data[f"perm_p__{feature_col}"] = perm_p
# p 值下限随置换次数变化：若图注只报告 p 值而不同时给出下限，就无法区分实际测量值与 B 次置换所能表示的最小值。
        artifact_data[f"perm_resolution__{feature_col}"] = perm_resolution
        print(
            f"  {feature_col}: permutation p={perm_p:.4f} "
            f"(B={N_PERMUTATIONS}, finest resolvable p={perm_resolution:.4f})"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT_DIR / "figure_7_10_inputs.npz"
    np.savez(artifact, **artifact_data)
    return artifact


figure_7_10_artifact = write_figure_7_10_artifact()
print(f"Wrote publication figure artifact: {figure_7_10_artifact}")

# %% [markdown] tags=[]
# 12-1 动量在三个 VIX 状态下的 IC 都为正，但平静状态与最动荡状态之间的幅度相差数倍，且只有平静状态的估计值显著；上方列出了具体数值。
# 这与文献所述的“动量崩盘”现象一致：动量策略在高波动环境中表现不佳（Daniel 和 Moskowitz，2016）。其符号在各状态间保持稳定，因此应因幅度变化标记为 CAUTION，而非 STOP。
#
# 反转则表现出显著的符号翻转：低 VIX 状态下 IC 为负，高 VIX 状态下为正，两个方向的 t 统计量都超过 2；两部分相互抵消，使无条件 IC 接近零。
# 这是典型的汇总假象——该特征在不同波动状态下编码了相反的信息——因此应标记为 STOP。
#
# **注意**：该检查不能区分混杂与真实效应修饰。
# IC 随市场状态变化的特征可能受到混杂，也可能存在状态相关机制。
# 第 15 章将使用多变量敏感性分析区分两种情况。

# %% [markdown] tags=[]
# <a id="collider-bias-a-synthetic-demonstration"></a>
#
# ## 碰撞偏差：合成示例
#
# 我们将该模拟放在三项主要检查之后，因为它的用途不同：它用于说明第 2 节中的 DAG 概念，而不是诊断某个具体特征。希望先复习 DAG 术语再运行检查的读者，
# 可以先阅读本节。
#
# 正文将**碰撞偏差**定义为：对特征和标签的共同*结果*进行条件化，
# 会在二者之间制造虚假关联。下面用简短模拟具体说明。
#
# **设定**：动量（$X$）与前瞻收益（$Y$）相互独立。基金资金流（$Z$）同时由二者决定：$Z = \beta_1 X + \beta_2 Y + \varepsilon$。
# 因为 $Z$ 是碰撞变量，对其进行条件化会打开 $X$ 与 $Y$ 之间的路径。

# %% tags=[]
# 碰撞偏差模拟
rng_collider = np.random.default_rng(123)
n_obs = 5000

# X（动量）与 Y（前瞻收益）相互独立
X = rng_collider.standard_normal(n_obs)
Y = rng_collider.standard_normal(n_obs)

# Z（资金流）是二者的共同结果
Z = 0.5 * X + 0.5 * Y + rng_collider.standard_normal(n_obs) * 0.5

# 无条件相关应约等于 0
rho_uncond, _ = stats.spearmanr(X, Y)

# 条件 Z > 中位数，即选择高资金流基金：产生虚假相关
high_Z = np.median(Z) < Z
rho_cond, _ = stats.spearmanr(X[high_Z], Y[high_Z])

print(
    pl.DataFrame(
        {
            "condition": ["Unconditional", "Conditional on Z > median"],
            "spearman_rho": [f"{rho_uncond:.4f}", f"{rho_cond:.4f}"],
            "interpretation": [
                "X and Y are independent (as generated)",
                "Spurious negative correlation - collider bias",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 对较高基金资金流（碰撞变量）进行条件化，会在动量与收益之间诱发负相关：在高资金流基金中，动量越强，收益反而越弱，反之亦然。这是条件化造成的假象，并非真实效应。
# 实务上的教训是：不要对一个同时由特征和标签*导致*的变量进行条件化。

# %% [markdown] tags=[]
# <a id="plausibility-scorecard"></a>
#
# ## 机制合理性评分卡
#
# 汇总结果形成双特征评分卡，与第 7.3 节的 proceed / revise / stop 框架一致。

# %% tags=[]
# 为两个特征构建评分卡
scorecard_rows = []
for feat_col, feat_label in FEATURES.items():
    nc_m = nc[feat_col]["metrics"]
    cond_regimes = cond[feat_col]["regimes"]
    t_lag = timing[feat_col]["lag_df"]
    ic_0 = t_lag.filter(pl.col("lag") == 0)["ic"][0]

    # IC 衰减：找到网格中的最后一个 lag，并计算衰减百分比
    last_lag = t_lag["lag"].max()
    ic_last = t_lag.filter(pl.col("lag") == last_lag)["ic"][0]
    decay = ((ic_0 - ic_last) / abs(ic_0) * 100) if ic_0 != 0 else 0

    scorecard_rows.append(
        {
            "feature": feat_label,
            "timing": timing[feat_col]["result"],
            "timing_detail": f"IC decay {decay:.0f}% at {last_lag}d",
            "shared_driver": nc[feat_col]["result"],
            "sd_detail": f"Tsy HAC t={nc_m['t_treasury']:.1f}, perm p={nc_m['perm_p']:.3f}",
            "regime": cond[feat_col]["result"],
            "regime_detail": ", ".join(f"{r['regime']}: {r['ic']:+.4f}" for r in cond_regimes),
        }
    )

scorecard = pl.DataFrame(scorecard_rows)
print(f"Label: 21-day forward return | Universe: ETFs | N={len(analysis):,}")
display(scorecard.select("feature", "timing", "shared_driver", "regime"))

# %% tags=[]
# 筛查决策
for feat_col, feat_label in FEATURES.items():
    results = [timing[feat_col]["result"], nc[feat_col]["result"], cond[feat_col]["result"]]
    n_pass = sum(r == "PASS" for r in results)
    n_stop = sum(r == "STOP" for r in results)

    if n_stop > 0:
        decision = "STOP"
    elif n_pass == 3:
        decision = "PROCEED"
    else:
        decision = "REVISE"

    print(f"{feat_label}: {decision} ({n_pass}/3 passed, checks={results})")

# %% [markdown] tags=[]
# **解读**：12-1 动量应判为 REVISE 或 PROCEED——它携带及时的横截面信息（时点检查），且不预测无关的 Treasury 收益（共同驱动因素检查）。
# 市场状态异质性检查显示，该效应在高 VIX 市场中减弱；这一发现可用于决策，并提示后续章节采用按状态建模。
#
# 1 日反转应判为 STOP：在 21 日期限下没有信号，任何市场状态下都没有显著 IC，且其 IC 与置换原假设无法区分。该框架正确地拒绝了无信号特征。
#
# 对比结果说明了筛选价值：没有这些检查，研究者可能会在错误期限上花费大量时间建模反转。第 4 节扫描和本节机制检查，
# 将研究精力重新引向具有真实横截面预测力的特征。

# %% [markdown] tags=[]
# <a id="event-time-alignment-concept-only"></a>
#
# ## 事件时间对齐（概念说明）
#
# 第 7.5 节的第四项检查要求使用事件特征，例如盈利意外或 FOMC 公告。
# 动量和反转都不是事件驱动的，因此本节不适用。
# 第 8 章将使用基本面特征演示事件时间对齐，第 9 章则会使用市场状态转换进行演示。
#
# 核心概念是：对事件驱动的特征，IC 应集中在机制预测会产生效应的时间窗口。
# 风险信号包括：
# - IC 在事件*之前*达到峰值，可能表示提前反应或信息泄漏
# - 事件前后 IC 对称，可能反映混杂因素，而非因果时序

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **让特征回看期匹配标签期限**：第 4 节扫描表明，长回看期动量特征（126d 及以上）在月度期限上携带显著的横截面信息，而短期特征（1d、5d）大多是噪声。
#    校正后的扫描只有在最短期限上发现了显著结果，其中三个单元之一是被机制检查判定为市场状态驱动的反转结果。期限选择是建模决策，会改变哪些特征看起来具有信息量。
#
# 2. **先陈述机制**：检验前画出假设 DAG，并识别潜在混杂因素、中介变量和碰撞变量。
#
# 3. **时点安慰剂检验是诊断工具，而不是筛选门槛。** 我们报告 IC 半衰期，并指出滚动窗口特征会因输入重叠而机械地产生 IC 持续性。
#    应关注超出回看窗口后的衰减。12-1 动量 IC 在滞后期 0 最强，直到测试的最远滞后期才缓慢衰减；反转没有信号可供衰减。
#
# 4. **共同驱动因素检查**用于判断特征是否预测了本不应预测的结果。
#    本例使用 Treasury 前瞻收益作经济对照，使用置换作统计对照。
#    对照结果的选择取决于特征：动量可能通过风险偏好/风险规避动态与 Treasury 同步，
#    因此这是一项共同驱动因素诊断，而非严格证伪。
#
# 5. **市场状态异质性**揭示 IC 是否随市场状态变化，但不能区分混杂与真实效应修饰。动量 IC 在高 VIX 市场中减弱（幅度相差 5 倍），
#    与“动量崩盘”现象一致；但其符号在不同市场状态中保持稳定。反转则出现显著的符号翻转：不同状态下符号相反的 IC 汇总后相互抵消，使无条件 IC 接近零。
#
# 6. **没有特征能保证通过所有检查**。筛查框架会给出细致的决策：STOP（放弃）、REVISE（继续调查）或 PROCEED（继续推进）。
#    12-1 动量得到 REVISE，而非 PROCEED——这是一个现实的结果，也说明后续章节需要按市场状态建模。反转得到 STOP，正确地将精力从无信息的特征上移开。
#
# 7. **双变量局限**：这些检查每次只检验一个特征。特征工程中最危险的混杂因素往往是模型中的*其他特征*。
#    对通过初筛的特征，第 15 章将使用 partial IC、double/debiased ML 等方法执行多变量敏感性分析。
#
# **下一步**：第 8 章使用基本面特征进行事件时间对齐。
# 第 15 章介绍正式的因果推断工具，包括因果识别、DML 和敏感性分析。

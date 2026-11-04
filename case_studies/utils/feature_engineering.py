"""``03_financial_features`` 阶段共用的特征构造、审计和绘图函数。

该阶段写入 ``features/financial.parquet``，这是后续每个阶段读取的特征矩阵。9 个案例研究共用以下三项内容，因此集中放在此处，而不在 9 个笔记本中
分别实现：

* **特征规格登记表**——每个特征族一行，记录笔记本声明的回看窗口和信息滞后；时序图会展示这些值，预热审计会据此校验；
* **特征构造基础函数**——过去在笔记本间复制的横截面百分位、滚动动量/波动率/风险调整特征，以及采用统一分母保护的滚动 z-score；
* 该阶段向读者展示的**6 张图**。

此处的每个滚动基础函数都只读取截至当前行的历史窗口；每个横截面统计量都在单个决策时间戳内计算。本模块不会跨日期拟合任何参数。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from utils.style import COLOR_CYCLER, COLORS, FIGSIZE, add_message_title, show_with_alt

__all__ = [
    "FeatureFamily",
    "QuantileProfile",
    "assert_values_agree",
    "assign_families",
    "cross_sectional_percentile",
    "drawdown_block",
    "families_from_config",
    "family_coverage",
    "has_value",
    "plot_coverage_through_time",
    "plot_cross_sectional_dispersion",
    "plot_feature_distributions",
    "plot_persistence",
    "plot_redundancy_clusters",
    "momentum_volatility_block",
    "plot_timing_contract",
    "quantile_profile",
    "register_frame",
    "relative_volume_block",
    "rolling_zscore",
    "trailing_return",
    "trailing_sharpe",
    "trailing_volatility",
    "warmup_audit",
]

# 此阶段所有比率统一使用一个分母保护规则。过去 9 个笔记本中出现了 5 种不同实现，使原本相同的特征无法比较。
EPS = 1e-8


# ---------------------------------------------------------------------------
# 特征规格登记表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureFamily:
    """特征规格登记表中的一行。

    ``lookback`` 是该特征族最长窗口覆盖的 bar 数，从决策时间戳向前计数；预热审计会据此检查各列的最低历史长度。``lookback`` 和 ``lag`` 均按
    案例研究自身频率下的 bar 数计量，因此时序图和预热审计使用的数值与特征构造代码一致。

    ``role`` 用于区分*信号*（按研究假设对资产进行相对排序）和*状态*变量（描述解读信号时所处的环境）。这一判断决定下游如何使用特征，必须由笔记本
    明确记录，因为任何断言都无法从数据中推断它。
    """

    name: str
    pattern: str
    role: str
    hypothesis: str
    inputs: str
    lookback: int
    lag: int
    frame: str
    representation: str
    failure_mode: str

    def matches(self, column: str) -> bool:
        """当 *column* 匹配该特征族以 ``|`` 分隔的任一模式时返回 True。"""
        return any(fnmatch(column, p) for p in self.pattern.split("|"))


def assign_families(
    columns: Iterable[str],
    families: Sequence[FeatureFamily],
    *,
    strict: bool = True,
) -> dict[str, str]:
    """将每列映射到第一个匹配其模式的登记特征族。

    若启用 ``strict``，没有任何特征族认领的列会触发异常：写入矩阵但未登记的特征没有人声明其时序约定。
    """
    assignment: dict[str, str] = {}
    unclaimed: list[str] = []
    for column in columns:
        for family in families:
            if family.matches(column):
                assignment[column] = family.name
                break
        else:
            unclaimed.append(column)
    if unclaimed and strict:
        raise AssertionError(
            f"{len(unclaimed)} columns have no register row: {sorted(unclaimed)[:12]}"
        )
    return assignment


def register_frame(
    families: Sequence[FeatureFamily],
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """将登记表渲染为表格，并列出每个特征族实际生成的列数。"""
    counts: dict[str, int] = dict.fromkeys((f.name for f in families), 0)
    if columns is not None:
        for _, name in assign_families(columns, families).items():
            counts[name] += 1
    return pl.DataFrame(
        [
            {
                "family": f.name,
                "columns": counts[f.name],
                "role": f.role,
                "driver hypothesis": f.hypothesis,
                "inputs": f.inputs,
                "lookback (bars)": f.lookback,
                "lag (bars)": f.lag,
                "frame": f.frame,
                "representation": f.representation,
                "failure mode": f.failure_mode,
            }
            for f in families
        ]
    )


def families_from_config(setup: Mapping) -> list[FeatureFamily]:
    """从 ``config/setup.yaml::features.families`` 读取特征族登记信息。

    登记信息应存放在配置中，而非笔记本里，原因与标签名称和 holdout 边界相同：它定义了案例研究的特征集*是什么*。若该定义只存在于笔记本中，
    测试、后续阶段以及想了解变更内容的人都无法读取。
    """
    return [FeatureFamily(**row) for row in setup["features"]["families"]]


# ---------------------------------------------------------------------------
# 构造基础函数
# ---------------------------------------------------------------------------


def momentum_volatility_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    price: str = "close",
    log_return: str = "log_return",
    return_windows: Sequence[int],
    volatility_windows: Sequence[int],
    periods_per_year: float = 252.0,
    return_prefix: str = "ret",
    time: str = "timestamp",
) -> pl.DataFrame:
    """对单个实体计算滚动收益、波动率和风险调整收益。

    过去有 3 个案例研究逐字符实现了相同的代码块，第 4 个也几乎相同，但它们共用了 5 种不同的分母保护方式。所有窗口都向后滚动，所有统计量都按
    单个实体计算，因此 shift 表示“该实体的上一根 bar”，而不是“文件中的上一行”。

    此处只生成 3 个列名已在案例研究间统一的特征族。基于这些特征构造的派生列——跳过近期数据的动量、加速度、波动率比率——在各案例研究中的命名
    不同；重命名已写入的列会改变所有后续阶段使用的 schema。
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    df = df.sort([*keys, time])
    if log_return not in df.columns:
        df = df.with_columns(pl.col(price).log().diff().over(keys).alias(log_return))
    return df.with_columns(
        [trailing_return(price, w, keys).alias(f"{return_prefix}_{w}d") for w in return_windows]
        + [
            trailing_volatility(log_return, w, keys, periods_per_year=periods_per_year).alias(
                f"vol_{w}d"
            )
            for w in volatility_windows
        ]
        + [
            trailing_sharpe(log_return, w, keys, periods_per_year=periods_per_year).alias(
                f"sharpe_{w}d"
            )
            for w in return_windows
        ]
    )


def drawdown_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    price: str = "close",
    windows: Sequence[int],
) -> pl.DataFrame:
    """逐窗口计算收盘价低于滚动峰值的幅度。

    这是*当前*回撤，即当前价格相对于窗口内最高收盘价的位置；它不是窗口内最严重的峰谷跌幅。二者是不同的统计量，过去在各案例研究中却共用了同一列名；
    此处将它们分别命名。
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    peak = {w: pl.col(price).rolling_max(w).over(keys) for w in windows}
    return df.with_columns(
        ((pl.col(price) - peak[w]) / peak[w].clip(lower_bound=EPS)).alias(f"max_dd_{w}d")
        for w in windows
    )


def relative_volume_block(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    volume: str = "volume",
    windows: Sequence[int],
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    time: str = "timestamp",
) -> pl.DataFrame:
    """将成交量与自身滚动均值比较，并在决策日内进行裁剪。

    指数再平衡会使某个实体的成交量远高于其自身均值。按**决策日内**计算百分位并进行裁剪，可以避免模型输入受到这种极端量级影响，同时不读取其他日期的
    成交量；对整列数据拟合裁剪阈值则会读取其他日期。
    """
    return clip_within_date(
        trailing_volume_ratio(df, entity=entity, volume=volume, windows=windows),
        columns=[f"vol_ratio_{w}d" for w in windows],
        quantiles=clip_quantiles,
        time=time,
    )


def trailing_volume_ratio(
    df: pl.DataFrame,
    *,
    entity: str | Sequence[str],
    volume: str = "volume",
    windows: Sequence[int],
) -> pl.DataFrame:
    """按实体计算成交量与自身滚动均值之比，不进行裁剪。

    它与裁剪函数分开实现，因为二者需要的行集合不同。滚动均值由实体完整历史决定，必须读取它交易过的每根 bar，包括会被下游资格门槛剔除的 bar；若在门槛
    筛选后计算，新符合资格实体的第一年可能只用几天的数据求均值，重新进入市场的实体也会跨越缺口计算均值。
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    return df.with_columns(
        (pl.col(volume) / pl.col(volume).rolling_mean(w).over(keys).clip(lower_bound=EPS)).alias(
            f"vol_ratio_{w}d"
        )
        for w in windows
    )


def clip_within_date(
    df: pl.DataFrame,
    *,
    columns: Sequence[str],
    quantiles: tuple[float, float] = (0.01, 0.99),
    time: str = "timestamp",
) -> pl.DataFrame:
    """在每个决策日内计算分位数，并据此对*列*进行 Winsorize 处理。

    截断边界只由一个横截面决定，因此不会读取其他日期；与其他日内统计量一样，计算时必须仅使用当天实际可交易的行。
    """
    lo, hi = quantiles
    return df.with_columns(
        pl.col(c)
        .clip(pl.col(c).quantile(lo).over(time), pl.col(c).quantile(hi).over(time))
        .alias(c)
        for c in columns
    )


def contiguous_run(step: str, over: str | Sequence[str], *, size=1) -> pl.Expr:
    """按 *step* 顺序，为实体的每段连续行编号。

    *step* 可以是交易时段计数或时间戳，*size* 表示该坐标上相邻两次观测的距离：交易时段编号使用 ``1``，bar 时钟使用 ``timedelta``。若同一实体
    的上一行与当前行之间恰好相差一个 step 之外的距离，当前行就开始新的连续段。随后在 ``[*over, "run"]`` 上进行 shift 或滚动计算时，计数
    的是 step 而不是行数：遇到停牌、数据供应商中断或交易所重新分配的代码时，结果为空，而不是跨越缺口的数值；缺口之后重新预热。
    """
    partition = [over] if isinstance(over, str) else list(over)
    broken = (pl.col(step).diff().over(partition, order_by=step) != size).fill_null(False)
    return broken.cum_sum().over(partition, order_by=step).cast(pl.UInt32).alias("run")


def cross_sectional_percentile(column: str, over: str | Sequence[str]) -> pl.Expr:
    """计算每个决策时间戳内 *column* 的百分位位置，取值范围为 (0, 100)。

    分母中的 ``+ 1`` 可使排名最高的资产不落在边界上，因此该映射是百分位，而不是用排名除以其自身最大值。分组键是决策时间戳；若案例研究在每个实体日期
    上有多个工具，则还需加上第二个键。
    """
    partition = [over] if isinstance(over, str) else list(over)
    return (
        pl.col(column).rank(method="min").over(partition)
        / (pl.col(column).count().over(partition) + 1)
        * 100
    ).alias(f"{column}_pct")


def rolling_zscore(column: str, window: int, over: str | Sequence[str]) -> pl.Expr:
    """按单个实体的自身滚动 *window* 对 *column* 标准化。

    这是一个滚动统计量：每行的均值和标准差都根据该行自身的历史计算，因此不跨样本拟合参数，也无需封存边界。
    """
    partition = [over] if isinstance(over, str) else list(over)
    mean = pl.col(column).rolling_mean(window).over(partition)
    std = pl.col(column).rolling_std(window).over(partition)
    return ((pl.col(column) - mean) / std.clip(lower_bound=EPS)).alias(f"{column}_z{window}")


def trailing_return(price: str, window: int, over: str | Sequence[str]) -> pl.Expr:
    """按单个实体计算滚动 *window* 个 bar 的简单收益。"""
    partition = [over] if isinstance(over, str) else list(over)
    past = pl.col(price).shift(window).over(partition)
    return (pl.col(price) / past.clip(lower_bound=EPS) - 1).alias(f"ret_{window}")


def trailing_volatility(
    log_return: str,
    window: int,
    over: str | Sequence[str],
    *,
    periods_per_year: float = 252.0,
) -> pl.Expr:
    """计算滚动 *window* 个 bar 的年化收盘到收盘波动率。"""
    partition = [over] if isinstance(over, str) else list(over)
    return (
        pl.col(log_return).rolling_std(window).over(partition) * np.sqrt(periods_per_year)
    ).alias(f"vol_{window}")


def trailing_sharpe(
    log_return: str,
    window: int,
    over: str | Sequence[str],
    *,
    periods_per_year: float = 252.0,
) -> pl.Expr:
    """计算年化滚动 Sharpe 比率，即平均对数收益除以其自身离散程度。

    两项均按周期计量，年化使用常见的时间平方根因子，因此结果符合 Sharpe 比率的尺度，同一特征族中的不同预测期也可比较。

    过去有 4 个案例研究使用滚动**总和**除以单周期标准差，并乘以 ``sqrt(periods_per_year / window)``。这会使均值/标准差比率额外放大
    ``sqrt(window)`` 倍；在一年窗口下约为 16 倍，因此已发布的一年期数值曾超过 50。
    """
    partition = [over] if isinstance(over, str) else list(over)
    mean = pl.col(log_return).rolling_mean(window).over(partition)
    std = pl.col(log_return).rolling_std(window).over(partition)
    return (mean / std.clip(lower_bound=EPS) * np.sqrt(periods_per_year)).alias(f"sharpe_{window}")


# ---------------------------------------------------------------------------
# 预热审计
# ---------------------------------------------------------------------------


def has_value(dtype: pl.DataType, column: str) -> pl.Expr:
    """当列中包含数值时为 True：既非 null，也非 NaN。

    Polars 会将 NaN 计作一个值，因此 ``is_not_null()`` 对 NaN 返回 True；而不同特征调用对预热区间的表示方式并不一致——polars 自带的
    ``rolling_mean`` 输出 null，``ml4t.engineer.features.momentum`` 输出 NaN。若将 NaN 视为已覆盖，会在两个方面出错：
    ``warmup_audit`` 会把任何 NaN 预热列的第一根 bar 视为已有值，从而对正确预热的列触发前视断言；fx_pairs 的 ``rsi_14d`` 就发生过这种情况。
    ``family_coverage`` 还会将一段没有任何值的区间绘制为完全覆盖，而且不会发出提示。

    笔记本不应在辅助函数统计之前自行规范化数据帧，因此这两个辅助函数都会应用此规则，而不要求调用方先执行 ``fill_nan(None)``。
    """
    populated = pl.col(column).is_not_null()
    if dtype.is_float():
        populated = populated & pl.col(column).is_not_nan()
    return populated


def warmup_audit(
    df: pl.DataFrame,
    expected: Mapping[str, int],
    *,
    entity: str | Sequence[str],
    time: str = "timestamp",
) -> pl.DataFrame:
    """断言每列开头的空值数量与声明的回看窗口相符。

    对 *expected* 中的每一列，按实体统计其首次出现有效值的 bar，并与声明的预热 bar 数比较。若某列在回看窗口允许的时间**之前**就出现有效值，
    说明计算读取了不可见的行；此检查会抛出异常，而不是仅报告结果。

    此处 NaN 不算有效值：见 :func:`has_value`。

    返回逐列统计结果，供笔记本展示。
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    ranked = df.sort([*keys, time]).with_columns(pl.col(time).cum_count().over(keys).alias("_bar"))
    schema = ranked.schema
    rows = []
    for column, bars in expected.items():
        observed = ranked.filter(has_value(schema[column], column))["_bar"].min()
        observed = None if observed is None else int(observed)
        rows.append(
            {
                "column": column,
                "declared warmup (bars)": int(bars),
                "first populated bar": observed,
                "populated": observed is not None,
            }
        )
    census = pl.DataFrame(rows)
    early = census.filter(
        pl.col("populated") & (pl.col("first populated bar") < pl.col("declared warmup (bars)"))
    )
    if early.height:
        raise AssertionError(
            "columns populated from fewer bars than their window spans, so the window "
            f"produced a value it cannot have: {early['column'].to_list()}"
        )
    empty = census.filter(~pl.col("populated"))
    if empty.height:
        raise AssertionError(f"columns are null everywhere: {empty['column'].to_list()}")
    return census


def assert_values_agree(
    full: pl.DataFrame,
    withheld: pl.DataFrame,
    *,
    columns: Sequence[str],
    keys: Sequence[str],
) -> pl.DataFrame:
    """断言对相同行构建的两份数据产生了相同特征值。

    *full* 是用全部数据构建后再截取到边界之前行的面板；*withheld* 则只用这些行构建。滚动统计只读取当前行自身历史，日内统计只读取当前时间戳，
    因此后续行缺失不会改变它们。整列拟合的参数则不同：截断该列会改变参数以及应用该参数的每一行。

    此检查一次验证整个构造过程，不依赖开发者是否记得标记拟合参数的转换。返回逐列比较结果。
    """
    order = list(keys)
    a_frame, b_frame = full.sort(order), withheld.sort(order)
    if a_frame.height != b_frame.height:
        raise AssertionError(
            f"withholding later rows changed the row count ({a_frame.height} -> "
            f"{b_frame.height}), so the row set itself depends on rows after the boundary"
        )
    rows = []
    for column in columns:
        a = a_frame[column].cast(pl.Float64).to_numpy()
        b = b_frame[column].cast(pl.Float64).to_numpy()
        missing_a, missing_b = np.isnan(a), np.isnan(b)
        # 一侧有值而另一侧为空，是这种失败最明显的表现；跳过 NaN 的最大值运算恰好会掩盖它。
        both = missing_a & missing_b
        gap = np.where(both, 0.0, np.abs(a - b))
        gap = np.where(missing_a ^ missing_b, np.inf, gap)
        rows.append(
            {
                "column": column,
                "rows compared": int(a.size),
                "null only on one side": int((missing_a ^ missing_b).sum()),
                "max abs difference": float(gap.max()) if gap.size else 0.0,
            }
        )
    census = pl.DataFrame(rows)
    moved = census.filter(
        (pl.col("max abs difference") > 1e-12) | (pl.col("null only on one side") > 0)
    )
    if moved.height:
        raise AssertionError(
            "these features move when later rows are withheld, so their transform was "
            f"fitted across the sample: {moved['column'].to_list()}"
        )
    return census


def family_coverage(
    df: pl.DataFrame,
    assignment: Mapping[str, str],
    *,
    time: str = "timestamp",
    every: str | None = None,
) -> pl.DataFrame:
    """按决策时间戳统计特征族中具有有效值的列占比。

    此处 NaN 不算有效值：见 :func:`has_value`。若将 NaN 计作已覆盖，就会把预热区间或库函数填入 NaN 的区间画成密集覆盖。

    若面板决策时间戳数量超过图表可分辨的范围，*every* 会将时间轴分桶（``"1mo"``）。
    """
    frame = df
    if every is not None:
        frame = frame.with_columns(pl.col(time).dt.truncate(every).alias(time))
    schema = frame.schema
    families: dict[str, list[str]] = {}
    for column, family in assignment.items():
        families.setdefault(family, []).append(column)
    aggs = [
        pl.mean_horizontal([has_value(schema[c], c) for c in cols]).mean().alias(family)
        for family, cols in families.items()
    ]
    return frame.group_by(time).agg(aggs).sort(time)


@dataclass(frozen=True)
class QuantileProfile:
    """逐个决策时点统计各特征分位组的后续收益。"""

    means: list[float]
    medians: list[float]
    monotonicity: float
    spread: float
    periods_used: int
    periods_available: int


def quantile_profile(
    frame: pl.DataFrame,
    feature: str,
    label: str,
    *,
    date_col: str,
    n_quantiles: int = 5,
    min_cross_section: int | None = None,
    demean_within_date: bool = False,
) -> QuantileProfile | None:
    """按特征分位组计算标签均值和中位数，再对决策时点求平均。

    按特征排序并观察各分位组随后取得的收益，是秩相关的基础；二者必须建立在同一推断单位上，否则可能看起来一致，实际却回答不同问题。因此这里的
    均值都分两步计算：先对同一决策时点、同一分位组内的资产求平均，再对各决策时点求平均。无论某个决策时点包含多少资产，它都只计一次；这与每个
    决策时点都进行再平衡的投资组合收益口径一致，也与信息系数衡量的口径一致。

    本函数旨在防止将所有行合并后直接求一个均值的错误；该错误不会显式报错：图形看起来相同，但权重取决于恰好被报价的资产数，而不是时间。

    分位数在每个决策时点内部划分，因此分位组表示“相对于同一时点其他报价资产偏高”，而不是“相对于整个历史偏高”。若改为对汇总样本统一切分，
    整个市场处于高位的时期会将所有资产都放进最高分位，从而把时间变化混入本应只比较资产横截面的诊断中。

    只有当一个决策时点至少包含 *min_cross_section* 个报价资产（未显式给出时默认为分位数组数），并且特征至少有 *n_quantiles* 个不同取值时，
    才会纳入计算。只有两个取值的特征无法被分成 5 组；强行切分会使边界落在相同值之间，此时分组反映的是行顺序而非特征值。

    若每个分位组都会获得该时期的市场收益，而多空组合只获得分位组之间的差额，则应设置 *demean_within_date*：先将标签减去所属决策时点的均值，
    再划分分位组。

    若没有数据通过最低样本要求，或通过筛选的行未能填满全部 *n_quantiles* 个分位组，则返回 ``None``；两种情况都表示没有可读取的特征剖面，
    而不是剖面为平坦状态。
    """
    valid = frame.select(date_col, feature, label).drop_nulls()
    periods_available = valid[date_col].n_unique()
    floor = max(min_cross_section or n_quantiles, n_quantiles)
    valid = valid.filter(
        (pl.len().over(date_col) >= floor)
        & (pl.col(feature).n_unique().over(date_col) >= n_quantiles)
    )
    periods_used = valid[date_col].n_unique()
    if not valid.height:
        return None

    scored = label
    if demean_within_date:
        scored = "_excess"
        valid = valid.with_columns(
            (pl.col(label) - pl.col(label).mean().over(date_col)).alias(scored)
        )

    # 在此处导入，而不是放在模块级。`test-unit` 为本模块绘图测试构建了一个刻意精简的环境——其自身注释说明只依赖 matplotlib 和 hmmlearn，
    # 此处不会导入任何 `ml4t-*` 包，因此能作为快速的逐提交门禁。若在模块级导入 `ml4t.diagnostic`，测试收集阶段就会失败；过去确实发生过。
    from ml4t.diagnostic.signal import quantize_factor

    binned = quantize_factor(valid, n_quantiles=n_quantiles, factor_col=feature, date_col=date_col)
    profile = (
        binned.group_by([date_col, "quantile"])
        .agg(
            pl.col(scored).mean().alias("_mean"),
            pl.col(scored).median().alias("_median"),
        )
        .group_by("quantile")
        .agg(
            pl.col("_mean").mean().alias("mean"),
            pl.col("_median").mean().alias("median"),
        )
        .sort("quantile")
    )
    means = profile["mean"].to_list()
    medians = profile["median"].to_list()
    if len(means) < n_quantiles or any(value is None for value in means):
        return None

    return QuantileProfile(
        means=[float(value) for value in means],
        medians=[float(value) for value in medians],
        monotonicity=float(spearmanr(range(len(means)), means).statistic),
        spread=float(means[-1] - means[0]),
        periods_used=int(periods_used),
        periods_available=int(periods_available),
    )


# ---------------------------------------------------------------------------
# 六张图
# ---------------------------------------------------------------------------


def _cycle(n: int) -> list[tuple[str, str]]:
    """为每个序列分配颜色和线型，使序列数量超过色相数量时仍可区分。

    线型在完整遍历一次调色板后轮换，因此前 6 个序列仅靠色相即可区分；从第 7 个开始，才需要用虚线与前 6 个序列之前的对应项区分。

    过去每 *5* 个序列就轮换线型。``COLOR_CYCLER`` 的第 6 个颜色是 ``slate``，与 navy 相近，因此第 1 和第 6 个实线序列看起来像同一条线；
    此辅助函数当时只能通过线型将它们分开。现在调色板以 ``recede`` 收尾，其色相与灰度都不同于 navy，因此不再需要这一变通方案，也不必消耗
    相应的颜色和线型组合。
    """
    styles = ["-", "--", ":", "-."]
    hues = len(COLOR_CYCLER)
    return [(COLOR_CYCLER[i % hues], styles[(i // hues) % len(styles)]) for i in range(n)]


def plot_coverage_through_time(
    coverage: pl.DataFrame,
    *,
    time: str = "timestamp",
    warmup_boundary: object | None = None,
    title: str,
    alt: str,
    subtitle: str | None = None,
) -> None:
    """F1：按日期展示每个特征族非空值占比，并标出预热边界。"""
    families = [c for c in coverage.columns if c != time]
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    x = coverage[time].to_list()
    for (color, style), family in zip(_cycle(len(families)), families, strict=False):
        ax.plot(x, coverage[family].to_list(), label=family, color=color, ls=style, linewidth=1.1)
    if warmup_boundary is not None:
        ax.axvline(warmup_boundary, color=COLORS["neutral"], linestyle="--", linewidth=1)
        ax.annotate(
            "warmup ends",
            xy=(warmup_boundary, 1.0),
            xytext=(4, -9),
            textcoords="offset points",
            fontsize=7,
            color=COLORS["neutral"],
        )
    # 根据数据范围缩放，而不是固定从零开始。若矩阵各处都达到 99% 密集度，曲线会在 0-1 坐标轴顶端呈现为一条平线，反而遮住了此图唯一要展示的
    # 内容：哪些特征族实际较稀疏，以及稀疏程度。
    minima = [coverage[f].min() for f in families]
    lowest = min([float(v) for v in minima if v is not None], default=1.0)
    # 顶部留白也随取值范围缩放，原因与底部边界相同。stage-03 笔记本在应用空值策略前传入面板，因此每个特征族都会从零开始，纵轴覆盖整个单位区间；
    # 固定的 1.0005 上限会让密集区间落在顶部下方半个千分点处，并被轴脊遮住。图表声称该区间中的特征族始终密集、不再变稀，因此必须让它作为曲线
    # 可见，而不能与边框重合。
    ax.set_ylim(
        min(lowest - 0.02 * (1 - lowest) - 0.002, 0.999),
        1.0 + max(0.0005, 0.03 * (1 - lowest)),
    )
    ax.set_ylabel("non-null share")
    ax.legend(fontsize=6, ncol=3, frameon=False, loc="lower right")
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)


def plot_feature_distributions(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    title: str,
    alt: str,
    subtitle: str | None = None,
    bins: int = 60,
    ncols: int = 3,
    clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
) -> None:
    """F2：以小多图展示主要信号特征族，每个特征一个子图。

    仅为展示而截去尾部，避免单个离群值压缩读者需要判断形状的分布主体。
    """
    columns = list(columns)
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(FIGSIZE["grid_2x3"][0], 1.55 * nrows + 0.85),
        squeeze=False,
        layout="tight",
    )
    flat = axes.ravel()
    for ax, column in zip(flat, columns, strict=False):
        values = df[column].cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        if clip_quantiles is not None and values.size:
            lo, hi = np.quantile(values, clip_quantiles)
            values = values[(values >= lo) & (values <= hi)]
        ax.hist(values, bins=bins, color=COLORS["blue"], edgecolor="none")
        ax.set_xlabel(column, fontsize=7, color=COLORS["neutral"], labelpad=1)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in flat[len(columns) :]:
        ax.set_visible(False)
    # 网格图没有一个统一坐标轴可供放置说明标题，因此标题放在整张图上，并预留专用区域；`add_message_title` 会将其放在左上角子图上方。
    height = 1.55 * nrows + 0.85
    band = 1.0 - 0.78 / height
    fig.tight_layout(rect=(0, 0, 1, band))
    fig.text(
        0.01,
        band + 0.18 / height,
        title,
        ha="left",
        va="bottom",
        color=COLORS["blue"],
        fontweight="semibold",
        fontsize=11,
    )
    if subtitle:
        fig.text(0.01, band, subtitle, ha="left", va="bottom", fontsize=8, color=COLORS["neutral"])
    show_with_alt(fig, alt)


def plot_cross_sectional_dispersion(
    df: pl.DataFrame,
    column: str,
    *,
    time: str = "timestamp",
    title: str,
    alt: str,
    subtitle: str | None = None,
    every: str | None = None,
) -> None:
    """F3：按决策日期展示 *column* 的第 10 至第 90 百分位带及其中位数。"""
    # 先在单个决策日期内计算分位数，再对各时段求平均。若先截断时间戳、再对整月汇总数据计算分位数，衡量的会是一个月内实体-日期记录的离散程度；
    # 这与策略实际用于排序的横截面不同，而且始终更宽。
    daily = (
        df.group_by(time)
        .agg(
            pl.col(column).quantile(0.10).alias("p10"),
            pl.col(column).median().alias("p50"),
            pl.col(column).quantile(0.90).alias("p90"),
        )
        .sort(time)
        .drop_nulls()
    )
    band = daily
    if every is not None:
        band = (
            daily.with_columns(pl.col(time).dt.truncate(every).alias(time))
            .group_by(time)
            .agg(pl.col("p10").mean(), pl.col("p50").mean(), pl.col("p90").mean())
            .sort(time)
        )
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    x = band[time].to_list()
    ax.fill_between(
        x,
        band["p10"].to_list(),
        band["p90"].to_list(),
        color=COLORS["blue"],
        alpha=0.20,
        linewidth=0,
        label="10th-90th percentile",
    )
    ax.plot(x, band["p50"].to_list(), color=COLORS["blue"], linewidth=1.2, label="median")
    ax.set_ylabel(column)
    ax.legend(fontsize=7, frameon=False)
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)


def plot_timing_contract(
    families: Sequence[FeatureFamily],
    *,
    bar_unit: str,
    title: str,
    alt: str,
    subtitle: str | None = None,
) -> None:
    """F4：在共享坐标轴上绘制登记表中的回看窗口和信息滞后。

    时间从左向右，决策时间戳位于零点。每个特征族的横条表示其读取的窗口；横条右端与零点之间的间隔表示该输入可被获知的滞后。
    """
    families = list(families)
    fig, ax = plt.subplots(
        figsize=(FIGSIZE["single"][0], max(2.0, 0.32 * len(families) + 1.0)), layout="tight"
    )
    for i, family in enumerate(reversed(families)):
        start = -(family.lookback + family.lag)
        ax.barh(
            i,
            width=family.lookback,
            left=start,
            height=0.55,
            color=COLORS["blue"],
            edgecolor="none",
        )
        if family.lag:
            # 使用阴影且不填充。若滞后区域画成实心条，就会让人以为该特征族一直读取到决策时点，这与滞后的含义正好相反。
            ax.barh(
                i,
                width=family.lag,
                left=-family.lag,
                height=0.55,
                facecolor="none",
                edgecolor=COLORS["amber"],
                hatch="////",
                linewidth=0.8,
                label="_nolegend_",
            )
    ax.set_yticks(range(len(families)))
    ax.set_yticklabels([f.name for f in reversed(families)], fontsize=7)
    ax.axvline(0, color=COLORS["negative"], linewidth=1)
    ax.set_xlabel(f"{bar_unit} before the decision timestamp")
    legend = None
    if any(f.lag for f in families):
        ax.barh(
            0,
            width=0,
            left=0,
            facecolor="none",
            edgecolor=COLORS["amber"],
            hatch="////",
            linewidth=0.8,
            label="published but not yet available",
        )
        # 放在坐标轴下方，归整张图所有。若放在坐标轴内部左下角，它会压在最后一个特征族的横条上——登记表声明的特征族越多，坐标轴每族增加一行，最底行
        # 就越会伸到图例下方；当 us_firm_characteristics 和 cme_futures 有 8 个特征族时，图例会越过 `interaction` 横条并碰到其下方的刻度标签。
        # 坐标轴内没有任何安全角落：滞后横条可能延伸到任意位置，而图表正要展示哪些族存在滞后以及滞后多长。
        legend = fig.legend(
            *ax.get_legend_handles_labels(),
            fontsize=7,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
        )
    # 在最底行下方预留只供“decision”标签使用的区域，并将标签锚定到坐标轴底边，而不是某个一次性猜出的数据坐标。过去使用 -0.45 时，标签落在最底行
    # 横条内部——其跨度为 0.55——因而覆盖最后一个特征族的回看窗口和滞后阴影，与上方图例重叠相同。标签侵入横条的程度会随特征族数量变化，因为
    # 族数决定坐标轴高度，也决定 7pt 字体对应的数据坐标单位。
    ax.set_ylim(-1.0, len(families) - 0.5)
    ax.annotate(
        "decision",
        xy=(0, 0),
        xycoords=ax.get_xaxis_transform(),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7,
        color=COLORS["negative"],
    )
    add_message_title(ax, title, subtitle=subtitle)
    # 图例所需区域在绘制后测量，而不是根据条目数猜测，因此较长标签不会被裁切，较短标签也不会留下空白区域。`plot_persistence` 也为自身图例采用
    # 同样的预留方式。
    if legend is not None:
        fig.canvas.draw()
        strip = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
            fig.transFigure.inverted()
        )
        fig.tight_layout(rect=(0.0, strip.height + 0.02, 1.0, 1.0))
    else:
        fig.tight_layout()
    show_with_alt(fig, alt)


def plot_redundancy_clusters(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    cut: float = 0.7,
    title: str,
    alt: str,
    subtitle: str | None = None,
    max_rows: int = 200_000,
    seed: int = 42,
) -> dict[str, int]:
    """F5：按距离 :math:`1 - |\\rho|` 进行层次聚类，并绘制切分位置。

    返回每列所属簇，调用笔记本据此说明特征矩阵包含多少种不同排序。下游没有读取该结果：``05_evaluation`` 中的特征筛选逐列检验；唯一按簇选取
    代表项的案例研究会根据自身逐折 IC 构建聚类，而不是使用此树。
    """
    columns = list(columns)
    frame = df.select(columns)
    if frame.height > max_rows:
        # 按位置抽样：`sample` 抽取的是行位置，因此相关性使用哪些行取决于 `df` 的顺序。所有调用方都是传入按案例研究键排序的规范面板的 stage-03 笔记本；
        # 可复现性来自这一顺序，而非仅来自随机种子。若调用方直接传入无序 `group_by` 数据帧，即使种子相同，每次运行也会得到不同切分；下方
        # `_bootstrap_median_interval` 在排序输入前就曾出现这一问题。
        frame = frame.sample(max_rows, seed=seed)
    # 先排名再计算相关性，因此距离对应 Spearman 相关。图表要表达的是两个特征是否具有相同的*排序*；直接对原始值使用 Pearson 回答的问题更窄：
    # 它会漏掉单调但弯曲的关系，使两个可互换特征落入不同簇，并夸大报告的特征数量。
    ranked = frame.with_columns(pl.col(c).rank().alias(c) for c in columns)
    matrix = ranked.to_numpy().astype(float)
    corr = np.ma.corrcoef(np.ma.masked_invalid(matrix), rowvar=False).filled(0.0)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0)
    distance = 1.0 - np.abs(corr)
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2.0
    tree = linkage(squareform(distance, checks=False), method="average")
    height = 1.0 - cut
    labels = fcluster(tree, t=height, criterion="distance")

    fig, ax = plt.subplots(
        figsize=(FIGSIZE["single"][0], max(2.4, 0.13 * len(columns) + 1.2)), layout="tight"
    )
    # 使用 5 种色相，而非 6 种：第 6 个是 `slate`，与 navy 相近，因此用它绘制的簇无法与 `blue` 区分。切分线以上的连线属于图形背景——它们只表示
    # “这两个簇最终会合并”——因此应使用浅 slate 弱化。过去使用 `neutral`（#334155），在相同线宽下它与 `blue`、`slate` 都是相同的深蓝灰，
    # 三者看起来完全一样，图形本要展示的簇结构也因此不可见。
    set_link_color_palette([c for c, _ in _cycle(5)])
    dendrogram(
        tree,
        labels=columns,
        orientation="left",
        color_threshold=height,
        above_threshold_color=COLORS["recede"],
        ax=ax,
    )
    ax.axvline(height, color=COLORS["amber"], linestyle="--", linewidth=1)
    ax.set_xlabel(r"distance $1 - |\rho_s|$")
    ax.tick_params(axis="y", labelsize=6)
    add_message_title(ax, title, subtitle=subtitle)
    fig.tight_layout()
    show_with_alt(fig, alt)
    set_link_color_palette(None)
    return dict(zip(columns, (int(v) for v in labels), strict=True))


def _bootstrap_median_interval(
    values: np.ndarray, *, seed: int, draws: int = 500, level: float = 0.95
) -> tuple[float, float]:
    """以实体为重采样单位，计算 *values* 中位数的百分位 bootstrap 区间。

    首先对 *values* 排序。中位数不受输入顺序影响，但 ``rng.choice`` 按索引抽样；同一批实体若顺序不同，即使随机种子相同，也会得到不同重采样和不同
    区间。调用方从 ``group_by`` 读取数据，其行顺序不受 Polars 保证，因此在字节完全相同的输入上，不同运行间区间带仍会移动——随机种子固定了抽样，
    却没有固定顺序（#329、#333）。
    """
    if values.size < 3:
        return float("nan"), float("nan")
    values = np.sort(values)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, size=(draws, values.size), replace=True), axis=1)
    lo, hi = np.quantile(medians, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def plot_persistence(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    entity: str | Sequence[str],
    time: str = "timestamp",
    max_lag: int,
    decision_dates: Sequence,
    title: str,
    alt: str,
    subtitle: str | None = None,
    seed: int = 42,
) -> Figure | None:
    """F6：特征自相关及其 bootstrap 区间，并展示排序稳定性。

    左图展示特征本身的自相关：对每个实体，在决策日期间隔恰为 *k* 的配对上估计；再取实体间的中位数，并按实体进行百分位 bootstrap 以显示区间。
    横轴至少覆盖一个决策周期：若特征值在下次再平衡前已衰减，就无法支持该调仓频率，即使它对计算当日的预测效果很好。

    右图对排序而非数值水平提出相同问题，并按日期而非实体计算：对 ``decision_dates`` 中每一对相邻日期（即策略再平衡计划）计算一次横截面秩相关，
    再取所有日期对的中位数。

    两幅图都读取 *df* 中的每个实体。早期版本抽取其中 40 个实体，展示的数值因此并非笔记本刚刚描述的资产池；而且它从未排序的 ``unique()`` 结果中
    抽样，因此不同运行间选出的 40 个实体也可能不同。
    """
    keys = [entity] if isinstance(entity, str) else list(entity)
    columns = list(columns)
    frame = df.select([*keys, time, *columns]).sort([*keys, time])

    lags = np.unique(np.linspace(1, max_lag, min(max_lag, 24)).astype(int))
    # 滞后按面板决策日期计数，而非按每个实体自身的行数。按位置切片某实体的行，会使“21 根 bar 之前”变成“21 行之前”；不同实体对应的日期会不同，
    # 且可能跨越实体缺席的区间——资格筛选之后，缺口可达数月或数年。
    dates = frame[time].unique().sort()
    # 下方两个滞后映射均由 Python 对象构造后传给 `replace_strict`；其输出 dtype 根据输入值而非被替换列推断。Python `datetime` 精确到微秒，
    # 因此在其他精度的面板上，新列会变成 `datetime[us]`，导致后续连接直接失败：
    #
    #   SchemaError: `_then`: datetime[us, UTC] does not match `_then`: datetime[ms, UTC]
    #
    # Binance 的时间戳精度为毫秒，因此整个 crypto_perps_funding 流水线使用 `datetime[ms]`，该图此前完全无法绘制；其笔记本只转换了传入此处的
    # 数据帧，修复了单个调用方，却让辅助函数对下一个调用方仍然失效。将返回 dtype 固定为输入列自身的 dtype，就能适用于所有面板及其各自的时间戳精度。
    when = frame.schema[time]
    acf: dict[str, list[float]] = {c: [] for c in columns}
    lower: dict[str, list[float]] = {c: [] for c in columns}
    upper: dict[str, list[float]] = {c: [] for c in columns}
    counts: list[int] = []
    for lag in lags:
        back = dict(zip(dates[lag:].to_list(), dates[: -int(lag)].to_list(), strict=True))
        pairs = frame.with_columns(
            pl.col(time).replace_strict(back, default=None, return_dtype=when).alias("_then")
        ).join(
            frame.select(
                *keys,
                pl.col(time).alias("_then"),
                *[pl.col(c).alias(f"_{c}_then") for c in columns],
            ),
            on=[*keys, "_then"],
            how="inner",
        )
        # 每个实体分别估计，再取实体间中位数。将所有实体-日期对合并为一个相关系数会测量其他内容：两只 ETF 若长期处于不同水平，合并后的数据对就会呈现
        # 一致关系，无论其中任何一只的数值是否持续，因此即使特征完全没有时间持续性，合并后的相关系数仍可能很高。
        per_entity = (
            pairs.group_by(keys)
            .agg(
                pl.len().alias("_pairs"),
                *[pl.corr(pl.col(c), pl.col(f"_{c}_then")).alias(c) for c in columns],
            )
            .filter(pl.col("_pairs") > 10)
        )
        counts.append(per_entity.height)
        for column in columns:
            rho = per_entity[column].drop_nulls().drop_nans().to_numpy()
            acf[column].append(float(np.median(rho)) if rho.size else np.nan)
            lower[column], upper[column] = (
                bound + [value]
                for bound, value in zip(
                    (lower[column], upper[column]),
                    _bootstrap_median_interval(rho, seed=seed),
                    strict=True,
                )
            )
    acf["_n"] = counts

    width, height = FIGSIZE["dual_h_tall"]
    # 左图包含完整的滞后轴和正文解读的所有曲线；右图在 0-1 轴上按特征显示水平条。若两列等宽，承载信息的左图会被压缩，两图之间还会留下空白带。
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(width, height + 0.5), gridspec_kw={"width_ratios": [2, 1]}, layout="tight"
    )
    # 对每个滞后、每条曲线绘制一个区间。在零点周围画一个固定宽度，表示的是白噪声显著性带；这与此估计器支持的内容不同：图中绘制的是 ETF 间中位数，
    # 因此其不确定性应通过 ETF bootstrap 估计，并围绕该中位数展示。
    for (color, style), column in zip(_cycle(len(columns)), columns, strict=False):
        left.fill_between(lags, lower[column], upper[column], color=color, alpha=0.18, linewidth=0)
        left.plot(lags, acf[column], label=column, color=color, ls=style, linewidth=1.2, ms=2.5)
    left.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    left.set_xlabel("lag (bars)")
    left.set_ylabel("autocorrelation")
    # 放在坐标轴下方，而非图内。持续性强的特征会填满上半区，衰减较快的特征则位于左下方；因此，图内任一位置都可能覆盖曲线或 Y 轴标签，具体取决于
    # 数据分布，不应要求调用方为每个笔记本单独调整位置。
    #
    # 图例属于整张图，而不是左侧子图。`tight_layout` 会将每个坐标轴与其装饰元素一起排布；居中放在子图下方的特征名图例远宽于子图，因此整列布局会
    # 按图例宽度设定，而坐标轴只能缩到剩余空间。以 4 个 `premium_vol_ratio_7d_30d` 长度的名称实测：图例附着时，滞后子图只占整张图的 27%；
    # 不附着时占 42%。整图图例不参与该布局计算，因此在下方的 `rect` 中一次性为其预留空间。

    # 每对连续决策日期计算一个横截面秩相关，再对所有日期对取中位数。将所有实体-日期行合并计算一个相关系数，测量的是单个实体的排名相对于整个面板的
    # 稳定性；只要实体之间存在差异，该值就可能很高，而且实体内部的移位还会静默跨过该实体缺席的日期。
    #
    # 日期对来自策略的实际再平衡计划，而不是固定交易时段数。`monthly_month_end` 的决策间隔含有不同数量的交易时段，因此固定滞后会对策略从不比较的
    # 日期进行相关性计算；若滞后仅为 1 个交易时段，则回答了月频再平衡策略并未提出的问题，并会过度乐观，因为每日排序变化很小。
    schedule = sorted(decision_dates)
    step = dict(zip(schedule[1:], schedule[:-1], strict=True))
    stability = []
    for column in columns:
        ranked = frame.select(
            time, *keys, pl.col(column).rank().over(time).alias("_r")
        ).drop_nulls()
        joined = (
            ranked.with_columns(
                pl.col(time).replace_strict(step, default=None, return_dtype=when).alias("_prev")
            )
            .join(
                ranked.select(*keys, pl.col(time).alias("_prev"), pl.col("_r").alias("_r_prev")),
                on=[*keys, "_prev"],
                how="inner",
            )
            .group_by(time)
            .agg(pl.corr(pl.col("_r"), pl.col("_r_prev"), method="spearman").alias("rho"))
        )
        rho = joined["rho"].drop_nulls().drop_nans()
        stability.append(float(rho.median()) if rho.len() else np.nan)
    right.barh(range(len(columns)), stability, color=COLORS["blue"], height=0.6)
    right.set_yticks(range(len(columns)))
    right.set_yticklabels(columns, fontsize=6)
    # 将特征名称放在外侧边缘。`width_ratios` 分配的是坐标轴宽度，而不是整图宽度；这些标签绘制在右侧子图之外。若放在内侧，它们会占用两图之间的
    # 间隙，`tight_layout` 随后会缩小两个子图。此语料中最长名称为 `premium_vol_ratio_7d_30d`，曾使自相关子图——正文要从中读取 4 条曲线的
    # 子图——缩至整图约三分之一。放在外侧边缘后，标签会扩展到右侧页边距，而该区域没有其他用途。
    right.yaxis.set_ticks_position("right")
    right.yaxis.set_label_position("right")
    # 下界应跟随数据，且不得固定为零：负值表示两次再平衡之间发生排名反转，这是此图最值得展示、也最容易被零下限隐藏的情况。
    lowest = float(np.nanmin(stability))
    right.set_xlim(min(lowest, 0.0) - 0.08, 1.0)
    right.axvline(0, color=COLORS["neutral"], linewidth=0.8)
    # 文本换行，并锚定到子图右边缘，而非居中放置。在一行中居中显示时，该标签宽于子图，会超出整图右边缘，并在每次 stage-03 渲染时截断为
    # 半个单词——"consecutive rebala"。超出宽度取决于特征名称长度，因为它们是子图的 Y 轴刻度标签，会占用可用宽度；锚定到右侧后，文本转而
    # 扩展到两个子图之间的间隙，而该空间没有案例研究会用尽。
    right.set_xlabel("rank correlation,\nconsecutive rebalances", fontsize=8, ha="right", x=1.0)
    add_message_title(left, title, subtitle=subtitle)
    # 先绘制并测量图例，再为其预留所需区域。若根据行数猜测，不同笔记本会出现不同问题：一个图下方留下空白带，另一个图则裁掉图例，因为图例高度取决于
    # 特征名称。
    legend = fig.legend(
        *left.get_legend_handles_labels(),
        fontsize=6,
        ncol=min(3, len(columns)),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )
    fig.canvas.draw()
    strip = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    fig.tight_layout(rect=(0.0, strip.height + 0.02, 1.0, 1.0))
    show_with_alt(fig, alt)
    return None

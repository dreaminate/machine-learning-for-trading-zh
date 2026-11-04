"""对持有至到期的卖出跨式组合策略执行每日按市值计价回测。

这是 sp500_options 中 ``ret_to_expiry`` 的正式回测路径。``backtest_runner.run_backtest``
分派器将七个案例研究路由到 ``_run_engine``（ml4t-backtest 的 ``Engine`` 路径），一个路由到
``_run_vectorized``（``us_firm_characteristics``，在再平衡日期上计算 weights × y_true），
本模块的唯一专用实现则路由到 ``_run_htm_daily_mtm``。两个通用路径都无法表达带每日 delta
对冲的重叠批次组合：``_run_vectorized`` 对每个标的在每个再平衡日期仅有一个 P&L，
而 ``_run_engine`` 不具备固定到期日、且预先计算好 delta 路径的期权链工具概念。

``config/setup.yaml`` 中声明的策略：

- 在每个周五周的最后一个可用交易时段，按 ``y_score``（由 ``ret_to_expiry`` 训练的模型给出）
  对标普 500 成分股排序，并选取 top-K = 20。
- 对这 20 个标的分别卖出一个 ATM 跨式组合（约 30 天 DTE，行权价 ≈ 现货价格）。
- 此后每个交易日直到到期，都使用标的股票进行 delta 对冲：若跨式组合的 |net delta| 超过
  ``delta_threshold``，则交易股票份额，将 net delta 推回至零附近。
- 让跨式组合在到期时以现金结算（不在市场中退出 → 无退出侧买卖价差）。若某合约的报价历史
  在到期日之前结束，它就无法到达该结算环节，而会按最后一次报价的卖价买回。
- 所计交易成本包括：两条期权腿的入场买卖价差、两条期权腿按合约收取的佣金、每次对冲再平衡时的
  对冲价差和每股佣金，以及对买回而非结算的合约收取的退出期权买卖价差和佣金。

资本模型：入场频率为每周五一次，但每个批次持有约 30 天，因此稳定状态下同时有 5 个批次处于开放状态。
每个批次按 ``1/n_roll`` 的资本比例配置，使整个组合保持满仓。

输入：
- ``labels/contract_returns.parquet``：每个 (feature_date, symbol, strike,
  expiration) 对应一行，包含入场时的 call/put 中间价、买价、卖价和到期日。
- 原始每日期权链位于 ``data/equities/market/sp500/options_straddles_raw/year=YYYY.parquet``，
  用于跟踪至到期的同一合约报价、delta、标的价格和结算输入。这是随读者版分发的精简数据集，
  是保留生命周期的超集，包含 ATM 区间候选筛选器
  （DTE 25-35、|delta| 0.35-0.65、IV 已收敛、bid >= 0.01、相对价差 <= 0.30）选中的所有合约，
  并保留每份合约从首次挂牌到到期的每个每日观测值。回测结果与使用完整、未切片的 AlgoSeek
  交付数据运行所得结果逐字节一致。

输出：每日组合收益 Series 和指标 dict，返回给 ``backtest_runner``；它以与其他回测完全相同的方式
处理注册表写入。
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

CASE_STUDY_ID = "sp500_options"
TOP_K_DEFAULT = 20
N_ROLL_DEFAULT = 5  # 5 个并行批次（每周入场 × 约 30 天 DTE）
DELTA_THRESHOLD_DEFAULT = 0.10  # setup.yaml 中的 hedging_protocol.delta_threshold

# 成本默认值来自 setup.yaml.costs。每条期权腿的入场价差使用 contract_returns 中的实际买卖价；
# 这里只提供备用值。未来的经纪商选择 API 将允许读者在需要真实的单笔交易成本下限时，选择具体经纪商方案；
# 此处不会将该方案作为默认值强制启用。
HEDGE_SPREAD_BPS_DEFAULT = 0.5  # 对冲交易名义金额的 0.5 bps
EQUITY_COMMISSION_PER_SHARE_DEFAULT = 0.0035  # 美元/股，IBKR Pro Tiered 最高档
OPTION_COMMISSION_PER_CONTRACT_DEFAULT = 1.00  # 美元/合约，含交易所、清算和监管费用
OPTION_CONTRACT_MULTIPLIER_DEFAULT = 100


#: 借用的到期收盘价与合约自身最后一次计价时段的标的价格相差多远时，才将两者视为属于不同报价机制。
#: 拆股会按拆股比例改变标的价格，而挂牌行权价不会随之调整，因此一拆二会得到 0.50，一拆四会得到 0.25——
#: 都远在此范围之外；这些缺口通常跨越两周，其间普通市场变动则会远在范围之内。此区间有意设得较宽：
#: 用途是区分公司行动和市场变动，而不是为市场变动设定上限。
SPLIT_GUARD_LOW: float = 0.7
SPLIT_GUARD_HIGH: float = 1.4


def option_accounting_parameters(signal: dict[str, Any]) -> dict[str, Any]:
    """解析专用期权引擎中所有会影响身份标识的输入。"""
    import yaml

    from utils.paths import get_case_study_dir

    setup_path = get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    costs = setup["costs"]["components"]
    exit_at_max_days = signal.get("exit_at_max_days")
    if exit_at_max_days is not None:
        exit_at_max_days = int(exit_at_max_days)
        if exit_at_max_days < 1:
            raise ValueError("exit_at_max_days must be positive")
    n_roll = int(signal.get("n_roll", N_ROLL_DEFAULT))
    if n_roll < 1:
        raise ValueError("n_roll must be positive")
    option_spread_fraction = float(signal.get("option_spread_fraction", 1.0))
    if not 0 <= option_spread_fraction <= 1:
        raise ValueError("option_spread_fraction must be between zero and one")
    delta_threshold = float(setup["hedging_protocol"]["delta_threshold"])
    if delta_threshold < 0:
        raise ValueError("delta_threshold cannot be negative")
    return {
        # 版本 2，而非 1。若借用的到期收盘价属于不同报价机制，现在会走清算路径，而不是用修订后的标的价格
        # 按挂牌行权价结算；这会改变入账收益。在版本 1 中，该变化不会反映在身份标识中：保护条件加入前完成的
        # 运行会得到相同哈希并从注册表返回，因此修正后的引擎仍返回修正前的数值。出于同一原因，阈值区间也
        # 纳入身份标识——移动区间就会改变结果。
        "schema_version": 2,
        "settlement_regime_guard": "borrowed_expiration_close_within_split_guard_band",
        "settlement_regime_guard_low": SPLIT_GUARD_LOW,
        "settlement_regime_guard_high": SPLIT_GUARD_HIGH,
        "n_roll": n_roll,
        "portfolio_sizing": "equal_premium_within_cohort_and_fixed_cohort_fraction",
        "delta_hedge": True,
        "delta_threshold": delta_threshold,
        "hedge_spread_bps": float(costs["hedge_spread"]["estimate_bps_of_notional"]),
        "equity_commission_per_share": float(costs["commission"]["equity_per_share"]),
        "option_commission_per_contract": float(costs["commission"]["option_per_contract"]),
        "option_contract_multiplier": OPTION_CONTRACT_MULTIPLIER_DEFAULT,
        "option_spread_fraction": option_spread_fraction,
        "exit_at_max_days": exit_at_max_days,
        "entry_quote": "bid_for_short_call_and_put",
        "daily_mark": "paired_midpoint",
        # 两种行为，因此使用两个名称。持有至到期的头寸按内在价值现金结算；若公司行动导致合约从报价链中移除，
        # 则按链上最后一次记录的标记价格买回。若只声明第一种行为，就会把两种行为放在同一身份标识下，
        # 使回测哈希失去含义。
        "settlement": (
            "cash_intrinsic_at_expiration"
            if exit_at_max_days is None
            else "ask_for_buy_to_close_at_holding_limit"
        ),
        "delisted_contract_exit": "ask_for_buy_to_close_on_first_unquoted_session_at_prior_mark",
        "hedge_liquidation": "final_observation_close",
    }


def option_data_paths() -> tuple[Path, Path]:
    """解析规范期权制品和原始生命周期数据根目录。"""
    from utils import ML4T_DATA_PATH
    from utils.paths import get_case_study_dir

    labels_dir = get_case_study_dir(CASE_STUDY_ID) / "labels"
    raw_options_dir = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"
    if not (labels_dir / "contract_returns.parquet").is_file():
        raise FileNotFoundError("sp500_options contract_returns.parquet is missing")
    if not raw_options_dir.is_dir():
        raise FileNotFoundError(f"raw option lifecycle directory is missing: {raw_options_dir}")
    return labels_dir, raw_options_dir


@lru_cache(maxsize=64)
def _file_sha256(path_string: str, size: int, modified_ns: int) -> str:
    del size, modified_ns
    digest = hashlib.sha256()
    with Path(path_string).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_file(path: Path) -> str:
    stat = path.stat()
    return _file_sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def option_contract_source_identity(labels_dir: Path) -> str:
    """返回准确的合约选择制品身份标识。"""
    contract_returns = labels_dir / "contract_returns.parquet"
    if not contract_returns.is_file():
        raise FileNotFoundError(f"option contract artifact is missing: {contract_returns}")
    return _digest_file(contract_returns)


def option_source_identity(labels_dir: Path, raw_options_dir: Path) -> dict[str, Any]:
    """将专用引擎绑定到准确的合约文件和生命周期文件。"""
    raw_files = sorted(raw_options_dir.glob("year=*.parquet"))
    if not raw_files:
        raise FileNotFoundError(f"raw option lifecycle directory is empty: {raw_options_dir}")
    return {
        "contract_returns": option_contract_source_identity(labels_dir),
        "raw_lifecycle": {path.name: _digest_file(path) for path in raw_files},
    }


def raw_lifecycle_identity(raw_options_dir: Path) -> str:
    """按回测身份记录方式，为原始生命周期文件生成摘要。"""
    from case_studies.utils.registry import canonical_json, compute_hash

    raw_files = sorted(raw_options_dir.glob("year=*.parquet"))
    if not raw_files:
        raise FileNotFoundError(f"raw option lifecycle directory is empty: {raw_options_dir}")
    return compute_hash(canonical_json({path.name: _digest_file(path) for path in raw_files}))


_PRIMED_LIFECYCLE: dict[str, pl.DataFrame] = {}


def prime_option_lifecycle(cohorts: pl.DataFrame, raw_options_dir: Path) -> str:
    """为一次包含多个请求的运行加载一次生命周期数据，并以读取它的文件为键。

    若一次运行要针对同一决策集回测数百种变体，就应只读取一次期权链。显而易见的做法是先加载数据帧，
    再将它传给每个请求，但这并不可取：请求必须信任一个自己没有生成的数据帧。请求内部没有任何检查
    能弥补这一点。将数据帧与同一调用方提供的源字典比较，只是在核对盒子上的标签。与决策进行比较，
    能发现不相关的数据帧，却发现不了过期的数据帧；过期帧的入场报价不变，但后续报价、delta 和
    结算行已经变化。数据帧自身的摘要也不能纳入身份标识，因为请求规划时就已固定身份标识，
    而此时数据帧尚不存在。

    因此，不传递数据帧。加载器读取原始文件，只对这些文件生成摘要，并将据此构造的数据存放在该摘要下。
    请求查找自己声明的摘要，只能获得这些文件对应的数据帧，或什么都得不到；调用方传入任何内容，
    都不能让它得到其他数据。
    """
    key = raw_lifecycle_identity(raw_options_dir)
    frame = _load_option_lifecycle(cohorts, raw_options_dir)
    if raw_lifecycle_identity(raw_options_dir) != key:
        raise RuntimeError("the raw option lifecycle files changed while they were being read")
    _PRIMED_LIFECYCLE.clear()
    _PRIMED_LIFECYCLE[key] = frame
    return key


def primed_option_lifecycle(identity: str | None) -> pl.DataFrame | None:
    """返回这些确切原始文件的预加载生命周期数据；若未预加载则返回 None，由规范加载器读取。"""
    if identity is None:
        return None
    return _PRIMED_LIFECYCLE.get(identity)


def _quote_is_ordered() -> pl.Expr:
    """在所有用于跨式组合计价的报价中，卖价都必须大于或等于买价。

    到期交易时段例外。跨式组合会在该时段按其两条腿的内在价值现金结算，内在价值根据标的价格和行权价计算；
    :func:`_load_option_lifecycle` 会将两条腿的中间价都覆盖为该数值，因此不会读取供应商当日收盘时的买价和卖价。
    若要求这些买卖报价也保持有序，就会因一个不影响任何核算数值的报价而拒绝该决策。

    ``_defective_lifecycle_contracts`` 在统计仅有一条腿报价的时段时也采用相同例外，原因相同。此处原先
    漏掉了该例外，因此 COST 295（到期日为 2020-01-03；其看涨期权最后一个时段收盘时买价为 0.02、卖价为 0.01）
    这一交叉报价出现在 2050 万行中的一行，导致配对时段计数未通过，并使整个回测在以下错误处中止：
    "1 of 1711 selected option decisions have no complete paired lifecycle"。核算实际读取价格的每个时段仍会接受检查。
    """
    return (pl.col("ask") >= pl.col("bid")) | (pl.col("date") == pl.col("expiration"))


def _price_end_of_session_quotes(chain: pl.DataFrame) -> pl.DataFrame:
    """当卖价有报价而买价为空时，将买价视为零。

    报价链包含 AlgoSeek 的收盘报价：``LastBidPrice``、``LastAskPrice`` 和 ``LastMidPrice``。卖价为正而买价为空，
    并非缺少观测值，而是该交易时段结束时有卖盘、没有买盘；这会发生在没有人愿意支付的期权上。由于没有双边报价
    可计算中间价，供应商不会填写中间价。验证窗口的 2050 万行中有 9,140 行属于这种情况，且集中在到期前的最后几
    个交易时段。

    将它们视为缺失值，并非对本策略无影响的简化。卖出跨式组合的一条腿恰好会在标的价格相对行权价移动到足以使其
    一文不值时失去买价；同一变动会让另一条腿变得昂贵。筛掉这些时段，就会剔除亏损决策，之后计算的每项表现数字
    都只基于幸存样本。

    因此，买价设为零，中间价设为卖价的一半；这与对报价实际覆盖区间采用的中点惯例一致。

    供应商完全没有报价的期权腿保持原样。它价外时，很容易把它称为一文不值，但这里没有证据支持这一判断：窗口内
    1,705 行完全没有报价的记录中，链对每一行都填写了恰好 0.0 的 delta，其中也包括明显并非一文不值的记录。因此，
    delta 是填充值而非测量值，不能作为论据。某条腿没有报价时，该时段就无法为头寸计价；:func:`_load_option_lifecycle`
    会在当天不重新计价，而不是为它编造价格。如果之后始终没有报价，则在首次无报价时段按照前一时段沿用的标记价格
    记账平仓。

    ``_source_quoted`` 记录供应商原始写入的内容，之后才由此规则改写。某个时段能否计价是源数据本身的事实；若从已
    定价的数据帧中读取这一信息，就会使它变成此函数处理结果的事实。
    """
    unquoted = pl.col("bid").is_null() & pl.col("ask").is_null() & pl.col("mid_price").is_null()
    return chain.with_columns(
        _source_quoted=~unquoted,
        bid=pl.when(pl.col("bid").is_null() & pl.col("ask").is_not_null())
        .then(pl.lit(0.0))
        .otherwise(pl.col("bid")),
        mid_price=pl.when(
            pl.col("mid_price").is_null() & pl.col("bid").is_null() & pl.col("ask").is_not_null()
        )
        .then(pl.col("ask") / 2.0)
        .otherwise(pl.col("mid_price")),
    )


def _defective_lifecycle_contracts(
    contract_returns: pl.DataFrame,
    raw_options_dir: Path,
) -> pl.DataFrame:
    """返回其配对生命周期与报价链自身记录相矛盾的入场合约。

    此函数读取从入场到到期的报价，因此每个输入日期都晚于它所属的决策日期。应将它用于已选样本，检查引擎即将
    用于核算的数据；若将它应用于候选总体，就会使用当时尚不存在的数据来决定决策时的股票池。

    它只报告数据缺陷，不报告样本不足。供应商停止报价的合约不属于缺陷，不能因此从选择中删除：否则就会让实际
    组合取决于入场时无人知晓的公司行动，丢弃该头寸此前获得的损益，并把缺失权重分给恰好存续下来的标的。
    :func:`_load_option_lifecycle` 会改为在首次无报价时段，按照前一时段的标记价格记账清算。
    """
    if contract_returns.is_empty():
        return contract_returns
    candidate_keys = ["feature_date", "symbol", "strike", "expiration", "entry_date"]
    if contract_returns.n_unique(candidate_keys) != contract_returns.height:
        raise ValueError("candidate option contracts are not unique by decision and entry keys")
    candidates = contract_returns.with_row_index("_candidate_id")
    entry_min = candidates["entry_date"].min()
    exp_max = candidates["expiration"].max()
    if not isinstance(entry_min, (date, datetime)) or not isinstance(exp_max, (date, datetime)):
        raise TypeError("candidate option entry and expiration columns must contain dates")

    contracts = candidates.select("symbol", "strike", "expiration").unique()
    symbols = candidates.get_column("symbol").unique().to_list()
    raw_parts = []
    calendars = []
    for year in range(entry_min.year, exp_max.year + 1):
        parquet_path = raw_options_dir / f"year={year}.parquet"
        if not parquet_path.exists():
            continue
        raw = pl.scan_parquet(parquet_path)
        in_window = pl.col("date").is_between(entry_min, exp_max, closed="both")
        raw_parts.append(
            raw.select(
                "date",
                "symbol",
                "strike",
                "expiration",
                "call_put",
                "mid_price",
                "bid",
                "ask",
                "delta",
                "underlying_price",
            )
            .filter(pl.col("symbol").is_in(symbols) & in_window)
            .join(contracts.lazy(), on=["symbol", "strike", "expiration"], how="semi")
            .collect()
        )
        calendars.append(raw.select("date").filter(in_window).unique().collect())
    if not raw_parts or not calendars:
        raise FileNotFoundError(f"No raw option data in {raw_options_dir}")

    raw_lookup = _price_end_of_session_quotes(pl.concat(raw_parts))
    calendar = pl.concat(calendars).unique().sort("date").with_row_index("_session")
    bounds = (
        candidates.join(
            calendar.rename({"date": "entry_date", "_session": "_entry_session"}),
            on="entry_date",
            how="left",
        )
        .join(
            calendar.rename({"date": "expiration", "_session": "_expiry_session"}),
            on="expiration",
            how="left",
        )
        .with_columns(
            (pl.col("_expiry_session") - pl.col("_entry_session") + 1).alias("_expected_dates")
        )
    )

    required_values = ["mid_price", "bid", "ask", "delta", "underlying_price"]
    valid = raw_lookup.filter(
        ~pl.any_horizontal(
            [
                pl.col(column).is_null() | ~pl.col(column).cast(pl.Float64).is_finite()
                for column in required_values
            ]
        )
        & (pl.col("mid_price") >= 0)
        & (pl.col("bid") >= 0)
        & _quote_is_ordered()
        & (pl.col("underlying_price") > 0)
    )
    join_keys = ["date", "symbol", "strike", "expiration"]
    calls = valid.filter(pl.col("call_put") == "C").select(
        *join_keys,
        pl.col("mid_price").alias("_raw_call_mid"),
        pl.col("underlying_price").alias("_call_underlying"),
    )
    puts = valid.filter(pl.col("call_put") == "P").select(
        *join_keys,
        pl.col("mid_price").alias("_raw_put_mid"),
        pl.col("underlying_price").alias("_put_underlying"),
    )
    paired = calls.join(puts, on=join_keys, how="inner").filter(
        (pl.col("_call_underlying") - pl.col("_put_underlying")).abs() <= 1e-10
    )

    contract_join = ["symbol", "strike", "expiration"]
    # 供应商在一个时段为两条腿中的几条提供了报价。若两条腿都未报价，无论是链中没有这两条腿，还是两条腿的
    # 所有价格都为空，该时段都无法为头寸计价。若只有一条腿有报价，说明报价链仍保留该合约，但缺失了一条腿，
    # 这属于缺陷。这个区分依据源数据中记录的内容，而非通过验证后保留下来的内容，这样上面的定价规则就不会把
    # 一个无人报价的时段变成看似只有一条腿有报价的时段。
    quoted_legs = (
        bounds.select("_candidate_id", "entry_date", *contract_join)
        .join(
            raw_lookup.select("date", *contract_join, "_source_quoted"),
            on=contract_join,
            how="left",
        )
        .filter(pl.col("date").is_between(pl.col("entry_date"), pl.col("expiration")))
        .group_by("_candidate_id", "expiration", "date")
        .agg(
            pl.len().alias("_legs_on_date"),
            pl.col("_source_quoted").sum().alias("_quoted_on_date"),
        )
        .group_by("_candidate_id")
        .agg(
            # 到期时段不计入单腿报价次数。跨式组合会在该时段按两条腿的内在价值进行现金结算，内在价值由标的价格和
            # 行权价计算；报价中间价会被丢弃而不会使用。因此，若报价链在该时段停止记录某条腿，该腿就是一文不值的
            # 那条腿；缺少这条报价并不能说明合约是否仍然有效。
            ((pl.col("_legs_on_date") == 1) & (pl.col("date") < pl.col("expiration")))
            .sum()
            .alias("_one_leg_dates"),
            (pl.col("_quoted_on_date") == 2).sum().alias("_fully_quoted_dates"),
        )
    )
    observed_pairs = (
        bounds.select(
            "_candidate_id",
            "entry_date",
            "entry_call_mid",
            "entry_put_mid",
            *contract_join,
        )
        .join(paired, on=contract_join, how="left")
        .filter(pl.col("date").is_between(pl.col("entry_date"), pl.col("expiration")))
        .group_by("_candidate_id")
        .agg(
            pl.len().alias("_observed_dates"),
            pl.col("date").max().alias("_last_paired_date"),
            (
                (pl.col("date") == pl.col("entry_date"))
                & ((pl.col("_raw_call_mid") - pl.col("entry_call_mid")).abs() <= 1e-10)
                & ((pl.col("_raw_put_mid") - pl.col("entry_put_mid")).abs() <= 1e-10)
            )
            .any()
            .alias("_entry_matches"),
        )
    )
    judged = (
        bounds.join(quoted_legs, on="_candidate_id", how="left")
        .join(observed_pairs, on="_candidate_id", how="left")
        .filter(pl.col("_expected_dates").is_not_null() & (pl.col("_expected_dates") > 0))
    )
    # 供应商对两条腿都有报价的每个时段，都必须得到有效配对。若两条腿都有报价但配对未通过验证——价格不是有限值、
    # 卖价低于买价、两条腿对应的标的价格不同——这属于数据缺陷并会引发异常。若报价链为其中一条腿保留了行，
    # 而另一条腿完全没有行，也同样如此：这说明链中仍保留该合约，但缺失了一条腿。
    #
    # 若某条腿的行确实存在，但买价和卖价都没有，则属于另一种情况，并非缺陷。
    # 这是某个时段没有人愿意交易的腿：标的离执行价较远后，跨式组合另一侧会出现这种情况。示例：KEYS 67.5、到期日
    # 2019-02-15 的合约有一时段 call 报价为 9.45，而 put 的买价、卖价均为空，delta 为零；在前后两个时段，
    # 该 put 都有 0.05 的报价。跨式组合需要两条腿才能计价，因此该时段无法为头寸计价，与报价链两条腿都没有报价的
    # 时段相同。这两种情况都不会触发拒绝：
    # 若报价之后恢复，`_load_option_lifecycle` 会在该无报价时段不为头寸重新计价；若标的永久离开报价链，则在该时段清算头寸。
    defective = (
        (pl.col("_one_leg_dates").fill_null(0) > 0)
        | (pl.col("_observed_dates").fill_null(0) != pl.col("_fully_quoted_dates").fill_null(0))
        | ~pl.col("_entry_matches").fill_null(False)
    )
    judged = judged.with_columns(_defective=defective.fill_null(True))
    return (
        candidates.join(
            judged.filter(pl.col("_defective")).select("_candidate_id"),
            on="_candidate_id",
            how="semi",
        )
        .drop("_candidate_id")
        .sort("feature_date", "symbol")
    )


def _select_cohorts(
    predictions: pl.DataFrame,
    contract_returns: pl.DataFrame,
    *,
    method: str = "equal_weight_top_k",
    top_k: int = TOP_K_DEFAULT,
    percentile: float = 90.0,
    raw_options_dir: Path | None = None,
) -> pl.DataFrame:
    """在每个每周决策日按入场方式选择标的，并附上行权价、到期日、入场报价和批次内权重。

    支持的方法与向量化信号分派器（``case_studies.utils.signals.build_target_weights_from_config``）一致：

    - ``equal_weight_top_k``：按 y_score 选取 top-K，批次内等权。
    - ``score_weighted_top_k``：按 y_score 选取 top-K，批次内按正分数比例分配权重（负分数截为 0；若全为非正数，
      则退回等权）。
    - ``cross_sectional_percentile``：逐日保留 y_score 高于第 p 个百分位数的标的，批次内等权。

    返回的每个 (cohort, symbol) 对应一行，其中 ``weight`` 列在每个 ``timestamp``（批次）内合计为 1.0。
    """
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    pred = predictions.with_columns(pl.col("timestamp").cast(pl.Date).alias("date"))
    weekly_dates = resolve_rebalance_timestamps(
        pred["date"].unique().sort(),
        "weekly_friday",
    )
    pred = pred.filter(pl.col("date").is_in(weekly_dates.implode()))

    cr = contract_returns.select(
        pl.col("feature_date").alias("timestamp"),
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
    )
    if cr.n_unique(["timestamp", "symbol"]) != cr.height:
        raise ValueError("contract-return rows are not unique by decision timestamp and symbol")
    # 决策日已知的信息：链中会为该标的列出一个合约。`entry_date` 是决策日之后的交易时段，入场报价在该时段读取，
    # 因此不能让缺失报价决定哪些标的可参与排序——否则会剔除得分较高的标的，并在没有任何说明的情况下将名额
    # 转给次高者。下面改为在选中的样本上检查这些列。
    decision_time_keys = ("strike", "expiration")
    entry_values = (
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
    )
    eligible = cr.filter(
        ~pl.any_horizontal([pl.col(column).is_null() for column in decision_time_keys])
    )
    pred = pred.join(
        eligible.select(pl.col("timestamp").alias("date"), "symbol"),
        on=["date", "symbol"],
        how="semi",
    )

    if method == "cross_sectional_percentile":
        q = max(0.0, min(100.0, float(percentile))) / 100.0
        ranked = (
            pred.with_columns(
                _threshold=pl.col("y_score").quantile(q).over("date"),
            )
            .filter(pl.col("y_score") >= pl.col("_threshold"))
            .select([pl.col("date").alias("timestamp"), "symbol", "y_score"])
        )
    elif method in ("equal_weight_top_k", "score_weighted_top_k"):
        ranked = (
            pred.with_columns(
                pl.col("y_score").rank("ordinal", descending=True).over("date").alias("_rank"),
            )
            .filter(pl.col("_rank") <= int(top_k))
            .select([pl.col("date").alias("timestamp"), "symbol", "y_score"])
        )
    else:
        raise ValueError(
            f"Unknown entry method for HTM: {method!r}. Supported: "
            f"equal_weight_top_k, score_weighted_top_k, cross_sectional_percentile."
        )

    # `pred` 已限制为 `cr` 中有合约的标的；`cr` 对每个 (timestamp, symbol) 只有一行，因此此连接会保留每个排序行。
    cohorts = ranked.join(cr, on=["timestamp", "symbol"], how="inner")
    incomplete = cohorts.filter(
        pl.any_horizontal([pl.col(column).is_null() for column in entry_values])
    )
    if not incomplete.is_empty():
        raise ValueError(
            f"{incomplete.height} of {cohorts.height} selected option decisions have no complete "
            f"entry quote on the session after the decision "
            f"(first: {incomplete.select('timestamp', 'symbol').head(5).to_dicts()})"
        )
    if raw_options_dir is not None:
    # 完整性只在已选样本上检查，不在可选总体上检查。筛选会读取从入场到到期的报价；若将其应用于候选总体，
    # 决策日之后才出现的数据缺口就会决定模型当日可以对哪些标的排序。
        defective = _defective_lifecycle_contracts(
            cohorts.rename({"timestamp": "feature_date"}), raw_options_dir
        )
        if not defective.is_empty():
            raise ValueError(
                f"{defective.height} of {cohorts.height} selected option decisions have no "
                f"complete paired lifecycle from entry through expiration "
                f"(first: {defective.select('feature_date', 'symbol').head(5).to_dicts()})"
            )
    if method == "score_weighted_top_k":
        cohorts = _score_proportional_weights(cohorts)
    else:
        cohorts = (
            cohorts.with_columns(
                _n=pl.len().over("timestamp"),
            )
            .with_columns(
                weight=1.0 / pl.col("_n").cast(pl.Float64),
            )
            .drop("_n")
        )

    return cohorts


def _load_option_lifecycle(
    cohorts: pl.DataFrame,
    raw_options_dir: Path,
) -> pl.DataFrame:
    """加载配对期权报价、delta，以及直至到期的明确现金结算数据。"""
    contracts = cohorts.select(["symbol", "strike", "expiration"]).unique()
    entry_min = cohorts["entry_date"].min()
    exp_max = cohorts["expiration"].max()
    if not isinstance(entry_min, (date, datetime)) or not isinstance(exp_max, (date, datetime)):
        raise TypeError("option cohort entry and expiration columns must contain dates")
    years = list(range(entry_min.year, exp_max.year + 1))
    parts = []
    calendars = []
    underlyings = []
    symbols = cohorts.get_column("symbol").unique().to_list()
    for year in years:
        parquet_path = raw_options_dir / f"year={year}.parquet"
        if not parquet_path.exists():
            continue
        raw = pl.scan_parquet(parquet_path)
        selected = (
            raw.select(
                [
                    "date",
                    "symbol",
                    "strike",
                    "expiration",
                    "call_put",
                    "mid_price",
                    "bid",
                    "ask",
                    "delta",
                    "underlying_price",
                ]
            )
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .join(contracts.lazy(), on=["symbol", "strike", "expiration"], how="semi")
            .collect()
        )
        calendar = (
            raw.select("date")
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .unique()
            .collect()
        )
    # 按 (date, symbol) 读取标的收盘价，遍历该标的的所有合约，而不只读取已选合约。清算时段按定义就是所选合约
    # 没有报价的时段，因此无法从该合约的行中取得平掉保留对冲头寸所需的股票价格；但同一标的的其他合约仍可能有
    # 该价格，而且报价链会为这些合约写入相同的 underlying_price。
        underlyings.append(
            raw.select(["date", "symbol", "underlying_price"])
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .filter(pl.col("underlying_price") > 0)
            .unique(subset=["date", "symbol"])
            .collect()
        )
        parts.append(selected)
        calendars.append(calendar)
    if not parts:
        raise FileNotFoundError(f"No raw option data in {raw_options_dir}")
    raw_lookup = _price_end_of_session_quotes(pl.concat(parts))
    key_columns = ["date", "symbol", "strike", "expiration", "call_put"]
    if raw_lookup.n_unique(key_columns) != raw_lookup.height:
        raise ValueError("raw option lifecycle contains duplicate contract-leg dates")
    # 只验证供应商实际提供报价的行。
    #
    # `_price_end_of_session_quotes` 有意将完全未报价的腿留为空值：它的 bid、ask 和 mid 都缺失，因为链上原本没有报价，
    # 而非报价后来丢失。若检查这些行的空值，就会拒绝本函数其余逻辑专门处理的情形——该时段不为头寸标记价格，
    # 或该时段触发清算——并会在运行那些逻辑前就拒绝。验证窗口中有 1,705 行此类记录，因此规范运行会遇到它，
    # 并非边缘案例。测试没有发现此问题，因为它们通过删除行来模拟供应商停止报价；缺失行和空值行从这里开始会走不同路径。
    quoted = raw_lookup.filter(pl.col("_source_quoted"))
    required_values = ["mid_price", "bid", "ask", "delta", "underlying_price"]
    invalid = quoted.filter(
        pl.any_horizontal(
            [
                pl.col(column).is_null() | ~pl.col(column).cast(pl.Float64).is_finite()
                for column in required_values
            ]
        )
        | (pl.col("mid_price") < 0)
        | (pl.col("bid") < 0)
        | ~_quote_is_ordered()
        | (pl.col("underlying_price") <= 0)
    )
    if not invalid.is_empty():
        raise ValueError(f"raw option lifecycle contains {invalid.height} invalid quote rows")
    calls = quoted.filter(pl.col("call_put") == "C").select(
        [
            "date",
            "symbol",
            "strike",
            "expiration",
            pl.col("mid_price").alias("call_mid"),
            pl.col("bid").alias("call_bid"),
            pl.col("ask").alias("call_ask"),
            pl.col("delta").alias("call_delta"),
            "underlying_price",
        ]
    )
    puts = quoted.filter(pl.col("call_put") == "P").select(
        [
            "date",
            "symbol",
            "strike",
            "expiration",
            pl.col("mid_price").alias("put_mid"),
            pl.col("bid").alias("put_bid"),
            pl.col("ask").alias("put_ask"),
            pl.col("delta").alias("put_delta"),
            pl.col("underlying_price").alias("put_underlying_price"),
        ]
    )
    paired = calls.join(puts, on=["date", "symbol", "strike", "expiration"], how="inner")
    if paired.filter(
        (pl.col("underlying_price") - pl.col("put_underlying_price")).abs() > 1e-10
    ).height:
        raise ValueError("call and put rows disagree on the underlying settlement price")

    # 头寸何时结束，以及它结束的两种方式，并不是同一件事。
    #
    # 通常头寸在到期时结束，跨式组合按两条腿的内在价值现金结算。内在价值只需要标的价格和行权价，而且任一条腿
    # 都带有标的价格，因此结算行取自报价链仍有报价的任一条腿，而非要求两条腿配对。到期日是已知日期，因此此时
    # 按内在价值计价不涉及未来信息——而且只有在这个时点，内在价值才是正确的标记价格。
    #
    # 公司行动调整了合约后，合约会在到期前停止报价；头寸继续持有的调整后行权价不在此报价链中。持有人无法在
    # 当天判断哪个时段是最后一个有报价的时段；只有在首个没有报价的时段到来时才能发现。因此，退出会记在该时段，
    # 以之前时段沿用的标记价格为基础，并按实际交易方向穿越到对应一侧。若改记在最后一个有报价的时段，退出日期就
    # 是事后确定的：无论按当时中间价计价（完全不穿越价差），还是按当时卖价成交（合约仍有报价时，持有人没有理由
    # 以该价格成交），都是如此。
    #
    # 此后，所得款项成为现金。`_aggregate_portfolio` 按固定的 `n_roll` 作除数，而不是按仍存续的头寸数量计算，
    # 因此，某合约停止出现后，在持有期剩余时间内，它所占权重的收益贡献为零——这就是持有现金的含义。再输出行
    # 说明这一点会重复表达；重新分配存续头寸的权重则完全是另一回事。
    # 到期前，如果报价链为一条腿保留了行、另一条腿完全没有行，这属于缺陷而不是头寸结束。下游看起来会像一个链上
    # 两条腿都没有报价的时段——两种情况都不会生成配对行——但它们对数据的含义不同：链上什么都没有，表示合约已
    # 不再被追踪；链上仍有一条腿的行，则表示合约仍在链中、但缺少另一条腿。若将后一种情况读作终止，就会让只记
    # 了一半的时段提前结束头寸，并据此记账清算。
    #
    # 计数依据是报价链保留的行，而不是有报价的行。某条腿的行存在，但买价和卖价都为空，表示该腿在该时段无人愿意
    # 交易，而非该腿已从报价链中删除；由于跨式组合需要两条腿才能计价，该时段只是不为它标记价格。若改为统计有报
    # 价的腿数，就会使一项包含 1,923 个决策的运行中止：标的为 KEYS 67.5、到期日为 2019-02-15 的合约，其深度
    # 价外看跌期权只在一个时段失去市场，并在前后时段均报出 0.05。
    #
    # 到期时段按规则 2 所述原因予以豁免：结算依据是内在价值，因此报价链在该时段移除的腿就是一文不值的那条腿，
    # 它的缺失不能说明合约本身的状态。
    entry_window = cohorts.group_by(["symbol", "strike", "expiration"]).agg(
        pl.col("entry_date").min().alias("_held_from")
    )
    one_legged = (
        raw_lookup.group_by(["date", "symbol", "strike", "expiration"])
        .len(name="_legs")
        .join(entry_window, on=["symbol", "strike", "expiration"], how="inner")
        .filter(
            (pl.col("_legs") == 1)
            & (pl.col("date") >= pl.col("_held_from"))
            & (pl.col("date") < pl.col("expiration"))
        )
    )
    if not one_legged.is_empty():
        raise ValueError(
            f"raw option lifecycle is missing {one_legged.height} contract-leg dates "
            f"(first: {one_legged.select('date', 'symbol').head(5).to_dicts()})"
        )

    quote_columns = [
        "date",
        "symbol",
        "strike",
        "expiration",
        "call_mid",
        "call_bid",
        "call_ask",
        "call_delta",
        "put_mid",
        "put_bid",
        "put_ask",
        "put_delta",
        "underlying_price",
    ]
    marked = (
        paired.filter(pl.col("date") < pl.col("expiration"))
        .select(quote_columns)
        .with_columns(cash_settled=pl.lit(False), liquidated=pl.lit(False))
    )

    contract_keys = ["symbol", "strike", "expiration"]
    underlying_panel = (
        pl.concat(underlyings)
        .unique(subset=["date", "symbol"])
        .filter(pl.col("underlying_price").is_not_null())
        if underlyings
        else pl.DataFrame(
            schema={
                "date": paired.schema["date"],
                "symbol": pl.Utf8,
                "underlying_price": pl.Float64,
            }
        )
    )

    at_expiry = quoted.filter(pl.col("date") == pl.col("expiration"))
    expiry_underlying = at_expiry.group_by(contract_keys).agg(
        pl.col("underlying_price").min().alias("_underlying_low"),
        pl.col("underlying_price").max().alias("_underlying_high"),
    )
    if expiry_underlying.filter(
        (pl.col("_underlying_high") - pl.col("_underlying_low")).abs() > 1e-10
    ).height:
        raise ValueError("option legs disagree on the underlying settlement price at expiration")
    # 头寸如何结束，以及两种结束方式为何如此区分。
    #
    # 持有至到期的跨式组合按两条腿的内在价值结算，该价值取决于标的收盘价和行权价。计算该数值不需要任何一条腿
    # 有报价，因此结算价格取自该标的上能够提供到期收盘价的任一合约——若持有合约仍有报价就用它，否则使用同一
    # 标的的其他合约。若到期时段没有报价，另一种方式是下面的清算：按前一时段的期权标记价格记账退出。该标记在
    # 头寸经历价格变动之前确定，而且是无法成交的价格；只要存在收盘价，它在两种结果中都是较差者。
    #
    # 区分两种结束方式的依据是标的是否仍在链中，而非合约是否仍有报价：
    #
    #   - 该标的在到期时段仍有收盘价。头寸持有至到期，并按内在价值结算。这是对“内部缺口”的解释——无人报价的时段
    #     表示头寸无法在该时段计价，而非头寸结束——并将该解释延伸到持续至到期的缺口。若卖出跨式组合的两条腿都停
    #     止报价，就无法买回，因为没有市场可供买回。因此头寸继续持有。
    #   - 到期时段前，该标的已从链中消失。没有任何可观测数据能为该头寸定价，因此按照跨式组合生命周期规则第 3 条，
    #     在首次无报价的时段按报价链保留的最后标记价格清算。该标记价格同样不可执行，所以此分支范围很窄：只处理
    #     退市情况；其替代选项不是更差的价格，而是根本没有价格。
    #
    # 只有报价链实际计价过的合约才会结算。没有任何标记时段的合约没有待结束的头寸；若为它生成结算行，就会在生命
    # 周期中写入一个持仓，随后还得被下方的入场检查拒绝。
    held = marked.select(contract_keys).unique()
    # 借用同一标的其他合约的到期收盘价，隐含假设行权价和收盘价采用相同报价机制；股票拆分恰好会打破这一假设。
    # ISRG 于 2021-10-05 进行一拆三：报价链在当日将标的价格从 970.75 重新定价为 330.23，最后一次列出拆股前行权价
    # 时没有买价、卖价或中间价，并在次日将其移除。此时持有 K=1080 的头寸会按 328.44 结算，内在价值为 751.56；
    # 而四个交易时段前的最后一个真实跨式组合标记价格是 110.68。这不是在两个都说得通的价格之间选错结算规则——
    # 这是跨越公司行动计算 |S - K| 的结果；该路径上 322 个可持有合约中有 180 个会出现这种情况。
    #
    # 合约自身最后一个有标记价格的时段，决定其行权价属于哪种报价机制。若结算收盘价与该时段标的价格的差异不是
    # 市场变动造成的，借来的收盘价就属于另一种证券，头寸会进入下方的清算路径，并按报价链实际记录的这份合约的
    # 最后一个价格标记。
    last_marked_underlying = (
        marked.sort("date")
        .group_by(contract_keys)
        .agg(pl.col("underlying_price").last().alias("_underlying_at_last_mark"))
    )
    borrowed = (
        held.join(expiry_underlying.select(contract_keys), on=contract_keys, how="anti")
        .join(
            underlying_panel.select(
                pl.col("date").alias("expiration"), "symbol", "underlying_price"
            ),
            on=["symbol", "expiration"],
            how="inner",
        )
        .join(last_marked_underlying, on=contract_keys, how="inner")
        .filter(
            (pl.col("_underlying_at_last_mark") > 0)
            & (pl.col("underlying_price") / pl.col("_underlying_at_last_mark")).is_between(
                SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH
            )
        )
        .select(*contract_keys, "underlying_price")
    )
    settlement_underlying = pl.concat(
        [
            expiry_underlying.select(
                *contract_keys, pl.col("_underlying_low").alias("underlying_price")
            ),
            borrowed,
        ]
    )
    settled = (
        settlement_underlying.select(
            pl.col("expiration").alias("date"),
            "symbol",
            "strike",
            "expiration",
            "underlying_price",
        )
        .with_columns(
            call_mid=(pl.col("underlying_price") - pl.col("strike")).clip(lower_bound=0.0),
            put_mid=(pl.col("strike") - pl.col("underlying_price")).clip(lower_bound=0.0),
        )
        .with_columns(
            # 现金结算不是交易，因此结算行没有可供穿越的可执行买卖两侧，也没有需要对冲的 delta。将内在价值中间价
            # 写入买价和卖价，直接表达了这一点；若保留原报价，后续成本规则就会在没有市场可支付价差的时段发现价差。
            call_bid=pl.col("call_mid"),
            call_ask=pl.col("call_mid"),
            call_delta=pl.lit(0.0),
            put_bid=pl.col("put_mid"),
            put_ask=pl.col("put_mid"),
            put_delta=pl.lit(0.0),
            cash_settled=pl.lit(True),
            liquidated=pl.lit(False),
        )
        .select(*quote_columns, "cash_settled", "liquidated")
    )

    sessions = (
        pl.concat(calendars)
        .unique()
        .sort("date")
        .with_row_index("_session")
        .select("date", pl.col("_session").cast(pl.Int64))
    )
    last_marked = marked.group_by(contract_keys).agg(pl.col("date").max().alias("_last_marked"))
    liquidating = last_marked.join(
        settled.select(contract_keys), on=contract_keys, how="anti"
    ).join(
        sessions.select(pl.col("date").alias("_last_marked"), "_session"),
        on="_last_marked",
        how="inner",
    )
    liquidation_rows = (
        liquidating.with_columns(_session=pl.col("_session") + 1)
        .join(
            sessions.select(pl.col("date").alias("_liquidation_date"), "_session"),
            on="_session",
            how="inner",
        )
        .filter(pl.col("_liquidation_date") <= pl.col("expiration"))
        .join(
            marked,
            left_on=[*contract_keys, "_last_marked"],
            right_on=[*contract_keys, "date"],
            how="inner",
        )
        .join(
            underlying_panel.select(
                pl.col("date").alias("_liquidation_date"),
                "symbol",
                pl.col("underlying_price").alias("_liquidation_underlying"),
            ),
            on=["_liquidation_date", "symbol"],
            how="left",
        )
        .with_columns(
            date=pl.col("_liquidation_date"),
            # 股票按该时段自身的收盘价标记，而非使用前一时段收盘价。期权不能这样处理：规则 3 要求按报价链保留的
            # 最后标记价格退出，因为此处没有可供交易的报价。股票则没有这个问题——它仍在交易，保留的对冲头寸会按
            # 当日价格平掉；若复制前一收盘价，就会在标的可能已经变动的时段中悄然将对冲损益归零。若整个标的已从链
            # 中消失，就无收盘价可读；此时沿用前一收盘价是明确声明的假设，而非测量值。
            underlying_price=pl.coalesce(
                pl.col("_liquidation_underlying"), pl.col("underlying_price")
            ),
            # 此处买回跨式组合，因此下一时段不再持有其 delta。
            call_delta=pl.lit(0.0),
            put_delta=pl.lit(0.0),
            cash_settled=pl.lit(False),
            liquidated=pl.lit(True),
        )
        .select(*quote_columns, "cash_settled", "liquidated")
    )

    # 跨式组合生命周期规则第 4 条：既无法结算也无法清算的头寸不能丢弃，应停止运行。若将其丢弃，报告的组合就会
    # 悄然排除策略实际持有的头寸。
    unendable = contracts.join(
        pl.concat([settled.select(contract_keys), liquidation_rows.select(contract_keys)]).unique(),
        on=contract_keys,
        how="anti",
    )
    if not unendable.is_empty():
        raise ValueError(
            f"{unendable.height} selected option contracts can be neither settled at expiration "
            f"nor liquidated against a prior mark "
            f"(first: {unendable.head(5).to_dicts()})"
        )

    lifecycle = (
        pl.concat([marked, settled, liquidation_rows])
        .with_columns(
            instr_mid=pl.col("call_mid") + pl.col("put_mid"),
            instr_delta=pl.col("call_delta") + pl.col("put_delta"),
        )
        .select(
            [
                "date",
                "symbol",
                "strike",
                "expiration",
                "instr_mid",
                "call_mid",
                "call_bid",
                "call_ask",
                "put_mid",
                "put_bid",
                "put_ask",
                "call_delta",
                "put_delta",
                "instr_delta",
                "underlying_price",
                "cash_settled",
                "liquidated",
            ]
        )
    )
    cohort_keys = cohorts.select(
        pl.col("timestamp").alias("cohort_feature_date"),
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_call_mid",
        "entry_put_mid",
    ).unique()
    # 不再要求从入场到头寸结束的每个时段都完整。
    #
    # 过去要求该窗口中的每个日历时段都必须有一行，这会让生命周期中单个无报价时段就拒绝一项已被
    # `_select_cohorts` 接受的运行——两个步骤对同一合约的判断不一致，最终由生命周期检查抛出异常。
    # 供应商对两条腿都没有报价的时段不是缺陷，而是头寸无法计价的时段。若报价之后恢复，该日就不为头寸重新计价，
    # 待报价恢复时再确认价格变动。若报价始终未恢复，则在前述清算逻辑中将最后一个已标记时段之后的时段记为清算。
    # 仍必须保证头寸在入场日被计价，并且最终结束；下方会检查这两项。
    endpoints = cohort_keys.join(
        lifecycle, on=["symbol", "strike", "expiration"], how="inner"
    ).filter(pl.col("date") == pl.col("entry_date"))
    if endpoints.height != cohort_keys.height:
        raise ValueError("selected option contracts do not all have an entry observation")
    if endpoints.filter(
        ((pl.col("call_mid") - pl.col("entry_call_mid")).abs() > 1e-10)
        | ((pl.col("put_mid") - pl.col("entry_put_mid")).abs() > 1e-10)
    ).height:
        raise ValueError("contract-return entry quotes disagree with the raw option lifecycle")
    expiry_keys = cohort_keys.select("cohort_feature_date", "symbol", "strike", "expiration").join(
        lifecycle.filter(pl.col("cash_settled") | pl.col("liquidated")).select(
            "symbol", "strike", "expiration"
        ),
        on=["symbol", "strike", "expiration"],
        how="semi",
    )
    if expiry_keys.height != cohort_keys.height:
        raise ValueError("selected option contracts do not all have an end-of-position observation")
    return lifecycle.sort(["symbol", "strike", "expiration", "date"])


_load_daily_contract_mids = _load_option_lifecycle


def _compute_cohort_daily_pnl(
    cohorts: pl.DataFrame,
    contract_mids: pl.DataFrame,
    *,
    delta_hedge: bool,
    hedge_spread_bps: float,
    equity_commission_per_share: float,
    option_commission_per_contract: float,
    option_contract_multiplier: int = OPTION_CONTRACT_MULTIPLIER_DEFAULT,
    delta_threshold: float,
    exit_at_max_days: int | None = None,
    option_spread_fraction: float = 1.0,
) -> pl.DataFrame:
    """计算每份所选合约每日的期权损益和保留对冲损益。"""
    if not 0 <= option_spread_fraction <= 1:
        raise ValueError("option_spread_fraction must be between zero and one")
    if delta_threshold < 0:
        raise ValueError("delta_threshold cannot be negative")
    if option_contract_multiplier < 1:
        raise ValueError("option_contract_multiplier must be positive")
    cohort_keys = cohorts.select(
        [
            pl.col("timestamp").alias("cohort_feature_date"),
            "symbol",
            "strike",
            "expiration",
            "entry_date",
            "entry_straddle_mid",
            "entry_call_mid",
            "entry_call_bid",
            "entry_put_mid",
            "entry_put_bid",
            "weight",
        ]
    )

    daily = (
        cohort_keys.join(contract_mids, on=["symbol", "strike", "expiration"], how="inner")
        .filter(pl.col("date") >= pl.col("entry_date"))
        .filter(pl.col("date") <= pl.col("expiration"))
        .sort(["cohort_feature_date", "symbol", "strike", "expiration", "date"])
    )
    partition = ["cohort_feature_date", "symbol", "strike", "expiration"]
    expected_cohorts = cohort_keys.n_unique(partition)
    if daily.n_unique(partition) != expected_cohorts:
        raise ValueError("option lifecycle silently dropped one or more selected cohorts")
    entry_coverage = daily.group_by(partition).agg(pl.col("date").min().alias("first_date"))
    if (
        entry_coverage.join(cohort_keys.select(*partition, "entry_date"), on=partition, how="left")
        .filter(pl.col("first_date") != pl.col("entry_date"))
        .height
    ):
        raise ValueError("option lifecycle does not begin on every selected entry date")
    if exit_at_max_days is None:
        settlement_coverage = daily.group_by(partition).agg(
            pl.col("date").max().alias("last_date"),
            pl.col("cash_settled").last().alias("cash_settled"),
            pl.col("liquidated").last().alias("liquidated"),
        )
        # 每个头寸都必须结束，检查的是其最后一个时段能否说明结束方式。除公司行动导致提前结束的头寸外，其余都在
        # 到期时结束；前者则通过清算结束。若头寸没有以这两种方式中的任一种结束，运行就会被拒绝——生命周期行耗尽
    # 意味着头寸没有得到估值，而跨式组合生命周期规则第 4 条规定，无法诚实估值的运行不得发布结果。
        if settlement_coverage.filter(~(pl.col("cash_settled") | pl.col("liquidated"))).height:
            raise ValueError("option lifecycle does not end every selected contract")

    # 往返交易模式：将持有窗口上限设为入场日 + exit_at_max_days 个交易日
    # （第 1 天即入场日，因此保留的序号为 1 .. exit_at_max_days+1）。
    if exit_at_max_days is not None:
        partition_pre = ["cohort_feature_date", "symbol", "strike", "expiration"]
        daily = daily.with_columns(
            _pre_rank=pl.col("date").rank("ordinal").over(partition_pre),
        )
        daily = daily.filter(pl.col("_pre_rank") <= int(exit_at_max_days) + 1).drop("_pre_rank")

    daily = daily.with_columns(
        dmid=pl.col("instr_mid") - pl.col("instr_mid").shift(1).over(partition),
        dS=pl.col("underlying_price") - pl.col("underlying_price").shift(1).over(partition),
        _day_rank=pl.col("date").rank("ordinal").over(partition),
        _last_rank=pl.len().over(partition),
    )
    daily = daily.with_columns(
        premium_pnl_norm=(-pl.col("dmid") / pl.col("entry_straddle_mid")).fill_null(0.0),
    )
    day_rank = daily.get_column("_day_rank").to_numpy()
    last_rank = daily.get_column("_last_rank").to_numpy()
    deltas = daily.get_column("instr_delta").cast(pl.Float64).to_numpy()
    underlying_moves = daily.get_column("dS").fill_null(0.0).cast(pl.Float64).to_numpy()
    entry_mids = daily.get_column("entry_straddle_mid").cast(pl.Float64).to_numpy()
    underlying_prices = daily.get_column("underlying_price").cast(pl.Float64).to_numpy()
    hedge_positions = np.zeros(daily.height, dtype=np.float64)
    hedge_trades = np.zeros(daily.height, dtype=np.float64)
    hedge_pnl = np.zeros(daily.height, dtype=np.float64)
    hedge_cost = np.zeros(daily.height, dtype=np.float64)
    retained_position = 0.0
    hedge_spread_rate = hedge_spread_bps / 10_000.0
    for index in range(daily.height):
        if day_rank[index] == 1:
            retained_position = 0.0
        hedge_pnl[index] = retained_position * underlying_moves[index] / entry_mids[index]
        if delta_hedge:
            final_observation = day_rank[index] == last_rank[index]
            if final_observation:
                next_position = 0.0
            elif abs(deltas[index] - retained_position) > delta_threshold:
                next_position = deltas[index]
            else:
                next_position = retained_position
            trade = next_position - retained_position
            hedge_trades[index] = trade
            retained_position = next_position
            hedge_cost[index] = (
                abs(trade)
                * (underlying_prices[index] * hedge_spread_rate + equity_commission_per_share)
                / entry_mids[index]
            )
        hedge_positions[index] = retained_position
    daily = daily.with_columns(
        pl.Series("hedge_position", hedge_positions),
        pl.Series("hedge_trade", hedge_trades),
        pl.Series("hedge_pnl_norm", hedge_pnl),
        pl.Series("hedge_cost_norm", hedge_cost),
    )

    daily = daily.with_columns(
        entry_cost_norm=(
            pl.when(pl.col("_day_rank") == 1)
            .then(
                (
                    option_spread_fraction
                    * (
                        (pl.col("entry_call_mid") - pl.col("entry_call_bid"))
                        + (pl.col("entry_put_mid") - pl.col("entry_put_bid"))
                    )
                    + (2.0 * option_commission_per_contract / option_contract_multiplier)
                )
                / pl.col("entry_straddle_mid")
            )
            .otherwise(0.0)
        ).fill_null(0.0),
    )

    # 无论何种模式，清算都要支付价差，不只是在往返交易模式下才支付。清算行位于报价链首次没有报价的时段，并携带
    # 前一时段的报价，因此这里会从该标记价格穿越到买回平仓时实际成交的卖价，并加上佣金——它与往返交易退出支付
    # 的价格相同，因为这是同一笔交易。只有到期时段无需支付，而且仅因为现金结算不是交易。
    if exit_at_max_days is None:
        daily = daily.with_columns(
            exit_cost_norm=(
                pl.when(pl.col("liquidated"))
                .then(
                    (
                        option_spread_fraction
                        * (
                            (pl.col("call_ask") - pl.col("call_mid"))
                            + (pl.col("put_ask") - pl.col("put_mid"))
                        )
                        + (2.0 * option_commission_per_contract / option_contract_multiplier)
                    )
                    / pl.col("entry_straddle_mid")
                )
                .otherwise(0.0)
            ).fill_null(0.0),
        )
    else:
        daily = daily.with_columns(
            exit_cost_norm=(
                # 到期时段不收取退出买卖价差：跨式组合在此现金结算，因此没有市场退出交易，也就无需穿越价差。
                # 收取价差还会读取到期报价；_quote_is_ordered 正是因为没有任何逻辑会读取它，才将其排除在交叉报价检查之外。
                pl.when(
                    (pl.col("_day_rank") == pl.col("_last_rank"))
                    & (pl.col("date") != pl.col("expiration"))
                )
                .then(
                    (
                        option_spread_fraction
                        * (
                            (pl.col("call_ask") - pl.col("call_mid"))
                            + (pl.col("put_ask") - pl.col("put_mid"))
                        )
                        + (2.0 * option_commission_per_contract / option_contract_multiplier)
                    )
                    / pl.col("entry_straddle_mid")
                )
                .otherwise(0.0)
            ).fill_null(0.0),
        )

    return daily.select(
        [
            "cohort_feature_date",
            "symbol",
            "strike",
            "expiration",
            "entry_date",
            "date",
            "weight",
            "cash_settled",
            "liquidated",
            "hedge_position",
            "hedge_trade",
            "premium_pnl_norm",
            "hedge_pnl_norm",
            "hedge_cost_norm",
            "entry_cost_norm",
            "exit_cost_norm",
        ]
    )


def _aggregate_portfolio(
    daily_cohort: pl.DataFrame,
    *,
    n_roll: int,
) -> pl.DataFrame:
    """每日组合收益 = (1 / n_roll) × 各未平仓批次的（扣除成本后的加权批次收益）之和。

    每个批次的每日收益 = sum_i weight_i × (premium_pnl_norm +
    hedge_pnl_norm − hedge_cost_norm − entry_cost_norm)_i，其中 weight_i 是
    入场方式设定的批次内权重（等权或按分数比例加权），每个批次内的权重之和为 1.0。

    组合每日收益 = (1 / n_roll) × 对开放批次的批次收益求和。
    """
    has_exit_cost = "exit_cost_norm" in daily_cohort.columns
    if not has_exit_cost:
        daily_cohort = daily_cohort.with_columns(exit_cost_norm=pl.lit(0.0))
    daily_cohort = daily_cohort.with_columns(
        total_pnl_norm=(
            pl.col("premium_pnl_norm")
            + pl.col("hedge_pnl_norm")
            - pl.col("hedge_cost_norm")
            - pl.col("entry_cost_norm")
            - pl.col("exit_cost_norm")
        ),
        gross_pnl_norm=(pl.col("premium_pnl_norm") + pl.col("hedge_pnl_norm")),
    )
    cohort_daily = (
        daily_cohort.group_by(["cohort_feature_date", "date"])
        .agg(
            cohort_pnl_norm=(pl.col("total_pnl_norm") * pl.col("weight")).sum(),
            cohort_gross_norm=(pl.col("gross_pnl_norm") * pl.col("weight")).sum(),
            cohort_entry_cost=(pl.col("entry_cost_norm") * pl.col("weight")).sum(),
            cohort_hedge_cost=(pl.col("hedge_cost_norm") * pl.col("weight")).sum(),
            cohort_exit_cost=(pl.col("exit_cost_norm") * pl.col("weight")).sum(),
        )
        .sort(["date", "cohort_feature_date"])
    )
    port = (
        cohort_daily.group_by("date")
        .agg(
            portfolio_ret=(pl.col("cohort_pnl_norm").sum() / n_roll),
            gross_ret=(pl.col("cohort_gross_norm").sum() / n_roll),
            entry_cost_day=(pl.col("cohort_entry_cost").sum() / n_roll),
            hedge_cost_day=(pl.col("cohort_hedge_cost").sum() / n_roll),
            exit_cost_day=(pl.col("cohort_exit_cost").sum() / n_roll),
            n_open=pl.len(),
        )
        .sort("date")
    )
    return port


def _compute_metrics(port: pl.DataFrame) -> dict:
    """根据每日组合收益序列计算 Sharpe / CAGR / MaxDD / win-rate。"""
    ret = port["portfolio_ret"].to_numpy()
    if len(ret) < 2:
        return {"sharpe": float("nan")}
    mean = float(ret.mean())
    std = float(ret.std(ddof=1))
    sharpe = mean / std * math.sqrt(252) if std > 0 else float("nan")
    wealth = np.cumprod(1.0 + ret)
    final = float(wealth[-1])
    years = len(ret) / 252.0
    cagr = final ** (1 / years) - 1 if final > 0 and years > 0 else float("nan")
    peak = np.maximum.accumulate(wealth)
    drawdown = (wealth - peak) / peak
    maxdd = float(drawdown.min())
    return {
        "sharpe": sharpe,
        "cagr": cagr,
        "max_drawdown": maxdd,
        "volatility": std * math.sqrt(252),
        "total_return": final - 1.0,
        "n_periods": len(ret),
        "win_rate": float((ret > 0).mean()),
        "mean_daily_return": mean,
    }


def _load_underlying_price_panel(
    raw_options_dir: Path, symbols: list[str], date_min, date_max
) -> pl.DataFrame:
    """读取原始期权链中的 underlying_price，为给定标的构建覆盖 [date_min, date_max] 的去重标的股票价格面板
    [date, symbol, close]（对同一 (date, symbol)，每份合约的 underlying_price 都相同）。
    """
    years = list(range(date_min.year, date_max.year + 1))
    parts = []
    for year in years:
        p = raw_options_dir / f"year={year}.parquet"
        if not p.exists():
            continue
        df = (
            pl.scan_parquet(p)
            .select(["date", "symbol", "underlying_price"])
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date") >= date_min)
            .filter(pl.col("date") <= date_max)
            .filter(pl.col("underlying_price") > 0)
            .unique(subset=["date", "symbol"])
            .collect()
        )
        parts.append(df)
    if not parts:
        return pl.DataFrame(schema={"timestamp": pl.Date, "symbol": pl.Utf8, "close": pl.Float64})
    panel = pl.concat(parts).rename({"date": "timestamp", "underlying_price": "close"})
    return panel.sort(["timestamp", "symbol"])


def _score_proportional_weights(frame: pl.DataFrame) -> pl.DataFrame:
    """在每个入场日期内，按正分数比例添加 `weight`。

    若某日的分数全都非正，就没有可用于按比例配置的分数，因此仅该日退回等权。入场方法 `score_weighted_top_k` 和
    配置器 `score_weighted` 共用此函数，两者必须对按分数比例加权有相同定义。
    """
    return (
        frame.with_columns(
            _pos_score=pl.max_horizontal(pl.col("y_score"), pl.lit(0.0)),
        )
        .with_columns(
            _score_sum=pl.col("_pos_score").sum().over("timestamp"),
            _n=pl.len().over("timestamp"),
        )
        .with_columns(
            weight=pl.when(pl.col("_score_sum") > 0)
            .then(pl.col("_pos_score") / pl.col("_score_sum"))
            .otherwise(1.0 / pl.col("_n").cast(pl.Float64)),
        )
        .drop(["_pos_score", "_score_sum", "_n"])
    )


def _apply_cohort_allocator(
    cohorts: pl.DataFrame,
    raw_options_dir: Path,
    allocation_spec: dict,
    *,
    prediction_hash: str | None = None,
    label: str | None = None,
) -> pl.DataFrame:
    """用配置器计算的权重替换批次的 `weight` 列。

    对每个批次的入场日期，将该批次的标的视为资产选择，并计算各标的权重：根据预测分数（`score_weighted`）、
    根据 conformal 预测区间宽度（`conformal_weighted`），或根据标的股票收益的滚动窗口（`inverse_vol`、
    `risk_parity`、`mvo_ledoit_wolf`、`hrp`）。

    只有在 `equal_weight` 下才原样返回 `cohorts`，因为 `_select_cohorts` 已经应用了该权重。若
    `long_short=True`、标的价格面板为空、配置器输出为空或方法无法识别，则抛出异常；绝不会在名为某种配置器方法的
    运行中悄悄退回等权。
    """
    method = allocation_spec.get("method", "equal_weight")
    if method == "equal_weight":
        return cohorts

    if bool(allocation_spec.get("long_short", False)):
        # HTM 批次核算按持有至到期的篮子建模——单个批次的权重必须非负且合计为 1。下游的 `.abs()` 加重新归一化
        # 会悄悄剥掉空头腿，却仍把运行登记为 `long_short=True`，实际得到的却是纯多头序列。此处拒绝运行。
        raise ValueError(
            "HTM dispatch does not support long_short=True (would silently "
            "strip the short leg in cohort weight normalization). Use the "
            "vectorized path or set long_short=False."
        )

    max_weight = float(allocation_spec.get("max_weight", 0.0))

    # 从批次构建预测数据帧（此前已筛选为每个周五的 top-K）。
    # 必须排序，因为 `unique` 返回行的顺序取决于哈希过程，
    # 而下方每个配置器都会将该顺序转化为数值：`score_weighted` 会在日期内累加浮点数，
    # 协方差配置器则使用 `preds["symbol"].unique()` 的列顺序。只有行顺序保持稳定时，
    # 两者的结果才能稳定到最后几位。若不排序，相同请求解析两次会生成不同摘要，
    # 这正是独立进程中的决策重放会拒绝的情况。
    preds = (
        cohorts.select(
            pl.col("timestamp"),
            pl.col("symbol"),
            pl.col("y_score"),
        )
        .unique(subset=["timestamp", "symbol"])
        .sort("timestamp", "symbol")
    )

    max_cohort_size = cast(int, preds.group_by("timestamp").len()["len"].max())
    top_k_for_alloc = max(int(allocation_spec.get("top_k", 0)), max_cohort_size)

    if method == "score_weighted":
        # 信号阶段可能用任何入场方式选出该批次，
        # 因此必须在此计算权重，不能假设已有。直接从信号读取权重，
        # 会让 `score_weighted` 运行在信号为 `equal_weight_top_k` 时错误地采用等权。
        weights = _score_proportional_weights(preds).select("timestamp", "symbol", "weight")
    elif method == "conformal_weighted":
        from case_studies.utils.allocation import compute_conformal_weights
        from case_studies.utils.conformal import (
            CALIBRATION_VERSION,
            DEFAULT_ALPHA,
            DEFAULT_MIN_CALIBRATION_N,
            load_conformal_widths,
        )

        if not prediction_hash:
            raise ValueError(
                "conformal_weighted sizes each position by the width of its conformal "
                "prediction interval, which is calibrated per prediction set; the caller "
                "must pass prediction_hash."
            )
        # 标签随请求传入。如果尚无区间宽度制品，
        # `load_conformal_widths` 会生成一个；生成时需要 embargo——若未给出数值，
        # 就会从标签查找。此处漏传标签，
        # 会使预测集上的每个首次 conformal 请求都报出 "conformal calibration needs the label horizon as an embargo"，
        # 而不进行校准；这正是停止 13_portfolio_management 的原因。通用 runner 一直都会传入标签。
        widths = load_conformal_widths(
            CASE_STUDY_ID,
            prediction_hash,
            alpha=float(allocation_spec.get("alpha", DEFAULT_ALPHA)),
            min_calibration_n=int(
                allocation_spec.get("min_calibration_n", DEFAULT_MIN_CALIBRATION_N)
            ),
            calibration_version=str(
                allocation_spec.get("calibration_version", CALIBRATION_VERSION)
            ),
            label=label or None,
        )
        if widths["timestamp"].dtype != preds["timestamp"].dtype:
            widths = widths.cast({"timestamp": preds["timestamp"].dtype})
        # 若入场日早于首个校准窗口，就没有仅使用过去数据计算的区间宽度，
        # 因此无法按这种方式配置权重。应丢弃这些批次，
        # 而非用该配置器本欲替代的等权填充；向量化路径会丢弃相同的决策日期。
        calibrated = widths.select("timestamp").unique()
        cohorts = cohorts.join(calibrated, on="timestamp", how="inner")
        preds = preds.join(calibrated, on="timestamp", how="inner")
        if preds.is_empty():
            raise RuntimeError(
                "conformal_weighted: no cohort entry date has prior-only calibrated "
                "widths. Refuse to silently fall back to equal-weight."
            )
        weights = compute_conformal_weights(
            preds,
            widths,
            top_k_for_alloc,
            long_short=False,
            floor_quantile=float(allocation_spec.get("floor_quantile", 0.01)),
        )
    else:
        from case_studies.utils.allocation import (
            compute_hrp_weights,
            compute_inverse_vol_weights,
            compute_mvo_weights,
            compute_risk_parity_weights,
        )

        # 独立默认值用于保持此前数值不变：`vol_window=63`
        # （inverse_vol/risk_parity/hrp 使用的滚动标准差窗口），以及
        # `lookback=126`（MVO 的协方差窗口）。下方的面板回填公式
        # 使用 max(vol_window, lookback)，以覆盖两者中较大的窗口。
        vol_window = int(allocation_spec.get("vol_window", 63))
        lookback = int(allocation_spec.get("lookback", 126))

        symbols = sorted(preds["symbol"].unique().to_list())
        date_min = preds["timestamp"].min()
        date_max = preds["timestamp"].max()
        # 协方差估计的回填窗口：所用最长回溯窗口的 2 倍。
        if not isinstance(date_min, (date, datetime)) or not isinstance(date_max, (date, datetime)):
            raise TypeError("option allocation timestamps must contain dates")
        # 向最早批次之前回溯约 1 年，以确保滚动窗口覆盖。
        backfill_days = max(vol_window, lookback) * 2
        panel_start = date_min - timedelta(days=backfill_days + 30)

        prices = _load_underlying_price_panel(raw_options_dir, symbols, panel_start, date_max)
        if prices.is_empty():
            # 若配置器标签不是等权，就不能悄悄退回等权——
            # 否则运行记录会声称使用了 `method=hrp/mvo/etc.`，实际却得到 equal_weight，
            # 从而破坏下游配置器比较分析。
            raise RuntimeError(
                f"HTM allocator '{method}' requires an underlying price panel; "
                f"none available for {len(symbols)} symbols in [{panel_start}, "
                f"{date_max}]. Refuse to silently fall back to equal-weight."
            )

        # 类型协调：预测和批次的 timestamp 使用 Date 类型；配置器
        # 内部计算 pct_change，需要可排序的时间戳，而 Date 可以满足。
        if prices["timestamp"].dtype != preds["timestamp"].dtype:
            prices = prices.cast({"timestamp": preds["timestamp"].dtype})

        if method == "inverse_vol":
            weights = compute_inverse_vol_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        elif method == "risk_parity":
            weights = compute_risk_parity_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        elif method in ("mvo", "mvo_ledoit_wolf"):
            weights = compute_mvo_weights(
                preds,
                prices,
                top_k_for_alloc,
                lookback=lookback,
                max_weight=max_weight if max_weight > 0 else 0.15,
                long_short=False,
            )
        elif method == "hrp":
            weights = compute_hrp_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        else:
            raise ValueError(
                f"HTM dispatch: unsupported allocation method '{method}'. "
                "Supported: equal_weight, score_weighted, conformal_weighted, "
                "inverse_vol, risk_parity, mvo, mvo_ledoit_wolf, hrp."
            )

    if weights.is_empty():
        raise RuntimeError(
            f"HTM allocator '{method}' returned no weights for "
            f"{preds['timestamp'].n_unique()} cohort dates. Refuse to silently "
            "fall back to equal-weight."
        )

    # 应用 max_weight 上限（与向量化路径一致）。两种 MVO 变体
    # 已在 compute_mvo_weights 内部设上限，因此跳过外部上限，避免
    # 重复封顶（否则与相同 max_weight 下的结果相比，尾部分布会不同）。
    if max_weight > 0 and method not in ("mvo", "mvo_ledoit_wolf"):
        from case_studies.utils.allocation import _cap_weights

        weights = _cap_weights(weights, max_weight)

    # 将每个 timestamp 的权重重新归一化为 1.0（配置器可能产生带符号的权重；
    # 批次权重必须非负，且批次内合计为 1）。
    weights = weights.with_columns(pl.col("weight").abs().alias("weight"))
    weights = weights.with_columns(
        (pl.col("weight") / pl.col("weight").sum().over("timestamp")).alias("weight")
    )

    # 通过左连接，用配置器权重替换 cohorts.weight 列。
    out = cohorts.drop("weight").join(
        weights.select(["timestamp", "symbol", "weight"]),
        on=["timestamp", "symbol"],
        how="left",
    )
    # 配置器未返回权重的标的（例如历史数据不足）会按批次回填为等权，
    # 以免丢弃已选标的。
    out = out.with_columns(
        pl.when(pl.col("weight").is_null())
        .then(1.0 / pl.len().over("timestamp").cast(pl.Float64))
        .otherwise(pl.col("weight"))
        .alias("weight")
    )
    # 最后重新归一化，防止空值填充破坏权重和为 1 的约束。
    out = out.with_columns(
        (pl.col("weight") / pl.col("weight").sum().over("timestamp")).alias("weight")
    )
    # 权重为零表示配置器拒绝持有该标的，因此它会离开批次。
    #
    # `_select_cohorts` 按得分选取 top-k，但此处每个配置器都可以不给其中某个标的分配任何组合权重：
    # `conformal_weighted` 会将区间过宽、无法配置的标的权重置零，`mvo_ledoit_wolf` 的角点解也会如此。
    # 若保留该零权重标的，就等于发布了一个以零规模交易合约的决策；决策验证器会拒绝它——这是正确的，
    # 因为决策制品记录的就是实际交易内容。移除该行后，剩余权重仍已合计为 1，因为移除零不会改变总和。
    #
    # 若配置器将某个入场日期的权重全部置零，则情况不同：当天没有任何交易，且上方归一化已因除数为零产生空值或 NaN；
    # 因此这里会抛出异常，而不是悄悄丢弃该日期。
    held = out.filter(pl.col("weight") > 0)
    emptied = set(out["timestamp"].unique().to_list()) - set(held["timestamp"].unique().to_list())
    if emptied:
        raise ValueError(
            f"HTM allocator '{method}' left {len(emptied)} of "
            f"{out['timestamp'].n_unique()} entry dates with no positive weight, so those "
            "cohorts have nothing to hold"
        )
    return held


#: 类型化卖出跨式组合决策帧除权重外还必须包含的字段。仅根据预测计算权重的调用方（例如留出期重训）并不具备这些字段；
#: 若将该数据帧当作类型化帧传入，下方检查就会捕捉到。为此集合命名后，调用方可在决定传入什么之前执行同一检查。
OPTION_DECISION_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp",
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
        "weight",
    }
)


def run_htm_daily_mtm(
    case_study: str,
    predictions: pl.DataFrame,
    labels_dir: Path,
    raw_options_dir: Path,
    *,
    method: str = "equal_weight_top_k",
    top_k: int = TOP_K_DEFAULT,
    percentile: float = 90.0,
    n_roll: int = N_ROLL_DEFAULT,
    delta_hedge: bool = True,
    delta_threshold: float = DELTA_THRESHOLD_DEFAULT,
    hedge_spread_bps: float = HEDGE_SPREAD_BPS_DEFAULT,
    equity_commission_per_share: float = EQUITY_COMMISSION_PER_SHARE_DEFAULT,
    option_commission_per_contract: float = OPTION_COMMISSION_PER_CONTRACT_DEFAULT,
    option_contract_multiplier: int = OPTION_CONTRACT_MULTIPLIER_DEFAULT,
    exit_at_max_days: int | None = None,
    allocation_spec: dict | None = None,
    decisions: pl.DataFrame | None = None,
    option_lifecycle: pl.DataFrame | None = None,
    option_spread_fraction: float = 1.0,
    prediction_hash: str | None = None,
    label: str | None = None,
) -> dict:
    """运行 HTM 每日按市值计价的卖出跨式组合回测，并返回结果 dict。

    ``method`` 选择入场和加权方案（与向量化信号分派器一致）：``equal_weight_top_k`` 按 y_score 选择 top-K，
    并赋予等权；``score_weighted_top_k`` 按 y_score 选择 top-K，并按正分数比例赋权；
    ``cross_sectional_percentile`` 保留 y_score 高于第 p 个百分位数的标的，并赋予等权。

    返回 dict 包含：
      - ``daily_returns``：pl.DataFrame [date, portfolio_ret, gross_ret, n_open,
        entry_cost_day, hedge_cost_day]
      - ``metrics``：含 sharpe、cagr、max_drawdown、volatility、total_return、
        n_periods、win_rate、mean_daily_return 的 dict
    """
    assert case_study == CASE_STUDY_ID, f"htm_daily_mtm is sp500_options only, got {case_study!r}"
    if n_roll < 1:
        raise ValueError("n_roll must be positive")

    if decisions is None:
        contract_returns = pl.read_parquet(labels_dir / "contract_returns.parquet")
        cohorts = _select_cohorts(
            predictions,
            contract_returns,
            method=method,
            top_k=top_k,
            percentile=percentile,
            raw_options_dir=raw_options_dir,
        )
    else:
        missing = OPTION_DECISION_COLUMNS - set(decisions.columns)
        if missing:
            raise ValueError(f"typed option decisions are missing columns: {sorted(missing)}")
        cohorts = decisions
    if cohorts.is_empty():
        raise ValueError("No cohorts selected from predictions")

    # 应用配置器（第 17 章）。若 `allocation_spec.method` 是
    # inverse_vol/risk_parity/mvo_ledoit_wolf/hrp 之一，就用基于标的股票收益滚动窗口计算的权重，
    # 覆盖 `_select_cohorts` 设置的每标的权重（等权或按分数加权）。每个批次的入场日都是独立的配置问题，
    # 因此这里委托给标准的 `case_studies.utils.allocation` 辅助函数；它们已实现协方差收缩 MVO、分层风险平价等方法。
    if allocation_spec and decisions is None:
        cohorts = _apply_cohort_allocator(
            cohorts,
            raw_options_dir,
            allocation_spec,
            prediction_hash=prediction_hash,
            label=label,
        )

    contract_mids = (
        option_lifecycle
        if option_lifecycle is not None
        else _load_option_lifecycle(cohorts, raw_options_dir)
    )

    daily_cohort = _compute_cohort_daily_pnl(
        cohorts,
        contract_mids,
        delta_hedge=delta_hedge,
        hedge_spread_bps=hedge_spread_bps,
        equity_commission_per_share=equity_commission_per_share,
        option_commission_per_contract=option_commission_per_contract,
        option_contract_multiplier=option_contract_multiplier,
        delta_threshold=delta_threshold,
        exit_at_max_days=exit_at_max_days,
        option_spread_fraction=option_spread_fraction,
    )

    port = _aggregate_portfolio(daily_cohort, n_roll=n_roll)
    metrics = _compute_metrics(port)

    return {
        "daily_returns": port,
        "metrics": metrics,
    }

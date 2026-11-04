"""用于仓位规模设定的逐预测共形宽度。

验证集宽度遵守 ``walk_forward_v3`` 契约：每折使用同一条规则。时刻 ``t`` 某实体的宽度，基于该
实体在 ``t - h`` 及之前的所有残差进行校准；其中 ``h`` 是以预测数据步数计的**仓位校准滞后**
（sizing calibration lag），由 :func:`sizing_conformal_lag` 确定，不能直接使用
:data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS`。既往各折的残差和当前折截至当时已经产生的残差都可纳入。
若某实体可用残差少于 ``min_calibration_n``，则使用所有实体可用残差汇总得到的宽度，避免分配
过程中静默剔除尚未完成校准的实体，从而改变选定的资产组合。

``h`` 的两个边界都很重要。令标签自身的跨度为 ``k``，时刻 ``t'`` 的残差涵盖区间
``(t', t'+k]``。因此若不设置滞后，``t' + k > t`` 的残差就包含仓位决策之后的信息。此处替代的
“仅使用先前折”规则在每个折边界都会造成这种情况，而不只是在留出集边界。设置滞后后，最早的折
无需再完全停用：预热后即可用本折已经积累的历史进行校准。对于两折切分，这意味着只损失一段
预热期，而不是放弃一半评估期。``h`` 取 ``max(1, k)``：``k`` 排除尚未实现的残差，而最小值
则排除当前决策时点本身的残差，因为任何跨度都无法让它在决策时提前可用。

**仓位校准滞后不等于留出集禁运步数；两张表回答不同问题。**
:data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 记录残差向未来延伸多远，据此判断校准残差是否跨越验证集/
留出集边界造成泄漏；零跨度标签的该值为零。仓位校准滞后回答建仓时已知哪些信息，因此无论标签
跨度如何都至少为一步。跨度为一步或更长的标签，两者相同；所以在声明零跨度标签之前，一张表
同时承担了两项用途。:func:`sizing_conformal_lag` 会说明这一点。

**本模块不声称或使用覆盖率保证。** 分割共形方法的有限样本覆盖率要求校准分数和测试分数可交换；
收益残差存在异方差并受市场状态影响，不满足该条件。分配器将这些宽度用于逆不确定性仓位调整，
以共形分位数替代波动率估计；下游没有任何步骤会读取区间或覆盖率。

存储位置：与 predictions.parquet 位于同一预测哈希目录。写入时会区分 alpha：新 alpha 会追加到
已有的 ``conformal_widths.parquet`` 中（相同 alpha 的行会被替换），因此一个产物可以保存多个
alpha。输出始终使用 ``symbol`` 作为实体列（与 ``backtest_loaders.load_predictions_for_backtest``
的规范化方式一致），无论源 ``predictions.parquet`` 使用 ``product`` 还是 ``stock_id``。
"""

from __future__ import annotations

import copy
import math
import os
import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from utils.paths import get_case_study_dir

ID_COLS: tuple[str, ...] = ("symbol", "product")

# 旧版到规范列名的重命名映射。IC 统一之前的预测 parquet 使用 {fold, prediction, actual}；
# 新版使用 {fold_id, y_score, y_true}。
_LEGACY_RENAME: dict[str, str] = {
    "fold": "fold_id",
    "prediction": "y_score",
    "actual": "y_true",
}

DEFAULT_ALPHA: float = 0.20
DEFAULT_MIN_CALIBRATION_N: int = 30
# 自 `ee67b3b8` 引入以来，`walk_forward_v3` 一直要求滞后至少为一步，因此没有任何带此版本号的产物
# 使用仓位决策本身的残差进行校准，也无需重新生成。明确命名滞后值（`sizing_conformal_lag`）改变
# 的是调用方传入 `label` 时，零跨度标签对应的数值，而不是已存储契约所保证的行为。只有校准规则
# 本身变化时才应提升版本；这会带来较大成本：所有已存宽度都将失效，所有使用该宽度的回测身份也
# 会变化，涉及九个案例研究。
CALIBRATION_VERSION: str = "walk_forward_v3"
POOLED_FALLBACK: str = "pooled_prior_oos"

HOLDOUT_CONFORMAL_EMBARGO_STEPS: dict[str, int] = {
    "etfs/fwd_ret_21d": 21,
    "etfs/fwd_ret_5d": 5,
    "cme_futures/fwd_ret_5d": 5,
    "cme_futures/fwd_ret_21d": 21,
    "fx_pairs/fwd_ret_1d": 1,
    "fx_pairs/fwd_ret_5d": 5,
    "fx_pairs/fwd_ret_21d": 21,
    "crypto_perps_funding/fwd_ret_24h": 3,
    "crypto_perps_funding/fwd_ret_8h": 1,
    "crypto_perps_funding/fwd_dir_8h": 1,
    "crypto_perps_funding/fwd_dir_8h_3c": 1,
    # 以分钟计数，因为这是该面板的步长。此处三个值过去按标签跨度除以 15 分钟决策频率计算，得到
    # (1, 4, 1)。但预测面板并不采用该频率：统计已注册预测集合后发现，四个标签相邻预测时间戳的众数
    # 间隔均为 0:01:00（fwd_ret_15m 为 78,829/79,082 个间隔；fwd_ret_5m 为 81,359/81,612；
    # fwd_ret_60m 为 67,444/67,697；其余为隔夜和周末间隔）。`compute_conformal_widths` 将 `h`
    # 定义为以预测数据步数计的滞后，并据此产物构建索引，因此值为 1 只会禁运一分钟，而标签跨度为 16。
    #
    # 每个值都是标签的 `labels.buffer`；此案例研究将其设为标签跨度加一根 BAR：入场腿采用决策后下一根
    # bar 的 VWAP，因此 t 时刻的标签会使用 t+H+1 的报价。若只用标签跨度，每条校准残差的最后一根 bar
    # 在使用宽度时仍未结束。
    "nasdaq100_microstructure/fwd_ret_15m": 16,
    "nasdaq100_microstructure/fwd_ret_60m": 61,
    "nasdaq100_microstructure/fwd_ret_5m": 6,
    # 在 labels.variants 中通过 variant_buffers.fwd_dir_15m = 16min 声明；虽有 18 个已注册训练运行，
    # 此前却完全未列入此表。
    "nasdaq100_microstructure/fwd_dir_15m": 16,
    "sp500_equity_option_analytics/fwd_ret_5d": 5,
    "sp500_equity_option_analytics/fwd_ret_risk_adj_5d": 5,
    # 下方三个值是在本案例研究声明 conformal_weighted 分配器时加入的；该分配器会为所有已声明标签
    # 设定仓位，而不仅限于主标签。每个值均为 labels.horizons 中标签自身的跨度，以面板步长“交易时段”
    # 计：十个交易时段的收益需要禁运十个交易时段，才能避免校准残差与留出集重叠；方向标签的跨度
    # 则与其所代表收益完全一致。
    "sp500_equity_option_analytics/fwd_ret_10d": 10,
    "sp500_equity_option_analytics/fwd_dir_5d": 5,
    "sp500_equity_option_analytics/fwd_dir_10d": 10,
    # ret_to_expiry 没有固定跨度：每行是一份持有至自身到期日的 30 天平值跨式期权，因此时段 t 的残差
    # 在该合约到期时才结束，而不是在固定步数后结束。上限为 labels.buffer = 35D，即选取范围允许的最
    # 长 DTE（实测最大 dte_calendar = 35）；五个日历周正好包含 25 个工作日，NYSE 假日只会减少该数。
    # 预测面板每个标的每个交易时段一行，因此 25 个时段是最紧的上限，且标签面板上实测最大值为 25
    # 步（中位数 21）。若按中位数禁运，最长期限四分之一的校准残差在留出期内仍未结束。
    "sp500_options/ret_to_expiry": 25,
    "us_equities_panel/fwd_ret_5d": 5,
    "us_equities_panel/fwd_ret_1d": 1,
    "us_equities_panel/fwd_ret_21d": 21,
    # 标签跨度为零，因此该值为零。us_firm_characteristics 按收益实现月份为每行标记日期，其 setup.yaml
    # 中的 `labels.horizons` 为三个标签都声明了 `0D`，因此结果在观测时已经实现，没有残差会延伸至留出
    # 窗口。此前这些值为 1，这并非对该表的保守解读——该表记录标签跨度；高于跨度的值会无端丢弃
    # 校准期最后一个月，防范一种该标签不会造成的泄漏。
    "us_firm_characteristics/fwd_ret_1m_win": 0,
    "us_firm_characteristics/fwd_ret_1m": 0,
    "us_firm_characteristics/fwd_class_1m": 0,
}


def walk_forward_conformal_coverage(
    predictions: pl.DataFrame,
    *,
    embargo_steps: int,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
) -> list[dict[str, float | int]]:
    """按各个名义水平，计算用于仓位规模设定的宽度实际覆盖率。

    估计器是 :func:`walk_forward_widths`，即 `conformal_weighted` 分配器实际使用的方法：按实体
    校准，样本不足时回退到汇总宽度；使用在 ``t - embargo_steps`` 时点及之前已知的数据；分位数
    采用 ``interpolation="higher"``。若某次决策的绝对残差落在分配器用于确定仓位的半宽度内，则
    视为覆盖。

    此处替代的指标使用了不同估计器——将所有实体合并计算一个分位数、固定使用最早一折的数据、
    不设禁运，并采用精确顺序统计量——却将其报告为策略覆盖率。差异最大的是跨实体汇总：不同波
    动率合约的汇总分位数并非任何单个仓位实际采用的数值；而 `compute_conformal_weights` 会在每个
    时间戳内，按多头或空头分别将 ``1/width`` 归一化。因此，只有各实体宽度的横截面离散程度会影
    响投资组合，跨实体汇总会抹去这一维度。

    ``embargo_steps`` 是以预测数据步数计的校准滞后，应采用 :func:`sizing_conformal_lag` 的结果，
    而不是留出集表中的值；二者回答不同问题，并会在零跨度标签上取值不同。

    **这是残差离散程度诊断，不是保证。** 分割共形的有限样本覆盖率要求校准分数和测试分数可交换，
    而收益残差存在异方差并受市场状态影响。分配路径不会读取区间或覆盖率；该宽度只是波动率估计
    的替代量。

    每个名义水平返回一行，包含 ``nominal_level``、``empirical_coverage``、
    ``mean_interval_width_frac_std``、``n_test`` 和 ``n_uncalibrated``。最后一项统计未通过预热的
    决策：分配器对这些决策使用汇总宽度，或完全不配置仓位；任何覆盖率数值都不包含它们。
    """
    if embargo_steps < 1:
        raise ValueError(
            f"embargo_steps={embargo_steps} would measure a width calibrated on the residual "
            "of the decision it sizes; see sizing_conformal_lag"
        )

    renames = {
        legacy: canonical
        for legacy, canonical in _LEGACY_RENAME.items()
        if legacy in predictions.columns and canonical not in predictions.columns
    }
    if renames:
        predictions = predictions.rename(renames)

    id_col = _detect_id_col(predictions.columns)
    if id_col != "symbol":
        predictions = predictions.rename({id_col: "symbol"})
    id_col = "symbol"

    required = {"timestamp", id_col, "fold_id", "y_true", "y_score"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction artifact missing {sorted(missing)}")
    predictions = predictions.drop_nulls(required)
    if predictions.is_empty():
        raise ValueError("prediction artifact has no finite predictions")
    for column in ("y_true", "y_score"):
        if not np.isfinite(predictions[column].to_numpy()).all():
            raise ValueError(f"prediction artifact has non-finite {column} values")

    measured = predictions.with_columns(
        abs_resid=(pl.col("y_true") - pl.col("y_score")).abs()
    ).select("timestamp", id_col, "y_true", "abs_resid")

    rows: list[dict[str, float | int]] = []
    for level in levels:
        if not 0 < level < 1:
            raise ValueError(f"invalid conformal level: {level}")
        widths = walk_forward_widths(
            predictions,
            id_col=id_col,
            alpha=1.0 - level,
            min_calibration_n=min_calibration_n,
            embargo_steps=embargo_steps,
            context=f"conformal coverage at level {level}",
        )
        covered = measured.join(
            widths.select("timestamp", id_col, "width"), on=["timestamp", id_col], how="left"
        )
        sized = covered.drop_nulls("width")
        if sized.is_empty():
            raise ValueError(f"no decision at level {level} carries a calibrated width")
        # 该尺度是计算宽度时所用结果的离散程度，因此不同收益幅度的策略家族仍可比较。按实际配置仓位
        # 的行计算，而不是按校准窗口计算，因为宽度并非基于单个校准窗口得出。
        scale = float(sized["y_true"].std() or 0.0)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("conformal coverage target scale is invalid")
        rows.append(
            {
                "nominal_level": float(level),
                "empirical_coverage": float(
                    (sized["abs_resid"] <= sized["width"] / 2.0).mean() or 0.0
                ),
                "mean_interval_width_frac_std": float(sized["width"].mean()) / scale,
                "n_test": int(sized.height),
                "n_uncalibrated": int(covered.height - sized.height),
            }
        )
    return rows


def holdout_conformal_embargo_steps(case_study: str, label: str) -> int:
    """返回经审定的标签跨度，以预测数据步数计。"""
    key = f"{case_study}/{label}"
    try:
        return HOLDOUT_CONFORMAL_EMBARGO_STEPS[key]
    except KeyError as error:
        raise KeyError(
            f"No conformal holdout embargo is defined for {key}; add a reviewed data-step value"
        ) from error


def sizing_conformal_lag(case_study: str, label: str) -> int:
    """返回用于确定仓位的宽度必须采用的校准滞后，以数据步数计。

    这与 :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 回答的问题不同；若从后者直接读取该值，就会把决策
    本身的残差纳入宽度。

    留出集表记录残差向**未来**延伸多远：时刻 ``t'`` 的残差在 ``(t', t'+h]`` 上实现，因此在验证/
    留出集边界处，若 ``t' + h > t``，残差就包含 ``t`` 之后的信息。零跨度标签没有前向延伸，
    因此经审定的值为 0。`us_firm_characteristics` 按收益实现的月份为每行标记日期，其
    ``labels.horizons`` 为三个标签都声明了 ``0D``。

    仓位校准滞后问的是选仓时**已知**什么，这是另一个问题。赚取月份 ``t`` 收益的仓位在 ``t-1``
    月末选定，而回测在 ``t`` 月将权重应用于 ``y_true``；因此无论标签跨度如何，时刻 ``t`` 的残
    差都不能用于当时的仓位规模设定。所以即使留出集禁运步数为零，校准滞后也至少为一步；除此
    情形外，校准滞后等于标签跨度。对于跨度至少一步的标签，两者相同；在声明零跨度标签之前，
    因此一张表曾同时承担两项用途。
    """
    return max(1, holdout_conformal_embargo_steps(case_study, label))


def ensure_conformal_calibration_identity(
    strategy_spec: dict[str, Any],
    *,
    holdout_embargo_steps: int | None = None,
) -> dict[str, Any]:
    """返回能完整记录共形分配身份的 spec。

    ``holdout_embargo_steps`` 应写在此处，而不应只保存在宽度产物中，并且仅用于留出集运行。宽度是
    回测输入，禁运步数决定宽度，因此 spec 若不包含它，不同校准结果就会共用同一身份：改变禁运步
    数后重新运行，哈希也不会变化。注册表随后会拒绝覆盖已注册运行——状态会以冲突形式显现，而非
    数值，因此不会静默产生错误。但正确行为应是不同校准对应不同哈希；记录该值即可实现这一点。

    该值记录在 ``input_identity`` 下；spec 已在此处记录回测实际使用、而非仅声明的内容摘要，例如
    价格帧和资金费率。宽度也属于这类输入，而禁运步数决定宽度。它特意不放在 allocation 区块中：
    该区块用于让留出集回放与验证集载体匹配，二者使用相同策略；若在此记录禁运步数，每个留出集
    spec 都会与自己的载体不匹配，导致 ``select_holdout_self_backtest`` 无法匹配。它也不属于
    ``backtest_config`` 区块，因为该 schema 是封闭的，新增字段会被按名称拒绝。

    仅在留出集路径传入该值。禁运只适用于验证集到留出集的边界，在验证集内部没有意义；若将其加
    入验证集 spec，就会改变所有已注册的共形哈希，以记录一个实际未影响该运行的值。
    """
    spec = copy.deepcopy(strategy_spec)
    strategy = spec.get("strategy")
    if not isinstance(strategy, dict):
        return spec
    allocation = strategy.get("allocation")
    if not isinstance(allocation, dict) or allocation.get("method") != "conformal_weighted":
        return spec

    requested = allocation.get("calibration_version")
    if requested not in (None, CALIBRATION_VERSION):
        raise ValueError(
            f"Unsupported conformal calibration_version={requested!r}; "
            f"expected {CALIBRATION_VERSION!r}"
        )
    allocation["calibration_version"] = CALIBRATION_VERSION
    allocation.setdefault("min_calibration_n", DEFAULT_MIN_CALIBRATION_N)
    allocation.setdefault("sparse_fallback", POOLED_FALLBACK)
    if holdout_embargo_steps is not None:
        identity = spec.setdefault("input_identity", {})
        identity["conformal_holdout_embargo_steps"] = int(holdout_embargo_steps)
    return spec


def _detect_id_col(columns: list[str]) -> str:
    for c in ID_COLS:
        if c in columns:
            return c
    raise ValueError(
        f"predictions.parquet has no canonical entity column "
        f"(expected one of {ID_COLS}); found {columns}"
    )


def _predictions_dir(
    case_study: str,
    prediction_hash: str,
    *,
    case_dir: Path | None = None,
) -> Path:
    resolved_case_dir = case_dir or get_case_study_dir(case_study)
    return resolved_case_dir / "run_log" / "predictions" / prediction_hash


def _write_widths(
    path: Path,
    new_widths: pl.DataFrame,
    alpha: float,
    *,
    immutable: bool = False,
) -> None:
    """将宽度持久化到 ``path``，并按 alpha 合并。

    若 ``path`` 已存在，则删除与待写入数据中 ``alpha`` 相同的旧行，并写入 ``new_widths``；
    其他 alpha 的行保留。这样单个文件可以保存多个 alpha，与 ``load_conformal_widths`` 按
    ``alpha`` 筛选时的预期一致。
    """
    merged = new_widths
    if path.exists():
        # 允许读取并发工作进程只写了一部分的文件——并行扫描中，两个工作进程可能同时通过
        # load_conformal_widths() 为同一 prediction_hash 自动生成宽度。若现有文件不可读，就将其视为
        # “没有已有宽度”并覆盖。
        try:
            existing = pl.read_parquet(path)
        except (pl.exceptions.ComputeError, pl.exceptions.NoDataError, OSError, EOFError):
            if immutable:
                raise ValueError(f"locked conformal artifact is unreadable: {path}") from None
            # 并发写入未完成时，零字节文件或缺少 magic bytes 的文件可能抛出 NoDataError/OSError，
            # 而不只是 ComputeError；任何不可读文件都按“没有已有宽度”处理。
            existing = None
        if existing is not None:
            # 被新产物取代的旧产物应当替换，而不是拒绝。下方两项拒绝条件过去都是无条件触发，提示信息
            # 要求调用方先备份文件，再手动删除。这样一来，只要任一运行通道持有旧产物，校正后的校准
            # 在人工处理前就无法使用：2026-08-30，us_firm_characteristics 的整个共形阶段因此中断——
            # 52 次回测全部受影响，11 个成本水平全部受影响，包括规范 rank-1；恢复过程需要手动移动
            # 11 个文件。校准修正本来就应该取代旧产物，因此由写入方执行替换。
            #
            # `immutable` 必须保留旧行为：锁定产物由摘要固定，若静默重写，就会破坏其原本要保持的固定摘要。
            legacy = "calibration_version" not in existing.columns
            versions = set() if legacy else set(existing["calibration_version"].unique().to_list())
            superseded = legacy or (versions and versions != {CALIBRATION_VERSION})
            if superseded and immutable:
                raise ValueError(
                    f"locked conformal artifact at {path} holds a superseded calibration "
                    f"{sorted(versions) or 'with no version column'}; it cannot be rewritten "
                    "in place because the lock pins it by digest"
                )
            if superseded:
                existing = None
        if existing is not None:
        # 此处直接比较 alpha 浮点值没有问题：写入为 Float64，读回也为 Float64，通过 parquet 往返后两侧的位表示完全一致。
            same_alpha = existing.filter(pl.col("alpha") == alpha)
            if immutable and not same_alpha.is_empty():
                from case_studies.utils.artifact_digest import value_digest

                if value_digest(same_alpha) != value_digest(new_widths):
                    raise ValueError(f"locked conformal artifact conflicts with {path}")
                return
            keep = existing.filter(pl.col("alpha") != alpha)
            merged = pl.concat([keep, new_widths], how="diagonal_relaxed")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        merged.write_parquet(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _expanding_calibration(frame: pl.DataFrame, *, alpha: float) -> pl.DataFrame:
    """对每个网格步，返回截至该步（含）所有残差的分位数和计数。

    ``frame`` 中每个不同的 ``step`` 对应一行，内容仅包含调用方处于该步时已经知道的信息。禁运由
    读取此表的 as-of 联接应用，而不是在此处应用，因此该表构造可同时用于逐实体校准和汇总校准。
    """
    ordered = frame.sort("step")
    window = max(ordered.height, 1)
    return (
        ordered.with_columns(
            cal_q=pl.col("abs_resid").rolling_quantile(
                quantile=1.0 - alpha,
                window_size=window,
                min_samples=1,
                interpolation="higher",
            ),
            cal_n=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32),
        )
        .group_by("step", maintain_order=True)
        .agg(cal_q=pl.col("cal_q").last(), cal_n=pl.col("cal_n").last())
        .with_columns(pl.col("step").cast(pl.Int64))
    )


def walk_forward_widths(
    preds: pl.DataFrame,
    *,
    id_col: str,
    alpha: float,
    min_calibration_n: int,
    embargo_steps: int,
    context: str,
) -> pl.DataFrame:
    """返回 ``walk_forward_v3`` 规则能够校准的每个 (timestamp, entity) 对应的宽度。

    ``preds`` 使用规范列名，``id_col`` 指定实体列；从磁盘读取预测产物、校验并重命名的工作都由调用
    方负责。将其拆分为独立函数后，笔记本报告的覆盖率就能在这些实际宽度上测量，而不必使用一套
    不同规则的估计器重新计算。

    返回 ``[timestamp, <id_col>, fold_id, width, alpha, calibration_n, calibration_scope,
    calibration_version]``；每个通过预热要求的决策对应一行。
    """
    preds = preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())
    if preds.is_empty():
        raise ValueError(f"{context}: no residuals to calibrate on")

    # 禁运值以数据步数表示，因此要根据预测集合自身网格中的时间戳位置应用，而不是按日历计算。
    # 网格中的缺口就是数据缺口；“向前回退 h 步”应跨过该缺口。
    grid = preds.select("timestamp").unique().sort("timestamp").with_row_index("step")
    preds = preds.join(grid, on="timestamp", how="inner")

    # 实体字面值沿用源列的 dtype，而不使用 polars 从 Python 值推断的类型。`join_asof` 会按 dtype 比较
    # `by` 列，不一致时会报错；以整数标识为键的面板（例如 us_firm_characteristics 中的 permno）
    # 若不标注字面值类型，就会推断为 Int32，而源列为 UInt32。
    entity_dtype = preds.schema[id_col]
    per_entity = pl.concat(
        [
            _expanding_calibration(group, alpha=alpha).with_columns(
                pl.lit(entity, dtype=entity_dtype).alias(id_col)
            )
            for (entity,), group in preds.group_by([id_col], maintain_order=True)
        ]
    )
    pooled = _expanding_calibration(preds, alpha=alpha)

    targets = (
        preds.select("timestamp", id_col, "fold_id", "step")
        .unique()
        .with_columns(known_by=pl.col("step").cast(pl.Int64) - embargo_steps)
        # 数据必须全局有序，且实体内部也有序：指定 `by` 分组后，join_asof 无法验证排序；若某组未排序，
        # 就会静默地匹配到错误行。
        .sort(id_col, "known_by")
    )
    # polars 对每个带 `by=` 的 `join_asof` 都会输出
    # "Sortedness of columns cannot be checked when 'by' groups provided"，与调用方所做的处理无关。
    # 这说明的是 polars 无法验证什么，而不是当前数据帧的状态：上方已按复合键（`by=`）排序了联接两侧，并为
    # 汇总联接按 `step` 排序，具体原因已在相应注释中说明。实测：只有带 `by=` 时才会输出该信息；
    # 不带它时不会输出；对联接键调用 `set_sorted()` 也无法抑制。因此无法在保证正确的同时让其不
    # 输出。警告抑制只限定在此处，而不加入笔记本的全局警告策略，以免在其他有意义的场景中一并隐藏。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sortedness of columns cannot be checked",
            category=UserWarning,
        )
        resolved = (
            targets.join_asof(
                per_entity.sort("step").rename(
                    {"cal_q": "entity_q", "cal_n": "entity_n", "step": "entity_step"}
                ),
                left_on="known_by",
                right_on="entity_step",
                by=id_col,
                strategy="backward",
            )
            .sort("known_by")
            .join_asof(
                pooled.sort("step").rename(
                    {"cal_q": "pooled_q", "cal_n": "pooled_n", "step": "pooled_step"}
                ),
                left_on="known_by",
                right_on="pooled_step",
                strategy="backward",
            )
        )

    enough_own = pl.col("entity_n") >= min_calibration_n
    enough_pooled = pl.col("pooled_n") >= min_calibration_n
    widths = (
        resolved.with_columns(
            width=pl.when(enough_own)
            .then(2.0 * pl.col("entity_q"))
            .when(enough_pooled)
            .then(2.0 * pl.col("pooled_q"))
            .otherwise(None),
            calibration_n=pl.when(enough_own)
            .then(pl.col("entity_n"))
            .otherwise(pl.col("pooled_n")),
            calibration_scope=pl.when(enough_own)
            .then(pl.lit("symbol"))
            .otherwise(pl.lit("pooled")),
        )
        .drop_nulls("width")
        .with_columns(
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        )
        .select(
            "timestamp",
            id_col,
            "fold_id",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
        )
        .sort("timestamp", id_col)
    )

    if widths.is_empty():
        raise ValueError(
            f"{context}: no decision clears a warm-up of "
            f"min_calibration_n={min_calibration_n} residuals plus an embargo of "
            f"{embargo_steps} steps"
        )
    return widths


def compute_conformal_widths(
    case_study: str,
    prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    write: bool = True,
    case_dir: Path | None = None,
    label: str | None = None,
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    """计算并可选持久化扩展式滚动前向共形宽度。

    对每个可完成校准的 (timestamp, entity) 返回一行，列为
    ``[timestamp, <id_col>, fold_id, width, alpha,
    calibration_n, calibration_scope, calibration_version]``。

    每折遵循同一校准规则：时刻 ``t``、实体 ``s`` 的宽度，是该实体 ``s`` 所有时间戳不晚于
    ``t − h`` 的残差 ``|y_true − y_score|`` 的 ``2·q_{1-α}`` 分位数；其中 ``h`` 是以预测数据步
    数计的仓位校准滞后。既往各折的残差和当前折截至当时已产生的残差都可以使用，因此最早一折预
    热后即可交易，而不必完全停用。

    ``h`` 是仓位校准滞后。对于跨度至少为一步的标签，它与 :func:`compute_holdout_conformal_widths`
    在验证集/留出集边界使用的步数相同：时刻 ``t'`` 的残差取决于区间 ``(t', t'+h]`` 内实现的收益，
    因此若 ``t' + h > t``，就会包含决策时点之后的信息。对于零跨度标签，校准滞后则多一步：虽然
    残差没有向前延伸，但仓位为 ``t`` 时仍无法提前获知 ``t`` 的残差。可直接传入
    ``embargo_steps``，也可传入 ``label``，由 :func:`sizing_conformal_lag` 提供相应值。

    某实体可用残差少于 ``min_calibration_n`` 时，会使用所有实体可用残差的汇总分位数，因此分配过
    程不会静默剔除尚未完成校准的实体，进而改变所选资产组合。

    写入时会区分 alpha（见模块文档）：同一预测哈希下，已有 ``conformal_widths.parquet`` 中其他 alpha
    的行会保留；当前 ``alpha`` 对应的行会替换。

    若既未提供 ``embargo_steps``，也未提供带有已审定禁运值的 ``label``；或
    ``embargo_steps`` 小于一步；或没有任何 (timestamp, entity) 对通过预热要求，则抛出 ``ValueError``。

    一步是最小值，且不是 :data:`HOLDOUT_CONFORMAL_EMBARGO_STEPS` 记录的同一指标——见
    :func:`sizing_conformal_lag`。两者可能不一致时，应传入该函数的结果，而不是直接使用禁运表中的值。
    """
    pred_dir = _predictions_dir(case_study, prediction_hash, case_dir=case_dir)
    pred_path = pred_dir / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.parquet not found: {pred_path}")

    if embargo_steps is None:
        if label is None:
            raise ValueError(
                f"{case_study}/{prediction_hash}: conformal calibration needs the label "
                "horizon as an embargo - pass embargo_steps, or label to look up the "
                "reviewed value"
            )
        # 使用仓位校准滞后，而不是留出集禁运表：零跨度标签上两者不同，且此处要用的是实际用于仓位
        # 规模设定的估计器。
        embargo_steps = sizing_conformal_lag(case_study, label)
    if embargo_steps < 1:
        raise ValueError(
            f"{case_study}/{prediction_hash}: embargo_steps={embargo_steps} would calibrate "
            "on a residual that is not yet realized at the decision it sizes"
        )

    preds = pl.read_parquet(pred_path)
    legacy_present = {k: v for k, v in _LEGACY_RENAME.items() if k in preds.columns}
    if legacy_present:
        preds = preds.rename(legacy_present)
    src_id_col = _detect_id_col(preds.columns)
    # 输出采用规范字段 "symbol" 作为键，与 backtest_loaders 的规范化方式一致。
    if src_id_col != "symbol":
        preds = preds.rename({src_id_col: "symbol"})
    id_col = "symbol"

    required = {"timestamp", id_col, "y_true", "y_score", "fold_id"}
    missing = required - set(preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{prediction_hash}: predictions.parquet missing "
            f"columns {sorted(missing)}; got {preds.columns}"
        )

    widths = walk_forward_widths(
        preds,
        id_col=id_col,
        alpha=alpha,
        min_calibration_n=min_calibration_n,
        embargo_steps=embargo_steps,
        context=f"{case_study}/{prediction_hash}",
    )

    if write:
        # `pred_dir` 会遵循读取预测时使用的 `case_dir` 覆盖值；若不带该覆盖重新计算路径，宽度就会写入
        # 无关的运行日志目录。
        _write_widths(pred_dir / "conformal_widths.parquet", widths, alpha)

    return widths


def compute_holdout_conformal_widths(
    case_study: str,
    val_prediction_hash: str,
    holdout_prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    embargo_steps: int = 0,
    write: bool = True,
    immutable: bool = False,
) -> pl.DataFrame:
    """计算留出窗口内逐标的汇总分割共形宽度。

    校准集：验证集预测集合对应的所有验证残差，并在每个标的内部跨折汇总。预测集：留出预测 parquet
    中的每个 (timestamp, symbol) 对。

    每个标的的汇总分位数 q_{1-α}(|y_true - y_score|) 会广播到该标的整个留出窗口。若某标的的验证
    残差少于 ``min_calibration_n``，则使用所有经过禁运处理的验证残差计算汇总宽度。

    ``embargo_steps`` 表示从校准集中删除末尾 ``embargo_steps`` 个不同的验证时间戳。当标签具有非零
    远期收益跨度 ``h`` 时必须设置此值：验证时间戳 ``t`` 上的残差取决于区间 ``(t, t+h]`` 内实现
    的收益；若 ``t+h`` 落入留出窗口，残差就会将留出期价格信息泄漏到校准集中。应将此值设为标签
    跨度对应的数据步数，例如：日历日频下 ``fwd_ret_21d`` 为 ``21``；8 小时频率的加密货币数据中
    ``fwd_ret_24h`` 为 ``3``；15 分钟 bar 上的 ``fwd_ret_15m`` 为 ``1``。

    输出 schema 与验证集的 ``compute_conformal_widths`` 相同：
    ``[timestamp, symbol, fold_id, width, alpha, calibration_n]``；其中 ``fold_id = -1`` 是哨兵值，
    表示“留出集，不按折划分”。此外还会写入两个仅此函数能够提供的来源信息列。

    ``calibration_source`` 记录 ``val_prediction_hash``，``calibration_embargo_steps`` 记录
    ``embargo_steps``。这两个值都是本函数的参数，但此前未写入产物，所以文件无法说明它由哪组验证
    预测校准、采用了何种禁运；而 ``fold_id = -1`` 和当前 ``calibration_version`` 适用于任何基于
    验证集校准的宽度文件。使用了其他模型的宽度，或同一模型但采用不同禁运值的宽度，都会通过
    ``case_studies/research/strategy.py`` 中留出集保护逻辑当时能检查的所有标记。写入这两项来源
    信息后，就可以从文件本身核实校准依据，而不必追溯写入文件时的调用。
    """
    val_dir = _predictions_dir(case_study, val_prediction_hash)
    val_path = val_dir / "predictions.parquet"
    if not val_path.exists():
        raise FileNotFoundError(f"val predictions.parquet not found: {val_path}")

    val_preds = pl.read_parquet(val_path)
    legacy_val = {k: v for k, v in _LEGACY_RENAME.items() if k in val_preds.columns}
    if legacy_val:
        val_preds = val_preds.rename(legacy_val)
    src_id_val = _detect_id_col(val_preds.columns)
    if src_id_val != "symbol":
        val_preds = val_preds.rename({src_id_val: "symbol"})

    required = {"timestamp", "symbol", "y_true", "y_score"}
    missing = required - set(val_preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: val predictions.parquet missing "
            f"columns {sorted(missing)}; got {val_preds.columns}"
        )

    val_preds = val_preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())

    if embargo_steps > 0:
        unique_ts = sorted(val_preds.select("timestamp").unique().to_series().to_list())
        if len(unique_ts) <= embargo_steps:
            raise ValueError(
                f"{case_study}/{val_prediction_hash}: embargo_steps={embargo_steps} "
                f">= n_val_timestamps={len(unique_ts)}; no calibration data left "
                f"after embargo"
            )
        cutoff_ts = unique_ts[-embargo_steps - 1]
        val_preds = val_preds.filter(pl.col("timestamp") <= cutoff_ts)

    per_symbol_widths = (
        val_preds.group_by("symbol")
        .agg(
            q=pl.col("abs_resid").quantile(1.0 - alpha, interpolation="higher"),
            calibration_n=pl.len(),
        )
        .filter(pl.col("calibration_n") >= min_calibration_n)
        .with_columns(
            width=2.0 * pl.col("q"),
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_scope=pl.lit("symbol"),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        )
        .select(
            "symbol",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
        )
    )

    if val_preds.height < min_calibration_n:
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: only {val_preds.height} embargoed "
            f"validation residuals; need at least {min_calibration_n}"
        )

    ho_dir = _predictions_dir(case_study, holdout_prediction_hash)
    ho_path = ho_dir / "predictions.parquet"
    if not ho_path.exists():
        raise FileNotFoundError(f"holdout predictions.parquet not found: {ho_path}")

    ho_preds = pl.read_parquet(ho_path)
    legacy_ho = {k: v for k, v in _LEGACY_RENAME.items() if k in ho_preds.columns}
    if legacy_ho:
        ho_preds = ho_preds.rename(legacy_ho)
    src_id_ho = _detect_id_col(ho_preds.columns)
    if src_id_ho != "symbol":
        ho_preds = ho_preds.rename({src_id_ho: "symbol"})

    ho_required = {"timestamp", "symbol"}
    ho_missing = ho_required - set(ho_preds.columns)
    if ho_missing:
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: holdout predictions.parquet "
            f"missing columns {sorted(ho_missing)}; got {ho_preds.columns}"
        )

    ho_keys = ho_preds.select("timestamp", "symbol").unique()
    missing_symbols = (
        ho_keys.select("symbol")
        .unique()
        .join(per_symbol_widths.select("symbol"), on="symbol", how="anti")
    )
    if not missing_symbols.is_empty():
        pooled_q = val_preds["abs_resid"].quantile(1.0 - alpha, interpolation="higher")
        if pooled_q is None:
            raise ValueError(
                f"{case_study}/{val_prediction_hash}: holdout pooled quantile is undefined"
            )
        pooled = missing_symbols.with_columns(
            width=pl.lit(2.0 * float(pooled_q), dtype=pl.Float64),
            alpha=pl.lit(alpha, dtype=pl.Float64),
            calibration_n=pl.lit(val_preds.height, dtype=pl.UInt32),
            calibration_scope=pl.lit("pooled"),
            calibration_version=pl.lit(CALIBRATION_VERSION),
        ).select(per_symbol_widths.columns)
        per_symbol_widths = pl.concat([per_symbol_widths, pooled], how="vertical_relaxed")

    widths = (
        ho_keys.join(per_symbol_widths, on="symbol", how="inner")
        .with_columns(
            fold_id=pl.lit(-1, dtype=pl.Int64),
            calibration_source=pl.lit(val_prediction_hash, dtype=pl.Utf8),
            calibration_embargo_steps=pl.lit(int(embargo_steps), dtype=pl.Int64),
        )
        .select(
            "timestamp",
            "symbol",
            "fold_id",
            "width",
            "alpha",
            "calibration_n",
            "calibration_scope",
            "calibration_version",
            "calibration_source",
            "calibration_embargo_steps",
        )
        .sort("timestamp", "symbol")
    )

    if widths.is_empty():
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: pooled-width join with "
            f"holdout predictions produced no rows. Holdout symbol set may not "
            f"overlap with val-calibrated symbols."
        )

    if write:
        out = ho_dir / "conformal_widths.parquet"
        _write_widths(out, widths, alpha, immutable=immutable)

    return widths


def load_conformal_widths(
    case_study: str,
    prediction_hash: str,
    *,
    alpha: float | None = None,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    calibration_version: str = CALIBRATION_VERSION,
    label: str | None = None,
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    """加载已持久化的宽度；若提供 alpha，则按该值筛选。

    文件不存在时，会通过 ``compute_conformal_widths`` 自动生成 ``conformal_widths.parquet``，使
    conformal_weighted 分配器无需单独执行宽度 bootstrap 步骤，即可在规范扫描中端到端运行。自动生
    成时只计算默认 alpha；若调用方要在新的预测集合上使用非默认 alpha，应预先计算宽度。
    """
    path = _predictions_dir(case_study, prediction_hash) / "conformal_widths.parquet"

    def _generate() -> None:
        compute_conformal_widths(
            case_study,
            prediction_hash,
            min_calibration_n=min_calibration_n,
            label=label,
            embargo_steps=embargo_steps,
        )

    if not path.exists():
        _generate()
    df = pl.read_parquet(path)

    # 仅包含已被取代校准规则的产物会重新生成，而不是被拒绝。过去只有文件不存在时才自动生成，因此
    # 若某个运行通道已在规则修正前算过宽度，就无法继续：读取时会报
    # "No widths for calibration_version=..."，写入时又会拒绝混合版本，唯一办法是手动移走该文件。
    # 这种循环此前已发生多次。每次调用方真正需要的都是重新生成；这样做是安全的，因为预测集合未变，
    # 变化的只是用于校准该集合的规则。
    #
    # 仅当请求的是 CURRENT 版本时才这样处理。若调用方指定旧版本，它是在查询历史，此时应如实返回空结果。
    stale = (
        "calibration_version" not in df.columns
        or df.filter(pl.col("calibration_version") == calibration_version).is_empty()
    )
    if stale and calibration_version == CALIBRATION_VERSION:
        _generate()
        df = pl.read_parquet(path)

    if "calibration_version" not in df.columns:
        raise ValueError(
            f"Legacy conformal artifact at {path}; preserve and regenerate it before use"
        )
    df = df.filter(pl.col("calibration_version") == calibration_version)
    if df.is_empty():
        raise ValueError(f"No widths for calibration_version={calibration_version!r} in {path}")
    if alpha is not None:
        available = sorted(set(df["alpha"].to_list()))
        df = df.filter(pl.col("alpha") == alpha)
        if df.is_empty():
            raise ValueError(f"No widths at alpha={alpha} in {path}; available alphas: {available}")
    return df


def coverage_summary(case_study: str, prediction_hash: str, *, alpha: float | None = None) -> dict:
    """逐折报告覆盖率和宽度离散程度的诊断指标（无副作用）。"""
    pred_dir = _predictions_dir(case_study, prediction_hash)
    preds = pl.read_parquet(pred_dir / "predictions.parquet")
    src_id_col = _detect_id_col(preds.columns)
    # 宽度文件始终使用规范字段 "symbol"（见 compute_conformal_widths）。
    widths = load_conformal_widths(case_study, prediction_hash, alpha=alpha)
    id_col = "symbol"

    n_total = preds[src_id_col].n_unique()
    folds = sorted(widths["fold_id"].unique().to_list())
    by_fold = []
    for k in folds:
        wk = widths.filter(pl.col("fold_id") == k).select(id_col, "width").unique()
        n_with = wk.height
        w_min = float(wk["width"].min()) if n_with else float("nan")
        w_max = float(wk["width"].max()) if n_with else float("nan")
        by_fold.append(
            {
                "fold_id": k,
                "n_with_width": n_with,
                "n_total": n_total,
                "frac_covered": n_with / n_total if n_total else 0.0,
                "mean_width": float(wk["width"].mean()) if n_with else float("nan"),
                "median_width": float(wk["width"].median()) if n_with else float("nan"),
                "width_p10": float(wk["width"].quantile(0.10)) if n_with else float("nan"),
                "width_p90": float(wk["width"].quantile(0.90)) if n_with else float("nan"),
                "max_min_ratio": (w_max / max(w_min, 1e-12)) if n_with else float("nan"),
            }
        )
    return {
        "case_study": case_study,
        "prediction_hash": prediction_hash,
        "id_col": id_col,
        "n_entities": n_total,
        "n_folds_with_widths": len(folds),
        "by_fold": by_fold,
    }

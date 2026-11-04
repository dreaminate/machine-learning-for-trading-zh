"""注册表完整性检查与存在即跳过逻辑。

为各模型族（linear、gbm、tabular_dl、deep_learning、latent_factors、causal_dml）和
回测流程统一提供“是否应训练此配置？”的判断入口。

约定
----
每个训练 notebook 都应对每项配置进行检查：

    spec = build_training_spec(...)
    status = training_run_status(CASE_STUDY_ID, spec)
    if status.complete and not FORCE_RETRAIN:
        print(f"  {cfg['config_name']}: SKIP — {status.summary()}")
        continue
    if status.partial:
        print(f"  {cfg['config_name']}: RETRAIN — {status.summary()}")
    # ... train and register

每次回测扫描都应对每个变体进行检查：

    strategy_spec = build_backtest_spec(...)
    status = backtest_run_status(CASE_STUDY_ID, pred_hash, strategy_spec)
    if status.complete and not FORCE_REBACKTEST:
        print(f"  {variant_name}: SKIP — backtest already complete")
        continue
    # ... run backtest

理由
----
大型扫描（在有 920 万行的 us_equities_panel 上运行 GBM、nasdaq100 microstructure、
以及深度学习模型族）可能耗时数小时。正确性修复、运行中断或增加配置后从头重跑都会浪费
计算资源。若 training_hash 已有完整制品，再次训练毫无意义——哈希本身就是身份。只要该哈希
存在且包含所有预期制品，结果就可复现，也可以复用。

只有以下情况才有正当理由重新训练：
1. 修复或配置变更产生了新哈希（自动处理）。
2. 现有制品已损坏或只写入了一部分。
3. 明确设置 FORCE_RETRAIN=True，以便调试。

部分状态处理
------------
若部分制品存在但并不齐全（例如有 training_runs 行，却没有 predictions.parquet），则报告
该部分状态并重新训练。绝不静默复用不完整状态，否则结果会造成误导（例如 ic_mean 仍在，预测
数据却已不存在）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .specs import backtest_hash_from_parts, training_hash_from_spec
from .store import (
    _backtest_dir,
    _case_dir,
    _open_registry,
    _prediction_dir,
)


@dataclass(frozen=True)
class PredictionCoverage:
    """预测覆盖范围中预期值与实际值的精确对照证据。

    ``expected`` 是模型族自身的目标集合。``_prepare_expected_keys`` 根据适配器准备的各折输入，
    并应用模型自身的资格筛选后构建该集合；因此此处的 ``complete`` 表示“本次运行产出了其预定
    目标”，并不表示“本次运行覆盖了声明的整个总体”，也无法表示这一点，因为比较中根本没有
    纳入声明总体。一个缩小了自身目标集合的序列模型，在此处会得出 ``complete``；但对于同一批
    预测，调用 :func:`notebook_contracts.measure_prediction_cross_sections` 测得的覆盖率只有
    50.9%。在 ``sp500_equity_option_analytics`` 中，所有140个不符合资格的成员在此都有一行
    显示 ``complete`` 且 ``n_missing = 0``。

    虽然会存储 ``status``，但已存储的记录只可能显示 ``complete``：注册时若评估不完整就会抛出
    异常，且生产环境中 ``allow_partial`` 都默认为 False，因此不完整的评估会在写入记录前被
    拒绝。读取方应检查各项计数，而非只看判定结果；:func:`notebook_contracts.incompletely_registered_predictions`
    便采用这种方式。不过，就当前语料而言，这改变的是读取方式，而非能看到的结果。此处每个计数
    和摘要都根据同一 ``expected_keys`` 计算，因此当前全部 6,480 行的计数、摘要与 ``status``
    一致；只有当有其他流程选择记录缺失数量而非拒绝时，才可能出现不一致。
    """

    expected_key_digest: str
    actual_key_digest: str
    n_expected: int
    n_actual: int
    n_duplicates: int
    n_missing: int
    n_extra: int
    n_null: int
    n_non_finite: int
    n_folds_expected: int
    n_folds_actual: int
    schema_json: str
    status: str

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    def as_dict(self) -> dict[str, str | int]:
        return {
            "expected_key_digest": self.expected_key_digest,
            "actual_key_digest": self.actual_key_digest,
            "n_expected": self.n_expected,
            "n_actual": self.n_actual,
            "n_duplicates": self.n_duplicates,
            "n_missing": self.n_missing,
            "n_extra": self.n_extra,
            "n_null": self.n_null,
            "n_non_finite": self.n_non_finite,
            "n_folds_expected": self.n_folds_expected,
            "n_folds_actual": self.n_folds_actual,
            "schema_json": self.schema_json,
            "status": self.status,
        }


# 每个生成的摘要都会标记 `_canonical_key_column` 所采用的格式。
# `k1` 是该函数在规范化时间列之前所用的格式：此时 `Date` 会显示为 `2016-01-29`，
# 同一时刻的 `Datetime("ms")` 则显示为 `2016-01-29 00:00:00.000`，因此相同键集合
# 会产生两种不同摘要。每当 `_canonical_key_column` 的输出格式变化时，应递增
# `KEY_DIGEST_RENDERING`；同时保留 `_canonical_key_column` 对旧格式的支持，以便识别升级前生成的摘要。
KEY_DIGEST_RENDERING = "k2"
LEGACY_KEY_DIGEST_RENDERING = "k1"


def _prediction_key_columns(frame) -> tuple[str, ...]:
    columns = set(frame.columns)
    entities = [name for name in ("symbol", "product") if name in columns]
    if len(entities) != 1:
        raise ValueError("prediction coverage requires exactly one of symbol or product")
    return (
        entities[0],
        *(("position",) if "position" in columns else ()),
        "timestamp",
        "fold_id",
    )


def _canonical_key_frame(
    frame,
    key_columns: tuple[str, ...] | None = None,
    *,
    rendering: str = KEY_DIGEST_RENDERING,
):
    import polars as pl

    if not isinstance(frame, pl.DataFrame):
        frame = pl.from_pandas(frame)
    if "fold" in frame.columns and "fold_id" not in frame.columns:
        frame = frame.rename({"fold": "fold_id"})
    if key_columns is None:
        key_columns = _prediction_key_columns(frame)
    required = set(key_columns)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"prediction coverage requires columns {sorted(required)}; missing {missing}"
        )
    return frame.select(
        *(_canonical_key_column(frame, name, rendering=rendering) for name in key_columns)
    )


def _canonical_key_column(frame, name: str, *, rendering: str = KEY_DIGEST_RENDERING):
    """生成统一格式的键列，使来自不同路径的两个数据框可以据此连接。

    若直接将时间列转换为 String，结果格式取决于原始 dtype：`Date` 会变为 `2016-01-29`，
    同一时刻的 `Datetime("ms")` 则会变为 `2016-01-29 00:00:00.000`。两者无法连接；
    因此将注册表数据框与数据集数据框连接时，会报告预期行全部缺失、实际行全部多出——这会
    显示为 100% 不匹配，看似数据有误，实际是 dtype 不同导致。模型族运行器不会遇到此问题，
    因为其两个数据框都来自同一数据源。

    因此，所有时间 dtype 都先统一转换为 UTC 微秒精度，使格式由本函数决定，而不受生成数据框的
    加载器影响。

    *rendering* 用于选择要采用的格式版本。`k1` 表示本函数在规范化时间字段前使用的格式；保留
    它是为了能通过两种格式分别重算，识别未记录格式版本的存储摘要，而非擅自假定其属于其中一种。
    """
    import polars as pl

    if name == "fold_id":
        return pl.col(name).cast(pl.Int64)
    if rendering == LEGACY_KEY_DIGEST_RENDERING:
        return pl.col(name).cast(pl.String)
    dtype = frame.schema[name]
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return pl.col(name).cast(pl.Datetime("us")).cast(pl.String).alias(name)
    return pl.col(name).cast(pl.String)


def key_digest_value(digest: str) -> str:
    """*digest* 去掉格式前缀后的值；不同格式摘要会在此部分进行比较。"""
    _, sep, value = str(digest).partition(":")
    return value if sep else str(digest)


def key_digest_rendering(digest: str, *, expected_keys=None) -> str | None:
    """确定 *digest* 使用了哪种格式；无法确定时返回 ``None``。

    不带前缀的摘要是在格式版本前缀引入之前写入的，仅能说明这一点：2026-09-07 对全体存储摘要
    的测量显示，4,469 个摘要中有 4,303 个符合当前格式，另外 166 个（全部来自
    `us_equities_panel`）符合 `k1`，而这 4,469 个摘要都没有前缀。因此，若将无前缀摘要都
    当作 `k1`，就会把其中 4,303 行误判为格式发生变化，并拒绝其后登记的检查点。

    也可传入 *expected_keys*，通过实际计算确定格式：使用每种已知格式分别为键数据框计算摘要，
    与 *digest* 匹配的格式就是其生成格式。若两种都不匹配，说明两个数据框的键不同，这是另一
    个问题；此时返回 ``None``，而不做猜测。
    """
    prefix, sep, _ = str(digest).partition(":")
    if sep:
        return prefix
    if expected_keys is None:
        return None
    for rendering in (KEY_DIGEST_RENDERING, LEGACY_KEY_DIGEST_RENDERING):
        if key_digest_value(coverage_key_digest(expected_keys, rendering=rendering)) == str(digest):
            return rendering
    return None


def coverage_key_digest(expected_keys, *, rendering: str = KEY_DIGEST_RENDERING) -> str:
    """*expected_keys* 在 *rendering* 格式下计算得到的覆盖键摘要。"""
    frame = _canonical_key_frame(expected_keys, rendering=rendering)
    return _key_digest(frame, tuple(frame.columns), rendering=rendering)


def require_comparable_key_digests(digests, *, what: str, expected_keys=None) -> None:
    """拒绝将不同格式下计算的摘要视为可比较。

    即使键集合相同，不同格式生成的两个摘要也会不相等，但摘要本身不会说明原因。因此格式变化会
    造成静默错分，而非触发错误。若下游使用方按资格摘要对预测分组，就会报告数量超过实际值的
    多个约定，并误告读者：在完全相同的行上评分的两个检查点不可比较。

    在提交 #1065 时测得：若按存储摘要统一格式对每个注册表分组，sp500_options 中一组、
    us_firm_characteristics 中一组、cme_futures 中两组会被拆分，但没有任何错误抛出——使用方的
    防护仅会拒绝 `n_expected`、`n_actual` 或 `n_folds` 不一致的分组，而拆分后的两半在这三项上
    恰好都一致。

    只比较能够确定格式版本的摘要。若某个摘要未记录格式，且无法根据 *expected_keys* 确定，就
    不对此作判断；拒绝此类摘要会使当前全体数据均无法通过。
    """
    renderings = sorted(
        {
            rendering
            for digest in digests
            if digest
            for rendering in (key_digest_rendering(str(digest), expected_keys=expected_keys),)
            if rendering is not None
        }
    )
    if len(renderings) > 1:
        raise ValueError(
            f"{what} spans coverage-key renderings {renderings}, so its digests cannot be "
            "compared: two digests taken under different renderings are unequal whatever "
            "their key sets. Re-register the rows written under the older rendering, or "
            "compare within one rendering."
        )


def _key_digest(frame, key_columns: tuple[str, ...], rendering: str = KEY_DIGEST_RENDERING) -> str:
    from case_studies.utils.artifact_digest import value_digest

    return f"{rendering}:{value_digest(frame, key_columns)}"


def evaluate_prediction_coverage(expected_keys, predictions) -> PredictionCoverage:
    """精确比较预测键与有限分数，不修改存储内容。"""
    import polars as pl

    expected = _canonical_key_frame(expected_keys)
    key_columns = tuple(expected.columns)
    actual = _canonical_key_frame(predictions, key_columns)
    if expected.n_unique(key_columns) != expected.height:
        raise ValueError("expected prediction coverage keys must be unique")

    unique_actual = actual.unique(key_columns)
    n_duplicates = actual.height - unique_actual.height
    n_missing = expected.join(unique_actual, on=key_columns, how="anti").height
    n_extra = unique_actual.join(expected, on=key_columns, how="anti").height

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)
    score_col = "y_score" if "y_score" in predictions.columns else "prediction"
    if score_col not in predictions.columns:
        raise ValueError("prediction coverage requires y_score or prediction")
    score = predictions.get_column(score_col).cast(pl.Float64, strict=False)
    n_null = score.null_count()
    n_non_finite = (score.is_not_null() & ~score.is_finite()).sum()
    expected_digest = _key_digest(expected, key_columns)
    actual_digest = _key_digest(unique_actual, key_columns)
    complete = not any((n_duplicates, n_missing, n_extra, n_null, n_non_finite)) and (
        expected_digest == actual_digest
    )
    return PredictionCoverage(
        expected_key_digest=expected_digest,
        actual_key_digest=actual_digest,
        n_expected=expected.height,
        n_actual=actual.height,
        n_duplicates=n_duplicates,
        n_missing=n_missing,
        n_extra=n_extra,
        n_null=n_null,
        n_non_finite=int(n_non_finite),
        n_folds_expected=expected.get_column("fold_id").n_unique(),
        n_folds_actual=actual.get_column("fold_id").n_unique(),
        schema_json=json.dumps(
            {name: str(dtype) for name, dtype in predictions.schema.items()},
            sort_keys=True,
            separators=(",", ":"),
        ),
        status="complete" if complete else "partial",
    )


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingRunStatus:
    """注册表中训练运行的完整性状态。

    字段
    ------
    training_hash : str
        来自规格的规范身份哈希。
    exists : bool
        若 training_runs 行存在则为 True。
    has_predictions : bool
        若至少存在一行 prediction_sets 记录则为 True。
    has_predictions_file : bool
        若磁盘上至少存在一个 predictions.parquet 文件则为 True。
    has_metrics : bool
        若预测记录含有 ic_mean 值则为 True。
    complete : bool
        若所有必需制品均存在则为 True。
    partial : bool
        若运行记录存在但部分制品缺失则为 True。
    missing : tuple[str, ...]
        缺失制品的名称。
    """

    training_hash: str
    exists: bool
    has_predictions: bool
    has_predictions_file: bool
    has_metrics: bool
    missing: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.missing and self.exists

    @property
    def partial(self) -> bool:
        return self.exists and bool(self.missing)

    def summary(self) -> str:
        if not self.exists:
            return f"no training_run for hash {self.training_hash[:12]}"
        if self.complete:
            return f"complete (hash={self.training_hash[:12]})"
        return f"partial (hash={self.training_hash[:12]}, missing: {', '.join(self.missing)})"


@dataclass(frozen=True)
class BacktestRunStatus:
    """注册表中回测运行的完整性状态。"""

    backtest_hash: str
    exists: bool
    has_returns: bool
    has_metrics: bool
    missing: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.missing and self.exists

    @property
    def partial(self) -> bool:
        return self.exists and bool(self.missing)

    def summary(self) -> str:
        if not self.exists:
            return f"no backtest_run for hash {self.backtest_hash[:12]}"
        if self.complete:
            return f"complete (hash={self.backtest_hash[:12]})"
        return f"partial (hash={self.backtest_hash[:12]}, missing: {', '.join(self.missing)})"


# ---------------------------------------------------------------------------
# 训练运行完整性
# ---------------------------------------------------------------------------


def training_run_status(
    case_study: str,
    spec: dict,
    *,
    require_metrics: bool = True,
    require_predictions_file: bool = True,
    case_dir: Path | None = None,
) -> TrainingRunStatus:
    """检查注册表中是否存在与指定规格匹配的训练运行。

    参数
    ----------
    case_study : str
        案例研究 ID。
    spec : dict
        完整训练规格（结构与 build_training_spec 生成的规格相同）。
    require_metrics : bool
        运行要被视为完整时，ic_mean 是否必须为非 NULL。默认为 True。因果 DML 运行记录在
        `causal_runs` 中，不经过此路径。
    require_predictions_file : bool
        predictions.parquet 是否必须存在于磁盘上。默认为 True。
    case_dir : Path, optional
        覆盖案例研究目录。

    返回
    -------
    TrainingRunStatus
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    t_hash = training_hash_from_spec(spec)

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT training_hash FROM training_runs WHERE training_hash = ?",
            (t_hash,),
        ).fetchone()
        exists = row is not None
        if not exists:
            return TrainingRunStatus(
                training_hash=t_hash,
                exists=False,
                has_predictions=False,
                has_predictions_file=False,
                has_metrics=False,
                missing=("training_run",),
            )

        # 预测集
        pred_hashes = [
            r[0]
            for r in db.execute(
                "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ?",
                (t_hash,),
            ).fetchall()
        ]
        has_predictions = len(pred_hashes) > 0

        # 预测指标
        has_metrics = False
        if has_predictions:
            # 获取任一 ic_mean 非空的预测记录
            q = (
                f"SELECT prediction_hash FROM prediction_metrics "
                f"WHERE prediction_hash IN ({','.join('?' * len(pred_hashes))}) "
                f"AND ic_mean IS NOT NULL"
            )
            m_rows = db.execute(q, tuple(pred_hashes)).fetchall()
            has_metrics = len(m_rows) > 0
    finally:
        db.close()

    # 检查磁盘上的 predictions.parquet 文件
    has_predictions_file = False
    if has_predictions:
        for ph in pred_hashes:
            f = _prediction_dir(case_dir, ph) / "predictions.parquet"
            if f.exists():
                has_predictions_file = True
                break

    missing = []
    if not has_predictions:
        missing.append("prediction_sets")
    if require_predictions_file and not has_predictions_file:
        missing.append("predictions.parquet")
    if require_metrics and not has_metrics:
        missing.append("ic_mean")

    return TrainingRunStatus(
        training_hash=t_hash,
        exists=exists,
        has_predictions=has_predictions,
        has_predictions_file=has_predictions_file,
        has_metrics=has_metrics,
        missing=tuple(missing),
    )


def skip_training_if_complete(
    case_study: str,
    spec: dict,
    *,
    force_retrain: bool = False,
    verbose: bool = True,
    **kwargs,
) -> TrainingRunStatus:
    """用于“是否应训练？”判断的便捷封装。

    返回状态。调用方应检查 ``status.complete`` 和 ``force_retrain``，据此决定是否跳过。

    当 ``verbose=True`` 时，会为部分完成或完整的运行打印一行状态，让交互式运行有可见反馈。

    示例
    -------
        status = skip_training_if_complete(CASE_STUDY_ID, spec,
                                          force_retrain=FORCE_RETRAIN)
        if status.complete and not FORCE_RETRAIN:
            print(f"  {cfg_name}: SKIP ({status.summary()})")
            continue
    """
    status = training_run_status(case_study, spec, **kwargs)
    if verbose:
        if status.complete and not force_retrain:
            return status  # 由调用方输出
        if status.partial:
            print(f"  WARNING: partial run detected, will retrain: {status.summary()}")
    return status


# ---------------------------------------------------------------------------
# 回测运行完整性
# ---------------------------------------------------------------------------


def backtest_run_status(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    require_metrics: bool = True,
    require_returns_file: bool = True,
    case_dir: Path | None = None,
) -> BacktestRunStatus:
    """检查注册表中是否存在与 prediction_hash 和 strategy_spec 匹配的回测运行。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    b_hash = backtest_hash_from_parts(prediction_hash, strategy_spec)

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE backtest_hash = ?",
            (b_hash,),
        ).fetchone()
        exists = row is not None
        if not exists:
            return BacktestRunStatus(
                backtest_hash=b_hash,
                exists=False,
                has_returns=False,
                has_metrics=False,
                missing=("backtest_run",),
            )

        has_metrics = False
        if require_metrics:
            # 除一种情况外，NULL sharpe 都表示“尚未在此运行指标计算”：引擎若因破产而停止，会有意
            # 将所有排名指标登记为 NULL，以免将破产账户与有偿付能力的账户放在一起排序。若将这种
            # 记录视为未完成，每次检查都会重新运行回测且永远无法完成，因此根据 `ruin` 区分二者。
            # 若注册表建立于该列出现之前，则没有 `ruin`；此时 NULL sharpe 仍表示尚未测量。
            has_ruin = "ruin" in {
                row[1] for row in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
            }
            measured = "sharpe IS NOT NULL OR ruin = 1.0" if has_ruin else "sharpe IS NOT NULL"
            m_row = db.execute(
                f"SELECT sharpe FROM backtest_metrics WHERE backtest_hash = ? AND ({measured})",
                (b_hash,),
            ).fetchone()
            has_metrics = m_row is not None
    finally:
        db.close()

    # 检查磁盘上的 returns.parquet 文件
    has_returns = (_backtest_dir(case_dir, b_hash) / "daily_returns.parquet").exists()

    missing = []
    if require_returns_file and not has_returns:
        missing.append("daily_returns.parquet")
    if require_metrics and not has_metrics:
        missing.append("sharpe")

    return BacktestRunStatus(
        backtest_hash=b_hash,
        exists=exists,
        has_returns=has_returns,
        has_metrics=has_metrics,
        missing=tuple(missing),
    )


def skip_backtest_if_complete(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    force_rebacktest: bool = False,
    verbose: bool = True,
    **kwargs,
) -> BacktestRunStatus:
    """用于“是否应执行回测？”判断的便捷封装。

    示例
    -------
        status = skip_backtest_if_complete(CASE_STUDY_ID, pred_hash, spec,
                                          force_rebacktest=FORCE_REBACKTEST)
        if status.complete and not FORCE_REBACKTEST:
            print(f"  {variant_name}: SKIP ({status.summary()})")
            continue
    """
    status = backtest_run_status(case_study, prediction_hash, strategy_spec, **kwargs)
    if verbose:
        if status.partial:
            print(f"  WARNING: partial backtest detected, will re-run: {status.summary()}")
    return status


__all__ = [
    "TrainingRunStatus",
    "BacktestRunStatus",
    "training_run_status",
    "skip_training_if_complete",
    "backtest_run_status",
    "skip_backtest_if_complete",
]

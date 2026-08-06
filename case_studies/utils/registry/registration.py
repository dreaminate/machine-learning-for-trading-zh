"""训练运行、预测集与回测运行的登记函数。"""

from __future__ import annotations

import logging
from pathlib import Path

from .specs import (
    _validate_spec,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    prediction_hash_from_parts,
    training_hash_from_spec,
)
from .store import (
    _backtest_dir,
    _case_dir,
    _git_hash,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _save_json,
    _save_parquet,
    _training_dir,
    _upsert_wide_metrics,
    _utc_now,
)

logger = logging.getLogger(__name__)

VALID_PREDICTION_SPLITS = frozenset({"validation", "holdout"})


# ---------------------------------------------------------------------------
# 登记：训练运行
# ---------------------------------------------------------------------------


def register_training_run(
    case_study: str,
    spec: dict,
    *,
    entry_point: str | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
) -> str:
    """登记训练运行并返回 training_hash。

    参数
    ----
    case_study : str
        案例 ID，例如 "etfs"。
    spec : dict
        定义身份并参与 hash 的配置。至少必须包含 ``family``、``label``、``seed``。
        省略 ``seed`` 时自动注入 DEFAULT_SEED（42）。
    entry_point : str, optional
        生成该运行的 notebook 或脚本路径。
    case_dir : Path, optional
        覆盖案例目录。
    started_at : str, optional
        训练开始时的 ISO 时间戳。
    elapsed_s : float, optional
        训练运行的实际耗时，单位为秒。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    spec = _validate_spec(spec)
    t_hash = training_hash_from_spec(spec)
    spec_json_str = canonical_json(spec)

    # 写入 spec.json，这是权威身份工件
    train_dir = _training_dir(case_dir, t_hash)
    _save_json(train_dir / "spec.json", spec)

    # 写入数据库
    db = _open_registry(case_dir)
    try:
        db.execute(
            """
            INSERT OR REPLACE INTO training_runs
            (training_hash, family, label, config_name,
             spec_json, created_at, git_commit, entry_point,
             started_at, elapsed_s)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t_hash,
                spec["family"],
                spec["label"],
                spec.get("config_name"),
                spec_json_str,
                _utc_now(),
                _git_hash(),
                entry_point,
                started_at,
                elapsed_s,
            ),
        )
        db.commit()
    finally:
        db.close()

    return t_hash


def register_epoch_checkpoint(
    case_study: str,
    *,
    family: str,
    library: str,
    config_name: str,
    label: str,
    n_folds: int,
    n_epochs: int | None,
    best_epoch: int,
    ic_mean: float,
    predictions,
    extra_params: dict | None = None,
    learning_curves=None,
    feature_sets: list[str] | None = None,
    entry_point: str | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
) -> str:
    """“每项配置、每个 epoch 检查点”共用的登记路径。

    供 ``tabular_dl`` 和 ``deep_learning`` 模型族使用。二者都逐配置执行
    walk-forward CV，在 validation 切片上评估各 epoch 检查点，并把最佳检查点
    预测登记为单个 prediction_set。training_hash 以*配置的* n_epochs 为键，
    而不是以运行后发现的最佳 epoch 为键。

    其他模型族使用各自的登记路径：
    - GBM 使用 ``register_gbm_result``，支持多个检查点、fold_metrics.parquet，
      并在 hash 字段中包含 checkpoint_interval。
    - 潜在因子通过 ``run_latent_factor_cv`` 内的 ``_register_model_predictions``
      就地登记，支持多模型和多 epoch。
    - 因果 DML 登记处理效应指标，而不是 IC 预测。

    参数
    ----
    case_study : str
        案例 ID，例如 "etfs"。
    family : str
        模型族，必须为 "deep_learning" 或 "tabular_dl"。用于设置 registry 的
        ``family`` 列，以及 ``build_training_spec`` 中模型族专用字段。
    library : str
        训练模型使用的库：deep_learning 对应 "pytorch"，tabular_dl 对应 "tabm"。
        在 FileNotFoundError 后备分支中写入 ``spec["library"]``。
    config_name : str
        preset 名称，例如 "lstm_h128"、"tabm_h256_m16"。
    label : str
        目标标签，例如 "fwd_ret_21d"。
    n_folds : int
        实际执行的 CV fold 数量。
    n_epochs : int | None
        preset YAML 中配置的总训练预算。该值写入 training_hash，使 hash 标识配置
        而非运行结果。传入 None 时不写入 hash，与历史上没有该字段的运行得到相同
        training_hash。
    best_epoch : int
        early-stopping 评估后发现的最佳检查点。只作为 prediction_set 的
        ``checkpoint_value``，绝不写入 training_hash。原则上，相同配置与随机种子的
        两次运行可能选择不同最佳 epoch，但仍应映射到同一训练身份。
    ic_mean : float
        最佳检查点预测的平均截面 IC，作为 prediction_set 指标写入。
    predictions : pandas.DataFrame | polars.DataFrame
        validation 切片上的最佳检查点预测。schema 参见 ``register_prediction_set``。
    extra_params : dict, optional
        仅在没有 preset 文件、``load_preset`` 抛出 ``FileNotFoundError`` 的后备分支
        使用，用于手工构建 spec。磁盘上找到 preset 文件时忽略这些值，因为 preset
        自身参数是权威来源；若在主路径 spec 中加入 ``extra_params``，会改变现有
        training_hash。deep_learning 模型族用该参数携带只供后备路径使用的
        ``architecture`` 与 ``lookback`` 提示。
    learning_curves : polars.DataFrame, optional
        当前配置的逐 epoch IC 曲线。通过可处理 pl.Object 列的 ``_save_parquet``
        写入 ``<training_dir>/learning_curves.parquet``。
    feature_sets : list[str], optional
        覆盖 spec 的 ``feature_sets`` 字段。``build_training_spec`` 中的默认值为
        ``["financial", "model_based"]``。
    entry_point : str, optional
        用于追溯来源的 notebook 标签。
    started_at : str, optional
        当前配置开始训练时的 ISO 时间戳。
    elapsed_s : float, optional
        当前配置训练的实际耗时，单位为秒。

    返回
    ----
    str
        已登记运行的 ``training_hash``。
    """
    assert family in ("deep_learning", "tabular_dl"), (
        f"register_epoch_checkpoint: family must be 'deep_learning' or 'tabular_dl', got {family!r}"
    )

    try:
        # 主路径：从磁盘加载的 preset 是权威来源
        # 此处有意不传 extra_params，否则会将 architecture/lookback 合并到
        # spec["params"]，改变 training_hash，导致与已使用磁盘 preset 参数登记的
        # 历史运行不一致
        spec = build_training_spec(
            family,
            config_name,
            label,
            n_folds=n_folds,
            n_epochs=n_epochs,
            feature_sets=feature_sets,
        )
    except FileNotFoundError:
        # 未知 config_name 的后备路径，即磁盘上没有 preset
        spec = {
            "config_name": config_name,
            "family": family,
            "feature_sets": feature_sets or ["financial", "model_based"],
            "label": label,
            "library": library,
            "n_folds": n_folds,
            "params": dict(extra_params) if extra_params else {},
            "seed": 42,
        }
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs

    t_hash = register_training_run(
        case_study,
        spec=spec,
        entry_point=entry_point,
        started_at=started_at,
        elapsed_s=elapsed_s,
    )

    # 使用可处理 pl.Object 列的 _save_parquet 保存学习曲线
    if (
        learning_curves is not None
        and hasattr(learning_curves, "height")
        and learning_curves.height > 0
    ):
        from .store import get_training_dir as _get_training_dir

        train_dir = _get_training_dir(case_study, spec)
        _save_parquet(train_dir / "learning_curves.parquet", learning_curves)

    register_prediction_set(
        case_study,
        t_hash,
        checkpoint_value=best_epoch,
        checkpoint_kind="epoch",
        split=prediction_split,
        predictions=predictions,
        metrics={"ic_mean": ic_mean},
    )
    return t_hash


# ---------------------------------------------------------------------------
# 登记：预测集
# ---------------------------------------------------------------------------


def register_prediction_set(
    case_study: str,
    training_hash: str,
    *,
    checkpoint_value: int | None = None,
    checkpoint_kind: str | None = None,
    split: str = "validation",
    predictions=None,
    metrics: dict[str, float | dict] | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    label: str | None = None,
    case_dir: Path | None = None,
) -> str:
    """登记预测集并返回 prediction_hash。

    参数
    ----
    case_study : str
        案例 ID。
    training_hash : str
        父训练运行 hash。
    checkpoint_value : int, optional
        检查点编号，例如 150 棵树或 50 个 epoch。只登记最终结果时为 None。
    checkpoint_kind : str, optional
        检查点类型："tree_limit"、"epoch"、"final"。
    split : str
        "validation" 或 "holdout"。
    predictions : DataFrame, optional
        需要保存为 parquet 的预测。
    metrics : dict, optional
        可在同一次调用中登记的指标。键为指标名，值为 float。
    task_type : str
        "regression" 或 "classification"，用于控制计算哪些指标。
    class_values : list, optional
        分类任务中排序后的唯一类别值，例如 [0, 1] 或 [-1, 0, 1]。
        task_type="classification" 时为必需项。
    eval_col : str, optional
        对分类预测，指向 ``predictions`` 中生成二元或类别标签所依据的连续收益列。
        IC 相对该列计算；AUC、accuracy、log_loss 使用二元标签。
        ``task_type="classification"`` 时为必需项。
    case_dir : Path, optional
        覆盖案例目录。
    """
    from .metrics import compute_prediction_fold_metrics

    if split not in VALID_PREDICTION_SPLITS:
        raise ValueError(
            f"prediction_split={split!r} is not one of {sorted(VALID_PREDICTION_SPLITS)}. "
            "Typo guard: papermill PREDICTION_SPLIT params are free-form strings; "
            f"only {sorted(VALID_PREDICTION_SPLITS)} produce valid pred_sets."
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    p_hash = prediction_hash_from_parts(training_hash, checkpoint_value, split)

    # 保存预测
    if predictions is not None:
        pred_dir = _prediction_dir(case_dir, p_hash)
        _save_parquet(pred_dir / "predictions.parquet", predictions)

    # 写入数据库
    db = _open_registry(case_dir)
    try:
        db.execute(
            """
            INSERT OR REPLACE INTO prediction_sets
            (prediction_hash, training_hash, checkpoint_value, checkpoint_kind,
             split, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                p_hash,
                training_hash,
                checkpoint_value,
                checkpoint_kind,
                split,
                _utc_now(),
            ),
        )

        if metrics:
            _upsert_wide_metrics(db, "prediction_metrics", {"prediction_hash": p_hash}, metrics)

        db.commit()
    finally:
        db.close()

    # 提供预测时自动计算 fold 指标
    if predictions is not None and _has_fold_column(predictions):
        try:
            fold_col = _detect_fold_col(predictions)
            y_true_col, y_score_col = _detect_score_cols(predictions)
            # 调用方未提供标签时，从 training_runs 解析
            resolved_label = label
            if not resolved_label:
                try:
                    db_lookup = _open_registry(case_dir)
                    row = db_lookup.execute(
                        "SELECT label FROM training_runs WHERE training_hash = ?",
                        (training_hash,),
                    ).fetchone()
                    if row and row[0]:
                        resolved_label = row[0]
                    db_lookup.close()
                except Exception:  # noqa: BLE001
                    pass
            headline, fold_m = compute_prediction_fold_metrics(
                predictions,
                y_true_col=y_true_col,
                y_score_col=y_score_col,
                fold_col=fold_col,
                task_type=task_type,
                class_values=class_values,
                eval_col=eval_col,
                label=resolved_label,
            )
            # 合并自动计算的 headline 指标与调用方提供的指标
            merged = {**headline, **(metrics or {})}
            register_prediction_metrics(case_study, p_hash, merged, case_dir=case_dir)
            # 保存逐 fold 指标
            register_fold_metrics(case_study, p_hash, fold_m, case_dir=case_dir)
        except Exception as exc:
            logger.warning("Could not compute fold metrics for %s: %s", p_hash, exc)

    return p_hash


def _has_fold_column(predictions) -> bool:
    """预测 DataFrame 含 fold 列时返回 True。

    单 fold DataFrame，例如 ``fold_id`` 恒为 0 的 holdout 重训，仍需经过唯一事实来源
    指标路径：在 holdout 窗口上计算日频汇总 IC 与 HAC 推断。规范信号质量读数不能
    只依赖逐 fold ``ic_mean``。
    """
    fold_col = _detect_fold_col(predictions)
    return fold_col is not None


def _detect_fold_col(predictions) -> str | None:
    """识别 fold 列名，即 fold_id 或 fold。"""
    cols = predictions.columns
    if "fold_id" in cols:
        return "fold_id"
    if "fold" in cols:
        return "fold"
    return None


def _detect_score_cols(predictions) -> tuple[str, str]:
    """根据列名识别 (y_true_col, y_score_col)。"""
    cols = set(predictions.columns)
    y_true = "y_true" if "y_true" in cols else "actual" if "actual" in cols else "y_true"
    y_score = (
        "y_score" if "y_score" in cols else "prediction" if "prediction" in cols else "y_score"
    )
    return y_true, y_score


# ---------------------------------------------------------------------------
# 登记：预测指标（独立接口）
# ---------------------------------------------------------------------------


def register_prediction_metrics(
    case_study: str,
    prediction_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    """为已有预测集登记指标。

    参数
    ----
    metrics : dict
        键为指标名，例如 "ic_mean"、"ic_std"。值可为 float 标量，也可为含
        "value" 键及附加明细的字典。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(
            db, "prediction_metrics", {"prediction_hash": prediction_hash}, metrics
        )
        db.commit()
    finally:
        db.close()


def register_fold_metrics(
    case_study: str,
    prediction_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    """为预测集登记逐 fold 指标。

    参数
    ----
    fold_metrics : dict[int, dict[str, float]]
        外层键为 fold_id，内层键为指标名，值为指标值。例如：
        {0: {"ic": 0.03, "rmse": 0.05}, 1: {"ic": 0.01, "rmse": 0.06}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "fold_metrics",
                {"prediction_hash": prediction_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：回测运行
# ---------------------------------------------------------------------------


def register_backtest_run(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    stage: str | None = None,
    returns=None,
    trades=None,
    fills=None,
    equity=None,
    portfolio_state=None,
    weights=None,
    metrics: dict[str, float | dict] | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
) -> str:
    """登记回测运行并返回 backtest_hash。

    参数
    ----
    prediction_hash : str
        输入预测集 hash。
    strategy_spec : dict
        定义身份并参与 hash 的策略配置。
    stage : str, optional
        流水线阶段："signal"、"allocation"、"cost_sensitivity"、
        "risk_overlay"。为 None 时根据 strategy_spec 内容推断。
    returns : DataFrame, optional
        需要保存为 parquet 的组合日收益。
    trades : DataFrame, optional
        需要保存为 parquet 的交易日志（entry/exit/pnl/fees）。
    fills : DataFrame, optional
        需要保存为 parquet 的逐 fill 执行记录，包含 quote 信息。
    equity : DataFrame, optional
        bar 级权益曲线 [timestamp, equity, return, drawdown, ...]。
    portfolio_state : DataFrame, optional
        bar 级组合状态 [timestamp, equity, cash, gross_exposure, ...]。
    weights : DataFrame, optional
        需要保存为 parquet 的目标权重 [timestamp, symbol, weight]。
    metrics : dict, optional
        可在同一次调用中登记的指标。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    if stage is None:
        stage = _infer_stage(strategy_spec, case_dir=case_dir, prediction_hash=prediction_hash)

    b_hash = backtest_hash_from_parts(prediction_hash, strategy_spec)
    spec_json_str = canonical_json(strategy_spec)

    # 写入 spec.json
    bt_dir = _backtest_dir(case_dir, b_hash)
    _save_json(bt_dir / "spec.json", strategy_spec)

    # 保存收益
    if returns is not None:
        _save_parquet(bt_dir / "daily_returns.parquet", returns)

    # 保存交易日志
    if trades is not None:
        _save_parquet(bt_dir / "trades.parquet", trades)

    # 保存 fill 级执行记录
    if fills is not None:
        _save_parquet(bt_dir / "fills.parquet", fills)

    # 保存 bar 级权益曲线
    if equity is not None:
        _save_parquet(bt_dir / "equity.parquet", equity)

    # 保存 bar 级组合状态
    if portfolio_state is not None:
        _save_parquet(bt_dir / "portfolio_state.parquet", portfolio_state)

    # 保存目标权重
    if weights is not None:
        _save_parquet(bt_dir / "weights.parquet", weights)

    # 防御性处理：调用方未预先计算时，直接根据日收益计算逐回测不确定性。规范回测路径
    # case_studies.utils.backtest_runner.run_backtest 已通过
    # compute_portfolio_metrics 填入不确定性，因此该分支只服务于绕过规范路径的调用方。
    # 这样可捕获某条代码路径只写入点估计、没有写入不确定性指标包所造成的过期 CI
    needs_uncertainty = returns is not None and (metrics is None or "sharpe_se_lo" not in metrics)
    if needs_uncertainty:
        from case_studies.utils.uncertainty import (
            compute_backtest_uncertainty,
            periods_per_year_from_setup,
        )

        try:
            ppy = periods_per_year_from_setup(case_study)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            logger.warning(
                "periods_per_year_from_setup failed for %s; defaulting to 252: %s",
                case_study,
                exc,
            )
            ppy = 252
        try:
            uncertainty = compute_backtest_uncertainty(
                returns,
                periods_per_year=ppy,
                case_study=case_study,
            )
        except Exception as exc:
            logger.warning(
                "compute_backtest_uncertainty failed for %s/%s: %s",
                case_study,
                b_hash,
                exc,
            )
            uncertainty = {}
        if uncertainty:
            metrics = dict(metrics) if metrics else {}
            metrics.update(uncertainty)
            if "n_periods" not in metrics:
                n = returns.height if hasattr(returns, "height") else len(returns)
                metrics["n_periods"] = float(n)

    # 写入数据库前先清理子表，避免 INSERT OR REPLACE 触发外键约束错误；
    # 该操作底层等价于 DELETE + INSERT
    db = _open_registry(case_dir)
    try:
        db.execute("DELETE FROM backtest_fold_metrics WHERE backtest_hash = ?", (b_hash,))
        db.execute("DELETE FROM backtest_metrics WHERE backtest_hash = ?", (b_hash,))
        db.execute(
            """
            INSERT OR REPLACE INTO backtest_runs
            (backtest_hash, prediction_hash, spec_json, stage, created_at, git_commit,
             started_at, elapsed_s)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                b_hash,
                prediction_hash,
                spec_json_str,
                stage,
                _utc_now(),
                _git_hash(),
                started_at,
                elapsed_s,
            ),
        )

        if metrics:
            _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": b_hash}, metrics)

        db.commit()
    finally:
        db.close()

    return b_hash


# ---------------------------------------------------------------------------
# 登记：回测指标（独立接口）
# ---------------------------------------------------------------------------


def register_backtest_metrics(
    case_study: str,
    backtest_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    """为已有回测运行登记指标。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": backtest_hash}, metrics)
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：逐 fold 回测指标
# ---------------------------------------------------------------------------


def register_backtest_fold_metrics(
    case_study: str,
    backtest_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    """登记逐 fold 回测指标，例如各 CV fold 的 Sharpe、max_dd。

    参数
    ----
    fold_metrics : dict[int, dict[str, float]]
        外层键为 fold_id，内层键为指标名，值为指标值。例如：
        {0: {"sharpe": 0.5, "max_drawdown": -0.1}, 1: {...}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "backtest_fold_metrics",
                {"backtest_hash": backtest_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：配对 bootstrap 比较（challenger 与 baseline）
# ---------------------------------------------------------------------------


def register_paired_metrics(
    case_study: str,
    challenger_hash: str,
    benchmark_hash: str,
    metrics: dict[str, float],
    *,
    benchmark_kind: str | None = None,
    periods_per_year: int | None = None,
    case_dir: Path | None = None,
) -> None:
    """登记 challenger 相对 baseline 的配对 bootstrap 比较指标。

    ``metrics`` 是
    :func:`case_studies.utils.uncertainty.compute_paired_uncertainty`.
    返回的字典。``benchmark_kind`` 可为 ``"equal_weight"``、``"signal_leader"``、
    ``"cost_sensitivity_leader"``，也可使用调用方定义的标签。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    columns = (
        "challenger_hash, benchmark_hash, benchmark_kind, periods_per_year, "
        "bootstrap_block_length, bootstrap_n, sharpe_diff, sharpe_diff_ci95_lo, "
        "sharpe_diff_ci95_hi, ret_diff, ret_diff_ci95_lo, ret_diff_ci95_hi, "
        "max_dd_diff, max_dd_diff_ci95_lo, max_dd_diff_ci95_hi, info_ratio, "
        "info_ratio_ci95_lo, info_ratio_ci95_hi, prob_challenger_wins, p_value, "
        "computed_at"
    )
    placeholders = ", ".join(["?"] * 21)

    def _f(key: str) -> float | None:
        v = metrics.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _i(v: object) -> int | None:
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    row = (
        challenger_hash,
        benchmark_hash,
        benchmark_kind,
        periods_per_year,
        _i(metrics.get("bootstrap_block_length")),
        _i(metrics.get("bootstrap_n")),
        _f("sharpe_diff"),
        _f("sharpe_diff_ci95_lo"),
        _f("sharpe_diff_ci95_hi"),
        _f("ret_diff"),
        _f("ret_diff_ci95_lo"),
        _f("ret_diff_ci95_hi"),
        _f("max_dd_diff"),
        _f("max_dd_diff_ci95_lo"),
        _f("max_dd_diff_ci95_hi"),
        _f("info_ratio"),
        _f("info_ratio_ci95_lo"),
        _f("info_ratio_ci95_hi"),
        _f("prob_challenger_wins"),
        _f("p_value"),
        _utc_now(),
    )

    update_clause = ", ".join(
        f"{col.strip()} = excluded.{col.strip()}"
        for col in columns.split(",")
        if col.strip() not in {"challenger_hash", "benchmark_hash"}
    )
    db = _open_registry(case_dir)
    try:
        db.execute(
            f"INSERT INTO backtest_paired_metrics ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(challenger_hash, benchmark_hash) DO UPDATE SET {update_clause}",
            row,
        )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：Causal-DML 运行（专用 causal_runs 表）
# ---------------------------------------------------------------------------


def register_causal_run(
    case_study: str,
    causal_hash: str,
    *,
    label: str,
    treatment: str,
    confounders_json: str,
    embargo: int | None,
    n_folds: int | None,
    n_obs: int,
    dml_effect: float,
    dml_se_hac: float,
    p_value_hac: float | None,
    naive_effect: float | None,
    confounding_bias_pct: float | None,
    refutation_p: float | None,
    spec_json: str,
    notebook: str | None,
    started_at: str | None,
    elapsed_s: float | None,
    case_dir: Path | None = None,
) -> None:
    """将一次 causal-DML 运行持久化到 ``causal_runs``。

    Causal-DML 估计使用独立数据表，因为预测任务的完整性约定，例如 ``ic_mean``
    非 null，并不适用于处理效应估计。调用方在上游计算 spec 与结果字段；本函数
    负责写入 SQL 行。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        # 使用 ON CONFLICT DO UPDATE 而不是 INSERT OR REPLACE，与
        # register_paired_metrics 保持一致；避免隐式 DELETE 触发外键级联，并保留原始
        # created_at 时间戳
        db.execute(
            """
            INSERT INTO causal_runs (
                causal_hash, label, treatment, confounders_json, embargo,
                n_folds, n_obs, dml_effect, dml_se_hac, p_value_hac,
                naive_effect, confounding_bias_pct, refutation_p,
                spec_json, notebook, started_at, elapsed_s, git_commit, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(causal_hash) DO UPDATE SET
                label=excluded.label,
                treatment=excluded.treatment,
                confounders_json=excluded.confounders_json,
                embargo=excluded.embargo,
                n_folds=excluded.n_folds,
                n_obs=excluded.n_obs,
                dml_effect=excluded.dml_effect,
                dml_se_hac=excluded.dml_se_hac,
                p_value_hac=excluded.p_value_hac,
                naive_effect=excluded.naive_effect,
                confounding_bias_pct=excluded.confounding_bias_pct,
                refutation_p=excluded.refutation_p,
                spec_json=excluded.spec_json,
                notebook=excluded.notebook,
                started_at=excluded.started_at,
                elapsed_s=excluded.elapsed_s,
                git_commit=excluded.git_commit
            """,
            (
                causal_hash,
                label,
                treatment,
                confounders_json,
                embargo,
                n_folds,
                n_obs,
                dml_effect,
                dml_se_hac,
                p_value_hac,
                naive_effect,
                confounding_bias_pct,
                refutation_p,
                spec_json,
                notebook,
                started_at,
                elapsed_s,
                _git_hash(),
                _utc_now(),
            ),
        )
        db.commit()
    finally:
        db.close()

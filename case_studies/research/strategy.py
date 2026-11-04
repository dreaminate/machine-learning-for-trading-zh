from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    load_contract_specs_from_yaml,
    load_futures_market_contract,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.conformal import (
    CALIBRATION_VERSION,
    DEFAULT_ALPHA,
    HOLDOUT_CONFORMAL_EMBARGO_STEPS,
    ensure_conformal_calibration_identity,
)
from case_studies.utils.registry import backtest_hash_from_parts, canonical_json, compute_hash
from case_studies.utils.sweep_config import get_allocator_lookback

from .contracts import ExecutionTier
from .results import BacktestResult, PredictionResult, Result

if TYPE_CHECKING:
    from .decisions import DecisionArtifact
    from .workspace import Study


_MOMENT_ALLOCATORS = {"inverse_vol", "risk_parity", "hrp", "mvo", "mvo_ledoit_wolf"}


def _cadence_delta(value: str) -> timedelta:
    match = re.fullmatch(r"([1-9][0-9]*)(us|ms|s|m|h|d|w)", value.strip().lower())
    if match is None:
        raise ValueError(f"decision cadence must be a compact duration such as '8h', got {value!r}")
    amount = int(match.group(1))
    unit = match.group(2)
    keyword = {
        "us": "microseconds",
        "ms": "milliseconds",
        "s": "seconds",
        "m": "minutes",
        "h": "hours",
        "d": "days",
        "w": "weeks",
    }[unit]
    return timedelta(**{keyword: amount})


def _last_at_or_before(timestamps: pl.Series, moment: object) -> object | None:
    """返回观测网格上某一时刻生效的权重行。"""
    earlier = timestamps.filter(timestamps <= moment)
    return earlier[-1] if earlier.len() else None


def apply_state_transition_policy(
    weights: pl.DataFrame,
    *,
    policy: dict[str, str],
    cadence: str | None,
    price_keys: pl.DataFrame | None = None,
    timeline: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """保留目标权重，同时使折与时间状态重置可以执行。

    `cadence` 描述策略所依据的时间线——观测网格，而不是权重数据框。对于决策制品，二者一致，因此 `timeline` 默认使用权重自身的时间戳。
    对生成的权重则不一致：`precompute_weights` 会缩减到互不重叠的再平衡时刻；因此在声明 8 小时频率时，
    若标签的 `rebalance_step` 为 3，权重之间就相隔 24 小时，每次正常再平衡都会被误判为数据间隔。遇到这种情况时，
    调用方应明确传入观测时间线。
    """
    required = {"symbol", "timestamp", "weight"}
    missing = required - set(weights.columns)
    if missing:
        raise ValueError(f"decision weights are missing columns: {sorted(missing)}")
    if weights.is_empty():
        return weights
    source = weights if timeline is None else timeline
    fold_column = "fold" if "fold" in source.columns else None
    timeline_columns = ["timestamp", *([fold_column] if fold_column else [])]
    timeline = source.select(*timeline_columns).unique().sort("timestamp")
    if fold_column and timeline.n_unique("timestamp") != timeline.height:
        raise ValueError("each decision timestamp must belong to exactly one fold")
    weight_timestamps = weights.get_column("timestamp").unique().sort()

    temporal_action = policy.get("temporal_gap", "continue")
    expected = None
    if temporal_action != "continue":
        if cadence is None:
            raise ValueError("non-continuing temporal-gap policy requires decision cadence")
        expected = _cadence_delta(cadence)

    transition_at: set[object] = set()
    flat_frames: list[pl.DataFrame] = []
    # 折边界和时间间隔可能被解析为同一个不在网格上的时刻。位于网格上的路径通过 `transition_at` 去重；若没有这项处理，
    # 扁平行路径会重复追加该行，而 `_target_weights_by_timestamp` 会拒绝重复的 (symbol, timestamp) 对，导致重置时回测中止，无法执行。
    flat_moments: set[object] = set()
    price_timestamps = (
        set(price_keys.get_column("timestamp").unique().to_list())
        if price_keys is not None
        else set()
    )
    weight_moments = set(weight_timestamps.to_list())

    def _flat_row_at(moment: object, carried_from: object) -> pl.DataFrame:
        return weights.filter(pl.col("timestamp") == carried_from).with_columns(
            pl.lit(moment).cast(weights.schema["timestamp"]).alias("timestamp"),
            pl.lit(0.0).cast(weights.schema["weight"]).alias("weight"),
        )

    def _mark(moment: object, *, previous_moment: object, reason: str) -> None:
        """在声明的重置时刻标记重置。

        若该时刻位于权重网格上，只需标记对应行。若不在网格上——例如权重数据框相较观测网格被缩减——
        则在该精确时刻插入一行零权重，并沿用当时生效的持仓。若将标记顺延至下一个权重行，旧状态就会跨越边界继续生效，
        随后清仓会与同一根 bar 上的正常再平衡合并；尽管风险敞口没有变化，却会产生一次完整往返交易成本。
        """
        if moment in weight_moments:
            transition_at.add(moment)
            return
        held_at = _last_at_or_before(weight_timestamps, previous_moment)
        if held_at is None or moment not in price_timestamps:
            raise ValueError(
                f"declared {reason} at {moment} cannot be represented on the weight grid"
            )
        if moment in flat_moments:
            return
        flat_moments.add(moment)
        flat_frames.append(_flat_row_at(moment, held_at))

    rows = timeline.iter_rows(named=True)
    previous = next(rows, None)
    for current in rows:
        assert previous is not None
        fold_changed = fold_column is not None and current[fold_column] != previous[fold_column]
        if fold_changed and policy.get("fold_boundary", "continue") != "continue":
            _mark(current["timestamp"], previous_moment=previous["timestamp"], reason="fold reset")
        if expected is not None and current["timestamp"] - previous["timestamp"] > expected:
            first_missing = previous["timestamp"] + expected
            held_at = _last_at_or_before(weight_timestamps, previous["timestamp"])
            if first_missing in price_timestamps and held_at is not None:
                if first_missing not in flat_moments:
                    flat_moments.add(first_missing)
                    flat_frames.append(_flat_row_at(first_missing, held_at))
            else:
                _mark(
                    current["timestamp"],
                    previous_moment=previous["timestamp"],
                    reason="temporal-gap reset",
                )
        previous = current
    transition_values = pl.Series(
        "_transition_timestamp",
        list(transition_at),
        dtype=weights.schema["timestamp"],
    )
    result = weights.with_columns(
        pl.col("timestamp").is_in(transition_values.implode()).alias("_state_transition")
    )
    if flat_frames:
        result = pl.concat(
            [
                result,
                *[
                    frame.with_columns(pl.lit(True).alias("_state_transition"))
                    for frame in flat_frames
                ],
            ]
        )
    return result.sort("timestamp", "symbol")


def _date_string(value: object) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"expected a date-like timestamp, got {type(value).__name__}")


def strategy_warmup_periods(strategy_spec: dict[str, Any]) -> int:
    strategy = strategy_spec.get("strategy", strategy_spec)
    allocation = strategy.get("allocation") or {}
    method = allocation.get("method")
    if method not in _MOMENT_ALLOCATORS:
        return 0
    key = "lookback" if method in {"mvo", "mvo_ledoit_wolf"} else "vol_window"
    value = allocation.get(key, allocation.get("lookback"))
    if value is None:
        raise ValueError(f"rolling allocator {method!r} has no resolved {key}")
    return int(value)


@dataclass(frozen=True)
class Strategy:
    study: Study
    prediction: PredictionResult
    signal: dict[str, Any]
    decision: DecisionArtifact | None = None
    allocation: dict[str, Any] | None = None
    risk: dict[str, Any] | None = None
    costs: dict[str, Any] | None = None
    chapter: str | None = None
    execution_mode: str | None = None
    min_weight_change: float | None = None
    min_trade_value: float | None = None

    def __post_init__(self) -> None:
        if self.prediction.study != self.study:
            raise ValueError("prediction belongs to another study")
        if not self.prediction.complete:
            raise ValueError("partial predictions cannot enter strategy execution")
        if self.decision is not None:
            if self.decision.study != self.study:
                raise ValueError("decision artifact belongs to another study")
            if tuple(self.decision.spec["prediction_hashes"]) != (self.prediction.hash,):
                raise ValueError("decision artifact must declare exactly the selected prediction")
        split = self.prediction.registry_record()["split"]
        if split not in {"validation", "holdout"}:
            raise ValueError(
                f"strategy execution requires validation or holdout predictions, got {split!r}"
            )

    @property
    def split(self) -> Literal["validation", "holdout"]:
        split = self.prediction.registry_record()["split"]
        if split not in {"validation", "holdout"}:
            raise ValueError(f"unsupported prediction split {split!r}")
        return split

    @classmethod
    def from_request(cls, study: Study, request: dict[str, Any]) -> Strategy:
        supported = {
            "prediction",
            "signal",
            "decision",
            "allocation",
            "risk",
            "costs",
            "chapter",
            "execution_mode",
            "min_weight_change",
            "min_trade_value",
        }
        unknown = set(request) - supported
        if unknown:
            raise ValueError(f"unsupported strategy request fields: {sorted(unknown)}")
        prediction = request.get("prediction")
        if not isinstance(prediction, PredictionResult):
            raise TypeError("strategy request requires one PredictionResult")
        decision = request.get("decision")
        if decision is not None:
            from .decisions import DecisionArtifact

            if not isinstance(decision, DecisionArtifact):
                raise TypeError("strategy request decision must be a DecisionArtifact")
        return cls(
            study=study,
            prediction=prediction,
            signal=deepcopy(request.get("signal") or {}),
            decision=decision,
            allocation=deepcopy(request.get("allocation")),
            risk=deepcopy(request.get("risk")),
            costs=deepcopy(request.get("costs")),
            chapter=request.get("chapter"),
            execution_mode=request.get("execution_mode"),
            min_weight_change=request.get("min_weight_change"),
            min_trade_value=request.get("min_trade_value"),
        )

    @property
    def label(self) -> str:
        return str(self.prediction.lineage()["training_spec"]["label"])

    def _resolved_allocation(self) -> dict[str, Any] | None:
        if self.allocation is None:
            return None
        allocation = deepcopy(self.allocation)
        method = allocation.get("method")
        if method in _MOMENT_ALLOCATORS:
            if method in {"mvo", "mvo_ledoit_wolf"}:
                if "lookback" not in allocation:
                    allocation["lookback"] = get_allocator_lookback(self.study.case_study)
            elif not any(key in allocation for key in ("vol_window", "lookback")):
                allocation["vol_window"] = get_allocator_lookback(self.study.case_study)
        return allocation

    def _warmup_periods(self) -> int:
        allocation = self._resolved_allocation()
        return strategy_warmup_periods({"allocation": allocation}) if allocation else 0

    def _engine_prices(
        self,
        prices: pl.DataFrame,
        *,
        reader_supplied: bool,
    ) -> pl.DataFrame:
        if self.study.case_study != "cme_futures":
            return prices
        if "product" in prices.columns and "symbol" in prices.columns:
            raise ValueError("CME prices cannot contain both product and symbol")
        if "product" in prices.columns:
            return prices.rename({"product": "symbol"})
        if reader_supplied or "symbol" not in prices.columns:
            raise ValueError("CME prices require the canonical product entity key")
        return prices

    def resolve(self, *, prices: pl.DataFrame | None = None) -> dict[str, Any]:
        self.study.activate(ExecutionTier(self.prediction.execution_tier))
        if self.split == "holdout" and prices is not None:
            raise ValueError("holdout strategy must load canonical holdout prices")
        case_config = get_backtest_config(self.study.case_study)
        reader_supplied = prices is not None
        resolved_prices = prices
        if not reader_supplied:
            resolved_prices = load_backtest_prices_for(
                self.study.case_study,
                self.label,
                split=self.split,
                warmup_periods=self._warmup_periods(),
            )
        assert resolved_prices is not None
        resolved_prices = self._engine_prices(
            resolved_prices,
            reader_supplied=reader_supplied,
        )
        contract_specs = (
            load_contract_specs_from_yaml() if self.study.case_study == "cme_futures" else None
        )
        return self._build_spec(resolved_prices, case_config, contract_specs)

    def _build_spec(self, prices, case_config, contract_specs) -> dict[str, Any]:
        spec = build_backtest_spec(
            self.study.case_study,
            case_config,
            prices=prices,
            prediction_hash=self.prediction.hash,
            initial_cash=case_config.initial_cash,
            signal=self.signal,
            allocation=self._resolved_allocation(),
            risk=self.risk,
            costs=self.costs,
            chapter=self.chapter,
            execution_mode=self.execution_mode,
            min_weight_change=self.min_weight_change,
            min_trade_value=self.min_trade_value,
            label=self.label,
        )
        spec["identity_version"] = 2
        spec["execution_tier"] = self.prediction.execution_tier
        spec["input_identity"] = {"prices": value_digest(prices)}
        if self.study.case_study == "sp500_options" and self.label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import (
                option_accounting_parameters,
                option_data_paths,
                option_source_identity,
            )

            if self.risk is not None:
                raise ValueError("the specialized option path does not support risk overlays")
            if self.costs is not None:
                raise ValueError(
                    "option cost variants use signal.option_spread_fraction; generic costs are unsupported"
                )

            labels_dir, raw_options_dir = option_data_paths()
            option_inputs = option_source_identity(labels_dir, raw_options_dir)
            spec["input_identity"]["option_contract_returns"] = option_inputs["contract_returns"]
            spec["input_identity"]["option_lifecycle"] = compute_hash(
                canonical_json(option_inputs["raw_lifecycle"])
            )
            accounting = option_accounting_parameters(self.signal)
            if (
                self.decision is not None
                and self.decision.kind == "short_straddles"
                and accounting["exit_at_max_days"] is not None
            ):
                raise ValueError("hold-to-expiry decisions cannot declare an earlier option exit")
            spec["options_market"] = {
                "decision_timestamp": "feature_session_close",
                "entry": "next_session_close",
                "position": "short_atm_call_and_put",
                "marking": "paired_daily_midpoint",
                "settlement": accounting["settlement"],
                "hedge": "retained_underlying_delta_with_threshold",
            }
            spec["options_accounting"] = accounting
        if self.study.case_study == "crypto_perps_funding":
            funding_rates = self._funding_rates(prices)
            assert funding_rates is not None
            spec["input_identity"]["funding_rates"] = value_digest(funding_rates)
            spec["economic_cashflows"] = {"funding": "position_signed_before_same_timestamp_fills"}
        if self.decision is not None:
            spec["decision_artifact"] = {
                "hash": self.decision.hash,
                "kind": self.decision.kind,
                "decision_keys": self.decision.spec["decision_keys"],
                "parameters": self.decision.spec["parameters"],
                "artifact_digest": self.decision.spec["artifact_digest"],
                "canonical": self.decision.canonical,
                "source_identity": self.decision.spec["source_identity"],
                "state_transition_policy": self.decision.spec["state_transition_policy"],
            }
            if self.decision.kind == "short_straddles":
                spec["decision_artifact"]["decision_keys"] = self.decision.spec["decision_keys"]
                spec["decision_artifact"]["parameters"] = self.decision.spec["parameters"]
            decision_weights = self._decision_weights(prices)
            assert decision_weights is not None
            spec["backtest_config"]["account"]["allow_short_selling"] = bool(
                decision_weights.filter(pl.col("weight") < 0).height
            )
        if contract_specs is not None:
            serialized = {
                symbol: asdict(contract_spec) for symbol, contract_spec in contract_specs.items()
            }
            spec["input_identity"]["contract_specs"] = compute_hash(canonical_json(serialized))
            products = prices.get_column("symbol").unique().sort().to_list()
            futures_market = load_futures_market_contract(products)
            spec["input_identity"]["futures_market"] = compute_hash(canonical_json(futures_market))
            spec["futures_market"] = futures_market
            spec["entity_contract"] = {
                "reader_key": "product",
                "engine_key": "symbol",
                "mapping": "one_to_one_at_backtest_boundary",
            }
        return ensure_conformal_calibration_identity(spec)

    def _require_validation_calibrated_widths(self, spec: dict[str, Any]) -> None:
        """若 conformal holdout 的区间宽度不是根据验证残差校准的，则拒绝该运行。

        conformal 配置器根据区间宽度确定仓位，而宽度是根据校准所用残差的分位数计算的。若使用 holdout 自身残差校准，
        就会依据正在评估的结果确定仓位；holdout 必须避免的正是这种情况。

        此检查不可省略，因为制品缺失并不表示安全：若文件不存在，``load_conformal_widths`` 会根据它收到的预测集自动生成宽度，
        因此尚未写入的 holdout 会悄悄使用自身数据校准，而不会失败。``compute_holdout_conformal_widths`` 会将输出的
        ``fold_id = -1``；这是区分基于验证残差和基于 holdout 自身残差计算的区间宽度的唯一标记，因此应检查该标记，而不能只检查制品是否存在。
        """
        if self.split != "holdout":
            return
        allocation = spec.get("strategy", {}).get("allocation") or {}
        if allocation.get("method") != "conformal_weighted":
            return
        widths_path = (
            self.study.root
            / "run_log"
            / "predictions"
            / self.prediction.hash
            / "conformal_widths.parquet"
        )
        if not widths_path.is_file():
            raise ValueError(
                f"conformal holdout {self.prediction.hash} has no widths artifact. Call "
                "case_studies.utils.conformal.compute_holdout_conformal_widths with the "
                "validation prediction hash before running the backtest; letting the allocator "
                "load them would calibrate on the holdout's own residuals."
            )
        widths = pl.read_parquet(widths_path)
        # 一个制品可能包含多个 alpha：`_write_widths` 会合并而非替换，因此重新计算一个 alpha 时，其他值仍会保留。
        # 配置器只使用规格所请求的 alpha，因此只有该 alpha 的来源信息决定本次运行是否有效。若验证所有 alpha，
        # 某个其他 alpha 的旧数据行就会使正确的重新计算遭到拒绝；更重要的是，只检查单个 alpha 也会让无人读取的数据行通过。
        alpha = float(allocation.get("alpha", DEFAULT_ALPHA))
        if "alpha" in widths.columns:
            widths = widths.filter(pl.col("alpha") == alpha)
            if widths.is_empty():
                raise ValueError(
                    f"conformal holdout {self.prediction.hash} carries no widths at the alpha "
                    f"this allocation asks for ({alpha}). Recompute with "
                    "compute_holdout_conformal_widths at this alpha."
                )
        folds = set(widths.get_column("fold_id").unique().to_list())
        if folds != {-1}:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths with fold_id "
                f"{sorted(folds)}, which means they were calibrated on the holdout's own "
                "residuals rather than on validation. Recompute with "
                "compute_holdout_conformal_widths."
            )
        # 校准版本必须是当前版本，而不能只是字段存在。仅检查 `fold_id` 不够：若制品没有当前版本的数据行，
        # `load_conformal_widths` 会重新生成制品；它会调用 `compute_conformal_widths`，后者又会针对传入的预测集自行校准。
        # 因此，旧版本下标记为 `fold_id = -1` 的宽度会通过此处的折检查，随后在运行过程中被 holdout 校准宽度悄悄替换。
        # 检查版本即可避免这一情况。
        versions = (
            set(widths.get_column("calibration_version").unique().to_list())
            if "calibration_version" in widths.columns
            else set()
        )
        if versions != {CALIBRATION_VERSION}:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths at calibration "
                f"version(s) {sorted(versions) or 'none'}, not {CALIBRATION_VERSION!r}. The "
                "allocator's loader would regenerate them from the holdout's own residuals "
                "rather than refuse. Recompute with compute_holdout_conformal_widths."
            )
        # `fold_id = -1` 和当前版本适用于任何经过验证数据校准的宽度文件；二者只能回答“这些宽度是否来自验证数据”。
        # 它们无法指出具体由哪个验证预测生成，而该信息决定此 holdout 用于仓位计算的区间是否属于正在评估的模型。
        # `compute_holdout_conformal_widths` 会接收 `val_prediction_hash` 和 `embargo_steps`，并将二者写入制品，
        # 因此可以直接检查制品。
        for column in ("calibration_source", "calibration_embargo_steps"):
            if column not in widths.columns:
                raise ValueError(
                    f"conformal holdout {self.prediction.hash} carries widths with no "
                    f"{column!r} column, so which validation prediction calibrated them "
                    "cannot be established from the artifact. Recompute with "
                    "compute_holdout_conformal_widths, which stamps it."
                )
        sources = set(widths.get_column("calibration_source").unique().to_list())
        if len(sources) != 1 or None in sources:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths calibrated from "
                f"{sorted(source for source in sources if source)} - one artifact, several "
                "sources, so no single validation prediction sized these positions"
            )
        source = sources.pop()
        # 下方的配置检查询问“是否为同一模型”，而当前配置的 holdout 预测确实会得到肯定答案。因此仅检查配置会允许制品基于正在评估的结果
        # 自行校准——而这正是此保护逻辑要拒绝的情况——最直接的路径就是将 holdout 自身哈希作为 `val_prediction_hash` 传入。
        # 验证和 holdout 的区别由数据切分体现，因此必须先读取切分，再比较配置。
        source_split = self._prediction_split(source)
        if source_split is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} names {source} as its calibration "
                "source, and this registry holds no such prediction set. The widths came from "
                "somewhere this study cannot account for."
            )
        if source_split != "validation":
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated on "
                f"prediction set {source}, which is a {source_split!r} split, not validation. "
                "A width is a quantile of residuals, so calibrating on anything but validation "
                "sizes these positions using an outcome the holdout is meant to be free of. "
                "Recompute with compute_holdout_conformal_widths against this configuration's "
                "validation prediction."
            )
        expected = self._calibration_source_configuration()
        observed = self._prediction_configuration(source)
        if observed is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} names validation prediction "
                f"{source} as its calibration source, and this registry holds no such "
                "prediction set. The widths came from somewhere this study cannot account for."
            )
        if expected is not None and observed != expected:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated on "
                f"validation prediction {source}, which is a different configuration:\n"
                f"  widths calibrated on: {observed}\n"
                f"  this holdout is:      {expected}\n"
                "A width is a quantile of one model's residuals, so another model's spreads the "
                "wrong interval over these positions. Recompute with "
                "compute_holdout_conformal_widths against this configuration's own validation "
                "prediction."
            )
        embargoes = set(widths.get_column("calibration_embargo_steps").unique().to_list())
        if len(embargoes) != 1 or None in embargoes:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries widths under embargoes "
                f"{sorted(steps for steps in embargoes if steps is not None)}; the embargo "
                "decides how much of the calibration set can see the holdout window, so one "
                "artifact cannot hold two"
            )
        # 有 embargo 不等于 embargo 设置正确。`compute_holdout_conformal_widths` 会接收调用方传入的数值，并接受零值；
        # 因此，若最后一个校准残差与 holdout 窗口重叠，区间宽度仍会生成，但发生了泄漏。此处应与已审定的案例研究/标签取值比较，
        # 因为标签自身的期限决定了所需间隔。
        observed_embargo = int(embargoes.pop())
        label = self._prediction_label(self.prediction.hash)
        declared_embargo = (
            HOLDOUT_CONFORMAL_EMBARGO_STEPS.get(f"{self.study.case_study}/{label}")
            if label is not None
            else None
        )
        if declared_embargo is None:
            raise ValueError(
                f"conformal holdout {self.prediction.hash} carries an embargo of "
                f"{observed_embargo} step(s), and no reviewed embargo is declared for "
                f"{self.study.case_study}/{label} to check it against. Add a reviewed value to "
                "HOLDOUT_CONFORMAL_EMBARGO_STEPS; an unchecked embargo cannot be shown to keep "
                "the calibration residuals clear of the holdout window."
            )
        if observed_embargo != int(declared_embargo):
            raise ValueError(
                f"conformal holdout {self.prediction.hash} was sized by widths calibrated under "
                f"an embargo of {observed_embargo} step(s), but {self.study.case_study}/{label} "
                f"declares {int(declared_embargo)}. The embargo drops the trailing validation "
                "observations whose label horizon reaches into the holdout window, so a shorter "
                "one calibrates on residuals that already saw it. Recompute with "
                "compute_holdout_conformal_widths at the declared embargo."
            )

    def _prediction_configuration(self, prediction_hash: str) -> str | None:
        """返回预测集的拟合配置；若此注册表不包含该预测集，则返回 None。

        这里不比较训练哈希：holdout 预测是在 holdout 窗口重新拟合所得，因此不会与为其提供校准数据的验证预测共享哈希。
        必须相同的是配置——同一标签、同一模型族、同一命名配置、同一模型定义——只是在不同窗口上拟合。

        仅比较 `label`、`family` 和 `config_name` 不够，因为不同模型可能三者完全相同：``tests/test_research_flow.py`` 中的夹具
        会在模型族 ``linear`` 下登记没有配置名称的 Ridge 和 Lasso；只检查这三列时，Lasso 的区间宽度曾被错误地用于 Ridge 的 holdout。
        因此还要比较 model 区块。

        同样需要比较检查点，因为它也是模型选择的内容之一。Boosted 模型会按迭代次数发布预测集——``us_firm_characteristics`` 的
        ``gbm/leaves_63_mse/fwd_ret_1m`` 有十个检查点——它们是使用同一配置名称的十个不同模型。holdout 重新拟合会记录所用检查点，
        因此用于校准的预测也必须来自同一检查点。

        规格中依赖窗口的部分不参与比较。``cv`` 按构造会不同；案例研究若针对 holdout 折重新拟合 ``model_based`` 特征，
        两边的 ``feature_artifacts`` 也会不同——窗口变化会改变制品身份，而不会改变配置。
        """
        registry = self.study.root / "run_log" / "registry.db"
        if not registry.is_file():
            return None
        with closing(sqlite3.connect(f"file:{registry}?mode=ro", uri=True)) as db:
            row = db.execute(
                """
                SELECT t.label, t.family, t.config_name, t.spec_json,
                       p.checkpoint_kind, p.checkpoint_value
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (prediction_hash,),
            ).fetchone()
        if row is None:
            return None
        label, family, config_name, spec_json, checkpoint_kind, checkpoint_value = row
        try:
            model = (json.loads(spec_json) if spec_json else {}).get("model")
        except (TypeError, ValueError):
            model = None
        return canonical_json(
            {
                "label": label,
                "family": family,
                "config_name": config_name,
                "model": model,
                "checkpoint_kind": checkpoint_kind,
                "checkpoint_value": checkpoint_value,
            }
        )

    def _calibration_source_configuration(self) -> str | None:
        """校准用验证预测必须与 holdout 共享的配置。"""
        return self._prediction_configuration(self.prediction.hash)

    def _prediction_column(self, prediction_hash: str, sql: str) -> str | None:
        """返回预测集的一个标量属性；若此注册表不包含该预测集，则返回 None。"""
        registry = self.study.root / "run_log" / "registry.db"
        if not registry.is_file():
            return None
        with closing(sqlite3.connect(f"file:{registry}?mode=ro", uri=True)) as db:
            row = db.execute(sql, (prediction_hash,)).fetchone()
        return None if row is None or row[0] is None else str(row[0])

    def _prediction_split(self, prediction_hash: str) -> str | None:
        """返回预测集所用的切分。"""
        return self._prediction_column(
            prediction_hash,
            "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
        )

    def _prediction_label(self, prediction_hash: str) -> str | None:
        """返回拟合该预测集所依据的标签。"""
        return self._prediction_column(
            prediction_hash,
            """
            SELECT t.label
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.prediction_hash = ?
            """,
        )

    def _funding_rates(self, prices: pl.DataFrame) -> pl.DataFrame | None:
        if self.study.case_study != "crypto_perps_funding":
            return None
        # 只保留一份实现，确保使用自身价格窗口索引的 holdout 运行与用于比较的验证运行保持一致。
        from case_studies.crypto_perps_funding.funding_data import funding_rates_for_prices

        return funding_rates_for_prices(prices)

    def _decision_weights(self, prices: pl.DataFrame) -> pl.DataFrame | None:
        if self.decision is None:
            return None
        decisions = self.decision.load()
        decision_keys = tuple(self.decision.spec.get("decision_keys") or ())
        if len(decision_keys) != 2 or decision_keys[1] != "timestamp":
            raise ValueError("decision artifact has an invalid key contract")
        entity_key = decision_keys[0]
        if entity_key not in {"symbol", "product"}:
            raise ValueError(f"unsupported decision entity key {entity_key!r}")
        if self.study.case_study == "cme_futures" and entity_key != "product":
            raise ValueError("CME futures decisions require the canonical product entity key")
        if self.study.case_study != "cme_futures" and entity_key != "symbol":
            raise ValueError(
                f"{self.study.case_study} decisions require the canonical symbol entity key"
            )
        fold_columns = [column for column in ("fold", "fold_id") if column in decisions.columns]
        if len(fold_columns) > 1:
            raise ValueError("decision artifact cannot contain both fold and fold_id")
        fold_column = fold_columns[0] if fold_columns else None
        selected_fold = [fold_column] if fold_column else []
        if self.decision.kind == "target_weights":
            weights = decisions.select(entity_key, "timestamp", "weight", *selected_fold)
        elif self.decision.kind == "target_positions":
            weights = decisions.select(
                entity_key, "timestamp", "position", *selected_fold
            ).with_columns(pl.col("position").abs().sum().over("timestamp").alias("gross"))
            weights = weights.with_columns(
                pl.when(pl.col("gross") > 0)
                .then(pl.col("position") / pl.col("gross"))
                .otherwise(0.0)
                .alias("weight")
            ).select(entity_key, "timestamp", "weight", *selected_fold)
        elif self.decision.kind == "short_straddles":
            if self.study.case_study != "sp500_options" or self.label != "ret_to_expiry":
                raise ValueError("short-straddle decisions require sp500_options and ret_to_expiry")
            parameters = self.decision.spec.get("parameters") or {}
            expected = {
                "decision_cadence": "weekly_friday",
                "entry_policy": "next_session_close",
                "exit_policy": "hold_to_expiry",
                "settlement_policy": "cash_intrinsic_at_expiration",
                "hedge_policy": "retained_underlying_delta_with_threshold",
            }
            mismatched = {
                key: (parameters.get(key), value)
                for key, value in expected.items()
                if parameters.get(key) != value
            }
            if mismatched:
                raise ValueError(f"short-straddle decision parameters are invalid: {mismatched}")
            weights = decisions
        else:
            raise ValueError("canonical backtesting does not support order decision artifacts")
        if entity_key == "product":
            weights = weights.rename({"product": "symbol"})
        if fold_column == "fold_id":
            weights = weights.rename({"fold_id": "fold"})
        price_keys = prices.select("symbol", "timestamp").unique()
        weights = weights.with_columns(
            pl.col("symbol").cast(price_keys.schema["symbol"]),
            pl.col("timestamp").cast(price_keys.schema["timestamp"]),
        )
        policy = self.decision.spec.get("state_transition_policy")
        if policy is not None:
            weights = apply_state_transition_policy(
                weights,
                policy=policy,
                cadence=self.decision.spec.get("parameters", {}).get("cadence"),
                price_keys=price_keys,
            )
        missing = weights.join(price_keys, on=["symbol", "timestamp"], how="anti")
        if not missing.is_empty():
            raise ValueError("decision artifact contains keys outside the backtest price grid")
        if self.decision.kind == "short_straddles":
            return weights.sort("timestamp", "symbol")
        selected = ["symbol", "timestamp", "weight"]
        if "_state_transition" in weights.columns:
            selected.append("_state_transition")
        return weights.select(*selected)

    def _risk_state_weights(
        self,
        predictions: pl.DataFrame,
        prices: pl.DataFrame,
        strategy_spec: dict[str, Any],
    ) -> pl.DataFrame | None:
        risk = strategy_view(strategy_spec).get("risk") or {}
        policy = risk.get("state_transition_policy")
        if policy is None or self.decision is not None:
            return None
        if not isinstance(policy, dict):
            raise TypeError("risk state-transition policy must be a mapping")
        from .decisions import StateTransitionPolicy

        policy = asdict(StateTransitionPolicy(**policy))
        cadence = risk.get("state_transition_cadence")
        if cadence is None:
            raise ValueError("risk state-transition policy requires an explicit cadence")
        weights = precompute_weights(
            predictions,
            strategy_spec,
            prices,
            label=self.label,
            case_study=self.study.case_study,
            prediction_hash=self.prediction.hash,
        )
        fold_columns = [column for column in ("fold", "fold_id") if column in predictions.columns]
        if len(fold_columns) != 1:
            raise ValueError("stateful strategy predictions require exactly one fold column")
        fold_map = predictions.select("timestamp", fold_columns[0]).unique()
        if fold_map.get_column("timestamp").n_unique() != fold_map.height:
            raise ValueError("each stateful strategy timestamp must belong to exactly one fold")
        if fold_columns[0] == "fold_id":
            fold_map = fold_map.rename({"fold_id": "fold"})
        fold_map = fold_map.with_columns(pl.col("timestamp").cast(weights.schema["timestamp"]))
        weights = weights.join(fold_map, on="timestamp", how="left", validate="m:1")
        if weights.get_column("fold").null_count():
            raise ValueError("stateful strategy weights contain timestamps without a fold")
        return apply_state_transition_policy(
            weights,
            policy=policy,
            cadence=str(cadence),
            price_keys=prices.select("symbol", "timestamp")
            .unique()
            .with_columns(pl.col("timestamp").cast(weights.schema["timestamp"])),
            # 声明的 cadence 描述观测网格。precompute_weights 会缩减到再平衡时刻，因此对于 rebalance_step > 1 的标签，
            # 权重数据框比 cadence 更稀疏，每次普通再平衡都会被误判为数据间隔。
            timeline=fold_map.sort("timestamp"),
        )

    def identity(self, *, prices: pl.DataFrame | None = None) -> str:
        spec = self.resolve(prices=prices)
        return backtest_hash_from_parts(self.prediction.hash, spec, identity_version=2)

    def _require_lifecycle_covers_decision(self, option_lifecycle: pl.DataFrame) -> None:
        """若预加载的 lifecycle 未覆盖此决策所包含的合约，则拒绝运行。

        数据框按构造是可信的——它通过此回测身份所记录文件的摘要查找，因此正是这些文件生成的数据框。
        但不保证覆盖完整：它根据一次运行的决策并集加载；若请求中的决策超出该并集，就会为已覆盖的合约计算价格，
        并悄悄丢掉其余合约。
        """
        if self.decision is None:
            return
        decisions = self.decision.load()
        keys = ["symbol", "strike", "expiration"]
        if not set(keys) <= set(decisions.columns):
            return
        wanted = decisions.select(keys).unique()
        missing = wanted.join(option_lifecycle.select(keys).unique(), on=keys, how="anti")
        if not missing.is_empty():
            raise ValueError(
                f"the primed option lifecycle is missing {missing.height} of "
                f"{wanted.height} contracts this decision holds "
                f"(first: {missing.head(3).to_dicts()})"
            )

    def run(self, *, prices: pl.DataFrame | None = None) -> BacktestResult:
        """执行此策略并登记结果。

        若调用方针对同一决策集运行多个期权请求，就会先使用
        :func:`case_studies.sp500_options._htm_backtest.prime_option_lifecycle` 预加载共享期权 lifecycle。
        此方法根据自身身份记录的摘要查找该数据框，因此用于定价的数据始终由已声明文件生成；没有数据框参数可用于传入其他数据。
        """
        self.study.require_writable()
        if self.split == "holdout" and prices is not None:
            raise ValueError("locked holdout strategy must load canonical holdout prices")
        predictions = self.prediction.load()
        reader_supplied = prices is not None
        resolved_prices = prices
        self.study.activate(ExecutionTier(self.prediction.execution_tier))
        if not reader_supplied:
            resolved_prices = load_backtest_prices_for(
                self.study.case_study,
                self.label,
                split=self.split,
                warmup_periods=self._warmup_periods(),
            )
        assert resolved_prices is not None
        resolved_prices = self._engine_prices(
            resolved_prices,
            reader_supplied=reader_supplied,
        )
        contract_specs = (
            load_contract_specs_from_yaml() if self.study.case_study == "cme_futures" else None
        )
        case_config = get_backtest_config(self.study.case_study)
        spec = self._build_spec(resolved_prices, case_config, contract_specs)
        option_lifecycle = None
        if self.study.case_study == "sp500_options" and self.label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import primed_option_lifecycle

            option_lifecycle = primed_option_lifecycle(
                spec.get("input_identity", {}).get("option_lifecycle")
            )
            if option_lifecycle is not None:
                self._require_lifecycle_covers_decision(option_lifecycle)
        self._require_validation_calibrated_widths(spec)
        tier = ExecutionTier(self.prediction.execution_tier)
        self.study.activate(tier)
        decision_weights = self._decision_weights(resolved_prices)
        if decision_weights is None:
            decision_weights = self._risk_state_weights(predictions, resolved_prices, spec)
        result = run_backtest(
            self.study.case_study,
            self.prediction.hash,
            spec,
            prices=resolved_prices,
            predictions=predictions,
            precomputed_weights=decision_weights,
            funding_rates=self._funding_rates(resolved_prices),
            label=self.label,
            initial_cash=float(spec["backtest_config"]["cash"]["initial"]),
            calendar=case_config.calendar,
            contract_specs=contract_specs,
            option_lifecycle=option_lifecycle,
        )
        expected_hash = backtest_hash_from_parts(
            self.prediction.hash,
            serializable_backtest_spec(spec),
            identity_version=2,
        )
        if result.backtest_hash != expected_hash:
            raise RuntimeError(
                f"backtest identity changed during execution: {expected_hash} -> "
                f"{result.backtest_hash}"
            )
        reopened = Result.open(
            self.study,
            expected_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(reopened, BacktestResult)
        return reopened

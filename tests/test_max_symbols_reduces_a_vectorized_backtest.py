"""A price panel narrower than the predictions is reported, not acted on.

The vectorized path computes `gross_ret = weight *
y_true` from the predictions frame and reads `prices` only for the rebalance
calendar - the same set of decision dates whichever symbols are in the panel. So
a preview taken at a reduced `MAX_SYMBOLS` was the production sweep at the
production cost per backtest: measured on us_firm_characteristics/11_backtest,
32 backtests at 300 symbols and at 3,708 agreed in every column to six decimals.

Two ways of acting on it inside the runner are wrong, and each was tried.
Narrowing the predictions to the panel unasked makes the traded universe decide
the portfolio without entering the backtest identity - the caller hashes its
specification before this module sees the run, so a reduced preview would be
served the full-universe result. Refusing the run stops a preview that is
legitimately configured this way: the CI `us_firm_characteristics` fixture holds
a 5-symbol panel against 20-symbol predictions, and refusing took four notebooks
down.

What closes it is the caller declaring the universe it trades, before it hashes.
`traded_universe_declaration` builds that declaration from the panel and
`build_backtest_spec(traded_universe=...)` puts it in `strategy.signal`, which is
hashed whole; `apply_traded_universe` reads it back in the runner, checks the
panel against it, and narrows the predictions to it. A caller that declares
nothing gets the old behaviour in every respect, which is what leaves every
registered backtest at the identity it was written under - the first two groups
of tests below hold both halves of that.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

SPEC = {
    "version": 2,
    "strategy": {
        "signal": {"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        "rebalance": {"mode": "vectorized", "cadence": "daily", "step": 1},
    },
    "backtest_config": {
        "cash": {"initial": 100_000.0},
        "commission": {"model": "percentage", "rate": 0.0},
        "slippage": {"model": "percentage", "rate": 0.0},
        "account": {"allow_short_selling": False},
    },
}


def _predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.9, 0.8, 0.7, 0.6],
            "y_true": [0.1, 0.2, 0.3, 0.4],
        }
    )


def _prices(symbols: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * len(symbols),
            "symbol": symbols,
            "close": [100.0] * len(symbols),
        }
    )


def _run(monkeypatch, prices, **kwargs) -> dict:
    """调用 run_backtest，并捕获传入向量化路径的内容。"""
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    captured: dict = {}

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)

    br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        SPEC,
        prices=prices,
        predictions=_predictions(),
        register=False,
        **kwargs,
    )
    return captured


def test_a_panel_that_cannot_price_the_predictions_says_so(monkeypatch) -> None:
    """复现缺陷：价格面板已缩减，但扫描仍覆盖全部四个标的。"""
    with pytest.warns(UserWarning) as record:
        captured = _run(monkeypatch, _prices(["A", "C"]))
    message = str(record[0].message)
    assert "2 of which it cannot price" in message
    # 点明确实能缩减此阶段的参数，避免读者猜测。
    assert "TOP_N_PREDICTIONS" in message
    # 同时不改变运行行为：调用方已计算哈希的身份描述的是四个标的的扫描，实际运行也正是如此。
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]


def test_a_covering_panel_is_silent(monkeypatch) -> None:
    """对照情况：面板包含所有预测标的时，不应报告任何内容。"""
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        captured = _run(monkeypatch, _prices(["A", "B", "C", "D", "E"]))
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]
    assert sorted(captured["weights"]["symbol"].to_list()) == ["A", "B"]


def test_a_precomputed_allocation_is_reported_on_too(monkeypatch) -> None:
    """第 19 章风险扫描同样从该预测数据帧读取 y_true。"""
    weights = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1)] * 4,
            "symbol": ["A", "B", "C", "D"],
            "weight": [0.25, 0.25, 0.25, 0.25],
        }
    )
    with pytest.warns(UserWarning, match="cannot price"):
        _run(monkeypatch, _prices(["A", "C"]), precomputed_weights=weights)


def test_an_empty_panel_says_nothing() -> None:
    """没有面板并不等同于将总体缩减为零；该情况由引擎自身的保护逻辑处理。"""
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        warn_if_the_panel_does_not_bound_the_universe(
            _predictions(), pl.DataFrame(), case_study="demo", label="fwd_ret_1m"
        )


def test_the_htm_option_path_keeps_its_own_universe(monkeypatch) -> None:
    """sp500_options/ret_to_expiry 对价格和预测使用不同索引。"""
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_htm(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_htm_daily_mtm", fake_htm)
    monkeypatch.setattr(br, "declared_rebalance_step", lambda *_: None)
    br.run_backtest(
        "sp500_options",
        "pred1",
        SPEC,
        prices=_prices(["X"]),
        predictions=_predictions(),
        label="ret_to_expiry",
        register=False,
    )
    assert captured["predictions"]["symbol"].to_list() == ["A", "B", "C", "D"]


def test_the_notebooks_blanket_warning_filter_does_not_hide_it(capsys) -> None:
    """有 11 个回测笔记本会在导入时忽略警告；读者仍须能看到这条提示。

    `us_firm_characteristics/11_backtest.py:62` 及另外十个同类笔记本会在首次回测前调用 `warnings.filterwarnings("ignore")`，因此仅通过警告发出的诊断信息无法到达阅读已执行笔记本的人。本测试断言消息会穿过该过滤器；这正是笔记本实际运行时的条件。上方测试中的 `pytest.warns` 会自行安装过滤器，因此无法观察到这一差异。
    """
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore")
        warn_if_the_panel_does_not_bound_the_universe(
            _predictions(), _prices(["A", "B"]), case_study="filtered", label="fwd_ret_1m"
        )
    assert "cannot price" in capsys.readouterr().out


def test_a_sweep_over_one_prediction_set_says_it_once(capsys) -> None:
    """包含 12 种方案的扫描会在同一面板上调用 `run_backtest` 12 次。

    每次调用看到的面板和预测结果都相同，因此重复输出 12 条相同诊断会淹没其所在单元格的输出。此处使用的案例研究名称与本文件中的其他测试不同，因此统计到的是本循环输出，而非此前测试已生成的报告。
    """
    import warnings as _warnings

    from case_studies.utils.backtest_runner import warn_if_the_panel_does_not_bound_the_universe

    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore")
        for _ in range(12):
            warn_if_the_panel_does_not_bound_the_universe(
                _predictions(), _prices(["A", "B"]), case_study="swept", label="fwd_ret_1m"
            )
    assert capsys.readouterr().out.count("cannot price") == 1


# ---------------------------------------------------------------------------
# 总体声明：缩减运行如何描述自身，以及这会带来什么变化。
# ---------------------------------------------------------------------------


def _declaration(symbols: list[str]) -> dict:
    from case_studies.utils.backtest_presets import traded_universe_declaration

    return traded_universe_declaration(_prices(symbols))


def _declared_spec(symbols: list[str]) -> dict:
    from copy import deepcopy

    spec = deepcopy(SPEC)
    spec["strategy"]["signal"]["traded_universe"] = _declaration(symbols)
    return spec


def test_a_declared_universe_narrows_the_run_to_the_panel(monkeypatch) -> None:
    """缩减确实生效：两个标的参与定价、两个标的参与交易，而非四个。"""
    import warnings as _warnings
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br

    spec = _declared_spec(["A", "C"])
    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)
    import case_studies.utils.conformal as conformal

    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)
    with _warnings.catch_warnings():
        # 此时面板已限定了运行范围，因此不再发出警告。若保留警告，会让读者误以为缩减运行仍然不起作用，而实际上它已开始生效。
        _warnings.simplefilter("error", UserWarning)
        br.run_backtest(
            "us_firm_characteristics",
            "pred1",
            deepcopy(spec),
            prices=_prices(["A", "C"]),
            predictions=_predictions(),
            register=False,
        )
    assert captured["predictions"]["symbol"].to_list() == ["A", "C"]


def test_a_reduced_run_does_not_hash_like_the_full_run() -> None:
    """身份检查的另一半。若缺少此项，缩减后的运行就会读取完整运行的结果。"""
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    full = backtest_hash_from_parts("pred1", SPEC)
    reduced = backtest_hash_from_parts("pred1", _declared_spec(["A", "C"]))
    assert full != reduced


def test_two_universes_of_the_same_size_do_not_hash_alike() -> None:
    """标的数量不能代表总体：{A, C} 和 {A, D} 是不同的投资组合。"""
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    assert _declaration(["A", "C"])["n_symbols"] == _declaration(["A", "D"])["n_symbols"] == 2
    assert backtest_hash_from_parts("pred1", _declared_spec(["A", "C"])) != (
        backtest_hash_from_parts("pred1", _declared_spec(["A", "D"]))
    )


def test_a_full_run_hashes_exactly_as_it_did_before() -> None:
    """兼容性检查的另一半，也是只有收到请求时才输出该键的原因。

    `build_backtest_spec(traded_universe=None)` 必须生成与参数出现前完全相同的规格，否则所有 21,117 个已登记回测都会重新生成哈希，且每次扫描都要从头重算。
    """
    from copy import deepcopy

    import case_studies.utils.backtest_loaders as bl
    from case_studies.utils.backtest_presets import build_backtest_spec
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    config = bl.get_backtest_config("us_firm_characteristics")
    prices = _prices(["A", "B", "C", "D"])
    kwargs = dict(
        prices=prices,
        prediction_hash="pred1",
        initial_cash=100_000.0,
        signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        label=config.primary_label,
    )
    without = build_backtest_spec("us_firm_characteristics", config, **deepcopy(kwargs))
    explicit_none = build_backtest_spec(
        "us_firm_characteristics", config, traded_universe=None, **deepcopy(kwargs)
    )
    declared = build_backtest_spec(
        "us_firm_characteristics",
        config,
        traded_universe=_declaration(["A", "C"]),
        **deepcopy(kwargs),
    )
    assert "traded_universe" not in without["strategy"]["signal"]
    assert backtest_hash_from_parts("pred1", without) == backtest_hash_from_parts(
        "pred1", explicit_none
    )
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_a_panel_that_is_not_the_declared_universe_stops_the_run() -> None:
    """声明内容会与价格面板核对，而不会被盲目信任。

    在描述另一投资组合的身份下登记投资组合正是该键要阻止的错误，因此规格与价格面板不一致时必须拒绝运行。
    """
    from case_studies.utils.backtest_runner import apply_traded_universe

    signal = {"traded_universe": _declaration(["A", "C"])}
    with pytest.raises(ValueError, match="not the universe this spec declares"):
        apply_traded_universe(
            _predictions(), _prices(["A", "D"]), signal, case_study="us_firm_characteristics"
        )


def test_no_declaration_leaves_the_predictions_alone() -> None:
    from case_studies.utils.backtest_runner import apply_traded_universe

    for signal in ({}, None, {"method": "equal_weight_top_k"}):
        out = apply_traded_universe(
            _predictions(), _prices(["A", "C"]), signal, case_study="us_firm_characteristics"
        )
        assert out["symbol"].to_list() == ["A", "B", "C", "D"]


def test_every_notebook_that_reduces_its_panel_declares_what_it_trades() -> None:
    """检查整个代码库，避免新回测笔记本再次引入该问题。

    若笔记本向价格加载器传入 `MAX_SYMBOLS`，随后又对规格计算哈希，就必须声明该规格对应哪个总体。直接读取源码而非维护一份名单，可以防止名单悄然过时。
    """
    import re
    from pathlib import Path

    from utils.paths import REPO_ROOT

    missing = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        text = path.read_text()
        if "max_symbols=MAX_SYMBOLS" not in text or "build_backtest_spec(" not in text:
            continue
        n_calls = len(re.findall(r"build_backtest_spec\(", text))
        n_declared = len(re.findall(r"traded_universe=", text))
        if n_declared < n_calls:
            missing.append(f"{path.parent.name}/{path.stem}: {n_declared} of {n_calls} calls")
    assert not missing, (
        "backtest specs built from a reducible panel with no universe declared: " + str(missing)
    )


def test_the_reduced_and_the_full_run_now_disagree(monkeypatch) -> None:
    """用于隔离比较的问题实测结果。

    先前记录的复现结果中，预测数据本身也由缩减后的宽度生成，因此无法区分是 `MAX_SYMBOLS` 缩减了回测总体，还是输入预测原本就很窄。本测试使用覆盖四个标的的同一预测集，通过真实向量化路径运行两次：一次使用完整面板，另一次使用规格声明的两标的面板。`top_k=2` 在完整横截面中选中 A、B，在声明的总体中则选中 C、D；因此两次运行会持有不同投资组合并报告不同收益——这正是 `MAX_SYMBOLS` 本应实现、但此前未能实现的行为。
    """
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def run(spec, panel):
        return br.run_backtest(
            "us_firm_characteristics",
            "pred1",
            deepcopy(spec),
            prices=_prices(panel),
            predictions=_predictions(),
            label="fwd_ret_21d",
            register=False,
        )

    full = run(SPEC, ["A", "B", "C", "D"])
    reduced = run(_declared_spec(["C", "D"]), ["C", "D"])

    full_ret = full.daily_returns["daily_return"].to_list()
    reduced_ret = reduced.daily_returns["daily_return"].to_list()
    # A/B 的 y_true 为 0.1/0.2，C/D 的 y_true 为 0.3/0.4，因此两个投资组合的结果不可能相同。
    assert full_ret != reduced_ret, (full_ret, reduced_ret)
    assert sorted(full.weights["symbol"].to_list()) == ["A", "B"]
    assert sorted(reduced.weights["symbol"].to_list()) == ["C", "D"]
    # `register=False` 不会返回哈希，因此身份检查针对的是构建两次运行所用的规格；调用方也会先对同一组规格计算哈希，再决定是否跳过运行。
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    assert backtest_hash_from_parts("pred1", SPEC) != backtest_hash_from_parts(
        "pred1", _declared_spec(["C", "D"])
    )


# ---------------------------------------------------------------------------
# 独立身份允许两种运行共存，因此下游不得将二者相互排名。
# ---------------------------------------------------------------------------


def test_precomputed_and_ordinary_execution_agree_on_a_reduced_book(monkeypatch) -> None:
    """第 19 章风险扫描会自带权重，因此跳过权重构建步骤。

    两条执行路径必须在同一个位置缩减总体，而且该位置必须在排名之前。若改为缩减已生成的权重，就是另一种操作，而且结果更差：对完整横截面应用 `top_k=2` 会各以一半权重选中 A、B；再移除 B 会导致一半仓位闲置现金，使覆盖策略在同一身份下持有与其母组合不同的投资组合。先缩减总体则会各以一半权重选中 A、C，这与常规执行一致。
    """
    from copy import deepcopy

    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal

    spec = _declared_spec(["A", "C"])
    prices = _prices(["A", "C"])

    precomputed = br.precompute_weights(
        _predictions(), deepcopy(spec), prices, case_study="us_firm_characteristics"
    )

    captured: dict = {}
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda s: s)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)

    def fake_vectorized(**kw):
        captured.update(kw)
        return {
            "daily_returns": pl.DataFrame(
                {"timestamp": [datetime(2024, 1, 1)], "daily_return": [0.0]}
            ),
            "metrics": {"sharpe": 0.0},
        }

    monkeypatch.setattr(br, "_run_vectorized", fake_vectorized)
    br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        deepcopy(spec),
        prices=prices,
        predictions=_predictions(),
        register=False,
    )
    ordinary = captured["weights"]

    key = ["timestamp", "symbol"]
    assert sorted(precomputed["symbol"].to_list()) == ["A", "C"]
    assert (
        precomputed.sort(key)
        .select(key + ["weight"])
        .equals(ordinary.sort(key).select(key + ["weight"]))
    ), (precomputed.sort(key).to_dicts(), ordinary.sort(key).to_dicts())
    # 投资组合保持满仓；此项用于捕获在资产配置后才缩减总体的情况。
    assert precomputed["weight"].sum() == pytest.approx(ordinary["weight"].sum())


def test_a_reduced_run_is_refused_on_the_canonical_tier() -> None:
    """通过禁止两种运行共存来解决问题，而非在下游过滤。

    缩减总体的运行现在拥有独立回测身份，因此过去会因“已完成”而跳过的运行，如今会在完整运行旁登记一行。下游没有任何机制区分二者：`resolve_best_predictions` 会对某预测的所有回测取 MAX(sharpe)，`resolve_best_backtest_runs` 会选择某阶段的最高 Sharpe。只基于少数标的计算出的 Sharpe 会使某配置排在完整面板结果之前。

    在那十个调用点进行过滤无法使用同一个正确默认值：标准注册表应排除缩减运行，但预览工作区中的每一行都是缩减运行，过滤后会清空整个工作区。因此，改为禁止两者进入同一注册表：缩减总体的运行属于预览运行，每个基于可缩减面板计算规格哈希的笔记本都必须显式声明这一点。`canonically_refused_parameters` 会从源码中读取拒绝条件，因此标准夹具路径会移除该配置，而不会因此抛出异常。
    """
    import re
    from pathlib import Path

    from tests.pm_helpers import canonically_refused_parameters
    from utils.paths import REPO_ROOT

    missing = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        text = path.read_text()
        if "max_symbols=MAX_SYMBOLS" not in text or "build_backtest_spec(" not in text:
            continue
        if "MAX_SYMBOLS" not in canonically_refused_parameters(path):
            missing.append(f"{path.parent.name}/{path.stem}")
        n_calls = len(re.findall(r"build_backtest_spec\(", text))
        if len(re.findall(r"traded_universe=", text)) < n_calls:
            missing.append(f"{path.parent.name}/{path.stem} (undeclared universe)")
    assert not missing, (
        "these hash a specification off a reducible panel without refusing the reduction "
        f"canonically, so a reduced row could reach the canonical registry: {missing}"
    )


def test_the_refusal_runs_after_papermill_injects_its_overrides() -> None:
    """若在参数单元格中拒绝运行，就会读取默认值，因而永远不会触发拒绝。

    Papermill 会将注入值放在带标签单元格之后的下一个单元格中。因此，如果把门控放在带标签单元格里，它实际读取的是 `MAX_SYMBOLS = 0`——即上方写死的字面量；标准运行传入非零值后就会跳过门控，直接以缩减总体对标准注册表执行扫描。最初添加拒绝条件时，`nasdaq100_microstructure/17_costs` 就发生过此问题；仅检查条件是否存在无法发现这一点。本测试会检查其实际位置。
    """
    from pathlib import Path

    from tests.pm_helpers import PARAMETERS_CELL_MARKER, _percent_cell_bounds
    from utils.paths import REPO_ROOT

    too_early = []
    for path in sorted((Path(REPO_ROOT) / "case_studies").glob("*/[0-9]*.py")):
        source = path.read_text()
        if 'EXECUTION_TIER == "canonical" and MAX_SYMBOLS' not in source:
            continue
        cells = _percent_cell_bounds(source)
        tagged = [
            (first, last) for header, first, last in cells if PARAMETERS_CELL_MARKER in header
        ]
        assert tagged, f"{path}: refuses MAX_SYMBOLS but declares no parameters cell"
        first, last = tagged[0]
        guard_line = next(
            i
            for i, line in enumerate(source.splitlines(), start=1)
            if 'EXECUTION_TIER == "canonical" and MAX_SYMBOLS' in line
        )
        if first <= guard_line <= last:
            too_early.append(f"{path.parent.name}/{path.stem}:{guard_line}")
    assert not too_early, (
        "these refuse a reduced canonical run from inside the parameters cell, which papermill "
        f"overwrites after: the guard reads the default and never fires: {too_early}"
    )


# `ensure_backtest_spec` normalizes a spec carried forward from an earlier stage rather than
# building one, and it had no `traded_universe` parameter, so the 21 call sites that reduce a
# panel on that path - every `*_holdout_backtest`, plus `16_risk_management` and `17_costs`
# across several case studies - had a reduction that reached `backtest_hash` through nothing.
# The four tests below hold the same two halves the
# `build_backtest_spec` group above holds: a declaration gets its own identity, and no
# declaration is byte-identical to before the parameter existed.


def _ensure_kwargs() -> dict:
    return dict(
        prices=_prices(["A", "B", "C", "D"]),
        prediction_hash="pred1",
        initial_cash=100_000.0,
    )


def _ensure(strategy_spec: dict, **kwargs) -> dict:
    import case_studies.utils.backtest_loaders as bl
    from case_studies.utils.backtest_presets import ensure_backtest_spec

    config = bl.get_backtest_config("us_firm_characteristics")
    return ensure_backtest_spec(
        "us_firm_characteristics", config, strategy_spec, **_ensure_kwargs(), **kwargs
    )


def test_a_carried_forward_spec_can_declare_the_universe_it_trades() -> None:
    """留出期路径：规格已采用标准格式，因此会走透传分支。"""
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(SPEC))
    declared = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "C"]))

    assert "traded_universe" not in without["strategy"]["signal"]
    assert declared["strategy"]["signal"]["traded_universe"] == _declaration(["A", "C"])
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_a_projected_spec_can_declare_the_universe_it_trades() -> None:
    """另一个分支：将扁平的 strategy_spec 投影到标准规格结构中。"""
    flat = {
        "signal": {"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        "execution": {"mode": "vectorized", "cadence": "daily", "step": 1},
    }
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(flat))
    declared = _ensure(deepcopy(flat), traded_universe=_declaration(["A", "C"]))

    assert "traded_universe" not in without["strategy"]["signal"]
    assert declared["strategy"]["signal"]["traded_universe"] == _declaration(["A", "C"])
    assert backtest_hash_from_parts("pred1", without) != backtest_hash_from_parts("pred1", declared)


def test_ensure_backtest_spec_declaring_nothing_is_what_it_was() -> None:
    """兼容性检查的另一半：现有 21 个调用点都不传该参数，因此回测身份不得改变。"""
    from copy import deepcopy

    from case_studies.utils.backtest_presets import serializable_backtest_spec
    from case_studies.utils.registry.specs import backtest_hash_from_parts

    without = _ensure(deepcopy(SPEC))
    explicit_none = _ensure(deepcopy(SPEC), traded_universe=None)

    assert serializable_backtest_spec(without) == serializable_backtest_spec(explicit_none)
    assert backtest_hash_from_parts("pred1", without) == backtest_hash_from_parts(
        "pred1", explicit_none
    )


def test_two_universes_of_the_same_size_do_not_hash_alike_on_this_path() -> None:
    """摘要包含标的列表，因此 {A, C} 和 {A, D} 属于两个不同的投资组合。"""
    from copy import deepcopy

    from case_studies.utils.registry.specs import backtest_hash_from_parts

    ac = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "C"]))
    ad = _ensure(deepcopy(SPEC), traded_universe=_declaration(["A", "D"]))
    assert backtest_hash_from_parts("pred1", ac) != backtest_hash_from_parts("pred1", ad)

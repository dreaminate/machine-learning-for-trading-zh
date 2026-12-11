"""测试 ``case_studies/utils/uncertainty.py`` 的 CSCV 分区与 PBO 冒烟路径。

覆盖 P2.5 新增的两部分：

1. ``_cscv_split_pairs``：当 ``n_folds`` 为 2、3、4 时，检查 IS/OOS 分区形状与
   平衡关系，包括折数为奇数时的非对称情况。
2. 向 ``compute_cohort_metrics`` 传入 ``fold_returns_by_hash`` 做端到端检查，确认
   ``pbo``、``pbo_median_oos_rank`` 与 ``pbo_mean_degradation`` 均有值，即
   ``compute_pbo`` 字段名和分区连接保持正确。
"""

from __future__ import annotations

import json
import warnings
from datetime import date, timedelta
from math import comb
from pathlib import Path

import numpy as np
import polars as pl
import pytest


@pytest.mark.parametrize(
    "n_folds, is_half, oos_half",
    [
        (2, 1, 1),  # 平衡分区
        (3, 1, 2),  # 非对称分区，多出的一折分给 OOS
        (4, 2, 2),  # 平衡分区
    ],
)
def test_cscv_split_pairs_partition_shape(n_folds: int, is_half: int, oos_half: int) -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    rng = np.random.default_rng(0)
    k_variants = 5
    fold_sharpes = rng.normal(size=(n_folds, k_variants))

    is_perf, oos_perf = _cscv_split_pairs(fold_sharpes)

    expected_n = comb(n_folds, n_folds // 2)
    assert is_perf.shape == (expected_n, k_variants)
    assert oos_perf.shape == (expected_n, k_variants)

    # 每一行都必须分别是原矩阵中 ``is_half`` 个 IS 折和 ``oos_half`` 个 OOS 折的
    # 均值；通过重建底层总和进行验证。
    for row_is, row_oos in zip(is_perf, oos_perf, strict=True):
        # IS 均值 × is_half + OOS 均值 × oos_half == 全部折之和
        total = fold_sharpes.sum(axis=0)
        reconstructed = row_is * is_half + row_oos * oos_half
        np.testing.assert_allclose(reconstructed, total, atol=1e-12)


def test_cscv_split_pairs_single_fold_returns_empty() -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    is_perf, oos_perf = _cscv_split_pairs(np.array([[1.0, 2.0, 3.0]]))
    assert is_perf.shape == (0, 3)
    assert oos_perf.shape == (0, 3)


def test_compute_cohort_metrics_populates_pbo_with_fold_returns() -> None:
    """端到端冒烟检查：至少 2 个变体且至少 2 折时，传入
    ``fold_returns_by_hash`` 后，PBO 字段必须为非空。

    P2.5 之前的代码会调用 ``compute_pbo(fs, fs)``，并读取错误的 ``PBOResult``
    属性名；这两类问题都会在本测试中表现为 NULL。
    """
    from case_studies.utils.uncertainty import compute_cohort_metrics

    rng = np.random.default_rng(7)
    n_periods = 252
    timestamps = pl.datetime_range(
        start=pl.datetime(2020, 1, 1),
        end=pl.datetime(2020, 12, 31),
        interval="1d",
        eager=True,
    ).head(n_periods)

    def _make_frame(mu: float) -> pl.DataFrame:
        ret = rng.normal(loc=mu / 252, scale=0.01, size=n_periods)
        return pl.DataFrame({"timestamp": timestamps, "ret": ret})

    # 构造 3 个“变体”，键采用 32 位十六进制 hash 形式，可满足下游外键约定；
    # 本测试只要求字典键稳定。
    returns_by_hash = {f"{i:032x}": _make_frame(mu=mu) for i, mu in enumerate([0.05, 0.08, 0.12])}

    n_folds = 4
    fold_returns_by_hash = {
        h: rng.normal(loc=0.0, scale=1.0, size=n_folds) for h in returns_by_hash
    }

    out = compute_cohort_metrics(
        returns_by_hash,
        periods_per_year=252,
        fold_returns_by_hash=fold_returns_by_hash,
        rademacher_n_simulations=50,
        rademacher_seed=0,
    )

    assert out, "compute_cohort_metrics returned empty dict — alignment failed"
    assert out["leader_hash"] in returns_by_hash
    assert out["k_variants"] == 3

    # PBO 字段必须有值，这是历史缺陷的直接检查面
    assert out["pbo"] is not None
    assert 0.0 <= out["pbo"] <= 1.0
    assert out["pbo_n_combinations"] == float(comb(n_folds, n_folds // 2))
    assert out["pbo_median_oos_rank"] is not None
    assert out["pbo_mean_degradation"] is not None
    assert out["pbo_n_folds"] == float(n_folds)


def test_an_overlay_that_sits_out_the_first_sessions_still_gets_a_paired_bootstrap() -> None:
    """风险叠加规则的用途之一就是让策略在某些时段空仓，这不能使其失去参与比较的资格。

    两个序列进入自助法前已按时间戳对齐，位置 i 在两侧代表同一时段。若分别转换两侧，开头的零收益段会被各自裁剪；当载体交易而挑战方案空仓时，后者就会更短，等长前置条件因而拒绝配对。``17_risk_management`` 曾因此对所有风险叠加方案报错。裁剪必须同时作用于两侧，只删除双方都尚未持仓的前缀。
    """
    from case_studies.utils.uncertainty import compute_paired_uncertainty

    rng = np.random.default_rng(3)
    baseline = rng.normal(0.0004, 0.01, size=60)
    challenger = baseline + rng.normal(0.0, 0.002, size=60)
    # The overlay is out of the market for the first three sessions the carrier trades.
    challenger[:3] = 0.0

    paired = compute_paired_uncertainty(
        challenger, baseline, n_boot=20, seed=5, challenger_overlays_baseline=True
    )

    assert paired["bootstrap_n"] == 20.0
    assert np.isfinite(paired["sharpe_diff"])
    assert paired["sharpe_diff_ci95_lo"] <= paired["sharpe_diff"] <= paired["sharpe_diff_ci95_hi"]


def test_a_paired_bootstrap_keeps_the_sessions_the_overlay_sat_out() -> None:
    """只删除开头双方都没有交易的时段。

    载体交易而风险叠加方案空仓的时段，正是比较所要测量效应的最大实例之一，无论它出现在样本开头还是中间。若等到两侧收益都非零才开始，就会恰好删除这些行，并沿被检验效果的方向将差值拉向零。联合裁剪对应“首个信号之前的 bar”，因此只要任一方首次持仓，样本就应开始。
    """
    from case_studies.utils.uncertainty import joint_returns

    #                       both flat  | carrier only | both trade | overlay sits out
    baseline = np.array([0.0, 0.0, 0.01, 0.02, 0.015, 0.03, -0.01])
    challenger = np.array([0.0, 0.0, 0.00, 0.00, 0.012, 0.03, -0.02])

    c, b = joint_returns(challenger, baseline, challenger_overlays_baseline=True)

    # Two leading sessions go; the two where only the carrier traded stay.
    assert c.size == b.size == 5
    np.testing.assert_allclose(b, baseline[2:])
    np.testing.assert_allclose(c, challenger[2:])


def test_an_overlay_flat_for_the_whole_sample_is_compared_rather_than_refused() -> None:
    """整个样本期都不持仓，是风险叠加规则给出的答案，不是缺少数据。

    若要求双方都交易才开始，此配对就完全没有起始时段，自助法返回空映射，``17_risk_management`` 随后报错。但风险叠加方案已在这些时段逐一作出决策，收益均为零；此时差值就是载体实际交易时段上的 Sharpe 取负。
    """
    from case_studies.utils.uncertainty import _sample_stats, compute_paired_uncertainty

    rng = np.random.default_rng(7)
    baseline = rng.normal(0.0006, 0.01, size=50)
    challenger = np.zeros(50)

    paired = compute_paired_uncertainty(
        challenger, baseline, n_boot=20, seed=2, challenger_overlays_baseline=True
    )

    assert paired
    assert paired["sharpe_diff"] == pytest.approx(-_sample_stats(baseline, 252).sharpe)


def test_a_strategy_is_not_charged_for_the_sessions_before_its_first_signal() -> None:
    """默认配对必须剔除挑战方案的预热期。

    策略回测的日收益从第一根 bar 开始，而不是从首个信号开始，所以序列开头会有零收益；作为比较对象的等权基准则从首个连接后的时段起已投资。这些行对策略而言属于样本前阶段，并非结果；若保留，就会压低其相对所有基准的 Sharpe。这与风险叠加情形相对，因此调用方必须说明配对类型，不能用同一条规则处理两者。
    """
    from case_studies.utils.uncertainty import compute_paired_uncertainty, joint_returns

    rng = np.random.default_rng(19)
    benchmark = rng.normal(0.0005, 0.008, size=60)
    strategy = rng.normal(0.0009, 0.011, size=60)
    # No signal yet for the first eight sessions the benchmark was invested through.
    strategy[:8] = 0.0

    c, b = joint_returns(strategy, benchmark)

    assert c.size == b.size == 52
    np.testing.assert_allclose(c, strategy[8:])
    np.testing.assert_allclose(b, benchmark[8:])

    # And the bootstrap agrees with the coercion it performs itself.
    paired = compute_paired_uncertainty(strategy, benchmark, n_boot=20, seed=4)
    overlay_reading = compute_paired_uncertainty(
        strategy, benchmark, n_boot=20, seed=4, challenger_overlays_baseline=True
    )
    assert paired["sharpe_diff"] > overlay_reading["sharpe_diff"]


def test_joint_returns_refuses_a_pair_that_did_not_arrive_aligned() -> None:
    """位置 i 必须已经代表同一交易时段；这里无法恢复错位的对应关系。"""
    from case_studies.utils.uncertainty import joint_returns

    with pytest.raises(ValueError, match="must arrive aligned"):
        joint_returns(np.ones(10), np.ones(9))


def test_a_paired_bootstrap_refuses_two_series_of_different_lengths() -> None:
    """若截断到较短序列的长度，就会悄悄比较不同的交易时段。"""
    from case_studies.utils.uncertainty import compute_paired_uncertainty

    rng = np.random.default_rng(11)
    baseline = rng.normal(0.0004, 0.01, size=40)

    assert compute_paired_uncertainty(baseline[:30], baseline, n_boot=10, seed=1) == {}


def test_bootstrap_uncertainty_uses_seeded_generator() -> None:
    from case_studies.utils.uncertainty import (
        compute_backtest_uncertainty,
        compute_independent_diff_uncertainty,
        compute_paired_uncertainty,
    )

    rng = np.random.default_rng(17)
    baseline = rng.normal(0.0002, 0.01, size=80)
    challenger = baseline + rng.normal(0.0001, 0.002, size=80)

    backtest = compute_backtest_uncertainty(challenger, n_boot=20, seed=41)
    paired = compute_paired_uncertainty(challenger, baseline, n_boot=20, seed=41)
    independent = compute_independent_diff_uncertainty(
        challenger,
        baseline[:60],
        n_boot=20,
        seed=41,
    )

    assert backtest["bootstrap_n"] == 20.0
    assert paired["bootstrap_n"] == 20.0
    assert independent["bootstrap_n"] == 20.0
    assert backtest == compute_backtest_uncertainty(challenger, n_boot=20, seed=41)
    assert paired == compute_paired_uncertainty(challenger, baseline, n_boot=20, seed=41)
    repeated_independent = compute_independent_diff_uncertainty(
        challenger,
        baseline[:60],
        n_boot=20,
        seed=41,
    )
    assert independent.keys() == repeated_independent.keys()
    np.testing.assert_allclose(
        list(independent.values()),
        list(repeated_independent.values()),
        equal_nan=True,
    )


def test_sparse_bootstrap_samples_do_not_emit_correlation_warnings() -> None:
    from case_studies.utils.uncertainty import compute_backtest_uncertainty

    sparse_returns = np.r_[np.zeros(70), np.ones(10) * 0.01]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = compute_backtest_uncertainty(sparse_returns, n_boot=100, seed=0)

    assert result["bootstrap_n"] == 100.0


def test_where_a_benchmark_pair_starts_is_pinned_by_what_it_returns() -> None:
    """只保留一个生成方，并直接陈述起点规则应满足的性质。

    ``20_strategy_synthesis/01_aggregate_synthesis.py`` 曾自带联合转换的副本 ``_joint_coerce``，而 ``case_studies/utils/paired_metrics.py`` 调用 ``joint_returns``。二者为同样的阶段转换写入 ``backtest_paired_metrics``；只修改一处，就会让同一行的 ``sharpe_diff`` 取决于哪个生成方最后运行。副本已移除，第 20 章调用共享辅助函数，因此测试不再需要拿第二份实现核对第一份。

    真正需要保护的是规则本身：策略与基准比较时，只保留双方收益均有限的时段，并从双方都开始交易的首个时段起算。断言直接检查返回结果，而非对照另一份算术实现；否则只是把重复代码移进了测试文件。

    配对样例通过构造而非随机抽样生成，因为边界情形是较早开始的一方在另一方开始当天恰好得到零收益，连续分布不会生成这样的精确值。
    """
    from case_studies.utils.uncertainty import joint_returns

    pairs = [
        # The boundary: the baseline is flat on the session the challenger first trades.
        (
            np.array([0.0, 0.0, 0.0, 0.011, 0.018, -0.009, 0.021]),
            np.array([0.01, -0.02, 0.015, 0.0, 0.02, -0.01, 0.03]),
        ),
        # The mirror: the challenger is flat on the session the baseline first trades.
        (
            np.array([0.012, -0.004, 0.0, 0.011, 0.018, -0.009, 0.021]),
            np.array([0.0, 0.0, 0.015, 0.02, 0.02, -0.01, 0.03]),
        ),
        # Both flat on the same opening session.
        (
            np.array([0.0, 0.0, 0.0, 0.011, 0.018]),
            np.array([0.0, 0.0, 0.0, 0.02, -0.01]),
        ),
        # A non-finite value inside the sample, dropped from both sides.
        (
            np.array([0.0, 0.01, np.nan, 0.011, 0.018]),
            np.array([0.02, 0.0, 0.005, 0.02, -0.01]),
        ),
    ]
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 40))
        challenger = rng.normal(0.0, 0.01, n)
        baseline = rng.normal(0.0, 0.01, n)
        challenger[: rng.integers(0, 6)] = 0.0
        baseline[: rng.integers(0, 6)] = 0.0
        challenger[rng.integers(0, n)] = 0.0
        baseline[rng.integers(0, n)] = 0.0
        pairs.append((challenger, baseline))

    for challenger, baseline in pairs:
        kept_c, kept_b = joint_returns(challenger, baseline)

        assert kept_c.size == kept_b.size, "a paired bootstrap refuses a misaligned pair"
        assert np.isfinite(kept_c).all() and np.isfinite(kept_b).all()

        finite = np.isfinite(challenger) & np.isfinite(baseline)
        survivors_c = np.asarray(challenger, dtype=np.float64)[finite]
        survivors_b = np.asarray(baseline, dtype=np.float64)[finite]
        both_trading = (survivors_c != 0.0) & (survivors_b != 0.0)

        if not both_trading.any():
            assert kept_c.size == 0, "no session where both traded is no sample"
            continue

        # The sample is a suffix of the jointly finite sessions, so nothing inside it is
        # reordered or dropped, and it opens on the first session where both were trading.
        assert kept_c.size == survivors_c.size - int(np.flatnonzero(both_trading)[0])
        np.testing.assert_allclose(kept_c, survivors_c[survivors_c.size - kept_c.size :])
        np.testing.assert_allclose(kept_b, survivors_b[survivors_b.size - kept_b.size :])
        assert kept_c[0] != 0.0 and kept_b[0] != 0.0
        assert not (
            (survivors_c[: survivors_c.size - kept_c.size] != 0.0)
            & (survivors_b[: survivors_b.size - kept_b.size] != 0.0)
        ).any(), "no earlier session had both sides trading"


def test_the_ch20_producer_can_say_which_pairing_it_holds() -> None:
    """旧副本未表明配对类型；无法表明类型的生成方总会把其中一种情形处理错。

    第 20 章的 ``_joint_coerce`` 硬编码了双方都交易才开始的规则。这适用于策略与基准：挑战方案开头的零收益是首个信号之前的预热；却不适用于风险叠加方案与其载体：此时空仓是主动持仓决策，也是比较要测量的效果。裁掉这些行，会沿被检验效果的方向将差值拉向零，旧副本无法表达这种区别。

    本笔记本当前构建的所有配对都属于第一类。重要的是，第二类现在也能表达：将来只需传入关键字参数，无须再复制一份采用另一条规则的转换代码。

    测试从笔记本源码中提取第 20 章的真实函数，而不重新实现，因为手动向共享辅助函数传标志的测试，看不到生成方如何使用该标志。
    """
    import ast

    from case_studies.utils.uncertainty import compute_paired_uncertainty, joint_returns

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    wanted = {"_populate_pair", "_min_paired_n"}
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    namespace: dict = {
        "np": np,
        "pl": pl,
        "joint_returns": joint_returns,
        "compute_paired_uncertainty": compute_paired_uncertainty,
        "compute_independent_diff_uncertainty": lambda *a, **k: {},
    }
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    populate_pair = namespace["_populate_pair"]

    # The challenger sits flat for its first six sessions while the baseline trades.
    rng = np.random.default_rng(5)
    baseline = rng.normal(0.0005, 0.01, 40)
    challenger = baseline + rng.normal(0.0, 0.002, 40)
    challenger[:6] = 0.0
    frames = [
        pl.DataFrame(
            {
                "timestamp": [date(2020, 1, 1) + timedelta(days=i) for i in range(40)],
                "ret": list(values),
            }
        )
        for values in (challenger, baseline)
    ]

    as_benchmark = populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        *frames,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=False,
    )
    as_overlay = populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "risk_overlay_leader",
        *frames,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=True,
    )

    assert as_benchmark["n_overlap"] == 34, "warmup before the challenger's first signal"
    assert as_overlay["n_overlap"] == 40, "six sessions the overlay chose to sit out"
    assert as_benchmark["sharpe_diff"] != as_overlay["sharpe_diff"], (
        "if the two shapes agreed, neither the keyword nor this test would be worth having"
    )


def test_the_overlay_trim_starts_at_the_earlier_of_the_two_first_sessions() -> None:
    """风险叠加规则与默认情形相对：任一方开始持仓时，样本就开始。"""
    from case_studies.utils.uncertainty import joint_returns

    baseline = np.array([0.0, 0.0, 0.01, 0.02, 0.0, 0.03])
    challenger = np.array([0.0, 0.012, 0.0, 0.0, 0.0, 0.02])

    c, b = joint_returns(challenger, baseline, challenger_overlays_baseline=True)

    assert c.size == b.size == 5
    np.testing.assert_allclose(c, challenger[1:])
    np.testing.assert_allclose(b, baseline[1:])


def test_a_full_mode_synthesis_refuses_a_registry_set_it_cannot_see() -> None:
    """The bad run was indistinguishable from a good one in its own output.

    On 2026-08-28 a synthesis run from a worktree carrying three of the nine registries
    stamped itself production and published a holdout Sharpe under prose describing nine
    case studies. The notebook printed a ``[MISSING]`` line per
    absent registry and carried on; the push gate caught it, several hours later.

    The refusal is lifted out of the notebook rather than reimplemented, because a test that
    rebuilds the condition by hand cannot see what the producer does with it.
    """
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "refuse_partial_full_mode"
    ]
    assert len(definitions) == 1, "the notebook no longer defines its full-mode precondition"
    namespace: dict = {}
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    refuse = namespace["refuse_partial_full_mode"]

    nine = [f"cs{i}" for i in range(9)]
    complete = {"expected": nine, "subset": [], "unreadable": [], "empty": []}

    # A complete set is what the notebook exists to aggregate.
    refuse(**complete)

    # An absent registry and a present-but-empty one each stop a full-mode run, and the
    # message names which case studies and which of the two problems they have.
    for field, offenders in (("unreadable", ["cs3"]), ("empty", ["cs7", "cs8"])):
        with pytest.raises(RuntimeError) as raised:
            refuse(**{**complete, field: offenders})
        for cs in offenders:
            assert cs in str(raised.value)

    # A subset run is the per-case-study driver path, not a full-mode publish, so the same
    # incomplete registry set goes through.
    refuse(**{**complete, "subset": ["cs0"], "empty": ["cs7"]})

    # The seeded test registry is not the production store, and that escape is explicit.
    refuse(**{**complete, "empty": ["cs7"], "enforce": False})


def test_a_subset_synthesis_run_leaves_the_chapter_artifacts_alone(tmp_path: Path) -> None:
    """The completeness check and the export block have to agree, and they did not.

    The refusal above tells a reader that a subset run repopulates one case study. The
    export block wrote every chapter-wide table unconditionally, so taking that route
    replaced nine case studies' worth of tables with one's - the same reader-facing artifact
    the check exists to protect. Asserted on the files, because
    the defect was that the files changed.
    """
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "20_strategy_synthesis" / "01_aggregate_synthesis.py").read_text()
    tree = ast.parse(source)
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "write_chapter_artifacts"
    ]
    assert len(definitions) == 1, "the notebook no longer routes its exports through one writer"
    namespace: dict = {"json": json, "pl": pl, "Path": Path}
    exec(  # noqa: S102 - running the producer itself is the point of the check
        compile(ast.Module(body=definitions, type_ignores=[]), "01_aggregate_synthesis", "exec"),
        namespace,
    )
    write_chapter_artifacts = namespace["write_chapter_artifacts"]

    complete = pl.DataFrame({"case_study": [f"cs{i}" for i in range(9)], "sharpe": [0.1] * 9})
    frames = {"backtest_comparison.parquet": complete, "absent.parquet": None}
    documents = {"all_synthesis.json": {"cs0": 1}}

    written = write_chapter_artifacts(tmp_path, frames, documents, subset=[])
    assert written == ["backtest_comparison.parquet", "all_synthesis.json"]
    assert not (tmp_path / "absent.parquet").exists(), "a None frame writes nothing"
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}

    one = pl.DataFrame({"case_study": ["cs0"], "sharpe": [9.9]})
    assert (
        write_chapter_artifacts(
            tmp_path,
            {"backtest_comparison.parquet": one},
            {"all_synthesis.json": {"cs0": 2}},
            subset=["cs0"],
        )
        == []
    )
    after = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert after == before, "a subset run overwrote the artifacts that cover every case study"

"""nasdaq HAR 滚动流程的输出必须与手写重拟合循环完全一致。

`04_model_based_features` 此前会自行遍历重拟合边界：对每根 bar 切片尾随窗口、删除含空值的行、执行最小二乘、预测该 bar，并与提前一根 bar 所作的预测相减。该循环现已移除，改用 `walk_forward_feature` 的日程，这正是标准化规格第 4 项要求的内容。

此处提供测试而非主观结论，依据的是标准化规格第 7b 项。`model_based.parquet` 会在 `computation.feature_artifacts` 中以整个文件的 sha256 固定；因此，只有转换后不改变任何数值，此案例研究中已登记的训练运行才继续有效。下方保留了被移除循环的原样实现，作为新路径必须复现的参照：要求完全一致，而非仅落在容差范围内，因为两者是在相同 bar 上执行相同运算。

这些序列旨在覆盖导致旧循环产生相应空值模式的三个分支：开头的预热期中最宽组件尚无取值；某一段数据过少，无法识别回归模型，因此跳过重拟合；以及设计矩阵秩不足的常数区间。
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import yaml

from case_studies.utils.temporal import walk_forward_feature

FIT_WINDOW = 120
MIN_TRAIN_OBS = 20


def har_loop(
    rv_5: np.ndarray,
    rv_15: np.ndarray,
    rv_60: np.ndarray,
    fit_window: int = FIT_WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`04_model_based_features` 接入测试框架之前使用的重拟合循环。"""
    n = len(rv_5)
    har_forecast = np.full(n, np.nan)
    har_residual = np.full(n, np.nan)
    har_betas = np.full((n, 4), np.nan)

    for t in range(fit_window + 1, n):
        start = t - fit_window
        y_train = rv_5[start + 1 : t + 1]
        X_train = np.column_stack(
            [np.ones(fit_window), rv_5[start:t], rv_15[start:t], rv_60[start:t]]
        )

        valid_mask = np.isfinite(y_train) & np.all(np.isfinite(X_train), axis=1)
        if valid_mask.sum() < MIN_TRAIN_OBS:
            continue

        try:
            beta = np.linalg.lstsq(X_train[valid_mask], y_train[valid_mask], rcond=None)[0]
        except np.linalg.LinAlgError:
            continue

        har_betas[t] = beta

        x_t = np.array([1.0, rv_5[t], rv_15[t], rv_60[t]])
        if np.all(np.isfinite(x_t)):
            har_forecast[t] = x_t @ beta
            if np.isfinite(rv_5[t]):
                har_residual[t] = (
                    rv_5[t] - har_forecast[t - 1] if np.isfinite(har_forecast[t - 1]) else np.nan
                )

    return har_forecast, har_residual, har_betas


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "case_studies/nasdaq100_microstructure/04_model_based_features.py"
)


def _notebook_har_functions() -> tuple[Callable, Callable]:
    """按笔记本定义提取 `fit_har_window` 和 `apply_har`。

    直接从源码提取，而非在此重新实现。若使用本地副本，笔记本发生变化后，本文件仍会与自身一致；等价性测试就可能在毫无意义的情况下通过。不能导入该模块，因为它会在导入时读取 3.6 GB 的面板。因此，仅单独编译这两个函数定义，并从笔记本读取的同一 `setup.yaml` 中提供其引用的模块级常量。
    """
    tree = ast.parse(NOTEBOOK.read_text())
    wanted = {"fit_har_window", "apply_har"}
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    missing = wanted - {n.name for n in defs}
    if missing:
        raise AssertionError(f"04_model_based_features no longer defines {sorted(missing)}")

    setup = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1]
            / "case_studies/nasdaq100_microstructure/config/setup.yaml"
        ).read_text()
    )
    namespace: dict = {
        "np": np,
        "HAR_MIN_TRAIN_OBS": setup["model_based"]["har"]["min_train_obs"],
    }
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["fit_har_window"], namespace["apply_har"]


fit_har_window, apply_har = _notebook_har_functions()


def har_walk(rv_5: np.ndarray, rv_15: np.ndarray, rv_60: np.ndarray):
    """笔记本当前采用的执行路径。"""
    series = np.column_stack([rv_5, rv_15, rv_60, np.append(rv_5[1:], np.nan)])
    emitted = walk_forward_feature(
        series,
        timestamps=np.arange(len(series)),
        burnin=FIT_WINDOW + 1,
        refit_every=1,
        window=FIT_WINDOW,
        fit=fit_har_window,
        apply=apply_har,
        apply_scope="block",
        n_features=4,
        on_fit_error="skip",
    )
    forecast, betas = emitted[:, 0], emitted[:, 1:]
    previous = np.concatenate([[np.nan], forecast[:-1]])
    residual = np.where(np.isfinite(forecast) & np.isfinite(previous), rv_5 - previous, np.nan)
    return forecast, residual, betas


def _components(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造具有真实面板中空值与秩结构的已实现方差组件。"""
    rng = np.random.default_rng(seed)
    r2 = np.abs(rng.standard_normal(n)) ** 2 * 1e-8
    # 在常数区间中，三个组件均不再变化，因此其中的窗口会形成秩不足的设计矩阵；lstsq 的解与本测试的循环行为无关。
    r2[400:560] = 4e-9
    rv_5 = np.full(n, np.nan)
    rv_15 = np.full(n, np.nan)
    rv_60 = np.full(n, np.nan)
    for t in range(60, n):
        rv_5[t] = r2[t - 5 : t].mean()
        rv_15[t] = r2[t - 15 : t].mean()
        rv_60[t] = r2[t - 60 : t].mean()
    # 这一段无法用于重拟合：刚好越过该段末尾的窗口中，可用行少于 MIN_TRAIN_OBS，因此旧循环会跳过拟合并留下空值。
    rv_15[130:245] = np.nan
    return rv_5, rv_15, rv_60


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_walk_reproduces_the_loop_it_replaced(seed: int) -> None:
    rv_5, rv_15, rv_60 = _components(900, seed)

    want_forecast, want_residual, want_betas = har_loop(rv_5, rv_15, rv_60)
    got_forecast, got_residual, got_betas = har_walk(rv_5, rv_15, rv_60)

    # 旧循环保留了一个从未输出的截距；滚动流程会输出笔记本实际读取的三个斜率。比较两者的输出即可。
    np.testing.assert_array_equal(got_forecast, want_forecast)
    np.testing.assert_array_equal(got_residual, want_residual)
    np.testing.assert_array_equal(got_betas, want_betas[:, 1:])


def test_the_series_exercises_the_skip_and_the_warmup() -> None:
    """仅比较两个全空数组会直接通过，却不能证明任何行为。"""
    rv_5, rv_15, rv_60 = _components(900, 0)
    forecast, residual, betas = har_walk(rv_5, rv_15, rv_60)

    assert np.isnan(forecast[: FIT_WINDOW + 1]).all(), "the burn-in has to carry no value"
    assert np.isfinite(forecast).sum() > 400, "most bars past the burn-in should carry a fit"
    assert np.isnan(forecast[FIT_WINDOW + 1 :]).any(), "no refit was ever skipped"
    assert np.isfinite(residual).sum() > 400
    assert np.isfinite(betas).all(axis=1).sum() > 400


def test_the_declared_floor_is_the_one_this_file_exercises() -> None:
    """笔记本函数会引用从 setup.yaml 传入的 `HAR_MIN_TRAIN_OBS`。

    上方的等价性比较对象是一个将该下限写死的循环，因此只有声明值与循环编写时使用的值相同，两者才会一致。若声明值改变，本测试会在此失败，而不是悄然比较两个不同模型。
    """
    setup = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1]
            / "case_studies/nasdaq100_microstructure/config/setup.yaml"
        ).read_text()
    )
    har = setup["model_based"]["har"]
    assert har["min_train_obs"] == MIN_TRAIN_OBS
    assert har["fit_window"] == FIT_WINDOW
    assert har["refit_every"] == 1, "the loop this file pins refits at every bar"

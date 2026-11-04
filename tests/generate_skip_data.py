"""为缺少输入数据的笔记本生成合成中间产物。

运行一次即可向 test-data 仓库补充最小的合成产物，让其余被跳过的笔记本能够执行代码路径。

用法：
    uv run python tests/generate_skip_data.py --output ~/ml4t/test-data

以下内容都会生成在 ``intermediates/`` 下：
1. 引擎差异预测（Ch16/07）
2. 信号质量综合分析数据（Ch20/02）
3. MLOps registry 和占位预测（Ch26/03、Ch26/06）

本脚本不会写入 ``data/``。以前有两个生成器会写入该目录，而且写入的路径都没有读取者：

- ``generate_sec_10q_mda`` 曾将 ``alternative/text/sp500_10q_mda.parquet`` 写入磁盘，其中包含非规范列 ``mda_text``；
  但 ``load_sp500_10q_mda`` 实际读取 ``equities/fundamentals/10q/sp500/reference/all_10q_filings.parquet``。
  后者来自生产数据，并作为 ``sec_filing_references`` 在 ``tests/create_test_data.py`` 中声明；因此 Ch10/09 一直使用真实模式运行，
  合成副本没有任何读取者。
- ``enrich_adv_columns`` 曾将 ``adv_21d`` 添加到 ``etfs/etf_universe.parquet`` 和 ``equities/us_equities.parquet``。
  这两个路径都不存在：fixture 实际包含 ``etfs/market/`` 和 ``equities/market/us_equities/``，所以每次运行都会打印 "SKIP (not found)"。
  没有笔记本会从这两个文件读取 ``adv_21d``。

将本脚本排除在 ``data/`` 之外，才能明确统计 fixture 的数据生产者：``tests/create_test_data.py`` 根据生产数据生成内容，
``tests/generate_test_microstructure.py`` 生成合成数据；``tests/test_every_fixture_file_has_a_producer.py`` 会检查 fixture 是否由这两者之一生成。

FNSPID 新闻 fixture 也不在此脚本中生成。它由 ``tests/create_test_data.py`` 从生产数据抽样；其中的 ``fnspid_news`` 数据集会按照
us_equities 面板的日期范围限定新闻日期，确保 07_news_return_signals 的价格连接有日期可匹配。以前放在此处的合成生成器会写入 2022-2024 年的数据，
超出了该面板的结束日期。
"""

import argparse
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

np.random.seed(42)

SYMBOLS_ETF = ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF", "XLK", "XLE", "EFA", "VWO"]
SYMBOLS_EQ = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ"]


def generate_engine_divergence_predictions(intermediates_dir: Path):
    """生成带有 model 列的预测，供 Ch16/07 引擎差异分析使用。"""
    out = intermediates_dir / "ch16_signal_method_comparison"
    out.mkdir(parents=True, exist_ok=True)

    dates = pl.date_range(date(2022, 1, 3), date(2023, 12, 29), "1d", eager=True)
    rows = []
    for d in dates:
        for sym in SYMBOLS_ETF[:5]:
            rows.append(
                {
                    "timestamp": d,
                    "symbol": sym,
                    "prediction": np.random.normal(0, 0.02),
                    "model": "ridge_a1.0",
                }
            )

    df = pl.DataFrame(rows)
    df.write_parquet(out / "predictions_with_model.parquet")
    print(f"  Engine divergence: {len(df)} rows -> {out}")


def generate_signal_quality_data(intermediates_dir: Path):
    """为 Ch20/02 信号质量笔记本生成合成数据。"""
    # 笔记本读取 Ch20/01 aggregate_synthesis 的输出
    out = intermediates_dir / "ch20_synthesis"
    out.mkdir(parents=True, exist_ok=True)

    case_studies = [
        "etfs",
        "crypto_perps_funding",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "us_firm_characteristics",
        "fx_pairs",
        "cme_futures",
        "sp500_options",
        "us_equities_panel",
    ]
    models = ["linear/ridge", "gbm/leaves_15", "deep_learning/lstm", "tabular_dl/tabm_l"]

    # IC 比较数据
    ic_rows = []
    for cs in case_studies:
        for model in models:
            ic_rows.append(
                {
                    "case_study": cs,
                    "source": model,
                    "ic_mean": np.random.uniform(-0.02, 0.06),
                    "ic_std": np.random.uniform(0.01, 0.04),
                    "n_folds": 5,
                }
            )

    ic_df = pl.DataFrame(ic_rows)
    ic_df.write_parquet(out / "ic_comparison.parquet")

    # 合成数据 JSON
    synthesis = {
        "case_studies": {
            cs: {
                "champion": {
                    "source": "gbm/leaves_15",
                    "sharpe": float(np.random.uniform(-0.5, 2.0)),
                },
                "holdout": {
                    "ic": float(np.random.uniform(-0.02, 0.1)),
                    "sharpe": float(np.random.uniform(-1, 3)),
                },
            }
            for cs in case_studies
        }
    }
    (out / "all_synthesis.json").write_text(json.dumps(synthesis, indent=2))
    print(f"  Signal quality: IC comparison + synthesis -> {out}")


def generate_mlops_data(intermediates_dir: Path):
    """生成 Ch26/03 和 Ch26/06 所读取的 registry 和占位预测。"""
    # Ch26/03 需要 registry 中存在一条 linear/lasso 验证运行记录
    out = intermediates_dir / "us_equities_panel" / "run_log"
    out.mkdir(parents=True, exist_ok=True)

    db_path = out / "registry.db"
    db = sqlite3.connect(str(db_path))
    db.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            run_id TEXT PRIMARY KEY,
            entry_point TEXT,
            source TEXT,
            label TEXT,
            config_hash TEXT,
            created_at TEXT,
            ic_mean REAL,
            status TEXT DEFAULT 'completed'
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_sets (
            pred_id TEXT PRIMARY KEY,
            run_id TEXT,
            entry_point TEXT,
            source TEXT,
            label TEXT,
            config_hash TEXT,
            created_at TEXT,
            ic_mean REAL,
            n_rows INTEGER,
            pred_path TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS prediction_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
            pred_id TEXT,
            fold INTEGER,
            ic REAL,
            n_rows INTEGER
        )
    """)

    # 插入少量合成运行记录
    for i, (source, ic) in enumerate(
        [
            ("linear/ridge_a1.0", 0.025),
            ("linear/lasso_a0.01", 0.018),
            ("gbm/leaves_15_mae", 0.042),
        ]
    ):
        run_id = f"run_{i:03d}"
        pred_id = f"pred_{i:03d}"
        db.execute(
            "INSERT OR REPLACE INTO training_runs VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                "06_linear" if "linear" in source else "07_gbm",
                source,
                "fwd_ret_1d",
                f"hash_{i}",
                "2026-01-01T00:00:00",
                ic,
                "completed",
            ),
        )
        db.execute(
            "INSERT OR REPLACE INTO prediction_sets VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                pred_id,
                run_id,
                "06_linear" if "linear" in source else "07_gbm",
                source,
                "fwd_ret_1d",
                f"hash_{i}",
                "2026-01-01T00:00:00",
                ic,
                1000,
                f"predictions/{pred_id}.parquet",
            ),
        )
        for fold in range(5):
            db.execute(
                "INSERT INTO prediction_metrics (pred_id, fold, ic, n_rows) VALUES (?,?,?,?)",
                (pred_id, fold, ic + np.random.normal(0, 0.005), 200),
            )

    db.commit()
    db.close()
    print(f"  MLOps registry: 3 runs -> {db_path}")

    # 为 registry 条目生成占位预测
    preds_dir = out.parent / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    dates = pl.date_range(date(2023, 1, 2), date(2023, 12, 29), "1d", eager=True)
    for i in range(3):
        rows = []
        for d in dates:
            for sym in SYMBOLS_EQ[:5]:
                rows.append(
                    {
                        "timestamp": d,
                        "symbol": sym,
                        "prediction": np.random.normal(0, 0.02),
                        "fold": np.random.randint(0, 5),
                    }
                )
        df = pl.DataFrame(rows)
        df.write_parquet(preds_dir / f"pred_{i:03d}.parquet")
    print(f"  MLOps predictions: 3 files -> {preds_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic intermediates for skipped notebooks"
    )
    parser.add_argument("--output", required=True, help="Test data repo root")
    args = parser.parse_args()

    intermediates_dir = Path(args.output) / "intermediates"

    print("Generating synthetic intermediates for skipped notebooks...")
    print()

    print("[1/3] Engine divergence predictions (Ch16/07)...")
    generate_engine_divergence_predictions(intermediates_dir)

    print("[2/3] Signal quality synthesis data (Ch20/02)...")
    generate_signal_quality_data(intermediates_dir)

    print("[3/3] MLOps registry and predictions (Ch26/03, Ch26/06)...")
    generate_mlops_data(intermediates_dir)

    print()
    print("Done! Now commit changes to the test-data repo and update overrides.yaml.")


if __name__ == "__main__":
    main()

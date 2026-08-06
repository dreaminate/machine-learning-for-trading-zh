"""从真实 ``registry.db`` 抽样，写入测试中间产物。

从每个案例的生产 registry 复制具有代表性的子集到测试数据仓库，使
insight、synthesis 与 strategy_analysis notebook 在 CI 中使用真实结构的数据。

抽样策略：
- 模型侧表（training_runs、prediction_sets、prediction_metrics、fold_metrics）
  体量较小，全部复制；
- 回测表按 ``family × stage`` 选择 Sharpe 排名前 N 的记录，并保留全部 holdout
  回测及对应的 backtest_fold_metrics。

用法：
    uv run python tests/sample_registry_for_tests.py

写入：``~/ml4t/test-data/intermediates/{cs}/run_log/registry.db``
"""

import contextlib
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CODE_CS_DIR = REPO_ROOT / "case_studies"

TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data"
INTERMEDIATES_DIR = TEST_DATA_ROOT / "intermediates"

CASE_STUDY_IDS = [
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

# 每个 (family, stage) 按 Sharpe 绝对值保留前 N 个回测
TOP_N_PER_GROUP = 3


def _copy_rows(src, dst, table: str, rows: list) -> int:
    """对列名正确加引号后，把记录写入目标表。"""
    if not rows:
        return 0
    cols = [d[0] for d in src.execute(f"SELECT * FROM {table} LIMIT 1").description]
    quoted = [f'"{c}"' for c in cols]
    ph = ",".join(["?"] * len(cols))
    dst.executemany(f"INSERT OR IGNORE INTO {table} ({','.join(quoted)}) VALUES ({ph})", rows)
    return len(rows)


def sample_registry(cs_id: str) -> dict:
    """从生产 registry 抽样到测试中间产物，并返回统计信息。"""
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    if not src_db.exists():
        return {"status": "SKIP", "reason": "no source registry.db"}

    dst_dir = INTERMEDIATES_DIR / cs_id / "run_log"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_dir / "registry.db"

    # 删除旧数据库，从空库开始
    dst_db.unlink(missing_ok=True)

    src = sqlite3.connect(str(src_db))
    try:
        dst = sqlite3.connect(str(dst_db))
        try:
            return _populate_sample_db(src, dst, dst_db)
        finally:
            dst.close()
    finally:
        src.close()


def _populate_sample_db(src, dst, dst_db) -> dict:
    stats: dict = {}

    # 1. 从来源数据库复制 schema，即导出 CREATE 语句
    schema_sql = []
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall():
        schema_sql.append(row[0])
    for sql in schema_sql:
        dst.execute(sql)

    # 同时复制索引
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
    ).fetchall():
        with contextlib.suppress(sqlite3.OperationalError):
            dst.execute(row[0])

    # 2. 完整复制模型侧表
    for table in ["training_runs", "prediction_sets", "prediction_metrics", "fold_metrics"]:
        rows = src.execute(f"SELECT * FROM {table}").fetchall()
        n = _copy_rows(src, dst, table, rows)
        stats[table] = n

    # 3. 回测抽样：每个 (family, stage) 按 |Sharpe| 取前 N 个，并保留全部 holdout
    # 首先取得待抽样的 backtest hash
    sampled_bt_hashes = set()

    # 3a. 每个 family × stage 的前 N 个 validation 回测
    top_n_sql = """
        WITH ranked AS (
            SELECT
                b.backtest_hash,
                b.stage,
                t.family,
                bm.sharpe,
                ROW_NUMBER() OVER (
                    PARTITION BY b.stage, t.family
                    ORDER BY ABS(bm.sharpe) DESC
                ) AS rn
            FROM backtest_runs b
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE p.split != 'holdout'
        )
        SELECT backtest_hash FROM ranked WHERE rn <= ?
    """
    for row in src.execute(top_n_sql, (TOP_N_PER_GROUP,)).fetchall():
        sampled_bt_hashes.add(row[0])

    # 3b. 全部 holdout 回测
    holdout_sql = """
        SELECT b.backtest_hash
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        WHERE p.split = 'holdout'
    """
    for row in src.execute(holdout_sql).fetchall():
        sampled_bt_hashes.add(row[0])

    stats["backtest_runs_sampled"] = len(sampled_bt_hashes)

    # 3c. 复制抽样回测数据（运行、指标与 fold_metrics）
    if sampled_bt_hashes:
        hash_list = list(sampled_bt_hashes)
        batch_size = 500

        for table in ["backtest_runs", "backtest_metrics", "backtest_fold_metrics"]:
            count = 0
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    f"SELECT * FROM {table} WHERE backtest_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                count += _copy_rows(src, dst, table, rows)
            stats[table] = count

    dst.commit()

    stats["file_size_kb"] = dst_db.stat().st_size // 1024
    stats["status"] = "OK"
    return stats


def main():
    print(f"Sampling registries from {CODE_CS_DIR}")
    print(f"Writing to {INTERMEDIATES_DIR}")
    print(f"Top {TOP_N_PER_GROUP} backtests per (family × stage) + all holdout\n")

    total_size = 0
    for cs_id in CASE_STUDY_IDS:
        print(f"--- {cs_id} ---")
        stats = sample_registry(cs_id)
        if stats["status"] != "OK":
            print(f"  {stats['status']}: {stats.get('reason', '')}")
            continue
        for table in [
            "training_runs",
            "prediction_sets",
            "prediction_metrics",
            "fold_metrics",
            "backtest_runs",
            "backtest_metrics",
            "backtest_fold_metrics",
        ]:
            print(f"  {table:30s} {stats.get(table, 0):>6}")
        print(f"  {'file size (KB)':30s} {stats['file_size_kb']:>6}")
        total_size += stats["file_size_kb"]

    print(f"\nTotal registry size: {total_size} KB ({total_size / 1024:.1f} MB)")


if __name__ == "__main__":
    main()

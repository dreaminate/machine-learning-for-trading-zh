"""Sample real registry.db data into test intermediates.

Copies a representative subset from each case study's production registry
into the test-data repo. This gives insight/synthesis/strategy_analysis
notebooks real data to work with in CI.

Sampling strategy:
- Model-side tables (training_runs, prediction_sets, prediction_metrics,
  fold_metrics): copied in full — small enough.
- Backtest tables: top N per (family × stage) by Sharpe, plus ALL holdout
  backtests, plus the COMPLETE cost_sensitivity and risk_overlay set of every
  prediction those two rules retain. Includes corresponding
  backtest_fold_metrics.

The last rule matters: strategy-analysis notebooks plan the full declared grid
for the prediction they select and assert its exact row count, so a partially
sampled downstream set fails a contract production satisfies.

Usage:
    uv run python tests/sample_registry_for_tests.py
    uv run python tests/sample_registry_for_tests.py --output ~/ml4t/test-data/intermediates

Writes to: <--output>/{cs}/run_log/registry.db
"""

import argparse
import contextlib
import shutil
import sqlite3
import sys
from pathlib import Path

try:
    from tests.fixture_registry import (
        capture_backed_prediction_rows,
        restore_backed_prediction_rows,
    )
except ModuleNotFoundError:  # 与 generate_intermediates.py 一样作为独立脚本运行
    from fixture_registry import capture_backed_prediction_rows, restore_backed_prediction_rows

REPO_ROOT = Path(__file__).parent.parent
CODE_CS_DIR = REPO_ROOT / "case_studies"

TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data"
DEFAULT_INTERMEDIATES_DIR = TEST_DATA_ROOT / "intermediates"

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

# 按绝对 Sharpe 值，为每个（label、family、stage）保留排名靠前的 N 个回测。
#
# 分组中包含 label，因为笔记本会遍历所有已声明的 label，而不只遍历主 label。某个案例研究声明了五个 label；一个阶段中某个 family 的
# |Sharpe| 排名前三的回测可能全都属于同一个 label——因此，fixture 中的 `fwd_dir_5d` 有十五次训练运行、十五个 prediction set，却没有一个回测；
# 所有要求每个已声明 label 都有基准回测的笔记本，都会在一个不可能满足该条件的 fixture 上失败。完全丢弃某个 label，并不会让 registry 变小，
# 而是改变了 registry 的结构。
TOP_N_PER_GROUP = 3

# 每个案例研究中，已发布笔记本会按（family、label、config_name、split）筛选并引用特定 prediction set。这些条目不能只有 registry 行：
# 笔记本还会检查 run_log/predictions/<hash>/predictions.parquet 是否存在，并读取该文件。此前 registry 样本包含该行，fixture 目录树却没有对应产物；
# 26_mlops_governance/02_online_drift_detection 会因缺少其中任一项而失败。
#
# 按配置声明，而不是按 prediction hash 声明。prediction hash 基于内容寻址，因此案例研究重新拟合后 hash 会变化，但笔记本请求的配置不会变化。
# 此表此前正是因此过时：它在 2026-09-09 列出的三个 hash 在本机任何 registry 中都不存在，所以每个运行到此处的案例研究都会触发异常，
# 引用这些 hash 的笔记本也无法在 CI 之外运行。现在笔记本固定配置名称并解析对应 hash，此表也采用同样方式。
# 两本笔记本共声明四项：每本默认指定一个 incumbent 和一个 challenger；共享的 incumbent 是 `ols`，两本笔记本都将 challenger 覆盖为同一个
# `ridge_a10000000.0`，该 override 配置位于 `tests/overrides.yaml`。这些 override 值会与此处的声明进行校验，见 test_sample_registry_for_tests.py。
# 26/02 的 override 仅在此处声明领先于已部署 fixture 时需要；重新生成的 `us_equities_panel` 包含全部四项后即可删除。26/03 的 override 不能删除：
# 其默认 candidate 无法通过生产环境的 promotion gate，而 fixture 中唯一能通过该门槛的 candidate 是 `ridge_a10000000.0`；
# 因此该 override 能让 CI 继续测试 promotion 分支，而不会重复生产环境中的拒绝结果。
PINNED_PREDICTION_CONFIGS = {
    "us_equities_panel": [
        # 26/02_online_drift_detection 的 OLS_CONFIG，26/03_safe_model_rollout 的 INCUMBENT_CONFIG
        ("linear", "fwd_ret_1d", "ols", "validation"),
        # 26/02_online_drift_detection 的 RIDGE_CONFIG，已发布的默认值
        ("linear", "fwd_ret_1d", "ridge_a1000000.0", "validation"),
        # 26/02_online_drift_detection 的 RIDGE_CONFIG 和 26/03_safe_model_rollout 的
        # CANDIDATE_CONFIG；两者都配置在 tests/overrides.yaml 中
        ("linear", "fwd_ret_1d", "ridge_a10000000.0", "validation"),
        # 26/03_safe_model_rollout 的 CANDIDATE_CONFIG，已发布的默认值
        ("linear", "fwd_ret_1d", "ridge_a100.0", "validation"),
    ],
}

# 对固定 prediction artifact 做抽样时要保留的 symbols。生产预测文件每个都超过 100 MB，因此 fixture 只保留一部分。
#
# 这是上限而非目标值——通常真正限制数量的是 fixture 自身的 universe，固定集合会与之取交集。若笔记本要将同一预测流排名并构建多头和空头组合，
# 则*每个评估日*都必须有超过 2 * top_k 个 symbols；否则两条腿会持有相同资产，所有价差都会变成零。26/03_safe_model_rollout 在生产中使用
# TOP_K = 100，正因如此，tests/overrides.yaml 将其覆盖为 10。若固定产物无法在每个日期提供超过 2 * TOP_K 个 symbols，请调低该 override。
PINNED_PREDICTION_SYMBOLS = 200

# 按案例研究声明固定产物所属 universe 的来源路径，这些路径均相对于 test-data 根目录。市场数据 parquet 是关键来源——
# 26/02_online_drift_detection 会从 ML4T_DATA_PATH 重新推导流动性 universe，而不是从 intermediates 读取——特征表也需要参与交集，
# 因为若预测 symbol 不在特征表中，就没有可用于连接的特征。symbol 列不预先声明，而是从每个文件的 schema 中解析：该市场数据 parquet 仍使用旧列名
# `ticker`，而使用 `symbol` 的规范快照应重新生成，而不是因此失败。
#
# 交集针对整个文件，而不是笔记本的 ADV 窗口。在此复刻 get_liquid_universe 会让 sampler 依赖某一本笔记本的流动性规则，并在规则更改时过时；
# 若 universe 通过此处检查却在连接时缩减，笔记本内部的广度下限会负责发现。
PINNED_UNIVERSE_SOURCES = {
    "us_equities_panel": [
        "data/equities/market/us_equities/us_equities.parquet",
        "intermediates/us_equities_panel/features/financial.parquet",
    ],
}

# 优先级与 data/equities/loader.py:69 一致；两列都存在时，该处会选择 `ticker`。若此处优先使用 `symbol`，fixture universe 就会基于不同于
# 笔记本实际加载的列来构建。
SYMBOL_COLUMN_CANDIDATES = ("ticker", "symbol")

# 预测产物用于评分的实际结果列。固定产物必须逐行保持一致，不能只要求键相同；见 preflight_pinned_predictions。
PREDICTION_TARGET_COLUMN = "actual"


def _has_table(connection, table: str) -> bool:
    """判断 registry 中是否存在此表。

    单元测试构建的 stub registry 只包含当前案例需要的表；在某个表加入 schema 之前创建的规范 registry 也具有相同结构。
    """
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _copy_rows(src, dst, table: str, rows: list) -> int:
    """将记录插入 dst 表，并正确引用列名。"""
    if not rows:
        return 0
    cols = [d[0] for d in src.execute(f"SELECT * FROM {table} LIMIT 1").description]
    quoted = [f'"{c}"' for c in cols]
    ph = ",".join(["?"] * len(cols))
    dst.executemany(f"INSERT OR IGNORE INTO {table} ({','.join(quoted)}) VALUES ({ph})", rows)
    return len(rows)


def rejected_output_root(intermediates_dir: Path) -> str | None:
    """返回此输出根目录为何不可写；若允许写入则返回 None。

    每个目标文件都会在打开源文件前解除链接；生产 registry.db 大小为 43-180 MB，且被 git 忽略，因此若运行指向案例研究目录树，
    就会销毁结果的 SSOT，且没有可供恢复的副本。

    有两条规则。根目录本身及其任意父目录都不能名为 ``case_studies``：在 worktree 中，``CODE_CS_DIR`` 指向 worktree 自己的目录树，
    而规范 registry 位于 ~/ml4t/artifacts，因此仅比较路径是否相同会允许运行覆盖这些 registry。其次，沿路径解析所有 symlink 后，
    目标不能指向生产 registry——每个 agent 的 worktree 设置都会将各案例研究的 ``run_log`` 链接到规范目录，正是为了共享结果的 source of truth；
    因此，目标是 symlink 而非真实目录才是常态，并非罕见情况。在创建或删除任何内容之前都会检查这两条规则。
    """
    resolved = intermediates_dir.resolve()
    if any(part.name == "case_studies" for part in (resolved, *resolved.parents)):
        return (
            f"{resolved} is inside a case_studies tree, where each destination is a "
            "production registry.db that this script unlinks before reading"
        )
    for cs_id in CASE_STUDY_IDS:
        src_db = (CODE_CS_DIR / cs_id / "run_log" / "registry.db").resolve()
        dst_db = (resolved / cs_id / "run_log" / "registry.db").resolve()
        if dst_db == src_db:
            return f"{resolved} resolves onto the source registry at {src_db}"
        if any(part.name == "case_studies" for part in dst_db.parents):
            return (
                f"{resolved}/{cs_id}/run_log resolves into a case_studies tree "
                f"({dst_db}), whose registry this script unlinks before reading"
            )
    return None


def sample_registry(cs_id: str, intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR) -> dict:
    """从生产 registry 抽样到测试 intermediates，并返回统计信息。"""
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    if not src_db.exists():
        return {"status": "SKIP", "reason": "no source registry.db"}
    if reason := rejected_output_root(intermediates_dir):
        raise ValueError(
            f"Refusing to sample {cs_id}: {reason}. Point --output at the test-data "
            "repo's intermediates/ directory."
        )

    dst_dir = intermediates_dir / cs_id / "run_log"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_dir / "registry.db"

    # The rows that name an artifact this fixture ships, read before the rewrite that
    # would drop them. `run_log/predictions/` is deliberately not removed below - a
    # generation writes those artifacts and nothing else does - so rebuilding the
    # registry from production alone leaves each of them addressable by nothing: every
    # reader resolves a prediction by hash out of the registry.
    backed = capture_backed_prediction_rows(dst_db, intermediates_dir / cs_id)

    # 删除旧数据库并重新开始。产物目录也一并删除：这些目录以 backtest_hash 为键；否则重采样若改变了 hash，上一代目录就会和新目录并存。
    dst_db.unlink(missing_ok=True)
    shutil.rmtree(dst_dir / "backtest", ignore_errors=True)
    shutil.rmtree(dst_dir / "training", ignore_errors=True)

    src = sqlite3.connect(str(src_db))
    try:
        dst = sqlite3.connect(str(dst_db))
        try:
            stats = _populate_sample_db(src, dst, dst_db)
        finally:
            dst.close()
    finally:
        src.close()

    restored = restore_backed_prediction_rows(dst_db, backed)
    stats["fixture_rows_restored"] = sum(restored.values())

    sampled = stats.pop("sampled_hashes", set())
    artifacts = _copy_backtest_artifacts(src_db.parent, dst_dir, sampled)
    stats["backtest_artifact_dirs"] = artifacts["copied"]
    stats["backtest_artifacts_missing_dir"] = artifacts["missing_dir"]
    stats["backtest_artifacts_missing_returns"] = artifacts["missing_returns"]
    training = _copy_training_artifacts(src_db.parent, dst_dir, stats.pop("training_hashes", set()))
    stats["training_artifact_dirs"] = training["copied"]
    stats["training_artifacts_missing_dir"] = training["missing_dir"]
    return stats


def _populate_sample_db(src, dst, dst_db) -> dict:
    stats: dict = {}

    # 1. 从源数据库复制 schema（转储 CREATE 语句）。
    schema_sql = []
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall():
        schema_sql.append(row[0])
    for sql in schema_sql:
        dst.execute(sql)

    # 同时复制索引。
    for row in src.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
    ).fetchall():
        with contextlib.suppress(sqlite3.OperationalError):
            dst.execute(row[0])

    # 2. 完整复制模型侧表。
    #
    # `prediction_coverage` 应在此处复制，但此前漏掉了；由于当时只会在字段建立后检查 completeness，因此没有人发现。
    # 没有该行时，`PredictionResult.completeness` 会返回 "no prediction_coverage row"；`BacktestResult.completeness` 会继续检查它，
    # 因此 fixture 中的每个回测都会被视为不完整。于是，先按 completeness 筛选、再统计 coverage 的调用方会发现所有 label 都没有可排名的行，
    # 并报告 sweep 尚未完成。仅 `sp500_equity_option_analytics` 在生产环境中就有 1405 行。
    #
    # 若源数据库中没有某张表，则跳过而不抛出异常。每个 canonical registry 都包含这五张表，但单元测试构建的 stub registry 只包含当前案例需要的表；
    # 要求这些 stub registry 也必须有 `prediction_coverage`，曾导致其中七个测试失败。`test_prediction_coverage_rows_match_prediction_sets` 会在 SHIPPED fixture
    # 上断言每个 prediction 都有一行 coverage；若真实 registry 缺少该表，应在此处捕获。
    for table in [
        "training_runs",
        "prediction_sets",
        "prediction_metrics",
        "prediction_coverage",
        "fold_metrics",
    ]:
        if not src.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone():
            stats[table] = 0
            continue
        rows = src.execute(f"SELECT * FROM {table}").fetchall()
        n = _copy_rows(src, dst, table, rows)
        stats[table] = n

    # 3. 抽样回测：按 |Sharpe| 为每个（family、stage）保留排名靠前的 N 个，并保留所有 holdout 回测。
    # 首先获取抽样后的 backtest hash。
    sampled_bt_hashes = set()

    # 3a. 每个 label × family × stage 保留排名靠前的 N 个（validation 回测）。
    top_n_sql = """
        WITH ranked AS (
            SELECT
                b.backtest_hash,
                b.stage,
                t.family,
                t.label,
                bm.sharpe,
                ROW_NUMBER() OVER (
                    PARTITION BY b.stage, t.family, t.label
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

    # 3b. 保留所有 holdout 回测。
    holdout_sql = """
        SELECT b.backtest_hash
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        WHERE p.split = 'holdout'
    """
    for row in src.execute(holdout_sql).fetchall():
        sampled_bt_hashes.add(row[0])

    # 3c. 为每个 label 的 cohort leader 播种完整 backtest grid（所有 stage）——strategy-analysis 笔记本会通过
    # cohort_metrics(cohort_type='stagelabel', stage='signal') 解析该冻结载体；`_baseline_leaders` 类笔记本也使用相同查询。
    # 每个（family、stage）保留 Top-N 并不能保证该 prediction 一定被抽中：它可能并非每个 stage 中所属 family 的 |Sharpe| 分组第一名。
    # 若笔记本固定要求该 leader 自身 allocation/cost/risk grid 的精确行数，那么即使生产数据满足要求，它也会在不完整的抽样数据上失败；
    # 此时 fixture 测试的是自身的抽样结果，而不是笔记本。
    leader_sql = """
        SELECT DISTINCT b.prediction_hash
        FROM cohort_metrics c
        JOIN backtest_runs b ON b.backtest_hash = c.leader_hash
        WHERE c.cohort_type = 'stagelabel' AND c.stage = 'signal'
    """
    # 创建早于 cohort_metrics 表的 registry 没有可读取的表，这是此步骤唯一允许的情况。若直接捕获 OperationalError，
    # 还会一并吞掉 schema 漂移、数据库锁定或 leader_sql 拼写错误，并错误地报告已成功生成一个没有任何 cohort leader 的抽样结果。
    src_has_cohort_metrics = (
        src.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cohort_metrics'"
        ).fetchone()
        is not None
    )
    leader_prediction_hashes: set = set()
    if src_has_cohort_metrics:
        leader_prediction_hashes = {row[0] for row in src.execute(leader_sql).fetchall()}
    if leader_prediction_hashes:
        ph_list = list(leader_prediction_hashes)
        full_grid_sql = """
            SELECT backtest_hash FROM backtest_runs
            WHERE prediction_hash IN ({placeholders})
        """
        for i in range(0, len(ph_list), 500):
            batch = ph_list[i : i + 500]
            sql = full_grid_sql.format(placeholders=",".join(["?"] * len(batch)))
            for row in src.execute(sql, batch).fetchall():
                sampled_bt_hashes.add(row[0])

    # 3d. 补齐迄今每个抽样 prediction 的下游数据。
    #
    # 按（family、stage）取 Top-N 会跨 prediction 进行切片，因此某个 prediction 可能保留 signal 和 allocation 行，却只保留少量 cost_sensitivity 和 risk_overlay 行。
    # strategy-analysis 笔记本会为其选中的 prediction 规划完整声明的 grid（全部 14 个固定风险控制项和完整成本 grid），并断言精确行数；
    # 因此不完整集合会违反生产 registry 满足的契约，导致 fixture 测试自身的抽样结果。无论哪个 prediction 被抽中，都必须包含完整的下游数据。
    # 除 cost_sensitivity 和 risk_overlay 外，也要包含 'allocation'：如果 portfolio-management 笔记本固定要求某个 prediction 的 allocation grid 行数，
    # 它也需要与前两个 stage 相同的完整性保证。
    downstream_sql = """
        SELECT backtest_hash FROM backtest_runs
        WHERE stage IN ('allocation', 'cost_sensitivity', 'risk_overlay')
          AND prediction_hash IN (
              SELECT DISTINCT prediction_hash FROM backtest_runs
              WHERE backtest_hash IN ({placeholders})
          )
    """
    seed_hashes = list(sampled_bt_hashes)
    for i in range(0, len(seed_hashes), 500):
        batch = seed_hashes[i : i + 500]
        sql = downstream_sql.format(placeholders=",".join(["?"] * len(batch)))
        for row in src.execute(sql, batch).fetchall():
            sampled_bt_hashes.add(row[0])

    stats["backtest_runs_sampled"] = len(sampled_bt_hashes)
    stats["sampled_hashes"] = sampled_bt_hashes
    # 包含 fixture 携带的所有 training run，而不只是抽样回测所对应的那些：第 2 步会完整复制 `training_runs`；
    # 按 IC 选择排名第一项的读取方，可能会访问从未进入任何回测的 training run。
    stats["training_hashes"] = {
        row[0] for row in src.execute("SELECT DISTINCT training_hash FROM training_runs")
    }

    # 3d. 复制抽样回测数据（runs、metrics、fold_metrics）。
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

        # 3e. 复制 leader_hash 已被抽中的 cohort_metrics 行。strategy-analysis/portfolio/cost/risk 笔记本会通过
        # cohort_metrics(cohort_type='stagelabel'|'label', ...) JOIN backtest_runs ON leader_hash 来解析冻结载体；
        # 如果此表为空，该 JOIN 就不会返回任何结果，所有此类笔记本都会抛出 "no frozen carrier"，无论 backtest_runs 抽样得多完整。
        # 只保留 leader_hash 属于抽样集合的行即可，且这样做是正确的：若 leader 未被抽中，下游相同的 JOIN 也会失败，因此应像外键约束一样丢弃该行。
        count = 0
        if _has_table(src, "cohort_metrics"):
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    f"SELECT * FROM cohort_metrics WHERE leader_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                count += _copy_rows(src, dst, "cohort_metrics", rows)
        stats["cohort_metrics"] = count

        # 3f. 仅当 pair 两端都被抽中时，才复制对应的 backtest_paired_metrics。
        # challenger-versus-benchmark 行只有在两个 backtest 都位于 fixture 中时才可读取：challenger_hash 带有指向 backtest_runs 的外键，
        # 而每个读取方也都会用相同方式解析 benchmark_hash。此前只复制了该表的 schema，没有复制任何行，因此 strategy-analysis 笔记本比较 candidate
        # 与 benchmark 时找不到结果，也无法区分 "not computed" 和 "not sampled"。
        count = 0
        if _has_table(src, "backtest_paired_metrics"):
            # benchmark_hash 没有外键，因此需在此筛选 pair，而不能依赖 SQLite：若某行指向未被抽样的 benchmark，它读起来就像是在比较一个不存在的 backtest。
            benchmark_index = [
                column[0]
                for column in src.execute(
                    "SELECT * FROM backtest_paired_metrics LIMIT 0"
                ).description
            ].index("benchmark_hash")
            for i in range(0, len(hash_list), batch_size):
                batch = hash_list[i : i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                rows = src.execute(
                    "SELECT * FROM backtest_paired_metrics "
                    f"WHERE challenger_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                rows = [row for row in rows if row[benchmark_index] in sampled_bt_hashes]
                count += _copy_rows(src, dst, "backtest_paired_metrics", rows)
        stats["backtest_paired_metrics"] = count

    # 4. 完整复制 causal_runs。其行以 causal_hash 为键，不依赖任何抽样 backtest 或 prediction，因此没有需要用于筛选的条件。
    # 此表以前只有 schema、没有数据，而 15_causal_estimation 会读取它。每次 causal 笔记本运行对应一行，因此完整复制的数据量也很小。
    count = 0
    if _has_table(src, "causal_runs"):
        rows = src.execute("SELECT * FROM causal_runs").fetchall()
        count = _copy_rows(src, dst, "causal_runs", rows)
    stats["causal_runs"] = count

    dst.commit()

    stats["file_size_kb"] = dst_db.stat().st_size // 1024
    stats["status"] = "OK"
    return stats


# 下游笔记本按 hash 读取的逐 backtest 产物文件。paired 和 cohort 不确定性基于 daily_returns 计算；spec.json 记录该次运行自身的 provenance。
# 更大的文件不放入 fixture。
_BACKTEST_ARTIFACTS = ("daily_returns.parquet", "spec.json")


def _copy_backtest_artifacts(src_run_log: Path, dst_run_log: Path, hashes: set) -> dict:
    """将每个抽样 backtest 的产物目录复制到对应抽样行旁边。

    缺少 ``run_log/backtest/<hash>/`` 的 registry 行比缺少该行更糟：查询仍会选中它，但读取会在下游失败，离根因很远。
    仓库中此前没有任何流程负责放置这些目录，因此 fixture 的行和产物目录一直靠手动保持同步；每次只重新抽样 registry 时，两者就会再次偏离。

    返回已复制和缺失的数量。若某个 hash 的源目录或 ``daily_returns.parquet`` 不存在，会将其报告出来而不是静默跳过；
    若在此处忽略它，就会在上一层重新造成同样的“读取在远离根因处失败”问题。
    """
    src_bt = src_run_log / "backtest"
    if not src_bt.is_dir():
        return {"copied": 0, "missing_dir": len(hashes), "missing_returns": 0}
    dst_bt = dst_run_log / "backtest"
    copied = 0
    missing_dir = 0
    missing_returns = 0
    for backtest_hash in hashes:
        src_dir = src_bt / backtest_hash
        if not src_dir.is_dir():
            missing_dir += 1
            continue
        dst_dir = dst_bt / backtest_hash
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in _BACKTEST_ARTIFACTS:
            src_file = src_dir / name
            if src_file.is_file():
                shutil.copy2(src_file, dst_dir / name)
            elif name == "daily_returns.parquet":
                missing_returns += 1
        copied += 1
    return {"copied": copied, "missing_dir": missing_dir, "missing_returns": missing_returns}


#: training 目录中供笔记本读取的小文件。这里有意不包含 `models/`：
#: 其中存放拟合后的权重，仓库中的读取方都不会打开；把这些文件放入 fixture 仓库会增加数 GB 数据。
_TRAINING_ARTIFACTS = ("learning_curves.parquet", "fold_metrics.parquet", "spec.json")


def _copy_training_artifacts(src_run_log: Path, dst_run_log: Path, hashes: set) -> dict:
    """将每个保留的 training run 小型产物复制到对应行旁边。

    这与上一层的 backtest 目录问题相同；由于此前也没有任何流程放置这些文件，问题更久都未被发现：`training_runs` 会被完整复制，
    因此查询会访问一个从未写入 `run_log/training/<hash>/` 的 hash，读取错误也会在远离根因处出现。
    `12_gradient_boosting/12_case_study_insights` 曾抛出 `missing learning curve for
    036284a71530`；这是在 fixture 首次包含 `sp500_equity_option_analytics` 行时发生的——行存在，目录却不存在。

    缺少源目录的 hash 会计数而不抛出异常：`training_runs` 包含 preview 和已被替代版本的行，这些版本的产物从未保留；
    若拒绝为这些行构建 fixture，就会拒绝所有真实 registry。
    """
    src_tr = src_run_log / "training"
    if not src_tr.is_dir():
        return {"copied": 0, "missing_dir": len(hashes)}
    dst_tr = dst_run_log / "training"
    copied = 0
    missing_dir = 0
    for training_hash in hashes:
        src_dir = src_tr / training_hash
        if not src_dir.is_dir():
            missing_dir += 1
            continue
        dst_dir = dst_tr / training_hash
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in _TRAINING_ARTIFACTS:
            src_file = src_dir / name
            if src_file.is_file():
                shutil.copy2(src_file, dst_dir / name)
        copied += 1
    return {"copied": copied, "missing_dir": missing_dir}


def _copy_rows_onto_existing_schema(src, dst, table: str, where_col: str, value) -> int:
    """在已发生漂移的 schema 之间复制匹配的行。

    在生产 schema 增加某列之前写入的 fixture registry 仍然可用，因此这里只复制到目标端实际拥有的列，
    不会因目标端缺少某些列而失败。
    """
    dst_cols = [row[1] for row in dst.execute(f"PRAGMA table_info({table})")]
    src_cols = {row[1] for row in src.execute(f"PRAGMA table_info({table})")}
    shared = [c for c in dst_cols if c in src_cols]
    if not shared:
        return 0
    quoted = ",".join(f'"{c}"' for c in shared)
    rows = src.execute(f"SELECT {quoted} FROM {table} WHERE {where_col} = ?", (value,)).fetchall()
    if not rows:
        return 0
    ph = ",".join(["?"] * len(shared))
    before = dst.total_changes
    dst.executemany(f"INSERT OR IGNORE INTO {table} ({quoted}) VALUES ({ph})", rows)
    # 目标端已有的行会被忽略，而不会覆盖；因此应报告数据库实际插入的数量，而不是提供给数据库的行数。
    return dst.total_changes - before


def _pinned_prediction_universe(
    src_pred_dir: Path, hashes: list[str], universe_sources: list[Path]
) -> list[str]:
    """为每个固定产物和 fixture 自身数据选取同一个 universe。

    必须同时满足两项约束；缺少任一项都会生成一个能通过检查、却没有实际测量意义的 fixture。

    每个固定产物必须包含*相同*的 symbols，否则连接两条 prediction stream 的笔记本会比较不同的 universe。
    仅从排序后排在最前面的 fixture 产物读取 universe 并不能满足要求：非固定的 us_equities_panel 产物有 8 个 symbols，
    OLS 产物有 50 个，两者只有 2 个相同。

    这些 symbols 还必须出现在 fixture 自身的数据中。使用方笔记本会从 market-data parquet 重新推导流动性 universe 并取交集；
    因此，只根据生产预测选出的集合会通过第一项检查，却在第二项检查时大幅缩减：将生产环境的交集按字母排序后截取，得到 50 个 symbols，
    但其中只有 AAL 和 AAPL 属于包含 56 个 symbols 的 fixture universe。这会使每个日期只剩两个资产，并在构造上令所有横截面相关系数都为 +/-1。

    所有来源都必须存在。若跳过缺失来源，就会静默地退回到按字母排序截取的方式，而它正是产生那个错误 fixture 的原因。
    """
    import polars as pl

    common: set[str] | None = None
    for prediction_hash in hashes:
        src = src_pred_dir / prediction_hash / "predictions.parquet"
        if not src.exists():
            continue
        symbols = set(pl.read_parquet(src, columns=["symbol"])["symbol"].unique().to_list())
        common = symbols if common is None else (common & symbols)
    if not common:
        raise ValueError(
            f"Pinned prediction hashes {hashes} share no symbols in {src_pred_dir}; "
            "a fixture built from them would compare different universes."
        )
    for path in universe_sources:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing, and it declares part of the universe the consuming "
                f"notebooks join against. Continuing without it would pick symbols "
                f"alphabetically and leave the notebooks with almost none of them."
            )
        schema = pl.read_parquet_schema(path)
        column = next((c for c in SYMBOL_COLUMN_CANDIDATES if c in schema), None)
        if column is None:
            raise ValueError(
                f"{path} carries none of {SYMBOL_COLUMN_CANDIDATES}, so the universe it "
                f"declares cannot be read."
            )
        covered = set(pl.read_parquet(path, columns=[column])[column].unique().to_list())
        common &= covered
        if not common:
            raise ValueError(
                f"No pinned prediction symbol survives the intersection with {path}; "
                "the notebooks join against it and would be left with nothing."
            )
    return sorted(common)[:PINNED_PREDICTION_SYMBOLS]


def _resolve_pinned_hashes(cs_id: str, src_db: Path) -> dict[str, tuple[str, str, str, str]]:
    """将每个已声明配置映射到生产 registry 中对应的 prediction hash。

    使用最新记录，这也是使用方笔记本采用的规则。若已声明的配置没有 prediction set，则抛出异常：这表示笔记本固定了该案例研究从未生成的配置，
    或上方的声明已经过时；这两种情况都应导致 fixture 构建失败。
    """
    resolved: dict[str, tuple[str, str, str, str]] = {}
    connection = sqlite3.connect(str(src_db))
    try:
        for identity in PINNED_PREDICTION_CONFIGS.get(cs_id, []):
            family, label, config_name, split = identity
            row = connection.execute(
                "SELECT ps.prediction_hash FROM training_runs tr "
                "JOIN prediction_sets ps ON tr.training_hash = ps.training_hash "
                "WHERE tr.family = ? AND tr.label = ? AND tr.config_name = ? AND ps.split = ? "
                "ORDER BY tr.created_at DESC LIMIT 1",
                identity,
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"{cs_id}: no {split} prediction set for {family}/{config_name} on "
                    f"{label}. A notebook pins a configuration this case study does not hold."
                )
            resolved[str(row[0])] = identity
    finally:
        connection.close()
    return resolved


def ensure_pinned_predictions(cs_id: str, intermediates_dir: Path) -> dict:
    """为每个固定 hash 同时创建 registry 行和物化产物。

    此操作具备幂等性，也可安全地用于并非刚由 sampler 写出的 fixture。registry 行采用增量添加；固定产物每次都会重写，
    因为它们只有在共享同一个 universe 时作为一组才有意义；旧 universe 留下的产物会悄悄破坏这一点。
    """
    import polars as pl

    declared = PINNED_PREDICTION_CONFIGS.get(cs_id, [])
    if not declared:
        return {"pinned": 0}
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    dst_db = intermediates_dir / cs_id / "run_log" / "registry.db"
    if not src_db.exists() or not dst_db.exists():
        return {"pinned": 0, "reason": "no registry"}

    pinned = _resolve_pinned_hashes(cs_id, src_db)
    hashes = list(pinned)

    src_pred_dir = CODE_CS_DIR / cs_id / "run_log" / "predictions"
    dst_pred_dir = intermediates_dir / cs_id / "run_log" / "predictions"
    parent_resolved = dst_pred_dir.parent.resolve()
    if any(part.name == "case_studies" for part in (parent_resolved, *parent_resolved.parents)):
        raise ValueError(
            f"{cs_id}: {dst_pred_dir} sits under {parent_resolved}, inside a case_studies "
            f"tree. Refusing to create prediction directories in production."
        )
    dst_pred_dir.mkdir(parents=True, exist_ok=True)

    # 已声明的来源位于 test-data 根目录下，而 fixture 的 intermediates 只是其中一个子目录。只有输出路径是本仓库自己的 intermediates/ 时，
    # 向上一级推导根目录才成立；因此要明确报错，不能静默读取其他目录的同级路径。
    if intermediates_dir.name != "intermediates":
        raise ValueError(
            f"{intermediates_dir} is not named 'intermediates', so the test-data root the "
            f"universe sources are relative to cannot be derived from it. Point --output at "
            f"<test-data-root>/intermediates."
        )
    test_data_root = intermediates_dir.parent
    universe_sources = [test_data_root / rel for rel in PINNED_UNIVERSE_SOURCES.get(cs_id, [])]
    if not universe_sources:
        raise ValueError(
            f"{cs_id} pins prediction hashes but declares no PINNED_UNIVERSE_SOURCES. "
            "Without one the pinned symbols need not be ones the notebooks can join to."
        )
    universe = _pinned_prediction_universe(src_pred_dir, hashes, universe_sources)
    rows_added = 0
    artifacts_written = 0
    min_per_date = len(universe)
    prepared: list = []
    src = sqlite3.connect(str(src_db))
    dst = sqlite3.connect(str(dst_db))
    try:
        for prediction_hash, expected_identity in pinned.items():
            training_hash = src.execute(
                "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
                (prediction_hash,),
            ).fetchone()
            if training_hash is None:
                raise ValueError(
                    f"{cs_id}: the resolved prediction hash {prediction_hash} has no "
                    f"prediction_sets row. The registry contradicts itself."
                )
            for table, column, value in (
                ("training_runs", "training_hash", training_hash[0]),
                ("prediction_sets", "prediction_hash", prediction_hash),
                ("prediction_metrics", "prediction_hash", prediction_hash),
            ):
                rows_added += _copy_rows_onto_existing_schema(src, dst, table, column, value)

            # INSERT OR IGNORE 会保留目标端发生冲突的行，因此只检查 JOIN 是否有*任何返回结果*会让过期行蒙混过关。
            # 要依据已声明的 identity 同时检查两个 registry：检查目标端，因为笔记本读取的是它；也检查源端，因为若生产 registry 已发生漂移，
            # 就会将不符合笔记本要求的数据原样复制到 fixture 中。
            identity_sql = (
                "SELECT tr.family, tr.label, tr.config_name, ps.split "
                "FROM training_runs tr JOIN prediction_sets ps "
                "ON tr.training_hash = ps.training_hash WHERE ps.prediction_hash = ?"
            )
            for label, conn in (("production", src), ("fixture", dst)):
                got = conn.execute(identity_sql, (prediction_hash,)).fetchone()
                if got != expected_identity:
                    raise RuntimeError(
                        f"{cs_id}: the {label} registry resolves {prediction_hash} to {got}, "
                        f"not the declared {expected_identity}. The consuming notebook filters "
                        f"on exactly these columns, so it would reject this hash."
                    )

            src_parquet = src_pred_dir / prediction_hash / "predictions.parquet"
            if not src_parquet.exists():
                raise FileNotFoundError(
                    f"{cs_id}: pinned prediction set {prediction_hash} has a registry row "
                    f"but no artifact at {src_parquet}"
                )
            frame = pl.read_parquet(src_parquet).filter(pl.col("symbol").is_in(universe))
            if frame.is_empty():
                raise ValueError(
                    f"{cs_id}: {prediction_hash} carries no rows for the shared universe"
                )
            dst_parquet = dst_pred_dir / prediction_hash / "predictions.parquet"
            # preflight 阶段已解析并拒绝不安全路径，因此此处可以安全地调用 mkdir。
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            per_date = frame.group_by("timestamp").agg(pl.col("symbol").n_unique().alias("n"))
            min_per_date = min(min_per_date, int(per_date["n"].min()))
            prepared.append((dst_parquet, frame))

        # 只有所有 hash 都通过 registry identity 检查并生成数据帧后，才会替换任何文件。只有当这些产物作为一组共享同一 universe 时才有意义；
        # 如果循环执行到一半就抛出异常，部分文件会被重写，其他文件则保留在上一 vintage——数据库事务回滚无法撤销这种文件系统变更。
        staged: list[tuple[Path, Path]] = []
        try:
            for dst_parquet, frame in prepared:
                tmp = dst_parquet.with_suffix(".parquet.tmp")
                # 在写入前先登记路径，因此写入失败时留下的部分文件也会被清理。
                staged.append((tmp, dst_parquet))
                frame.write_parquet(tmp)
        except BaseException:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
            raise
        for tmp, dst_parquet in staged:
            tmp.replace(dst_parquet)
            artifacts_written += 1
        dst.commit()
    finally:
        dst.close()
        src.close()
    return {
        "pinned": len(hashes),
        "pinned_rows": rows_added,
        "pinned_artifacts": artifacts_written,
        "pinned_symbols": len(universe),
        "pinned_min_symbols_per_date": min_per_date,
    }


def preflight_pinned_predictions(cs_id: str, intermediates_dir: Path) -> None:
    """在写入任何内容之前，检查案例研究的所有固定 hash。

    若检查失败则直接抛出异常，而不是返回判断结果；这样即使调用方跳过预检，也会遇到相同失败，只是会延后到目标目录已被修改之后。
    """
    if not PINNED_PREDICTION_CONFIGS.get(cs_id):
        return
    if intermediates_dir.name != "intermediates":
        raise ValueError(
            f"{intermediates_dir} is not named 'intermediates', and {cs_id} pins prediction "
            f"hashes whose universe sources are declared relative to the test-data root. "
            f"Point --output at <test-data-root>/intermediates."
        )
    sources = PINNED_UNIVERSE_SOURCES.get(cs_id)
    if not sources:
        raise ValueError(
            f"{cs_id} pins prediction hashes but declares no PINNED_UNIVERSE_SOURCES. "
            "Without one the pinned symbols need not be ones the notebooks can join to."
        )
    src_db = CODE_CS_DIR / cs_id / "run_log" / "registry.db"
    if not src_db.exists():
        return
    pinned = _resolve_pinned_hashes(cs_id, src_db)
    src_pred_dir = CODE_CS_DIR / cs_id / "run_log" / "predictions"
    # 来源缺失、schema 无法读取或交集为空时会抛出异常。
    universe = _pinned_prediction_universe(
        src_pred_dir, list(pinned), [intermediates_dir.parent / rel for rel in sources]
    )
    identity_sql = (
        "SELECT tr.family, tr.label, tr.config_name, ps.split "
        "FROM training_runs tr JOIN prediction_sets ps "
        "ON tr.training_hash = ps.training_hash WHERE ps.prediction_hash = ?"
    )
    import polars as pl

    dst_pred_dir = intermediates_dir / cs_id / "run_log" / "predictions"
    src = sqlite3.connect(str(src_db))
    keys: list[set] = []
    try:
        for prediction_hash, expected_identity in pinned.items():
            got = src.execute(identity_sql, (prediction_hash,)).fetchone()
            if got != expected_identity:
                raise RuntimeError(
                    f"{cs_id}: the production registry resolves {prediction_hash} to {got}, "
                    f"not the declared {expected_identity}."
                )
            artifact = src_pred_dir / prediction_hash / "predictions.parquet"
            if not artifact.exists():
                raise FileNotFoundError(
                    f"{cs_id}: pinned prediction set {prediction_hash} has a registry row "
                    f"but no artifact at {artifact}"
                )
            # resolve() 可以处理尚不存在的路径，因此无需创建任何内容就能拒绝目标：否则，若 `predictions/` 链接到规范目录，
            # 就会先在那里创建 hash 目录，然后守卫条件才触发。
            resolved = (dst_pred_dir / prediction_hash).resolve()
            if any(part.name == "case_studies" for part in (resolved, *resolved.parents)):
                raise ValueError(
                    f"{cs_id}: {dst_pred_dir / prediction_hash} resolves to {resolved}, "
                    f"inside a case_studies tree. Refusing to write a production artifact."
                )
            # 有意将 outcome 列与 key 一并比较。若只比较 key，两条 stream 可能在相同的 (symbol, timestamp) 上携带不同的 `actual` 值——
            # 可能是不同 label，也可能是同一 label 的不同 vintage。这样，即使所有广度和 key 检查都通过，使用方笔记本仍会基于不同 outcome
            # 评估模型误差和实际收益。上方的 identity 断言会将每个 hash 固定到已声明的 label，因此目前不会发生分歧；但此处仍需检查，
            # 因为固定集合本身就是数据，之后添加的新 hash 未必共享该 label。
            schema = pl.read_parquet_schema(artifact)
            if PREDICTION_TARGET_COLUMN not in schema:
                raise ValueError(
                    f"{cs_id}: pinned artifact {prediction_hash} has no "
                    f"'{PREDICTION_TARGET_COLUMN}' column, so the outcome the notebooks "
                    f"score against cannot be checked for agreement with the other "
                    f"pinned streams."
                )
            frame = pl.read_parquet(
                artifact, columns=["symbol", "timestamp", PREDICTION_TARGET_COLUMN]
            ).filter(pl.col("symbol").is_in(universe))
            null_targets = frame[PREDICTION_TARGET_COLUMN].null_count()
            if null_targets:
                raise ValueError(
                    f"{cs_id}: pinned artifact {prediction_hash} has {null_targets} null "
                    f"'{PREDICTION_TARGET_COLUMN}' values inside the shared universe. A null "
                    f"outcome drops silently out of every comparison that reaches it."
                )
            keys.append(set(map(tuple, frame.unique().rows())))
    finally:
        src.close()

    # symbols 集合相同并不代表横截面相同：两条 stream 可能在同一天持有不同名称，却仍能通过所有广度检查；
    # 这样一来，漂移统计和 rollout 收益就会基于当天不同的资产进行评分。
    if any(k != keys[0] for k in keys[1:]):
        raise ValueError(
            f"{cs_id}: the pinned artifacts do not agree on their "
            f"(symbol, timestamp, {PREDICTION_TARGET_COLUMN}) rows, so the notebooks "
            f"comparing them would score different cross-sections, or the same "
            f"cross-section against different outcomes."
        )


def main() -> int:
    # 在下方根据 --source 重新绑定。所有读取源根目录的调用都将其作为模块级全局变量使用；若改为在九个调用点间传递，并无实际收益。
    global CODE_CS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INTERMEDIATES_DIR,
        help=(
            "Fixture intermediates root to write (the test-data repo's "
            "intermediates/ directory). Default: ~/ml4t/test-data/intermediates"
        ),
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=CODE_CS_DIR,
        help=(
            "Root holding each case study's run_log to sample FROM. Default: this repo's "
            "case_studies/, which in a --case-study worktree is a symlink to the canonical "
            "store. Pass ~/ml4t/artifacts/case_studies to read the canonical store directly. "
            "A plain worktree can hold a real run_log left behind by an earlier layout, and "
            "it shadows the canonical one silently: on 2026-09-01 ~/ml4t/public/case_studies/"
            "etfs/run_log was a 2026-07-24 snapshot with 759 backtests against the store's "
            "3313, so every fixture sampled from that checkout carried a six-week-old etfs."
        ),
    )
    parser.add_argument(
        "--case-study",
        action="append",
        choices=CASE_STUDY_IDS,
        dest="case_studies",
        help=(
            "Sample only this case study; repeatable. Default: all of them. A worktree "
            "symlinks the run_log of the case study it is working and no other, so the "
            "whole-repo default is not reachable from one, and a case study whose sweeps "
            "just re-ran is the unit that needs refreshing anyway."
        ),
    )
    args = parser.parse_args()
    CODE_CS_DIR = args.source.expanduser().resolve()
    intermediates_dir = args.output.expanduser().resolve()
    case_study_ids = args.case_studies or CASE_STUDY_IDS

    if reason := rejected_output_root(intermediates_dir):
        parser.error(
            f"--output is not usable: {reason}. Point it at the test-data repo's "
            "intermediates/ directory."
        )

    # sample_registry() 会解除链接并重建每个目标 registry；us_equities_panel 最后抽样，因此循环中若有任何异常，
    # 前面的 registry 会是当前版本，其 prediction artifact 却仍是上一 vintage。所有仅凭来源即可判断的内容都在此处预检：
    # 目录布局、声明、schema、universe 交集、生产数据的 identity 和产物。
    missing = [
        cs_id
        for cs_id in case_study_ids
        if not (CODE_CS_DIR / cs_id / "run_log" / "registry.db").exists()
    ]
    if missing:
        parser.error(
            f"No production registry.db for {', '.join(missing)} under {CODE_CS_DIR}. "
            f"Sampling the rest would refresh those fixtures and leave these at the previous "
            f"vintage, which is the mixed state the run is meant to avoid."
        )
    for cs_id in case_study_ids:
        try:
            preflight_pinned_predictions(cs_id, intermediates_dir)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))

    print(f"Sampling registries from {CODE_CS_DIR}")
    # 按案例研究逐项打印完全解析后的路径，因为此处防范的 shadowing 问题仅从根目录无法看出：符号链接形式的 run_log 和先前目录布局留下的真实目录
    # 在这里看起来相同，但最终会解析到不同的 registry。
    for cs_id in case_study_ids:
        src = (CODE_CS_DIR / cs_id / "run_log" / "registry.db").resolve()
        print(f"  {cs_id:32s} {src}")
    print(f"Writing to {intermediates_dir}")
    print(f"Top {TOP_N_PER_GROUP} backtests per (label × family × stage) + all holdout\n")

    total_size = 0
    not_refreshed: list[str] = []
    for cs_id in case_study_ids:
        print(f"--- {cs_id} ---")
        stats = sample_registry(cs_id, intermediates_dir)
        if stats["status"] != "OK":
            print(f"  {stats['status']}: {stats.get('reason', '')}")
            not_refreshed.append(cs_id)
            continue
        stats.update(ensure_pinned_predictions(cs_id, intermediates_dir))
        if stats.get("pinned"):
            # 每个日期的数量决定排名组合是否退化；这里取整个产物所有日期中的全局最小值，包括笔记本不会评估的早期稀疏年份。
            # 应依据使用方笔记本实际采用的时间窗口解读该值。
            print(
                f"  {'pinned predictions':30s} {stats['pinned']:>6} "
                f"({stats['pinned_artifacts']} artifact(s) written, "
                f"{stats['pinned_symbols']} symbols, "
                f"min {stats['pinned_min_symbols_per_date']} per date)"
            )
        for table in [
            "training_runs",
            "prediction_sets",
            "prediction_metrics",
            "fold_metrics",
            "backtest_runs",
            "backtest_metrics",
            "backtest_fold_metrics",
            "cohort_metrics",
            "backtest_paired_metrics",
            "causal_runs",
        ]:
            print(f"  {table:30s} {stats.get(table, 0):>6}")
        print(f"  {'backtest artifact dirs':30s} {stats.get('backtest_artifact_dirs', 0):>6}")
        print(f"  {'fixture rows restored':30s} {stats.get('fixture_rows_restored', 0):>6}")
        print(f"  {'file size (KB)':30s} {stats['file_size_kb']:>6}")
        missing_dir = stats.get("backtest_artifacts_missing_dir", 0)
        missing_returns = stats.get("backtest_artifacts_missing_returns", 0)
        if missing_dir or missing_returns:
            print(
                f"  WARNING: {missing_dir} sampled hashes have no source artifact dir, "
                f"{missing_returns} have no daily_returns.parquet - a notebook that "
                f"selects one of them fails on the read, not on the sample"
            )
        total_size += stats["file_size_kb"]

    print(f"\nTotal registry size: {total_size} KB ({total_size / 1024:.1f} MB)")

    if not_refreshed:
        # 被跳过的案例研究会保留目标端原有的 registry，因此此处若以 0 退出，就会把未发生的刷新报告为成功；
        # 随后 replay-only 笔记本仍会读取上一 vintage。
        print(
            f"\nERROR: {len(not_refreshed)} of {len(case_study_ids)} registries were not "
            f"refreshed: {', '.join(not_refreshed)}. Their production registry.db is missing "
            f"under {CODE_CS_DIR}; the fixture keeps whatever it held before this run."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

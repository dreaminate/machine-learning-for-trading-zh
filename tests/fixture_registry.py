"""确保 fixture 的 ``run_log`` 描述其实际包含的内容。

CI fixture 的 registry 曾从生产环境整份复制，旁边的产物却经过抽样，因此 registry 会固定指向 fixture 从未包含的文件。
本模块提供操作，使 fixture registry 与自身目录重新一致；调用方为 :mod:`tests.generate_intermediates`（在注册前执行 prune）和
``tests/reconcile_fixture_registry.py``（协调已提交的 fixture）。

``generate_intermediates.py`` 会在未安装 pytest 的环境中独立运行，因此本模块不能从 ``conftest`` 或 pytest 导入任何内容。
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from collections.abc import Iterable
from pathlib import Path

#: 案例研究中包含训练运行固定的 parquet 文件的目录，固定依据是整个文件的 sha256。
#: ``utils.modeling`` 会根据这些目录构造 ``input_data_spec.artifacts``：``financial`` 和 ``model_based`` 来自 ``features/``，
#: ``label`` 和 ``eval_label`` 来自 ``labels/``。
PINNED_ARTIFACT_DIRS = ("features", "labels")

#: 与训练运行关联的所有表，按必须删除的顺序排列，以免某条语句删除其他表仍需查找的行。每项为
#: ``(table, column, key)``；其中 *key* 指明该列应与哪组哈希匹配：``training``、``prediction`` 或 ``backtest``。
_CASCADE: tuple[tuple[str, str, str], ...] = (
    ("backtest_paired_metrics", "challenger_hash", "backtest"),
    ("backtest_paired_metrics", "benchmark_hash", "backtest"),
    ("cohort_metrics", "leader_hash", "backtest"),
    ("backtest_fold_metrics", "backtest_hash", "backtest"),
    ("backtest_metrics", "backtest_hash", "backtest"),
    ("backtest_runs", "backtest_hash", "backtest"),
    ("fold_metrics", "prediction_hash", "prediction"),
    ("prediction_metrics", "prediction_hash", "prediction"),
    ("prediction_coverage", "prediction_hash", "prediction"),
    ("official_population_members", "member_hash", "prediction"),
    ("candidate_set_members", "member_hash", "prediction"),
    ("holdout_staging", "holdout_prediction_hash", "prediction"),
    ("holdout_evaluations", "holdout_prediction_hash", "prediction"),
    ("prediction_sets", "prediction_hash", "prediction"),
    ("candidate_fold_completions", "training_hash", "training"),
    ("holdout_staging", "holdout_training_hash", "training"),
    ("holdout_evaluations", "holdout_training_hash", "training"),
    ("training_runs", "training_hash", "training"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shipped_artifact_shas(case_dir: Path) -> dict[str, str]:
    """返回此案例研究 fixture 包含的所有 sha256，以及每个摘要对应的文件。

    有意使用摘要而不是产物名称作为键。训练运行会将 ``label`` 固定到 ``labels/<its own label>.parquet``，将 ``financial`` 固定到
    ``features/financial.parquet``；若按名称解析固定文件，就必须在此重复维护该映射，并会在其变更后立即过时。本模块提出的问题更窄，
    且不依赖名称：fixture 是否包含本次运行拟合时使用的字节内容。
    """
    shas: dict[str, str] = {}
    for subdir in PINNED_ARTIFACT_DIRS:
        for parquet in sorted((case_dir / subdir).glob("*.parquet")):
            shas[sha256_file(parquet)] = f"{subdir}/{parquet.name}"
    return shas


def pinned_input_shas(spec_json: str | dict | None) -> dict[str, str]:
    """The ``{artifact name: sha256}`` a training run's spec pins, hex and unprefixed.

    Delegates to ``case_studies.utils.registry.registration._input_artifact_shas`` rather
    than restating it. It used to restate it, and the two then had to be widened together
    when the guard learned the ``deep_learning`` and ``latent_factors`` shapes;
    a mirror that has to be edited in step with its subject is
    a mirror that will eventually not be. What this module must not do is import from
    ``conftest`` or pytest - ``generate_intermediates.py`` runs it standalone - and
    ``registration`` is neither, so the import is inside the function only to keep module
    import cheap for a caller that never prunes.

    The prefix stripping the ``files`` shape needs now happens there, so this is exactly
    what the vintage guard compares against, by construction rather than by agreement.
    """
    from case_studies.utils.registry.registration import _input_artifact_shas

    return _input_artifact_shas(spec_json)


def stale_training_runs(db: sqlite3.Connection, case_dir: Path) -> dict[str, dict[str, str]]:
    """列出基于本 fixture 未包含的输入产物进行拟合的训练运行。

    对缺失的固定文件返回 ``{training_hash: {artifact name: pinned sha}}``，使调用方可以指出每一行需要哪个文件，而不只是报告删除了多少行。
    """
    shipped = set(shipped_artifact_shas(case_dir))
    stale: dict[str, dict[str, str]] = {}
    for training_hash, spec_json in db.execute(
        "SELECT training_hash, spec_json FROM training_runs"
    ):
        absent = {
            name: sha for name, sha in pinned_input_shas(spec_json).items() if sha not in shipped
        }
        if absent:
            stale[str(training_hash)] = absent
    return stale


def _existing_tables(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _in_batches(values: Iterable[str], size: int = 500):
    batch: list[str] = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def delete_training_runs(db: sqlite3.Connection, training_hashes: set[str]) -> dict[str, int]:
    """删除这些训练运行及其所有关联记录。

    除非连接显式启用外键检查，SQLite 不会强制执行模式中声明的外键；因此，仅删除 ``training_runs`` 会让预测集、指标和回测继续引用已删除的行，
    下游会将其识别为 registry 损坏，而不是已精简。级联删除关系在 :data:`_CASCADE` 中明确列出，并按从叶节点向上的顺序应用。
    """
    if not training_hashes:
        return {}
    tables = _existing_tables(db)
    prediction_hashes: set[str] = set()
    backtest_hashes: set[str] = set()
    for batch in _in_batches(training_hashes):
        marks = ",".join("?" * len(batch))
        prediction_hashes.update(
            str(row[0])
            for row in db.execute(
                f"SELECT prediction_hash FROM prediction_sets WHERE training_hash IN ({marks})",
                batch,
            )
        )
    if "backtest_runs" in tables:
        for batch in _in_batches(prediction_hashes):
            marks = ",".join("?" * len(batch))
            backtest_hashes.update(
                str(row[0])
                for row in db.execute(
                    f"SELECT backtest_hash FROM backtest_runs WHERE prediction_hash IN ({marks})",
                    batch,
                )
            )
    keys = {
        "training": training_hashes,
        "prediction": prediction_hashes,
        "backtest": backtest_hashes,
    }
    deleted: dict[str, int] = {}
    for table, column, key in _CASCADE:
        if table not in tables:
            continue
        hashes = keys[key]
        if not hashes:
            continue
        for batch in _in_batches(hashes):
            marks = ",".join("?" * len(batch))
            cursor = db.execute(f"DELETE FROM {table} WHERE {column} IN ({marks})", batch)
            deleted[table] = deleted.get(table, 0) + cursor.rowcount
    db.commit()
    return {table: count for table, count in deleted.items() if count}


def prune_stale_training_runs(case_dir: Path) -> dict:
    """Drop this fixture's training runs that were fitted on artifacts it no longer has.

    Called by the fixture generator immediately before its first registering stage. By
    then stages 01-05 have rewritten ``features/`` and ``labels/``, so a row pinning an
    older vintage is describing a population the fixture no longer holds - and the
    vintage guard in ``register_training_run`` refuses to let the run about to start
    join it. Declaring an artifact supersession is the wrong
    override: it would record that the fixture's reduced file deliberately replaces the
    production one inside one continuing population, and the two were never in the same
    population.

    Returns a summary with the rows dropped per table and one example of what was
    pinned, or ``{}`` when the case study has no registry yet.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    db = sqlite3.connect(str(db_path))
    try:
        stale = stale_training_runs(db, case_dir)
        deleted = delete_training_runs(db, set(stale)) if stale else {}
    finally:
        db.close()
    removed = remove_unaddressed_run_dirs(case_dir)
    if not stale:
        return {"training_runs_pruned": 0, "run_dirs_removed": removed}
    example_hash = sorted(stale)[0]
    return {
        "training_runs_pruned": len(stale),
        "deleted": deleted,
        "run_dirs_removed": removed,
        "example": {"training_hash": example_hash, "absent_pins": stale[example_hash]},
    }


#: Each ``run_log`` subdirectory whose entries are named by a registry hash, with the
#: table and column that address them.
_RUN_DIRS: tuple[tuple[str, str, str], ...] = (
    ("training", "training_runs", "training_hash"),
    ("predictions", "prediction_sets", "prediction_hash"),
    ("backtest", "backtest_runs", "backtest_hash"),
)


def unaddressed_run_dirs(case_dir: Path) -> dict[str, list[str]]:
    """The ``run_log`` artifact directories no registry row names, per subdirectory.

    A pruned row leaves its directory behind, and ``register_training_run`` refuses to
    register a spec whose hash already has a ``spec.json`` on disk with other contents,
    so the next generation stops at its first registering stage on an artifact nothing
    can reach. Returns ``{}`` when the case study has no registry.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        unaddressed: dict[str, list[str]] = {}
        for subdir, table, column in _RUN_DIRS:
            root = case_dir / "run_log" / subdir
            if not root.is_dir():
                continue
            named = (
                {str(row[0]) for row in db.execute(f"SELECT {column} FROM {table}")}
                if table in tables
                else set()
            )
            orphans = sorted(e.name for e in root.iterdir() if e.is_dir() and e.name not in named)
            if orphans:
                unaddressed[subdir] = orphans
        return unaddressed
    finally:
        db.close()


def remove_unaddressed_run_dirs(case_dir: Path) -> dict[str, int]:
    """Delete the directories :func:`unaddressed_run_dirs` finds; the count per subdir."""
    removed: dict[str, int] = {}
    for subdir, names in unaddressed_run_dirs(case_dir).items():
        for name in names:
            shutil.rmtree(case_dir / "run_log" / subdir / name)
        removed[subdir] = len(names)
    return removed


#: The tables a prediction set carries with it. Ordered parent first so a re-insert
#: never writes a child before the row its foreign key names.
_PREDICTION_TABLES: tuple[tuple[str, str], ...] = (
    ("training_runs", "training_hash"),
    ("prediction_sets", "prediction_hash"),
    ("prediction_metrics", "prediction_hash"),
    ("prediction_coverage", "prediction_hash"),
    ("fold_metrics", "prediction_hash"),
)


def _table_columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]


def capture_backed_prediction_rows(db_path: Path, case_dir: Path) -> dict:
    """The registry rows describing prediction artifacts this fixture actually ships.

    A re-sample rewrites the registry from production and leaves ``run_log/predictions/``
    alone, so every artifact a generation wrote loses the row that named it: 6 directories
    on etfs, 10 on fx_pairs, 39 on sp500_equity_option_analytics, all addressable by
    nothing afterwards. Captured before the rewrite and put
    back after, these rows keep the fixture's own artifacts reachable.

    Returns ``{table: (columns, rows)}``, empty when there is no registry yet.
    """
    if not db_path.is_file():
        return {}
    shipped = (
        {entry.name for entry in (case_dir / "run_log" / "predictions").iterdir() if entry.is_dir()}
        if (case_dir / "run_log" / "predictions").is_dir()
        else set()
    )
    if not shipped:
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        if "prediction_sets" not in tables:
            return {}
        prediction_hashes: set[str] = set()
        training_hashes: set[str] = set()
        for batch in _in_batches(sorted(shipped)):
            marks = ",".join("?" * len(batch))
            for prediction_hash, training_hash in db.execute(
                "SELECT prediction_hash, training_hash FROM prediction_sets "
                f"WHERE prediction_hash IN ({marks})",
                batch,
            ):
                prediction_hashes.add(str(prediction_hash))
                training_hashes.add(str(training_hash))
        if not prediction_hashes:
            return {}
        keys = {"training_hash": training_hashes, "prediction_hash": prediction_hashes}
        captured: dict = {}
        for table, column in _PREDICTION_TABLES:
            if table not in tables:
                continue
            columns = _table_columns(db, table)
            rows: list[tuple] = []
            for batch in _in_batches(sorted(keys[column])):
                marks = ",".join("?" * len(batch))
                rows.extend(db.execute(f"SELECT * FROM {table} WHERE {column} IN ({marks})", batch))
            if rows:
                captured[table] = (columns, rows, column, sorted(keys[column]))
        return captured
    finally:
        db.close()


def restore_backed_prediction_rows(db_path: Path, captured: dict) -> dict[str, int]:
    """恢复捕获的行，并替换重建后的 registry 中对应内容。

    必须替换，不能忽略：如果生产数据也包含相同哈希，其指标描述的是生产产物，而 fixture 中实际包含的是抽样文件。
    registry 中命名 fixture 产物的行必须与该文件对应。
    """
    if not captured or not db_path.is_file():
        return {}
    db = sqlite3.connect(str(db_path))
    restored: dict[str, int] = {}
    try:
        tables = _existing_tables(db)
        for table, _ in _PREDICTION_TABLES:
            if table not in captured or table not in tables:
                continue
            columns, rows, key_column, keys = captured[table]
            present = set(_table_columns(db, table))
            shared = [name for name in columns if name in present]
            if not shared:
                continue
            for batch in _in_batches(keys):
                marks = ",".join("?" * len(batch))
                db.execute(f"DELETE FROM {table} WHERE {key_column} IN ({marks})", batch)
            index = {name: position for position, name in enumerate(columns)}
            quoted = ",".join(f'"{name}"' for name in shared)
            marks = ",".join("?" * len(shared))
            db.executemany(
                f"INSERT INTO {table} ({quoted}) VALUES ({marks})",
                [tuple(row[index[name]] for name in shared) for row in rows],
            )
            restored[table] = len(rows)
        db.commit()
    finally:
        db.close()
    return restored


#: 两种 fixture 数据约定中用于保存实际结果的列。
TARGET_COLUMNS = ("actual", "y_true")
ENTITY_COLUMNS = ("symbol", "product")


def panel_signature(frame, entity: str) -> tuple:
    """定义两个预测产物何时属于同一个截面。

    比较行数、实体和时间戳；不比较分数，因为分数本就不同，也不比较目标值，因为调用方随后会检查目标值是否一致。
    标识符会转换为字符串，因为这里只比较相等性，而且包含 null 的列会导致 ``sorted()`` 抛出异常。
    """
    return (
        frame.height,
        tuple(sorted(map(str, frame[entity].unique().to_list()))),
        tuple(map(str, frame["timestamp"].unique().sort().to_list())),
    )


def choose_reference_panel(by_signature: dict, hash_of=lambda entry: entry[0]) -> tuple:
    """为 ``(split, label)`` 组选择播种所依据的面板：先选产物最多者，再选规模最大的。

    若并列，则选择哈希值最低者，确保每次重新生成的选择一致。``tests/fixtures/seed_results.py`` 会将合成集合播种到此面板，
    使它们能与复制的产物连接，而不只是彼此连接。因此，选择规则只有一份实现，两个调用方都读取它。

    *by_signature* 将 :func:`panel_signature` 映射到对应条目；*hash_of* 从条目中读取预测哈希，因为两个调用方分别以 tuple 和 mapping
    保存条目。返回获选的 ``(signature, entries)`` 对。
    """
    return min(
        by_signature.items(),
        key=lambda item: (-len(item[1]), -item[0][0], hash_of(item[1][0])),
    )


def prediction_panels(case_dir: Path) -> dict:
    """Per ``(split, label)``, the distinct cross-sections this fixture ships for it.

    ``us_equities_panel`` ``(validation, fwd_ret_1d)`` ships two: four ``gbm`` artifacts
    over 8 symbols storing the target as ``Float32``, and three ``linear`` ones over 56
    storing it as ``Float64``. They share 5,212 of 16,744 keys and disagree on the
    realized target by 2.6e-08 there, which is 260x the 1e-10 that
    ``14_latent_factors/09_case_study_insights::paired_daily_ic`` rejects a pair at.
    Which one a notebook lands on is decided by registry
    metrics, so this returns the panels and what separates them rather than a verdict.

    Returns ``{(split, label): {"panels": [...], "cross_panel_target_gap": float|None}}``
    where each panel carries its hashes, entity count, target dtype and a frame.
    """
    import polars as pl

    db_path = case_dir / "run_log" / "registry.db"
    predictions = case_dir / "run_log" / "predictions"
    if not db_path.is_file() or not predictions.is_dir():
        return {}
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT ps.prediction_hash, ps.split, tr.label, tr.family FROM prediction_sets ps "
            "JOIN training_runs tr ON tr.training_hash = ps.training_hash"
        ).fetchall()
    finally:
        db.close()

    groups: dict = {}
    for prediction_hash, split, label, family in rows:
        parquet = predictions / str(prediction_hash) / "predictions.parquet"
        if parquet.is_file():
            groups.setdefault((split, label), []).append((str(prediction_hash), family, parquet))

    result: dict = {}
    for key, members in sorted(groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        by_signature: dict = {}
        for prediction_hash, family, parquet in sorted(members):
            frame = pl.read_parquet(parquet)
            entity = next((name for name in ENTITY_COLUMNS if name in frame.columns), None)
            target = next((name for name in TARGET_COLUMNS if name in frame.columns), None)
            if entity is None or target is None or "timestamp" not in frame.columns:
                continue
            keyed = frame.select([entity, "timestamp", target]).rename(
                {entity: "entity", target: "target"}
            )
            by_signature.setdefault(panel_signature(frame, entity), []).append(
                {
                    "prediction_hash": prediction_hash,
                    "family": family,
                    "entities": frame[entity].n_unique(),
                    "target_dtype": str(frame.schema[target]),
                    "frame": keyed,
                }
            )
        if not by_signature:
            continue
        reference_signature, _ = choose_reference_panel(
            by_signature, hash_of=lambda entry: entry["prediction_hash"]
        )
        panels = []
        for signature, entries in by_signature.items():
            panels.append(
                {
                    "hashes": [entry["prediction_hash"] for entry in entries],
                    "families": sorted({entry["family"] for entry in entries}),
                    "entities": entries[0]["entities"],
                    "target_dtypes": sorted({entry["target_dtype"] for entry in entries}),
                    "is_reference": signature == reference_signature,
                    "entries": entries,
                }
            )
        result[key] = {"panels": panels, "cross_panel_target_gap": _cross_panel_gap(panels)}
    return result


def _cross_panel_gap(panels: list) -> float | None:
    """返回两个面板在共有键上的最大目标值差异。"""
    import itertools

    import polars as pl

    worst: float | None = None
    for left, right in itertools.combinations(panels, 2):
        a = left["entries"][0]["frame"].with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone(None)
        )
        b = right["entries"][0]["frame"].with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone(None)
        )
        joined = a.join(b, on=["entity", "timestamp"], how="inner")
        if joined.is_empty():
            continue
        gap = float(
            (joined["target"].cast(pl.Float64) - joined["target_right"].cast(pl.Float64))
            .abs()
            .max()
        )
        worst = gap if worst is None else max(worst, gap)
    return worst


def within_panel_target_gap(panel: dict) -> float:
    """返回同一截面内各产物之间的最大目标值差异。

    只有零才可接受：这些产物包含相同的键，因此只要差异非零，就表示某两项产物基于不同结果评分，尽管覆盖范围和键检查都已通过。
    """
    import polars as pl

    entries = panel["entries"]
    worst = 0.0
    for other in entries[1:]:
        joined = entries[0]["frame"].join(other["frame"], on=["entity", "timestamp"], how="inner")
        if joined.is_empty():
            continue
        worst = max(
            worst,
            float(
                (joined["target"].cast(pl.Float64) - joined["target_right"].cast(pl.Float64))
                .abs()
                .max()
            ),
        )
    return worst


def unbacktested_populations(case_dir: Path) -> list[dict]:
    """Populations in this fixture whose members carry no signal backtest.

    A population scopes what `14_backtest` ranks: with one in force the notebook reads
    `explorer.best(stage="signal", prediction_hashes=members)`, and with none it reads
    unscoped. So a fixture that publishes a population and no backtests for its members
    gives that read nothing, and before public #849 the first thing to touch the empty
    frame was a division. That is how it arrived: a stage-08 regeneration created two
    populations over 30 fresh prediction sets while every backtest in the fixture
    referenced predictions from two weeks earlier, and the next CI run divided by zero.

    Generation cannot avoid it - the model stages declare a population and the backtest
    stages are numbers 14 and up, which `--through-stage 8` never reaches - so what a
    generation owes is to say it left the fixture in that state rather than to let the
    next CI run discover it.
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return []
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _existing_tables(db)
        if not {"official_populations", "official_population_members"} <= tables:
            return []
        rows = db.execute(
            "SELECT p.population_hash, p.name, COUNT(m.member_hash) FROM official_populations p "
            "LEFT JOIN official_population_members m ON m.population_hash = p.population_hash "
            "GROUP BY p.population_hash, p.name"
        ).fetchall()
        unbacked = []
        for population_hash, name, members in rows:
            if not members:
                continue
            backtested = 0
            if "backtest_runs" in tables:
                backtested = db.execute(
                    "SELECT COUNT(DISTINCT m.member_hash) FROM official_population_members m "
                    "JOIN backtest_runs b ON b.prediction_hash = m.member_hash "
                    "WHERE m.population_hash = ? AND b.stage = 'signal'",
                    (population_hash,),
                ).fetchone()[0]
            if not backtested:
                unbacked.append(
                    {"name": name, "population_hash": population_hash, "members": members}
                )
        return unbacked
    finally:
        db.close()

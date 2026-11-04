"""确保 fixture 的 ``run_log`` 描述其实际包含的内容。

CI fixture 的 registry 曾从生产环境整份复制，旁边的产物却经过抽样，因此 registry 会固定指向 fixture 从未包含的文件。
本模块提供操作，使 fixture registry 与自身目录重新一致；调用方为 :mod:`tests.generate_intermediates`（在注册前执行 prune）和
``tests/reconcile_fixture_registry.py``（协调已提交的 fixture）。

``generate_intermediates.py`` 会在未安装 pytest 的环境中独立运行，因此本模块不能从 ``conftest`` 或 pytest 导入任何内容。
"""

from __future__ import annotations

import hashlib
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
    """返回训练运行 spec 固定的 ``{artifact name: sha256}``，使用无前缀的十六进制摘要。

    此处委托 ``case_studies.utils.registry.registration._input_artifact_shas`` 处理，而不重复实现。过去曾重复实现，后来 guard 支持
    ``deep_learning`` 和 ``latent_factors`` 两种形状时，两处也必须一起扩展（ml4t/agent-workspace#1137）；需要随着主体同步修改的镜像，
    迟早会发生偏离。本模块不能从 ``conftest`` 或 pytest 导入——``generate_intermediates.py`` 会独立运行——而 ``registration`` 两者都不依赖，
    因此只在函数内部导入，以免从不执行 prune 的调用方承担模块导入开销。

    ``files`` 形状所需的前缀剥离现在也在那里完成，因此此处返回值自然就是 vintage guard 的比较对象，而不是仅靠两处约定一致。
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
    """删除基于本 fixture 已不再包含的产物进行拟合的训练运行。

    fixture 生成器会在首个注册阶段开始前调用此函数。此时阶段 01-05 已重写 ``features/`` 和 ``labels/``，因此，固定到旧版本的行描述的是
    fixture 已不再包含的样本总体；``register_training_run`` 中的 vintage guard 会拒绝将即将启动的运行加入该总体（ml4t/agent-workspace#1082）。
    不应通过声明 artifact supersession 来绕过：这会表示 fixture 的精简文件在同一延续中的总体里有意替代生产文件，但两者从未属于同一总体。

    返回每张表删除的行数摘要和一个固定文件示例；若案例研究尚无 registry，则返回 ``{}``。
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return {}
    db = sqlite3.connect(str(db_path))
    try:
        stale = stale_training_runs(db, case_dir)
        if not stale:
            return {"training_runs_pruned": 0}
        deleted = delete_training_runs(db, set(stale))
    finally:
        db.close()
    example_hash = sorted(stale)[0]
    return {
        "training_runs_pruned": len(stale),
        "deleted": deleted,
        "example": {"training_hash": example_hash, "absent_pins": stale[example_hash]},
    }


#: 预测集关联的表。先列父表，确保重新插入时不会先写入子表，再写入其外键所引用的行。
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
    """返回描述本 fixture 实际包含的预测产物的 registry 行。

    重新抽样会根据生产数据重写 registry，却保留 ``run_log/predictions/`` 不变；因此，每次生成写入的产物都会失去对应的 registry 行：
    etfs 中有 6 个目录、fx_pairs 中有 10 个目录、sp500_equity_option_analytics 中有 39 个目录，此后都无法再通过名称访问
    （ml4t/agent-workspace#1081）。在重写前捕获这些行、重写后再放回，就能使 fixture 自身产物仍可访问。

    返回 ``{table: (columns, rows)}``；若尚无 registry，则返回空结果。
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
    """按 ``(split, label)`` 返回本 fixture 为该组提供的不同截面。

    ``us_equities_panel`` 的 ``(validation, fwd_ret_1d)`` 组包含两个截面：4 个 ``gbm`` 产物覆盖 8 个 symbol，目标值存为 ``Float32``；
    3 个 ``linear`` 产物覆盖 56 个 symbol，目标值存为 ``Float64``。二者共有 16,744 个键中的 5,212 个，在这些键上的实际目标值差异为
    2.6e-08，是 ``14_latent_factors/09_case_study_insights::paired_daily_ic`` 拒绝一对结果所用 1e-10 阈值的 260 倍
    （ml4t/agent-workspace#288）。笔记本选择哪个截面由 registry 指标决定，因此此函数返回各截面及其差异，而不是直接给出结论。

    返回 ``{(split, label): {"panels": [...], "cross_panel_target_gap": float|None}}``；每个 panel 包含哈希、实体数量、目标数据类型和数据框。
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
    """返回此 fixture 中成员没有信号回测的样本总体。

    样本总体决定 `14_backtest` 的排名范围：存在总体时，笔记本读取
    `explorer.best(stage="signal", prediction_hashes=members)`；没有总体时，则不作范围限定。因此，若 fixture 发布了总体，
    却没有其成员对应的回测，这次读取就不会得到结果；在公开 #849 修复前，空数据框第一次被用于计算时会发生除零错误。
    问题由此产生：阶段 08 重新生成时，为 30 组新预测创建了两个总体，但 fixture 中所有回测仍引用两周前的预测，
    下一次 CI 运行便发生除零错误（ml4t/agent-workspace#1086）。

    生成流程无法避免这种状态——模型阶段声明样本总体，而回测阶段从 14 开始，`--through-stage 8` 不会运行这些阶段。
    因此，生成流程应说明 fixture 处于这种状态，而不是让下一次 CI 运行时才发现。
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

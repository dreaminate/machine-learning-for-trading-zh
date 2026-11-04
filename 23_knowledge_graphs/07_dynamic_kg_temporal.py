# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="temporal-knowledge-graphs-with-leakage-controls"></a>
#
# # 带泄漏控制的时序知识图谱
#
# **第 23 章：金融 AI 知识图谱** | 第 23.6 节
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本 Notebook 会查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行本 Notebook：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/07_dynamic_kg_temporal.py
# > ```
#
#
# 本 Notebook 使用由 `08_8k_event_extraction.py` 加载的真实 8-K 事件图，演示如何利用明确的
# 事件时间、公开披露时间和抽取时间，进行防泄漏的时序知识图谱分析。
#
# **学习目标**：
# - 根据包含三种时间戳的知识图谱构建符合截止条件的时序快照。
# - 计算连续快照之间的关系变化，作为动态特征。
# - 验证截止日期之后的事件已从可见图中排除。
# - 理解事件时间、披露时间和抽取时间之间的区别。
#
# **书中对应内容**：第 23 章第 23.6 节（时序完整性与防泄漏评估）
#
# **前置条件**：先运行 `08_8k_event_extraction.py`，将带时间戳的事件写入 Neo4j。

# %%
"""带泄漏控制的时序知识图谱：防泄漏的时序知识图谱分析。"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import display

from utils.paths import get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
WINDOW_DAYS = 90
CUTOFF_LAG_DAYS = 60

# %%
OUTPUT_DIR = get_output_dir(23, "dynamic_kg_temporal")
print(f"Output directory: {OUTPUT_DIR}")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# %% [markdown]
# <a id="1-load-the-real-temporal-event-graph"></a>
#
# ## 1. 加载真实时序事件图
#
# 直接从 Neo4j 查询事件知识图谱。每条关系都携带三个日期：从申报文本中抽取的事件日期、信息
# 公开的申报日期，以及流水线生成该知识图谱边的抽取日期。


# %% [markdown]
# `GraphSnapshot` 并非某一个 Notebook 独占的标签。`05_institutional_holdings_kg` 会为 13F
# 图写入一个快照节点，但该节点没有 `extraction_time`。Neo4j 排序时会将 null 放在所有值之上，
# 因此只要两个 Notebook 都在同一数据库运行，`ORDER BY extraction_time DESC LIMIT 1` 就会
# 选中 13F 快照；随后 `WHERE r.run_id = snapshot.run_id` 会针对一个不存在的属性进行比较，
# 查询最终返回空结果。这不会报错，只会得到空结果；而且按照本章建议的运行顺序也会如此。
#
# `08_8k_event_extraction` 会给其快照添加 `snapshot_kind: '8k_events'`，因此匹配条件会指定
# 数据生产者，而不是取排序最靠前的任意节点。

# %%
SNAPSHOT_KIND = "8k_events"

TEMPORAL_EVENT_QUERY = """
MATCH (snapshot:GraphSnapshot {snapshot_kind: $snapshot_kind})
WITH snapshot ORDER BY snapshot.extraction_time DESC LIMIT 1
MATCH (company:Company)-[r]->(target)
WHERE r.run_id = snapshot.run_id
  AND type(r) IN ['APPOINTED', 'ACQUIRED', 'ANNOUNCED', 'VALUED_AT']
  AND r.event_id IS NOT NULL
  AND r.event_time IS NOT NULL
  AND r.public_time IS NOT NULL
  AND r.extraction_time IS NOT NULL
RETURN r.event_id AS event_id,
       company.name AS subject,
       type(r) AS relation,
       coalesce(target.name, target.description, target.value_text) AS object,
       r.event_time AS event_time,
       r.public_time AS public_time,
       date(r.extraction_time) AS extraction_time,
       snapshot.run_id AS source_run_id,
       snapshot.source_sha256 AS source_sha256,
       snapshot.model AS extractor_model,
       snapshot.model_revision AS extractor_model_revision
ORDER BY public_time, subject, relation, object
"""


# %% [markdown]
# 在 Polars 应用严格的日期模式之前，将 Neo4j 时态值转换为 ISO 字符串。


# %%
def to_iso_date(value) -> str | None:
    """将 Neo4j 时态值转换为 ISO 格式。"""
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


# %% [markdown]
# 查询最新的完整抽取器快照，并在返回的每条边上保留不可变的源数据和模型标识。


# %%
def load_temporal_events() -> pl.DataFrame:
    """从 Neo4j 加载真实时序知识图谱边。"""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError(
            "Neo4j support requires the `neo4j` Python driver. Install project dependencies first."
        ) from exc

    try:
        with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                available = session.run(
                    "MATCH (s:GraphSnapshot) RETURN coalesce(s.snapshot_kind, 'unlabelled') "
                    "AS kind, count(s) AS count ORDER BY kind"
                ).data()
                rows = [
                    record.data()
                    for record in session.run(TEMPORAL_EVENT_QUERY, snapshot_kind=SNAPSHOT_KIND)
                ]
    except Exception as exc:
        raise RuntimeError(
            f"Neo4j is required at {NEO4J_URI}. Run 08_8k_event_extraction.py first."
        ) from exc

    if not rows:
        raise RuntimeError(
            f"No {SNAPSHOT_KIND} snapshot with timestamped edges found in Neo4j. "
            f"Snapshots present: {available}. Run 08_8k_event_extraction.py first."
        )

    normalized_rows = [
        {
            **row,
            "event_time": to_iso_date(row["event_time"]),
            "public_time": to_iso_date(row["public_time"]),
            "extraction_time": to_iso_date(row["extraction_time"]),
        }
        for row in rows
    ]

    return pl.DataFrame(normalized_rows).with_columns(
        [
            pl.col("event_time").cast(pl.Date),
            pl.col("public_time").cast(pl.Date),
            pl.col("extraction_time").cast(pl.Date),
        ]
    )


# %%
events = load_temporal_events()
# 使用 display() 显示数据；如果 DataFrame 不是单元格中的最后一个表达式，单独放置它不会显示，
# 因为下方还有两条 print 输出。
display(events.head(10))
print(f"Temporal events loaded: {len(events)}")
print(f"Public date range: {events['public_time'].min()} to {events['public_time'].max()}")


# %% [markdown]
# <a id="2-lag-diagnostics"></a>
#
# ## 2. 时滞诊断
#
# 事件图可以直接展示披露时滞和抽取时滞。
#
# 披露时滞带有正负号。若 8-K 宣布某项任命下个月才生效，事件日期晚于申报日期，因此时滞为负，
# `post_disclosure_effective_date` 会统计这些记录。先前版本在求均值前将负值截为零，但图中的
# 直方图使用未截断的列，于是同一个名称对应了两个不同的均值。现在不再截断：负时滞是申报文件
# 反映出的事实。


# %%
events = events.with_columns(
    [
        (pl.col("public_time") - pl.col("event_time")).dt.total_days().alias("disclosure_lag_days"),
        (pl.col("extraction_time") - pl.col("public_time"))
        .dt.total_days()
        .alias("extraction_lag_days"),
        (pl.col("subject") + "|" + pl.col("relation") + "|" + pl.col("object")).alias("triple"),
    ]
).with_columns((pl.col("disclosure_lag_days") < 0).alias("post_disclosure_effective_date"))

lag_summary = events.select(
    [
        pl.len().alias("events"),
        pl.col("subject").n_unique().alias("companies"),
        pl.col("relation").n_unique().alias("relation_types"),
        pl.col("post_disclosure_effective_date").sum().alias("future_effective_dates"),
        pl.col("disclosure_lag_days").mean().alias("avg_disclosure_lag_days"),
        pl.col("disclosure_lag_days").min().alias("min_disclosure_lag_days"),
        pl.col("disclosure_lag_days").max().alias("max_disclosure_lag_days"),
        pl.col("extraction_lag_days").mean().alias("avg_extraction_lag_days"),
    ]
)
print("Lag summary:")
print(lag_summary)

# 边的标识是 `event_id`，也是 08 执行合并所依据的字段，因此两份申报文件报告相同三元组时，
# 仍对应两条边。两个计数之间的差值说明这里出现这种情况的频率。
if events["event_id"].n_unique() != events.height:
    raise RuntimeError("two edges share an event_id, so the graph key is not unique")
print(
    f"Edges: {events.height} events over {events['triple'].n_unique()} distinct "
    f"subject-relation-object triples"
)

# %% [markdown]
# <a id="temporal-event-distribution"></a>
#
# ### 时序事件分布
#
# 可视化事件发生时间与信息公开时间。

# %%
RELATION_COLORS = {
    "ANNOUNCED": COLORS["blue"],
    "APPOINTED": COLORS["amber"],
    "ACQUIRED": COLORS["copper"],
    "VALUED_AT": COLORS["slate"],
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# 面板 (a)：按关系类型展示事件时间线
relations = sorted(events["relation"].unique().to_list())
for rtype in relations:
    subset = events.filter(pl.col("relation") == rtype)
    axes[0].scatter(
        subset["public_time"].to_list(),
        [rtype] * subset.height,
        alpha=0.7,
        s=50,
        color=RELATION_COLORS.get(rtype, COLORS["silver_muted"]),
    )
axes[0].set_xlabel("Public disclosure date")
axes[0].set_title("Disclosures over time, by relation", loc="left")
axes[0].tick_params(axis="x", rotation=30)

# 面板 (b)：使用分组柱形图，而非直方图。数据集中在一个取值上，固定宽度的直方图区间会被单个
# 离群值拉宽，从而掩盖这种集中分布。
LAG_BUCKETS = [
    ("Effective after\nthe filing", lambda lag: lag < 0),
    ("Same day", lambda lag: lag == 0),
    ("1 to 7 days", lambda lag: 1 <= lag <= 7),
    ("8 to 30 days", lambda lag: 8 <= lag <= 30),
    ("Over 30 days", lambda lag: lag > 30),
]
lags = events["disclosure_lag_days"].drop_nulls().to_list()
bucket_counts = [sum(1 for lag in lags if test(lag)) for _, test in LAG_BUCKETS]
if sum(bucket_counts) != len(lags):
    raise RuntimeError("the lag buckets do not partition the observed lags")
bars = axes[1].bar([label for label, _ in LAG_BUCKETS], bucket_counts, color=COLORS["amber"])
for bar, count in zip(bars, bucket_counts, strict=True):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        str(count),
        ha="center",
        fontweight="bold",
    )
axes[1].set_ylabel("Events")
axes[1].tick_params(axis="x", labelsize=8)
axes[1].set_title("Event date to disclosure date", loc="left")

add_message_title(
    axes[0],
    "When the events happened, and when they were disclosed",
    subtitle=(
        f"one extraction run over {events.height} edges from "
        f"{events['subject'].n_unique()} companies"
    ),
)
show_with_alt(
    fig,
    f"Two panels. The left scatter places {events.height} disclosures on a date axis, "
    f"one row per relation type, across {len(relations)} rows. The right bar chart "
    f"buckets the signed lag from event date to disclosure date: "
    + ", ".join(
        f"{count} {label.replace(chr(10), ' ').lower()}"
        for (label, _), count in zip(LAG_BUCKETS, bucket_counts, strict=True)
    )
    + ".",
)

# %% [markdown]
# 面板 (a) 按关系类型将每项披露放在日期轴上；面板 (b) 展示事件日期到披露日期的有符号时滞，
# 也就是上方汇总统计求均值的同一列。零值左侧的数据表示事件生效日期晚于宣布它的申报日期，
# 因此时滞没有被截断。第 5 节接着衡量可见图在固定窗口中的增长情况，但不假设本次运行代表所有
# 8-K 事件的总体。

# %% [markdown]
# <a id="3-cutoff-date-filtering"></a>
#
# ## 3. 按截止日期筛选
#
# 使用公开披露时间而不是事件时间，构建时点切片。


# %%
def visible_at_cutoff(df: pl.DataFrame, cutoff_date: date) -> pl.DataFrame:
    """仅返回截止日期之前已公开的边。"""
    return df.filter(pl.col("public_time") <= cutoff_date)


latest_public = events["public_time"].max()
cutoff = latest_public - timedelta(days=CUTOFF_LAG_DAYS)
visible = visible_at_cutoff(events, cutoff)
hidden = events.filter(pl.col("public_time") > cutoff)

print(f"Cutoff date: {cutoff}")
print(f"Visible at cutoff: {len(visible)}")
print(f"Hidden after cutoff: {len(hidden)}")


# %% [markdown]
# <a id="4-temporal-snapshots"></a>
#
# ## 4. 时序快照
#
# 将公开事件流划分为固定窗口，使每个快照遵守相同的防泄漏约束。


# %%
def build_snapshots(df: pl.DataFrame, window_days: int) -> pl.DataFrame:
    """将时序知识图谱活动汇总到固定宽度的窗口中。"""
    start = df["public_time"].min()
    end = df["public_time"].max()
    if start is None or end is None:
        return pl.DataFrame()

    rows = []
    window_start = start
    window = 0
    while window_start <= end:
        window_end = window_start + timedelta(days=window_days)
        window_df = df.filter(
            (pl.col("public_time") >= window_start) & (pl.col("public_time") < window_end)
        )
        rows.append(
            {
                "window": window,
                "start": window_start,
                "end": window_end,
                "n_edges": len(window_df),
                "n_subjects": window_df["subject"].n_unique() if len(window_df) else 0,
                "n_objects": window_df["object"].n_unique() if len(window_df) else 0,
                "n_relations": window_df["relation"].n_unique() if len(window_df) else 0,
            }
        )
        window += 1
        window_start = window_end

    return pl.DataFrame(rows)


# %%
snapshots = build_snapshots(visible, WINDOW_DAYS)
print("Snapshot summary:")
print(snapshots)


# %% [markdown]
# <a id="5-graph-growth-across-windows"></a>
#
# ## 5. 图在各窗口间的增长
#
# 比较图在每个窗口结束时包含的内容与上一个窗口结束时的内容。
#
# 这些窗口对事件进行了分区：每个事件只有一个披露日期，因此恰好落入一个窗口。比较各窗口的
# 内容会使每条边都成为新增边、每条此前的边都成为移除边；两者的并集就是两者之和，因此对任何
# 输入的每个窗口而言，该比率都是 1。早期版本将这个数报告为 `relationship_churn`，但它反映
# 的是分区方式，而非图本身。早期版本还按三元组而不是事件作为键，而三元组并非互斥分区，因此
# 生成的常数甚至不符合其自身构造所隐含的常数值。
#
# 有变化的比较应针对累计状态：读者在每个窗口结束时能够看到什么。移除数仍为零，因为已公开的
# 信息不会撤回；代码会对此进行断言，而不是将其报告得仿佛可能出现其他结果。


# %%
def graph_growth(df: pl.DataFrame, window_days: int) -> pl.DataFrame:
    """返回每个窗口结束时的累计边数和该窗口新增边数。"""
    snapshots = build_snapshots(df, window_days)
    if snapshots.is_empty():
        return pl.DataFrame()

    rows = []
    previous_edges: set[str] = set()
    for row in snapshots.iter_rows(named=True):
        visible_so_far = df.filter(pl.col("public_time") < row["end"])
        current_edges = set(visible_so_far["event_id"].to_list())
        added = current_edges - previous_edges
        dropped = previous_edges - current_edges
        if dropped:
            raise RuntimeError(
                f"{len(dropped)} edges left the cumulative graph at window {row['window']}; "
                "a public disclosure is not retracted, so this cannot happen"
            )
        rows.append(
            {
                "window": row["window"],
                "start": row["start"],
                "window_edges": row["n_edges"],
                "cumulative_edges": len(current_edges),
                "cumulative_triples": visible_so_far["triple"].n_unique(),
                "added_edges": len(added),
                "growth_rate": len(added) / len(previous_edges) if previous_edges else None,
            }
        )
        previous_edges = current_edges

    return pl.DataFrame(rows)


# %%
growth = graph_growth(visible, WINDOW_DAYS)
print("Graph growth:")
print(growth)


# %% [markdown]
# <a id="6-leakage-tests"></a>
#
# ## 6. 泄漏测试
#
# 看似显而易见的测试其实不是测试。`visible` 是由 `public_time <= cutoff` 得到的数据框，
# 因此再询问其中是否存在 `public_time > cutoff` 的记录，只是重新应用构造它时谓词的反面。对
# 所有输入它都会返回零，即使截止条件本身有误也是如此；打印 "Leakage test passed: True" 只能
# 说明 Polars 正确执行了筛选。
#
# 三时间戳模型旨在揭示披露筛选无法发现的泄漏。每条边都带有 `extraction_time`，即流水线
# 生成它的日期。图中的所有边都来自同一次抽取运行，而这次运行是在所有事件发生之后才进行的。
# 因此，无论披露日期如何，站在截止日期的读者都不可能看到其中任何一条边。第二项检查会衡量
# 这一点；对于单次运行生成的图，它按设计就会失败，这正是预期结果：快照清单和抽取器版本本身
# 无法修复这一问题。


# %%
def disclosure_filter_postcondition(df: pl.DataFrame, cutoff_date: date) -> int:
    """切片中在截止日期后披露的行数。按构造方式，对所有输入都为零。"""
    return df.filter(pl.col("public_time") > cutoff_date).height


def edges_extracted_after(df: pl.DataFrame, cutoff_date: date) -> pl.DataFrame:
    """截止日期之后才由流水线生成、但仍出现在可见图中的边。"""
    return df.filter(pl.col("extraction_time") > cutoff_date)


postcondition_violations = disclosure_filter_postcondition(visible, cutoff)
if postcondition_violations:
    raise RuntimeError(
        f"{postcondition_violations} rows survived their own filter, which is impossible"
    )

late_extraction = edges_extracted_after(visible, cutoff)
late_share = late_extraction.height / visible.height if visible.height else 0.0
print(f"Disclosed after the cutoff and still visible: {postcondition_violations}")
print(
    f"Extracted after the cutoff and still visible: {late_extraction.height} of "
    f"{visible.height} ({late_share:.0%})"
)
if late_extraction.height:
    print(f"  earliest extraction: {late_extraction['extraction_time'].min()}, cutoff: {cutoff}")

# %% [markdown]
# **发现**：所有可见边的抽取时间都晚于截止日期，因为该图来自一次抽取运行，而运行时间比它可能
# 被查询的任何截止日期都晚。若回测按截止日期读取此快照，使用的就是当时尚不存在的图；按披露时间
# 筛选也不会改变这一点。要修复它，需要改变两项流水线属性，而非查询属性：重复运行抽取器，并按
# 各次运行自身的抽取时间保留边；或者在 `extraction_time <= cutoff` 之前不使用某条边。对于只运行
# 一次的图，后一做法会使可交易数据为空，并会明确指出这一点。


# %% [markdown]
# <a id="7-persist-outputs"></a>
#
# ## 7. 保存输出
#
# 除 Parquet 数据文件外，还会写入 `snapshot_manifest.json`，记录截止日期、窗口、上游抽取器
# 标识以及每个 Parquet 文件的 SHA-256。清单是第 23.6 节协议要点“记录快照哈希和抽取器版本”
# 的审计依据：读者可据此复现完全相同的可见图状态，并验证下游特征确实由该快照计算得出。


# %%
def write_snapshot_manifest(
    out_dir: Path,
    cutoff_date: date,
    window_days: int,
    cutoff_lag_days: int,
    source_graph: dict[str, str],
    parquet_frames: dict[str, pl.DataFrame],
) -> Path:
    """写入 snapshot_manifest.json，记录每个 Parquet 文件的行数和 SHA-256。"""
    artifacts = {}
    for filename, df in parquet_frames.items():
        path = out_dir / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifacts[filename] = {"rows": df.height, "sha256": digest}
    manifest = {
        "manifest_version": "1.0",
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cutoff_date": cutoff_date.isoformat(),
        "window_days": window_days,
        "cutoff_lag_days": cutoff_lag_days,
        "source_graph": source_graph,
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "snapshot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


# %%
events.write_parquet(OUTPUT_DIR / "temporal_events.parquet")
visible.write_parquet(OUTPUT_DIR / "visible_at_cutoff.parquet")
snapshots.write_parquet(OUTPUT_DIR / "temporal_snapshots.parquet")
growth.write_parquet(OUTPUT_DIR / "graph_growth.parquet")

source_run_ids = events["source_run_id"].unique().to_list()
if len(source_run_ids) != 1:
    raise RuntimeError(f"Expected one extractor run, found {source_run_ids}")

manifest_path = write_snapshot_manifest(
    out_dir=OUTPUT_DIR,
    cutoff_date=cutoff,
    window_days=WINDOW_DAYS,
    cutoff_lag_days=CUTOFF_LAG_DAYS,
    source_graph={
        "neo4j_uri": NEO4J_URI,
        "upstream_extractor": "08_8k_event_extraction.py",
        "upstream_run_id": source_run_ids[0],
        "source_sha256": events["source_sha256"].unique().item(),
        "extractor_model": events["extractor_model"].unique().item(),
        "extractor_model_revision": events["extractor_model_revision"].unique().item(),
    },
    parquet_frames={
        "temporal_events.parquet": events,
        "visible_at_cutoff.parquet": visible,
        "temporal_snapshots.parquet": snapshots,
        "graph_growth.parquet": growth,
    },
)

print(f"Saved: {OUTPUT_DIR / 'temporal_events.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'visible_at_cutoff.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'temporal_snapshots.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'graph_growth.parquet'}")
print(f"Saved: {manifest_path}")


# %% [markdown]
# <a id="8-verification"></a>
#
# ## 8. 验证


# %%
print("\n" + "=" * 70)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 70)
print(f"Temporal events: {len(events)}")
print(f"Visible at cutoff: {len(visible)}")
print(f"Hidden after cutoff: {len(hidden)}")
print(f"Cutoff date: {cutoff}")
print(f"Future effective dates: {lag_summary['future_effective_dates'][0]}")
print(f"Average disclosure lag (days): {lag_summary['avg_disclosure_lag_days'][0]:.1f}")
print(f"Average extraction lag (days): {lag_summary['avg_extraction_lag_days'][0]:.1f}")
print(f"Disclosed after the cutoff and still visible: {postcondition_violations}")
print(f"Extracted after the cutoff and still visible: {late_extraction.height} of {visible.height}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **三个时间戳分别回答三个不同问题。** 事件日期说明事件何时发生，披露日期说明读者何时能够
#    得知该信息，抽取日期说明流水线何时生成这条边。按第一个时间戳设置截止日期会产生向前看；
#    按第二个时间戳设置截止日期是时点检索；第三个时间戳则说明图本身当时是否已经存在。
# 2. **重复应用自身筛选条件的测试不会失败。** 若询问由 `public_time <= cutoff` 得到的数据框
#    是否包含 `public_time > cutoff` 的行，对任何输入都会返回零，包括截止条件错误的输入。这是
#    后置条件；将它称为泄漏测试，曾让一个在截止日期时尚不存在的图被报告为无泄漏。
# 3. **该图实际存在的泄漏来自抽取时间。** 所有可见边均由比其可能查询的截止日期更晚的运行
#    生成，因此读取此快照的回测使用了当时并不存在的图。修复需要调整流水线，而不是查询。
# 4. **互不重叠的窗口会令变化率恒定。** 每项披露恰好落在一个窗口，因此逐窗口比较时，新增边
#    与移除边之和等于二者并集；对任意输入的每个窗口，该比率都是 1。改为比较累计状态，才能
#    衡量具有变化的量。
#
# 5. **快照清单记录的是身份，而非充分性。** 截止日期、窗口、上游运行和各数据文件的哈希使该
#    状态可复现，但并不意味着它可用于交易；上方的抽取时间检查正是区分这两者的依据。
#
# **下一步**：参阅 `09_knowledge_graph_features.py`，了解如何将图结构转换为机器学习可用的
# 特征；完整的时序完整性框架见第 23.6 章。

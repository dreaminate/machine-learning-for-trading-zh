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
# <a id="experiment-tracking-with-mlflow-and-the-case-study-registry"></a>
#
# # 使用 MLflow 和案例研究注册表跟踪实验
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中位置**：第 26 章第 26.1、26.2、26.4 和 26.6 节
# **前置条件**：基本模型评估、验证流程，以及第 25 章的部署验证。
#
# **学习目标**：
# - 将运行日志视为实验跟踪器来阅读：每行记录什么、如何标识一次运行，以及如何追溯生成结果的文件。
# - 根据流水线写入的表格重建可搜索的模型运行目录，并查看哪些尝试已经做过、哪些尚未做过。
# - 将相同目录记录到 MLflow，并检查查询是否返回相同结果，从而区分跟踪器提供的功能与实验规范带来的价值。
#
# **实验跟踪器**需要在事后回答三个问题：运行了什么、结果是什么、能否复现。本书中的案例研究已经通过 SQLite 运行数据库和内容寻址产物包目录回答了这些问题。本 Notebook 会先读取该注册表，因为先观察手工组装出的答案，才能看清 MLflow 自动化了哪些部分。
#
# **内容寻址**是指一次运行的标识符是生成它的配置说明的哈希，因此相同配置总会得到相同标识符。这使运行日志具有幂等性：重新运行流水线时，要么命中已有行，要么产生不同哈希；不会出现两行描述同一次运行的第三种情况。

# %%
"""使用 MLflow 和案例研究注册表跟踪实验：构建一个目录并以两种方式读取。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `PRIMARY_LABEL` 和 `SECONDARY_LABEL` 指定目录读取运行记录所用的两个收益周期。一个案例研究可能声明多个收益周期；读取其中两个已足以展示目录是按标签分组，而非将不同周期的数据合并。
#
# `MAX_MLFLOW_RUNS` 限制写入 MLflow 的目录行数。生产环境会记录所有运行，但这会使本 Notebook 变慢；因此下方会有意构造样本，而非直接取排名最前的记录。
#
# `PARITY_TOLERANCE` 是两个系统的指标允许相差的范围。两者读取相同的已存数值，因此超出浮点噪声的差异就意味着其中一个系统报告了不同的运行结果。
#
# `BACKTEST_PANEL_ROWS` 和 `HASH_PREFIX_CHARS` 分别控制图中展示的回测表行数，以及柱形标签中显示的哈希前缀长度。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
SECONDARY_LABEL = "fwd_ret_5d"
MAX_MLFLOW_RUNS = 50
PARITY_TOLERANCE = 1e-8
BACKTEST_PANEL_ROWS = 6
HASH_PREFIX_CHARS = 4

# %%
import json
import sqlite3
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display

from utils.paths import get_case_study_dir, get_output_dir
from utils.style import COLORS, FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="mlflow")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_PATH = CASE_DIR / "run_log" / "registry.db"
TRAINING_DIR = CASE_DIR / "run_log" / "training"
PREDICTIONS_DIR = CASE_DIR / "run_log" / "predictions"

print("Experiment Tracking with MLflow and the Case-Study Registry")
print("=" * 60)


# %% [markdown]
# <a id="1-what-the-registry-records"></a>
#
# ## 1. 注册表记录的内容
#
# 运行日志必须记录五类内容，才能回答上述三个问题：来源、数据和评估协议、配置、产物，以及应用的决策门槛。第 11 至 16 章的案例研究流水线按三个层级记录这些信息，每个层级对应同一实验的一个阶段：
#
# $$\textrm{training run} \rightarrow \textrm{prediction set} \rightarrow \textrm{backtest run}$$
#
# 训练运行表示在某一配置下拟合的模型。预测集表示该模型在某个数据切分上生成的结果。回测运行表示基于这些预测构建的策略表现。每个层级都由自身规范化配置的哈希标识，并保存上一级的标识符，因此可以从最底层的 Sharpe 比率追溯到最顶层的确切配置和数据。

# %%
from case_studies.utils.registry import REGISTRY_SCHEMA_SQL, canonical_json, compute_hash

print("Registry schema (tables and indexes):")
for line in REGISTRY_SCHEMA_SQL.strip().split("\n"):
    stripped = line.strip()
    if stripped.startswith("CREATE TABLE") or stripped.startswith("CREATE INDEX"):
        print(f"  {stripped.split('(')[0]}")

# %% [markdown]
# <a id="the-hash-is-the-identifier"></a>
#
# ### 以哈希作为标识符
#
# 先将配置规范化再计算哈希，才能保证标识符稳定：无论设置项以何种顺序书写，相同设置都会序列化为相同字节。因此，同一实验的重复运行会有意命中已有记录，而不会累积为单独的行。

# %%
example_config = {
    "family": "gbm",
    "label": "fwd_ret_1d",
    "config_name": "leaves_31_mae",
    "seed": 42,
}
example_hash = compute_hash(canonical_json(example_config))
print(f"Config:  {canonical_json(example_config)}")
print(f"Hash:    {example_hash}")
print(f"Stable:  {example_hash == compute_hash(canonical_json(example_config))}")

# %% [markdown]
# MLflow 跟踪数据库也保存相同类别的信息，只是名称不同：参数、指标、产物位置和运行血缘。区别在于接口。下方各节会先直接读取注册表，使第 7 节比较的是两种实际答案，而不是一个答案与一个假设。


# %% [markdown]
# <a id="2-load-the-registry-tables"></a>
#
# ## 2. 加载注册表
#
# 注册表通过五张表保存实验跟踪所需的核心数据：`training_runs`、`prediction_sets`、`prediction_metrics`、`backtest_runs` 和 `backtest_metrics`。


# %%
def query_table(query: str, params: tuple[object, ...] = ()) -> pd.DataFrame:
    with sqlite3.connect(REGISTRY_PATH) as conn:
        return pd.read_sql_query(query, conn, params=params)


# %%
training_runs = query_table(
    """
    SELECT training_hash, family, label, config_name, created_at, spec_json
    FROM training_runs
    WHERE label IN (?, ?)
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

backtest_runs = query_table(
    """
    SELECT br.backtest_hash, br.prediction_hash, br.spec_json, br.created_at,
           tr.label, tr.family, tr.config_name
    FROM backtest_runs br
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON ps.training_hash = tr.training_hash
    WHERE tr.label IN (?, ?)
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

print(f"Training runs loaded: {len(training_runs):,}")
print(f"Backtest runs loaded: {len(backtest_runs):,}")


# %% [markdown]
# <a id="3-build-the-searchable-experiment-catalog"></a>
#
# ## 3. 构建可搜索的实验目录
#
# 将训练运行与对应预测指标连接起来，重建通常显示在实验跟踪器界面中的实验目录。


# %%
run_catalog = query_table(
    """
    SELECT
        tr.training_hash,
        tr.family,
        tr.label,
        tr.config_name,
        tr.created_at,
        ps.prediction_hash,
        ps.split,
        pm.ic_mean_daily AS ic_mean
    FROM training_runs tr
    JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
    LEFT JOIN prediction_metrics pm
        ON ps.prediction_hash = pm.prediction_hash
    WHERE tr.label IN (?, ?)
      AND ps.split = 'validation'
      AND pm.ic_mean_daily IS NOT NULL
      AND pm.ic_n_days > 0
    ORDER BY tr.label, tr.family, pm.ic_mean_daily DESC
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

print(f"Validation prediction sets: {len(run_catalog):,}")
run_catalog.head(10)


# %%
best_validation = (
    run_catalog.sort_values("ic_mean", ascending=False)
    .groupby(["label", "family"], as_index=False)
    .first()
    .sort_values(["label", "ic_mean"], ascending=[True, False])
)
best_validation


# %% [markdown]
# 目录回答实验审查中的第一个问题：尝试了哪些配置，每个配置的评分如何。
#
# 目录并不回答应部署哪个配置，这一区别值得牢记。信息系数是模型评分与其预测收益之间的秩相关，因此按信息系数排序，说明的是哪个模型对横截面排序最好——这是对预测结果的描述。该流水线实际依据验证集回测 Sharpe 进行选择，因为模型即使排序良好，计入换手和成本后仍可能生成无人愿意持有的投资组合。目录负责排名；选择在其他环节完成。


# %% [markdown]
# <a id="4-what-the-predictions-did-as-a-portfolio"></a>
#
# ## 4. 预测形成的投资组合表现
#
# 回测表记录了基于每个预测集构建策略后的表现，这是上一节目录无法提供的证据。读取这些表也能发现目录中的缺口：没有对应回测行的预测集表示模型已经拟合，却从未作为策略进行评估；只列出已有内容的跟踪器不会显示这一点。
#
# 查询仅限注册表中以 `stage='signal'` 保存的等权基准。其他每个阶段都在该基准上改变了资产配置器、成本假设或风险叠加；跨阶段比较的是这些叠加，而不是模型本身。


# %%
backtest_pivot = query_table(
    """
    SELECT
        tr.family,
        tr.label,
        tr.config_name,
        br.backtest_hash,
        bm.sharpe,
        bm.cagr,
        bm.max_drawdown,
        bm.total_return
    FROM backtest_runs br
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON ps.training_hash = tr.training_hash
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    WHERE tr.label IN (?, ?)
      AND br.stage = 'signal'
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

if "sharpe" in backtest_pivot.columns:
    backtest_pivot = backtest_pivot.sort_values("sharpe", ascending=False)

backtest_pivot.head(10)


# %% [markdown]
# <a id="5-trace-one-run-back-to-its-files"></a>
#
# ## 5. 将一次运行追溯到对应文件
#
# 这是第三个问题：运行能否复现？表格中的指标无法独自回答。清单会将目录中的一行解析为拟合配置及其生成的预测；二者都由该行所含的哈希寻址。若此处缺少文件，就能看到复现声明失效时的具体表现。


# %%
selected = best_validation.iloc[0]
selected_training_hash = selected["training_hash"]
selected_prediction_hash = selected["prediction_hash"]

training_dir = TRAINING_DIR / selected_training_hash
prediction_dir = PREDICTIONS_DIR / selected_prediction_hash
run_log_display = Path("case_studies") / CASE_STUDY_ID / "run_log"

manifest = pd.DataFrame(
    [
        {
            "artifact": "training spec",
            "path": str(run_log_display / "training" / selected_training_hash / "spec.json"),
            "exists": (training_dir / "spec.json").exists(),
        },
        {
            "artifact": "predictions",
            "path": str(
                run_log_display / "predictions" / selected_prediction_hash / "predictions.parquet"
            ),
            "exists": (prediction_dir / "predictions.parquet").exists(),
        },
    ]
)
manifest


# %%
if (training_dir / "spec.json").exists():
    spec = json.loads((training_dir / "spec.json").read_text())
    print(f"Selected training run: {selected_training_hash}")
    print(f"Family: {spec.get('family')}, Config: {spec.get('config_name')}")
    print(f"Label: {spec.get('label')}, Seed: {spec.get('seed')}")
    print(f"Identity version: {spec.get('identity_version')}, Tier: {spec.get('execution_tier')}")
    print(f"\nFull spec:\n{json.dumps(spec, indent=2)}")

if (prediction_dir / "predictions.parquet").exists():
    sample = pl.read_parquet(prediction_dir / "predictions.parquet").head(5)
    print(f"\nSample predictions ({selected_prediction_hash}):")
    display(sample)


# %% [markdown]
# <a id="6-the-catalog-as-a-picture"></a>
#
# ## 6. 以图形展示实验目录
#
# 目录中有两项信息需要从分布形态中读取，而非只查看一行。第一项是各模型族评分的分布：最佳运行是处于紧密集群内，还是远高于其他结果；不同模型族之间的距离相对于各自分布范围有多大。第二项是不同配置之间基准 Sharpe 的变化范围。
#
# 任一图形支持提出问题，但不能直接给出答案。配置评分并非独立抽样：同一模型族中的配置共享特征、折以及大量拟合状态，因此一个集群可能只是同一过拟合结果的多种呈现，而孤立的高分也可能是真实改进。查看分布可以指出需要检查哪种情况；检查本身应使用留出集，而留出集只能使用一次。


# %%
family_counts = run_catalog.groupby(["label", "family"]).size().reset_index(name="run_count")

# %%
FAMILY_DISPLAY = {
    "deep_learning": "deep learning",
    "latent_factors": "latent factors",
    "linear": "linear",
    "tabular_dl": "tabular DL",
    "gbm": "GBM",
}


def family_label(name: str) -> str:
    return FAMILY_DISPLAY.get(name, name)


# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h"], constrained_layout=True)

# 使用经验累积分布，而非条带图：各模型族的运行数量相差一个数量级；累积曲线可以比较其分布形态，而不会让数量更多的模型族遮住数量较少的模型族。
ax1 = axes[0]
family_order = run_catalog.groupby("family")["ic_mean"].median().sort_values().index.tolist()
family_colors = dict(zip(family_order, ml4t_palette(len(family_order), categorical=True)))
for family_name in family_order:
    values = run_catalog.loc[run_catalog["family"] == family_name, "ic_mean"].sort_values()
    share = np.arange(1, len(values) + 1) / len(values)
    ax1.step(
        values,
        share,
        where="post",
        linewidth=2,
        color=family_colors[family_name],
        label=f"{family_label(family_name)} (n={len(values)})",
    )
zero_line(ax1, axis="x")
ax1.set_ylim(0, 1.02)
add_message_title(
    ax1,
    "Distribution of validation information coefficient by family",
    subtitle="Share of a family's runs at or below each value",
)
ax1.set_xlabel("Mean daily IC")
ax1.set_ylabel("Share of runs")
ax1.legend(loc="lower right", fontsize=8, frameon=False)

ax2 = axes[1]
if backtest_pivot.empty or "sharpe" not in backtest_pivot.columns:
    ax2.text(
        0.5,
        0.5,
        "No baseline backtest rows in the registry\nfor the labels this notebook reads",
        ha="center",
        va="center",
        transform=ax2.transAxes,
    )
    ax2.set_xticks([])
    ax2.set_yticks([])
    add_message_title(ax2, "Baseline backtest Sharpe by configuration")
else:
    shown = backtest_pivot.head(BACKTEST_PANEL_ROWS).sort_values("sharpe")
    ax2.barh(
        shown["config_name"] + " / " + shown["backtest_hash"].str[:HASH_PREFIX_CHARS],
        shown["sharpe"].fillna(0),
        color=COLORS["positive"],
    )
    add_message_title(
        ax2,
        "Baseline backtest Sharpe by configuration",
        subtitle=f"Highest first, at most {BACKTEST_PANEL_ROWS} configurations",
    )
    ax2.set_xlabel("Annualized Sharpe ratio")
    ax2.tick_params(axis="y", labelsize=7)

show_with_alt(
    fig,
    "Two panels. Left: one step curve per model family giving the share of that family's "
    "runs whose mean daily validation information coefficient is at or below each value, "
    "against a dashed vertical line at zero, with the run count in each legend entry. "
    "Right: a horizontal bar chart of baseline backtest Sharpe by configuration, or a note "
    "that the registry holds no baseline backtest rows for these labels.",
)


# %% [markdown]
# <a id="best-validation-runs"></a>
#
# ### 最佳验证运行

# %%
best_validation[["training_hash", "family", "label", "config_name", "ic_mean"]]

# %% [markdown]
# 每个模型族和标签各占一行，记录该分组中日频验证 IC 均值最高的运行。先分组再排名，才能在目录增大时保持表格易读；若对所有运行不分组排名，结果通常会被某一个模型族的网格重复占据。

# %% [markdown]
# <a id="training-run-counts-by-family-and-label"></a>
#
# ### 按模型族和标签统计训练运行数量

# %%
family_counts

# %% [markdown]
# 按标签统计每个模型族尝试了多少配置。这是实验预算，值得记录，因为仅凭最佳得分无法比较尝试了一百种方法的模型族和只尝试两次的模型族：即使没有任何改进，更多次抽样也会产生更高的最大值。最大值高出多少取决于配置之间的相关性，而数量本身无法说明这一点；数量的作用是显示不对称性，避免目录只展示各模型族最佳运行时将其隐藏。

# %% [markdown]
# <a id="selected-run-manifest"></a>
#
# ### 选中运行的清单

# %%
manifest


# %% [markdown]
# <a id="7-mlflow-experiment-tracking"></a>
#
# ## 7. 使用 MLflow 跟踪实验
#
# 上述内容均通过针对该结构编写的 SQL 组装。MLflow 在自身管理的结构上提供相同操作的库接口——`log_params`、`log_metrics`、`log_artifact` 和 `search_runs`——并为其提供 Web 界面。
#
# 下方会将目录写入本地 MLflow 存储，再通过 API 查询。这样做是为了进行最后的比较：如果两者按相同顺序返回相同运行，那么跟踪器提供的就是接口和基础设施；使任一系统可信的属性——确定性哈希、可解析的清单、已记录的配置说明——来自写入运行数据的流水线。

# %%
import logging

import mlflow

# MLflow 会通过自己的日志记录器以 INFO 级别记录结构和实验创建信息；这些行会以 stderr 输出并出现在提交后的渲染结果中。按名称将该日志记录器的等级提高到 WARNING，因此 MLflow 报告的问题仍会显示给读者。
logging.getLogger("mlflow").setLevel(logging.WARNING)

print(f"MLflow {mlflow.__version__} available")


# %% [markdown]
# <a id="set-up-a-local-file-backed-tracking-store"></a>
#
# ### 设置本地文件跟踪存储
#
# MLflow 无需服务器即可写入本地目录，因此可以在 Notebook 中使用。存储目录位于本章输出目录下，不会写到源文件旁边。

# %%
import shutil

MLFLOW_DIR = get_output_dir(26, "mlflow_tracking")
# 若上一次运行中断后留下了存储，其中的运行也会由 search_runs 返回；下方的一致性检查就会拿本次运行从未记录的行进行比较。
shutil.rmtree(MLFLOW_DIR, ignore_errors=True)
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")
experiment = mlflow.set_experiment(CASE_STUDY_ID)
print(f"Tracking URI : {MLFLOW_DIR}")
print(f"Experiment   : {experiment.name} (id={experiment.experiment_id})")


# %% [markdown]
# <a id="log-catalog-runs-into-mlflow"></a>
#
# ### 将目录运行写入 MLflow
#
# 样本是专门构造的，而不是直接切片获取。先纳入每个模型族—标签分组中的最佳行，剩余名额再分配给其余 IC 最高的运行。
#
# 这种构造方式使末尾的检查有意义。若直接取全局前 N 名，某个分组的最佳运行可能排在全局 `MAX_MLFLOW_RUNS` 名之外；此时它会进入手工目录，却不会进入 MLflow，比较结果就会报告由抽样造成的差异。


# %%
def log_catalog_to_mlflow(catalog: pd.DataFrame, max_runs: int = MAX_MLFLOW_RUNS) -> int:
    """将目录行记录为 MLflow 运行，并返回已记录的运行数量。

    生产流水线会在每个训练任务完成时记录一次运行；设置上限只是为了让本 Notebook 运行更快。
    """
    logged = 0
    for row in catalog.itertuples(index=False):
        if logged >= max_runs:
            break
        ic = row.ic_mean
        if ic is None or (isinstance(ic, float) and pd.isna(ic)):
            continue

        with mlflow.start_run(run_name=row.training_hash):
            params = {"family": str(row.family), "label": str(row.label)}
            if row.config_name is not None:
                params["config_name"] = str(row.config_name)
            mlflow.log_params(params)

            metrics = {"ic_mean_daily": float(ic)}
            mlflow.log_metrics(metrics)

            spec_path = TRAINING_DIR / row.training_hash / "spec.json"
            if spec_path.exists():
                mlflow.log_artifact(str(spec_path))

        logged += 1
    return logged


leader_hashes = set(best_validation["training_hash"])
leaders = run_catalog[run_catalog["training_hash"].isin(leader_hashes)]
remaining = run_catalog[~run_catalog["training_hash"].isin(leader_hashes)].sort_values(
    "ic_mean", ascending=False
)
catalog_sample = pd.concat([leaders, remaining], ignore_index=True).head(MAX_MLFLOW_RUNS)
assert leader_hashes.issubset(set(catalog_sample["training_hash"]))
n_logged = log_catalog_to_mlflow(catalog_sample, max_runs=len(catalog_sample))
assert n_logged == len(catalog_sample)
print(f"Logged {n_logged} runs into MLflow experiment '{CASE_STUDY_ID}'")


# %% [markdown]
# <a id="query-runs-with-search_runs"></a>
#
# ### 使用 `search_runs` 查询运行
#
# `search_runs` 返回一个数据框，列名前缀为 `params.` 和 `metrics.`，反映了 MLflow 的存储方式：参数是 MLflow 不解释的字符串，指标是可用于排序和筛选的数值。这种区分由调用方在写入时决定，并决定了后续可以查询什么。

# %%
all_runs = mlflow.search_runs(
    experiment_names=[CASE_STUDY_ID],
    order_by=["metrics.ic_mean_daily DESC"],
)
print(f"Total runs tracked: {len(all_runs)}")
all_runs[
    [
        "run_id",
        "tags.mlflow.runName",
        "params.family",
        "params.label",
        "metrics.ic_mean_daily",
    ]
].head(10)


# %% [markdown]
# <a id="filter-by-family"></a>
#
# ### 按模型族筛选
#
# `filter_string` 使用类似 SQL 的谓词筛选相同参数和指标，对应第 3 节中通过 `GROUP BY` 执行的分组排名。

# %%
gbm_runs = mlflow.search_runs(
    experiment_names=[CASE_STUDY_ID],
    filter_string="params.family = 'gbm'",
    order_by=["metrics.ic_mean_daily DESC"],
)
print(f"GBM runs: {len(gbm_runs)}")
gbm_runs[
    [
        "tags.mlflow.runName",
        "params.label",
        "params.config_name",
        "metrics.ic_mean_daily",
    ]
].head(10)


# %% [markdown]
# <a id="verify-ranking-parity-with-the-manual-catalog"></a>
#
# ### 核对与手工目录的排名一致性
#
# 比较通过模型族和标签执行外连接，因此某个分组若只在一个系统中存在，就会导致检查失败，而不是被丢弃。检查会同时核对每个分组最佳运行的身份和指标；数值相同但产生该数值的运行不同，是更值得关注的失败情况。

# %%
mlflow_best = (
    all_runs.sort_values("metrics.ic_mean_daily", ascending=False)
    .groupby(["params.label", "params.family"], as_index=False)
    .first()
)
mlflow_best_compact = mlflow_best.rename(
    columns={
        "tags.mlflow.runName": "training_hash",
        "params.family": "family",
        "params.label": "label",
        "metrics.ic_mean_daily": "ic_mean",
    }
)[["training_hash", "family", "label", "ic_mean"]].sort_values(
    ["label", "ic_mean"], ascending=[True, False]
)

manual_best_compact = best_validation[["training_hash", "family", "label", "ic_mean"]].sort_values(
    ["label", "ic_mean"], ascending=[True, False]
)

comparison = mlflow_best_compact.merge(
    manual_best_compact,
    on=["family", "label"],
    how="outer",
    suffixes=("_mlflow", "_manual"),
    indicator=True,
)
comparison["ic_match"] = (
    comparison["ic_mean_mlflow"] - comparison["ic_mean_manual"]
).abs() < PARITY_TOLERANCE
comparison["hash_match"] = comparison["training_hash_mlflow"] == comparison["training_hash_manual"]
assert (comparison["_merge"] == "both").all()
assert comparison[["ic_match", "hash_match"]].all().all()
print("Ranking parity check (MLflow vs manual catalog):")
comparison

# %% [markdown]
# 上方断言使其成为真正的检查：任一分组缺失，或两边对于最佳运行及其差异幅度意见不一致，Notebook 就会停止。
#
# 该检查所能证明的是 MLflow 查询返回了写入它的目录。它检验的是日志写入和查询，不会说明用于排名的指标是否正确；第 3 节已经回答了这一问题，答案是否定的。


# %% [markdown]
# <a id="clean-up"></a>
#
# ### 清理
#
# 跟踪存储写入本章输出目录，并在此处删除。生产环境中的存储会持久化并共享，这正是它成为跟踪器而非日志文件的主要原因。

# %%
shutil.rmtree(MLFLOW_DIR, ignore_errors=True)
print(f"Cleaned up tracking store: {MLFLOW_DIR}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 实验跟踪器必须回答三个问题：运行了什么、结果是什么、能否复现。第三个问题无法仅凭指标表回答。若某一行能够追溯到配置说明和产物，它才是一条记录，而非一个主张。
# 2. 使用配置说明的哈希标识一次运行。这样日志具有幂等性：重新运行流水线不会产生两行描述同一实验的记录；配置变化也会显示为新的标识符，而非修改旧记录。
# 3. 记录实验预算，而不只记录结果。尝试一百种方法的模型族和只尝试两次的模型族，不能仅凭最佳得分比较，因为即使没有改进，更多次抽样也会产生更高的最大值。计数不会说明最大值高出多少，但能显示不对称性，而只展示各模型族最佳运行的表格无法做到这一点。
# 4. 将排名与选择分开。按信息系数对目录排序，说明哪个模型对横截面排序最好；这并不决定部署。若跟踪器只展示一种排序，容易让人将两者混为一谈。
# 5. 工具提供接口和基础设施，实验规范带来可信度。确定性标识符、可解析的清单和已记录的配置说明，都属于写入运行数据的流水线；MLflow 能准确重现该目录，是因为这些属性本来就已经具备。
#
# **已知限制**
#
# - 一致性检查只覆盖单个案例研究中的已记录运行和一个指标。它只能证明查询返回了提供给它的目录，不能证明任一系统已针对其他结构的目录正确配置。
# - 此处的跟踪存储是本地、单用户的，并在最后删除。多用户协作、访问控制和持久化 Web 界面是采用 MLflow 的主要原因，本例均未演练这些功能。
# - 目录读取单个案例研究中的两个标签。若要查看整个注册表，还需协调不同案例研究中的运行记录，而每个案例研究都有自己的注册表。
#
# **下一步**：这是第 26 章的最后一个 Notebook。本章正文最后总结三层治理模型——检测、响应和自动安全控制；这些内容与本章 Notebook 中的 MLOps 组件共同作用，使已部署策略保持可审计。

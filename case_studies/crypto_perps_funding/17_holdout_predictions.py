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
# <a id="crypto-perpetuals-funding-holdout-predictions"></a>
#
# # 加密货币永续合约资金费率：留出集预测
#
# **第 20 章 - 样本外评估**
#
# 本案例研究此前报告的所有数值都基于验证折测量，且所有选择也都参考了这些数值：标签、模型系列、入场规则、仓位配置器和风险控制。以这种方式选出的结果不能同时作为选择合理的证据，因为排名依据与证据会是同一次测量。
#
# 留出集是此前未用于任何选择的时间窗口。本 notebook 使用该窗口开始前结束的历史数据拟合选定配置，并在该窗口内生成预测。[`18_holdout_backtest`](18_holdout_backtest.ipynb) 会依据本案例研究最终确定的仓位配置和风险覆盖规则，将这些预测转换为收益序列；[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会回读二者。
#
# **本 notebook 特别注意的事项**
#
# 留出集预测不是把验证集模型放到更晚的窗口上评分。第 3 节会重新拟合；新的训练标识能让重拟合得到验证，而非仅靠口头声称：若运行返回验证集训练哈希，就表示没有发生重拟合，此时会抛出异常。
#
# **前置条件：**[`16_costs`](16_costs.ipynb)，这是仍可能改变选择结果的最后一个阶段。
#
# **范围：**一次训练运行和一个预测集。不进行回测、选择或比较——这些工作分别由第 18、19 节完成。

# %%
"""加密货币永续合约资金费率：留出集预测。"""

import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.registry.maintenance import delete_prediction_generation
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    training_run_fitted_for_the_holdout,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行替代属于不同配置的留出集代次。默认关闭，见第 3 节。
#
# 设置此标记是因为留出集并非只能使用一次。禁止参考留出集的规则禁止的是在留出集上**作选择**：此处评估的配置，是依据信号、仓位配置和风险管理阶段的验证集 Sharpe 选出的，留出集数值不会反馈到该选择中。该规则并不限制评估可以计算多少次；若结果有误，应删除后重跑，而不是因为已经观察过就让它继续留存。下方防护措施针对的是一个更具体、实际存在的问题：不允许两个代次同时可读，从而避免下游必须在二者之间选择，也避免任何人只挑自己偏好的数值引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _registered_holdout_generations(case_dir):
    """返回登记表中的所有留出集预测集，以及其模型是否经过重新拟合。

    ``refitted`` 根据训练运行自身的交叉验证信息读取，而不是根据预测集的 split 判断：split 说明预测落在哪个数据划分上，而在验证折上拟合的模型也可以发布覆盖留出窗口的预测。仅查看 split 会把这种情况误称为留出集评估。
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            """
            SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value,
                   t.config_name, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.prediction_hash
            """
        ).fetchall()
    return [
        {
            "prediction_hash": prediction_hash,
            "training_hash": training_hash,
            # 检查点属于配置本身，而不是其附属细节。若只依据训练哈希判断标识，同一训练运行的两个检查点就会被视为同一代次，并同时保留下来。
            "checkpoint": (checkpoint_kind, checkpoint_value),
            "config_name": config_name,
            "refitted": training_run_fitted_for_the_holdout(training_spec_json),
        }
        for (
            prediction_hash,
            training_hash,
            checkpoint_kind,
            checkpoint_value,
            config_name,
            training_spec_json,
        ) in rows
    ]


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集使用哪个配置
#
# 留出集使用本案例研究最终报告的配置。`resolve_solvent_carrier` 应用本案例研究筛选漏斗已采用的选择规则：比较信号、仓位配置和风险管理阶段登记的验证集回测，并选取 Sharpe 最高者。在此处重新解析该配置，而不从 [`16_costs`](16_costs.ipynb) 传入，能让两处依据同一规则得到一致结果，而不是通过复制哈希碰巧一致。
#
# 两条取得该配置的路径经过了相互核对，而非假设结果一致：此解析器与 [`15_risk_management`](15_risk_management.ipynb) 冻结的 `crypto-final-validation-{label}` 候选集会返回同一条回测。
#
# 留出集的任何内容都不会参与此选择。选定配置在运行本 notebook 前已经固定。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
print(
    f"Selected configuration: {carrier['val_backtest_hash']}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"label={carrier['label']}"
)
print(
    f"  validation Sharpe {carrier['val_sharpe']:.3f}, max drawdown {carrier['max_drawdown']:.3f}"
)
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点属于配置的一部分。训练过程中会保存检查点的模型系列，会为每个已声明迭代发布一个预测集；选定配置的预测集会指定其中一个检查点。因此，若重拟合时不保留该检查点，就会得到训练结束时的模型，而非经过排名的那个模型。只保存一个检查点的模型系列在此处对应 null；无论哪种情况，原样传递该值才能保证精确查找。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及允许读取该窗口的模型
#
# 此处不会选择留出窗口。窗口边界取自本案例研究自身 `setup.yaml` 的 `evaluation.holdout_start` 和 `evaluation.holdout_end`，即 2024 年和 2025 年；它通过与折推导和回测切片相同的 `canonical_window` 读取，因此三者不会彼此不一致。
#
# 训练区间包含该窗口之前的所有可用数据，并由标签缓冲区限定其上界。缓冲区用于防止最后一个训练标签的结果在留出窗口内才实现；这里的缓冲区按真实预测期设置，而非形式要求：这些标签预测未来 8 小时和 24 小时的收益，因此在最后一个训练时间戳观测到的行，其结果仍需经过完整预测期才会实现。推导过程会采用案例研究所有标签中声明的最长预测期，并拒绝使用默认值——间隔为零会导致泄漏，而非保守选择。
#
# 配置的其他所有内容都会原样沿用；无法沿用的字段——准入清单，以及模型系列从某折自身训练行中解析出的任何参数——会根据留出折重新计算。若直接沿用这些字段，模型仍会以验证折为依据，却被称作重新训练。

# %%
observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{carrier['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
validation_spec = study.results.open(carrier["training_hash"]).spec()
holdout_spec = build_holdout_training_spec(
    study,
    validation_spec,
    timeline=observation_timeline,
    case_study=CASE_STUDY_ID,
)

fold = holdout_spec["computation"]["cv"]["folds"][0]
print(f"Holdout fold {fold['fold']}")
print(f"  trains  {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲区以验证折为参照，而最后一个验证折会在留出窗口开始前结束。将二者都打印出来，读者就能自行核对间隔，而不必只相信推导结果。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 会根据上方规格构建请求。它的名字来自本案例研究未采用的锁定留出集路径；该函数接收的是训练规格和检查点，而不是锁。本处使用它，是因为只有这项调用会拒绝与传入规格不完全一致的请求：开始拟合前，它会核对训练标识、检查点安排、特征沿袭和运行时参数。
#
# 下方的训练标识是新的，而且必须如此：它覆盖交叉验证区间，而留出折并非验证折之一。若运行返回验证集训练哈希，就表示没有重新拟合；之后的检查会对此抛出异常。
#
# **每次只允许一个配置使用该窗口。**留出集可以重新运行，但这不意味着可以无成本地反复评估：每在留出集上评估一个配置，就会再次查看本案例研究声称从未见过的期间；若悄悄评估两个配置，该声明就不再属实。
#
# 因此，下方检查针对的是所选配置，而非 notebook 本身，并且只有两种结果。所选配置未变时，这是一次幂等重放：推导是确定性的，且训练标识覆盖该过程，所以会返回相同标识，并从登记表读取已有拟合结果。若所选配置已变，则会拒绝运行、列出两个配置并停止。
#
# 唯一可绕过该限制的方式是设置 `REPLACE_HOLDOUT`，但这是替代而非新增：已被替代代次的行会被删除，因此登记表不会同时保留两个针对留出窗口的重拟合结果，下游解析器也无需在二者间选择。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
superseded = [
    row
    for row in _registered_holdout_generations(CASE_DIR)
    if row["refitted"] and (row["training_hash"], row["checkpoint"]) != this_generation
]
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
if superseded and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a refit of a different configuration: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in superseded
        )
        + f". This run would evaluate {carrier['config_name']} (training "
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the "
        "same window. Set REPLACE_HOLDOUT=True to discard the earlier generation, or leave "
        "the selection where it was."
    )
for row in superseded:
    print(f"REPLACING holdout generation {row['prediction_hash']} ({row['config_name']})")
    # 直接删除这些行，而非标记为已替代：仍可读取的留出评估仍是别人可以引用的数值；而替代它的目的正是让它不再可读。`delete_prediction_generation` 会通过 `PRAGMA foreign_key_list` 推导子表，而非逐一列出，因此将来即使模式新增表，也无需修改代码即可覆盖；它还会在自身连接上启用外键——SQLite 默认按连接关闭外键，这正是漏删子表却看似成功的唯一原因。
    removed = delete_prediction_generation(
        CASE_DIR / "run_log" / "registry.db", row["prediction_hash"]
    )
    print(f"  removed {sum(removed.values())} rows: {removed}")

# %% tags=["results"]
request = reconstruct_locked_model_request(
    study,
    holdout_spec,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
holdout_prediction = model_run.predictions[0]

if model_run.training.hash == carrier["training_hash"]:
    raise RuntimeError(
        "the holdout refit produced the validation training identity "
        f"{carrier['training_hash']}, which means it did not refit"
    )
print(f"Holdout training run:  {model_run.training.hash}")
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 读取预测集实际覆盖范围时从登记表回读，而非查看请求内容。只有拟合按声明发布了结果时二者才一致；读者可以用这些计数核对窗口：永续合约每八小时结算资金费率，因此两年约有两千个决策时间戳；行数则等于这些时间戳乘以各时点符合准入条件的名称数量。面板并不平衡——资产从上市时起才进入面板——所以名称数量是上界，而非常数。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  timestamps={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 列出登记表中所有留出集预测集，以及其背后模型是否针对该窗口重新拟合。两者都会列出，而非悄悄优先显示其中一个：登记表不可变，读者以后查看时会看到其中实际留存的全部内容。

# %% tags=["results"]
for row in _registered_holdout_generations(CASE_DIR):
    note = (
        "refitted for the holdout" if row["refitted"] else "VALIDATION-FITTED - not out of sample"
    )
    print(
        f"  {row['prediction_hash']}  training={row['training_hash']}  {row['config_name']}  {note}"
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本 notebook 能证明什么、不能证明什么
#
# 它只证明一件事：本案例研究选定的配置使用留出窗口开始前结束的数据完成拟合，并生成了覆盖该窗口的预测集。这是提出样本外主张的前提，而非主张本身。此处没有评价预测质量——这些预测尚未评分、配置仓位或用于交易。
#
# 严格来说，这并没有让留出集成为一个全新的测试。配置是通过验证折上的选择进入本 notebook 的，而且每个到达此处的配置都会使用该窗口一次。此流程消除的是一种具体的循环论证：用验证集上拟合的模型，在本应评判该模型的期间上评分。
#
# 留出集可以重新运行。若之后发现所选配置有误，应删除本代次并生成新的结果，而不是把第一次评估视为已消耗、不能再动。
#
# **下一步：**[`18_holdout_backtest`](18_holdout_backtest.ipynb)。

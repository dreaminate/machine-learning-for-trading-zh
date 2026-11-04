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
# <a id="sp-500-options-nlinear"></a>
#
# # 标普 500 期权：NLinear
#
# 本 notebook 在拟合 NLinear 成员前，会先为包含三个模型的完整序列总体创建快照。`09a_lstm` 和 `09b_patchtst` 会在同一不可变总体下执行另外两个已声明的成员。每个已配置的检查点都可用于模型分析和回测。
#
# 前置条件：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %%
"""在已声明的标普 500 期权序列总体中拟合 NLinear。"""

import polars as pl

from case_studies.research import supersedes_for_run
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    declared_dl_device,
    model_request_catalog,
    open_study,
    published_dl_device,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_subset,
    run_resolved_model_requests,
    snapshot_official_model_catalog,
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
DEVICE: str = ""

SEQUENCE_CONFIGS = ("nlinear", "lstm_h64", "patchtst")
POPULATION_NAME: str = ""
SUPERSEDES_POPULATION: str = "7a9dc8881c9e"

# %% [markdown]
# <a id="the-device-the-population-was-fitted-on"></a>
#
# ### 拟合总体时所用的设备
#
# 同一个网络在 GPU 和 CPU 上训练时，求和顺序不同，得到的权重也不同，因此计算设备属于已拟合模型的一部分，应纳入训练身份，而非作为附属信息。总体所用设备在 `modeling.dl.device` 中声明，位于 `config/setup.yaml`；四个深度学习 notebook 都从该处读取，而非各自重复输入。若机器没有 NVIDIA 显卡，运行会在此停止，而不会悄悄改用其他设备训练：设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，即可在该设备上以独立名称拟合同一组请求。

# %%
CANONICAL_POPULATION_NAME = "sp500-options-sequence-validation-v1"

published_device = published_dl_device()
device = declared_dl_device(DEVICE)
population_name = POPULATION_NAME or CANONICAL_POPULATION_NAME
if device != published_device and population_name == CANONICAL_POPULATION_NAME:
    raise ValueError(
        f"this run fits on {device!r}, not the published {published_device!r}, so its "
        f"identities are not the ones {CANONICAL_POPULATION_NAME!r} holds; pass "
        f"POPULATION_NAME to give them a population of their own"
    )
print(f"training device: {device} (declared: {published_device})")

# %% [markdown]
# <a id="complete-sequence-request-population"></a>
#
# ## 完整的序列模型请求总体
#
# 在首个成员执行前，会解析案例范围内的整张表。标准执行会为所有配置—检查点身份创建快照，避免执行失败的成员从后续分析中消失。
#
# **一个名称一次只对应一代结果**，且只有本 notebook 会写入此总体——`09a_lstm` 和 `09b_patchtst` 执行的是已存在快照中的成员。任何改变训练身份的变更都会改变所有预测哈希，因此本次运行计算的成员将不再是同名早期快照所声明的成员，另外两个 notebook 会将其视为未声明成员并拒绝执行。`SUPERSEDES_POPULATION` 指明本次运行要替代的快照，该值也参与总体哈希计算。此处填写本次要替代的快照；只有同名总体的首个快照才留空。
#
# 若已有名称下的成员列表发生变化，`create` 会拒绝创建，除非此处指明当前快照，因此该参数是刷新此总体的必要条件。若未提供该值，重拟合会在写入时因缺少所需哈希而停止；这种失败符合预期，但 notebook 无法据此自动采取行动。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
all_requests = model_request_catalog(
    "deep_learning",
    labels=ALL_LABELS,
    config_names=SEQUENCE_CONFIGS,
)
all_resolved = resolve_model_requests(
    study,
    all_requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved_model_plan(all_resolved)

# %% [markdown]
# <a id="execute-nlinear"></a>
#
# ## 执行 NLinear
#
# NLinear 与其他序列配置共用可避免时间间隙泄漏的序列构建方法、折边界、拟合状态持久化与重启机制，以及精确的合格键检查。

# %%
nlinear_resolved = tuple(
    request for request in all_resolved if request.spec["config_name"] == "nlinear"
)
if len(nlinear_resolved) != 1:
    raise ValueError("the sequence population must contain exactly one NLinear request")

if EXECUTION_TIER == "canonical":
    population = snapshot_official_model_catalog(
        study,
        all_requests,
        population_name=population_name,
        resolved_requests=all_resolved,
        supersedes=supersedes_for_run(
            study,
            population_name=population_name,
            declared=SUPERSEDES_POPULATION or None,
            execution_tier=EXECUTION_TIER,
        ),
    )
    execution, population = run_official_model_subset(
        study,
        nlinear_resolved,
        population=population,
    )
else:
    if not WORKSPACE or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, nlinear_resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("NLinear execution returned a partial checkpoint")
catalog

# %% [markdown]
# NLinear 检查点制品已完成。官方序列总体仍保持开放，直到 `09a_lstm` 和 `09b_patchtst` 发布它们声明的成员。

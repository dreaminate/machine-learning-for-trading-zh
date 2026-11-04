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
# <a id="equal-weight-backtest---fx-pairs"></a>
#
# # 等权回测：外汇货币对
#
# 本 notebook 建立策略基线。每个决策时点都会按货币对得分排序，建立等规模的多头和空头组合，并运行现有外汇回测
# 引擎。每个完整模型配置和检查点都会进行评估。输入是 Polars 目录选择，因此编排代码中无需复制预测哈希。
#
# 这一步将模型转化为策略。在此之前，所有评估都只针对货币对；没有任何步骤说明实际会持有哪些仓位，或这些仓位
# 会带来什么收益。秩相关和 AUC 衡量排序是否包含信息，但一个模型即使两项指标都显示信息性较强，将排序转化为
# 仓位后仍可能亏损——信息可能集中在流动性不足、无法持有的货币对，或多空组合从未触及的分布区间内。此处生成
# 的收益序列，是整条链路中交易者首次可能实际获得的量，也是后续各阶段衡量的参照。
#
# 使用等权是有意为之，而非图方便。这相当于不再选择仓位大小，因此所得收益序列只体现排序的贡献。其他任何权重
# 都会将模型信息与仓位配置判断混在一起，投资组合配置 notebook 就无法再将其改善归因于配置方法。
#
# **关于登记表中如何显示该阶段的说明**。这些运行以 `stage='signal'` 登记，notebook 也会对此断言。这个存储值
# 指明被改变的策略组成部分——此处是信号映射——并不表示回测之前另有一个“信号阶段”。这些运行本身*就是*基线
# 回测。正文中应写“基线回测”和“基线（等权）Sharpe”，不要写“信号 Sharpe”，后者听起来像预测指标，而非
# 实际交易策略的指标。
#
# **学习目标**
#
# - 运行基线搜索前冻结确切的预测总体。
# - 将选定的目录行交给规范外汇回测引擎。
# - 验证每个已声明的预测与组合规模组合都会生成一次回测。
# - 将基线视为投资组合配置、风险和成本阶段的衡量参照。
#
# **书中参考**：第 16 章
#
# **前置条件**：`12_model_analysis`。

# %%
"""运行完整的等权外汇验证回测总体。"""

import polars as pl
import yaml

from case_studies.research import (
    OfficialPopulation,
    open_study,
    plan_backtests,
    population_supersedes,
    research_name,
    reuse_disclosure,
    run_backtests,
    superseded_members,
)
from case_studies.utils.sweep_config import get_top_k_values_for
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_K = 0
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
TOP_N_PREDICTIONS = None
POPULATION_NAME = ""
# 两者都指向血缘，而非其中某一代。它们要取代的哈希——
# `59edb30b6271` 和 `16787d96bf75` 不属于注册表中的任何血缘；它们发布时使用的名称
# 由 `research_name` 构造，因此无法通过这些哈希判断它们
# 已失效，还是尚未首次发布。`"live"` 无需作此判断：
# 它会根据本次运行发布所用的名称解析，这正是两个调用位置都已知的信息。
# 参见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_EQUAL_WEIGHT_BASELINES: str = "live"
SUPERSEDES_VALIDATION_PREDICTIONS: str = "live"

# %% [markdown]
# <a id="select-the-exact-prediction-population"></a>
#
# ## 选择确切的预测总体
#
# 规范正式运行包括模型 notebook 当前发布的所有完整验证预测。标签、配置或总体数量上限都属于预览控制项，
# 不能用来定义正式基线。
#
# **“当前发布”是一个关于血缘的问题，目录本身无法回答**。某行的 `identity_status` 根据其写入时使用的模式版本
# 推导，因此它只说明注册表仍能理解该行，不代表生产者当前仍认可这行。两者会一直一致，直到模型 notebook 重新
# 拟合。重新拟合后，notebook 会以相同名称发布总体的第二代，而第一代预测集仍会完整保留在注册表中，并显示为
# 当前。若搜索仅依据目录选择，就会同时运行两代预测。它不会报错；它会将每个成员都报告为完整，运行的总体超过
# 实际规模两倍，并将已退役的一半冻结进案例其余阶段所衡量的基线。
#
# `superseded_members` 会查询注册表，找出被后续代次取代且不再列于当前生效代次的身份；这些正是应排除的成员。
# 此处 `tabular_dl` 和 `deep_learning` 总体都各有一代已退役，因为训练身份涵盖运行器自身的源文件，而两个运行器
# 都在首次拟合登记后发生过变更。排除成员的数量会打印出来，不会留作隐含信息。
#
# **已发布的总体也可能需要第二代**。本 notebook 发布的两个名称都对应身份列表；模型 notebook 一旦重新拟合，上述
# 排除就会同时改变这两个列表：预测总体移除已退役成员，由其解析出的每个基线回测也随之变化。若未说明所取代的
# 快照，`OfficialPopulation.create` 会拒绝在已有名称下写入不同列表，因此每个名称都有自己的声明，并依据与模型
# notebook 相同的规则通过 `population_supersedes` 提供。此处二者都为空，因为两个名称都尚未发布第一代；首次
# 规范运行后，若上游重新拟合，再填入该次运行打印的哈希即可。

# %% tags=["results"]
set_global_seeds(SEED)
if SPLIT != "validation":
    raise ValueError("the baseline sweep uses validation predictions")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible baseline request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写哪个注册表命名空间；
# 缩减设置只决定覆盖其中多少内容。根据缩减设置推断执行层级
# 会混淆两个概念，导致任何缩减运行都去查找预览预测；
# 而当上游是规范运行（测试套件会覆盖这种情况）时，缩减运行
# 就会解析不到任何行。
include_preview = EXECUTION_TIER == "preview"
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current") & (pl.col("split") == SPLIT) & pl.col("complete")
)
if include_preview:
    catalog = catalog.filter(pl.col("execution_tier") == "preview")
else:
    catalog = catalog.filter(pl.col("execution_tier") == "canonical")
retired = superseded_members(study, member_kind="prediction")
if retired:
    offered = catalog.height
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
    print(f"Retired by a later generation, excluded: {offered - catalog.height} of {offered}")
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if TOP_N_PREDICTIONS is not None:
    catalog = catalog.sort("label", "family", "config_name", "checkpoint_value").head(
        TOP_N_PREDICTIONS
    )

if catalog.is_empty():
    raise RuntimeError("the baseline request resolved no complete prediction rows")

# TOP_K 和 TOP_N_PREDICTIONS 都会缩小回测范围；缩小后的运行声明的成员集合与规范总体不同。总体一经写入便不可变，
# 因此此类运行必须使用自己的名称发布，而不能以规范名称登记不完整快照。执行层级是另一个问题：规范运行可以合理
# 地缩小范围，但不能声称自己代表完整总体。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the baseline sweep, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )
if catalog.get_column("prediction_hash").n_unique() != catalog.height:
    raise RuntimeError("the baseline population contains duplicate prediction identities")

if not include_preview:
    predictions_name = research_name(CASE_STUDY_ID, "validation-predictions", scope=POPULATION_NAME)
    prediction_population = OfficialPopulation.create(
        study,
        name=predictions_name,
        member_kind="prediction",
        members=catalog.get_column("prediction_hash").to_list(),
        supersedes=population_supersedes(
            study, name=predictions_name, declared=SUPERSEDES_VALIDATION_PREDICTIONS
        ),
    )
    prediction_population.require_complete()
    print(f"Frozen prediction population: {prediction_population.hash}")
else:
    print("Preview selection is isolated from the official prediction population.")

catalog.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "prediction_hash",
)

# %% [markdown]
# <a id="build-the-baseline-strategy-grid"></a>
#
# ## 构建基线策略网格
#
# `top_k` 表示每个组合分层中的货币对数量。此账户允许卖空，因此引擎会做多 `top_k` 个、做空 `top_k` 个，并将
# 每一侧限制在投资范围的一半以内，确保两侧不重叠。需要准确说明两点，因为它们都会影响网格的解读：
#
# - 当 `top_k` 小于投资范围的一半时，排序决定持有*哪些*货币对。
# - 当 `top_k` 等于投资范围的一半时，每次再平衡都会持有所有货币对，排序只决定*方向*。此时网格变化的是集中度
#   和多空方向暴露，而非持仓成员。
#
# `top_k` 大于投资范围一半时，无法表达半数取值所不能表达的内容：引擎会将其限制到相同组合分层，因此它会以不同
# 身份登记完全相同的权重序列。系统会拒绝这种网格设置，而不允许其中包含重复项。

# %%
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
max_sleeve = n_assets // 2

jobs = []
for label in sorted(catalog.get_column("label").unique()):
    selected = catalog.filter(pl.col("label") == label)
    top_k_values = [TOP_K] if TOP_K else get_top_k_values_for(CASE_STUDY_ID, label, n_assets)
    duplicates = sorted({value for value in top_k_values if value > max_sleeve})
    if duplicates:
        raise RuntimeError(
            f"top_k {duplicates} exceed the {max_sleeve}-pair sleeve ceiling for a long-short "
            f"account on {n_assets} pairs; the engine would clamp them to {max_sleeve} and register "
            "a duplicate weight series under a distinct identity"
        )
    for top_k in top_k_values:
        jobs.append(
            {
                "label": label,
                "top_k": top_k,
                "predictions": selected,
                "expected": selected.height,
            }
        )

pl.DataFrame(
    [
        {"label": job["label"], "top_k": job["top_k"], "prediction_sets": job["expected"]}
        for job in jobs
    ]
)

# %% [markdown]
# <a id="freeze-the-expected-baseline-population"></a>
#
# ## 冻结预期基线总体
#
# 规划阶段会解析每个回测身份，但不运行或写入回测。正式运行会在第一个成员开始执行前冻结完整的预期集合，因此
# 失败成员仍然可见。
#
# 可见性正是这样设计的目的，另一种做法也值得明确说明。若搜索只收集已完成的回测，就会发布一个成员取决于哪些
# 运行恰好成功的基线。失败并非与测量对象无关：产生退化得分的配置，或预测过于稀疏、无法填满组合分层的配置，
# 更可能失败并被静默排除。剩下的基线看起来就会优于生成它的整个搜索，而且输出中不会记录任何成员曾被删除。
# 预先声明预期集合后，静默的结果改善会变为一个拒绝发布的不完整总体。

# %% tags=["results"]
planned_hashes = []
for job in jobs:
    plan = plan_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        chapter="16",
    )
    if len(plan.members) != job["expected"]:
        raise RuntimeError("a baseline plan omitted a selected prediction")
    planned_hashes.extend(plan.expected_hashes)

if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned baseline jobs collapse to the same backtest identity")

baseline_population = None
if not include_preview:
    baselines_name = research_name(CASE_STUDY_ID, "equal-weight-baselines", scope=POPULATION_NAME)
    baseline_population = OfficialPopulation.create(
        study,
        name=baselines_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=baselines_name, declared=SUPERSEDES_EQUAL_WEIGHT_BASELINES
        ),
    )
    print(f"Frozen expected baseline population: {baseline_population.hash}")
else:
    print("Preview backtests remain outside official populations and selection.")

# %% [markdown]
# <a id="run-every-catalog-row-through-the-fx-engine-then-validate-what-was-frozen"></a>
#
# ## 将每个目录行交给外汇引擎运行，再验证已冻结的总体
#
# 每个选中行都会生成一次独立回测。循环不会捕获异常后继续：任何一个成员失败都会使预先声明的总体不完整，
# 并停止发布。
#
# 填充总体和验证总体在同一单元格中完成，因为二者是一个整体：预期集合在第一个成员运行前就已记录，
# 而只有 `require_complete` 能将其从声明转为已发布结果。只有每个已规划模型、检查点和组合规模都完成后，
# 验证才能通过。

# %% tags=["results"]
# 若不分别计数，全部重新计算的搜索与一次也未重算的搜索会打印相同摘要。`run_backtests` 会直接返回已登记且完整的
# 身份，而不重新运行；这既使重跑成本可承受，也意味着单看成员数量无法判断本次运行是否实际完成了工作。
#
# 运行器已记录每个成员的处理方式，并在 `execution.diagnostics` 中以 `status` 标记为 "reused" 或 "completed"。
# 若改为与已登记哈希比较，两个方向都会出错：已登记但不完整的回测也在该集合中，会被重新计算，却被报告为复用；
# 预览重跑读取的表默认排除预览行，于是所有被复用的成员都会被报告为新计算。
run_status: list[str] = []
backtests = []
for job in jobs:
    execution = run_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        chapter="16",
    )
    if len(execution.results) != job["expected"]:
        raise RuntimeError("a baseline member disappeared during execution")
    backtests.extend(execution.results)
    run_status.extend(entry["status"] for entry in execution.diagnostics)

expected_count = sum(job["expected"] for job in jobs)
if len(backtests) != expected_count:
    raise RuntimeError(f"expected {expected_count} baseline runs, found {len(backtests)}")
if {result.hash for result in backtests} != set(planned_hashes):
    raise RuntimeError("completed baseline identities differ from the frozen plan")
if any(not result.complete for result in backtests):
    raise RuntimeError("the baseline population contains an incomplete backtest")

backtest_rows = pl.DataFrame(
    [
        {
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
            "complete": result.complete,
        }
        for result in backtests
    ]
)
if set(backtest_rows.get_column("stage")) != {"signal"}:
    raise RuntimeError("equal-weight baseline runs must register with stage='signal'")

served = run_status.count("reused")
print(
    f"Equal-weight baselines: {reuse_disclosure(len(backtests) - served, served)}, "
    f"{len(backtests)} in the population"
)

if not include_preview:
    if baseline_population is None:
        raise RuntimeError("the canonical baseline population was not frozen before execution")
    baseline_population.require_complete()
    print(f"Official equal-weight population: {baseline_population.hash}")

backtest_rows

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 基线会评估每个完整模型配置和检查点，因此总体规模为配置数乘以检查点数再乘以组合规模数。后续比较所基于的
#   试验次数就是这一乘积。
# - 等权隔离了排序本身的贡献。它是投资组合配置、风险和成本阶段各自的衡量参照，因此必须先于这些阶段计算。
# - 目录行直接传入现有外汇回测引擎。
# - 不可变的总体成员使缺失或失败的任务清晰可见。失败与测量对象相关，因此只发布成功成员的搜索会夸大自身表现。
# - 这些行带有 `stage='signal'`。它们是基线回测；该存储值命名的是被改变的组成部分，而非回测之前的阶段。
#
# 此处的 Sharpe 比率是单段历史上的验证数值；大网格中的最佳值偏高，部分原因也在于网格很大。本阶段无法区分某配置
# 是一直排名良好，还是只曾有一次排名良好。留出集正是用于区分这两种情况，并会在最后针对整个候选集合而非仅针对
# 领先者使用一次。

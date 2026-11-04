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
# <a id="sp-500-options-holdout-backtest"></a>
#
# # 标普 500 期权：留出期回测
#
# **第 20 章——样本外评估**
#
# [`16_holdout_predictions`](16_holdout_predictions.ipynb) 使用留出期开始前的历史数据重新拟合所选配置，并生成该窗口上的预测。本 notebook 使用这些预测生成跨式组合头寸，沿用本案例研究其余部分确定的集中度、配置器、入场日程、对冲规则和成本假设，并登记回测结果。
#
# 此处不作任何选择。预测、配置器、集中度、每周入场日程、delta 对冲阈值和每条期权腿的收费均由前序 notebook 固定；本 notebook 唯一决定的是原样应用它们。这就是整个设计原则：留出期结果的价值取决于观察它之后是否没有作出任何决策；此处每留下一个可调参数，都会带来一次决策。
#
# 此处会打印验证结果作比较，但不作解读。验证期数值是整个扫描排序的最大值；留出期数值则是在单一年份中的一次度量。二者差距能说明什么，由 [`18_strategy_analysis`](18_strategy_analysis.ipynb) 负责分析并给出区间。
#
# **前置条件：** [`16_holdout_predictions`](16_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。不作选择，也不进行超出打印一对结果之外的比较。

# %%
"""标普 500 期权：留出期回测。"""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import supersedes_for_run
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.sp500_options.research_workflow import (
    open_study,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.backtest_presets import strategy_view
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 本次运行要替代的留出期总体代际。总体在其名称下不可变，因此成员发生变化的重跑必须指明要替代哪一代；拒绝信息会打印当前哈希。只有注册表从未使用过的名称才应留空。每当 `16_holdout_predictions` 重新拟合不同配置时，该代际就会改变；上游修正会导致这种变化——本 notebook 之前完全没有声明该字段，因此首次此类修正发生时，它无法登记刚刚运行完的回测。
SUPERSEDES_HOLDOUT_POPULATION: str = ""

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY = CASE_DIR / "run_log" / "registry.db"

# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 配置及其在留出期上生成的预测
#
# 所选配置的解析方式与 [`15_costs`](15_costs.ipynb) 和 [`16_holdout_predictions`](16_holdout_predictions.ipynb) 相同，因此三者通过构造保证运行的是同一配置，而非依赖彼此复制的哈希值。
#
# 与该配置对应的留出期预测集通过推导确定，而非搜索获得。重新推导留出期训练规格，会复现第 16 个 notebook 登记的训练身份——该推导是确定性的，且身份涵盖其全部内容——因此会根据该身份及所选配置的检查点查找预测集。若搜索留出期预测集，就只能猜测哪一组属于此配置；而该注册表曾包含实际上并未经过重拟合的留出期预测集。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
LABEL = carrier["label"]
validation_prediction_record = study.results.open(carrier["val_prediction_hash"]).registry_record()

holdout_spec = build_holdout_training_spec(
    study,
    study.results.open(carrier["training_hash"]).spec(),
    timeline=(
        pl.read_parquet(study.root / "labels" / f"{LABEL}.parquet")
        .get_column("timestamp")
        .unique()
        .sort()
        .to_list()
    ),
    case_study=CASE_STUDY_ID,
)
holdout_training_hash = training_hash_from_spec(holdout_spec)

with sqlite3.connect(str(REGISTRY)) as conn:
    match = conn.execute(
        """
        SELECT prediction_hash FROM prediction_sets
        WHERE split = 'holdout' AND training_hash = ?
          AND checkpoint_kind IS ? AND checkpoint_value IS ?
        """,
        (
            holdout_training_hash,
            validation_prediction_record["checkpoint_kind"],
            validation_prediction_record["checkpoint_value"],
        ),
    ).fetchone()
if match is None:
    raise RuntimeError(
        f"No holdout prediction set for training {holdout_training_hash}. Run "
        "16_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-the-request-and-what-may-run-on-the-window"></a>
#
# ## 2. 回测请求及其可在该窗口运行的内容
#
# 策略直接取自所选配置的已登记规格，并重新指向留出期预测集。`signal` 包含入场日程、流动性股票池筛选和集中度；`allocation` 包含头寸规模。此处不重新输入这些字段，因此重建扫描后，本 notebook 不会仍运行上季度的策略。
#
# **该窗口只对应一次回测。** 第 16 个 notebook 的保护针对模型——训练身份和检查点——无法检测此处的变化：更改配置器、集中度或成本水平，都会使用相同的留出预测产生不同结果。两项检查会强制执行这一限制，并分别发现不同错误。下方检查会拒绝使用其他预测集进行的留出阶段回测，因为那相当于在该窗口评估第二个*配置*。本次运行发布的官方总体会拒绝对同一预测集运行第二种*策略*：同名总体已存在但成员列表不同，而 `create` 若未获知要替换哪一代，就不会覆盖它；本 notebook 不会声明替换对象。
#
# 两项检查都会直接拒绝，而不会提供替换开关。删除已被查看的结果并不能让人忘记它，删除行也不会消除它所引入的选择偏差。

# %%
with sqlite3.connect(str(REGISTRY)) as conn:
    foreign_holdout_backtests = [
        backtest_hash
        for (backtest_hash,) in conn.execute(
            """
            SELECT b.backtest_hash FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            WHERE p.split = 'holdout' AND b.prediction_hash != ?
            ORDER BY b.backtest_hash
            """,
            (HOLDOUT_PREDICTION_HASH,),
        ).fetchall()
    ]
if foreign_holdout_backtests:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(foreign_holdout_backtests)
        + ". This run has not started. Same rule as 16_holdout_predictions: discarding the "
        "earlier result would not undo having observed it, so there is no switch here. Leave "
        "the selection where it was, or retire the earlier evaluation through the registry's "
        "lifecycle."
    )

carrier_strategy = strategy_view(json.loads(carrier["spec_json"]))
SIGNAL = carrier_strategy["signal"]
ALLOCATION = carrier_strategy.get("allocation")
HOLDOUT_POPULATION = f"{CASE_STUDY_ID}-holdout-{LABEL}"
print(f"Signal:     {SIGNAL}")
print(f"Allocation: {ALLOCATION}")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 本次运行通过 `run_official_backtest_requests` 执行，这是验证扫描使用的同一调用；并用 `split="holdout"` 指定价格窗口。特意将窗口设为参数而非另建代码路径：两个窗口的入场日程、delta 对冲和内在价值结算完全相同，只有价格不同；若复制一份专用于留出期的函数，它就可能逐渐偏离所有验证结果所用的函数。
#
# 该调用在此执行的流程与本案例研究其他位置相同：解析预测所对应的卖出跨式组合，在全新解释器中重放解析并在两者不一致时拒绝继续，发布决策制品，在执行前计算回测身份，并以该身份登记运行。
#
# 运行会以 `stage='holdout'` 登记；注册表根据预测集的切分推导此值，而非依赖此处的声明。下方会进行检查而非盲目信任：若推导逻辑不再优先采用预测集切分，整个样本外结果就会归入 `allocation`，导致第 18 个 notebook 找不到任何留出结果；而错误原因却远在两个 notebook 之前。

# %% tags=["results"]
requests = strategy_request_frame(
    [
        {
            "request_name": f"holdout-{carrier['config_name']}",
            "prediction_hash": HOLDOUT_PREDICTION_HASH,
            "label": LABEL,
            "signal": SIGNAL,
            "allocation": ALLOCATION,
            "chapter": "ch20",
        }
    ]
)
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=HOLDOUT_POPULATION,
    split="holdout",
    supersedes=supersedes_for_run(
        study,
        population_name=HOLDOUT_POPULATION,
        declared=SUPERSEDES_HOLDOUT_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
result = execution.results[0]
print(f"Holdout backtest: {result.hash}")
execution.catalog_rows

# %% [markdown]
# 回读已登记的运行结果，而非依据请求描述。已登记策略的视图必须与所选配置一致，否则就是冒用配置名称的另一种策略——此处会根据 `signal` 和 `allocation` 重建规格，填入的再平衡频率和成本水平来自 `setup.yaml`；因此，该比较可确认这些字段的填入方式与验证阶段相同。

# %% tags=["results"]
with sqlite3.connect(str(REGISTRY)) as conn:
    registered_stage, registered_spec_json = conn.execute(
        "SELECT stage, spec_json FROM backtest_runs WHERE backtest_hash = ?", (result.hash,)
    ).fetchone()
if registered_stage != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage={registered_stage!r} rather than "
        "'holdout'; the split-based inference in registry.store._infer_stage did not take "
        "precedence over this configuration's allocation block"
    )
registered_strategy = strategy_view(json.loads(registered_spec_json))
if registered_strategy != carrier_strategy:
    raise RuntimeError(
        "the holdout backtest did not register the selected configuration's strategy. Configuration: "
        f"{carrier_strategy}. Registered: {registered_strategy}."
    )
print(f"stage={registered_stage}, strategy matches the selected configuration")
print(f"Official population {HOLDOUT_POPULATION}: {execution.population.hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 回测结果
#
# 下方两个数值是同一策略在两个不重叠时期的度量，其差距并非衰减估计。验证期数值是整个扫描排序中的最大值，因此包含了选择效应；留出期数值是单个年度的一次度量，因此包含该窗口的抽样误差。在策略优势真正变化之前，单是这两种影响就足以拉开结果差距；而且该配置的验证 Sharpe 已为负，因此留出期能确认或改变的也是负面结果，而非正面结果。
#
# [`18_strategy_analysis`](18_strategy_analysis.ipynb) 会为它们给出区间并进行配对比较。

# %% tags=["results"]
METRIC_COLUMNS = ("sharpe", "cagr", "max_drawdown", "win_rate", "n_periods")
with sqlite3.connect(str(REGISTRY)) as conn:
    columns = ", ".join(METRIC_COLUMNS)
    carrier_metrics, holdout_metrics = (
        dict(
            zip(
                METRIC_COLUMNS,
                conn.execute(
                    f"SELECT {columns} FROM backtest_metrics WHERE backtest_hash = ?",
                    (backtest_hash,),
                ).fetchone(),
                strict=True,
            )
        )
        for backtest_hash in (carrier["val_backtest_hash"], result.hash)
    )

# 这里打印的是所选配置自身已登记的 Sharpe，而非解析器返回的值。`resolve_solvent_carrier` 报告的是共同支持区间上的数值，即在所有候选都覆盖的时间戳上重新排序；该数值适合用于候选间选择，却不适合与覆盖完整窗口的留出期结果并列比较。两者都会打印，因此不必根据其中一个推断另一个。
#
# 此处刻意不显示 `num_trades`。HTM 批次引擎会在每份跨式组合到期时结算，而非对组合进行再平衡，因此两个运行都不会登记交易次数；打印 0 会被理解为“停止交易”，而非“该引擎不统计交易次数”。
for name, metrics in (("Validation", carrier_metrics), ("Holdout   ", holdout_metrics)):
    print(
        f"{name} over {int(metrics['n_periods']):,} sessions: Sharpe "
        f"{metrics['sharpe']:.3f}, CAGR {metrics['cagr']:.1%}, "
        f"max drawdown {metrics['max_drawdown']:.2%}, win rate {metrics['win_rate']:.0%}"
    )
print(f"  the validation run re-ranked on common support: {carrier['val_sharpe']:.3f}")

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本 notebook 建立了什么，又没有建立什么
#
# 本 notebook 建立了所选配置在一个本案例研究未据以作出选择的时期内的收益序列。这是留出期唯一能提供的结论，而且其价值不如看起来那么大：一年的每周跨式组合批次只包含少数独立观测，数量不足以区分策略优势已经衰减，还是该年度表现普通。
#
# 本 notebook 并未证明该配置就是应带入此处的正确配置。它是在验证期从较大的候选池中选出的；由于取最大值，其结果从构造上就偏乐观。本 notebook 继承了这一候选池，并未对此作出校正。偏差校正由 [`18_strategy_analysis`](18_strategy_analysis.ipynb) 负责。
#
# 使用相同配置重跑本 notebook 无需重新回测，且是幂等的——回测身份不变，注册表会返回已登记的运行结果。若使用不同配置则会被拒绝，原因见第 16 个 notebook。
#
# **下一步：** [`18_strategy_analysis`](18_strategy_analysis.ipynb)。

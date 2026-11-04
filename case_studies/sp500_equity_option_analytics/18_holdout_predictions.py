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
# <a id="sp-500-equityoptions-holdout-predictions"></a>
#
# # 标普 500 股票与期权：留出集预测
#
# 第 14 至 17 章 notebook 中的所有测量都来自验证集。本 notebook 使用 2021 年之前可用的全部历史数据，重新拟合这四个阶段共同选出的单一配置，并预测 2021 年留出集。它只发布预测，不发布其他内容：这些预测作为策略的价值由 [`19_holdout_backtest`](19_holdout_backtest.ipynb) 评估；整个案例研究的结论见 [`20_strategy_analysis`](20_strategy_analysis.ipynb)。
#
# **学习目标**
#
# 1. 根据声明推导留出集重训区间，而不是自行选择，并弄清每个边界来自哪项声明。
# 2. 理解为什么区间起点受特征数据实际覆盖范围限制，而不由日历允许范围决定。
# 3. 将留出集预测集视为对单一配置的测量，而不是多个配置之间的比较。
#
# **书中参考：**第 20 章，第 20.2 节。
#
# **前置条件：**[`17_costs`](17_costs.ipynb)，该 notebook 会对本 notebook 重新拟合的配置进行压力测试。信号在周五收盘后形成，并在下一个可用开盘时执行。当前成分股股票池存在幸存者偏差。

# %% [markdown]
# <a id="the-holdout-is-used-deliberately-not-once"></a>
#
# ### 有意使用留出集，而非只使用一次
#
# 本案例研究的早期版本通过生命周期锁消耗了留出集：该锁只能最终确认一次，之后就会永久读回一个推导错误的结果。对一本书而言，这种取舍并不合适：如果留出集评估的是流程已不再选择的配置，就不构成关于任何对象的样本外证据；而用于阻止重跑的机制，其作用就是保留过时答案。
#
# 因此，本 notebook 可以像其他阶段一样重跑。取代生命周期锁的是：这里的任何选择都不由人工决定。配置按与 `17_costs` 相同的规则从注册表读取；重训区间的每个边界都由 `config/setup.yaml`、验证折集合和特征制品推导。重要的纪律是，选择过程中绝不查看留出窗口；第 14 至 17 章 notebook 只依据验证集排名来落实这一点，留出窗口不应参与选择。
#
# 有一点不会改变，也不可能改变：如果每次查看留出集后都修订选择，那么反复读取的留出集就只是换了名称的验证集。对读者的保护在于，本 notebook 上游的选择可以从注册表复现，因此此处答案发生变化时，可以追溯到选择本身的变化，而非个人偏好。

# %%
"""标普 500 股票与期权：重拟合选中的配置并预测留出集。"""

import hashlib
import sqlite3
from pathlib import Path

import polars as pl

from case_studies.research import open_selection_field, open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import (
    reconstruct_locked_model_request,
    validate_locked_model_run,
)
from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import strategy_view
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import resolve_best_backtest_runs
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    refuse_a_second_look,
    resolve_solvent_carrier,
)

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
# 当留出窗口已有不同配置的重拟合结果时，记录本次运行允许退役哪些预测集。默认值为空；为空时默认拒绝退役。
# 有意按代际填写，而不是使用布尔值：布尔值一旦设定后就会一直保持，之后保护逻辑便形同虚设。
# 指定预测集名称意味着每次覆盖都明确对应一个经查证的窗口；若名称并非注册表中已有的预测集，运行就会失败。
# 此项非空时，第 2.1 节会打印被退役的预测集。
RETIRE_HOLDOUT_GENERATIONS: list[str] = []

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求的参数及其解析结果
#
# 上方参数表示请求值；本 notebook 实际使用的值在此解析，并采用不同名称，因此解析值不会覆盖产生它的请求值。注入的参数优先；否则使用案例研究自身的声明。
#
# 本 notebook 会写入注册表，因此以可写方式打开 study，而非只读读取。`open_study` 激活执行层级，拟合任务才能在其中发布训练运行和预测集；前四个 notebook 使用的只读 `Study.at` 无法做到这一点。
#
# **本次调用之前不会解析任何值。**激活决定本次运行读取和写入哪个案例目录，因此激活前读取的路径、注册表句柄或配置会指向已发布案例研究；激活之后则指向 workspace。下方所有解析值都来自已打开的 study，并会打印所解析的注册表。

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="18_holdout_predictions",
)
CASE_DIR = study.root
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
# 本阶段使用的标签取决于选择结果，因此会在下方解析，而不是在此处解析。`labels.primary` 只是碰巧等于胜出配置的标签：候选集合涵盖所有已声明标签，而选择后的阶段——价格窗口、交易频率稀疏化和收益约定——都必须使用胜出标签作为键。
REQUESTED_LABEL = LABEL
print(f"Case study: {CASE_STUDY_ID}")
print(f"Registry: {REGISTRY_DB}")
# %% [markdown]
# <a id="1-read-the-selection-out-of-the-frozen-candidate-set"></a>
#
# ## 1. 从冻结的候选集合中读取选择结果
#
# 本 notebook 重拟合的配置不是在此选择的，也不是一个参数。[`16_risk_management`](16_risk_management.ipynb) 是最后一个进行排名的阶段，并会将其排名所依据的字段写成不可变候选集合。本 notebook 从该集合中读取验证 Sharpe 最高的配置。
#
# 这个区别比表面看起来更重要。在此处重新推导排名，今天也会得到正确答案；上游发生变化后仍会给出答案——但可能悄然重拟合不同于案例研究已报告选中的配置。冻结集合不会如此。如果它不再反映当前流程，解析会失败并说明原因；应重新运行第 16 章，查看发生了什么。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
# 有冻结集合时读取冻结集合；没有时则实时应用相同的构造方式。
# 第 16 章会通过打开 study 写入冻结集合；若生成目录不是符号链接，canonical regeneration 会拒绝——
# 读者的干净克隆和测试夹具都属于这种情况——因此冻结集合只存在于已发布的 run log 中，其他地方都没有。
# 读取冻结集合是更可靠的路径：它不可变，因此不会随上游变化。重新推导则是在实时应用相同规则，
# 无法察觉已有变化。程序会打印本次运行采用的是哪条路径。
#
# 两条路径都会调用 `open_selection_field`，第 16 章冻结集合时也使用它。过去它们是两份独立实现，结果并不一致：
# 冻结集合涵盖所有已声明标签，而此处备用逻辑只涵盖一个标签，因此读者选中的配置取决于其注册表中是否有
# `candidate_sets` 表。
# 这些说明会打印出来，而不是丢弃，因为第二个元素会说明筛选器移除了什么。对于此注册表，筛选器会从当前生效的 947 个成员中剔除 143 个——
# 所有 `deep_learning` 拟合和所有 `pca` 拟合——因为它们覆盖的横截面少于各自特征面板所提供的范围。只取 `[0]` 会应用筛选器并基于幸存项发布留出集选择，却不说明哪些候选项从未进入竞争。
# `14_backtest`、`19_holdout_backtest` 和 `20_strategy_analysis` 都会打印这些说明。
MEMBERS_IN_FORCE, _population_notes = prediction_members_in_force(study)
for _note in _population_notes:
    print(_note)
FIELD = open_selection_field(
    study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=MEMBERS_IN_FORCE,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source
# 候选集合规定可从哪些回测中选择；resolver 负责决定选哪一个，传入的是该集合而非整个注册表。`SelectionField.selected` 即
# `CandidateSet.best_validation_sharpe`：它依据存储的 Sharpe 列排名，并以哈希打破平局；除此之外不作处理——不重新按每个候选定价所用的时间戳排名，不限制标签或股票池，也不拒绝净值降至零的运行。
# 本案例的候选集合中有一个 conformal 配置器，它在预热期不交易并将收益记为零，因此两种排名使用的样本不同：在此注册表中，它们选中同一回测，但存储值为 2.6087，按共同交易时段计算则为 2.6329。
# `20_strategy_analysis` 使用相同解析方式，因此三个 notebook 描述的是同一配置。
CARRIER = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(FIELD_HASHES))
SELECTED = study.results.open(CARRIER["val_backtest_hash"])
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members, resolver picks {SELECTED.hash}, "
    f"stored-Sharpe pick {FIELD.selected.hash}"
)

# 选择后的阶段使用胜出配置所属的标签，而非案例研究的主要标签。注入 LABEL 表示请求运行另一个标签；它必须与已选标签一致，否则留出集重拟合会使用选择结果未指定的约定。
HOLDOUT_LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != HOLDOUT_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {HOLDOUT_LABEL!r}. Running the holdout refit under another "
        "label's contract would report a different strategy from the one selected."
    )
print(f"Label carried by the selection: {HOLDOUT_LABEL}")
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
if SELECTED.execution_tier != "canonical":
    raise RuntimeError(f"the selected validation backtest {SELECTED.hash} is not canonical")

selected_record = SELECTED.registry_record()
selected_prediction = study.results.open(selected_record["prediction_hash"])
validation_training = study.results.open(selected_prediction.registry_record()["training_hash"])
VALIDATION_SPEC = validation_training.spec()
_prediction_record = selected_prediction.registry_record()
CHECKPOINT_KIND = _prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = _prediction_record["checkpoint_value"]

_strategy = strategy_view(SELECTED.spec())
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{VALIDATION_SPEC['family']}/{VALIDATION_SPEC.get('config_name')} with "
    f"{(_strategy.get('allocation') or {}).get('method', 'equal_weight')} allocation, "
    f"top-{(_strategy.get('signal') or {}).get('top_k')}, "
    + (
        f"risk overlay {(_strategy.get('risk') or {}).get('name')}"
        if (_strategy.get("risk") or {}).get("name")
        else "no risk overlay"
    )
)

# %% [markdown]
# <a id="the-artifacts-the-selected-fit-pinned-must-be-the-artifacts-on-disk"></a>
#
# ### 被选中拟合所固定的制品必须与磁盘上的制品一致
#
# 训练身份通过内容哈希固定其输入制品。若候选集合是依据已退役的特征制品冻结的，它仍会解析成功；随后重拟合要到几分钟后才会失败，并报告规格不匹配，而不是文件已过期。此处的检查每个制品只需计算一个哈希，并会指出发生变化的角色。


# %%
def _sha256(path: Path) -> str:
    """训练身份为一个输入文件记录的内容哈希。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


# 有意不区分角色。要把已记录的角色映射回路径，需要调用生成该拟合的模型族所对应的解析器，而本 notebook 承载的是胜出的模型族。无需进行这种映射也能检查一项更弱但充分的条件：拟合所固定的每个哈希，都是磁盘上某个当前制品的哈希。若制品已退役，这项检查就会失败；本检查正是为此存在。
_on_disk = {
    _sha256(_path): _path
    for _pattern in ("features/*.parquet", "labels/*.parquet", "config/setup.yaml")
    for _path in sorted(CASE_DIR.glob(_pattern))
    if _path.is_file()
}
# `feature_artifacts` 在注册表中有两种结构，且目前两种都存在；它们有两处不同。旧记录存储为列表，元素形如 `{"role": ..., "sha256": "sha256:<hex>"}`；
# 新记录则是 role 到 `{"sha256": "<hex>", "size": ...}` 的映射——没有前缀。此案例中前一种有 15 条、后一种有 175 条，因此无法预先知道胜出的拟合携带哪种结构。
# 若将映射当作列表读取，会引发 `TypeError: string indices must be integers`，因为迭代映射得到的是键；若读取时不补回前缀，问题更严重：下方比较会把磁盘上字节完全相同的制品判为已退役。
_artifacts = VALIDATION_SPEC["computation"].get("feature_artifacts") or {}
if isinstance(_artifacts, dict):
    _entries = [{"role": _role, **_value} for _role, _value in _artifacts.items()]
else:
    _entries = list(_artifacts)
_pinned = {
    _entry["role"]: _entry["sha256"]
    if str(_entry["sha256"]).startswith("sha256:")
    else f"sha256:{_entry['sha256']}"
    for _entry in _entries
}
_moved = [
    f"{_role} (pinned {_sha[:19]}...)" for _role, _sha in _pinned.items() if _sha not in _on_disk
]
if _moved:
    raise RuntimeError(
        f"the selected fit {validation_training.hash} pins artifacts that are not among the "
        f"{len(_on_disk)} on disk, so a refit would not be the configuration that was "
        "selected. Re-run the stage that produces them, then 16_risk_management to re-freeze "
        "the candidate set:\n  " + "\n  ".join(_moved)
    )
print(f"All {len(_pinned)} pinned input artifacts match the files on disk")

# %%
pl.DataFrame(
    {
        "field": [
            "candidate set",
            "candidate count",
            "selected validation backtest",
            "family",
            "configuration",
            "label",
            "validation training",
            "validation prediction",
            "checkpoint",
        ],
        "value": [
            FIELD_NAME,
            str(len(FIELD_HASHES)),
            SELECTED.hash,
            str(VALIDATION_SPEC["family"]),
            str(VALIDATION_SPEC.get("config_name") or ""),
            str(VALIDATION_SPEC["label"]),
            validation_training.hash,
            selected_prediction.hash,
            f"{CHECKPOINT_KIND}={CHECKPOINT_VALUE}",
        ],
    }
)

# %% [markdown]
# <a id="2-where-the-retraining-interval-comes-from"></a>
#
# ## 2. 重训区间如何确定
#
# 下方各项都不是在此处选择的。`build_holdout_training_spec` 接收验证集训练规格，并在不同区间上执行相同计算；该区间的四个边界各有其来源：
#
# - **留出窗口**以 `evaluation.holdout_start` 和
#   `evaluation.holdout_end` 为边界，由 `config/setup.yaml` 声明；读取时使用与回测相同的
#   `canonical_window`，因此区间推导与实际切片不会不一致。
# - **训练结束点**位于窗口开始前一个标签缓冲期；按面板自身的日期序列以*观测数*计量。若按日历时间计算，`10D`
#   约为七个交易时段，而非十个；最后一个训练标签的结果就会在留出期内兑现——间隔过短、不易察觉，而且偏差方向会让结果看起来良好。
# - **训练起点**取验证折中最早的起点，也就是该配置可能拥有的最长历史；但还会受特征实际覆盖范围的下界约束。这个下界值得仔细核对，下一单元格会将其打印出来。
#
# 拟合验证集配置所用的折集合按时间从新到旧排列，因此其*第一个*条目对应最晚的起点。若取第一个条目，留出集得到的将是最短历史，而非最长历史。

# %%
OBSERVATIONS = (
    pl.read_parquet(study.root / "labels" / f"{VALIDATION_SPEC['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
HOLDOUT_SPEC = build_holdout_training_spec(
    study, VALIDATION_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY_ID
)
HOLDOUT_TRAINING_HASH = training_hash_from_spec(HOLDOUT_SPEC)

# 窗口只评估一次。`refuse_a_second_look` 会将现有登记结果按该窗口分为三类，任何一类非空都会拒绝；只要选中的配置未变，重放就是幂等的，因为推导过程确定，且训练身份覆盖了该过程，所以会得到相同身份，三个类别也都为空。
#
# 这项检查值得运行，是因为留出集已使用后，回测仍会继续登记。它们无需改变排名第一的配置；只要排名不变，本次重放就是幂等的。若没有这项检查，一旦排名发生变化，就没有任何机制阻止再次评估。
RETIRED_GENERATIONS = refuse_a_second_look(
    holdout_generations_to_retire(
        CASE_DIR,
        this_generation=(HOLDOUT_TRAINING_HASH, (CHECKPOINT_KIND, CHECKPOINT_VALUE)),
    ),
    # 这里使用 `.get`，与第 227 行的摘要相同：缺少该键的规格必须到达保护逻辑，
    # 并依据注册表内容被拒绝，而不是在检查运行前崩溃。
    this_configuration=str(VALIDATION_SPEC.get("config_name")),
    this_training_hash=HOLDOUT_TRAINING_HASH,
    checkpoint=(CHECKPOINT_KIND, CHECKPOINT_VALUE),
    retiring=RETIRE_HOLDOUT_GENERATIONS,
)
if RETIRED_GENERATIONS:
    # 在此打印，而不是只留在启动行中：注册表会显示此窗口被评估了两次，notebook 也必须显示相同情况，否则读者只会看到其中一次。
    print(
        "This run retired an earlier evaluation of the holdout window, named at launch:\n"
        + "\n".join(
            f"  {row['prediction_hash']}  {row['config_name']}  training {row['training_hash']}"
            for row in RETIRED_GENERATIONS
        )
        + "\nThe window has now been measured more than once, and the registry carries both."
    )

holdout_cv = HOLDOUT_SPEC["computation"]["cv"]
holdout_fold = holdout_cv["folds"][0]
cv_request = holdout_cv["request"]

validation_folds = VALIDATION_SPEC["computation"]["cv"]["folds"]
pl.DataFrame(
    {
        "boundary": ["train_start", "train_end", "holdout_start", "holdout_end"],
        "value": [
            holdout_fold["train_start"][:10],
            holdout_fold["train_end"][:10],
            holdout_fold["val_start"][:10],
            holdout_fold["val_end"][:10],
        ],
        "derived from": [
            "earliest validation fold start, bounded by the feature artifact",
            f"{cv_request['label_buffer']} "
            f"({cv_request['label_buffer_steps']} observations) before the window opens",
            "evaluation.holdout_start in config/setup.yaml",
            "evaluation.holdout_end in config/setup.yaml",
        ],
    }
)

# %% [markdown]
# <a id="why-the-training-start-is-not-simply-the-earliest-date-available"></a>
#
# ### 为什么训练起点不能简单取最早可用日期
#
# “可用的全部历史”是对特征而言的，不是对日历而言的。本配置读取的基于模型的特征按折使用滚动窗口生成，因此在留出期所对应的折之前，完全没有特征历史——数据列存在，但值均为 null。在这些日期上拟合，会让估计器使用每个验证折中都已完整填充的行进行训练；这就不再是当时排名的那个配置。
#
# 模型族提供其特征起始位置，区间推导则取两个边界中较晚者。若需要执行这一截断，会将它记录在规格中，而不是静默应用，因为它会改变区间，读者必须能够看到这一变化。

# %%
earliest_validation_start = min(str(fold["train_start"])[:10] for fold in validation_folds)
# 这里要转换类型，而非直接比较：标签 parquet 将交易时段日期存为 `date`，推导出的
# 边界则是 ISO 字符串；两者直接使用 `<` 比较会报错，而不会自动转换。
observation_dates = pl.Series("timestamp", OBSERVATIONS).cast(pl.Date)
if "train_start_floor" in cv_request:
    _unclamped = pl.Series([earliest_validation_start]).str.to_date().item()
    _clamped = pl.Series([holdout_fold["train_start"][:10]]).str.to_date().item()
    _lost = int(((observation_dates >= _unclamped) & (observation_dates < _clamped)).sum())
    print(
        f"Calendar would allow {earliest_validation_start}; the feature artifact starts "
        f"{cv_request['train_start_floor'][:10]}, so the fit begins there and "
        f"{_lost} observation(s) the features do not cover are excluded"
    )
else:
    print(
        f"No feature floor applies: the fit begins at {earliest_validation_start}, the earliest "
        "start across the validation folds"
    )
print(
    f"Holdout training identity {HOLDOUT_TRAINING_HASH}, distinct from the validation fit "
    f"{validation_training.hash} because the interval differs"
)

# %% [markdown]
# <a id="3-refit-and-predict"></a>
#
# ## 3. 重拟合并预测
#
# 重拟合只发布选中的检查点，不发布其他检查点。若模型训练安排写出十个检查点，就会留下十组留出集预测供后续 notebook 选择；在留出集上从中选择，正是本窗口要防止的事情。
#
# 若重跑推导出相同规格，就会解析已登记的结果，而不是重新拟合。这是缓存，不是封存：若上方的选择改变，身份也会随之改变，本 notebook 便会重新拟合。两条路径都会验证拟合状态，因为复用的预测是早先进程留在磁盘上的状态；注册表行本身是被检查的对象，而非证明材料。
#
# <a id="what-a-second-holdout-lineage-would-mean-and-why-nothing-here-prevents-one"></a>
#
# ### 第二条留出谱系意味着什么，以及为什么这里不阻止它
#
# 留出窗口若只读取一次，且选择是在未查看它的情况下作出的，则结果属于样本外。若第一次读取后根据结果修订选择，再次读取同一窗口就不再是样本外——它只是变成多绕几步的验证集，本 notebook 再谨慎也无法修复这一点。
#
# 旧设计在此设置并消耗一个授权锁，使第二次读取不可能发生。但它在没人希望的方向上失效了：错误的留出结果也会被永久固定。若发现拟合使用了已被取代的训练身份，修复就需要重新训练，而锁禁止重训；于是案例研究只能继续发布自己明知已过时的结果。
#
# 因此，本 notebook 可以重复运行；纪律应放在真正能发挥作用的地方：选择在上游由
# [`16_risk_management`](16_risk_management.ipynb) 冻结，并从该集合读取，而非在此选择。下方计数会让第二条谱系可见，而不是使其不可能出现。若读者看到该标签对应多于一个留出训练身份，就说明窗口不止读取过一次，应相应降低对样本外结论的信任。页面将证据交给读者，由读者作出判断，而不是由锁替读者决定。
#
# 这也是被取代谱系仍保留在注册表中的原因。删除它们只会抹去警告，并不能恢复任何东西：窗口仍然已经被读取过，而唯一记录这一事实的证据却会消失。注册表中某个标签有三次留出拟合，真实记录了该窗口发生过什么；这比页面看起来整洁更重要。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    _lineages = db.execute(
        "SELECT DISTINCT p.training_hash FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) "
        "WHERE p.split = 'holdout' AND t.label = ?",
        (VALIDATION_SPEC["label"],),
    ).fetchall()
HOLDOUT_LINEAGES = {row[0] for row in _lineages} | {HOLDOUT_TRAINING_HASH}
if len(HOLDOUT_LINEAGES) == 1:
    print(f"One holdout training identity for {VALIDATION_SPEC['label']}: this one")
else:
    print(
        f"{len(HOLDOUT_LINEAGES)} holdout training identities exist for "
        f"{VALIDATION_SPEC['label']}: {', '.join(sorted(HOLDOUT_LINEAGES))}. The 2021 window has "
        "been fitted against more than one selection. Every result below is therefore a "
        "second-or-later read of a window that has already been seen, and none of them is a "
        "clean out-of-sample number. Report it as what it is, and do not delete the other "
        "lineages to make this message go away - they are the only record that the window was "
        "read more than once."
    )

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing = db.execute(
        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = 'holdout'",
        (HOLDOUT_TRAINING_HASH,),
    ).fetchall()
if len(existing) > 1:
    raise RuntimeError(
        f"{HOLDOUT_TRAINING_HASH} carries {len(existing)} holdout prediction sets; a holdout fit "
        "publishes exactly the selected checkpoint, so this registry has rows from an older rule"
    )

    # 无论是否需要执行重拟合，都会在两条路径上重新构造。复用的预测是早先进程留下的持久状态；仅因注册表有一行记录就接受它，会跳过唯一值得保留的检查：磁盘上的权重是否由该规格生成。运行器会复用完整身份而不重新拟合，因此这里的成本是一次解析，而非一次训练运行。
request = reconstruct_locked_model_request(
    study,
    HOLDOUT_SPEC,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
if model_run.training.hash != HOLDOUT_TRAINING_HASH:
    raise RuntimeError(
        f"the refit produced training {model_run.training.hash}, not the derived identity "
        f"{HOLDOUT_TRAINING_HASH}"
    )
if len(model_run.predictions) != 1:
    raise RuntimeError(
        f"the refit published {len(model_run.predictions)} prediction sets; the holdout fit "
        "must publish exactly the selected checkpoint"
    )
HOLDOUT_PREDICTION = model_run.predictions[0]
FITTED_NOW = not existing
FITTED_STATE_DIGEST = validate_locked_model_run(request, model_run)
if not FITTED_STATE_DIGEST:
    raise RuntimeError("the holdout model produced no fitted-state digest")
if existing and existing[0][0] != HOLDOUT_PREDICTION.hash:
    raise RuntimeError(
        f"holdout prediction {existing[0][0]} was already registered for training "
        f"{HOLDOUT_TRAINING_HASH}, but this run resolved {HOLDOUT_PREDICTION.hash}"
    )
print(
    f"Holdout prediction {HOLDOUT_PREDICTION.hash} "
    + ("fitted and registered" if FITTED_NOW else "reused")
    + f"; fitted state {FITTED_STATE_DIGEST[:12]}"
)

holdout_record = HOLDOUT_PREDICTION.registry_record()
if holdout_record["training_hash"] != HOLDOUT_TRAINING_HASH:
    raise RuntimeError("the holdout prediction does not belong to the derived training identity")
if holdout_record["split"] != "holdout":
    raise RuntimeError(f"the refit published a {holdout_record['split']!r} prediction set")
if (holdout_record["checkpoint_kind"], holdout_record["checkpoint_value"]) != (
    CHECKPOINT_KIND,
    CHECKPOINT_VALUE,
):
    raise RuntimeError(
        "the holdout prediction is at a different checkpoint from the one selection was made on"
    )
if not HOLDOUT_PREDICTION.complete:
    raise RuntimeError("the holdout prediction set is registered but incomplete")

# %% [markdown]
# <a id="4-what-was-produced"></a>
#
# ## 4. 产出了什么
#
# 对这些预测进行回测前，有两点值得先看：预测是否覆盖其所声称的窗口，以及估计器的排序在样本外是否仍然成立。后者不是策略结果——它没有说明组合能赚多少；即使配置保持了信息系数，在考虑集中度、换手和成本后仍可能亏损。`19_holdout_backtest` 衡量的正是策略结果。

# %%
predictions = HOLDOUT_PREDICTION.load()
print(
    f"{predictions.height:,} rows, {predictions['symbol'].n_unique()} symbols, "
    f"{predictions['timestamp'].n_unique()} sessions from "
    f"{predictions['timestamp'].min()} to {predictions['timestamp'].max()}"
)

with sqlite3.connect(REGISTRY_DB) as db:
    coverage = db.execute(
        "SELECT n_expected, n_actual, n_missing, n_extra, n_null, status "
        "FROM prediction_coverage WHERE prediction_hash = ?",
        (HOLDOUT_PREDICTION.hash,),
    ).fetchone()
if coverage is None:
    raise RuntimeError("the holdout prediction registered no coverage record")
n_expected, n_actual, n_missing, n_extra, n_null, coverage_status = coverage
if coverage_status != "complete" or n_missing or n_extra:
    raise RuntimeError(
        f"holdout coverage is {coverage_status!r}: {n_missing} missing, {n_extra} extra "
        f"against {n_expected:,} expected keys"
    )
print(
    f"Coverage {coverage_status}: {n_actual:,} of {n_expected:,} expected keys, "
    f"{n_null:,} null prediction(s)"
)

# %% [markdown]
# 信息系数是预测值与已实现标签之间的秩相关。将同一配置的留出集 IC 与验证集图表并列阅读，可以看出信号是否衰减以及衰减幅度；但不能据此单独断言任一数值的意义。配置依据验证集回测 Sharpe 选择，而非信息系数（`reference/CASE_STUDY_PIPELINE.md` 第 5 节）；因此，下方验证集行显示的是入选配置的 IC，而非筛选时排名所依据的指标。它仍然偏乐观，因为该配置是搜索中的最大值。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    ic_rows = db.execute(
        "SELECT prediction_hash, ic_mean, ic_t, n_folds FROM prediction_metrics "
        "WHERE prediction_hash IN (?, ?)",
        (HOLDOUT_PREDICTION.hash, selected_prediction.hash),
    ).fetchall()
ic_by_hash = {row[0]: row[1:] for row in ic_rows}
_holdout_ic = ic_by_hash.get(HOLDOUT_PREDICTION.hash)
_validation_ic = ic_by_hash.get(selected_prediction.hash)
if _holdout_ic is None:
    raise RuntimeError("the holdout prediction registered no information coefficient")

split_table = pl.DataFrame(
    {
        "split": ["validation (selected configuration)", "holdout (2021)"],
        "prediction": [selected_prediction.hash, HOLDOUT_PREDICTION.hash],
        "ic_mean": [
            None if _validation_ic is None else _validation_ic[0],
            _holdout_ic[0],
        ],
        "ic_t": [
            None if _validation_ic is None else _validation_ic[1],
            _holdout_ic[1],
        ],
        "folds": [
            None if _validation_ic is None else _validation_ic[2],
            _holdout_ic[2],
        ],
    }
)
split_table

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 此处重新拟合的配置由第 14 至 17 章 notebook 仅依据验证集选出。本 notebook 会从注册表读取该选择结果，而不是由人告知选中了哪个配置。
# 2. 重训区间的每个边界都有对应声明：窗口取自 `config/setup.yaml`，间隔取自标签自身的缓冲期并按观测数计，起点取自验证折集合但不能早于特征实际覆盖范围。
# 3. 留出集拟合与验证集拟合在构造上属于不同的训练运行——区间不同，计算就不同——因此二者共享配置，而非同一身份。
# 4. 只发布选中的检查点。若留出集上有十个检查点可供选择，那就是一个验证集。
# 5. 信息系数不是策略结果。这个信号是否值得交易，由下一个 notebook 而非本 notebook 来检验。
#
# **下一步：**[`19_holdout_backtest`](19_holdout_backtest.ipynb) 会对这些预测运行选中的策略规格；配置器、集中度和风险叠加规则都保持不变。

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
# <a id="us-equities-panel-predicting-a-week-ahead-instead-of-five-days-ahead"></a>
#
# # 美国股票面板：预测一周后的收益，而非按五个交易日步长预测
#
# 本笔记本之前的三个序列模型笔记本——[`09_dl_nlinear`](09_dl_nlinear.ipynb)、[`10_dl_lstm`](10_dl_lstm.ipynb) 和 [`11_dl_tsmixer`](11_dl_tsmixer.ipynb)，其中最后一个仅提供给读者而未运行——都读取一段日频行窗口，并预测五个交易日后的收益。这是一个**多步预测**问题：预测值跨越了模型所读取网格上的五个时间步。本笔记本改变的是网格，而非模型；它要检验仅这一改变是否有用。
#
# **在周五采样后，同一标签就成为一步预测。** `fwd_ret_5d` 是未来五个*交易日*的收益；完整交易周恰好有五个交易日，因此在只保留周五的网格上，每行标签大致落在下一行。标签本身没有改变，改变的是它跨越模型自身网格的步数。由此产生两个方向相反的影响。一步目标避免了多步预测中误差累积、预测逐渐变得模糊的问题，预期这会有所帮助；另一方面，五天取样一天会丢弃五分之四的行，在更小样本上拟合序列模型会更弱。值得进行这项实验，因为两种影响谁更大并不明显。
#
# **这里比较同一任务的两种建模形式。** 两者都读取某只股票最近 12 个周度特征向量构成的**回看窗口**——约三个月——并在相同日期、相同预测周期上评分。
#
# - **直接回归**将窗口作为固定长度的输入，模型输出一个收益数值。`lstm_h64` 是两层循环网络，逐周读取窗口并向前传递隐藏状态；`nlinear` 先减去窗口最后一个值作归一化，再用单个线性映射处理窗口。两者都不知道输出是其某个输入未来的取值。
# - **一步预测**把标签本身看作时间序列，预测尚未观测到的下一个值。Darts 库中的 `NBEATSModel` 逐块拟合信号，再把剩余部分交给下一块。每个周五标记的 `fwd_ret_5d` 要到下周五才能确定，因此将它在目标序列中向后移两个观测位置。模型一次输出两步预测，第二步便对应决策周五所标记的收益。
#
# 因此，这项比较是在适用的频率下，用两种形式表达同一个预测任务。若在日频网格上比较，条件就不成立：N-BEATS 被要求预测五天时，会将自己的输出连续反馈五次。
#
# **读者应带走的是这种重新表述任务的方式，而不是本面板上的数值。** 周度网格是否有帮助，取决于面板覆盖的历史长度和信号衰减速度；不同市场在这两方面都可能不同。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明一步预测与多步预测的区别，以及为何这是采样网格的属性而非标签的属性。
# - 说明将日频面板降采样为周频的两项代价，并指出更长的历史能缓解哪一项。
# - 区分直接回归与一步预测这两种预测形式，并说明各自对输入和输出关系作了什么假设。
# - 解释走步式折为何必须从标签文件解析，而不是在笔记本中手写；手写窗口可能会越过什么边界。
# - 说明训练身份必须涵盖哪些内容，运行才可跳过已完成配置；若特征集未包含在身份中会发生什么。
#
# **教材对应内容**：第 13 章第 13.9 节。表 13.5 报告本笔记本生成的结果。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，且 [`02_labels`](02_labels.ipynb) 已写出 `fwd_ret_5d`。
#
# **写出内容**：每个配置写出一条训练运行和一套验证预测，存放在 `run_log/registry.db` 与 `run_log/training/` 下。这些预测位于周五网格上，有意**不纳入规范回测池**；[`16_backtest`](16_backtest.ipynb) 排序的是每个交易日都有评分的日频模型，若让周五序列与它们在同一标签下竞争，双方使用的决策日期集合不同，比较的就不只是模型差异。

# %%
"""周频序列模型：直接回归与一步预测的比较。"""

# %%
import gc
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
from IPython.display import display

from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.deep_learning import run_dl_cv
from case_studies.utils.registry import (
    load_prediction_metrics,
    load_prediction_sets,
    load_training_runs,
)
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.modeling import (
    RANDOM_SEED,
    build_modeling_input_lineage,
    load_configs,
    reduce_to_top_entities,
    seed_everything,
)
from utils.paths import get_case_study_dir
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_palette,
    show_with_alt,
)

# %% [markdown]
# <a id="the-values-a-run-can-be-given"></a>
#
# ## 运行可提供的参数
#
# 各参数的作用如下：
#
# - **`LOOKBACK`** 表示模型预测前读取多少个周度观测值。12 个观测值约为三个月，足以涵盖一个季度的动量；同时股票只需有 12 周历史即可产生第一个训练窗口。
# - **`N_EPOCHS`** 是模型对训练行遍历的轮数。这里使用 50 轮，而非日频笔记本中的更长计划，因为周五网格只有五分之一的行，每轮也只有五分之一的梯度更新。
# - **`MAX_FOLDS`** 取案例研究走步式折中的指定数量，均匀分布，并始终包含最早与最近的折。这里使用 4 折而非全部 16 折：本笔记本要拟合四个序列模型，且它检验的任务重述会在整个样本跨度上体现，而不是依赖折的密集程度。
# - **`MAX_TRAIN_SEQUENCES`** 限制每折贡献的回看窗口数。对三千只股票的面板，设置上限可限制每折内存；由于周频网格本来就会产生更少的窗口，这里的上限低于日频笔记本。
# - **`BATCH_SIZE`** 表示每次梯度更新平均使用多少个窗口。它影响速度和每次更新的噪声，不影响模型能够表示什么。
# - **`MAX_SYMBOLS`** 限制股票池，保留行数最多的股票。默认值 0 表示全部保留。
# - **`FORCE_RETRAIN`** 会丢弃已拟合状态，并重新拟合注册表中已有完整结果的配置。除非下方的训练身份发生注册表无法识别的变化，否则应保持关闭。

# %%
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_5d"
NOTEBOOK = "12_dl_weekly"

MAX_TRAIN_SEQUENCES = 200_000
# 标签向前看的交易日数决定周五网格是否成为一步预测。此处从
# 标签自身的名称读取，而非手工填写，避免更换预测周期后该值未同步。
LABEL_HORIZON_SESSIONS = int(PRIMARY_LABEL.rsplit("_", 1)[1].rstrip("d"))

# %% tags=["parameters"]
BATCH_SIZE = 2048
LOOKBACK = 12
MAX_SYMBOLS = 0
FORCE_RETRAIN = False
PREDICTION_SPLIT = "validation"
N_EPOCHS = 50
MAX_FOLDS = 4

# %%
seed_everything(RANDOM_SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SAVE_ROOT = CASE_DIR / "run_log" / "training" / "deep_learning" / NOTEBOOK
PYTORCH_SAVE_DIR = SAVE_ROOT / "pytorch"
DARTS_SAVE_DIR = SAVE_ROOT / "darts"
if FORCE_RETRAIN and SAVE_ROOT.exists():
    shutil.rmtree(SAVE_ROOT)
PYTORCH_SAVE_DIR.mkdir(parents=True, exist_ok=True)
DARTS_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="subsampling-the-panel-to-a-friday-grid"></a>
#
# ## 将面板降采样到周五网格
#
# 日频特征和标签都会降采样到周五，因此 `fwd_ret_5d` 成为一步预测目标：每行窗口所对应的标签日期大致就是下一行的日期。
#
# **窗口大多而非完全不重叠，原因在于标签的定义。** `02_labels` 将 `fwd_ret_5d` 解析为向前五个*交易日*。完整交易周恰好有五个交易日，因此某个周五的窗口会在下一个周五结束。遇到市场假日的一周只有四个交易日，因此第五个交易日落在该周五之后的周一，窗口会与下一次观测重叠一个交易日。下方单元会根据标签文件自身的交易日索引统计各种情形的频率，而不是按此处写定的日期计算；重叠率取决于交易所日历，因此会随时间跨度变化。
#
# 重叠通常为一个交易日，但也不总是如此：若一周有一个休市日，第五个交易日会被推到下一个周五之后的周一；若所跨区间有两个休市日，还可能推得更远。输出的分布会显示具体相差多远，值得查看而非预先假定，因为重叠长度决定了它引入的依赖程度。
#
# 这里描述重叠而不将其移除，因为能够精确消除重叠的替代方法——每隔五个交易日采样——会在不同星期几之间漂移，形成交易者不会采用的节奏。周五网格对应交易者实际持有的一周，其代价就是上面统计的重叠。
#
# 代价是：在下方所报周数比例中，重叠窗口会引入机械性的自相关。这个比例足够小，不会破坏一步预测形式；但也足够大，不能把窗口描述为彼此不重叠。
#
# 即使没有这种重叠，也不会因此获得独立性。收益波动会聚集，横截面股票还共享市场因子，因此不重叠采样移除的是构造本身造成的相关性，而不是数据本身的依赖性。
#
# 下方单元会统计各种情形出现的频率。每个周五窗口在该周五之后第五个交易日结束，关键是该交易日相对于下次观测落在何处。距离为零表示恰好对齐；正值表示重叠相应数量的交易日；负值表示窗口在下一个周五之前结束，这会发生在该周五本身是假日、标签文件中没有该日行时。这里报告完整分布而非单一计数，因为重叠的长度决定了它引入的依赖程度。交易日索引来自标签文件，因此这是对本笔记本所读取数据的描述。

# %% tags=["results"]
_sessions = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .collect()
    .get_column("timestamp")
    .to_list()
)
_position = {session: index for index, session in enumerate(_sessions)}
_fridays = [session for session in _sessions if session.weekday() == 4]
_gaps: dict[int, int] = {}
for _this_friday, _next_friday in zip(_fridays, _fridays[1:]):
    _close_index = _position[_this_friday] + LABEL_HORIZON_SESSIONS
    if _close_index >= len(_sessions):
        continue
    _gap = _close_index - _position[_next_friday]
    _gaps[_gap] = _gaps.get(_gap, 0) + 1
_pairs = sum(_gaps.values())
_exact = _gaps.get(0, 0)
_after = sum(count for gap, count in _gaps.items() if gap > 0)
_before = sum(count for gap, count in _gaps.items() if gap < 0)
print(
    f"{_sessions[0]} to {_sessions[-1]}, {len(_sessions):,} sessions, {_pairs:,} consecutive "
    "Friday pairs:"
)
print(f"  {_exact:,} ({_exact / _pairs:.1%}) close exactly on the next Friday")
print(f"  {_after:,} ({_after / _pairs:.1%}) close after it, overlapping the next observation")
print(f"  {_before:,} ({_before / _pairs:.1%}) close before it, the next Friday carrying no row")
print("  distance in sessions from the close to the next Friday, and how often:")
for _gap in sorted(_gaps):
    print(f"    {_gap:+d}: {_gaps[_gap]:,}")

# %% [markdown]
# 三个 Parquet 文件会在连接之前先筛选到周五，因为在此面板上，完整日频连接会超出内存。
#
# **`model_based.parquet` 仅以 `(symbol, timestamp)` 为键。** 其中每项估计都由重估计划而非折约束，因此无论哪个折读取，某个股票-交易日都只对应一个值，连接不会扩增行数。这两项都通过断言检查而不只是默认成立：若有重复键，每个周度观测就会按重复行数被扩增，序列构造器将找不到可组成的折；直到后面几个单元才会报出“No valid folds created”，离导致错误的连接很远。
#
# **时序特征列在 `feature_names` 中命名。** `prepare_fold_sequence_stores` 会据此构造 `use_cols`；若此处连接的某列没有列在其中，之后该列会被再次丢弃，模型就会悄然只使用金融特征进行训练。
#
# **缩小股票池时，按行数最多选择股票，行数相同则按名称打破平局。** 序列模型需要历史；若一只股票在某折中途上市，就无法为该折贡献完整的回看窗口。案例研究中所有缩小规模的笔记本都采用此规则，因此此处缩小运行选出的股票池会与其他笔记本相同。

# %%
print("Loading weekly features...")
weekly_filter = pl.col("timestamp").dt.weekday() == 5

feat = (
    pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
print(f"  Weekly financial features: {feat.shape[0]:,} rows, {feat.shape[1]} cols")

mb = (
    pl.scan_parquet(CASE_DIR / "features" / "model_based.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
print(f"  Weekly model-based features: {mb.shape[0]:,} rows, {mb.shape[1]} cols")

assert mb.select("symbol", "timestamp").is_duplicated().sum() == 0, (
    "model_based.parquet repeats a symbol and timestamp; the sequence builder would see "
    "duplicate dates per symbol and create no folds"
)
assert "fold" not in mb.columns, (
    "model_based.parquet carries a fold column, which this stage has no key to read it by: "
    "a stock-session is expected to carry one value"
)

feat_cols = [c for c in feat.columns if c not in ("symbol", "timestamp")]
temporal_feature_names = [c for c in mb.columns if c not in ("symbol", "timestamp")]
temporal_by_fold = None
features = feat.join(mb, on=["symbol", "timestamp"], how="left")
feature_names = feat_cols + temporal_feature_names
print(
    f"  Base features: {features.shape[0]:,} rows, {len(feat_cols)} financial "
    f"+ {len(temporal_feature_names)} temporal = {len(feature_names)} features"
)

labels = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
print(f"  Weekly labels: {labels.shape[0]:,} rows")

dataset = features.join(labels, on=["symbol", "timestamp"], how="inner")
del feat, mb, features, labels
gc.collect()

if MAX_SYMBOLS > 0:
    dataset = reduce_to_top_entities(dataset, "symbol", MAX_SYMBOLS)
    print(f"  Filtered to {MAX_SYMBOLS} symbols: {dataset.shape[0]:,} rows")

# 转换为 pandas（流程预期输入 pandas）
n_symbols = dataset["symbol"].n_unique()
print(f"  Weekly (Friday): {dataset.shape[0]:,} rows, {n_symbols} symbols")
dataset_pd = dataset.to_pandas()
dataset_pd["timestamp"] = pd.to_datetime(dataset_pd["timestamp"])
del dataset
gc.collect()

# %% [markdown]
# <a id="the-walk-forward-folds-this-run-is-scored-on"></a>
#
# ## 本次运行所评估的走步式折
#
# 这些折属于案例研究本身，通过 `modeling_fold_boundaries` 从标签文件解析；[`04_model_based_features`](04_model_based_features.ipynb) 和 `load_modeling_dataset` 也使用该调用解析，因此此处的折 *k* 在所有阶段都指同一折。`MAX_FOLDS` 会从序列中均匀选取折数，并始终包含最早和最近的折；本笔记本只拟合四个序列模型，且使用周频网格，因此取全部 16 折的成本是所需比较的四倍。
#
# 折应从标签文件解析，而不应在此手写。手写窗口会再次声明折设计，可能与其他阶段读取的设计不一致，也可能越过留出期而无人察觉。根据标签文件推导窗口则不会有此问题；下方断言会验证这一点，而非只靠文字说明。

# %%
SETUP = load_setup_config(CASE_STUDY_ID)
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
HOLDOUT_START = pd.Timestamp(str(SETUP["evaluation"]["holdout_start"]))

canonical = sorted(
    modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL), key=lambda f: f["val_start"]
)
chosen = sorted(
    {round(i) for i in np.linspace(0, len(canonical) - 1, min(MAX_FOLDS, len(canonical)))}
)
splits = [
    {
        "fold": canonical[i]["fold"],
        "train_start": pd.Timestamp(canonical[i]["train_start"]),
        "train_end": pd.Timestamp(canonical[i]["train_end"]),
        "val_start": pd.Timestamp(canonical[i]["val_start"]),
        "val_end": pd.Timestamp(canonical[i]["val_end"]),
    }
    for i in chosen
]

for split in splits:
    assert split["val_end"] < HOLDOUT_START, (
        f"fold {split['fold']} is scored through {split['val_end'].date()}, inside the holdout "
        f"opening {HOLDOUT_START.date()}"
    )

print(f"CV splits: {len(splits)} of the case study's {len(canonical)} folds, evenly spaced")
for s in splits:
    n_train = dataset_pd[
        (dataset_pd["timestamp"] >= s["train_start"]) & (dataset_pd["timestamp"] <= s["train_end"])
    ].shape[0]
    n_val = dataset_pd[
        (dataset_pd["timestamp"] >= s["val_start"]) & (dataset_pd["timestamp"] <= s["val_end"])
    ].shape[0]
    print(
        f"  Fold {s['fold']}: trained on {s['train_start'].date()} to {s['train_end'].date()} "
        f"({n_train:,} weekly rows), scored over {s['val_start'].date()} to "
        f"{s['val_end'].date()} ({n_val:,})"
    )

# %% [markdown]
# <a id="the-identity-these-runs-register-under"></a>
#
# ## 训练运行所登记的身份
#
# `run_dl_cv` 会跳过训练哈希已标记为完成的配置，因此哈希覆盖哪些输入，决定了重跑时能够发现哪些变化。若没有输入血缘，哈希会涵盖模型族、配置、标签、折数、训练轮数和特征*名称*；若第 04 阶段按不同的估计计划重新生成产物，每列名称仍会保持不变。更新后的特征值就不会传入模型，笔记本反而会用它们报告上次运行的结果；在干净注册表中所有内容都会重新训练，因此这种问题不容易被发现。
#
# `build_modeling_input_lineage` 使用的载荷与同类笔记本中 `load_modeling_dataset` 构建的载荷相同。它会对本笔记本读取的三个 Parquet 文件以及运行所用的折窗口计算摘要，因此产物或窗口一旦变化，训练身份也会变化。

# %%
INPUT_LINEAGE = build_modeling_input_lineage(
    artifacts={
        "financial": CASE_DIR / "features" / "financial.parquet",
        "model_based": CASE_DIR / "features" / "model_based.parquet",
        "label": CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet",
    },
    feature_names=feature_names,
    splits=splits,
    label_buffer=LABEL_BUFFER,
    task_type="regression",
    eval_label_col=None,
    max_symbols=MAX_SYMBOLS,
    symbols=None,
)
print(f"Input lineage fingerprint {INPUT_LINEAGE['fingerprint'][:12]} over")
for name, record in INPUT_LINEAGE["artifacts"].items():
    print(f"  {name}: {record['sha256'][:12]}, {record['size'] / 1e9:.2f} GB")

# %% [markdown]
# <a id="the-direct-regression-arm"></a>
#
# ## 直接回归方案
#
# 两个配置都读取相同的 12 周窗口，并输出一个收益预测值。它们都不知道该输出是其某个输入未来时点的取值。`lstm_h64` 逐周处理窗口，同时传递概括此前信息的隐藏状态；`nlinear` 逐列处理特征：减去每列的最后一个值作归一化，用线性层将 12 周映射成一个数值，再把最后一个值加回去，因此各特征独立概括；最后再用线性层将这些单特征数值合成为预测值。减去再还原是对输入列的归一化，不是对输出的处理。
#
# 模型输出用于在某个交易日的股票之间进行排序，而不是作为可信的收益预测值，因此下方采用秩相关评分。
#
# 这两种架构分别来自 [`09_dl_nlinear`](09_dl_nlinear.ipynb) 和 [`10_dl_lstm`](10_dl_lstm.ipynb)，这里只是在周频计划下运行：回看长度由 60 个日频观测改为 12 个周频观测，训练轮次由 100 轮改为 50 轮。预设仍沿用日频模型的名称，因为架构相同；但注册表会将二者分开——回看长度、轮次数和输入血缘都包含在训练身份中，因此周频 `lstm_h64` 与日频版本会登记为不同记录。

# %%
pytorch_configs = []
for name, arch in [("lstm_h64", "lstm"), ("nlinear", "nlinear")]:
    cfg = {
        "config_name": name,
        "family": "deep_learning",
        "library": "pytorch",
        "n_epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval": 5,
        "params": {
            "architecture": arch,
            "lookback": LOOKBACK,
            "dropout": 0.1,
        },
    }
    if arch == "lstm":
        cfg["params"]["hidden_size"] = 64
        cfg["params"]["n_layers"] = 2
    pytorch_configs.append(cfg)

print(f"Running {len(pytorch_configs)} PyTorch configs on {device}...")

# %%
pytorch_result = run_dl_cv(
    dataset_pd,
    splits,
    configs=pytorch_configs,
    n_features=len(feature_names),
    feature_names=feature_names,
    temporal_by_fold=temporal_by_fold,
    temporal_keys=["symbol", "timestamp"],
    temporal_feature_names=temporal_feature_names,
    label_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    device=device,
    save_dir=PYTORCH_SAVE_DIR,
    max_train_sequences=MAX_TRAIN_SEQUENCES,
    register=True,
    force_retrain=FORCE_RETRAIN,
    prediction_split=PREDICTION_SPLIT,
    # 特征集必须纳入训练身份，而不能只在训练调用时传入。若某次运行的训练哈希已在注册表中标记为完成，重跑就会跳过它。
    # 因此，训练哈希未覆盖的任何变化
    # 在重跑时都无法被发现。
    identity_params={"feature_names": feature_names},
    input_data_spec=INPUT_LINEAGE,
    case_study=CASE_STUDY_ID,
    notebook=NOTEBOOK,
)

# %%
print("\nDirect regression, highest-IC checkpoint per configuration:")
print(f"  configuration: {pytorch_result['best_config_name']}")
print(f"  epoch: {pytorch_result['best_epoch']}")
print(f"  mean validation IC: {pytorch_result['best_ic']:.4f}")

# %% [markdown]
# <a id="the-forecasting-arm"></a>
#
# ## 一步预测方案
#
# `NBEATSModel` 把目标当作时间序列并预测接下来的值。每个块拟合一部分信号，再把剩余部分交给下一块，最后将各块的拟合结果相加。
#
# **目标序列把每个周五的标签向后移两个观测位置。** 周五标记的 `fwd_ret_5d` 要到下周五才能确定。若将收益放回原来的周五，决策时就会读到尚未实现的值。`darts_target: lagged_label` 延后放入标签，因此在任一决策周五，目标序列中最新的值是前一个周五已经确定的收益。`darts_output_chunk_length: 2` 要求模型输出两步，第二步对应这个决策周五起算的收益。特征作为历史协变量单独输入，可以读到决策周五当天；延后的只是目标历史。
#
# **两步预测在一次前向传播中完成。** 在日频网格上用输出长度为一的模型预测五步，需要将输出反馈给模型四次，每次都会带入前一步的误差。此处两个预测值一次输出，周频建模由此避免了这种递归误差累积。
#
# 两种方案使用相同的行、相同的预测周期和相同的回看窗口，因此差异只来自建模形式。

# %%
# 读取案例已声明的配置。
# 目标模式、预测长度和决策频率共同决定预测序列怎样与标签对齐。
# 直接使用配置可确保本 Notebook 与案例的其他调用方采用同一定义。
NBEATS_CONFIG_NAME = "nbeats_weekly"
_declared = {
    cfg["config_name"]: cfg for cfg in load_configs(CASE_STUDY_ID, PRIMARY_LABEL, "deep_learning")
}
if NBEATS_CONFIG_NAME not in _declared:
    raise ValueError(
        f"{NBEATS_CONFIG_NAME!r} is not declared under deep_learning in "
        f"config/training/{PRIMARY_LABEL}.yaml; declared: {sorted(_declared)}"
    )
_preset = _declared[NBEATS_CONFIG_NAME]
darts_configs = [
    {
        **_preset,
        # Notebook 参数只覆盖本次运行的设置。
        # 架构、目标模式、预测长度、采样频率和块形状均沿用预设。
        "n_epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval": 5,
        "params": {
            **_preset["params"],
            "lookback": LOOKBACK,
            "darts_input_chunk_length": LOOKBACK,
        },
    }
]
print(
    f"{NBEATS_CONFIG_NAME}: {darts_configs[0]['library']} "
    f"{darts_configs[0]['params']['architecture']}, target "
    f"{darts_configs[0]['params']['darts_target']}, forecast "
    f"{darts_configs[0]['params']['darts_output_chunk_length']} steps on a "
    f"{darts_configs[0]['params']['decision_cadence']} grid"
)

print(f"Running DARTS N-BEATS (weekly one-step forecasting) on {device}...")

# %%
darts_result = run_dl_cv(
    dataset_pd,
    splits,
    configs=darts_configs,
    n_features=len(feature_names),
    feature_names=feature_names,
    temporal_by_fold=temporal_by_fold,
    temporal_keys=["symbol", "timestamp"],
    temporal_feature_names=temporal_feature_names,
    label_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    device=device,
    save_dir=DARTS_SAVE_DIR,
    max_train_sequences=MAX_TRAIN_SEQUENCES,
    register=True,
    force_retrain=FORCE_RETRAIN,
    # 特征集必须纳入训练身份，而不能只在训练调用时传入。若某次运行的训练哈希已在注册表中标记为完成，重跑就会跳过它。
    # 因此，训练哈希未覆盖的任何变化
    # 在重跑时都无法被发现。
    identity_params={"feature_names": feature_names},
    input_data_spec=INPUT_LINEAGE,
    case_study=CASE_STUDY_ID,
    notebook=NOTEBOOK,
    prediction_split=PREDICTION_SPLIT,
)

# %%
print("\nOne-step forecasting, highest-IC checkpoint:")
print(f"  epoch: {darts_result['best_epoch']}")
print(f"  mean validation IC: {darts_result['best_ic']:.4f}")

# %% [markdown]
# <a id="what-more-training-does-to-each-formulation"></a>
#
# ### 各种建模形式随训练推进的变化
#
# 每条曲线对应一个配置，追踪其样本外信息系数随训练轮次的变化。这正是本笔记本设置检查点维度的目的；只看训练结束时的一个数值无法呈现这一变化。
#
# 曲线先升后降，说明存在一个内部最优点：模型起初仍在学习，之后开始以牺牲验证折表现为代价拟合训练窗口。若曲线只在零附近无趋势地波动，说明模型从一开始就没有可学到的规律，其最高点只是噪声偶然达到峰值的位置。两种情形都会产生看起来不错的最大值，因此应读曲线，而非只看最大值。
#
# 三条曲线将两个直接回归配置和一步预测配置放在一起，因为这里要检验的是建模形式。它们何时分开，以及训练推进后分离是否加剧，才能说明任务重述是否带来了变化。

# %%
curves = pl.concat(
    [
        frame.select("config", "epoch", "ic_mean")
        for frame in (
            pytorch_result.get("all_learning_curves"),
            darts_result.get("all_learning_curves"),
        )
        if frame is not None and frame.height > 0
    ],
    how="vertical",
).sort("config", "epoch")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
config_names = curves.get_column("config").unique(maintain_order=True).to_list()
# `ml4t_palette` 返回指定数量的颜色列表，因此只调用一次，再按索引取用。
palette = ml4t_palette(len(config_names), categorical=True)
for index, config_name in enumerate(config_names):
    series = curves.filter(pl.col("config") == config_name)
    ax.plot(
        series.get_column("epoch").to_list(),
        series.get_column("ic_mean").to_list(),
        lw=1.4,
        color=palette[index],
        label=config_name,
    )
ax.axhline(0.0, color=COLORS["neutral"], ls="--", lw=1.0)
ax.set_xlabel("Training epochs")
ax.set_ylabel("Mean validation IC")
ax.legend(frameon=False, fontsize=7)
add_message_title(
    ax,
    "Mean validation IC against training epoch, weekly models",
    subtitle="Out-of-sample information coefficient against training epoch, one line per model",
)
# 替代文本应读取图表中的数量，而不是预先断言图形形状；
# 若将曲线描述为有转折而实际并非如此，就会被数据推翻。
_peaks = (
    curves.group_by("config")
    .agg(
        peak_epoch=pl.col("epoch").sort_by("ic_mean", descending=True).first(),
        last_epoch=pl.col("epoch").max(),
        first_epoch=pl.col("epoch").min(),
    )
    .with_columns(
        interior=pl.col("peak_epoch").is_between(
            pl.col("first_epoch"), pl.col("last_epoch"), closed="none"
        )
    )
)
_n_interior = int(_peaks.get_column("interior").sum())
show_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epoch, one line per "
    "weekly configuration, with a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} configurations reach their highest information "
    "coefficient at an epoch that is neither the first nor the last, which is what an interior "
    "optimum looks like.",
)

# %% [markdown]
# <a id="reading-the-summary-table"></a>
#
# ## 阅读汇总表
#
# **表中的每个数值都是最大值。** 每次拟合都会在十个检查点上评分，下方每行展示该配置的最佳检查点结果——日频笔记本拒绝将这种结果作为单一数值报告，正是因为十次取最大值会高于其中任一次，不论模型是否学到了任何东西。上方曲线展示了最大值从何而来，也是更可靠的观察对象：看表格可以知道配置达到的最高值；看曲线才能判断这个最高值是否有意义。
#
# 下面有两种比较，它们回答不同问题。
#
# **在周频网格内**，直接回归与一步预测的比较正是本笔记本要做的：行、预测周期和回看窗口都相同，只是把预测写成了两种不同形式。但表格无法定论。两边的每一行都是该配置十个检查点中的最大值；即使两边采用相同操作，偏差也不会自动抵消。最大值高出其下方真实水平多少，取决于这十个数值的波动程度与相互相关程度；循环模型、标准化窗口上的线性映射和预测模块堆叠，在这两方面都没有理由相同。因此，此处的排序不能证明某种建模形式本身有效。要确定这一点，需要在相同决策日期上配对比较两种形式，并为差值计算区间；这正是 `15_model_analysis` 为日频模型族所做的事，而本笔记本没有计算这项结果。
#
# **与日频模型族比较**则有两重限制。日频模型每天评分，周频模型仅在周五评分，因此二者使用不同的决策日期集合；此外，下方日频图展示验证期均值，而此处展示的是检查点最大值，统计量并不相同。因此，两组数值之差首先反映的是实验设置不同，而不只是模型不同；这也是这些预测不进入规范回测池的原因。
#
# **能够泛化的是重新表述任务的方式。** 周频网格是否有帮助，取决于面板覆盖多少历史以及信号衰减有多快。读者将这一方法用于自己的数据时，应预期两项代价之间的权衡会有所不同。

# %%
print("\n" + "=" * 60)
print("Weekly sequence models: validation IC by formulation")
print("=" * 60)

# 收集深度学习结果
all_results = []
for r in pytorch_result["grid_results"]:
    all_results.append(
        {
            "model": r["config_name"],
            "approach": "direct regression",
            "ic": r["best_ic"],
            "epoch": r["best_epoch"],
        }
    )
all_results.append(
    {
        "model": f"{NBEATS_CONFIG_NAME} (DARTS)",
        "approach": "1-step forecasting",
        "ic": darts_result["best_ic"],
        "epoch": darts_result["best_epoch"],
    }
)

results_df = pl.DataFrame(all_results).sort("ic", descending=True).rename({"ic": "best_ic"})
display(results_df)

# 日频模型族通过注册表自身的访问接口读取。此处需要的三个表
# 正是 `load_training_runs`、`load_prediction_sets` 和 `load_prediction_metrics` 返回的结果，
# `ic_mean_daily` 即指标表中已保存的平均值。

# %%
daily_runs = [
    frame
    for family in ("linear", "gbm", "tabular_dl")
    if (frame := load_training_runs(CASE_STUDY_ID, family=family, label=PRIMARY_LABEL)).height
]
if daily_runs:
    runs = pl.concat(daily_runs, how="vertical_relaxed")
    sets = load_prediction_sets(CASE_STUDY_ID, split="validation")
    metrics = load_prediction_metrics(CASE_STUDY_ID)
    if sets.height and metrics.height and "ic_mean_daily" in metrics.columns:
        baselines = (
            runs.select("training_hash", "family", "config_name", "label")
            .join(sets.select("training_hash", "prediction_hash"), on="training_hash", how="inner")
            .join(
                metrics.select("prediction_hash", "ic_mean_daily"),
                on="prediction_hash",
                how="inner",
            )
            .drop_nulls("ic_mean_daily")
            .sort("ic_mean_daily", descending=True)
            .head(5)
            .select("family", "config_name", "label", "ic_mean_daily")
        )
    else:
        baselines = pl.DataFrame()
else:
    baselines = pl.DataFrame()

if baselines.height:
    print("\nDaily families on the same label, mean validation IC over the period:")
    display(baselines)
else:
    # 直接说明比较结果，而不是跳过。上方段落承诺展示该比较；若单元格
    # 在日频模型族尚未登记时什么也不显示，
    # 读者就会寻找一张本来不会出现的表格。
    print(
        "\nNo daily linear, gbm or tabular_dl runs are registered for "
        f"{PRIMARY_LABEL} in this run log, so the second comparison above has nothing to make. "
        "Run 06_linear, 07_gbm and 08_tabular_dl first."
    )

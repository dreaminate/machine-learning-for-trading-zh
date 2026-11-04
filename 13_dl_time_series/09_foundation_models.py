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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="time-series-foundation-models-applied-to-a-panel-they-never-saw"></a>
#
# # 将时间序列基础模型用于未见过的面板
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本节此前的所有模型都在该 ETF 面板上拟合。**时间序列基础模型**则在规模庞大且主要为非金融数据的语料上预训练，再不经过任何拟合就直接预测一条新序列——这是曾经改变语言和视觉领域的迁移学习思路在数值序列上的应用。
#
# 这里以零样本模式运行两个模型：**Chronos**（Amazon）将序列量化为 token，再使用 T5 编码器—解码器处理；**TinyTimeMixer**（IBM Granite）则是小型混合架构，属于 `06_tsmixer` 构建的模型家族。它们与两个在该面板上拟合的模型——LSTM 和惩罚线性映射——进行比较。四个模型读取完全相同的输入，即一个特征列中的 `CONTEXT_LENGTH` 天数据。
# - 因此，输入保持不变；不同之处在于模型是否在此处拟合，以及它被要求输出什么。
#
# **这项比较实际在问什么。** 零样本模型预测的是上下文序列本身未来 `PREDICTION_LENGTH` 步的数值，并将整条预测路径的均值用作基金排序分数。标签则是未来 `LABEL_HORIZON` 个交易时段的收益率，两个预测期限并未绑定。因此，这项实验检验的是零样本预测能否有效地为资产排序，而非能否校准地预测标签；这也是下方结果表有意将零样本行的 MSE 留空、只报告秩 IC 的原因。
#
# **学习目标**：
# - 不经过拟合直接运行预训练预测器，并准确说明输入内容和输出结果。
# - 说明用一个量的预测与另一个量的标签进行秩 IC 比较，能够或不能够证明什么。
# - 列出限制本结果的设计选择——单一特征、第一代模型、固定预测期限、仅零样本模式——并将这些限制与 notebook 引用的已发表发现区分开来。
#
# **主要参考文献**：
# - Rahimikia 等（2025）：在金融序列上进行零样本时间序列基础模型研究。
# - DELPHYNE（Ding 等，2025）：金融预训练数据带来的负迁移。
# - Rasul 等（2024），Lag-Llama：概率预测。
#
# **书中对应内容**：第 13 章第 13.6 节（替代架构与基础模型）。
#
# **预备条件**：ETF 特征（`case_studies/etfs/`）。

# %%
"""时间序列基础模型：将零样本 Chronos 和 TTM 与任务专用基线进行比较。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from chronos import ChronosPipeline
from dl_sequences import load_dl_dataset, train_model
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

# %% [markdown]
# 下方有三个设置决定比较的内容，而非用于调优模型。
#
# `PREDICTION_LENGTH` 是零样本模型的预测期限。该值保持固定，且有意不与标签预测期限绑定，因为这些模型被用作排序信号，而非标签预测器；下文的设计说明会解释这样做的代价。
#
# `LABEL_HORIZON` 表示从决策日期到标签结果确定之间经过的交易时段数。ETF 案例研究的主标签是该时段长度内的收盘到收盘收益率；数据切分时会剔除距边界不足一个预测期限的所有样本。
#
# 当 Chronos 或 TTM 在*运行时*失败时，`REQUIRE_FOUNDATION_MODELS` 决定如何处理：True 会抛出异常，False 则在结果表中保留一行 null。它不控制依赖未安装的情况——两个程序库都会在模块加载时导入，因此无论此设置如何，它们都必须已经安装。

# %% tags=["parameters"]
SEED = 42
CONTEXT_LENGTH = 60
PREDICTION_LENGTH = 10
LABEL_HORIZON = 21
EPOCHS = 30
BATCH_SIZE = 64
LR = 0.001
INFER_BATCH_SIZE = 1_024
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
MAX_TEST_SAMPLES = None
CHRONOS_NUM_SAMPLES = 10
REQUIRE_FOUNDATION_MODELS = True

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)

print(f"Context length: {CONTEXT_LENGTH}")
print(f"Prediction length: {PREDICTION_LENGTH}")
print(f"Epochs: {EPOCHS}")

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 数据加载
#
# 从案例研究流程中加载 ETF 特征和标签。本 notebook 中的每个模型都读取相同的单变量上下文——一个特征列，长度为 `CONTEXT_LENGTH` 天。此处选择的八列用于判断哪些行完整，并不作为模型输入。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = mds.feature_names[:8]
TARGET_COL = mds.label_col

df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"Target: {TARGET_COL}")
print(f"Rows after dropna: {len(df):,}")
per_date = df.group_by(mds.date_col).len().sort(mds.date_col)
print(
    f"{df[mds.date_col].min()} to {df[mds.date_col].max()}, "
    f"{df[mds.entity_cols[0]].n_unique()} funds; funds per date "
    f"{per_date['len'].min()} to {per_date['len'].max()}, median {per_date['len'].median():.0f}"
)
print(
    f"Label {TARGET_COL}: mean {df[TARGET_COL].mean():+.5f}, "
    f"standard deviation {df[TARGET_COL].std():.5f}"
)

# %% [markdown]
# <a id="prepare-univariate-contexts"></a>
#
# ## 准备单变量上下文
#
# 基础模型要求输入单变量时间序列上下文。我们为每个标的提取第一列特征（通常是收盘收益率），并构造长度为 `CONTEXT_LENGTH` 的滑动窗口。每个窗口与下一时间步的远期收益标签配对。
#
# **关于预测期限与目标对齐的设计说明。** 下方的零样本基线会预测*第一列特征*未来 `PREDICTION_LENGTH` 步的数值，并将预测路径的均值作为方向分数，再将其与 `TARGET_COL` 标签进行横截面比较。所有模型的预测期限均固定为 `PREDICTION_LENGTH = 10`，不一定与标签期限相同；此处使用的 ETF 案例研究标签是多日远期收益。因此，本实验是一个*方向信号探测*，而非对标签本身的校准预测：它检验的是零样本基础模型基于原始历史数值所作的均值预测，在下一次再平衡时能否为资产提供有效排序，以及其排序能否与任务专用基线相当。若将 `PREDICTION_LENGTH` 与标签期限绑定，并明确将预测路径聚合为与标签相同的定义，就能直接依据标签评估基础模型；这一变体留作练习，且会改变下方的数值比较结果。


# %%
def prepare_univariate_contexts(
    df: pl.DataFrame,
    feature_col: str,
    target_col: str,
    context_length: int,
    date_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """为每个标的构造 `feature_col` 滑动窗口上下文，并与 `target_col` 配对。"""
    contexts, targets_list, dates_list, symbols_list = [], [], [], []
# 使用 sorted()，而非仅调用 unique()：polars 不会对 unique() 的结果排序，因此即使随机种子不变，合并后的行顺序以及 LSTM 读取的每个小批次都会在不同运行之间发生变化。
    for symbol in sorted(df.select(symbol_col).unique().to_series().to_list()):
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(date_col)
        if len(sym_df) < context_length + 1:
            continue
        values = sym_df[feature_col].to_numpy().astype(np.float32)
        target_values = sym_df[target_col].to_numpy().astype(np.float32)
        dates = sym_df[date_col].to_numpy()
        for i in range(context_length, len(values)):
            ctx = values[i - context_length : i]
            if not np.isfinite(ctx).all():
                continue
            contexts.append(ctx)
            targets_list.append(target_values[i])
            dates_list.append(dates[i])
            symbols_list.append(symbol)
    return (
        contexts,
        np.array(targets_list, dtype=np.float32),
        np.array(dates_list),
        np.array(symbols_list),
    )


# %%
# 使用第一列特征作为单变量上下文序列
CONTEXT_FEATURE = FEATURE_COLS[0]
print(f"Univariate context feature: {CONTEXT_FEATURE}")

contexts, targets, dates_arr, symbols_arr = prepare_univariate_contexts(
    df,
    CONTEXT_FEATURE,
    TARGET_COL,
    CONTEXT_LENGTH,
    date_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
print(f"Total samples: {len(contexts):,}")

# %% [markdown]
# <a id="temporal-traintest-split"></a>
#
# ## 时间训练/测试切分
#
# 按日期进行 60/20/20 切分，与本节其他内容采用的形式相同，而非 walk-forward 验证：基础模型推理成本较高，且此处比较的是零样本模型与训练模型，并非要对时间稳定性作出结论。
#
# 切分必须依据日期而非行号。这些样本合并了不同资产，因此按位置切片会切开横截面，并将同一天放到边界两侧。
#
# 还需要设置一个间隔。标签是 `LABEL_HORIZON` 个交易时段内的收盘到收盘收益率，因此日期距边界不足该时段数的样本，其结果会在边界另一侧才确定。若不设置间隔，LSTM 就会在验证区间内才确定的目标上拟合，并根据测试区间内才确定的目标进行选择。这些样本都会被剔除。

# %%
unique_dates = np.sort(np.unique(dates_arr))
train_boundary_idx = int(len(unique_dates) * 0.6)
val_boundary_idx = int(len(unique_dates) * 0.8)
train_end_date = unique_dates[train_boundary_idx]
val_end_date = unique_dates[val_boundary_idx]
train_label_cutoff = unique_dates[train_boundary_idx - LABEL_HORIZON]
val_label_cutoff = unique_dates[val_boundary_idx - LABEL_HORIZON]

train_idx = np.where(dates_arr < train_label_cutoff)[0].tolist()
val_idx = np.where((dates_arr >= train_end_date) & (dates_arr < val_label_cutoff))[0].tolist()
test_idx = np.where(dates_arr >= val_end_date)[0].tolist()

# %% [markdown]
# 下方三个样本上限仅用于本地迭代，发布运行会将其设为 `None`。使用前需要理解其影响：索引按标的排序且样本跨资产合并，因此这些上限会保留索引的*最后*若干行。若上限不为 `None`，就会返回任意一组标的，其中可能包含不完整横截面，使逐日 IC 受标的顺序影响。`07_mamba_ssm` 和 `08_cnn_image_encoding` 展示了另一种做法：裁剪到最近的完整日期。

# %%
if MAX_TRAIN_SAMPLES and len(train_idx) > MAX_TRAIN_SAMPLES:
    train_idx = train_idx[-MAX_TRAIN_SAMPLES:]
if MAX_VAL_SAMPLES and len(val_idx) > MAX_VAL_SAMPLES:
    val_idx = val_idx[-MAX_VAL_SAMPLES:]
if MAX_TEST_SAMPLES and len(test_idx) > MAX_TEST_SAMPLES:
    test_idx = test_idx[-MAX_TEST_SAMPLES:]

test_dates = dates_arr[test_idx]
test_symbols = symbols_arr[test_idx]

print(f"Train: {len(train_idx):,}, Val: {len(val_idx):,}, Test: {len(test_idx):,}")
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 横截面 IC 辅助函数
#
# 使用本节各处相同的逐日 Spearman 秩相关系数，使零样本模型与 LSTM 和 Ridge 基线采用相同评分方式。
#
# 若模型在某个日期对所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无法计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 与 null 视为不同值，因此仅调用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者，并随每个得分报告其均值涵盖的日期数——对于可能产生近乎恒定预测的零样本模型，日期覆盖尤其值得关注。


# %%
def cross_sectional_ic_mean(y_true, y_pred, dates, syms):
    """计算有定义日期上的平均横截面 Spearman IC。

    返回均值以及有定义日期数/总日期数。由于 polars 的 `drop_nulls` 会保留 NaN，这里同时过滤 null 和 NaN。
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    mean_ic = float(defined["ic"].mean()) if defined.height else float("nan")
    return {"ic": mean_ic, "n_defined": defined.height, "n_total": ic_per_date.height}


# %% [markdown]
# <a id="chronos-zero-shot-forecasting"></a>
#
# ## Chronos 零样本预测
#
# Chronos（Amazon）通过量化将时间序列转换为离散 token，并使用在多种数据集上预训练的 T5 编码器—解码器架构。我们检验这些预训练表示能否迁移到 ETF 收益率任务。

# %%
CHRONOS_SUCCESS = False
chronos_ic = 0.0
chronos_params = None

try:
    model_size = "small"
    print(f"Loading Chronos-{model_size}...")
    chronos = ChronosPipeline.from_pretrained(
        f"amazon/chronos-t5-{model_size}",
        device_map=str(DEVICE),
        dtype=torch.float32,
    )
    chronos_params = sum(p.numel() for p in chronos.model.parameters())
    print(f"Chronos-{model_size} parameters: {chronos_params:,}")
    contexts_test = [contexts[i] for i in test_idx]
    y_test_chronos = targets[test_idx]
    scores = []
    for i in range(0, len(contexts_test), BATCH_SIZE):
        batch = contexts_test[i : i + BATCH_SIZE]
        batch_tensors = [torch.tensor(c) for c in batch]
        forecast = chronos.predict(
            inputs=batch_tensors,
            prediction_length=PREDICTION_LENGTH,
            num_samples=CHRONOS_NUM_SAMPLES,
        )
        scores.extend(forecast.mean(dim=1).mean(dim=1).cpu().tolist())
    scores = np.array(scores)
    chronos_result = cross_sectional_ic_mean(y_test_chronos, scores, test_dates, test_symbols)
    chronos_ic = chronos_result["ic"]
    CHRONOS_SUCCESS = True
    print(
        f"Chronos IC: {chronos_ic:.4f} "
        f"(defined on {chronos_result['n_defined']} of {chronos_result['n_total']} test dates)"
    )
except Exception as e:
    print(f"Chronos failed: {e}")
    if REQUIRE_FOUNDATION_MODELS:
        raise

# %% [markdown]
# <a id="ttm-tinytimemixer-zero-shot-forecasting"></a>
#
# ## TTM（TinyTimeMixer）零样本预测
#
# IBM Granite 的 TTM 是一种轻量级 MLP-Mixer 架构（100 万至 500 万个参数），专为高效零样本推理设计。它采用上一个 notebook 讨论的 TSMixer 架构，并在大型语料上预训练。

# %%
TTM_SUCCESS = False
ttm_ic = 0.0
ttm_params = None
_ttm_loaded = False

try:
    print("Loading TTM model...")
    ttm = TinyTimeMixerForPrediction.from_pretrained(
        "ibm-granite/granite-timeseries-ttm-v1",
    )
    ttm = ttm.to(DEVICE)
    ttm.eval()
    ttm_context_len = getattr(ttm.config, "context_length", None)
    ttm_pred_len = getattr(ttm.config, "prediction_length", None)
    if ttm_context_len is None or ttm_pred_len is None:
        print(
            "WARNING: TTM config attributes not found (API may have changed); "
            f"falling back to 512/96. Available config keys: "
            f"{sorted(ttm.config.to_dict().keys())}"
        )
    ttm_context_len = ttm_context_len or 512
    ttm_pred_len = ttm_pred_len or 96
    ttm_params = sum(p.numel() for p in ttm.parameters())
    print(f"TTM parameters: {ttm_params:,}")
    print(f"TTM context_length: {ttm_context_len}, prediction_length: {ttm_pred_len}")
    _ttm_loaded = True
except Exception as e:
    print(f"TTM failed: {e}")
    if REQUIRE_FOUNDATION_MODELS:
        raise

# %%
# 在测试集上运行 TTM 推理
if _ttm_loaded:
    try:
        contexts_test = [contexts[i] for i in test_idx]
        y_test_ttm = targets[test_idx]

        scores = []
        for i in range(0, len(contexts_test), BATCH_SIZE):
            batch = contexts_test[i : i + BATCH_SIZE]

# 填充或截断至 TTM 要求的上下文长度
            processed = []
            for ctx in batch:
                if len(ctx) < ttm_context_len:
                    padded = np.zeros(ttm_context_len, dtype=np.float32)
                    padded[-len(ctx) :] = ctx
                    processed.append(padded)
                else:
                    processed.append(ctx[-ttm_context_len:])

            batch_arr = np.array(processed)[:, :, np.newaxis]
            batch_tensor = torch.tensor(batch_arr, dtype=torch.float32).to(DEVICE)

            with torch.no_grad():
                output = ttm(batch_tensor)

            forecast = output.prediction_outputs
            forecast_slice = forecast[:, :PREDICTION_LENGTH, :]
            mean_forecast = forecast_slice.mean(dim=(1, 2))
            scores.extend(mean_forecast.cpu().tolist())

        scores = np.array(scores)
        ttm_result = cross_sectional_ic_mean(y_test_ttm, scores, test_dates, test_symbols)
        ttm_ic = ttm_result["ic"]
        TTM_SUCCESS = True
        print(
            f"TTM IC: {ttm_ic:.4f} "
            f"(defined on {ttm_result['n_defined']} of {ttm_result['n_total']} test dates)"
        )
    except Exception as e:
        print(f"TTM inference failed: {e}")
        if REQUIRE_FOUNDATION_MODELS:
            raise

# %% [markdown]
# <a id="lstm-baseline-task-specific-training"></a>
#
# ## LSTM 基线（针对任务进行训练）
#
# 在此面板上从头训练的小型 LSTM，读取与零样本模型相同的单变量上下文。它为零样本得分提供了比较尺度：数万个权重根据当前数据拟合，与数千万个根据不包含该数据的语料拟合的权重形成对照。与零样本模型不同，LSTM 直接针对标签训练。


# %%
class LSTMRegressor(nn.Module):
    """对单变量上下文窗口进行回归的简单 LSTM。"""

    def __init__(self, input_size: int = 1, hidden_size: int = 32, n_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1]).squeeze(-1)


# %%
# 为 LSTM 准备三维数组：(samples, context_length, 1)
X_train_lstm = np.array([contexts[i] for i in train_idx])[:, :, np.newaxis]
y_train_lstm = targets[train_idx]
X_val_lstm = np.array([contexts[i] for i in val_idx])[:, :, np.newaxis]
y_val_lstm = targets[val_idx]
X_test_lstm = np.array([contexts[i] for i in test_idx])[:, :, np.newaxis]
y_test_lstm = targets[test_idx]

lstm = LSTMRegressor(input_size=1, hidden_size=64, n_layers=2).to(DEVICE)
lstm_params = sum(p.numel() for p in lstm.parameters())
print(f"LSTM parameters: {lstm_params:,}")

history = train_model(
    lstm, X_train_lstm, y_train_lstm, X_val_lstm, y_val_lstm, EPOCHS, LR, BATCH_SIZE, DEVICE
)

# %%
lstm.eval()
with torch.no_grad():
    y_pred_lstm_chunks = []
    for i in range(0, len(X_test_lstm), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test_lstm[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        y_pred_lstm_chunks.append(lstm(X_test_t).cpu().numpy())
    y_pred_lstm = np.concatenate(y_pred_lstm_chunks)

lstm_result = cross_sectional_ic_mean(y_test_lstm, y_pred_lstm, test_dates, test_symbols)
lstm_ic = lstm_result["ic"]
lstm_mse = np.mean((y_pred_lstm - y_test_lstm) ** 2)
print("\nLSTM Test Results:")
print(f"  MSE: {lstm_mse:.6f}")
print(f"  Spearman IC: {lstm_ic:.4f}", end="")
print(f"  (defined on {lstm_result['n_defined']} of {lstm_result['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline"></a>
#
# ## Ridge 基线
#
# 将上下文窗口展平为特征向量并拟合 Ridge 回归，即得到最简单的基线。

# %%
X_train_flat = np.array([contexts[i] for i in train_idx])
y_train_ridge = targets[train_idx]
X_test_flat = np.array([contexts[i] for i in test_idx])
y_test_ridge = targets[test_idx]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train_ridge)
y_pred_ridge = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_pred_ridge - y_test_ridge) ** 2)
ridge_result = cross_sectional_ic_mean(y_test_ridge, y_pred_ridge, test_dates, test_symbols)
ridge_ic = ridge_result["ic"]

print("Ridge Test Results:")
print(f"  MSE: {ridge_mse:.6f}")
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
print(f"  (defined on {ridge_result['n_defined']} of {ridge_result['n_total']} test dates)")

# %% [markdown]
# <a id="results-comparison"></a>
#
# ## 结果比较
#
# 将零样本基础模型与基于领域数据训练的任务专用基线进行比较。


# %% [markdown]
# 下方参数量直接统计内存中的模型对象，而非引用模型卡中的数值，因此反映的是实际使用的模型规模。若零样本模型加载失败，则该行没有可报告的参数量。
#
# 零样本行的 MSE 有意留空。这些模型预测上下文序列未来 `PREDICTION_LENGTH` 步，并将预测路径的均值用作排序分数；若将该路径均值与未来 `LABEL_HORIZON` 个交易时段的收益率计算平方误差，比较的将是两个不同的量。


# %%
def _fmt_params(n):
    return f"{n:,}" if n is not None else "not loaded"


PARAM_COUNTS = {
    "Chronos (Zero-Shot)": _fmt_params(chronos_params),
    "TTM (Zero-Shot)": _fmt_params(ttm_params),
    "LSTM (Task-Specific)": f"{lstm_params:,}",
    "Ridge (Task-Specific)": f"{ridge.coef_.size + 1:,}",
}

rows = []
for name, ic_val, mse_val, model_type, available in [
    (
        "Chronos (Zero-Shot)",
        chronos_ic if CHRONOS_SUCCESS else None,
        None,
        "Foundation",
        CHRONOS_SUCCESS,
    ),
    ("TTM (Zero-Shot)", ttm_ic if TTM_SUCCESS else None, None, "Foundation", TTM_SUCCESS),
    ("LSTM (Task-Specific)", lstm_ic, lstm_mse, "Baseline", True),
    ("Ridge (Task-Specific)", ridge_ic, ridge_mse, "Baseline", True),
]:
    rows.append(
        {
            "Model": name,
            "Type": model_type,
            "Spearman IC": ic_val if available else None,
            "MSE": mse_val,
            "Parameters": PARAM_COUNTS[name],
        }
    )

results_df = pl.DataFrame(rows)
results_df

# %% [markdown]
# **测量了什么，以及该测量代表什么。** 表格为每个模型报告一个数值——一次测试集切分上的平均横截面秩 IC——下方的句子也是根据这些数值计算得出，而非手动填写。零样本行的 MSE 有意留空：这些模型使用固定期限预测上下文序列，而非标签的期限，因此将预测值与标签计算平方误差会比较两个不同的量。
#
# **四项设计选择限制了此处能够得出的结论**，且已发表研究在每项上都采取了不同做法：
#
# - **所有模型只用一个特征。** 四个模型都读取单独一列，因为第一代 Chronos 和 TTM 是单变量模型，基线也使用同一输入。这使输入条件公平，但证据范围较窄：本节其他部分使用八个动量期限构成的面板，而此处没有任何模型使用该面板。
# - **第一代模型。** Chronos-2 和 Moirai-MoE 支持多变量输入和外生协变量；此处均未运行。
# - **仅使用零样本模式。** 上下文学习、参数高效微调和测试时集成也是可用的部署方式，引用的文献报告称这些方式能够缩小性能差距。
# - **预测收益率。** 已发表的负面结果主要集中在收益率预测。波动率和风险价值目标具有更多可迁移结构——趋势、聚集和均值回归——经过微调的模型在这些目标上表现更好。
#
# 因此，严谨的解读应是：这些模型在此配置下无法有效地为 ETF 排序，这与 Rahimikia 等（2025）的发现一致；仅凭一个面板的单特征和一次数据切分，无法支持关于基础模型处理金融数据的一般性结论。


# %%
def _scored(candidates):
    """保留已运行且得分为有限值的（名称，IC）配对。"""
    return [(name, ic) for name, ic, ok in candidates if ok and np.isfinite(ic)]


_zero_shot = _scored([("Chronos", chronos_ic, CHRONOS_SUCCESS), ("TTM", ttm_ic, TTM_SUCCESS)])
_fitted = _scored([("LSTM", lstm_ic, True), ("Ridge", ridge_ic, True)])


def _verdict(zero_shot, fitted):
    """说明两组得分之间的相对位置。"""
    if not zero_shot or not fitted:
        missing = "no zero-shot model" if not zero_shot else "neither fitted model"
        return f"Comparing the groups needs both, and {missing} produced a finite score."
    if min(v for _, v in fitted) > max(v for _, v in zero_shot):
        return "Every model fitted on this panel scores above every zero-shot one."
    if min(v for _, v in zero_shot) > max(v for _, v in fitted):
        return "Every zero-shot model scores above every model fitted on this panel."
    return "The two groups overlap, so neither leads the other outright."


_incomplete = len(_zero_shot) < 2 or len(_fitted) < 2
display(
    Markdown(
        "On this run the zero-shot models score "
        + (", ".join(f"{n} {v:+.4f}" for n, v in _zero_shot) or "nothing that ran")
        + ", and the models fitted on this panel score "
        + (", ".join(f"{n} {v:+.4f}" for n, v in _fitted) or "nothing that ran")
        + ". "
        + _verdict(_zero_shot, _fitted)
        + (" At least one model is missing from that comparison." if _incomplete else "")
        + " The ridge fit is deterministic; the LSTM is GPU-trained with fixed seeds and"
        " its IC moves slightly between runs, so read the separation rather than the"
        " decimals."
    )
)

# %% [markdown]
# <a id="two-figures"></a>
#
# ## 两张图
#
# 第一张图将所有模型的秩 IC 放在同一坐标轴上。第二张图检查得分最高的拟合模型实际输出了什么：绘制预测值与结果值的散点图，并打印二者标准差之比，以此表示预测值覆盖了标签波动范围的多少。

# %%
available_rows = [r for r in rows if r["Spearman IC"] is not None]
model_names = [r["Model"] for r in available_rows]
ics = [r["Spearman IC"] for r in available_rows]
bar_colors = [
    COLORS["blue"] if r["Type"] == "Foundation" else COLORS["amber"] for r in available_rows
]

fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
ax.barh(model_names, ics, color=bar_colors)
ax.set_xlabel("Spearman IC (test)")
ax.axvline(0, color=COLORS["neutral"], linestyle="--", alpha=0.7)
add_message_title(
    ax,
    "Mean cross-sectional Spearman IC by model",
    subtitle="ETF forward returns, one test split (amber = fitted on this panel, navy = zero-shot)",
)
show_with_alt(
    fig,
    "A horizontal bar chart of mean cross-sectional Spearman IC, one bar per model, "
    "with a dashed vertical line at zero. Bars for the models fitted on this panel "
    "are amber and the zero-shot bars are navy.",
)

# %%
sample_n = min(500, len(y_test_lstm))
spread_ratio = float(np.std(y_pred_lstm) / np.std(y_test_lstm))
print(
    f"LSTM prediction spread / outcome spread: {spread_ratio:.3f} "
    f"(standard deviations {np.std(y_pred_lstm):.5f} and {np.std(y_test_lstm):.5f})"
)

fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
ax.scatter(y_test_lstm[:sample_n], y_pred_lstm[:sample_n], alpha=0.3, s=10, color=COLORS["amber"])
ax.set_xlabel("Actual forward return")
ax.set_ylabel("Predicted return")
# 两个坐标轴使用相同尺度。若分别使用不同尺度，斜率为 1 的直线看起来会接近垂直，其余部分本想展示的收缩现象也会无法辨认。
axis_limit = (
    float(max(np.abs(y_test_lstm[:sample_n]).max(), np.abs(y_pred_lstm[:sample_n]).max())) * 1.05
)
ax.set_xlim(-axis_limit, axis_limit)
ax.set_ylim(-axis_limit, axis_limit)
ax.set_aspect("equal")
ax.axline((0, 0), slope=1, color=COLORS["neutral"], linestyle="--", alpha=0.5)
add_message_title(
    ax,
    "LSTM predictions against the outcomes they were predicting",
    subtitle=f"{sample_n} sampled test points, both axes on one scale",
)
show_with_alt(
    fig,
    "A square scatter of predicted return against actual forward return for a sample "
    "of test points, both axes on the same scale, with a dashed diagonal marking where "
    "a perfectly calibrated prediction would lie. The cloud is a narrow horizontal "
    "band: the outcomes span the full width while the predictions occupy a thin strip "
    "near zero, which is the spread ratio printed above.",
)

# %% [markdown]
# <a id="why-zero-shot-fails-on-finance"></a>
#
# ## 零样本模型为何在金融任务上失效
#
# 上述结果与近期文献一致。主要发现如下：
#
# - **$R^2$ 为负**：Rahimikia 等（2025）报告称，Chronos 和 TimesFM 在标普 500 数据上的 $R^2$ 分别为 $-1.37\%$ 和 $-2.80\%$，比预测均值更差。
# - **负迁移**：DELPHYNE 表明，将金融数据加入预训练会*损害*通用基准表现，同时仍无法解决金融任务。
# - **根本原因**：自相关接近零、厚尾、非平稳性以及对抗性动态（已利用的模式会消失），导致金融序列与预训练语料的分布存在根本差异。
# - **预训练语料泄漏**：除常规时间切分外，预训练语料本身也是泄漏渠道——若 TSFM 使用了与评估期间重叠的数据进行训练，零样本结论就会受到影响。
# - **风险预测不同**：引用文献中的 TSFM 波动率和 VaR 预测结果更有利，因为此类目标具有更强的可迁移结构（趋势、聚集和均值回归）。
#
# 完整证据评述见第 13.6 节，其中还包括第二代模型（Chronos-2、Moirai-MoE）及效率前沿。

# %% [markdown]
# <a id="the-same-model-through-sktime"></a>
#
# ## 通过 sktime 调用同一模型
#
# 上方直接调用了 Chronos。sktime 也将其封装为 `ChronosForecaster`，使它与该程序库中的其他预测器共用 `fit`/`predict` 接口。这样做的实际价值在于，Chronos 和传统模型的运行可以在同一流程中互换，而无需编写两份独立脚本。`11_library_landscape` 展示了该接口的使用方式。
#
# 此处不展示该接口，因为它回答的是不同问题。本 notebook 一次对单个日期上的基金横截面评分，而 `ChronosForecaster` 拟合并预测单条序列。`11_library_landscape` 会将其与直接调用同一模型并列使用，从而比较两种调用方式的工作量，而非比较预测结果。
#
# 注意，此处可以使用由 HuggingFace 支持的 sktime 封装，Chronos 正是使用这一版本。由 `neuralforecast` 支持的封装则不可用：该程序包需要 `ray`，而后者没有适用于 Python 3.14 的 wheel（[ray-project/ray#56434](https://github.com/ray-project/ray/issues/56434)）。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **先确认预训练模型被要求预测什么。** 这些模型预测上下文序列，而标签是另一个预测期限上的远期收益率。将预测路径转换为排序分数，是此处作出的建模选择，并非模型直接提供的输出；报告零样本结果时，应首先说明这一点。
# 2. **参数量直接从已加载的模型对象中读取。** 模型卡中的参数量通常是约数，而真正相关的是内存中模型的实际参数量。Chronos-t5-small 的参数量远大于任一拟合基线，值得结合得分一并查看。
# 3. **输入相同，优化目标不同。** 四个模型读取相同的单变量上下文，因此表现差距并非来自输入，而是来自各自要预测的内容：拟合模型预测标签，零样本模型则预测另一个期限上的上下文序列，并将该路径的均值用作排序分数。在讨论架构差异之前，应先指出这一差异。
# 4. **预训练是独立的泄漏渠道。** 常规时间切分规定了模型在此处基于哪些数据*拟合*，却没有说明模型曾使用哪些数据进行*预训练*。如果预训练语料与评估期间重叠，零样本结论就会受到影响，而这无法通过数据切分检测出来。
# 5. **负迁移是已有文献记载的发现，并非从本次运行推断而来。** DELPHYNE 报告称，在预训练混合数据中加入金融数据可能损害通用基准表现，同时仍无法解决金融任务。此处没有检验这一点；引用它只是为了说明零样本结果为何并不意外。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序的切分、一个标签预测期限、一个随机种子和一个单变量上下文特征；只使用零样本模式和第一代模型。Ridge 拟合具有确定性；LSTM 在 GPU 上训练，即使使用相同软件和 GPU，不同运行的 IC 也会略有变化。
#
# **下一步**：`10_uncertainty` 将不再询问哪种点预测最好，而是考察模型能够对自身预测有多大把握作出什么说明。

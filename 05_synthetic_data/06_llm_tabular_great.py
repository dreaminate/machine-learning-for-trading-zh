# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# # 第 5 章：基于 LLM 的表格数据生成（GReaT 框架）
#
# **第 5 章：合成数据生成**
# **对应小节**：5.6（用于结构化金融数据的 LLM）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 也可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/06_llm_tabular_great.py
# > ```
#
#
# ## 研究目的
#
# 本 Notebook 使用 `be-great` 工具库实现 **GReaT（Generate Realistic Tabular Data）**，
# 通过 LLM 生成合成金融表格数据。
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 理解将 LLM 应用于表格数据的序列化思路；
# - 使用 GReaT 框架，在序列化后的金融记录上微调 GPT-2；
# - 生成合成表格数据并评估保真度；
# - 比较基于 LLM 的生成方法与 GAN、VAE 等传统方法。
#
# ## 前后关联
#
# - **教材**：5.6 节讨论 GReaT 与基于 LLM 的表格数据生成；
# - **相关内容**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)，用于时间序列 GAN
#   对照。
#
# ---
#
# ## 核心概念
#
# 1. **序列化**：将表格中的行转换为自然语言句子；
# 2. **微调**：在序列化后的金融数据上训练 GPT-2；
# 3. **生成**：LLM 生成新的“句子”，再解析回表格行；
# 4. **混合类型**：统一处理类别、数值与文本特征。
#
# ## 为什么使用 LLM 生成表格数据？
#
# - 通过注意力机制捕捉复杂的特征依赖关系；
# - 不需要显式分布假设；
# - 能够自然处理混合数据类型；
# - 预训练语言知识有助于理解特征名称。
#
# ## 先修条件
#
# - GReaT 框架使用的 `be-great` 工具库，可通过 `uv add be-great` 安装；
# - `transformers` 工具库，作为 `be-great` 的依赖安装；
# - 第 2 章 `load_etfs()` 提供的 ETF 数据。
#
# ## 参考资料
#
# - Borisov et al. (2023). "Language Models are Realistic Tabular Data Generators"
# - https://github.com/kathrinse/be_great

# %%
"""使用 GReaT 框架生成合成金融表格数据。"""

# 注意：金融数据使用时间切分，而不是 `train_test_split`
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from be_great import GReaT
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison

# 忽略 transformers 警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# %% tags=["parameters"]
# GReaT 框架参数（Borisov et al., 2023）
N_SAMPLES = 2000  # 取自 ETF 数据的训练样本数
N_GENERATE = 500  # 待生成的合成样本数
EPOCHS = 50  # 微调轮数
BATCH_SIZE = 16  # 训练批次大小
SEED = 42

# %%
set_global_seeds(SEED)

# %%
# 配置
CONFIG = {
    "symbols": None,  # 加载全部 ETF
    "start_date": "2015-01-01",
    "n_samples": N_SAMPLES,
    "n_generate": N_GENERATE,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
}

# 模型检查点配置
RETRAIN = False  # 即使检查点已存在，也可设为 True 重新训练
CHECKPOINT_DIR = get_output_dir(5, "great") / "checkpoints" / "great_model"

# %% [markdown]
# ## 1. 加载真实 ETF 数据
#
# 使用真实 ETF 数据构造适合 GReaT 的表格数据集。下方函数组合收益率、波动率等数值特征，
# 以及方向、动量状态等类别特征，用于展示 GReaT 处理混合类型表格数据的能力。

# %% [markdown]
# ### 构造表格特征集
#
# 每一行代表一条观测：回看特征包括收益率、波动率和成交量比率，再加上远期收益率目标。
# 类别列编码涨跌方向、动量强度与波动率状态。这类特征对 GAN 较难处理，但 LLM 可以通过
# 序列化自然表示。


# %%
def load_etf_tabular_data(
    symbols: list[str] | None, start_date: str, n_samples: int
) -> pd.DataFrame:
    """加载 ETF 数据，并构造供 GReaT 使用的表格特征。

    组合收益率、波动率等数值特征与方向、市场状态等类别特征，用于生成符合实际的表格数据。
    """
    df = load_etfs()

    # 确定日期列，并按起始日期过滤
    date_col = "timestamp" if "timestamp" in df.columns else "date"
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")

    # 转为日期，保证不同数据模式下的比较一致
    df = df.filter(pl.col(date_col).cast(pl.Date) >= start_dt.date())

    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))

    df = df.sort(["symbol", date_col])

    # 为每条观测构造表格特征
    records = []

    for symbol in df["symbol"].unique().to_list():
        symbol_df = df.filter(pl.col("symbol") == symbol).sort(date_col)

        if len(symbol_df) < 30:
            continue

        close = symbol_df["close"].to_numpy()
        volume = symbol_df["volume"].to_numpy()
        dates = symbol_df[date_col].to_list()

        for i in range(20, len(close) - 5):
            # 回看窗口特征
            ret_1d = (close[i] - close[i - 1]) / close[i - 1]
            ret_5d = (close[i] - close[i - 5]) / close[i - 5]
            ret_20d = (close[i] - close[i - 20]) / close[i - 20]
            # 波动率：20 日窗口内日收益率的标准差
            window = close[i - 20 : i]
            daily_rets = window[1:] / window[:-1] - 1.0
            vol_20d = daily_rets.std()
            vol_ratio = volume[i] / np.mean(volume[i - 20 : i])

            # 远期收益率，即目标变量
            fwd_ret_5d = (close[i + 5] - close[i]) / close[i]

            # 类别特征
            direction = "up" if ret_1d > 0 else "down"
            momentum = (
                "strong" if abs(ret_20d) > 0.05 else "weak" if abs(ret_20d) > 0.02 else "flat"
            )
            vol_regime = "high" if vol_20d > 0.02 else "normal" if vol_20d > 0.01 else "low"

            # 远期收益率绝对值，用于极端波动分类
            abs_fwd_ret_5d = abs(fwd_ret_5d)

            records.append(
                {
                    "timestamp": dates[i],  # 用于时间切分
                    "symbol": symbol,
                    "ret_1d": round(ret_1d * 100, 2),  # 百分比
                    "ret_5d": round(ret_5d * 100, 2),
                    "ret_20d": round(ret_20d * 100, 2),
                    "volatility": round(vol_20d * 100, 2),
                    "volume_ratio": round(vol_ratio, 2),
                    "direction": direction,
                    "momentum": momentum,
                    "vol_regime": vol_regime,
                    "fwd_ret_5d": round(fwd_ret_5d * 100, 2),
                    "abs_fwd_ret_5d": round(abs_fwd_ret_5d * 100, 2),  # 极端波动
                    "target": None,  # 汇总全部行后再计算
                }
            )

    result_df = pd.DataFrame(records)

    # 按日期排序，正确执行时间切分；这对金融数据十分重要
    result_df = result_df.sort_values("timestamp").reset_index(drop=True)

    # 极端波动目标：|fwd_ret| > 第 90 百分位
    # 该任务利用具有真实预测信号的波动率聚集
    threshold = result_df["abs_fwd_ret_5d"].quantile(0.90)
    result_df["target"] = (result_df["abs_fwd_ret_5d"] > threshold).astype(int)

    # 样本过多时截断，并保留时间顺序
    if len(result_df) > n_samples:
        result_df = result_df.head(n_samples)

    return result_df.reset_index(drop=True)


# %% [markdown]
# ### 加载并检查
#
# 加载 ETF 特征表，并核验数值列与类别列的组合。

# %%
print("Loading real ETF data...")
df = load_etf_tabular_data(CONFIG["symbols"], CONFIG["start_date"], CONFIG["n_samples"])
print(f"Loaded {len(df)} samples with {len(df.columns)} features")
print(f"\nFeature types:\n{df.dtypes}")
print("\nSample rows:")
print(df.head())

# %% [markdown]
# ## 2. GReaT：基于 LLM 的数据生成
#
# 使用 `be-great` 工具库与 distilgpt2 加快训练。

# %%
# 准备训练数据；移除股票代码与日期，避免模型记忆原始记录
train_df = df.drop(columns=["symbol", "timestamp"])

# 检查现有模型检查点
checkpoint_exists = CHECKPOINT_DIR.exists() and (CHECKPOINT_DIR / "config.json").exists()

if checkpoint_exists and not RETRAIN:
    print(f"\nLoading GReaT model from checkpoint: {CHECKPOINT_DIR}")
    great = GReaT.load_from_dir(str(CHECKPOINT_DIR))
    print("Checkpoint loaded successfully!")
else:
    if RETRAIN and checkpoint_exists:
        print("\nRETRAIN=True, retraining despite existing checkpoint...")
    else:
        print("\nNo checkpoint found, training from scratch...")

    print("Initializing GReaT with distilgpt2...")

    # 使用 8200 万参数的 distilgpt2。较小 LLM 使 CPU 或单 GPU 微调的计算量可控。
    # GPT-2 medium/large、LLaMA 等较大骨干模型以更多计算换取更高保真度，但不会改变
    # GReaT 的序列化流程。
    great = GReaT(
        llm="distilgpt2",
        batch_size=CONFIG["batch_size"],
        epochs=CONFIG["epochs"],
        experiment_dir=str(get_output_dir(5, "great") / "trainer_great"),
        save_steps=5000,  # 不保存中间检查点
        logging_steps=100,
    )

    print(f"Training on {len(train_df)} samples...")
    print(f"Epochs: {CONFIG['epochs']}, Batch size: {CONFIG['batch_size']}")

    # 训练模型
    great.fit(train_df)

    # 保存模型检查点
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    great.save(str(CHECKPOINT_DIR))
    print(f"\nCheckpoint saved to: {CHECKPOINT_DIR}")

    print("\nTraining complete!")

# %% [markdown]
# ## 3. 生成合成数据

# %%
print(f"\nGenerating {CONFIG['n_generate']} synthetic samples...")

# 生成合成数据。引导采样会逐行强制遵守列模式，在微调轮数较少时尤其重要；训练不足的模型
# 使用无引导采样器时容易遗漏列。模型训练充分后，`guided_sampling=False` 速度更快，生成
# 质量相当。
synthetic_df = great.sample(
    n_samples=CONFIG["n_generate"],
    max_length=500,
    guided_sampling=True,
)

print(f"Generated {len(synthetic_df)} samples")
print("\nSample synthetic rows:")
print(synthetic_df.head())

# 检查解析错误，即 NaN 值
nan_counts = synthetic_df.isna().sum()
if nan_counts.sum() > 0:
    print(f"\nParsing issues (NaN counts):\n{nan_counts[nan_counts > 0]}")

# %% [markdown]
# **结果观察**：生成行应包含合理的特征值：收益率大多接近零、偶尔出现较大变动，波动率
# 位于合理区间，类别标签也应有效。NaN 数量大于零，表示 LLM 生成的文本无法映射回原数据
# 模式，导致解析失败。这是自回归生成的已知局限：模型可能生成破坏列解析的错误 token，
# 尤其在微调轮数较少时更常见。增加训练轮数或使用 GPT-2 medium/large 等更大基础模型，
# 可显著减少解析错误。

# %% [markdown]
# ## 4. 保真度：使用 PCA 与 t-SNE 做可视化比较
#
# 仅使用数值特征，将真实数据与合成数据投影到二维空间，判断生成器是否覆盖数据流形中的
# 相同区域。

# %%
# 提取用于可视化的数值列
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
available_cols = [c for c in numerical_cols if c in df.columns and c in synthetic_df.columns]

# 转为 NumPy 数组，并处理 LLM 解析错误可能产生的 NaN
real_data = df[available_cols].dropna().values
synth_data = synthetic_df[available_cols].apply(pd.to_numeric, errors="coerce").dropna().values

if len(synth_data) >= 50:  # 样本量足够时，可视化才有意义
    fig = plot_fidelity_comparison(
        real_data,
        synth_data,
        title="GReaT: Real vs Synthetic Distribution",
        n_samples=min(500, len(synth_data)),
    )
    plt.show()
else:
    print(f"Insufficient valid synthetic samples ({len(synth_data)}) for fidelity visualization")

# %% [markdown]
# **结果解读**：点云重叠表明 GReaT 生成的表格数据与真实数据位于特征空间的相近区域。
# 基于 LLM 的生成方法可通过自回归建模捕捉复杂的特征依赖关系。明显空缺可能来自解析错误，
# 或 LLM 在某些特征组合上生成了不符合数据模式的内容。

# %% [markdown]
# ## 5. 比较真实分布与合成分布

# %%
compare_cols = [c for c in df.columns if c != "asset" and c in synthetic_df.columns]
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
categorical_cols = ["direction", "momentum", "vol_regime"]

numerical_rows = []
for col in numerical_cols:
    if col in synthetic_df.columns:
        real_vals = df[col].dropna()
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna()
        if len(synth_vals) > 0:
            numerical_rows.append(
                {
                    "feature": col,
                    "real_mean": real_vals.mean(),
                    "synth_mean": synth_vals.mean(),
                    "real_std": real_vals.std(),
                    "synth_std": synth_vals.std(),
                }
            )
numerical_comparison = pd.DataFrame(numerical_rows).set_index("feature").round(3)
numerical_comparison

# %%
categorical_rows = []
for col in categorical_cols:
    if col in synthetic_df.columns:
        real_dist = df[col].value_counts(normalize=True)
        synth_dist = synthetic_df[col].value_counts(normalize=True)
        for cat in real_dist.index:
            categorical_rows.append(
                {
                    "feature": col,
                    "category": cat,
                    "real_pct": real_dist.get(cat, 0) * 100,
                    "synth_pct": synth_dist.get(cat, 0) * 100,
                }
            )
categorical_comparison = pd.DataFrame(categorical_rows).round(1)
categorical_comparison

# %% [markdown]
# ## 5. 分布可视化

# %%
# 数值分布
fig = make_subplots(
    rows=2,
    cols=3,
    subplot_titles=[
        "1-Day Return",
        "5-Day Return",
        "20-Day Return",
        "Volatility",
        "Volume Ratio",
        "Fwd 5D Return",
    ],
)

plot_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]

for idx, (col, (row, col_num)) in enumerate(zip(plot_cols, positions, strict=False)):
    if col in synthetic_df.columns:
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna()
        showlegend = idx == 0  # 每组数据只显示一个图例项
        fig.add_trace(
            go.Histogram(
                x=df[col],
                name="Real",
                opacity=0.6,
                marker_color=COLORS["blue"],
                nbinsx=30,
                showlegend=showlegend,
                legendgroup="real",
            ),
            row=row,
            col=col_num,
        )
        fig.add_trace(
            go.Histogram(
                x=synth_vals,
                name="Synthetic",
                opacity=0.6,
                marker_color=COLORS["amber"],
                nbinsx=30,
                showlegend=showlegend,
                legendgroup="synthetic",
            ),
            row=row,
            col=col_num,
        )

fig.update_yaxes(title_text="Density (count)")
fig.update_xaxes(title_text="Feature value")
fig.update_layout(
    title="Real vs GReaT Synthetic Distributions",
    height=500,
    showlegend=True,
    barmode="overlay",
    template="ml4t",
)
fig.show()

# %% [markdown]
# ## 6. TSTR 评估：在合成数据上训练，在真实数据上测试
#
# 核心检验是：在 GReaT 合成数据上训练的模型，能否预测真实结果？
#
# **任务**：极端波动分类（`|fwd_ret_5d| > 第 90 百分位`）
# - 利用具有真实预测信号的波动率聚集，AUC 约为 0.78；
# - 涨跌方向预测的 AUC 约为 0.50，而极端波动分类能够提供更有意义的比较。

# %% [markdown]
# ### 准备特征并按时间切分
#
# 使用时间切分，而不是随机切分：前 70% 为训练集，后 30% 为测试集。这样可以避免未来
# 观测泄露到训练集；这是金融时间序列的基本要求。

# %%
print("\n" + "=" * 70)
print("TRAIN-SYNTHETIC-TEST-REAL (TSTR) EVALUATION")
print("Task: Extreme move classification (|fwd_ret_5d| > 90th percentile)")
print("=" * 70)

# 准备特征
feature_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio"]
target_col = "target"

# 真实金融数据使用时间切分，而不是随机切分
# 按股票代码排序，确保每组内部的时间顺序不变
# 前 70% 用于训练，后 30% 用于测试
X_real = df[feature_cols].values
y_real = df[target_col].values

# 时间切分：避免在训练集和测试集中混合未来与过去的观测
n_train = int(len(X_real) * 0.7)
X_train_real, X_test = X_real[:n_train], X_real[n_train:]
y_train_real, y_test = y_real[:n_train], y_real[n_train:]

# 合成数据：处理可能的解析问题
synth_features = synthetic_df[feature_cols].apply(pd.to_numeric, errors="coerce")
synth_target = pd.to_numeric(synthetic_df[target_col], errors="coerce")

# 删除包含 NaN 的行，并将目标变量转为二元值
valid_mask = ~(synth_features.isna().any(axis=1) | synth_target.isna())
X_synth = synth_features[valid_mask].values
y_synth_raw = synth_target[valid_mask].values
# 转为二元值：四舍五入后截断到 0/1
y_synth = np.clip(np.round(y_synth_raw), 0, 1).astype(int)

print(f"\nReal training samples: {len(X_train_real)}")
print(f"Synthetic training samples: {len(X_synth)}")
print(f"Test samples: {len(X_test)}")

# %% [markdown]
# ### 训练并比较模型
#
# 训练两个结构相同的梯度提升分类器：一个在真实数据上训练，作为 TRTR 基准；另一个在
# 合成数据上训练，即 TSTR。TSTR 准确率比值衡量合成数据保留了多少预测效用。

# %%
# 检查合成数据是否样本充足且包含两个类别
synth_classes = np.unique(y_synth)
has_both_classes = len(synth_classes) >= 2
print(f"Synthetic classes present: {synth_classes}, both classes: {has_both_classes}")

# %%
if len(X_synth) > 10 and has_both_classes:
    # TRTR：使用真实数据训练并测试，作为基准
    model_real = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model_real.fit(X_train_real, y_train_real)
    y_pred_trtr = model_real.predict(X_test)
    y_prob_trtr = model_real.predict_proba(X_test)[:, 1]

    # TSTR：使用合成数据训练，使用真实数据测试
    model_synth = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model_synth.fit(X_synth, y_synth)
    y_pred_tstr = model_synth.predict(X_test)
    y_prob_tstr = model_synth.predict_proba(X_test)[:, 1]

    # 指标
    print(f"\n{'Metric':<20} {'TRTR (Real)':<15} {'TSTR (Synth)':<15}")
    print("-" * 50)

    acc_trtr = accuracy_score(y_test, y_pred_trtr)
    acc_tstr = accuracy_score(y_test, y_pred_tstr)
    print(f"{'Accuracy':<20} {acc_trtr:<15.3f} {acc_tstr:<15.3f}")

    try:
        auc_trtr = roc_auc_score(y_test, y_prob_trtr)
        auc_tstr = roc_auc_score(y_test, y_prob_tstr)
        print(f"{'AUC-ROC':<20} {auc_trtr:<15.3f} {auc_tstr:<15.3f}")

        utility_ratio = acc_tstr / acc_trtr
        print(f"\nTSTR Ratio: {utility_ratio:.1%}")

        if utility_ratio > 0.95:
            print("GReaT synthetic data has HIGH utility for model training.")
        elif utility_ratio > 0.85:
            print("GReaT synthetic data has MODERATE utility for model training.")
        else:
            print("GReaT synthetic data has LIMITED utility - may need more training.")
    except ValueError as e:
        print(f"AUC calculation error: {e}")
else:
    print("\nInsufficient valid synthetic samples for TSTR evaluation.")
    if not has_both_classes:
        print(f"Synthetic data has only {len(synth_classes)} class(es): {synth_classes}")
        print("Need both classes (0 and 1) for classification - increase n_generate.")
    else:
        print("This can happen with very short training - increase epochs.")

# %% [markdown]
# ## 7. 统计检验

# %%
print("\n" + "=" * 70)
print("STATISTICAL FIDELITY TESTS")
print("=" * 70)

for col in numerical_cols:
    if col in synthetic_df.columns:
        real_vals = df[col].dropna().values
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna().values

        if len(synth_vals) > 10:
            # KS 检验
            ks_stat, ks_pval = stats.ks_2samp(real_vals, synth_vals)
            print(f"\n{col}:")
            print(f"  KS statistic: {ks_stat:.4f} (p-value: {ks_pval:.4f})")

            # 均值差
            mean_diff = abs(real_vals.mean() - synth_vals.mean())
            print(f"  Mean difference: {mean_diff:.4f}")

# %% [markdown]
# **结果解读**：KS 检验衡量真实与合成累积分布之间的最大距离。收益率特征的 KS 值偏高：
# `ret_1d` 为 0.50、`ret_5d` 为 0.59、`ret_20d` 为 0.58，说明 LLM 对连续收益率分布的
# 匹配较差；合成收益率被压缩到零附近，方差也较低。波动率（KS 0.32）与成交量比率
# （KS 0.10）匹配更好。类别分布同样存在偏差：合成数据中 94.8% 的记录标记为 `down`，
# 真实数据仅为 45.1%；真实数据为 54.9% `up`、45.1% `down`，而合成数据反转了这一比例。
# 合成数据对 `strong` 动量的生成也不足，为 9.8%，真实数据为 27.6%。TSTR 准确率比值为
# 91.6%，AUC 从 0.741 降至 0.696，说明在合成数据上训练的下游分类器已接近真实数据训练的
# 基准，但尚未达到同等水平；更明显的问题仍是上述边际分布不匹配。

# %% [markdown]
# ## 核心结论
#
# 1. **序列化是核心思路**：GReaT 将表格行转换为自然语言句子，使预训练 LLM 无需显式
#    分布假设，即可学习混合类型特征的联合分布；
# 2. **混合类型处理是 GReaT 的比较优势**：GAN 需要为类别列另设编码器，而 LLM 序列化
#    将数值与类别特征统一视为文本 token；
# 3. **TSTR 效用取决于训练预算**：本 Notebook 在 1,400 条 ETF 记录上对 distilgpt2 微调
#    50 轮；TSTR 准确率比值见上方评估单元。Borisov et al.（2023）报告：更大骨干模型与
#    更长微调可取得更高 TSTR 比值。本 Notebook 未对训练轮数或模型规模做网格扫描；
# 4. **解析失败是主要失效模式**：自回归生成器可能生成破坏列解析的 token，尤其在微调轮数
#    较少时更常见。生成结果中的 NaN 可直接反映该问题；
# 5. **边际分布保真度表现不一**：LLM 对波动率、成交量等尺度特征的刻画优于收益率分布，
#    后者 KS 值超过 0.5。仍需通过 TSTR 评估特征间依赖能否迁移到下游任务。
#
# | 生成器 | 优势 | 局限 |
# |-----------|------|------|
# | GReaT（LLM） | 处理混合类型，无显式假设 | 速度慢，成本高 |
# | TimeGAN | 时间动态 | 仅处理连续特征 |
# | Tail-GAN | 聚焦尾部风险 | 配置复杂 |
# | Copula | 快速、简单 | 依赖分布假设 |
#
# **下一步**：参见 [`07_dp_gan`](07_dp_gan.ipynb)，了解如何为合成数据生成加入差分隐私
# 保证；训练数据包含敏感记录时，这一点十分重要。
#
# **教材**：5.6 节深入讨论序列化，包括预训练获得的特征名称语义如何改善生成质量，以及
# GReaT 与 CTGAN、TVAE 等基于 GAN 的表格生成器之间的比较。

# %%
# 保存合成数据，与其他生成器保持一致
output_dir = get_output_dir(5, "great")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "great_etf_features.parquet"
synthetic_df.to_parquet(output_path)
print(f"\nSaved GReaT synthetic data to {output_path}")

print("\nGReaT notebook complete!")

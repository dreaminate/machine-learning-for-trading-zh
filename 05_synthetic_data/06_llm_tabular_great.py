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
# <a id="chapter-5-llm-based-tabular-data-generation-great-framework"></a>
#
# # 第 5 章：基于 LLM 的表格数据生成（GReaT 框架）
#
# **第 5 章：合成数据生成**
# **章节对应**：第 5.7 节（结构化金融数据的大语言模型）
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
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 Notebook 使用 `be-great` 工具库实现 **GReaT（Generate Realistic Tabular Data）**，
# 通过 LLM 生成合成金融表格数据。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 理解将 LLM 应用于表格数据的序列化思路；
# - 使用 GReaT 框架，在序列化后的金融记录上微调 GPT-2；
# - 生成合成表格数据并评估保真度；
# - 比较基于 LLM 的生成方法与 GAN、VAE 等传统方法。
#
# <a id="cross-references"></a>
#
# ## 前后关联
#
# - **书籍**：第 5.7 节讨论 GReaT 与基于 LLM 的表格数据生成
# - **相关方法**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)（用于时间序列对比的 GAN）
#
# ---
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# 1. **序列化**：将表格中的行转换为自然语言句子；
# 2. **微调**：在序列化后的金融数据上训练 GPT-2；
# 3. **生成**：LLM 生成新的“句子”，再解析回表格行；
# 4. **混合类型**：统一处理类别、数值与文本特征。
#
# <a id="why-llms-for-tabular-data"></a>
#
# ## 为什么使用 LLM 生成表格数据？
#
# - 通过注意力机制捕捉复杂的特征依赖关系；
# - 不需要显式分布假设；
# - 能够自然处理混合数据类型；
# - 预训练语言知识有助于理解特征名称。
#
# <a id="prerequisites"></a>
#
# ## 先修条件
#
# - GReaT 框架使用的 `be-great` 工具库，可通过 `uv add be-great` 安装；
# - `transformers` 工具库，作为 `be-great` 的依赖安装；
# - 第 2 章 `load_etfs()` 提供的 ETF 数据。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - Borisov et al. (2023). "Language Models are Realistic Tabular Data Generators"
# - https://github.com/kathrinse/be_great

# %%
"""基于 LLM 的表格数据生成：使用 GReaT 框架生成合成金融数据。"""

# 注意：金融数据使用时间切分，而不是 train_test_split
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import transformers
from be_great import GReaT
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# 忽略 transformers 警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
# be_great 每次重新运行都会覆盖自身的模型检查点目录，这正是我们需要的行为。
warnings.filterwarnings("ignore", category=UserWarning, module="be_great")
# transformers 通过 logging 而非 warnings 发送提示：下面对 pad token 的对齐是预期操作，因为 GPT-2 默认没有 pad token，而 GReaT 会添加一个。
transformers.logging.set_verbosity_error()

# %% tags=["parameters"]
# GReaT 框架参数（Borisov et al. 2023）
N_SAMPLES = 2000  # ETF 数据中的训练样本数
N_GENERATE = 500  # 要生成的合成样本数
EPOCHS = 50  # 微调轮数
BATCH_SIZE = 16  # 训练批次大小
TRAIN_FRACTION = 0.7  # 用于训练的最早一段样本；其余部分留出
TSTR_DRAWS = 5  # 用于衡量 TSTR 范围的合成抽样次数；微调只执行一次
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
# <a id="1-load-real-etf-data"></a>
#
# ## 1. 加载真实 ETF 数据
#
# 使用真实 ETF 数据构造适合 GReaT 的表格数据集。下方函数组合收益率、波动率等数值特征，
# 以及方向、动量状态等类别特征，用于展示 GReaT 处理混合类型表格数据的能力。

# %% [markdown]
# <a id="build-tabular-feature-set"></a>
#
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

    # `Series.unique` 不保证顺序，因此不同进程返回的代码顺序不同。该顺序会影响行集合：下方按时间戳排序时，每个交易日内都会出现并列；
    # `head(n_samples)` 会在最后一个并列交易日中截断，70/30 切分也会在另一个并列日中截断。因此，不同次运行进入测试集的代码发生了变化。
    # 2026-09-19 在同一个未改变的源 parquet 文件上测得：两个进程的测试集正类比例分别为 0.0467 和 0.0533。
    for symbol in sorted(df["symbol"].unique().to_list()):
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

    # 按日期排序，以便正确进行时间切分（这对金融数据至关重要）。时间戳相同的记录再按代码稳定排序：一百个代码共用每个时间戳，而 pandas
    # 默认的 quicksort 并不稳定，因此仅“按时间戳排序”会让日内顺序取决于输入，从而影响下方两处切分的落点。
    result_df = result_df.sort_values(["timestamp", "symbol"], kind="stable").reset_index(drop=True)

    # 极端波动目标：|fwd_ret| > 第 90 百分位
    # 该任务利用具有真实预测信号的波动率聚集
    threshold = result_df["abs_fwd_ret_5d"].quantile(0.90)
    result_df["target"] = (result_df["abs_fwd_ret_5d"] > threshold).astype(int)

    # 样本过多时截断，并保留时间顺序
    if len(result_df) > n_samples:
        result_df = result_df.head(n_samples)

    return result_df.reset_index(drop=True)


# %% [markdown]
# <a id="load-and-inspect"></a>
#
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
# <a id="2-great-llm-based-generation"></a>
#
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

    # 使用 distilgpt2（82M 参数）：较小的 LLM 使微调在 CPU 或单 GPU 上仍可行。更大的骨干模型（GPT-2 medium/large、LLaMA）会以更多计算换取
    # 更高保真度，但不会改变 GReaT 的序列化流程。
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
# <a id="3-generate-synthetic-data"></a>
#
# ## 3. 生成合成数据

# %% [markdown]
# 引导式采样逐行强制遵守列模式。微调轮次较少时，这一点尤其重要，因为训练不足的模型在无引导采样时容易漏掉列，
# 之后会产生无法解析的行。若检查点训练充分，设 `guided_sampling=False` 可加快采样，且生成质量相当。

# %%
print(f"\nGenerating {CONFIG['n_generate']} synthetic samples...")

synthetic_df = great.sample(
    n_samples=CONFIG["n_generate"],
    max_length=500,
    guided_sampling=True,
)

print(f"Generated {len(synthetic_df)} samples")
print("\nSample synthetic rows:")
print(synthetic_df.head())

# 检查解析错误。模型以文字形式生成的值并不是空值，而是行解析器保留的字符串；因此，只统计空值会漏掉本单元要检查的错误。统计每个数值列中
# 可转换为数值的项数，以及采样器完全未返回的模式列。下方各节都读取 synthetic_df，因此两项计数在此处各计算一次。
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
absent_cols = [c for c in numerical_cols if c not in synthetic_df.columns]
parsed_counts = {
    c: int(pd.to_numeric(synthetic_df[c], errors="coerce").notna().sum())
    for c in numerical_cols
    if c in synthetic_df.columns
}

nan_counts = synthetic_df.isna().sum()
if nan_counts.sum() > 0:
    print(f"\nNull values after parsing:\n{nan_counts[nan_counts > 0]}")
if absent_cols:
    print(f"\nSchema columns the sampler did not return: {absent_cols}")
if parsed_counts:
    print(f"\nParseable numeric values per column, of {len(synthetic_df)} generated rows:")
    for col, count in parsed_counts.items():
        print(f"  {col:<14} {count}")

# %% [markdown]
# **观察**：生成的行应包含合理的特征值——收益率接近零、偶尔出现较大波动、波动率处于合理范围，且类别标签有效。上方逐列解析计数
# 可衡量这一点：某列的计数低于生成行数，表示模型生成了无法转换为数值的内容。只统计空值会低估问题，因为单元格若含有“not the case”
# 这样的文字，行解析器会将其保留为字符串，而不是空值。这是自回归生成已知的局限：模型可能“幻觉”出破坏列解析的词元，短时微调时
# 尤其如此。增加训练轮数并使用更大的基座模型（GPT-2 medium/large）可显著减少解析错误；若所有列的计数都为零，下方比较就没有数据可比。

# %% [markdown]
# <a id="4-fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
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
    show_with_alt(
        fig,
        "Two scatter panels comparing real and synthetic rows. In the PCA projection "
        "the synthetic points concentrate to the left of centre, including a dense "
        "knot, while the real points spread further right. In the t-SNE projection the "
        "two sets occupy visibly different areas, synthetic toward the left and real "
        "toward the right, overlapping only in places rather than throughout.",
    )
else:
    print(f"Insufficient valid synthetic samples ({len(synth_data)}) for fidelity visualization")

# %% [markdown]
# **解读**：两个点云并未重叠。PCA 图中，合成数据行集中在一侧，其中包括一个密集簇；真实数据行在平面上的分布范围更广。t-SNE 图中，
# 两组数据各自占据不同区域，局部有重叠，但并非整体重叠。在当前预算下——小型骨干模型只经过短时间微调——GReaT 未能覆盖真实数据行所在的区域。
#
# 应将其视为本次运行的结果，而不是对该方法整体的判断。本例没有考察该方法依赖的两个关键因素：骨干模型规模和微调时长。下方的边际
# 分布比较还会补充覆盖失败的**位置**；投影图无法显示这一点，因为投影会混合所有特征。

# %% [markdown]
# <a id="5-compare-real-vs-synthetic-distributions"></a>
#
# ## 5. 比较真实分布与合成分布

# %%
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
if numerical_rows:
    numerical_comparison = pd.DataFrame(numerical_rows).set_index("feature").round(3)
else:
    # 空列表不表示缺少某一列，而是没有数值列通过解析；短时间微调后出现这种情况并不意外，生成后打印的计数也会反映这一点。若将空数据框的
    # 索引设为 "feature"，会引发 KeyError，并指出本单元原本要写入的列名；但这并不能说明导致该结果的具体条件。
    print(
        f"No numerical comparison: no parseable value in any of {numerical_cols} "
        f"across the {len(synthetic_df)} generated rows."
    )
    if absent_cols:
        print(f"  Absent from the generated frame entirely: {absent_cols}")
    print("  Raise EPOCHS or N_GENERATE - a short fine-tune emits rows the parser cannot map back.")
    numerical_comparison = pd.DataFrame(
        columns=["real_mean", "synth_mean", "real_std", "synth_std"]
    ).rename_axis("feature")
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
if categorical_comparison.empty:
    # 这里会显示为空表而不是引发异常，因此同样不能据此作出判断。
    print(
        f"No categorical comparison: none of {categorical_cols} is present in the "
        f"{len(synthetic_df)} generated rows."
    )
categorical_comparison

# %% [markdown]
# <a id="6-visualize-distributions"></a>
#
# ## 6. 可视化分布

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
                histnorm="probability density",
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
                histnorm="probability density",
                showlegend=showlegend,
                legendgroup="synthetic",
            ),
            row=row,
            col=col_num,
        )

fig.update_yaxes(title_text="Probability density")
fig.update_xaxes(title_text="Feature value")
fig.update_layout(
    title="Real and synthetic marginal distributions by feature",
    height=500,
    showlegend=True,
    barmode="overlay",
    template="ml4t",
)
show_plotly_with_alt(
    fig,
    "Six overlaid histogram panels, one per feature, each showing the real and "
    "synthetic distributions together. In the four return panels the synthetic "
    "distribution is a tall narrow spike at zero against a much wider real "
    "distribution. In the volatility panel the synthetic mass peaks at a lower value "
    "than the real one rather than on top of it, and in the volume ratio panel it is "
    "concentrated in a single narrow spike near the left edge.",
)

# %% [markdown]
# <a id="7-tstr-evaluation-train-synthetic-test-real"></a>
#
# ## 7. TSTR 评估：在合成数据上训练，在真实数据上测试
#
# 核心检验是：在 GReaT 合成数据上训练的模型，能否预测真实结果？
#
# **任务**：极端波动分类，判断未来五日绝对收益率是否超过其分布中的高分位数。该任务利用了具有实际预测信号的波动率聚集，
# 因此分类器在此任务上可以显著优于随机猜测。方向预测做不到这一点，所以不适合作为衡量标准：两个模型都接近随机猜测时很难区分。

# %% [markdown]
# <a id="prepare-features-and-temporal-split"></a>
#
# ### 准备特征并按时间切分
#
# 我们按时间顺序切分，而不是随机切分：在样本较早部分训练，在较晚部分测试（由 `TRAIN_FRACTION` 控制）。这可以避免未来观测泄漏到
# 训练集中，这是金融时间序列评估的必要要求。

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

# 时间切分：避免训练集与测试集混入未来和过去的观测
n_train = int(len(X_real) * TRAIN_FRACTION)
X_train_real, X_test = X_real[:n_train], X_real[n_train:]
y_train_real, y_test = y_real[:n_train], y_real[n_train:]


# 合成数据可能存在解析问题。这里使用 reindex，而不是 []：采样器未返回的列会变成全空值，并进入下方受保护的分支，而不是在此处引发缺少列的错误。
def synthetic_training_set(frame):
    """从生成器的一次原始抽样中，构造 TSTR 分类器训练所用的 (X, y)。

    之所以只定义一个函数，是因为下方的范围必须严格基于上方单次抽样使用的处理流程；若再复制一套解析规则，两者就会变得不可比较而不自知。
    """
    synth_frame = frame.reindex(columns=[*feature_cols, target_col])
    synth_features = synth_frame[feature_cols].apply(pd.to_numeric, errors="coerce")
    synth_target = pd.to_numeric(synth_frame[target_col], errors="coerce")
    # 删除含 NaN 的行，并将目标转换为二元值
    valid_mask = ~(synth_features.isna().any(axis=1) | synth_target.isna())
    return (
        synth_features[valid_mask].values,
        np.clip(np.round(synth_target[valid_mask].values), 0, 1).astype(int),
    )


X_synth, y_synth = synthetic_training_set(synthetic_df)

print(f"\nReal training samples: {len(X_train_real)}")
print(f"Synthetic training samples: {len(X_synth)}")
print(f"Test samples: {len(X_test)}")

# %% [markdown]
# <a id="train-and-compare-models"></a>
#
# ### 训练并比较模型
#
# 我们训练两个完全相同的梯度提升分类器：一个用真实数据训练（TRTR 基准），另一个用合成数据训练（TSTR），然后比较它们对真实测试行的
# 排序效果。标签为“极端波动”，即 `|fwd_ret_5d|` 超过**全样本**第 90 百分位。少数类占比虽小，但测试集自身的正类占比不一定是 10%；
# 下方这次运行中的占比为 5%。因此，若每一行都预测为“否”，准确率会达到 `1 - base_rate`，此处为 0.95，却完全没有排序能力。所以下方会
# 在准确率旁打印正类基准率，最终判定使用 AUC；无论正类占比如何，AUC 都没有多数类基准下限。


# %%
def tstr_utility_verdict(auc_trtr: float, auc_tstr: float) -> str:
    """依据排序能力而非准确率评估合成数据的效用。

    在少数类占比很小的任务中，若合成数据训练的模型坍塌到多数类，两个准确率的比值就最容易接近 1.0；判定逻辑正是要捕捉这一失败。AUC
    衡量策略实际会用到的排序能力，无论正类占比是多少，0.5 都表示随机水平。

    否定门槛是小于或等于 0.5，而不是仅小于 0.5。若模型对每一行都输出同一个概率，AUC 恰好为 0.5——这就是模型坍塌本身，而非临界情况；
    若基准仅略高于随机水平，这一结果原本会得到 "HIGH utility" 判定。
    """
    level = tstr_utility_level(auc_trtr, auc_tstr)
    if level == "NONE":
        return (
            f"TSTR AUC {auc_tstr:.3f} is at or below chance: a classifier trained on the "
            "synthetic data ranks real test rows no better than a coin flip, so the synthetic "
            "data carries NO usable signal for model training."
        )
    if level == "NO BASELINE":
        return (
            f"TRTR AUC {auc_trtr:.3f} is at or below chance, so the real-data baseline ranks "
            "nothing and there is no utility for the synthetic data to preserve."
        )
    return (
        f"TSTR AUC ratio: {auc_tstr / auc_trtr:.1%} - GReaT synthetic data has {level} utility "
        "for model training."
    )


def tstr_utility_level(auc_trtr: float, auc_tstr: float) -> str:
    """只返回判定词，以便将一次抽样的判定与另一次进行比较。

    将判定词从句子中拆出，是为了让下方范围图展示*判定本身*会随抽样变化，而不只是判定下面的数值变化。若每次抽样都给出完整句子，读者就
    必须重新推导阈值才能看出这一点。
    """
    if auc_tstr <= 0.5:
        return "NONE"
    if auc_trtr <= 0.5:
        return "NO BASELINE"
    ratio = auc_tstr / auc_trtr
    if ratio > 0.95:
        return "HIGH"
    if ratio > 0.85:
        return "MODERATE"
    return "LIMITED"


def tstr_level_tally(levels: list[str]) -> str:
    """按各判定词首次出现的抽样顺序计数，每种判定只计一次。

    使用 ``dict.fromkeys`` 而不是 ``set`` 去重：set 不保证顺序；此行的目的是让读者看到判定如何随抽样变化。若按出现次数排序，少数不同的
    判定会被占多数的判定遮住。
    """
    return ", ".join(f"{level} x{levels.count(level)}" for level in dict.fromkeys(levels))


# %%
# 检查合成数据是否样本充足且包含两个类别
synth_classes = np.unique(y_synth)
has_both_classes = len(synth_classes) >= 2
print(f"Synthetic classes present: {synth_classes}, both classes: {has_both_classes}")

# %%
# 在分支前先赋值，这样下方的范围单元可以报告基准缺失，而不会因为引用跳过的分支未创建的名称而报错。
auc_trtr = None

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

    # 打印测试集中的正类占比，以便将上方准确率与每行都回答“否”时的得分进行比较。
    base_rate = float(np.mean(y_test))
    print(f"{'(positive base rate)':<20} {base_rate:<15.3f} {base_rate:<15.3f}")

    try:
        auc_trtr = roc_auc_score(y_test, y_prob_trtr)
        auc_tstr = roc_auc_score(y_test, y_prob_tstr)
        print(f"{'AUC-ROC':<20} {auc_trtr:<15.3f} {auc_tstr:<15.3f}")

        print(f"\n{tstr_utility_verdict(auc_trtr, auc_tstr)}")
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
# <a id="the-single-auc-above-is-a-draw-not-a-measurement"></a>
#
# ### 上方单次 AUC 是一次抽样结果，不是测量结果
#
# `great.sample()` 使用温度进行抽样，因此一份 500 行的样本并不等同于生成器本身，在这份样本上得到的 AUC 也不代表方法的整体表现。此前在
# 相同随机种子下运行本 Notebook，得到的 TSTR AUC 分别为 0.70、0.30 和 0.78；这一范围足够宽，既包含“合成训练数据保留了下游效用”的结论，
# 也包含其相反结论。
#
# 这三次运行无法复现，原因并非温度设置。数据加载器遍历了 `Series.unique`，而它不保证顺序；随后又按一百只 ETF 共用的时间戳排序，因此每次
# 运行使用的真实样本都不同。确定样本后，`set_global_seeds(SEED)` 就足够了：现在，同一台机器连续运行两次本 Notebook 会得到精确到每一位都
# 相同的五次抽样；两次运行只会在进度条打印的实际耗时字符串上有所不同。下方展示的波动是读者可以复现的生成器属性，而不是本次运行的偶然结果。
#
# 下方单元会将结果的两种来源区分开来：固定真实样本和微调结果，只重复生成器抽样 `TSTR_DRAWS` 次，因此得到的范围仅反映抽样方差。耗时主要来自
# 抽样，而不是拟合：只要 `RETRAIN` 为 False 且磁盘上已有模型检查点，拟合单元就会在两秒内完成，而抽样占本 Notebook 运行时间的大部分。首次
# 训练、尚无检查点时则相反：拟合耗时占主导，抽样只占较小部分。运行成本取决于属于哪种情况，也取决于机器上的其他任务。2026-09-19 的三次
# 运行均使用已加载的检查点，且输出逐字节一致，耗时分别为 1,603 s、1,658 s 和 3,481 s；最后一次运行同时执行了几个案例研究 Notebook。在
# 空闲机器上报告的单次耗时只是下限，不是固定成本。
#
# `be_great` 的 `sample()` 不提供种子或随机数生成器参数，因此无法逐个固定抽样；固定这些结果的是上方设置的全局 torch 种子，但前提是其所有
# 上游输入也都已确定。之所以报告五次抽样而非一次，是因为单个数值无论是否可复现，都无法说明结果有多少来自方法本身、又有多少来自其中一次抽样。


# %%
def tstr_auc_for_draw(frame):
    """在真实测试切分上评估使用一次合成抽样训练的分类器 AUC。

    若抽样无法通过解析或只包含一个类别，则返回 ``None``。这是该次抽样本身的属性，下方会如实报告而不会跳过：如果生成器五次运行中有两次
    返回不可用样本，这本身就是评估结果的一部分。
    """
    X_draw, y_draw = synthetic_training_set(frame)
    if len(X_draw) <= 10 or len(np.unique(y_draw)) < 2:
        return None
    model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model.fit(X_draw, y_draw)
    try:
        return float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    except ValueError:
        # 上方的单次抽样单元会对同一个 `y_test` 保护完全相同的调用，因此测试集只有一个类别时，它会在那里打印 "AUC calculation error"；此处
        # 不能因此中止 Notebook。只要缩小 N_SAMPLES，同时让 N_GENERATE 仍通过上方门槛，就可能触发此情况。
        return None


# 第一次抽样就是上方已生成的样本，因此只有后续抽样是新生成的。
draw_frames = [synthetic_df]
for _ in range(max(TSTR_DRAWS - 1, 0)):
    draw_frames.append(
        great.sample(n_samples=CONFIG["n_generate"], max_length=500, guided_sampling=True)
    )
draw_aucs = [tstr_auc_for_draw(frame) for frame in draw_frames]

print("\n" + "=" * 70)
print(f"TSTR AUC ACROSS {len(draw_frames)} SYNTHETIC DRAWS (one fine-tune, one test split)")
print("=" * 70)
for index, auc in enumerate(draw_aucs, start=1):
    if auc is None:
        print(f"  draw {index}: unusable sample")
    elif auc_trtr is None:
        print(f"  draw {index}: {auc:.3f}")
    else:
        print(f"  draw {index}: {auc:.3f}  ({tstr_utility_level(auc_trtr, auc)})")

usable = [auc for auc in draw_aucs if auc is not None]
if usable:
    print(
        f"\nmedian {float(np.median(usable)):.3f}, "
        f"range {min(usable):.3f} to {max(usable):.3f}, "
        f"{len(usable)} of {len(draw_aucs)} draws usable"
    )
    if auc_trtr is None:
        print("\nNo TRTR baseline was computed above, so no ratio verdict is available.")
    else:
        levels = [tstr_utility_level(auc_trtr, auc) for auc in usable]
        print(f"TRTR baseline on the same test split: {auc_trtr:.3f}")
        print(
            f"\nVerdicts earned across the {len(usable)} usable draws: " + tstr_level_tally(levels)
        )
        print(
            "The verdict is a draw too. Reporting the one the median earns would publish "
            "a reading the other draws contradict, so the notebook reports the spread and "
            "the book's sentence has to be read against it."
        )
else:
    print("\nNo draw produced a usable training set, so the spread cannot be measured.")

# %% [markdown]
# **观察**：看范围，不要只看中位数。重复抽样衡量的是 TSTR 结果中有多少来自方法本身，又有多少来自其中某一次抽样。若范围跨越 0.5，
# 则无论上方显示的那次抽样结果多么有利，本 Notebook 都不能据此声称合成数据在该任务上保留了下游效用；若范围与 0.5 明显分离，则可以这样
# 声称。当前范围确实跨越 0.5，而且这些抽样结果可复现，因此这是关于生成器的发现，而不是本次运行的偶然现象。两项改进可以缩小这一范围：
# 延长微调时间；每次抽样生成超过 500 行，让每个下游分类器看到更大的训练集。

# %% [markdown]
# <a id="8-statistical-tests"></a>
#
# ## 8. 统计检验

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
# **解读**：KS 统计量是实际分布与合成分布的累积分布函数之间的最大间距，因此数值越大，边际拟合越差。阅读上表时，应按特征组而非单个数值
# 进行比较。
#
# 三个收益率特征的表现最差，直方图说明了原因：合成收益率集中在零附近的窄峰中，而没有充分展开；模型大致学到了收益率的位置，却没有学到
# 其波动幅度。尺度类特征的 KS 表现较好，但直方图显示它们也没有完全匹配：合成波动率的峰值低于真实波动率峰值，而不是与之重合。
#
# 类别列存在 KS 数值无法覆盖的差异：合成样本中的方向标签几乎只集中在一侧，而真实样本则接近平衡；最高动量类别的生成数量也不足。上方
# 已打印这两项结果。
#
# 下游得分没有体现这些差异。本次抽样的 TSTR AUC 为 0.764，TRTR 基准为 0.736，比率为 103.8%，因此合成数据训练的分类器对真实测试集的
# 排序表现略*好于*真实数据训练的分类器。应将其视为一次抽样，而不是总体结果：上方的范围单元格在相同微调结果和相同测试切分上重复抽样五次，
# 得到 0.764、0.720、0.495、0.681 和 0.750，分别三次为 HIGH、一次为 MODERATE、一次为 NONE。此处显示的抽样是五次中最好的。
#
# 值得记住的恰恰是与令人安心的结论相反的一点：下游得分可以保持不错，甚至超过基准，同时底层分布仍然错误，而且同一模型的下一次抽样可能
# 会跌至随机猜测水平。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. **序列化是关键思路**：GReaT 将表格行转换为自然语言句子，使预训练 LLM 无需显式分布假设，也能学习混合类型特征的联合分布。
# 2. **混合类型处理是 GReaT 的比较优势**：GAN 需要为类别列设置单独的编码器，而 LLM 的序列化方法将数值与类别统一作为文本词元处理。
# 3. **TSTR 效用取决于训练预算**：本 Notebook 在 2,000 条 ETF 记录上对 distilgpt2 微调 50 个轮次；得到的 TSTR 准确率比率见上方评估单元。
#    Borisov et al.（2023）报告称，使用更大的骨干模型和更长的微调时间可以得到更高的 TSTR 比率；本 Notebook 没有对训练轮数或模型规模进行遍历。
# 4. **解析失败是主要失败模式**：自回归生成器可能生成破坏列解析的词元，短时间微调时尤其如此。这会在生成输出中表现为 NaN 值。
# 5. **边际保真度表现不一**：LLM 在尺度特征上的得分优于收益率分布，而后者被压缩到零附近。TSTR 评估可以检验特征间依赖是否保留到下游任务中；
#    即使边际分布不匹配，TSTR 结果也可能看起来可以接受。
#
# | 生成器 | 优势 | 弱点 |
# |-----------|----------|----------|
# | GReaT (LLM) | 混合类型，无需分布假设 | 速度慢、成本高 |
# | TimeGAN | 时间动态性 | 仅支持连续数据 |
# | Tail-GAN | 聚焦尾部风险 | 设置复杂 |
# | Copula | 快速、简单 | 依赖分布假设 |
#
# **下一步**：参阅 [`07_dp_gan`](07_dp_gan.ipynb)，了解如何为合成数据生成增加差分隐私保证；当训练数据包含敏感记录时，这一点至关重要。
#
# **书籍**：第 5.7 节会深入讨论序列化思路，包括预训练带来的特征名称语义如何改善生成质量，以及 GReaT 与基于 GAN 的表格数据生成器
#（CTGAN、TVAE）的比较。

# %%
# 保存合成数据，与其他生成器保持一致
output_dir = get_output_dir(5, "great")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "great_etf_features.parquet"
synthetic_df.to_parquet(output_path)
print(f"\nSaved GReaT synthetic data to {output_path}")

print("\nGReaT notebook complete!")

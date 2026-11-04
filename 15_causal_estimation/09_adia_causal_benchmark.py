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
# <a id="causal-discovery-under-a-simulator-lessons-from-the-adia-lab-challenge"></a>
#
# # 在模拟器设定下进行因果发现：ADIA Lab 挑战赛的启示
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
#
# 本 notebook 将 **ADIA Lab Causal Discovery Challenge**（Olivetti 等，2026）作为一个**兼具警示和澄清作用的例子**，探讨合成基准能够以及不能够说明哪些因果发现问题。
#
# **关键见解**：ADIA 最适合被理解为一个**已知模拟器族下的摊销推断**基准，而不是通常科学意义上“AI 能发现因果结构”的证据。监督模型之所以获胜，是因为它们学会了模拟器中从依赖模式到标签的映射，而不是因为它们发现了因果关系。
#
# **ADIA 展示了什么**：
# - 如果拥有来自同一数据生成过程的大量带标签数据集-DAG 对，那么对于来自该模拟器族的新样本，监督方法可能比经典发现方法获得更高准确率。
#
# **ADIA 并未展示什么**：
# - 仅凭观测数据就足以可靠地发现因果关系。
# - 这些模型能够迁移到存在未测量混杂、非平稳性和内生抽样的真实金融数据。
#
# **学习目标**：
# - LO1：理解监督式因果发现适用的“特殊设定”。
# - LO2：认识合成基准为何可能产生误导（“varsortability”批评）。
# - LO3：将发现结果用作提出假设的依据，而非最终答案。
# - LO4：将因果假设纳入适用于金融问题的验证流程。
#
# **教材参考**：第 15 章第 15.6 节（从观测数据中进行因果发现）。
#
# **预备条件**：`07_tigramite_time_series` 和 `08_neural_causal_discovery`。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 设置与配置

# %% [markdown]
# **先导入 `lightgbm`，再导入 `scikit-learn`，顺序很重要。**两者各自携带 OpenMP 运行时，整个进程会使用先加载的那个。在 macOS ARM64 上，如果先加载了 scikit-learn 的 `libomp`，LightGBM 下一次多线程拟合就会在 OpenMP 线程挂起路径中触发段错误，导致内核退出且没有回溯信息。下方训练单元旁的 `import
# lightgbm` 无法补救这一问题——届时模块加载顺序的竞争已经结束——因此这里先建立绑定，并在训练单元旁再次写明。pre-commit 钩子会检查导入顺序。

# %%
"""模拟器设定下的因果发现：ADIA Lab 挑战赛的启示。"""

import lightgbm as lgb  # noqa: F401  # 为确保 OpenMP 加载顺序而先导入；见上方说明。
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
N_DATASETS = 2000
N_SAMPLES = 1000
N_SPLITS = 5
SEED = 42
N_ESTIMATORS = 500

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="2-what-adia-actually-measures-and-what-it-doesnt"></a>
#
# ## 2. ADIA 实际衡量什么（以及不衡量什么）
#
# <a id="the-special-setting"></a>
#
# ### 特殊设定
#
# ADIA 挑战赛处于一种**“特殊设定”**中，与现实世界的因果发现有根本区别：
#
# 1. 来自同一数据生成过程的**大量带标签数据集-DAG 对**。
# 2. **评分会将预测 DAG 简化为角色分类**（围绕 X 和 Y 的 8 种类别）。
# 3. **合成数据**中不存在未测量混杂、测量误差或非平稳性。
#
# 这种设计将“因果发现”转化为**高维模式识别**：学习从样本层面的依赖模式到角色标签的映射；由于模拟器稳定，该映射也稳定。
#
# <a id="why-supervised-learning-wins-here"></a>
#
# ### 为什么监督学习在此处表现更好
#
# 监督模型占优，原因如下：
#
# 1. **训练标签绕过了可识别性瓶颈**：学习器无需解决可识别性问题，只需学习稳定的统计特征。
# 2. **任务范围更窄**：对一跳邻域进行角色分类，比重建一个达到 Markov 等价类层次的完整 DAG 更容易。
# 3. **混合方案将经典方法的输出用作特征**：先运行 PC/NOTEARS，再将其输出作为提升树的输入，作为经典发现结果的特征工程。
#
# <a id="the-varsortability-critique"></a>
#
# ### “Varsortability”批评
#
# Reisach 等（2021）警告，合成 DAG 基准可能被“钻空子”，因为常见模拟方案会产生与因果顺序相关的伪特征。模型可能通过学习**模拟器的特殊之处，而非可迁移的因果原理**来获胜。
#
# <a id="what-this-does-not-show"></a>
#
# ### 这并未说明什么
#
# ADIA **并不**支持“现实中的观测数据足以可靠地发现因果关系”这一论断。较难的问题在此被刻意排除：
#
# - 未测量混杂（合成数据中不存在）。
# - 测量误差、非平稳性和市场状态变化。
# - 反馈回路和同时性。
# - 选择效应和内生抽样。
# - 时间顺序约束和混合频率。
#
# ---
#
# <a id="3-the-8-causal-categories"></a>
#
# ## 3. 8 种因果类别
#
# ADIA 挑战赛针对 DAG 中每个变量相对于指定处理变量（X）和结果变量（Y）的关系，定义了**8 种因果类别**：
#
# | 类别 | 描述 | DAG 中的位置 |
# |------|------|--------------|
# | **Confounder** | X 和 Y 的共同原因 | X ← Z → Y |
# | **Collider** | X 和 Y 的共同结果 | X → Z ← Y |
# | **Mediator** | 位于因果路径上 | X → Z → Y |
# | **Independent** | 不存在关系 | Z ⊥ (X,Y) |
# | **Cause of X** | X 的直接父节点 | Z → X |
# | **Consequence of X** | X 的直接子节点（不是 Y） | X → Z (Z ≠ Y) |
# | **Cause of Y** | Y 的直接父节点（不是 X） | Z → Y (Z ≠ X) |
# | **Consequence of Y** | Y 的直接子节点 | Y → Z |
#
# **难点所在**：仅凭观测数据区分这些类别，需要推断底层因果结构；这正是 PC 和 NOTEARS 等传统算法难以处理的问题。

# %%
# 定义 8 种因果类别。
CAUSAL_CATEGORIES = {
    0: "Confounder",  # X 和 Y 的共同原因。
    1: "Collider",  # X 和 Y 的共同结果。
    2: "Mediator",  # 位于 X → M → Y 的因果路径上。
    3: "Independent",  # 不存在因果关系。
    4: "Cause of X",  # 处理变量的直接原因。
    5: "Consequence of X",  # 处理变量的直接结果（不是 Y）。
    6: "Cause of Y",  # 结果变量的直接原因（不是 X）。
    7: "Consequence of Y",  # 结果变量的直接结果。
}

# %% [markdown]
# <a id="4-generate-synthetic-training-data-with-known-dags"></a>
#
# ## 4. 生成具有已知 DAG 的合成训练数据
#
# ADIA 挑战赛提供了 25,000 个带有真值 DAG 的训练数据集。我们自行生成合成数据来演示这一方法。
#
# **数据生成流程**：
# 1. 生成包含 5–8 个变量且拓扑顺序随机的随机 DAG。
# 2. 指定处理变量（X）和结果变量（Y），并强制加入挑战赛要求的 X → Y 边。
# 3. 将其他每个变量归类为 8 种类别之一。
# 4. 根据 DAG 生成观测数据。
# 5. 创建带标签的训练样本。


# %% [markdown]
# <a id="generate-random-dags"></a>
#
# ### 生成随机 DAG
#
# 随机拓扑排列能够保证图无环，同时避免变量的数值列位置泄露其位于上游还是下游。


# %%
def generate_random_dag(n_vars: int, edge_prob: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """生成随机 DAG 并返回其隐藏的拓扑顺序。"""
    order = np.random.permutation(n_vars)
    W = np.zeros((n_vars, n_vars))
    for source_pos in range(n_vars):
        for target_pos in range(source_pos + 1, n_vars):
            if np.random.random() < edge_prob:
                W[order[source_pos], order[target_pos]] = 1
    return W, order


# %% [markdown]
# <a id="classify-variable-roles"></a>
#
# ### 对变量角色分类
#
# 给定一个 DAG，根据上方定义的 8 种因果类别，将每个变量 Z 相对于处理变量 X 和结果变量 Y 进行分类。


# %%
def classify_variable(W: np.ndarray, x_idx: int, y_idx: int, z_idx: int) -> int:
    """将变量 Z 按其相对于处理变量 X 和结果变量 Y 的关系分类，返回类别 0–7。"""
    z_causes_x = W[z_idx, x_idx] == 1
    x_causes_z = W[x_idx, z_idx] == 1
    z_causes_y = W[z_idx, y_idx] == 1
    y_causes_z = W[y_idx, z_idx] == 1

    is_mediator = x_causes_z and z_causes_y
    is_confounder = z_causes_x and z_causes_y
    is_collider = x_causes_z and y_causes_z

    if is_confounder:
        return 0
    elif is_collider:
        return 1
    elif is_mediator:
        return 2
    elif z_causes_x and not z_causes_y:
        return 4  # 仅为 X 的原因。
    elif x_causes_z and not z_causes_y and not y_causes_z:
        return 5  # X 的结果。
    elif z_causes_y and not z_causes_x:
        return 6  # 仅为 Y 的原因。
    elif y_causes_z:
        return 7  # Y 的结果。
    else:
        return 3  # 独立。


# %% [markdown]
# <a id="generate-data-from-dag"></a>
#
# ### 根据 DAG 生成数据
#
# 按照线性高斯 DAG 隐含的拓扑顺序生成观测数据。


# %%
def generate_data_from_dag(
    W: np.ndarray,
    order: np.ndarray,
    n_samples: int = 1000,
    noise_scale: float = 1.0,
) -> np.ndarray:
    """根据线性高斯 DAG 生成观测数据。"""
    n_vars = W.shape[0]
    W_weighted = W * np.random.uniform(0.5, 1.5, size=W.shape)

    X = np.zeros((n_samples, n_vars))
    for j in order:
        parents = np.where(W_weighted[:, j] > 0)[0]
        noise = np.random.randn(n_samples) * noise_scale
        if len(parents) == 0:
            X[:, j] = noise
        else:
            X[:, j] = X[:, parents] @ W_weighted[parents, j] + noise

    return X


# %% [markdown]
# <a id="synthetic-training-dataset-generator"></a>
#
# ### 合成训练数据集生成器
#
# 构建 DAG 随机化的数据集，并标注变量角色，用于对因果结构类别进行监督分类。


# %%
def generate_training_dataset(
    n_datasets: int = 1000,
    min_vars: int = 5,
    max_vars: int = 8,
    n_samples: int = 1000,
) -> tuple[list, list, list]:
    """生成包含已知因果类别的合成训练数据。

    返回：
        datasets：数据矩阵列表。
        labels：标签数组列表（每个非 X、Y 变量对应一个标签）。
        metadata：(W, x_idx, y_idx) 元组列表。
    """
    datasets = []
    labels = []
    metadata = []

    for _ in range(n_datasets):
        n_vars = np.random.randint(min_vars, max_vars + 1)
        W, order = generate_random_dag(n_vars, edge_prob=0.35)
        x_pos, y_pos = sorted(np.random.choice(n_vars, size=2, replace=False))
        x_idx, y_idx = order[x_pos], order[y_pos]
        W[x_idx, y_idx] = 1
        X = generate_data_from_dag(W, order, n_samples)

        dataset_labels = []
        for z_idx in range(n_vars):
            if z_idx in (x_idx, y_idx):
                continue
            category = classify_variable(W, x_idx, y_idx, z_idx)
            dataset_labels.append((z_idx, category))

        datasets.append(X)
        labels.append(dataset_labels)
        metadata.append((W, x_idx, y_idx))

    return datasets, labels, metadata


# %%
datasets, labels, metadata = generate_training_dataset(
    n_datasets=N_DATASETS,
    min_vars=5,
    max_vars=8,
    n_samples=N_SAMPLES,
)

all_labels = [category for label_list in labels for _, category in label_list]
label_counts = np.bincount(all_labels, minlength=len(CAUSAL_CATEGORIES))

print(f"Generated {len(datasets):,} DAG datasets with {len(all_labels):,} labeled nodes")
print(f"Challenge invariant X -> Y satisfied: {all(W[x, y] == 1 for W, x, y in metadata)}")

# %% [markdown]
# <a id="5-feature-engineering-statistical-signatures-of-causal-roles"></a>
#
# ## 5. 特征工程：因果角色的统计特征
#
# 竞赛中的优秀方案结合了人工构造的统计特征和学习得到的表示。这个精简的替代实现使用四类特征：
#
# 1. **相关性统计量**：Pearson、Spearman 和偏相关。
# 2. **条件独立性**：CI 检验 p 值、条件相关系数。
# 3. **回归诊断**：方向性系数和拟合统计量。
# 4. **分布形态**：方差、偏度和峰度。
#
# 我们有意排除数值列位置。由于模拟器采用随机拓扑顺序，变量标识符不能泄露其位于上游还是下游。


# %%
def compute_partial_correlation(data: np.ndarray, i: int, j: int, conditioning_set: list) -> float:
    """给定条件变量集合，计算变量 i 和 j 的偏相关系数。"""
    if len(conditioning_set) == 0:
        return np.corrcoef(data[:, i], data[:, j])[0, 1]

    from sklearn.linear_model import LinearRegression

    X_cond = data[:, conditioning_set]
    resid_i = data[:, i] - LinearRegression().fit(X_cond, data[:, i]).predict(X_cond)
    resid_j = data[:, j] - LinearRegression().fit(X_cond, data[:, j]).predict(X_cond)
    return np.corrcoef(resid_i, resid_j)[0, 1]


# %% [markdown]
# <a id="conditional-independence-test-feature"></a>
#
# ### 条件独立性检验特征
#
# 经 Fisher-z 转换的偏相关检验，作为 ADIA 基准分类器的核心人工构造特征。


# %%
def ci_test_pvalue(data: np.ndarray, i: int, j: int, conditioning_set: list) -> float:
    """返回条件独立性检验的 Fisher-z p 值。"""
    n, k = len(data), len(conditioning_set)
    partial_corr = compute_partial_correlation(data, i, j, conditioning_set)

    if np.isnan(partial_corr) or abs(partial_corr) >= 1:
        return 1.0

    z = 0.5 * np.log((1 + partial_corr) / (1 - partial_corr))
    z_stat = abs(z) / (1.0 / np.sqrt(n - k - 3))
    return 2 * stats.norm.sf(z_stat)


# %% [markdown]
# <a id="core-feature-extraction"></a>
#
# ### 核心特征提取
#
# 提取相关系数、偏相关系数、CI 检验 p 值和回归特征。


# %%
def _extract_correlation_features(data, x_idx, y_idx, z_idx):
    """提取相关系数、偏相关系数和 CI 检验 p 值。"""
    f = {}
    f["corr_z_x"] = np.corrcoef(data[:, z_idx], data[:, x_idx])[0, 1]
    f["corr_z_y"] = np.corrcoef(data[:, z_idx], data[:, y_idx])[0, 1]
    f["corr_x_y"] = np.corrcoef(data[:, x_idx], data[:, y_idx])[0, 1]
    f["abs_corr_z_x"] = abs(f["corr_z_x"])
    f["abs_corr_z_y"] = abs(f["corr_z_y"])

    f["partial_z_x_given_y"] = compute_partial_correlation(data, z_idx, x_idx, [y_idx])
    f["partial_z_y_given_x"] = compute_partial_correlation(data, z_idx, y_idx, [x_idx])
    f["partial_x_y_given_z"] = compute_partial_correlation(data, x_idx, y_idx, [z_idx])

    f["ci_pvalue_z_x"] = ci_test_pvalue(data, z_idx, x_idx, [])
    f["ci_pvalue_z_y"] = ci_test_pvalue(data, z_idx, y_idx, [])
    f["ci_pvalue_z_x_given_y"] = ci_test_pvalue(data, z_idx, x_idx, [y_idx])
    f["ci_pvalue_z_y_given_x"] = ci_test_pvalue(data, z_idx, y_idx, [x_idx])
    f["ci_pvalue_x_y_given_z"] = ci_test_pvalue(data, x_idx, y_idx, [z_idx])
    return f


# %% [markdown]
# <a id="regression-and-statistical-features"></a>
#
# ### 回归与统计特征
#
# 使用回归系数表示方向，并提取高阶分布统计量。


# %%
def extract_features(data: np.ndarray, x_idx: int, y_idx: int, z_idx: int) -> dict:
    """提取所有特征，用于按 Z 相对于 X 和 Y 的关系进行分类。"""
    from sklearn.linear_model import LinearRegression

    features = _extract_correlation_features(data, x_idx, y_idx, z_idx)

    # 回归系数（方向指标）。
    for src, tgt, prefix in [
        (z_idx, x_idx, "z_to_x"),
        (x_idx, z_idx, "x_to_z"),
        (z_idx, y_idx, "z_to_y"),
        (y_idx, z_idx, "y_to_z"),
    ]:
        m = LinearRegression().fit(data[:, [src]], data[:, tgt])
        features[f"reg_coef_{prefix}"] = m.coef_[0]
        features[f"reg_r2_{prefix}"] = m.score(data[:, [src]], data[:, tgt])

    # 高阶统计量。
    features["skew_z"] = stats.skew(data[:, z_idx])
    features["kurtosis_z"] = stats.kurtosis(data[:, z_idx])
    features["skew_x"] = stats.skew(data[:, x_idx])
    features["skew_y"] = stats.skew(data[:, y_idx])

    # 方差比。
    features["var_z"] = np.var(data[:, z_idx])
    features["var_ratio_z_x"] = np.var(data[:, z_idx]) / (np.var(data[:, x_idx]) + 1e-10)
    features["var_ratio_z_y"] = np.var(data[:, z_idx]) / (np.var(data[:, y_idx]) + 1e-10)

    # Spearman 秩相关。
    features["spearman_z_x"] = stats.spearmanr(data[:, z_idx], data[:, x_idx])[0]
    features["spearman_z_y"] = stats.spearmanr(data[:, z_idx], data[:, y_idx])[0]

    for key, value in features.items():
        if not np.isfinite(value):
            features[key] = 0.0
    return features


# %% [markdown]
# 特征矩阵以 pandas 数据框而非普通数组的形式传给 LightGBM，使模型拟合和预测时使用相同的特征名称。无论如何，LightGBM 的 sklearn 封装都会设置 `feature_names_in_`；若传入数组，它会生成 `Column_0` 到 `Column_n` 这样的名称，随后 scikit-learn 每次预测时都会警告传入的数组没有名称。使用真实特征名也能让增益重要性结果带有明确标签。

# %%
all_features = []
all_targets = []
all_dataset_ids = []

for dataset_id, (data, label_list, (W, x_idx, y_idx)) in enumerate(
    zip(datasets, labels, metadata, strict=True)
):
    for z_idx, category in label_list:
        features = extract_features(data, x_idx, y_idx, z_idx)
        all_features.append(features)
        all_targets.append(category)
        all_dataset_ids.append(dataset_id)

    if (dataset_id + 1) % 500 == 0:
        print(f"  Processed {dataset_id + 1}/{len(datasets)} datasets")

feature_df = pl.DataFrame(all_features)
X_train = feature_df.to_pandas()  # 使用带名称的列；见上方说明。
y_train = np.array(all_targets)
groups = np.array(all_dataset_ids)

print(f"\nFeature matrix shape: {X_train.shape}")
print(f"Number of features: {feature_df.shape[1]}")

# %% [markdown]
# <a id="6-baseline-conditional-independence-heuristic"></a>
#
# ## 6. 基准方法：条件独立性启发式规则
#
# 在官方挑战赛中，传统的基于约束基准方法的平衡准确率约为五分之二。下方的简化规则并非 PC 算法：它将边际独立性和条件独立性检验直接映射到八种角色。该规则与监督模型在完全相同的模拟数据集上运行，为 notebook 提供一个基准。


# %%
def ci_heuristic_baseline(features: dict[str, float]) -> int:
    """将条件独立性检验映射为八种因果角色之一。"""
    alpha = 0.05
    p_zx = features["ci_pvalue_z_x"]
    p_zy = features["ci_pvalue_z_y"]
    p_zx_given_y = features["ci_pvalue_z_x_given_y"]
    p_zy_given_x = features["ci_pvalue_z_y_given_x"]
    p_xy_given_z = features["ci_pvalue_x_y_given_z"]

    if p_zx > alpha and p_zy > alpha:
        return 3  # 独立。
    if p_zx < alpha and p_zy < alpha:
        if p_xy_given_z > p_zx * p_zy:
            return 0  # 混杂因素。
        if p_zx_given_y > alpha and p_zy_given_x > alpha:
            return 2  # 中介变量。
    if p_zx < alpha and p_zy_given_x > alpha:
        return 4  # X 的原因。
    if p_zy < alpha and p_zx_given_y > alpha:
        return 6  # Y 的原因。
    if p_zx < alpha:
        return 5  # X 的结果。
    if p_zy < alpha:
        return 7  # Y 的结果。
    return 3  # 默认：独立。


# %%
baseline_predictions = [ci_heuristic_baseline(features) for features in all_features]
baseline_true_labels = all_targets

baseline_accuracy = balanced_accuracy_score(baseline_true_labels, baseline_predictions)
print(f"CI heuristic balanced accuracy: {baseline_accuracy:.1%}")

# %% [markdown]
# <a id="7-supervised-learning-group-isolated-lightgbm"></a>
#
# ## 7. 监督学习：按组隔离的 LightGBM
#
# 获胜方案使用了在 25,000 个带真实标签的数据集上训练的监督分类器。这里的分组交叉验证确保来自同一个模拟 DAG 的所有节点都处于同一折中。LightGBM 直接处理未缩放的特征，因此预处理状态不会跨越折边界。确定性的 CPU 训练固定了直方图布局、线程数和所有相关随机种子，使其能在锁定的环境中精确复现拟合模型。


# %%
import lightgbm as lgb

# %%
cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
n_estimators = N_ESTIMATORS

# %%
all_oof_preds = np.zeros(len(y_train), dtype=int)
fold_scores = []
fold_importances = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups)):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]
    assert not set(groups[train_idx]).intersection(groups[val_idx])

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.1,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        seed=SEED,
        data_random_seed=SEED,
        feature_fraction_seed=SEED,
        bagging_seed=SEED,
        drop_seed=SEED,
        extra_seed=SEED,
        objective_seed=SEED,
        device_type="cpu",
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
        class_weight="balanced",
    )

    model.fit(X_tr, y_tr)
    fold_predictions = model.predict(X_val)
    all_oof_preds[val_idx] = fold_predictions
    fold_acc = balanced_accuracy_score(y_val, fold_predictions)
    fold_scores.append(fold_acc)
    gain = model.booster_.feature_importance(importance_type="gain")
    fold_importances.append(gain / gain.sum())
    print(f"  Fold {fold + 1}: Balanced Accuracy = {fold_acc:.1%}")

# %%
oof_accuracy = balanced_accuracy_score(y_train, all_oof_preds)
print(f"\nOverall OOF Balanced Accuracy: {oof_accuracy:.1%}")
print(f"Mean ± std across folds: {np.mean(fold_scores):.1%} ± {np.std(fold_scores):.1%}")
print("ADIA challenge, top reported score on the official data: 76.70%")

# %% [markdown]
# <a id="8-model-diagnostics"></a>
#
# ## 8. 模型诊断
#
# 各角色的准确率展示了监督式模式识别在哪些方面有所帮助，以及观测等价问题在哪些方面仍然难以解决。两种方法使用完全相同的生成数据集进行比较。

# %%
per_category_rows = []
baseline_true_arr = np.array(baseline_true_labels)
baseline_pred_arr = np.array(baseline_predictions)
for cat_idx, cat_name in CAUSAL_CATEGORIES.items():
    mask_baseline = baseline_true_arr == cat_idx
    baseline_acc = (baseline_pred_arr[mask_baseline] == cat_idx).mean()
    mask_sup = y_train == cat_idx
    sup_acc = (all_oof_preds[mask_sup] == cat_idx).mean()
    per_category_rows.append(
        {
            "Category": cat_name,
            "CI heuristic": baseline_acc,
            "Supervised": sup_acc,
            "Improvement": sup_acc - baseline_acc,
        }
    )

per_category_df = pl.DataFrame(per_category_rows)

# %% [markdown]
# <a id="fold-stable-feature-importance"></a>
#
# ### 跨折稳定的特征重要性
#
# 不同拟合树的增益重要性可能变化，因此图表报告五个训练折上的均值和标准差，而非单个全样本模型的结果。

# %%
importance_array = np.vstack(fold_importances)
importance_df = pl.DataFrame(
    {
        "Feature": feature_df.columns,
        "Mean gain share": importance_array.mean(axis=0),
        "Std gain share": importance_array.std(axis=0),
    }
).sort("Mean gain share", descending=True)

# %% [markdown]
# <a id="9-visual-evidence"></a>
#
# ## 9. 可视化证据
#
# <a id="the-simulator-is-imbalanced"></a>
#
# ### 模拟器类别分布不平衡
#
# 平衡准确率是更合适的指标，因为独立节点的频率远高于若干有方向的角色类别。原始准确率会让占比最大的类别主导结果。

# %%
category_tick_labels = [
    "Confounder",
    "Collider",
    "Mediator",
    "Independent",
    "Cause of X",
    "Effect of X",
    "Cause of Y",
    "Effect of Y",
]
category_compact_labels = [
    "Conf.",
    "Coll.",
    "Med.",
    "Indep.",
    "Cause X",
    "Effect X",
    "Cause Y",
    "Effect Y",
]
category_shares = label_counts / label_counts.sum()
largest_category = int(np.argmax(category_shares))

fig = go.Figure(
    go.Bar(
        x=category_tick_labels,
        y=category_shares,
        marker_color=[
            COLORS["amber"] if i == largest_category else COLORS["blue"]
            for i in range(len(category_tick_labels))
        ],
        text=[f"{share:.1%}" for share in category_shares],
        textposition="outside",
    )
)
fig.update_layout(
    title="Share of labeled nodes in each causal role",
    xaxis_title="Causal role",
    yaxis_title="Share of labeled nodes",
    yaxis=dict(range=[0, max(category_shares) * 1.18], tickformat=".0%"),
    margin=dict(b=100),
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Bar chart of the share of labeled nodes falling in each causal role, with the share "
    "printed above every bar and the largest role drawn in amber against blue for the rest. "
    "The roles are unevenly represented.",
)

# %% [markdown]
# <a id="supervision-helps-across-roles"></a>
#
# ### 监督学习对不同角色均有帮助
#
# 在相同数据集上比较每种角色，可以看出总体提升是否覆盖多个类别，还是由一个占主导的类别带来。

# %%
improved_count = int((per_category_df["Improvement"] > 0).sum())
fig = go.Figure()
for method, color in [("CI heuristic", COLORS["neutral"]), ("Supervised", COLORS["blue"])]:
    fig.add_trace(
        go.Bar(
            x=category_compact_labels,
            y=per_category_df[method].to_list(),
            name=method,
            marker_color=color,
        )
    )
fig.update_layout(
    title="Role accuracy of the CI heuristic and the supervised model",
    xaxis_title="Causal role",
    yaxis_title="Role accuracy",
    yaxis=dict(range=[0, 1], tickformat=".0%"),
    barmode="group",
    margin=dict(b=100, t=90),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Grouped bar chart with one pair of bars per causal role, the conditional-independence "
    "heuristic beside the supervised model, on a shared accuracy axis running from zero to "
    "one. A legend above the plot names the two methods. The heuristic's bar sits at or near "
    "zero on several roles, which are the ones its fixed rule never assigns.",
)

# %% [markdown]
# <a id="confusion-matrix"></a>
#
# ### 混淆矩阵
#
# 按行归一化的比率展示了监督训练后哪些角色仍然难以通过观测数据区分；悬停文本保留了底层计数。

# %%
conf_matrix = confusion_matrix(y_train, all_oof_preds)
conf_matrix_normalized = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)

fig = go.Figure(
    data=go.Heatmap(
        z=conf_matrix_normalized,
        x=category_tick_labels,
        y=category_tick_labels,
        colorscale=[
            [0.0, COLORS["silver"]],
            [0.5, COLORS["slate"]],
            [1.0, COLORS["blue"]],
        ],
        zmin=0,
        zmax=1,
        customdata=conf_matrix,
        texttemplate="%{z:.0%}",
        hovertemplate=(
            "True: %{y}<br>Predicted: %{x}<br>Count: %{customdata}<br>Rate: %{z:.1%}<extra></extra>"
        ),
    )
)
fig.update_layout(
    title="Row-normalized confusion matrix of the out-of-fold predictions",
    xaxis_title="Predicted category",
    yaxis_title="True category",
# Plotly 热力图从底部开始排列行，因此两个坐标轴的顺序相反，正确预测对角线也从左下延伸到右上。
    yaxis=dict(autorange="reversed"),
    height=560,
    margin=dict(l=115, b=100, t=90, r=60),
)
show_plotly_with_alt(
    fig,
    "Heatmap of the row-normalized confusion matrix over the causal roles, true category "
    "down the vertical axis and predicted category across the horizontal one in the same "
    "order, so the correct-prediction diagonal runs from the top left to the bottom right. "
    "Each cell prints its rate as a percentage of that true category's nodes and carries the "
    "underlying count in its hover label; darker cells are higher rates.",
)

# %% [markdown]
# <a id="feature-importance"></a>
#
# ### 特征重要性

# %%
top_features = importance_df.head(12).sort("Mean gain share")
top_feature_name = importance_df["Feature"][0].replace("_", " ")
top_feature_labels = [name.replace("_", " ") for name in top_features["Feature"]]
fig = go.Figure(
    data=go.Bar(
        x=top_features["Mean gain share"].to_list(),
        y=top_feature_labels,
        orientation="h",
        marker_color=COLORS["blue"],
        error_x=dict(
            type="data",
            array=top_features["Std gain share"].to_list(),
            color=COLORS["neutral"],
        ),
    )
)
fig.update_layout(
    title="Share of LightGBM gain carried by each feature",
    xaxis_title="Share of LightGBM gain across folds",
    yaxis_title="Feature",
    height=500,
    xaxis=dict(tickformat=".0%"),
    margin=dict(l=165, t=90),
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the twelve features carrying the largest share of LightGBM gain, "
    "largest at the top, each with a horizontal error bar giving its spread across the "
    "cross-validation folds. The axis is a percentage of total gain and the top features sit "
    "close together, so the ordering among them is within the error bars.",
)

# %% [markdown]
# <a id="method-comparison"></a>
#
# ### 方法比较
#
# 前两根柱对应本 notebook 的简化模拟器。第三根柱是挑战赛排名第一的提交在官方数据上报告的得分，作为外部背景信息，并非同类方法间的直接排名。

# %%
method_names = [
    "Local CI heuristic",
    "Local grouped-CV LightGBM",
    "ADIA top score (reported)",
]
method_scores = [baseline_accuracy, oof_accuracy, 0.7670]
method_colors = [COLORS["neutral"], COLORS["blue"], COLORS["amber"]]

fig = go.Figure(
    go.Bar(
        x=method_names,
        y=method_scores,
        marker_color=method_colors,
        text=[f"{score:.1%}" for score in method_scores],
        textposition="outside",
    )
)
fig.update_layout(
    title=(
        "Balanced accuracy of the two local methods and the reported ADIA score"
        "<br><sup>The ADIA score is external context, not a like-for-like comparison</sup>"
    ),
    xaxis_title="Method and benchmark",
    yaxis_title="Balanced accuracy",
    yaxis=dict(range=[0, 1], tickformat=".0%"),
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Bar chart of three balanced-accuracy scores with the value printed above each bar: the "
    "local conditional-independence heuristic, the local grouped-cross-validation LightGBM "
    "model, and the top score reported in the ADIA challenge. The third bar is drawn in amber "
    "to mark that it comes from a different dataset, and a subtitle under the title repeats "
    "that it is not a like-for-like comparison.",
)

# %% [markdown]
# <a id="10-results-reflection"></a>
#
# ## 10. 结果反思
#
# 本地得分是对来自本 notebook 模拟器的新数据集的折外估计，并不适用于真实市场数据。各折结果的离散程度和表现最弱的角色类别都体现了这一适用范围。

# %%
weakest_row = per_category_df.sort("Supervised").row(0, named=True)
display(
    Markdown(
        f"""
The supervised classifier reaches **{oof_accuracy:.1%} balanced accuracy** under grouped
cross-validation, compared with **{baseline_accuracy:.1%}** for the local CI heuristic. Its weakest
role is **{weakest_row["Category"]}** at **{weakest_row["Supervised"]:.1%}**. Because every dataset
comes from the same linear-Gaussian simulator family, this gap measures amortized inference under
that family. It is not an estimate of causal-discovery accuracy on financial time series.
"""
    )
)

# %% [markdown]
# <a id="11-further-reading-and-resources"></a>
#
# ## 11. 延伸阅读与资源
#
# <a id="adia-competition-resources"></a>
#
# ### ADIA 挑战赛资源
# - **论文**：Olivetti 等（2026），“Can AI Learn Causal Structure?”
# - **任务定义**：[CrunchDAO 挑战赛文档](https://docs.crunchdao.com/competitions/competitions/adia-lab-causal-discovery)
#
# <a id="critical-reading-benchmark-limitations"></a>
#
# ### 批判性阅读：基准测试的局限
# - **Reisach 等（2021）**，“Beware of the Simulated DAG! Causal Discovery Benchmarks
#   May Be Easy To Game.” [预印本](https://arxiv.org/abs/2102.13647)
#
# <a id="classical-causal-discovery-references"></a>
#
# ### 经典因果发现参考文献
# - Spirtes 等（2000），*Causation, Prediction, and Search*（PC 算法）。
# - Zheng 等（2018），“DAGs with NO TEARS”（NOTEARS）。
# - Runge 等（2019），“Detecting and Quantifying Causal Associations”（PCMCI）。
#
# <a id="12-key-takeaways"></a>
#
# ## 12. 主要结论
#
# - 分组交叉验证必须确保同一个模拟 DAG 中的所有节点都处于同一折。
# - ADIA 任务始终包含处理变量指向结果变量的边；省略该边会改变生成的依赖结构，使比较失效。
# - 监督式发现估计的是在同一模拟器族内的迁移能力，并不能证明其在未知金融数据生成过程中的因果有效性。
# - 特征重要性反映的是分类器采用的捷径和统计特征，而非生成图中的因果重要性。
# - 将发现的结构用作稳健性检验的假设。`10_case_study_insights` 将这一做法应用于本章的案例研究。
#
# 从观测数据中进行因果发现所依赖的假设见第 15 章第 15.6 节。

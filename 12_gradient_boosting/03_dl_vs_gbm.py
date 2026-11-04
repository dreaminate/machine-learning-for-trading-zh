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
# <a id="deep-learning-vs-gbms-for-tabular-financial-data"></a>
#
# # 表格金融数据上的深度学习与 GBM 比较
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 12 章，第 12.3 节**：表格数据的深度学习替代方法
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 在 ETF 案例研究中，将梯度提升机与现代深度学习方法比较，并衡量各 walk-forward 折上的 rank IC 和训练时间。该比较以实证证据支撑第 12.3 节的决策框架。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 在金融表格数据上比较 GBM、MLP、TabM 和 TabPFN
# - 跨多个 walk-forward 折评估模型，而非只使用单次切分
# - 理解深度学习何时相较 GBM 具有实际优势
# - 解读模型选择中的 IC 和训练时间权衡
#
# **预备条件**：需要案例研究特征 `case_studies/etfs/features/`，以及第 11 章配置生成的建模产物。
#
# <a id="models-compared"></a>
#
# ## 比较的模型
# 1. **LightGBM**：生产级 GBM 基线
# 2. **MLP**：PyTorch 神经网络（精简基线）
# 3. **TabM**：秩一适配器 MLP 集成（Gorishniy 等，ICLR 2025）
# 4. **TabPFN**：小型表格数据基础模型（若已安装）
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.3 节**：决策框架与基准讨论
# - **相关内容**：`02_gbm_comparison`（GBM 程序库比较）、`04_optuna_tuning`（HPO）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %%
"""比较深度学习与 GBM：评估梯度提升和现代深度学习在金融表格数据上的表现。"""

import os
import time
import warnings
from collections import defaultdict
from typing import Any

# 应在 scikit-learn 和 ml4t.diagnostic 之前加载 lightgbm 和 torch：进程会使用最先加载的 OpenMP
# runtime；否则，旧版 libcudart 会优先进行符号解析。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# LightGBM 在带 eval_set 的数组上拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。仅屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% tags=["parameters"]
# 0 = 全部折
MAX_FOLDS = 0
TABM_EPOCHS = 200
# 0 = 全部标的
MAX_SYMBOLS = 0
SEED = 42


# %%
set_global_seeds(SEED)
# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name()}")

# %% [markdown]
# <a id="2-load-etf-features"></a>
#
# ## 2. 加载 ETF 特征

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d", max_symbols=MAX_SYMBOLS)
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

n_folds = len(mds.splits)
if MAX_FOLDS > 0:
    n_folds = min(n_folds, MAX_FOLDS)

print(f"ETFs: {len(df):,} rows, {len(FEATURE_COLS)} features, {n_folds} walk-forward folds")


# %% [markdown]
# <a id="3-model-definitions"></a>
#
# ## 3. 定义模型
#
# <a id="tabm-rank-one-adapter-mlp-ensemble"></a>
#
# ### TabM：秩一适配器 MLP 集成
#
# TabM（Gorishniy 等，ICLR 2025）训练 $M$ 个共享权重矩阵、但通过秩一适配器区分的 MLP。每个线性层都会按成员分别通过一个向量缩放其输入和输出，因此后续非线性层会为各成员得到不同的预激活值，各成员也就对应输入的不同函数。训练损失是 $M$ 个成员损失的平均值，因此每个成员独立拟合目标，并沿不同方向过拟合；最终预测则对它们取平均。若将适配器放在最后一个非线性层之后，或对平均输出只训练一个损失，就仍然只是单个 MLP：$\mathrm{mean}_i(W_i (a_i \odot h)) = \mathrm{mean}_i(W_i \mathrm{diag}(a_i)) h$ 等价于对单一骨干网络进行一次线性读出。本 notebook 直接使用 PyTorch 实现这一核心思路。


# %% [markdown]
# <a id="tabm-architecture"></a>
#
# ### TabM 架构


# %%
class BatchEnsembleLinear(torch.nn.Module):
    """M 个成员以不同方式共用一个权重矩阵。

    每个成员 i 使用各自的秩一适配器 r_i、s_i 和偏置，计算 s_i * (W @ (r_i * x)) + b_i（BatchEnsemble；Wen 等，2020）。适配器分别作用于该层输入和输出，并位于后续非线性函数之前，以防止多个成员退化为一个有效模型。
    """

    def __init__(self, n_in, n_out, n_members):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n_out, n_in))
        torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        bound = 1.0 / n_in**0.5
        self.bias = torch.nn.Parameter(torch.empty(n_members, n_out).uniform_(-bound, bound))
        # 随机符号而非接近零的小随机数：接近零的适配器会使成员一开始几乎不工作，并导致所有成员重新学习相同的共享函数。
        signs = torch.randint(0, 2, (2, n_members, max(n_in, n_out))).float() * 2 - 1
        self.input_adapter = torch.nn.Parameter(signs[0, :, :n_in].clone())
        self.output_adapter = torch.nn.Parameter(signs[1, :, :n_out].clone())

    def forward(self, x):
        """将 (members, batch, n_in) 转为 (members, batch, n_out)。"""
        adapted = x * self.input_adapter.unsqueeze(1)
        return adapted @ self.weight.T * self.output_adapter.unsqueeze(1) + self.bias.unsqueeze(1)


class TabMModel(torch.nn.Module):
    """包含 M 个 MLP，共享权重矩阵并以秩一适配器彼此区分。"""

    def __init__(self, n_features, hidden_dim=64, n_members=8):
        super().__init__()
        self.n_members: int = int(n_members)
        self.hidden = torch.nn.ModuleList(
            [
                BatchEnsembleLinear(n_features, hidden_dim, self.n_members),
                BatchEnsembleLinear(hidden_dim, hidden_dim, self.n_members),
            ]
        )
        self.head = BatchEnsembleLinear(hidden_dim, 1, self.n_members)

    def forward_members(self, x):
        """将 (batch, n_features) 转为 (members, batch, 1)，作为损失函数的输入。"""
        h = x.unsqueeze(0).expand(self.n_members, -1, -1)
        for layer in self.hidden:
            h = torch.relu(layer(h))
        return self.head(h)

    def forward(self, x):
        return self.forward_members(x).mean(dim=0)  # 集成预测结果


# %% [markdown]
# <a id="tabm-training"></a>
#
# ### TabM 训练


# %%
def train_tabm(X_train, y_train, X_val, y_val, n_features, epochs=200, lr=1e-3, device="cpu"):
    """训练 TabM 并逐 epoch 追踪训练/验证 L1（MAE）损失；恢复验证损失最佳的检查点。"""
    torch.manual_seed(SEED)
    if device == "cuda" or (hasattr(device, "type") and device.type == "cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = TabMModel(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)
    Xv_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1).to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        members = model.forward_members(X_t)
        # 对 M 个成员各自的损失求平均，而非只计算成员预测平均值的损失：每个成员都必须独立拟合目标，成员平均值才有意义。
        train_loss = torch.nn.functional.l1_loss(
            members, y_t.unsqueeze(0).expand(model.n_members, -1, -1)
        )
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv_t)
            val_loss = torch.nn.functional.l1_loss(val_pred, yv_t)

        history["train_loss"].append(train_loss.item())
        history["val_loss"].append(val_loss.item())

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    history["best_val_loss"] = best_val_loss
    return model, history


# %% [markdown]
# <a id="tabm-inference"></a>
#
# ### TabM 推理


# %%
def predict_tabm(model, X_test, device="cpu"):
    """使用 TabM 模型生成预测。"""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        return model(X_t).cpu().numpy().ravel()


# %% [markdown]
# <a id="minimal-mlp-baseline-pytorch-gpu"></a>
#
# ### 精简 MLP 基线（PyTorch、GPU）
#
# 这是我们能构建的最简单神经网络：64-32 ReLU MLP，使用 Adam 和 L1（MAE）损失，并通过 PyTorch 实现在与 TabM 相同的 GPU 上运行。它就是本章所说的“精简神经网络基线”：参数少于 TabM、不进行集成，也没有架构技巧。使用与 TabM 相同的验证和提前停止框架。


# %%
class TorchMLPModel(torch.nn.Module):
    """用于表格回归的 64-32 ReLU MLP。"""

    def __init__(self, n_features: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_torch_mlp(
    X_train, y_train, X_val, y_val, n_features, epochs=200, lr=1e-3, patience=20, device="cpu"
):
    """训练 64-32 MLP，逐 epoch 追踪验证表现，并在验证损失趋于平稳时提前停止。"""
    torch.manual_seed(SEED)
    if device == "cuda" or (hasattr(device, "type") and device.type == "cuda"):
        torch.cuda.manual_seed_all(SEED)
    model = TorchMLPModel(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)
    Xv_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1).to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    epochs_since_best = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_t)
        train_loss = torch.nn.functional.l1_loss(pred, y_t)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv_t)
            val_loss = torch.nn.functional.l1_loss(val_pred, yv_t)

        history["train_loss"].append(train_loss.item())
        history["val_loss"].append(val_loss.item())

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    history["best_val_loss"] = best_val_loss
    history["stopped_at"] = epoch + 1
    return model, history


def predict_torch_mlp(model, X_test, device="cpu"):
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        return model(X_t).cpu().numpy().ravel()


# %% [markdown]
# <a id="4-walk-forward-evaluation"></a>
#
# ## 4. Walk-Forward 评估
#
# 我们在全部 walk-forward 折上评估各模型，收集逐折 IC 和训练时间。这与第 12.3 节强调的时间验证协议一致：对金融数据进行单次切分比较并不可靠。
#
# 我们不预先固定 epoch 数或树数量，而是从每折训练窗口的末端按时间顺序切出一段**验证区间**（占窗口的 `VAL_FRACTION`），拟合过程中将其留出：
#
# * **LightGBM**：使用 `eval_set=[(X_val, y_val)]` 和 `lgb.early_stopping(30)`；报告由提前停止选出的迭代次数（`best_iter`）。
# * **MLP**：使用精简的 PyTorch 64-32 ReLU MLP，在本次运行可用的设备上训练；训练循环与 TabM 相同，验证损失连续 `patience=20` 个 epoch 未改善时停止。
# * **TabM**：逐 epoch 跟踪训练和验证 L1（MAE）损失；预测时恢复验证集表现最好的检查点，并逐折报告 `best_epoch`。
#
# 三种可训练模型都使用 **L1（MAE）**损失，而非 MSE。在代码库的九案例 GBM 基准中，九个以回归为主的案例里有八个由 MAE 获得最高 IC（见 `12_case_study_insights` §3a），因为金融收益具有肥尾，平方误差损失会过度追逐少数大残差，反而损害 IC 所衡量的横截面排序能力。在当前切分结构下，使用 MSE（`regression_l2`）训练的 LightGBM 回归器仍能正常拟合，生成数十棵树和非退化预测；但其测试 IC 较低，在第 0 折甚至为负，而 MAE 模型为正。因此，此处所有可训练模型默认采用 MAE。
# * **TabPFN**：零样本方法，无需训练和验证。
#
# 测试区间始终严格留出，不会用于任何提前停止信号；因此报告的 IC 仍是公平的 walk-forward 估计。

# %%
# 神经网络模型的预处理流程（填补缺失值并缩放）
preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


# %% [markdown]
# <a id="tabpfn-evaluation"></a>
#
# ### 评估 TabPFN


# %% [markdown]
# TabPFN 的权重受许可协议限制，因此首次预测需要免费的 Prior Labs token：前往 https://ux.priorlabs.ai 注册、接受许可，并设置 `TABPFN_TOKEN`（见 `.env.example`）。该模型可免费用于本 notebook 这类研究和评估，商业用途不在免费使用范围内。如果缺少程序包或 token，本 notebook 会说明情况并继续运行；不影响其余三个模型之间的比较。

# %%
try:
    from tabpfn import TabPFNRegressor
    from tabpfn.errors import TabPFNError

    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    print("TabPFN not installed, skipping it. Install with: uv pip install tabpfn")


def _eval_tabpfn(
    X_train_scaled, y_train, X_test_scaled, y_test, dates_test, symbols_test, fold_idx
):
    max_samples = min(1000, len(X_train_scaled))
    start = time.time()
    tabpfn = TabPFNRegressor(n_estimators=4)
    tabpfn.fit(X_train_scaled[:max_samples], y_train[:max_samples])
    tabpfn_ic = cross_sectional_ic_mean(
        y_test, tabpfn.predict(X_test_scaled), dates_test, symbols_test
    )
    return f"TabPFN (n={max_samples})", {"ic": tabpfn_ic, "time": time.time() - start}


# %%
LGB_PARAMS: dict[str, Any] = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    objective="regression_l1",  # MAE 在 9 个 GBM 案例研究中的 8 个获得最高 IC（见 12_case_study_insights §3a）
    random_state=SEED,
    verbose=-1,
)
MLP_EPOCHS = 200  # 最大 epoch 数；验证损失持平时提前停止（patience 为 20）


# %% [markdown]
# <a id="fold-data-preparation"></a>
#
# ### 准备各折数据


# %%
VAL_FRACTION = 0.2  # 按时间顺序将训练数据最后 20% 作为验证集


def _get_fold_data(split, val_frac=VAL_FRACTION):
    """从训练窗口末端按时间顺序切出一段验证数据，供各模型在拟合过程中使用真实留出集进行监控。"""
    train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

    train_df = df.loc[train_mask].sort_values(date_col)
    n_train = len(train_df)
    n_val = max(int(n_train * val_frac), 1)
    inner_df = train_df.iloc[: n_train - n_val]
    val_df = train_df.iloc[n_train - n_val :]

    X_inner = inner_df[FEATURE_COLS].values
    y_inner = inner_df[mds.label_col].values
    X_val = val_df[FEATURE_COLS].values
    y_val = val_df[mds.label_col].values
    X_test = df.loc[test_mask, FEATURE_COLS].values
    y_test = df.loc[test_mask, mds.label_col].values
    dates_test = df.loc[test_mask, date_col].values
    symbols_test = df.loc[test_mask, mds.entity_cols[0]].values

    inner_valid = np.isfinite(y_inner)
    val_valid = np.isfinite(y_val)
    test_valid = np.isfinite(y_test)
    X_inner, y_inner = X_inner[inner_valid], y_inner[inner_valid]
    X_val, y_val = X_val[val_valid], y_val[val_valid]
    X_test, y_test = X_test[test_valid], y_test[test_valid]
    dates_test, symbols_test = dates_test[test_valid], symbols_test[test_valid]
    return X_inner, y_inner, X_val, y_val, X_test, y_test, dates_test, symbols_test


# %%
fold_inputs = []
for fold_idx in range(n_folds):
    split = mds.splits[fold_idx]
    fold_inputs.append((fold_idx, split, *_get_fold_data(split)))


# %%
fold_results = defaultdict(list)
tabm_histories = []  # 每折一个，用于学习曲线图

for (
    fold_idx,
    split,
    X_inner,
    y_inner,
    X_val,
    y_val,
    X_test,
    y_test,
    dates_test,
    symbols_test,
) in fold_inputs:
    print(
        f"\nFold {fold_idx + 1}/{n_folds}: "
        f"{len(X_inner):,} train / {len(X_val):,} val / {len(X_test):,} test  "
        f"({split['train_start']}→{split['val_end']})"
    )

    X_inner_scaled = preprocess.fit_transform(X_inner)
    X_val_scaled = preprocess.transform(X_val)
    X_test_scaled = preprocess.transform(X_test)

    # LightGBM：明确提供验证集并使用提前停止
    start = time.time()
    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS)
    lgb_model.fit(
        X_inner,
        y_inner,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgb_ic = cross_sectional_ic_mean(y_test, lgb_model.predict(X_test), dates_test, symbols_test)
    fold_results["LightGBM"].append(
        {
            "ic": lgb_ic,
            "time": time.time() - start,
            "best_iter": int(lgb_model.best_iteration_ or LGB_PARAMS["n_estimators"]),
        }
    )

    # MLP：在 GPU 上运行的 torch 实现，验证/提前停止框架与 TabM 相同
    start = time.time()
    mlp_model, mlp_history = train_torch_mlp(
        X_inner_scaled,
        y_inner,
        X_val_scaled,
        y_val,
        n_features=len(FEATURE_COLS),
        epochs=MLP_EPOCHS,
        device=device,
    )
    mlp_ic = cross_sectional_ic_mean(
        y_test,
        predict_torch_mlp(mlp_model, X_test_scaled, device=device),
        dates_test,
        symbols_test,
    )
    fold_results["MLP (64-32)"].append(
        {"ic": mlp_ic, "time": time.time() - start, "best_epoch": mlp_history["best_epoch"]}
    )

    # TabM：逐 epoch 跟踪验证表现，并恢复最佳检查点
    start = time.time()
    tabm, history = train_tabm(
        X_inner_scaled,
        y_inner,
        X_val_scaled,
        y_val,
        n_features=len(FEATURE_COLS),
        epochs=TABM_EPOCHS,
        device=device,
    )
    tabm_ic = cross_sectional_ic_mean(
        y_test, predict_tabm(tabm, X_test_scaled, device=device), dates_test, symbols_test
    )
    fold_results["TabM (8-member)"].append(
        {"ic": tabm_ic, "time": time.time() - start, "best_epoch": history["best_epoch"]}
    )
    tabm_histories.append(history)

    # TabPFN：零样本推理，无需训练或验证
    if TABPFN_AVAILABLE:
        try:
            tabpfn_name, tabpfn_result = _eval_tabpfn(
                X_inner_scaled, y_inner, X_test_scaled, y_test, dates_test, symbols_test, fold_idx
            )
            if tabpfn_name and tabpfn_result:
                fold_results[tabpfn_name].append(tabpfn_result)
        except TabPFNError as exc:
            TABPFN_AVAILABLE = False
            print(
                "\nTabPFN skipped, it needs a free Prior Labs token to download "
                "its model weights:\n"
                "  1. Register at https://ux.priorlabs.ai and accept the license\n"
                "  2. Copy your API key from https://ux.priorlabs.ai/account\n"
                "  3. Set TABPFN_TOKEN in your .env (see .env.example)\n"
                f"  (reason: {type(exc).__name__})\n"
                "The GBM / MLP / TabM comparison below is unaffected."
            )

    for model_name in fold_results:
        r = fold_results[model_name][-1] if fold_results[model_name] else None
        if r and len(fold_results[model_name]) == fold_idx + 1:
            extra = ""
            if "best_iter" in r:
                extra = f"  best_iter={r['best_iter']}"
            elif "best_epoch" in r:
                extra = f"  best_epoch={r['best_epoch']}"
            print(f"  {model_name:<20s} IC={r['ic']:+.4f}  ({r['time']:.1f}s){extra}")


# %% [markdown]
# <a id="5-results-summary"></a>
#
# ## 5. 结果汇总

# %%
summary_rows = []
for model_name, folds in fold_results.items():
    ics = [f["ic"] for f in folds]
    times = [f["time"] for f in folds]
    row = {
        "model": model_name,
        "mean_ic": round(np.mean(ics), 4),
        "std_ic": round(np.std(ics), 4),
        "mean_time_s": round(np.mean(times), 2),
        "n_folds": len(folds),
    }
    # 汇总提前停止信号所决定的停止位置（适用时）
    if folds and "best_iter" in folds[0]:
        row["mean_best_iter"] = int(np.mean([f["best_iter"] for f in folds]))
    elif folds and "best_epoch" in folds[0]:
        row["mean_best_epoch"] = int(np.mean([f["best_epoch"] for f in folds]))
    summary_rows.append(row)

results_df = pl.DataFrame(summary_rows).sort("mean_ic", descending=True)
results_df

# %% [markdown]
# <a id="6-visualization"></a>
#
# ## 6. 可视化

# %%
models = results_df["model"].to_list()
mean_ics = results_df["mean_ic"].to_list()
std_ics = results_df["std_ic"].to_list()
mean_times = results_df["mean_time_s"].to_list()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# IC 比较
ax1 = axes[0]
bars1 = ax1.bar(range(len(models)), mean_ics, yerr=std_ics, capsize=4, color=COLORS["blue"])
ax1.set_xticks(range(len(models)))
ax1.set_xticklabels(models, rotation=15, ha="right")
ax1.set_ylabel("Rank IC (mean ± std)")
ax1.set_title("Mean rank IC by model, one standard deviation shown")
ax1.axhline(0, color="gray", linewidth=0.5)

# 训练时间比较
ax2 = axes[1]
bars2 = ax2.bar(range(len(models)), mean_times, color=COLORS["blue_light"])
ax2.set_xticks(range(len(models)))
ax2.set_xticklabels(models, rotation=15, ha="right")
ax2.set_ylabel("Training Time (seconds)")
ax2.set_title("Mean training time per fold")

show_with_alt(
    fig,
    "Two bar panels sharing a model axis. Left: mean rank IC across the walk-forward "
    "folds, one bar per model evaluated, with an error bar one standard deviation either "
    "side and a line at zero. Right: mean training time per fold in seconds.",
)

# %% [markdown]
# <a id="learning-curves-where-the-models-actually-stop"></a>
#
# ### 学习曲线：模型实际停止的位置
#
# 上方的 IC 表没有体现各模型*何时*收敛。每折训练窗口末端切出的验证区间提供三项证据：TabM 逐 epoch 的训练/验证 L1（MAE）轨迹（验证损失何时趋于饱和或开始回升）、LightGBM 逐折的 `best_iter`（提前停止触发的位置），以及 TabM 逐折的 `best_epoch`（实际用于预测的检查点）。对于 21 日前瞻收益这类高噪声目标，验证损失通常在几十个 epoch 或数百棵树内就趋于平缓；此后继续训练只会浪费计算资源或导致主动过拟合。

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# 面板 A：TabM 每个 epoch 的训练/验证 L1 损失，叠加所有数据折
ax_lc = axes[0]
for fold_idx, history in enumerate(tabm_histories):
    epochs_axis = np.arange(1, len(history["train_loss"]) + 1)
    ax_lc.plot(
        epochs_axis,
        history["train_loss"],
        color=COLORS["blue"],
        alpha=0.35,
        linewidth=1,
        label="TabM train" if fold_idx == 0 else None,
    )
    ax_lc.plot(
        epochs_axis,
        history["val_loss"],
        color=COLORS["amber"],
        alpha=0.7,
        linewidth=1.2,
        label="TabM val" if fold_idx == 0 else None,
    )
    ax_lc.axvline(history["best_epoch"], color=COLORS["amber"], alpha=0.15, linewidth=0.8)

ax_lc.set_xlabel("Epoch")
ax_lc.set_ylabel("L1 (MAE) loss")
ax_lc.set_title("TabM train and validation loss by epoch, one line per fold")
ax_lc.legend(fontsize=8, loc="upper right")

# 展示每个模型在各折实际停止的迭代位置。
ax_stop = axes[1]
lgb_best_iters = [r["best_iter"] for r in fold_results["LightGBM"]]
tabm_best_epochs = [r["best_epoch"] for r in fold_results["TabM (8-member)"]]
fold_axis = np.arange(1, n_folds + 1)
ax_stop.plot(
    fold_axis,
    lgb_best_iters,
    "o-",
    color=COLORS["blue"],
    label=f"LightGBM best_iter (cap {LGB_PARAMS['n_estimators']})",
)
ax_stop.plot(
    fold_axis,
    tabm_best_epochs,
    "s-",
    color=COLORS["amber"],
    label=f"TabM best_epoch (cap {TABM_EPOCHS})",
)
ax_stop.axhline(LGB_PARAMS["n_estimators"], color=COLORS["blue"], linestyle=":", alpha=0.4)
ax_stop.axhline(TABM_EPOCHS, color=COLORS["amber"], linestyle=":", alpha=0.4)
ax_stop.set_xlabel("Walk-forward fold")
ax_stop.set_ylabel("Stopping point")
ax_stop.set_title("Selected stopping point per fold, against each cap")
ax_stop.set_xticks(fold_axis)
ax_stop.legend(fontsize=8, loc="best")

show_with_alt(
    fig,
    "Two panels. Left: TabM's L1 loss against epoch, a grey line per fold for training and "
    "an amber line per fold for validation, with a faint vertical line at each fold's "
    "selected epoch, all of them at low epoch; the training lines descend after an "
    "unsettled first few epochs while most validation lines turn upward. Right: the "
    "stopping point each model reached on each fold, against a dotted "
    "line at that model's cap.",
)

# %% [markdown]
# 各模型在相同的折上进行评分，因此有意义的比较是逐折配对差值，而非两条误差带是否重叠。

# %% tags=["results"]
_fold_ic = {
    name: np.array([fold["ic"] for fold in folds]) for name, folds in fold_results.items() if folds
}
_baseline = "LightGBM"
_lines = []
for _name, _ics in _fold_ic.items():
    if _name == _baseline or len(_ics) != len(_fold_ic[_baseline]):
        continue
    _diff = _fold_ic[_baseline] - _ics
    _lines.append(
        f"- {_baseline} minus {_name}, per fold: mean {_diff.mean():+.4f}, "
        f"standard deviation {_diff.std(ddof=1):.4f}, ahead on "
        f"{int((_diff > 0).sum())} of {len(_diff)} folds."
    )
display(Markdown("\n".join(_lines)))

# %% [markdown]
# **解读要点。** 图中的误差条表示各模型在不同折之间的波动，且彼此大量重叠。但这不能据此判断优劣，因为三个模型在相同的折上评分：某一折对一个模型造成的影响，通常也会影响其他模型。因此，应关注每一折内部的模型差值。
#
# 上方结果单元报告了这些差值的均值、折间波动，以及差值符号保持一致的频率。应将其视为对八组配对数值的描述，而非统计检验。折间波动并不等于均值的不确定性；此处无法直接得到均值区间，因为各折来自相互重叠、连续相邻的训练窗口，而非独立抽样。该描述适合用来观察差值是否保持同一符号，以及差值大小相较折间变化幅度如何。
#
# 耗时面板无需统计检验。LightGBM 每折训练耗时仅为 TabM 的一小部分，并且每一折都远早于树数量上限停止；这一差异足够大，不会因硬件或负载而逆转。当两个模型的准确率差异处于噪声范围内时，拟合成本低一个数量级的模型，更适合频繁重新拟合。

# %% [markdown]
# <a id="7-when-to-use-deep-learning"></a>
#
# ## 7. 何时使用深度学习
#
# 第 12.3 节给出了决策框架；本 notebook 为其中关于高噪声横截面收益预测的部分提供证据。上方运行结果显示了四点，按结论确定性从高到低排列如下：
#
# - **训练成本差距很大。** LightGBM 每折训练耗时仅为 TabM 的一小部分，而且每折都会远早于树数量上限停止。这一差距足够大，不会因硬件或负载而逆转；它决定了你能以多高频率重新拟合。
# - **准确率差异只能通过配对方式解读。** 结果单元给出了逐折差值以及差值符号一致的频率。应查看这些数值，而非柱形高度；并将其视为描述性结果，而非决策依据。
# - **精简 MLP 是性能下限，不是竞争者。** 设置这一模型是为了展示模型容量本身在金融表格数据上的作用；这是第 12.3 节论证的前提。
# - **若可获取受许可限制的权重，TabPFN 可作为调参前的低成本探测工具。** 如果缺少 token，本 notebook 会说明情况，并继续评估其余三个模型。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在相同的数据折上对模型评分，并在折内计算差值。** 本 notebook 中的所有模型都使用相同的 walk-forward 折，因此主导各模型误差条的折间波动大多相同，在计算差值时会相互抵消。若比较边际离散程度，就可能将这种高噪声比较误读为排名。进一步为配对差值计算区间，还需处理时间上相互重叠的数据折；本 notebook 不涉及此项分析。
#
# 2. **在肥尾目标上，损失函数会产生实际影响。** L1 按误差大小线性计罚；平方误差则可能让少数极端月份主导模型拟合。对于 21 日收益预测，这关系到模型拟合的是横截面特征，还是分布尾部。
#
# 3. **让数据决定迭代次数。** 这里两个模型家族都使用从训练窗口按时间切出的留出区间来提前停止；停止面板显示它们距离设定上限还有多远。固定 epoch 数或树数量相当于使用一个未经测量的超参数。
#
# 4. **准确率差异处于噪声范围内时，可依据重新拟合成本作出剩余的选择。** 这是操作层面的考量，而非统计结论；训练时间面板为此提供了依据。
#
# **下一步**：贝叶斯超参数优化见 `04_optuna_tuning`。

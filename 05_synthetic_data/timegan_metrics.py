"""TimeGAN 评估指标。

实现以下论文提出的评估协议：
Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
"Time-series Generative Adversarial Networks." NeurIPS 2019.

该协议也用于 GT-GAN，因为同一组指标适用于 GRU-ODE 生成器。

论文第 5.2 节规定：

1. 预测得分：训练事后 RNN 预测下一时点。
   - 在合成数据上训练、真实数据上测试，即采用 MAE 的 TSTR；
   - MAE 越低，合成数据的预测效用越高。

2. 判别得分：训练事后 RNN 二分类器区分真实与合成序列。
   - 准确率越低，两类序列越难区分，保真度越高。

本模块提供两种评估模式：

1. **Yoon 模式**（compute_predictive_score_yoon）：
   - 与 TimeGAN 官方仓库一致；
   - 以其他特征为输入，只预测最后一个特征；
   - 使用 sigmoid 输出的 GRU，要求数据标准化到 [0, 1]；
   - 报告原始 MAE。

2. **完整模式**（compute_predictive_score）：
   - 预测全部特征；
   - 比较 TSTR 与 TRTR 基准；
   - 报告 MAE 比率。

参考文献：[ref:NCTZ79FF] TimeGAN。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# 进度条会写入 stderr，papermill 会把每次重绘都记录为单独输出；一次训练曾在已提交 Notebook 中留下数千条此类输出。
# `verbose` 仍控制有用的 stdout 打印，这些输出值得保留。
# 在交互式会话中将此项设为 True，可观察长时间运行。
PROGRESS_BARS = False


class PostHocLSTMPredictor(nn.Module):
    """TimeGAN 论文采用的两层 LSTM 下一时点预测器。

    架构（第 5.2 节）：
    - 输入：形状为 (batch, seq_len, n_features) 的序列
    - 两层 LSTM，每层含 hidden_dim 个单元
    - 全连接输出层，输出 n_features 个特征
    - 根据历史时点预测下一时点

    用于计算预测得分（采用 MAE 的 TSTR）。
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行前向传播。

        参数：
            x：输入序列，形状为 (batch, seq_len, n_features)。

        返回：
            各位置的下一时点预测，形状为 (batch, seq_len, n_features)。
        """
        h, _ = self.lstm(x)
        return self.fc(h)


class PostHocLSTMDiscriminator(nn.Module):
    """TimeGAN 论文用于判别得分的两层 LSTM 分类器。

    架构（第 5.2 节）：
    - 输入：形状为 (batch, seq_len, n_features) 的序列
    - 两层 LSTM，每层含 hidden_dim 个单元
    - 全连接输出层，输出一个值，并经 sigmoid 进行二分类
    - 将真实序列分类为 1，合成序列分类为 0

    用于计算判别得分；分类准确率越低，合成数据保真度越高。
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行前向传播。

        参数：
            x：输入序列，形状为 (batch, seq_len, n_features)。

        返回：
            真实/合成分类 logit，形状为 (batch, 1)。
        """
        h, _ = self.lstm(x)
        # 使用最后一个隐藏状态进行分类
        return self.fc(h[:, -1, :])


class GRUPredictor(nn.Module):
    """与 TimeGAN 官方仓库一致的 GRU 预测器。

    架构：
    - 使用 GRU，而不是 LSTM
    - hidden_dim = dim // 2
    - 输出经 sigmoid 变换，要求数据标准化到 [0, 1]
    - 以其他特征为输入，预测最后一个特征
    """

    def __init__(self, input_dim: int, hidden_dim: int | None = None):
        super().__init__()
        # 论文设定 hidden_dim = int(dim/2)，其中 dim 为特征总数
        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 4)
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=1,  # 论文采用单层 GRU
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行前向传播。

        参数：
            x：输入序列，形状为 (batch, seq_len, n_features-1)
              注意：调用方已排除最后一个特征

        返回：
            经 sigmoid 变换的最后一个特征预测，形状为 (batch, seq_len, 1)。
        """
        h, _ = self.gru(x)
        return torch.sigmoid(self.fc(h))


class GRUDiscriminator(nn.Module):
    """用于 TimeGAN 评估的 GRU 判别器。

    架构为单层 GRU，hidden_dim = input_dim // 2。
    指标报告 |accuracy - 0.5|：0.0 表示无法区分，0.5 表示可轻易区分。
    """

    def __init__(self, input_dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 4)
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h[:, -1, :])


def compute_predictive_score_yoon(
    synthetic: np.ndarray,
    real: np.ndarray,
    iterations: int = 5000,
    batch_size: int = 128,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """按 Yoon 等（2019）计算预测得分。

    复现官方仓库的 metrics/predictive_metrics.py。

    方法：
    - 只用其他特征预测最后一个特征；
    - 使用 sigmoid 输出的 GRU，要求数据标准化到 [0, 1]；
    - 报告原始 MAE，不与基准比较。

    参数：
        synthetic：合成序列，形状为 (n_samples, seq_len, n_features)。
        real：用于评估的真实序列，形状相同。
        iterations：训练迭代次数，默认 5000。
        batch_size：批次大小，默认 128。
        device：'cuda' 或 'cpu'；为 None 时自动检测。
        quick_test：为 True 时减少测试迭代次数。
        verbose：是否打印进度。

    返回：
        含 mae、feature_idx 与 model 的字典。
    """
    if quick_test:
        iterations = min(100, iterations)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = synthetic.shape[-1]

    # 检查数据是否已标准化到 [0, 1]
    data_min, data_max = synthetic.min(), synthetic.max()
    if data_min < -0.1 or data_max > 1.1:
        if verbose:
            print(f"\nWARNING: Data range [{data_min:.2f}, {data_max:.2f}]")
            print("   Yoon metric expects [0, 1] normalized data.")
            print("   Results may not be comparable to paper.\n")

    if verbose:
        print("Predictive Score (Yoon et al.)")
        print(f"  Features: {n_features - 1} input → 1 output (last feature)")
        print(f"  Iterations: {iterations}, Batch size: {batch_size}")

    hidden_dim = max(n_features // 2, 4)
    model = GRUPredictor(n_features - 1, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.L1Loss()  # MAE 损失

    # 从合成数据构造训练样本。X 取除最后一个特征外的全部特征，并去掉最后时点；
    # Y 只取最后一个特征并向前错位一格，用于下一时点预测。
    def prepare_paper_data(data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """按论文方法构造 X 与 Y。"""
        # X: [:-1, :(dim-1)]，排除最后时点和最后一个特征
        X = torch.tensor(data[:, :-1, :-1], dtype=torch.float32)
        # Y: [1:, (dim-1)]，向前错位一格且只保留最后一个特征
        Y = torch.tensor(data[:, 1:, -1:], dtype=torch.float32)
        return X, Y

    X_train, Y_train = prepare_paper_data(synthetic)
    n_train = len(X_train)

    # 按迭代次数而非训练轮次运行训练循环
    model.train()
    iterator = tqdm(range(iterations), desc="Yoon Predictive", disable=not PROGRESS_BARS)
    for _ in iterator:
        # 按论文方法随机抽取小批次
        idx = np.random.permutation(n_train)[:batch_size]
        X_batch = X_train[idx].to(device)
        Y_batch = Y_train[idx].to(device)

        optimizer.zero_grad()
        Y_pred = model(X_batch)
        loss = criterion(Y_pred, Y_batch)
        loss.backward()
        optimizer.step()

        if verbose:
            iterator.set_postfix(loss=loss.item())

    # 在真实数据上评估
    model.eval()
    X_real, Y_real = prepare_paper_data(real)
    X_real = X_real.to(device)
    Y_real = Y_real.to(device)

    with torch.no_grad():
        Y_pred = model(X_real)
        mae = torch.abs(Y_pred - Y_real).mean().item()

    if verbose:
        print("\nPredictive Score (Yoon et al.):")
        print(f"  MAE on real data: {mae:.6f}")
        print("  (Paper reports ~0.04 for GOOG stock)")

    return {
        "mae": mae,
        "feature_idx": n_features - 1,
        "model": model,
    }


def compute_discriminative_score_yoon(
    real: np.ndarray,
    synthetic: np.ndarray,
    iterations: int = 2000,
    batch_size: int = 128,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """按 Yoon 等（2019）计算判别得分。

    指标：|accuracy - 0.5|；0.0 表示无法区分，0.5 表示可轻易区分。
    数据应通过 MinMax 标准化到 [0, 1]。

    参数：
        real：真实序列，形状为 (n_samples, seq_len, n_features)。
        synthetic：形状相同的合成序列。
        iterations：训练迭代次数，默认 2000。
        batch_size：批次大小，默认 128。
        device：'cuda' 或 'cpu'；为 None 时自动检测。
        quick_test：为 True 时减少测试迭代次数。
        verbose：是否打印进度。

    返回：
        含 score、accuracy 与 model 的字典。
    """
    if quick_test:
        iterations = min(100, iterations)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = real.shape[-1]

    # 数据未标准化时发出警告
    data_min, data_max = real.min(), real.max()
    if (data_min < -0.1 or data_max > 1.1) and verbose:
        print(f"WARNING: Data range [{data_min:.2f}, {data_max:.2f}] - expected [0, 1]")

    hidden_dim = max(n_features // 2, 4)
    model = GRUDiscriminator(n_features, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()

    # 平衡并合并两类数据集
    n_samples = min(len(real), len(synthetic))
    X = np.concatenate([real[:n_samples], synthetic[:n_samples]], axis=0)
    y = np.array([1] * n_samples + [0] * n_samples)

    # 随机打乱后按 70/30 切分
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    n_train = int(0.7 * len(X))
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    # 按迭代次数训练
    model.train()
    iterator = tqdm(range(iterations), desc="Discriminator", disable=not PROGRESS_BARS)
    for _ in iterator:
        idx = np.random.permutation(len(X_train_t))[:batch_size]
        X_batch = X_train_t[idx].to(device)
        y_batch = y_train_t[idx].to(device)

        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()

    # 评估
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_test_t.to(device))).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)

    accuracy = accuracy_score(y_test, preds)
    score = abs(accuracy - 0.5)

    if verbose:
        print(f"Discriminative: accuracy={accuracy:.1%}, score={score:.4f}")

    return {"score": score, "accuracy": accuracy, "model": model}


def compute_predictive_score(
    synthetic: np.ndarray,
    real_holdout: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """按 TimeGAN 论文第 5.2 节计算预测得分。

    评估协议：
    1. 在合成数据上训练 LSTM 预测器，预测下一时点；
    2. 在真实留出数据上用 MAE 评估；
    3. 与 TRTR 基准比较，即在真实数据上训练并测试。

    比率 TSTR_MAE / TRTR_MAE 衡量合成数据的效用：
    - 比率约为 1.0：合成数据保留了预测模式；
    - 比率远大于 1.0：合成数据丢失了时间结构。

    重要：评估前按特征分别标准化，防止成交量等高方差特征主导 MAE 计算。

    参数：
        synthetic：合成序列，形状为 (n_samples, seq_len, n_features)。
        real_holdout：生成器从未见过的真实留出序列。
        hidden_dim：LSTM 隐藏维度（论文取 128）。
        num_layers：LSTM 层数（论文取 2）。
        epochs：训练轮数。
        batch_size：批次大小。
        learning_rate：学习率。
        device：'cuda' 或 'cpu'；为 None 时自动检测。
        quick_test：为 True 时减少训练轮数，加快测试。
        verbose：是否打印进度。

    返回：
        含以下键的字典：
        - mae_tstr：在合成数据上训练、在真实数据上测试所得的 MAE（标准化后）；
        - mae_trtr：在真实数据上训练并测试所得的 MAE 基准（标准化后）；
        - ratio：mae_tstr / mae_trtr，越低越好，1.0 表示完美；
        - model_tstr：训练后的 TSTR 模型；
        - model_trtr：训练后的 TRTR 模型。
    """
    if quick_test:
        epochs = min(10, epochs)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = synthetic.shape[-1]

    # 按特征标准化，使各特征对 MAE 的贡献可比；均值与标准差由评估目标真实留出集估计
    holdout_flat = real_holdout.reshape(-1, n_features)
    feat_mean = holdout_flat.mean(axis=0, keepdims=True)
    feat_std = holdout_flat.std(axis=0, keepdims=True) + 1e-8

    if verbose:
        print("\nNormalizing data for fair evaluation...")
        print(f"  Feature means: {feat_mean.flatten()[:3]}... (showing first 3)")
        print(f"  Feature stds:  {feat_std.flatten()[:3]}... (showing first 3)")

    # 使用留出集统计量标准化全部数据
    synthetic_norm = (synthetic - feat_mean) / feat_std
    real_holdout_norm = (real_holdout - feat_mean) / feat_std

    # 将真实留出集切分为 TRTR 训练集与测试集
    n_holdout = len(real_holdout_norm)
    n_train_real = int(0.7 * n_holdout)
    real_train = real_holdout_norm[:n_train_real]
    real_test = real_holdout_norm[n_train_real:]

    def prepare_prediction_data(sequences: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """构造排除最后时点的 X，以及向前错位一格的 Y。"""
        X = torch.tensor(sequences[:, :-1, :], dtype=torch.float32)
        Y = torch.tensor(sequences[:, 1:, :], dtype=torch.float32)
        return X, Y

    def train_predictor(
        train_data: np.ndarray,
        n_epochs: int,
        desc: str,
    ) -> PostHocLSTMPredictor:
        """在给定数据上训练 LSTM 预测器。"""
        model = PostHocLSTMPredictor(n_features, hidden_dim, num_layers).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.L1Loss()  # MAE 损失

        X_train, Y_train = prepare_prediction_data(train_data)
        dataset = TensorDataset(X_train, Y_train)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        iterator = tqdm(range(n_epochs), desc=desc, disable=not PROGRESS_BARS)
        for _ in iterator:
            epoch_loss = 0.0
            for X_batch, Y_batch in loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)

                optimizer.zero_grad()
                Y_pred = model(X_batch)
                loss = criterion(Y_pred, Y_batch)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if verbose:
                iterator.set_postfix(loss=epoch_loss / len(loader))

        return model

    def evaluate_predictor(model: PostHocLSTMPredictor, test_data: np.ndarray) -> float:
        """在测试数据上评估 MAE。"""
        model.eval()
        X_test, Y_test = prepare_prediction_data(test_data)
        X_test, Y_test = X_test.to(device), Y_test.to(device)

        with torch.no_grad():
            Y_pred = model(X_test)
            mae = torch.abs(Y_pred - Y_test).mean().item()

        return mae

    # TSTR：在标准化合成数据上训练，在标准化真实数据上测试
    model_tstr = train_predictor(synthetic_norm, epochs, "TSTR Predictor")
    mae_tstr = evaluate_predictor(model_tstr, real_test)

    # TRTR：在真实数据上训练并测试，作为基准
    model_trtr = train_predictor(real_train, epochs, "TRTR Predictor")
    mae_trtr = evaluate_predictor(model_trtr, real_test)

    # 计算 TSTR/TRTR 比率
    ratio = mae_tstr / mae_trtr if mae_trtr > 0 else float("inf")

    if verbose:
        print("\nPredictive Score (MAE, lower is better):")
        print(f"  TRTR (baseline): {mae_trtr:.6f}")
        print(f"  TSTR (synthetic): {mae_tstr:.6f}")
        print(f"  Ratio (TSTR/TRTR): {ratio:.3f}")
        if ratio <= 1.1:
            print("  Assessment: [OK] Good utility")
        elif ratio <= 1.5:
            print("  Assessment: WARNING: Moderate utility")
        else:
            print("  Assessment: [FAIL] Poor utility")

    return {
        "mae_tstr": mae_tstr,
        "mae_trtr": mae_trtr,
        "ratio": ratio,
        "model_tstr": model_tstr,
        "model_trtr": model_trtr,
    }


def compute_discriminative_score(
    real: np.ndarray,
    synthetic: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """按 TimeGAN 论文第 5.2 节计算判别得分。

    评估协议：
    1. 训练 LSTM 分类器区分真实与合成序列；
    2. 在留出测试集上评估准确率；
    3. 准确率越低，两类数据越难区分，保真度越高。

    目标：准确率约为 50%，即无法区分。
    较好：准确率低于 70%。
    较差：准确率高于 85%。

    参数：
        real：真实序列，形状为 (n_samples, seq_len, n_features)。
        synthetic：形状相同的合成序列。
        hidden_dim：LSTM 隐藏维度（论文取 128）。
        num_layers：LSTM 层数（论文取 2）。
        epochs：训练轮数。
        batch_size：批次大小。
        learning_rate：学习率。
        device：'cuda' 或 'cpu'；为 None 时自动检测。
        quick_test：为 True 时减少训练轮数，加快测试。
        verbose：是否打印进度。

    返回：
        含以下键的字典：
        - accuracy：分类准确率，越低表示保真度越高；
        - auc：ROC AUC 得分；
        - model：训练后的判别器。
    """
    if quick_test:
        epochs = min(10, epochs)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    n_features = real.shape[-1]

    # 使用真实数据统计量按特征标准化
    real_flat = real.reshape(-1, n_features)
    feat_mean = real_flat.mean(axis=0, keepdims=True)
    feat_std = real_flat.std(axis=0, keepdims=True) + 1e-8

    real_norm = (real - feat_mean) / feat_std
    synth_norm = (synthetic - feat_mean) / feat_std

    # 平衡两类数据集规模
    n_samples = min(len(real_norm), len(synth_norm))
    real_subset = real_norm[:n_samples]
    synth_subset = synth_norm[:n_samples]

    # 按时间顺序固定切分 80/20，与基准方法一致；测试集包含两类数据的近期样本
    n_train = int(0.8 * n_samples)
    train_idx = np.arange(n_train)
    test_idx = np.arange(n_train, n_samples)

    # 分别为训练集和测试集堆叠真实与合成序列
    X_train = np.concatenate([real_subset[train_idx], synth_subset[train_idx]], axis=0)
    X_test = np.concatenate([real_subset[test_idx], synth_subset[test_idx]], axis=0)

    n_train_samples = len(train_idx)
    n_test_samples = len(test_idx)
    y_train = np.concatenate([np.ones(n_train_samples), np.zeros(n_train_samples)])
    y_test = np.concatenate([np.ones(n_test_samples), np.zeros(n_test_samples)])

    # 转换为张量
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # 创建数据加载器
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 初始化模型
    model = PostHocLSTMDiscriminator(n_features, hidden_dim, num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    # 训练循环
    model.train()
    iterator = tqdm(range(epochs), desc="Discriminator", disable=not PROGRESS_BARS)
    for _ in iterator:
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if verbose:
            iterator.set_postfix(loss=epoch_loss / len(train_loader))

    # 评估
    model.eval()
    X_test_t = X_test_t.to(device)

    with torch.no_grad():
        logits = model(X_test_t)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)

    accuracy = accuracy_score(y_test, preds)
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = 0.5

    if verbose:
        print("\nDiscriminative Score (lower accuracy = better):")
        print(f"  Accuracy: {accuracy:.1%}")
        print(f"  ROC AUC: {auc:.4f}")
        if accuracy <= 0.55:
            print("  Assessment: [OK] Excellent fidelity (indistinguishable)")
        elif accuracy <= 0.70:
            print("  Assessment: [OK] Good fidelity")
        elif accuracy <= 0.85:
            print("  Assessment: WARNING: Moderate fidelity")
        else:
            print("  Assessment: [FAIL] Poor fidelity (easily distinguished)")

    return {
        "accuracy": accuracy,
        "auc": auc,
        "model": model,
    }


def run_timegan_evaluation(
    synthetic: np.ndarray,
    real_train: np.ndarray,
    real_holdout: np.ndarray,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs_pred: int = 100,
    epochs_disc: int = 50,
    iterations_yoon: int = 5000,
    device: str | None = None,
    quick_test: bool = False,
    verbose: bool = True,
    include_yoon: bool = True,
) -> dict[str, Any]:
    """运行完整的 TimeGAN 评估套件。

    套件组合以下评估：
    1. 可选的 Yoon 预测得分：预测最后一个特征；
    2. 完整预测得分：全特征 TSTR，并与基准比较；
    3. 判别得分。

    参数：
        synthetic：生成器输出的合成序列。
        real_train：用于训练判别器的真实序列。
        real_holdout：用于预测评估的真实留出序列。
        hidden_dim：LSTM 隐藏维度。
        num_layers：LSTM 层数。
        epochs_pred：完整预测模型的训练轮数。
        epochs_disc：判别器训练轮数。
        iterations_yoon：Yoon 指标迭代次数，默认 5000。
        device：计算设备。
        quick_test：减少测试所用训练轮数或迭代次数。
        verbose：是否打印结果。
        include_yoon：为 True 时运行 Yoon 指标用于比较。

    返回：
        含 yoon、predictive、discriminative 与 summary 的字典。
    """
    if verbose:
        print("=" * 60)
        print("TimeGAN Evaluation Suite")
        print("=" * 60)
        print("\nReference: Yoon et al., NeurIPS 2019, Section 5.2")

    # 对齐样本数、序列长度与特征数
    min_samples = min(len(synthetic), len(real_train), len(real_holdout))
    min_seq_len = min(synthetic.shape[1], real_train.shape[1], real_holdout.shape[1])
    min_features = min(synthetic.shape[2], real_train.shape[2], real_holdout.shape[2])

    synthetic = synthetic[:min_samples, :min_seq_len, :min_features]
    real_train = real_train[:min_samples, :min_seq_len, :min_features]
    real_holdout = real_holdout[:min_samples, :min_seq_len, :min_features]

    results = {}

    # 1. Yoon 预测得分（可选）
    if include_yoon:
        if verbose:
            print("\n1. YOON PREDICTIVE SCORE")
            print("-" * 40)
            print("(Last-feature prediction per Yoon et al.)")
        yoon_results = compute_predictive_score_yoon(
            synthetic=synthetic,
            real=real_holdout,
            iterations=iterations_yoon,
            device=device,
            quick_test=quick_test,
            verbose=verbose,
        )
        results["yoon"] = yoon_results

    # 2. 完整预测得分
    if verbose:
        section_num = "2" if include_yoon else "1"
        print(f"\n{section_num}. COMPREHENSIVE PREDICTIVE SCORE (Utility)")
        print("-" * 40)
        print("(All-feature TSTR with TRTR baseline)")
    pred_results = compute_predictive_score(
        synthetic=synthetic,
        real_holdout=real_holdout,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        epochs=epochs_pred,
        device=device,
        quick_test=quick_test,
        verbose=verbose,
    )
    results["predictive"] = pred_results

    # 3. 判别得分
    if verbose:
        section_num = "3" if include_yoon else "2"
        print(f"\n{section_num}. DISCRIMINATIVE SCORE (Fidelity)")
        print("-" * 40)
    disc_results = compute_discriminative_score(
        real=real_train,
        synthetic=synthetic,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        epochs=epochs_disc,
        device=device,
        quick_test=quick_test,
        verbose=verbose,
    )
    results["discriminative"] = disc_results

    # 汇总结果
    if verbose:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)

        if include_yoon:
            print("\nYoon Metric (last-feature prediction):")
            print(f"  MAE on last feature: {yoon_results['mae']:.6f}")
            print("  (Paper reports ~0.04 for GOOG stock)")

        print("\nComprehensive Assessment:")
        print(f"  Predictive Score (MAE ratio): {pred_results['ratio']:.3f}")
        print(f"  Discriminative Score (accuracy): {disc_results['accuracy']:.1%}")

        # 综合判断
        pred_good = pred_results["ratio"] <= 1.2
        disc_good = disc_results["accuracy"] <= 0.70

        if pred_good and disc_good:
            print("\n  Overall: [OK] Generator passes both tests")
        elif pred_good or disc_good:
            print("\n  Overall: WARNING: Generator passes one test")
        else:
            print("\n  Overall: [FAIL] Generator fails both tests")

    # 构造摘要
    summary = {
        "mae_ratio": pred_results["ratio"],
        "disc_accuracy": disc_results["accuracy"],
        "disc_auc": disc_results["auc"],
    }
    if include_yoon:
        summary["yoon_mae"] = yoon_results["mae"]

    results["summary"] = summary
    return results


if __name__ == "__main__":
    # 使用随机数据进行快速测试
    print("TimeGAN Metrics Module - Quick Test")
    print("=" * 40)

    # 生成随机测试数据
    np.random.seed(42)
    n_samples = 100
    seq_len = 24
    n_features = 6

    real_train = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    real_holdout = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    synthetic = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)

    # 运行快速评估
    results = run_timegan_evaluation(
        synthetic=synthetic,
        real_train=real_train,
        real_holdout=real_holdout,
        quick_test=True,
        verbose=True,
    )

    print("\nTest completed successfully!")

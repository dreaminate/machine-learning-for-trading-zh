"""stage-04 ``04_model_based_features`` 笔记本共用的拟合模型辅助函数。

基于模型的特征是由 bar 数据估计出的参数的函数，因此估计窗口属于该特征的信息集。由此有两项内容应由所有笔记本共用，而非各自实现：
如何在每折内向前推断而不读取未来数据，以及如何排列拟合状态，使其含义在各折之间保持一致。

过去，每个需要这些功能的笔记本都各自复制了一份。特别是前向递推，曾有 6 份几乎逐字相同的实现，每份都调用私有的 ``hmmlearn`` 方法，
但其中只有 3 份对此作了说明——上游只需重命名一次，就会破坏全部 6 份实现，而相关说明只会出现在一半笔记本中。

此处没有引入新行为。每个辅助函数都复现笔记本原有实现；``tests/test_temporal.py`` 会并行运行笔记本实现与这些函数，并断言结果完全相同。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from scipy.signal import lfilter
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from case_studies.utils.artifact_digest import write_artifact

__all__ = [
    "HmmFit",
    "LiftedStream",
    "arima_one_step_forecast",
    "chain_worker_pool",
    "filtered_state_probs",
    "fit_hmm_kmeans_init",
    "fit_hmm_restarts",
    "fit_wasserstein_kmeans",
    "fold_feature_geometry",
    "garch11_conditional_volatility",
    "lift_stream",
    "refit_boundaries",
    "relabel_states",
    "sort_states_by_mean",
    "sort_states_by_variance",
    "walk_forward_feature",
    "wasserstein_barycenter_1d",
    "wasserstein_distance_1d",
    "write_model_based",
]

# 防止转移概率或初始概率为零时取对数。数值足够小，不会改变拟合概率，同时足以保证 log() 有限。
_LOG_FLOOR = 1e-300


@contextmanager
def chain_worker_pool(n_threads: int):
    """设置采样链工作进程的 BLAS 和 OpenMP 线程池大小，不改变当前进程的线程池。

    ``pm.sample(cores=...)`` 会通过 multiprocessing 的 forkserver 为每条采样链启动独立进程。这些子进程是新的解释器：它们自行导入 numpy
    和 scipy，并在导入时根据这些变量设置线程池。只有设置环境变量才能影响子进程——``threadpoolctl`` 只能重新配置调用解释器中已加载的
    线程池，而这些工作进程并不属于该解释器。对 sp500_options 的 SV 拟合实测，整个进程树的峰值线程数为：不设置时 113，在采样器外层使用
    ``threadpool_limits`` 时 115，使用此函数时 41。

    forkserver 会在第一次并行采样时启动，因此必须在此之前设置变量；随后恢复变量是安全的，因为 forkserver 此时已经启动，之后的采样会复用它。
    当前进程自身的线程池不受影响，因此笔记本其他拟合仍会沿用原有线程设置。

    线程池大小不会改变抽样。使用相同数据和种子、2,000 次抽样、2,000 次调参和 4 条链时，上述每种设置返回的 ``sigma_eta`` 数组都逐位相同；
    因此这是运行时设置，不纳入身份。相比之下，``case_studies/utils/causal.py`` 中的 ``DML_THREAD_LIMIT`` 会记录在已解析 spec 中，
    因为该处的归约顺序会改变估计值。
    """
    if n_threads < 1:
        raise ValueError("chain_worker_pool needs at least one thread per worker")
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, str(n_threads)))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def filtered_state_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    r"""通过前向递推计算过滤状态概率 :math:`P(z_t \mid x_{1:t})`。

    ``hmmlearn`` 的 ``predict_proba`` 返回*平滑后*的后验概率
    :math:`P(z_t \mid x_{1:T})`，它以整个序列为条件，包括 :math:`t` 之后的观测。若将其用作特征，就会产生前视：后续数据到达后，时点
    :math:`t` 的值也会改变。前向计算只以过去和当前数据为条件，符合生产环境中特征实际可获得的信息。

    ``model._compute_log_likelihood`` 是 ``hmmlearn`` 的**私有** API（截至 0.3.x 版本存在），也是本模块中唯一易受版本变化影响的调用。
    该调用在此处集中一次，而不是分散在 6 个调用点。

    它返回各状态的发射对数密度
    :math:`\log p(x_t \mid z_t = k)`, as an ``(n_samples, n_components)`` array. If a
    若未来版本移除该方法，就没有公开方法能返回该值：``score_samples`` 给出序列对数似然和*平滑后*后验概率，
    ``predict_proba`` 只给出平滑后后验概率，二者都不是发射项。替代方式是直接计算拟合高斯分布；第 ``k`` 列为
    ``scipy.stats.multivariate_normal(model.means_[k], model.covars_[k]).logpdf(X)``.

    Parameters
    ----------
    model
        已拟合的 ``GaussianHMM``。
    X
        按时间顺序排列的观测，形状为 ``(n_samples, n_features)``。

    Returns
    -------
    ndarray
        形状为 ``(n_samples, n_components)``，每行之和为 1。
    """
    framelogprob = model._compute_log_likelihood(X)
    n_samples = X.shape[0]
    n_components = model.n_components

    log_startprob = np.log(model.startprob_ + _LOG_FLOOR)
    log_transmat = np.log(model.transmat_ + _LOG_FLOOR)

    # 在对数域中累积：联合概率 P(z_t, x_{1:t}) 在普通线性域中经过几百个观测就会下溢为零，而此处的序列长度达到数千。
    fwdlattice = np.zeros((n_samples, n_components))
    fwdlattice[0] = log_startprob + framelogprob[0]
    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )

    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    return np.exp(fwdlattice - log_normalizer)


def garch11_conditional_volatility(
    returns: np.ndarray,
    *,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    backcast: float,
    gamma: float = 0.0,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    r"""计算 GARCH(1,1) 或 GJR-GARCH(1,1,1) 条件标准差，保证历史值不会因后续数据而改变。

    :math:`\sigma^2_t = \omega + (\alpha + \gamma \mathbb{1}[\epsilon_{t-1} < 0])
    \epsilon_{t-1}^2 + \beta \sigma^2_{t-1}`，其中 :math:`\epsilon_t = r_t - \mu`。每个输入观测对应一个值，单位与*收益*相同。
    ``gamma=0`` 表示对称模型；``arch`` 在 ``o=1`` 时拟合非对称项，本处拟合波动率模型的 4 个案例研究中有 3 个采用该项。

    **为何需要本函数，而不是使用 ``arch_model(...).fix(params)``。** 在前向滚动重新拟合计划下，递推会作用于一个序列前缀，该前缀截止于
    当前输出区块的末尾，且只保留区块自身的行。只有当 :math:`t` 时点的值仅取决于截至 :math:`t` 的观测、而不取决于传入数组中的其他内容时，
    这种做法才具有因果性。``arch`` 的结果对象不满足这一点，原因可从 ``ARCHModel.fix`` 中的一行代码看出：

    .. code-block:: python

        resids = self.resids(self.starting_values())   # NOT the parameters you fixed
        backcast = v.backcast(resids)
        var_bounds = v.variance_bounds(resids)

    初始值和边界均由传入数组的**估计均值**所对应的残差推导，因此在 ``mean="Constant"`` 下扩展样本会改变均值、backcast，以及初始值
    仍能影响到的每个结果。此处对照 ``arch==8.0.0``；在含方差突变的 2,000 个观测上实测，使用同一参数向量比较 1,500 个观测的前缀与完整样本：

    ================================  ==========================================================
    ``mean="Constant"``               样本均值 0.03496 -> 0.03007，backcast 0.57714 ->
                                      0.57637。**1,500 个共有行中有 128 行发生变化**，最大变化为
                                      0.064%；变化在序列开头最大，随后逐渐衰减至零。
    ``mean="Zero"``                   不估计任何均值，因此残差就是收益，初始值不会变化：**逐位相同**。
    ================================  ==========================================================

    因此 ``mean="Zero"`` 也不安全。``variance_bounds`` 使用两个全样本量对每一行进行截断：下界为 ``np.var(resids) / 1e8``，上界为
    ``1e7 * (1 + max(resids**2))``；无论均值设定如何，这两个值都会改变。上下界相差 6 个数量级，因此只有方差实际达到 1（退化拟合会
    出现这种情况）时才会改变输出值。取 :math:`\omega=10^{-8}, \alpha=0.02, \gamma=-0.30,
    \beta=0.90` 时，``arch`` 会接受该参数组合，
    但负收益日会*降低*方差；递推因而触及下界，**1,500 个共有行中有 1,498 行发生变化，最大变化达 64%**。原因是 500 个观测之后的
    冲击提高了 ``np.var(resids)``，进而抬高所有更早行所用的下界。

    因此，在估计均值下，对未来数据的依赖无条件存在；在零均值下，该问题恰好出现在原先被静默截断的拟合上。本函数改为从调用方接收初始值和
    边界，并在退化情况下抛出异常，而不是输出被截断的数值。

    **所有参数都必须来自当前区块之前的数据。** *backcast* 按 :math:`\omega + (\alpha + \gamma/2 + \beta) \cdot \mathrm{backcast}` 为递推
    提供初始值，其中减半的 :math:`\gamma` 表示对称冲击下非对称项的贡献；应传入估计窗口的残差平方均值，或使用 ``arch`` 自身的
    ``result.model.volatility.backcast(training_residuals)``。若提供 *bounds*，每一步都会截断 :math:`\sigma^2`，其方式与 ``arch`` 内部相同；
    应根据训练残差调用 ``result.model.volatility.variance_bounds`` 计算边界。此处不检查这两个值，因为传入数组延伸到
    区块末尾，仅凭数组内容无法判断初始值是否合法，还是读取了区块自身的行。

    **为何不能使用参数推导初始值。** :math:`\omega/(1-\alpha-\gamma/2-\beta)` 是系数所隐含的长期方差，完全不依赖任何观测；实测之前，
    此处一直使用它作为初始值。对抽样得到的 25 只 ``sp500_equity_option_analytics`` 证券拟合 GJR-GARCH 时，它以单一保护条件无法覆盖的两种
    方式失效。两次拟合的持久性为 1.0000，模型达到积分状态，此时比率为无穷大，任意截断都会令其变成 :math:`\omega \times 10^6`；且
    :math:`\beta=1` 意味着初始值的影响永不衰减，输出行误差达 56x。第三次拟合在数值上平稳，持久性为 0.9953，但
    :math:`\omega = 1.6 \times 10^{-8}`，因此参数推导的初始值为 :math:`3.4 \times 10^{-6}`，而数据支持的值为 2.283；递推进行到
    第 495 个观测时方差变为负值。仅凭持久性阈值无法发现第二种情况。无论优化器返回什么结果，只要初始值由估计窗口界定，就不会出现这两种问题。

    不提供 *bounds* 时，递推关于 :math:`\sigma^2` 呈线性，并由 ``scipy.signal.lfilter`` 计算，而不使用 Python 循环：每个区块、每个实体都
    要运行一次，每个笔记本会执行数万次，每次处理数千个观测。截断会令递推变为非线性，因此提供 *bounds* 时需要 Python 循环。

    :raises ValueError: 若递推结果不再是正实数。``arch`` 在 :math:`\alpha + \gamma < 0` 时会返回负冲击系数，表示下跌日会降低方差，且不会报错；
        随后方差会降至零以下，``sqrt`` 将产生 ``nan``。``nan`` 不是有效特征值，不能写入产物。提供 *bounds* 可避免该问题。
    """
    resid = np.asarray(returns, dtype=float) - mu
    if resid.size == 0:
        return np.empty(0, dtype=float)

    persistence = alpha + 0.5 * gamma + beta
    driver = np.empty(resid.size, dtype=float)
    driver[0] = omega + persistence * float(backcast)
    driver[1:] = omega + (alpha + gamma * (resid[:-1] < 0.0)) * resid[:-1] ** 2

    if bounds is None:
        # 上方递推式的 C 表达为：y[0] = driver[0]; y[t] = driver[t] + beta * y[t-1]。符号指示已包含在 driver 中，因此
        # sigma^2 的递推仍是常系数线性递推。
        variance = lfilter([1.0], [1.0, -beta], driver)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
            first = int(np.argmax(~(np.isfinite(variance) & (variance > 0.0))))
            raise ValueError(
                f"the variance recursion left the positive reals at observation {first} of "
                f"{variance.size}: alpha + gamma is {alpha + gamma:.6g}, so a negative return "
                "reduces the variance rather than raising it. Pass bounds= to clip, or reject "
                "the fit."
            )
    else:
        low, high = float(bounds[0]), float(bounds[1])
        variance = np.empty(resid.size, dtype=float)
        variance[0] = min(max(driver[0], low), high)
        for t in range(1, resid.size):
            variance[t] = min(max(driver[t] + beta * variance[t - 1], low), high)

    return np.sqrt(variance)


def arima_one_step_forecast(fitted: Any, y_prefix: np.ndarray) -> np.ndarray:
    """使用较早区块拟合的参数，对 *y_prefix* 逐行生成一步前向预测。

    这是 :func:`garch11_conditional_volatility` 的 ARIMA 对应函数，存在的原因与之相反。``arch`` 无法在固定参数下滤波而不根据传入数组
    重新推导 backcast 和方差边界，因此上方需要显式编写递推。``statsmodels`` 则提供了相应方法：``ARIMAResults.apply(endog, refit=False)``
    会在新数据上重新运行 Kalman 滤波器，同时保持拟合所得系数不变。因此此处共用的是正确调用方式及其行为校验，而不是重新实现滤波器。

    相邻的两种调用都不正确，但检查输出数据帧无法发现问题。``apply(endog, refit=True)`` 会在传入数组上重新估计；用于前向滚动特征时，
    这意味着每个输出值都由其所在区块拟合。``forecast(h)`` 会继续预测数据末尾之后的值，而不是对给定数据进行滤波，因此对一个含 *n* 行的
    前缀会返回 *h* 个值，无法与输入对齐。在锁定的 ``statsmodels`` 0.14.6 中，默认值是 ``refit=False``，这是安全选项——此处之前的
    说明写反了；重要的是下一段指出的问题，而非默认值本身。

    参数比较不是装饰。行为是否符合预期只由 ``refit=False`` 这一关键字的名称声明；若上游更改默认值，特征就会悄然开始读取自身输出窗口中的
    数据。与拟合相比，逐元素比较两个向量几乎没有成本，却能在行为改变时明确报错。

    Parameters
    ----------
    fitted
        已拟合的 ``ARIMAResults``，仅使用训练行估计；在 :func:`walk_forward_feature` 调用的闭包中，它恰好只接触这些行。
    y_prefix
        待滤波序列，形状为 ``(n,)`` 或 ``(n, 1)``，按时间排序，且起点与拟合序列相同。

    返回 ``(n,)`` 的一步前向预测，*y_prefix* 中每行对应一个预测值。

    :raises ValueError: 若 *y_prefix* 包含多列，或参数发生变化。
    """
    y = np.asarray(y_prefix, dtype=float)
    if y.ndim == 2:
        if y.shape[1] != 1:
            raise ValueError(
                f"y_prefix carries {y.shape[1]} columns; an ARIMA filter reads one series. "
                "Select the column before calling."
            )
        y = y[:, 0]
    elif y.ndim != 1:
        raise ValueError(f"y_prefix must be one- or two-dimensional, got shape {y.shape}")

    extended = fitted.apply(y, refit=False)
    drift = float(np.abs(np.asarray(fitted.params) - np.asarray(extended.params)).max())
    if drift != 0.0:
        raise ValueError(
            f"apply(refit=False) re-estimated the model: parameters moved by {drift:.3e}. "
            "Every value this emits would be fitted on the block it is emitted over."
        )
    return np.asarray(extended.predict(start=0, end=len(y) - 1), dtype=float)


def sort_states_by_variance(model: GaussianHMM) -> np.ndarray:
    """按拟合方差升序排列状态索引，使状态 0 表示平静状态。

    EM 返回的状态顺序不固定，因此同一个拟合状态可能在一折中是状态 0，在下一折中变成状态 1；以状态编号命名的特征也就会在不同折中表示
    不同内容。排序规则应依据特征名称所表达的量。

    多变量状态的离散程度由协方差矩阵的迹概括，即各特征方差之和；只有一个特征时，该值就等于方差本身。
    """
    dispersion = np.array([np.trace(model.covars_[k]) for k in range(model.n_components)])
    return np.argsort(dispersion)


def sort_states_by_mean(model: GaussianHMM, dim: int = 0) -> np.ndarray:
    """按观测维度 *dim* 的拟合均值升序排列状态索引。

    这是 :func:`sort_states_by_variance` 的配套函数，用于输出高*均值*状态的概率，而非高离散度状态的概率。例如 carry 状态下，各状态
    的差异体现在均值位置，而非观测值偏离均值的幅度。
    """
    means = np.array([float(model.means_[k][dim]) for k in range(model.n_components)])
    return np.argsort(means)


def relabel_states(
    states: np.ndarray, probs: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """应用 ``sort_states_by_*`` 辅助函数生成的排序。

    ``order[i]`` 是重新映射后成为状态 ``i`` 的拟合状态，因此概率列按该顺序重排，状态标签则通过其逆映射转换。

    Returns
    -------
    tuple of ndarray
        重新标记后的状态序列和重排后的概率列。
    """
    inverse = np.argsort(order)
    return inverse[states], probs[:, order]


def fit_hmm_kmeans_init(
    X: np.ndarray,
    n_states: int = 2,
    random_state: int = 42,
    n_iter: int = 200,
    tol: float = 1e-2,
) -> GaussianHMM:
    """拟合一个发射参数以 *X* 的 k-means 划分为初值的 ``GaussianHMM``。

    高斯 HMM 的 EM 会收敛到局部最优；从随机初值开始时，最终到达的局部最优会随随机种子改变。使用 k-means 初始化均值和协方差，可从数据
    选择的位置开始拟合，显著降低结果对随机初值的敏感度。只将初始状态概率和转移概率留给 ``hmmlearn`` 初始化（``init_params="st"``）；
    发射参数在此处设定后再拟合。

    每个簇的协方差矩阵对角线上加入 ``1e-6`` 正则项，使成员近似共线的簇仍能得到正定矩阵。只有一个成员的簇没有可估计的协方差——
    ``np.cov`` 会因自由度为零而返回 NaN，加入岭项也无法修复，``fit`` 也无法处理——因此改用整个样本的协方差作为初值。

    拟合在 ``threadpool_limits(1)`` 环境中运行；若不限制线程，固定种子也不能保证模型固定。浮点加法不满足结合律，因此并行归约的求和顺序取决于
    各线程完成的先后，k-means 划分和 E 步似然值都会受影响。本函数实测：5 种线程数产生了 5 个不同的对数似然（单线程为
    ``-12263.024967575566``，环境线程数下为 ``-12263.024967576186``），也产生了 5 个不同的转移矩阵。差异出现在第 15 位小数，
    但会被 EM 放大：etfs、fx_pairs 和 crypto_perps_funding 的 stage-04 产物每次运行都会因此得到不同哈希。这是产物缺陷，而不是舍入上的
    细节，因为摘要正是用来表明笔记本可以复现。此处限制线程池的成本无法测出：这些拟合在数千 bar 的窗口上只需数秒。

    Parameters
    ----------
    X
        按时间顺序排列的观测，形状为 ``(n_samples, n_features)``。
    n_states
        隐状态数。
    random_state
        同时传给 ``KMeans`` 和 ``GaussianHMM`` 的随机种子。
    n_iter
        EM 迭代上限。
    tol
        每样本对数似然增益的收敛阈值。默认值沿用 ``hmmlearn`` 自身的值，以兼容未提供此参数的旧调用方；``crypto_perps_funding`` 和
        ``fx_pairs`` 在各自配置中声明 ``1e-4``。宽松的默认值是否会使采用它的案例研究欠收敛，应单独实测——这取决于数据，而不是本函数。
    """
    with threadpool_limits(1):
        kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
        kmeans.fit(X)

        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state,
            init_params="st",
            tol=tol,
        )
        model.means_ = kmeans.cluster_centers_
        ridge = np.eye(X.shape[1]) * 1e-6
        pooled = np.atleast_2d(np.cov(X.T))
        model.covars_ = np.array(
            [_cluster_covariance(X[kmeans.labels_ == k], pooled) + ridge for k in range(n_states)]
        )
        model.fit(X)
    return model


class HmmFit(NamedTuple):
    """所选拟合结果及搜索过程的代价。

    ``n_rejected`` 和 ``n_failed`` 分开记录，因为二者含义不同：被拒绝的重启已收敛，但由于最后一步使目标值下降而被丢弃；失败的重启则抛出了
    异常。若某区块的所有重启都失败，或所有重启都被拒绝，两种情况最终都没有结果可输出；只报告一个数字的诊断表无法说明究竟发生了哪种情况。
    """

    model: GaussianHMM
    log_likelihood: float
    n_rejected: int
    n_failed: int


def fit_hmm_restarts(
    X: np.ndarray,
    *,
    n_states: int = 2,
    random_state: int = 42,
    n_iter: int = 200,
    tol: float = 1e-2,
    n_restarts: int = 1,
    reject_unstable_rel_tol: float | None = None,
) -> HmmFit:
    """从多个初值调用 :func:`fit_hmm_kmeans_init` 拟合，并保留最佳结果。

    EM 会收敛到局部最优，因此最终结果取决于初始位置。4 个拟合 HMM 的案例研究中有 3 个通过遍历随机种子并保留训练似然最高的结果来处理这一
    问题，但各自重复编写了循环：``etfs`` 调用本模块的基础函数，``crypto_perps_funding`` 和 ``fx_pairs`` 则各自调用一个
    ``GaussianHMM``。此函数将该循环统一实现一次。

    第 *i* 次重启使用 ``random_state + i`` 拟合，该种子既会改变 k-means 划分，也会改变模型。若只改变模型的随机种子，每次重启都会从相同划分
    开始；划分又是初值的主要部分，因此计算成本会增加到 N 倍，却几乎没有探索新初值。

    ``n_restarts=1`` 表示使用 ``random_state`` 进行一次拟合，与基础函数单独运行时相同；因此未请求多次重启的调用方仍会得到此函数出现之前
    的完全相同拟合结果。

    ``reject_unstable_rel_tol`` 会丢弃最后一步 EM *降低*了似然的重启，判定条件是末步变化低于 ``-tol * max(|previous|, 1)``。此处采用
    相对阈值，因为这些对数似然值达到五位数；若使用绝对 nat 阈值，最优点附近的普通浮点波动就会导致所有重启都被丢弃。默认值为 ``None``：
    最后一步下降意味着拟合失败，拒绝它更合适；但启用该选项会改变 ``etfs`` 和 ``cme_futures`` 的选择结果，应作为独立变更进行测量，而不是
    随多次重启参数一并引入。

    :raises RuntimeError: 所有重启均未通过时抛出，并分别说明失败和拒绝的次数，因为两者需要不同的修复方式。
    """
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be at least 1, got {n_restarts}")
    best: GaussianHMM | None = None
    best_ll = -np.inf
    n_rejected = n_failed = 0
    for offset in range(n_restarts):
        try:
            candidate = fit_hmm_kmeans_init(
                X,
                n_states=n_states,
                random_state=random_state + offset,
                n_iter=n_iter,
                tol=tol,
            )
            score = float(candidate.score(X))
        except Exception:
            n_failed += 1
            continue
        if reject_unstable_rel_tol is not None:
            history = list(candidate.monitor_.history)
            if len(history) >= 2:
                scale = max(abs(history[-2]), 1.0)
                if history[-1] - history[-2] < -reject_unstable_rel_tol * scale:
                    n_rejected += 1
                    continue
        if np.isfinite(score) and score > best_ll:
            best, best_ll = candidate, score
    if best is None:
        raise RuntimeError(
            f"no starting point survived on {len(X):,} observations: "
            f"{n_failed} raised, {n_rejected} went downhill on their final step"
        )
    return HmmFit(best, best_ll, n_rejected, n_failed)


def _cluster_covariance(cluster: np.ndarray, pooled: np.ndarray) -> np.ndarray:
    """计算一个 k-means 簇的协方差，并扩展为矩阵且保证不是 NaN。

    单特征簇调用 ``np.cov`` 会返回 0 维数组而不是 1x1 矩阵，因此需要扩展维度；此处多数 HMM 读取单个序列，单变量情况更常见。簇成员少于
    2 个时无法估计协方差，``np.cov`` 会返回 NaN；此时使用样本协方差作为替代值——它只是 EM 的初始值，之后无论如何都会重新拟合。
    """
    if cluster.shape[0] < 2:
        return pooled.copy()
    return np.atleast_2d(np.cov(cluster.T))


@dataclass(frozen=True)
class LiftedStream:
    """收益序列的重叠窗口，同时保存原始顺序和排序后的数据。

    基于分布的状态估计器不会逐点读取收益序列，而是将一个窗口作为经验测度。此处一次性完成这种重构：``segments`` 按时间顺序保存窗口，
    ``sorted_segments`` 则按升序保存各窗口的取值，这是下方所有一维最优传输量所需的形式。先在此处排序、而不在距离计算中排序，是 k-means
    能够承担计算成本的关键，因为每次迭代都要重新计算每个窗口到每个质心的距离。
    """

    segments: np.ndarray  # (n_segments, window_len)
    sorted_segments: np.ndarray  # `segments` 的每一行，按升序排列
    starts: np.ndarray  # 每个窗口在输入序列中的起始索引
    window_len: int
    step: int


def lift_stream(returns: np.ndarray, window_len: int, overlap: int) -> LiftedStream:
    """将一维收益序列转换为长度为 ``window_len`` 的重叠窗口。

    相邻窗口移动 ``window_len - overlap`` 个时段，因此 ``overlap`` 表示相邻窗口共有多少个时段。末尾不完整窗口会直接丢弃，而不是填充：
    短窗口代表不同的测度，并非同一测度的较短视图。
    """
    step = window_len - overlap
    windows_view = np.lib.stride_tricks.sliding_window_view(returns, window_shape=window_len)
    windows_view = windows_view[::step]
    segments = np.ascontiguousarray(windows_view, dtype=np.float64)
    sorted_segments = np.sort(segments, axis=1)
    starts = np.arange(0, segments.shape[0] * step, step, dtype=np.int64)

    return LiftedStream(
        segments=segments,
        sorted_segments=sorted_segments,
        starts=starts,
        window_len=window_len,
        step=step,
    )


def wasserstein_distance_1d(
    sorted_a: np.ndarray, sorted_b: np.ndarray, p: float = 1.0
) -> np.ndarray:
    """计算等权经验测度之间的一维 p-Wasserstein 距离。

    对于两个样本量相同的一维样本，按秩匹配——一个样本中最小值对应另一个样本中的最小值，依此类推——因此传输代价是排序后数组的均值，无需
    优化器。两个输入参数都必须已按升序排列；:class:`LiftedStream` 保存的正是这种形式。

    沿最后一个轴归约，并在其余维度上广播，因此多个排序窗口与一个排序质心比较时，每个窗口返回一个距离。
    """
    return (np.abs(sorted_a - sorted_b) ** p).mean(axis=-1) ** (1.0 / p)


def wasserstein_barycenter_1d(sorted_members: np.ndarray, p: float = 1.0) -> np.ndarray:
    """排序后一维测度的 Wasserstein 重心：``p=1`` 时为中位数，``p=2`` 时为均值。

    按秩逐个计算，因此结果仍是一个分布，而不是对数值直接求平均：重心中最小的原子等于所有成员各自最小原子的中位数。
    """
    if p == 1.0:
        return np.median(sorted_members, axis=0).astype(np.float64)
    return sorted_members.mean(axis=0).astype(np.float64)


def _wasserstein_assignments(
    sorted_segments: np.ndarray, centroids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """计算每个片段到所有质心的距离，并找出各片段最近的质心。"""
    dists = np.stack(
        [
            wasserstein_distance_1d(sorted_segments, centroids[k][None, :])
            for k in range(centroids.shape[0])
        ],
        axis=1,
    )
    return dists, dists.argmin(axis=1)


def fit_wasserstein_kmeans(
    sorted_segments: np.ndarray,
    n_clusters: int = 2,
    max_iter: int = 50,
    n_init: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """在排序后的一维片段上使用 Wasserstein 距离拟合 k-means。

    使用标准 Lloyd 算法，将两个欧氏量替换为相应的最优传输量：分配步骤使用 :func:`wasserstein_distance_1d`，更新步骤使用
    :func:`wasserstein_barycenter_1d`。因此，每个簇表示一个分布，分配给它的窗口在*分布层面*与其接近；即使平静月份和动荡月份的均值相同，
    该方法仍能区分二者。

    空簇沿用其先前质心，而不是重新随机初始化；因此，当一次重启退化为少于 ``n_clusters`` 个非空簇时，结果仍可复现，不会消耗 ``rng`` 中的随机数。

    重启结果按惯性评分——即每个片段到其所属质心的距离之和——并选择惯性最小者。评分距离使用该重启最终返回的质心计算。这不是对循环的重复：
    过去会复用最后一次分配步骤的距离，但该步骤发生在最终质心更新*之前*，因此达到 ``max_iter`` 上限的重启会使用比其返回质心早一次更新的
    质心评分，可能导致选中错误的重启。收敛的重启不受影响，因为触发退出的更新使质心移动量小于 ``atol``。

    Returns
    -------
    tuple of ndarray
        惯性最低的重启所得到的标签和质心。质心按获胜重启的原始顺序返回；若调用方输出以某个质心命名的特征，就必须自行确定顺序，类似 HMM
        使用 ``sort_states_by_*`` 的做法。
    """
    rng = np.random.default_rng(random_state)
    n_samples = sorted_segments.shape[0]
    best_labels = None
    best_centroids = None
    best_inertia = float("inf")

    for _ in range(n_init):
        idx = rng.choice(n_samples, size=n_clusters, replace=False)
        centroids = sorted_segments[idx].copy()

        for _ in range(max_iter):
            _, labels = _wasserstein_assignments(sorted_segments, centroids)

            new_centroids = np.zeros_like(centroids)
            for k in range(n_clusters):
                members = sorted_segments[labels == k]
                if len(members) > 0:
                    new_centroids[k] = wasserstein_barycenter_1d(members, p=1.0)
                else:
                    new_centroids[k] = centroids[k]

            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        dists, labels = _wasserstein_assignments(sorted_segments, centroids)
        inertia = float(dists[np.arange(n_samples), labels].sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids


def fold_feature_geometry(
    frame: pl.DataFrame,
    *,
    feature_columns: Sequence[str],
    time_column: str,
    fold_column: str | None = "fold",
) -> list[dict]:
    """按折和特征记录数值实际开始和结束的位置。

    每个 (fold, feature) 返回一条记录，包含第一个和最后一个非空值对应的时间戳，以及空值数量。这是描述性信息，不是校验：拟合特征可能合理地在
    估计窗口之后才开始有值，因此只有相对于同一折的其他特征和标签而言，前导缺口才构成缺陷；此数据帧本身无法作出这种比较。

    增加此记录，是因为此前无法事后进行这种比较。基于模型的特征若开始得较晚，产物、注册表或任何指标中都不会留下痕迹：
    ``sequence_dataset`` 会将空特征转换为 ``0.0``，标准化后该值等于特征均值，因此受影响的行会像平均观测一样参与拟合，且不会报错。在写入时
    记录几何信息，后续阶段就能比较变体与主特征的起始位置，而不必人工发现差异。
    """
    records: list[dict] = []
    # 不含折的产物会为整个面板采用一个估计计划，因此其几何信息按每个特征记录一行，``fold`` 为 None。记录其余字段的含义与逐折记录完全相同。
    parts: list[tuple[int | None, pl.DataFrame]] = (
        [(None, frame)]
        if fold_column is None
        else [
            (fold_id, part)
            for (fold_id,), part in frame.group_by([fold_column], maintain_order=True)
        ]
    )
    for fold_id, part in parts:
        for col in feature_columns:
            present = part.filter(pl.col(col).is_not_null())
            records.append(
                {
                    "fold": fold_id,
                    "feature": col,
                    "n_rows": part.height,
                    "n_null": part.height - present.height,
                    "first_valid": None if present.is_empty() else present[time_column].min(),
                    "last_valid": None if present.is_empty() else present[time_column].max(),
                }
            )
    return records


def _require_declared_fold_geometry(
    frame: pl.DataFrame,
    *,
    fold_column: str,
    metadata: Mapping[str, Any] | None,
) -> None:
    """按折限定的产物必须声明每折拟合所用的窗口。

    数据帧只说明存在的折编号，并不说明每折的边界；任何读取方都无法从特征值恢复这些边界。`temporal_artifact_fold_boundaries` 会回退到
    `generate_cv_splits`，而它只返回交叉验证折——因此，生成方在滚动折集合之外追加的折对所有读取方都不可见，其估计器拟合所用的窗口也没有
    其他记录。

    这不是假设情形。`us_equities_panel` 的 stage-04 产物包含 0..16 折，而已解析的几何声明为 0..15；第 16 折含有 9,978,112 行，
    时间范围为 1990-01-30 至 2018-03-27，正是 holdout，且没有任何内容说明其估计边界。因此，`require_fold_scoped_temporal_holdout_coverage`
    只能无条件接受它。

    在此拒绝缺少声明的产物，可以无需重新生成就堵住这一缺口：仓库目前没有 stage-04 生成方写入折列，因此此限制现在没有成本；一旦有生成方开始
    写入折列，该限制就会立即生效，避免追加折再次缺少声明。声明会按照读取方使用的同一规则进行校验，因此错误声明会在写入时失败，而不是数小时后
    在笔记本中才暴露。
    """
    from case_studies.utils.cv_window import validated_temporal_folds

    declared = (metadata or {}).get("fold_geometry")
    present = sorted({int(f) for f in frame[fold_column].unique()})
    if declared is None:
        raise ValueError(
            f"a fold-scoped artifact must declare the geometry of its folds: pass "
            f"metadata['fold_geometry'] covering folds {present}. The frame states which "
            "folds exist and never states what bounded them, so an undeclared fold is "
            "invisible to every consumer that reads the artifact back."
        )
    folds = validated_temporal_folds(declared, source="metadata['fold_geometry']")
    undeclared = sorted(set(present) - {fold["fold"] for fold in folds})
    if undeclared:
        raise ValueError(
            f"metadata['fold_geometry'] declares folds "
            f"{sorted(fold['fold'] for fold in folds)} and the frame carries {present}: "
            f"{undeclared} would be written with no recorded boundary. An appended holdout "
            "fold is declared alongside the rolling ones, not left for a consumer to trust."
        )


def write_model_based(
    frame: pl.DataFrame,
    path: Path | str,
    *,
    keys: Sequence[str],
    feature_columns: Sequence[str],
    time_column: str,
    written_by: str,
    fold_column: str | None = "fold",
    expected_folds: Sequence[int] | None = None,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict:
    """写入 stage-04 产物，并集中执行此前分散在 8 个笔记本中的保护检查。

    替代每个 ``04_model_based_features`` 笔记本中各自编写的临时写入代码块。这些代码块只有调用
    :func:`~case_studies.utils.artifact_digest.write_artifact` 这一点相同；其余行为并不一致：8 个中有 6 个检查重复键，没有一个检查折编号，
    也没有一个固定 schema。因此，笔记本即便输出了 dtype 错误的列或不存在的折，仍会写入产物并计算摘要。

    按顺序执行下列保护检查，任何一项失败都会在写入磁盘前抛出异常：

    * 每个键和折列都存在，且键值均非空
    * ``keys + [fold_column]`` 唯一，因此一个折中不会重复出现同一行
    * 每个声明的特征列都存在，并且在任何折中都不是全空
    * 若提供 ``expected_folds``，折编号必须与之完全一致

    对重新拟合计划生成的不含折产物，传入 ``fold_column=None``：身份将只由键构成，几何信息每个特征记录一行；若同时提供 ``expected_folds``，
    则会拒绝该参数，而不是忽略它。

    :func:`fold_feature_geometry` 得出的逐折特征几何信息写入 sidecar 元数据的 ``fold_feature_geometry`` 字段。根据该函数的说明，这里只记录
    几何信息而不据此断言：数据帧无法区分合理的估计预热区间和过长区间；若保护条件拒绝所有前导缺口，也会挡住缺口合理存在的案例研究。
    """
    frame_keys = list(keys)
    # ``fold_column=None`` 表示不含折的产物：整个面板使用一个估计计划，因此每行仅由键标识，也无需检查折。下方其他所有保护条件保持不变。
    fold_cols = [] if fold_column is None else [fold_column]
    if fold_column is None and expected_folds is not None:
        raise ValueError("expected_folds was given for a frame written without a fold column")

    missing = [c for c in [*frame_keys, *fold_cols, *feature_columns] if c not in frame.columns]
    if missing:
        raise ValueError(f"model_based frame is missing declared columns: {missing}")

    null_keys = [c for c in [*frame_keys, *fold_cols] if frame[c].null_count()]
    if null_keys:
        raise ValueError(f"null values in key or fold columns: {null_keys}")

    identity = [*frame_keys, *fold_cols]
    n_dup = int(frame.select(identity).is_duplicated().sum())
    if n_dup:
        raise ValueError(f"{n_dup:,} duplicate rows on {identity}")

    geometry = fold_feature_geometry(
        frame,
        feature_columns=feature_columns,
        time_column=time_column,
        fold_column=fold_column,
    )
    empty_in_fold = [
        (rec["fold"], rec["feature"]) for rec in geometry if rec["n_null"] == rec["n_rows"]
    ]
    if empty_in_fold:
        raise ValueError(
            "feature columns with no value at all in a fold, which means the fit did not "
            f"run or its output was not joined back: {empty_in_fold}"
        )

    if expected_folds is not None:
        got = sorted({int(f) for f in frame[fold_column].unique()})
        want = sorted(int(f) for f in expected_folds)
        if got != want:
            raise ValueError(f"fold ids {got} do not match the resolved folds {want}")

    if fold_column is not None:
        _require_declared_fold_geometry(frame, fold_column=fold_column, metadata=metadata)

    merged = dict(metadata or {})
    merged["fold_feature_geometry"] = [
        {
            **rec,
            "first_valid": None if rec["first_valid"] is None else str(rec["first_valid"]),
            "last_valid": None if rec["last_valid"] is None else str(rec["last_valid"]),
        }
        for rec in geometry
    ]
    return write_artifact(
        frame,
        path,
        keys=frame_keys,
        written_by=written_by,
        inputs=inputs,
        metadata=merged,
        fold_column=fold_column,
    )


# ---------------------------------------------------------------------------
# 前向滚动重新拟合计划
# ---------------------------------------------------------------------------
#
# 在时点 t，数据通过两个通道影响拟合特征值：条件数据集（用于计算该值的观测）和参数（用于估计 theta 的观测）。因果特征要求这两个
# 通道都只包含 t 时点或更早的数据。上方的前向滤波辅助函数封住了第一个通道；本节封住第二个。
#
# 这些实现所取代的方案是在每折完整训练窗口上拟合一次 theta，然后从同一窗口的起点向前运行模型。因此，每个训练行都带有由其自身未来数据
# 估计的参数——以 etfs 的第 0 折为例，最早的行带有长达 9.8 年的未来信息——而验证行所带参数只由其过去估计。随后，模型在一种列版本上
# 拟合，却在另一种版本上评分。程序没有报错，因为每折内部的数据自洽，而产物没有记录估计窗口。
#
# `walk_forward_feature` 已用于 cme_futures 的 ARIMA；本方案将其推广：先经过 burn-in，再拟合并输出，直到下次重新拟合；届时使用截至该
# 时点的所有数据重新拟合，再继续运行。计划本身取代折，成为估计值的边界，因此产物不再需要折列；每个 (entity, timestamp) 只对应一个值，
# 无论之后哪个折选中该行，值都相同。


def _assert_one_series_in_time_order(timestamps: np.ndarray | pl.Series, n_obs: int) -> None:
    """拒绝处理非单一实体的序列，且时间必须由早到晚。

    ``walk_forward_feature`` 根据第 *i* 行之前的数据生成其特征值，因此“之前”必须表示时间上更早。传入数组本身没有提供时间顺序信息。所有已迁移的
    stage-04 笔记本都会先按实体和时间戳排序再分组；此前，6 个案例研究的拟合特征正确性完全依赖这一约定：未排序的数据帧，或一次返回两个证券的
    分组，都会让特征基于打乱的历史拟合，却不会报错，因为浮点数组并不携带行到达时的顺序信息。

    唯一检查条件是时间戳严格递增，它能覆盖上述两种失败。打乱的序列必定会在某处出现时间倒退。两个实体拼接后会在边界处倒退；即便没有倒退，
    例如一个实体的历史早于另一个实体开始，下方的同时间戳检查仍会捕获真实面板中的重叠。在一个序列内出现重复时间戳时应拒绝处理，而不是容忍：
    计划无法对这两行排序，也就无法判断其中一行的参数是否允许看到另一行。
    """
    values = timestamps.to_numpy() if isinstance(timestamps, pl.Series) else np.asarray(timestamps)
    if values.ndim != 1:
        raise ValueError(f"timestamps must be one-dimensional, got shape {values.shape}")
    if len(values) != n_obs:
        raise ValueError(
            f"timestamps carries {len(values):,} entries for a {n_obs:,}-row series; it must "
            "carry the decision time of every row, in the same order"
        )
    if n_obs < 2:
        return
    # Polars 返回的 datetime 和 date dtype 并非在所有 numpy 版本上都支持 `np.diff`，而整数索引在此也可作为合法时间轴。逐对比较不依赖 dtype，
    # 对这些类型的含义一致。
    ordered = values[1:] > values[:-1]
    if not bool(np.all(ordered)):
        first = int(np.argmin(ordered))
        raise ValueError(
            f"timestamps do not strictly increase: entry {first + 1:,} is {values[first + 1]!r} "
            f"against {values[first]!r} at entry {first:,}. walk_forward_feature emits each "
            "value from the rows before it, so the rows must be one entity's, earliest first. "
            "Sort by the time column within the entity, and partition so one call sees one "
            "entity."
        )


def refit_boundaries(n_obs: int, burnin: int, refit_every: int) -> list[tuple[int, int]]:
    """在 ``n_obs`` 个观测上进行一次滚动时，返回 ``(fit_end, emit_end)`` 索引对。

    ``fit_end`` 是右侧开区间，因此区块参数由 ``obs[:fit_end]`` 估计，并用于 ``obs[fit_end:emit_end]``；没有任何观测会被用于拟合描述它自身的
    模型。最初的 ``burnin`` 个观测不属于任何区块：它们用于生成第一次估计，不产生特征值。

    若历史数据不足以进行一次拟合，则返回空列表；这表示序列本身的数据量不足，并非错误。调用方会为整个序列输出空值。
    """
    if burnin < 1:
        raise ValueError(f"burnin must be at least 1, got {burnin}")
    if refit_every < 1:
        raise ValueError(f"refit_every must be at least 1, got {refit_every}")
    if n_obs <= burnin:
        return []
    return [
        (fit_end, min(fit_end + refit_every, n_obs))
        for fit_end in range(burnin, n_obs, refit_every)
    ]


def walk_forward_feature(
    X: np.ndarray,
    *,
    timestamps: np.ndarray | pl.Series,
    burnin: int,
    refit_every: int,
    fit: Callable[[np.ndarray], Any],
    apply: Callable[[Any, np.ndarray], np.ndarray],
    n_features: int,
    window: int | None = None,
    freeze_after: int | None = None,
    on_fit_error: str = "raise",
    apply_scope: str = "prefix",
) -> np.ndarray:
    """对单个序列按计划重新拟合并输出特征，而不是逐折拟合。

    ``fit(X_train)`` 返回 ``apply`` 所需的对象。``apply(model, X_prefix)`` 使用拟合模型在 ``X_prefix`` 上向前运行，并为每个输入行返回一行；
    只保留当前区块的行，因此 ``apply`` 可以使用截至各行的数据作为条件，但不得读取其输入末尾之后的数据。

    ``window`` 为 ``None`` 表示扩展估计窗口——每次重新拟合都会使用全部历史数据，cme_futures 的 ARIMA 即采用这种方式；也可设置为整数，
    表示滚动窗口的观测数，适用于预期参数会随时间漂移的模型。

    ``freeze_after`` 是停止重新估计并持续应用最后一组已拟合参数的索引。它用于 holdout：即使周围的递推看起来符合因果顺序，在 holdout 交易
    时段重新拟合的系数仍是基于 holdout 估计的参数。因此，整个 holdout 都应使用其开始前最后一次估计。cme_futures 的 ARIMA 已通过第二次
    ``refit=False`` 滚动体现了这种区分。

    若单次估计未收敛，``on_fit_error="skip"`` 会将该区块留为空值，并继续使用上一组参数；默认行为是抛出异常，因为无法在大多数区块上拟合的
    模型不能作为特征。

    ``apply_scope`` 指定传给 ``apply`` 的序列范围。默认 ``"prefix"`` 用于递归情形：GARCH 或 Kalman 滤波器必须从序列起点运行到当前区块，
    因此接收 ``X[:emit_end]`` 并为每个输入行返回一行。若模型在某行输出的值只取决于该行和参数，则使用 ``"block"``，传入
    ``X[fit_end:emit_end]`` 并要求返回相同数量的行。

    这种区分关系到计算成本，而非个人偏好。使用 ``"prefix"`` 时，滚动总共会传入 ``sum(emit_end)`` 行，该数量随序列长度呈平方增长；实际运行中
    只有增大 ``refit_every`` 才能限制成本。nasdaq100_microstructure 对每个标的的 174,000 个 bar 每个 bar 都重新拟合 HAR 回归；前缀模式会
    要求 ``apply`` 生成 1.5e10 行，而实际只保留其中 174,000 行。``"block"`` 则只要求生成滚动实际输出的行数。

    ``timestamps`` 是 *X* 每行的决策时点，必须提供而不能省略，因为它是此处唯一能够区分真正前向滚动与打乱数组滚动的信息。该函数收到的其他内容都
    只是 ``(n_obs, n_features)`` 浮点数数组：它无法区分单个实体序列与两个拼接序列，也无法分辨数据帧是否已排序，因此上方关于时间顺序的所有保证
    都无法从数组本身得知。检查要求 *timestamps* 严格递增。这会拒绝未排序调用，也会拒绝拼接的两个实体——其时间戳会在边界处倒退——从而避免调用方
    的 ``sort`` 或 ``partition_by`` 成为阻止该计划基于打乱历史拟合特征的唯一措施。

    返回形状为 ``(len(X), n_features)`` 的数组；没有可用参数的位置均为 ``np.nan``，包括始终无值的 burn-in 前缀，以及任何跳过的区块。

    :raises ValueError: 若 *timestamps* 的元素数与 *X* 行数不同，或其值未严格递增。
    """
    if on_fit_error not in ("raise", "skip"):
        raise ValueError(f"on_fit_error must be 'raise' or 'skip', got {on_fit_error!r}")
    if apply_scope not in ("prefix", "block"):
        raise ValueError(f"apply_scope must be 'prefix' or 'block', got {apply_scope!r}")
    _assert_one_series_in_time_order(timestamps, len(X))
    out = np.full((len(X), n_features), np.nan, dtype=float)
    frozen: Any = None
    for fit_end, emit_end in refit_boundaries(len(X), burnin, refit_every):
        if freeze_after is not None and fit_end > freeze_after:
            if frozen is None:
                continue
            model = frozen
        else:
            fit_start = 0 if window is None else max(0, fit_end - window)
            try:
                model = fit(X[fit_start:fit_end])
            except Exception:
                if on_fit_error == "raise":
                    raise
                continue
            frozen = model
        start = 0 if apply_scope == "prefix" else fit_end
        values = np.asarray(apply(model, X[start:emit_end]), dtype=float)
        if len(values) != emit_end - start:
            raise ValueError(
                f"apply returned {len(values)} rows for a {emit_end - start}-row "
                f"{apply_scope}; it must return one row per input row so the block slice "
                "below lines up"
            )
        out[fit_end:emit_end] = values[fit_end - start :].reshape(emit_end - fit_end, n_features)
    return out

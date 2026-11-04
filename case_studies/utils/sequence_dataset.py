"""PyTorch 深度学习案例研究共用的惰性序列数据集。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.utils.data import Dataset, default_collate

_SEQUENCE_PERIOD_COL = "__sequence_period__"
_SEQUENCE_PERIOD_CACHE_ATTR = "ml4t_sequence_period_cache"

# 序列窗口按照面板预期观测日历构建，而不是依据标的自身的行顺序。某标的在一个交易时段没有报价时，窗口中仍保留对应单元格；该单元没有特征值，
# 并标记为未观测。若删除该单元，就会把跨越多于 `lookback` 个日历周期的 `lookback` 个观测伪装成连续窗口，静默地改变模型学习到的每个预测期——
# 例如模型以为五日预测目标只覆盖五天，实际却覆盖了八天。
OBSERVED_FEATURE = "__observed__"
STALENESS_FEATURE = "__periods_since_observation__"
GAP_MASK_FEATURES: tuple[str, str] = (OBSERVED_FEATURE, STALENESS_FEATURE)

# 资格边界依据实测，而非假设。在 9 个面板中，有 8 个面板的典型标的在 60 周期窗口内观测单元占比为 100%，左侧只有少量尾部；0.90 是最密集
# 4 个面板的第 10 百分位，并能保留其中 93–100% 的窗口。连续缺失上限可区分 6 个零散缺失和一次持续 6 个周期的中断，而单看占比无法做到：
# lookback 为 60 时，0.90 的最低占比已将缺失连续长度限制为 6，因此设置为 5 只会剔除单次连续中断的情况。分布及生成脚本见 agents 仓库中的
# work/2026-09-08-sequence-gap-policy/。
DEFAULT_MIN_OBSERVED_FRACTION = 0.90
DEFAULT_MAX_CONSECUTIVE_GAP = 5
GAP_POLICY_ID = "calendar_grid_observation_mask/min_observed=0.90,max_gap=5/v1"


@dataclass(slots=True)
class SequenceStore:
    """每折的序列存储，由按标的标准化的数组构成。"""

    features: list[np.ndarray]
    targets: list[np.ndarray]
    timestamps: list[np.ndarray]
    entities: list[str]
    symbol_idx: np.ndarray
    end_idx: np.ndarray
    lookback: int
    feature_mean: np.ndarray | None = None
    feature_scale: np.ndarray | None = None

    @property
    def n_sequences(self) -> int:
        return int(len(self.symbol_idx))

    @property
    def n_symbols(self) -> int:
        return int(len(self.entities))


# 每折特征存储最多可占用显卡空闲内存的比例。训练还需要模型、梯度和一批激活值，而且显卡由本机其他进程共享，因此，足以决定一折能否放入显存的这项
# 分配只使用一小部分可用空间；超出时改由主机执行 gather。
DEVICE_STORE_MAX_FREE_FRACTION = 0.4


@dataclass(slots=True)
class GatheredBatch:
    """由 ``FoldSequenceDataset.__getitems__`` 一次 gather 组装的批次。

    torch 的 map-style fetcher 会将 ``__getitems__`` 的返回值直接传给 ``collate_fn``，因此组装好的批次由此包装器承载，下方的 collate 函数会
    原样返回 ``payload``。文档规定的返回形式是逐序列样本列表，这会把批次 gather 原本要消除的逐序列 Python 处理重新放回 collate 步骤。
    """

    payload: tuple


def _device_available_bytes(device: torch.device) -> int:
    """返回当前进程仍可在 ``device`` 上分配的字节数。

    ``mem_get_info`` 报告的是驱动尚未分配的内存，不包括 torch 缓存分配器已为当前进程保留的区块。这些区块可以复用；因此，某折刚释放上一折的存储后，
    若只读取驱动报告，就会高估显卡已占用量，并使本次运行剩余部分退回主机内存。
    """

    free, _total = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(free) + int(reusable)


def _resolve_gather_device(store: SequenceStore, device: torch.device | str | None) -> torch.device:
    """通过将本折平铺存储大小与显卡可用内存比较，决定存储位置。"""

    if device is None:
        return torch.device("cpu")
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    if not store.features:
        return device
    rows = sum(len(feats) for feats in store.features)
    sample = store.features[0]
    # 无论特征 dtype 如何，目标列均为 float32，因为 __getitem__ 会进行转换。
    needed = rows * (int(sample.shape[1]) * sample.dtype.itemsize + 4)
    if needed > DEVICE_STORE_MAX_FREE_FRACTION * _device_available_bytes(device):
        return torch.device("cpu")
    return device


def _flatten_store(store: SequenceStore, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """将逐标的数组拼接为一个特征张量和一个目标张量。

    在 CUDA 设备上，每个标的的数据会直接复制到显卡，因此主机内存不会同时保留整折的副本。主机路径会执行拼接，因此会产生一份副本；这是回退到向量化
    gather 的内存成本。
    """

    if not store.features:
        return (
            torch.zeros((0, 0), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
        )

    if device.type == "cpu":
        features = torch.from_numpy(np.concatenate(store.features))
        targets = torch.from_numpy(np.concatenate(store.targets)).to(torch.float32)
        return features, targets

    total = int(sum(len(feats) for feats in store.features))
    width = int(store.features[0].shape[1])
    features = torch.empty(
        (total, width), dtype=torch.from_numpy(store.features[0][:0]).dtype, device=device
    )
    targets = torch.empty(total, dtype=torch.float32, device=device)
    start = 0
    for feats, tgts in zip(store.features, store.targets, strict=True):
        stop = start + len(feats)
        features[start:stop] = torch.from_numpy(feats)
        targets[start:stop] = torch.from_numpy(tgts).to(torch.float32)
        start = stop
    return features, targets


class FoldSequenceDataset(Dataset):
    """采用 map-style 数据集接口，每次按批次 gather 回看窗口。

    真正完成工作的接口是 ``__getitems__``（注意复数）。torch 的 map-style fetcher 会将 sampler 选择的完整索引列表传给它，并将返回值直接交给
    ``collate_fn``，因此一次跨步 gather 可替代每个序列一次 Python 调用。sampler 仍决定哪些索引进入哪个批次及其顺序，所以批次内容与
    ``__getitem__`` 逐个读取时完全相同，包括顺序和值。

    本折特征保存在一个平铺的 ``(total_rows, n_features)`` 张量中，并为每个标的记录行偏移；因此窗口对应连续行范围，一批窗口只需一次索引。
    ``device`` 决定该张量所在位置。若使用 CUDA，gather 会在显卡上执行，模型读取时批次已位于显卡；否则在主机上执行，但仍可省去逐序列 Python 调用。
    此决定在每折初始化时，根据存储大小与显卡可用内存比较得出，而不是先尝试分配、失败后再捕获异常；后者会使该折只完成部分初始化，并造成显存碎片。

    ``__getitem__`` 保持不变，仍从存储的逐标的数组读取数据；批次 gather 会以此为基准进行测试。
    """

    def __init__(
        self,
        store: SequenceStore,
        *,
        include_metadata: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        self.store = store
        self.include_metadata = include_metadata

        self._symbol_idx = np.asarray(store.symbol_idx, dtype=np.int64)
        self._end_idx = np.asarray(store.end_idx, dtype=np.int64)
        lengths = np.asarray([len(feats) for feats in store.features], dtype=np.int64)
        self._row_offset = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        # 每个序列目标值所在的平铺行。其窗口由前面的 ``lookback`` 行构成，即 __getitem__ 读取的 [end - lookback, end) 切片。
        self._target_row = self._row_offset[self._symbol_idx] + self._end_idx

        gather_device = _resolve_gather_device(store, device)
        self._features, self._targets = _flatten_store(store, gather_device)
        self._target_row_t = torch.as_tensor(self._target_row, device=gather_device)
        self._window_offsets = torch.arange(
            -store.lookback, 0, dtype=torch.long, device=gather_device
        )
        # 只有评估数据集会输出这些元数据，且一折的时间戳列占数十 MB，因此训练数据集不创建不会被读取的平铺副本。
        self._entities = np.asarray(store.entities, dtype="U64") if include_metadata else None
        self._timestamps = (
            np.concatenate(store.timestamps)
            if include_metadata and store.timestamps
            else np.zeros(0, dtype="datetime64[ns]")
        )

    @property
    def gather_device(self) -> torch.device:
        """返回批次 gather 的执行设备，也就是批次当前所在设备。"""

        return self._features.device

    @property
    def returns_device_tensors(self) -> bool:
        """批次是否在主机之外生成；该值决定是否启用 ``pin_memory``。"""

        return self._features.device.type != "cpu"

    def __len__(self) -> int:
        return self.store.n_sequences

    def __getitem__(self, idx: int):
        symbol_id = int(self.store.symbol_idx[idx])
        end_idx = int(self.store.end_idx[idx])
        features = self.store.features[symbol_id]
        window = torch.from_numpy(features[end_idx - self.store.lookback : end_idx])
        target = torch.tensor(self.store.targets[symbol_id][end_idx], dtype=torch.float32)
        if not self.include_metadata:
            return window, target
        timestamp = self.store.timestamps[symbol_id][end_idx]
        entity = self.store.entities[symbol_id]
        return window, target, timestamp, entity

    def __getitems__(self, indices) -> GatheredBatch:
        device = self._features.device
        rows = self._target_row_t[torch.as_tensor(indices, dtype=torch.long, device=device)]
        X = self._features[rows.unsqueeze(1) + self._window_offsets]
        y = self._targets[rows]
        if not self.include_metadata:
            return GatheredBatch((X, y))
        host_idx = np.asarray(indices, dtype=np.int64)
        timestamps = self._timestamps[self._target_row[host_idx]]
        entities = self._entities[self._symbol_idx[host_idx]]
        return GatheredBatch((X, y, timestamps, entities))


def collate_sequences(batch):
    """整理训练批次，并直接返回预先 gather 的批次。"""

    if isinstance(batch, GatheredBatch):
        return batch.payload
    return default_collate(batch)


def collate_with_metadata(batch):
    """整理评估批次，同时保留时间戳和实体信息。"""

    if isinstance(batch, GatheredBatch):
        return batch.payload
    X = torch.stack([item[0] for item in batch])
    y = torch.stack([item[1] for item in batch])
    timestamps = np.asarray([item[2] for item in batch])
    entities = np.asarray([item[3] for item in batch], dtype="U64")
    return X, y, timestamps, entities


def materialize_store_metadata(store: SequenceStore) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按数据集顺序返回目标、时间戳和实体。"""

    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    entity_parts: list[np.ndarray] = []
    for symbol_id, end_idx in zip(store.symbol_idx, store.end_idx, strict=True):
        y_parts.append(np.asarray([store.targets[int(symbol_id)][int(end_idx)]], dtype=np.float32))
        ts_parts.append(np.asarray([store.timestamps[int(symbol_id)][int(end_idx)]]))
        entity_parts.append(np.asarray([store.entities[int(symbol_id)]], dtype="U64"))

    if not y_parts:
        empty_f = np.array([], dtype=np.float32)
        empty_u = np.array([], dtype="U64")
        empty_t = np.array([], dtype="datetime64[ns]")
        return empty_f, empty_t, empty_u

    return np.concatenate(y_parts), np.concatenate(ts_parts), np.concatenate(entity_parts)


def materialize_sequences(
    store: SequenceStore,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将 SequenceStore 实例化为连续的 numpy 数组。

    返回 (X, y, timestamps, entities)，其中：
    - X：形状为 (n_sequences, lookback, n_features)，类型为 float32
    - y：形状为 (n_sequences,)，类型为 float32
    - timestamps：形状为 (n_sequences,)
    - entities：形状为 (n_sequences,)，类型为 U64
    """
    n_seq = store.n_sequences
    if n_seq == 0:
        n_feat = store.features[0].shape[1] if store.features else 0
        return (
            np.empty((0, store.lookback, n_feat), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype="datetime64[ns]"),
            np.empty(0, dtype="U64"),
        )

    n_features = store.features[0].shape[1]
    X = np.empty((n_seq, store.lookback, n_features), dtype=np.float32)
    y = np.empty(n_seq, dtype=np.float32)
    ts_dtype = store.timestamps[0].dtype if store.timestamps else "datetime64[ns]"
    timestamps = np.empty(n_seq, dtype=ts_dtype)
    entities = np.empty(n_seq, dtype="U64")

    for i, (sid, eidx) in enumerate(zip(store.symbol_idx, store.end_idx, strict=True)):
        sid, eidx = int(sid), int(eidx)
        X[i] = store.features[sid][eidx - store.lookback : eidx]
        y[i] = store.targets[sid][eidx]
        timestamps[i] = store.timestamps[sid][eidx]
        entities[i] = store.entities[sid]

    return X, y, timestamps, entities


def _sample_sequence_positions(
    counts: np.ndarray,
    max_sequences: int,
    stride: int = 0,
) -> list[np.ndarray | None]:
    """在保持所有标的均有覆盖的前提下抽取序列终点。

    ``stride`` 用于间隔序列终点，数量随间隔变化；这对应 ``modeling.dl.train_sequence_stride_horizons`` 的声明。步长按每个标的分别应用，
    并根据该标的的有效终点计数，而非面板行数：缺少某些 bar 的标的在缺口处没有窗口终点，因此按终点间隔是逐标的索引所能支持的、最接近按时间
    间隔的做法。只要标的至少有一个有效终点，就会保留其第一个终点，因此步长抽样不会将标的从资产池中移除。

    ``max_sequences`` 是另一种方式。它固定总数并据此推导间距，因此长度不同的两折会使用不同间距；这是固定预算带来的代价。
    """

    sampled_positions: list[np.ndarray | None] = [None] * len(counts)
    if stride > 1:
        for idx, n_seq in enumerate(counts):
            if n_seq > stride:
                sampled_positions[idx] = np.arange(0, int(n_seq), stride, dtype=np.int64)
            elif n_seq > 1:
                sampled_positions[idx] = np.zeros(1, dtype=np.int64)
        return sampled_positions
    if max_sequences <= 0 or int(counts.sum()) <= max_sequences:
        return sampled_positions

    active_symbols = np.flatnonzero(counts > 0)
    n_active_symbols = len(active_symbols)
    if max_sequences < n_active_symbols:
        raise ValueError(
            f"max_sequences={max_sequences:,} is smaller than the symbol count "
            f"({n_active_symbols:,}); cannot preserve full universe coverage"
        )

    alloc = np.zeros(len(counts), dtype=np.int64)
    alloc[active_symbols] = 1
    remaining = max_sequences - n_active_symbols
    extra_capacity = np.maximum(counts - alloc, 0)

    if remaining > 0 and extra_capacity.sum() > 0:
        weighted_extra = np.floor(extra_capacity / extra_capacity.sum() * remaining).astype(
            np.int64
        )
        weighted_extra = np.minimum(weighted_extra, extra_capacity)
        alloc += weighted_extra
        remaining -= int(weighted_extra.sum())

    while remaining > 0:
        spare = counts - alloc
        available = np.flatnonzero(spare > 0)
        if len(available) == 0:
            break
        step = min(remaining, len(available))
        alloc[available[:step]] += 1
        remaining -= step

    for idx, n_seq in enumerate(counts):
        take = int(min(alloc[idx], n_seq))
        if take >= n_seq:
            continue
        offsets = (np.arange(take, dtype=np.int64) * n_seq) // take
        sampled_positions[idx] = offsets

    return sampled_positions


def _period_timestamp_grid(sorted_df: pd.DataFrame, *, date_col: str) -> tuple[int, np.ndarray]:
    """返回覆盖面板所有周期的 ``(first_period, timestamps)``。

    索引方式为 ``timestamps[period - first_period]``。即使某个周期没有任何标的行，也会为其保留单元格，因为固定频率面板的周期编号由频率推导，
    而不是从实际观测行生成；因此整个面板都缺失的 bar 会在编号中留下空洞，逐标的窗口可能跨过该位置。缺失周期的时间戳根据面板自身的周期间隔重建；
    若查找失败后退回到下一个存在的周期，就会让相邻两个单元格拥有相同时间戳，使窗口自身的时间轴不再单调。
    """

    pairs = sorted_df[[_SEQUENCE_PERIOD_COL, date_col]].drop_duplicates(
        subset=[_SEQUENCE_PERIOD_COL]
    )
    pairs = pairs.sort_values(_SEQUENCE_PERIOD_COL, kind="stable")
    periods = pairs[_SEQUENCE_PERIOD_COL].to_numpy(dtype=np.int64)
    stamps = pairs[date_col].to_numpy(dtype="datetime64[ns]").astype("int64")
    first = int(periods[0])
    span = int(periods[-1]) - first + 1
    grid = np.full(span, np.iinfo(np.int64).min, dtype=np.int64)
    grid[periods - first] = stamps
    missing = grid == np.iinfo(np.int64).min
    if missing.any():
        step_periods = np.diff(periods)
        step_time = np.diff(stamps)
        cadence = int(np.median(step_time[step_periods == 1])) if (step_periods == 1).any() else 0
        if cadence <= 0:
            cadence = int(np.median(step_time // np.maximum(step_periods, 1)))
        positions = np.arange(span, dtype=np.int64)
        anchor = np.maximum.accumulate(np.where(~missing, positions, -1))
        grid[missing] = grid[anchor[missing]] + (positions[missing] - anchor[missing]) * cadence
    return first, grid.astype("datetime64[ns]")


def _build_symbol_arrays(
    fold_df: pd.DataFrame,
    *,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
    emit_gap_mask: bool = True,
    min_end_timestamp: pd.Timestamp | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str], list[np.ndarray]]:
    """将一个折的数据帧转换为逐标的日历网格数组和窗口终点。

    每个标的在自身首尾行之间按面板预期观测周期铺设，因此数组索引运算对应的是日历周期运算。标的缺行的周期仍保留为单元格，特征缺失，
    ``observed`` 标记为 0，并记录距离上一次真实观测经过的周期数。只有当窗口结束于真实观测、目标值有限、至少
    ``min_observed_fraction`` 比例的单元格为真实观测，且连续缺失单元格数量不超过 ``max_consecutive_gap`` 时，窗口才符合条件。

    ``min_end_timestamp`` 限定窗口可预测的目标。验证帧会在折边界之前包含用于填充窗口的历史行，使首个验证窗口具有完整输入历史；若没有该限制，这些
    历史行本身也会被预测，从而为训练期目标生成验证预测。边界在此显式执行，而不依赖 priming 尾部长度；尾部长度按日历覆盖范围确定，并不表示预测的
    起始位置。
    """

    if fold_df.empty:
        return [], [], [], [], []

    features_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    timestamps_list: list[np.ndarray] = []
    entities: list[str] = []
    valid_positions_list: list[np.ndarray] = []

    sorted_df = fold_df.sort_values([entity_col, date_col], kind="stable")
    # 将日期列一次性转换为不带时区的 datetime64[ns]。带时区的 pandas datetime（例如 crypto 的 Datetime[ms, UTC]）经过 `.to_numpy()` 后仍为
    # pd.Timestamp 对象数组；传入 polars 后会变成 Object dtype，行编码路径（group_by/sort/join 键）无法处理该类型，并会因
    # "Unsupported in row encoding" 崩溃。IC 和下游排名操作只需要唯一日期键；时区仅作信息记录。
    date_col_dtype = sorted_df[date_col].dtype
    if hasattr(date_col_dtype, "tz") and date_col_dtype.tz is not None:
        sorted_df = sorted_df.assign(**{date_col: sorted_df[date_col].dt.tz_convert(None)})

    # 插入的单元仍需有时间戳，因为存储中的时间戳数组按网格位置索引。应从面板自身的 period/timestamp 配对中获取，而不是插值生成；这样插入单元
    # 才会标记其所代表的交易时段，不会落到面板实际不交易的日期。
    panel_first_period, panel_timestamps = _period_timestamp_grid(sorted_df, date_col=date_col)

    n_features = len(feature_names)
    n_mask = len(GAP_MASK_FEATURES) if emit_gap_mask else 0

    for symbol, sym_df in sorted_df.groupby(entity_col, sort=False):
        periods = sym_df[_SEQUENCE_PERIOD_COL].to_numpy(dtype=np.int64)
        if len(periods) == 0:
            continue
        first_period = int(periods[0])
        span = int(periods[-1]) - first_period + 1
        if span < lookback + 1:
            continue
        grid_index = periods - first_period

        observed = np.zeros(span, dtype=bool)
        observed[grid_index] = True

        feats = np.full((span, n_features + n_mask), np.nan, dtype=np.float32)
        if n_features:
            raw = sym_df[feature_names].to_numpy(dtype=np.float32, copy=True)
            # 缺失值应保留至标准化之后。若在此处填补，原始 0.0 会进入 _compute_feature_stats；对条件波动率这类严格为正的特征而言，零低于已观测最小值，
            # 因此没有模型估计值的标的会被模型误认为全市场最平静的标的，而非中性值。无穷值也按同样原因视为缺失：np.nan_to_num 默认会将 posinf 保留为
            # float32 最大值，破坏其他所有标的该特征的均值与标准差。
            raw[~np.isfinite(raw)] = np.nan
            feats[grid_index, :n_features] = raw

        # 距上一次真实观测经过的周期数。网格从该标的首次观测开始，因此每个单元都有定义。
        positions = np.arange(span, dtype=np.int64)
        last_observed = np.maximum.accumulate(np.where(observed, positions, -1))
        staleness = positions - last_observed
        if n_mask:
            # 按资格上限截断：更长的缺失区间不会出现在已接受的窗口中；若保留原值，停止报价 5,000 个交易时段的标的会决定
            # _compute_feature_stats 中该通道对所有其他标的的缩放尺度。
            feats[:, n_features] = observed.astype(np.float32)
            feats[:, n_features + 1] = np.minimum(staleness, max_consecutive_gap).astype(np.float32)

        targets = np.full(span, np.nan, dtype=np.float32)
        targets[grid_index] = sym_df[label_col].to_numpy(dtype=np.float32)

        # 显式转换为 datetime64[ns]，避免下游 concat/np.asarray 回退为 object dtype。
        timestamps = panel_timestamps[first_period - panel_first_period + positions]

        gap_bound = min(max_consecutive_gap, lookback)
        candidate_positions = np.arange(lookback, span, dtype=np.int32)
        # 模型读取的窗口是 [end - lookback, end)，目标位于 end。
        observed_prefix = np.concatenate(([0], np.cumsum(observed, dtype=np.int64)))
        observed_in_window = (
            observed_prefix[candidate_positions] - observed_prefix[candidate_positions - lookback]
        )
        enough_observed = observed_in_window >= np.ceil(min_observed_fraction * lookback)

        # [s, e) 中存在超出上限的连续缺失，当且仅当 [s + max_consecutive_gap, e) 中有单元结束了一段至少包含
        # max_consecutive_gap + 1 个缺失单元的区间。
        run_too_long = staleness >= gap_bound + 1
        run_prefix = np.concatenate(([0], np.cumsum(run_too_long, dtype=np.int64)))
        gap_within_bound = (
            run_prefix[candidate_positions] - run_prefix[candidate_positions - lookback + gap_bound]
        ) == 0

        ends_on_observation = observed[candidate_positions]
        target_is_finite = np.isfinite(targets[candidate_positions])
        eligible = ends_on_observation & target_is_finite & enough_observed & gap_within_bound
        if min_end_timestamp is not None:
            boundary = pd.Timestamp(min_end_timestamp)
            if boundary.tz is not None:
                boundary = boundary.tz_localize(None)
            eligible &= timestamps[candidate_positions] >= boundary.to_datetime64()
        valid_positions = candidate_positions[eligible]

        features_list.append(feats)
        targets_list.append(targets)
        timestamps_list.append(timestamps)
        entities.append(str(symbol))
        valid_positions_list.append(valid_positions)

    return (
        features_list,
        targets_list,
        timestamps_list,
        entities,
        valid_positions_list,
    )


def _compute_feature_stats(
    features_list: list[np.ndarray], *, n_passthrough: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """不拼接数组，直接基于原始训练行计算均值和标准差。

    最后 ``n_passthrough`` 个通道保持原始尺度，记录的均值为零、尺度为一。它们是观测掩码和陈旧度计数，取值范围已经固定。对它们标准化会使“此单元从未
    被观测”这一含义依赖于该折恰好缺失了多少数据；因此，同一缺失状态在密集折和稀疏折中会以不同数值传给模型。
    """

    if not features_list:
        raise ValueError("No feature arrays available to compute scaling statistics")

    n_features = features_list[0].shape[1]
    sum_x = np.zeros(n_features, dtype=np.float64)
    sum_x2 = np.zeros(n_features, dtype=np.float64)
    n_rows = np.zeros(n_features, dtype=np.int64)

    for feats in features_list:
        observed = np.isfinite(feats)
        values = np.where(observed, feats, 0.0).astype(np.float64)
        sum_x += values.sum(axis=0, dtype=np.float64)
        sum_x2 += np.square(values).sum(axis=0, dtype=np.float64)
        n_rows += observed.sum(axis=0, dtype=np.int64)

    denominator = np.maximum(n_rows, 1)
    means = sum_x / denominator
    variances = np.maximum(sum_x2 / denominator - np.square(means), 0.0)
    stds = np.sqrt(variances)
    stds[stds == 0] = 1.0
    # 若某特征在训练中从未被观测，标准化后所有值均为零；后续标准化后填补也会得到相同结果。
    means[n_rows == 0] = 0.0
    if n_passthrough:
        means[-n_passthrough:] = 0.0
        stds[-n_passthrough:] = 1.0
    return means.astype(np.float32), stds.astype(np.float32)


def _normalize_feature_arrays(
    features_list: list[np.ndarray],
    means: np.ndarray,
    stds: np.ndarray,
) -> None:
    """原位标准化特征数组。"""

    for feats in features_list:
        feats -= means
        feats /= stds
        # 数组现在处于训练尺度上，因此 0.0 是已观测训练行的均值；缺失行在模型看来是平均值，而非极端值。linear 和 tabular 特征族通过不同方式得到相同效果：
        # SimpleImputer 用训练集的中位数填补，再对填补后的数据拟合 StandardScaler。因此标准化后的数值不同，但共同点是都用特征的中心值填补，而不是
        # 使用原始零值。
        np.nan_to_num(feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _build_sequence_index(
    valid_positions_list: list[np.ndarray],
    entities: list[str],
    max_sequences: int,
    stride: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """为序列存储构建平铺的标的和终点位置索引。"""

    counts = np.asarray([len(positions) for positions in valid_positions_list], dtype=np.int64)
    sampled_offsets = _sample_sequence_positions(counts, max_sequences, stride)
    symbol_parts: list[np.ndarray] = []
    end_parts: list[np.ndarray] = []

    for symbol_id, (entity, valid_positions, offsets) in enumerate(
        zip(entities, valid_positions_list, sampled_offsets, strict=True)
    ):
        del entity  # 实体顺序已记录在 symbol_id 列表中
        positions = valid_positions
        if offsets is not None:
            positions = positions[offsets]
        positions = positions.astype(np.int32, copy=False)
        symbol_parts.append(np.full(len(positions), symbol_id, dtype=np.int32))
        end_parts.append(positions)

    symbol_idx = np.concatenate(symbol_parts) if symbol_parts else np.array([], dtype=np.int32)
    end_idx = np.concatenate(end_parts) if end_parts else np.array([], dtype=np.int32)
    return symbol_idx, end_idx


def _sequence_period_numbers(
    timestamps: pd.Series,
    *,
    calendar_id: str | None = None,
) -> np.ndarray:
    """将时间戳映射到连续的预期观测周期。"""

    values = pd.DatetimeIndex(pd.to_datetime(timestamps)).as_unit("ns")
    unique = values.dropna().unique().sort_values()
    if len(unique) < 2:
        return np.zeros(len(values), dtype=np.int64)

    diffs = np.diff(unique.asi8)
    median_days = float(np.median(diffs)) / float(pd.Timedelta(days=1).value)
    intraday = unique.normalize().nunique() < len(unique)
    trades_on_weekends = bool(np.any(unique.dayofweek >= 5))

    if intraday:
        positive_diffs = diffs[diffs > 0]
        cadence_ns = int(pd.Series(positive_diffs).mode().iloc[0])
        if trades_on_weekends:
            return ((values.asi8 - unique[0].value) // cadence_ns).astype(np.int64)

        if calendar_id:
            import pandas_market_calendars as mcal

            calendar = mcal.get_calendar(calendar_id)
            schedule = calendar.schedule(
                start_date=(unique.min() - pd.Timedelta(days=7)).date(),
                end_date=(unique.max() + pd.Timedelta(days=7)).date(),
            )
            cadence = pd.Timedelta(cadence_ns, unit="ns")
            if values.tz is None:
                instant_candidates = (
                    values.tz_localize(calendar.tz).tz_convert("UTC"),
                    values.tz_localize("UTC"),
                )
            else:
                instant_candidates = (values.tz_convert("UTC"),)

            best_positions = np.full(len(values), -1, dtype=np.int64)
            for instants in instant_candidates:
                for closed, force_close in (("left", False), ("right", True)):
                    expected = mcal.date_range(
                        schedule,
                        frequency=cadence,
                        closed=closed,
                        force_close=force_close,
                    )
                    positions = expected.get_indexer(instants)
                    if np.count_nonzero(positions >= 0) > np.count_nonzero(best_positions >= 0):
                        best_positions = positions
            if np.all(best_positions >= 0):
                return best_positions.astype(np.int64)

        normalized = values.normalize()
        slot = (values.asi8 - normalized.asi8) // cadence_ns
        first_slot = int(slot.min())
        slots_per_session = int(slot.max() - first_slot + 1)
        session_number = np.busday_count(
            np.datetime64("1970-01-01", "D"),
            normalized.to_numpy(dtype="datetime64[D]"),
        )
        return (session_number * slots_per_session + slot - first_slot).astype(np.int64)

    if median_days >= 20:
        return (values.year * 12 + values.month).astype(np.int64)

    if median_days >= 4:
        return (values.to_period("W").asi8 - values.to_period("W").asi8.min()).astype(np.int64)

    if calendar_id:
        import pandas_market_calendars as mcal

        calendar = mcal.get_calendar(calendar_id)
        sessions = calendar.valid_days(
            start_date=unique.min().normalize(),
            end_date=unique.max().normalize(),
        ).tz_localize(None)
        positions = sessions.get_indexer(values.normalize().tz_localize(None))
        if np.all(positions >= 0):
            return positions.astype(np.int64)

    return unique.get_indexer(values).astype(np.int64)


def _build_val_df_with_priming(
    full_val_source: pd.DataFrame,
    *,
    entity_col: str,
    date_col: str,
    val_start: pd.Timestamp,
    lookback: int,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
) -> pd.DataFrame:
    """逐标的保留验证前的预热行及全部验证行。

    验证前的行用于为第一个验证目标提供输入窗口；这些行的标签不会作为验证目标输出，因为每个标的网格中的序列位置从 `lookback` 索引开始，且预热尾部
    按长度设计，使第一个目标恰好位于 val_start。

    尾部按观测数计量，而窗口按日历周期计量；报价稀疏的标的需要更多观测才能覆盖相同周期。取 `lookback` 个观测总会跨越至少 `lookback` 个周期，
    因此两种情况下都能构成首个窗口；但其中可能大部分是插入的缺失单元，从而无法通过观测比例检查，而该标的在生产环境中因可用历史更长，本可以通过。
    按观测比例确定尾部长度，可消除首个验证窗口与后续窗口之间的差异。
    """
    priming_rows = int(np.ceil(lookback / max(min_observed_fraction, 1e-9)))
    pieces: list[pd.DataFrame] = []
    for _, sym_df in full_val_source.groupby(entity_col, sort=False):
        sym_df = sym_df.sort_values(date_col, kind="stable")
        is_val = sym_df[date_col] >= val_start
        context_tail = sym_df.loc[~is_val].tail(priming_rows)
        val_part = sym_df.loc[is_val]
        if context_tail.empty and val_part.empty:
            continue
        pieces.append(pd.concat([context_tail, val_part], ignore_index=True))
    if not pieces:
        return full_val_source.iloc[0:0].copy()
    return pd.concat(pieces, ignore_index=True)


def _ensure_sequence_periods(
    dataset_pd: pd.DataFrame,
    *,
    date_col: str,
    calendar_id: str | None,
) -> None:
    cache_key = (
        date_col,
        calendar_id,
        len(dataset_pd),
        dataset_pd[date_col].iloc[0] if len(dataset_pd) else None,
        dataset_pd[date_col].iloc[-1] if len(dataset_pd) else None,
    )
    if (
        _SEQUENCE_PERIOD_COL not in dataset_pd.columns
        or dataset_pd.attrs.get(_SEQUENCE_PERIOD_CACHE_ATTR) != cache_key
    ):
        dataset_pd[_SEQUENCE_PERIOD_COL] = _sequence_period_numbers(
            dataset_pd[date_col],
            calendar_id=calendar_id,
        )
        dataset_pd.attrs[_SEQUENCE_PERIOD_CACHE_ATTR] = cache_key


def _coerce_boundary(value: pd.Timestamp | str, series: pd.Series) -> pd.Timestamp:
    boundary = pd.Timestamp(value)
    col_tz = getattr(series.dtype, "tz", None)
    if col_tz is not None and boundary.tz is None:
        return boundary.tz_localize(col_tz)
    if col_tz is None and boundary.tz is not None:
        return boundary.tz_localize(None)
    return boundary


def sequence_validation_keys(
    dataset_pd: pd.DataFrame,
    splits: list[dict],
    *,
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    calendar_id: str | None = None,
    max_predict_sequences: int = 0,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
) -> pl.DataFrame:
    """返回序列模型可以预测的精确验证键集合。

    ``max_predict_sequences`` 限制每折抽取的窗口数，并采用与 ``max_train_sequences`` 训练上限相同的均匀间隔规则和全标的覆盖保证。它必须与
    同一折传给 :func:`prepare_fold_sequence_stores` 的值一致，因为这些键构成已发布预测的校验契约。
    """
    _ensure_sequence_periods(dataset_pd, date_col=date_col, calendar_id=calendar_id)
    use_cols = [date_col, entity_col, label_col, _SEQUENCE_PERIOD_COL]
    frames: list[pl.DataFrame] = []
    for split in splits:
        val_start = _coerce_boundary(split["val_start"], dataset_pd[date_col])
        val_end = _coerce_boundary(split["val_end"], dataset_pd[date_col])
        val_mask = dataset_pd[date_col].between(val_start, val_end, inclusive="both")
        source = dataset_pd.loc[(dataset_pd[date_col] < val_start) | val_mask, use_cols]
        val_df = _build_val_df_with_priming(
            source,
            entity_col=entity_col,
            date_col=date_col,
            val_start=val_start,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
        )
        _, _, timestamps, entities, valid_positions = _build_symbol_arrays(
            val_df,
            feature_names=[],
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
            max_consecutive_gap=max_consecutive_gap,
            emit_gap_mask=False,
            min_end_timestamp=val_start,
        )
        sampled = _sample_sequence_positions(
            np.asarray([len(positions) for positions in valid_positions], dtype=np.int64),
            max_predict_sequences,
        )
        rows = [
            {
                "symbol": entities[symbol_id],
                "timestamp": pd.Timestamp(timestamps[symbol_id][position]),
                "fold": int(split["fold"]),
            }
            for symbol_id, positions in enumerate(valid_positions)
            for position in (
                positions if sampled[symbol_id] is None else positions[sampled[symbol_id]]
            )
        ]
        if rows:
            frames.append(pl.from_dicts(rows))
    if not frames:
        return pl.DataFrame(
            schema={"symbol": pl.String, "timestamp": pl.Datetime("ns"), "fold": pl.Int64}
        )
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("sequence request produced duplicate expected prediction keys")
    return expected


def prepare_fold_sequence_stores(
    dataset_pd: pd.DataFrame,
    *,
    train_mask: pd.Series,
    val_mask: pd.Series,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str,
    lookback: int,
    max_train_sequences: int = 0,
    max_predict_sequences: int = 0,
    train_sequence_stride: int = 0,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    fold_id: int | None = None,
    val_start: pd.Timestamp | str | None = None,
    calendar_id: str | None = None,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    max_consecutive_gap: int = DEFAULT_MAX_CONSECUTIVE_GAP,
) -> tuple[SequenceStore, SequenceStore, dict[str, int]]:
    """为一折构建标准化的训练和验证序列存储。

    提供 ``val_start`` 时，验证序列由每个标的验证开始前最后 ``lookback`` 个可观测行及其验证行组成。这会包含训练结束点之后的标签缓冲区周期。跨越
    预期观测缺失周期的窗口会被排除。

    ``val_start`` 为 None 时，验证序列从验证切片内的 ``lookback`` 位置开始，因此每个验证折最初的 ``lookback`` 个交易日会被丢弃。调用方应传入
    ``val_start``，使验证窗口与生产环境保持一致。
    """

    _ensure_sequence_periods(dataset_pd, date_col=date_col, calendar_id=calendar_id)
    feature_names = [name for name in feature_names if name not in GAP_MASK_FEATURES]
    use_cols = [date_col, entity_col, label_col, _SEQUENCE_PERIOD_COL, *feature_names]
    val_start_ts: pd.Timestamp | None
    if val_start is None:
        val_start_ts = None
    else:
        val_start_ts = _coerce_boundary(val_start, dataset_pd[date_col])

    if (
        temporal_by_fold is not None
        and temporal_keys
        and temporal_feature_names
        and fold_id is not None
    ):
        from utils.modeling import replace_temporal_columns

        train_df = replace_temporal_columns(
            dataset_pd,
            train_mask,
            temporal_by_fold,
            temporal_keys,
            temporal_feature_names,
            fold_id,
        )[use_cols].copy()

        if val_start_ts is not None:
            context_mask = dataset_pd[date_col] < val_start_ts
            full_val_source = replace_temporal_columns(
                dataset_pd,
                context_mask | val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )[use_cols]
            val_df = _build_val_df_with_priming(
                full_val_source,
                entity_col=entity_col,
                date_col=date_col,
                val_start=val_start_ts,
                lookback=lookback,
                min_observed_fraction=min_observed_fraction,
            ).copy()
        else:
            val_df = replace_temporal_columns(
                dataset_pd,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )[use_cols].copy()
    else:
        train_df = dataset_pd.loc[train_mask, use_cols].copy()

        if val_start_ts is not None:
            context_mask = dataset_pd[date_col] < val_start_ts
            full_val_source = dataset_pd.loc[context_mask | val_mask, use_cols]
            val_df = _build_val_df_with_priming(
                full_val_source,
                entity_col=entity_col,
                date_col=date_col,
                val_start=val_start_ts,
                lookback=lookback,
            ).copy()
        else:
            val_df = dataset_pd.loc[val_mask, use_cols].copy()

    train_features, train_targets, train_timestamps, train_entities, train_positions = (
        _build_symbol_arrays(
            train_df,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            min_observed_fraction=min_observed_fraction,
            max_consecutive_gap=max_consecutive_gap,
        )
    )
    val_features, val_targets, val_timestamps, val_entities, val_positions = _build_symbol_arrays(
        val_df,
        feature_names=feature_names,
        label_col=label_col,
        date_col=date_col,
        entity_col=entity_col,
        lookback=lookback,
        min_observed_fraction=min_observed_fraction,
        max_consecutive_gap=max_consecutive_gap,
        min_end_timestamp=val_start_ts,
    )

    if not train_features or not val_features:
        empty = SequenceStore(
            [], [], [], [], np.array([], dtype=np.int32), np.array([], dtype=np.int32), lookback
        )
        return (
            empty,
            empty,
            {
                "train_symbols": len(train_entities),
                "val_symbols": len(val_entities),
                "train_sequences": 0,
                "val_sequences": 0,
            },
        )

    means, stds = _compute_feature_stats(train_features, n_passthrough=len(GAP_MASK_FEATURES))
    _normalize_feature_arrays(train_features, means, stds)
    _normalize_feature_arrays(val_features, means, stds)

    train_symbol_idx, train_end_idx = _build_sequence_index(
        train_positions, train_entities, max_train_sequences, train_sequence_stride
    )
    val_symbol_idx, val_end_idx = _build_sequence_index(
        val_positions, val_entities, max_predict_sequences
    )

    train_store = SequenceStore(
        features=train_features,
        targets=train_targets,
        timestamps=train_timestamps,
        entities=train_entities,
        symbol_idx=train_symbol_idx,
        end_idx=train_end_idx,
        lookback=lookback,
        feature_mean=means.copy(),
        feature_scale=stds.copy(),
    )
    val_store = SequenceStore(
        features=val_features,
        targets=val_targets,
        timestamps=val_timestamps,
        entities=val_entities,
        symbol_idx=val_symbol_idx,
        end_idx=val_end_idx,
        lookback=lookback,
        feature_mean=means.copy(),
        feature_scale=stds.copy(),
    )

    return (
        train_store,
        val_store,
        {
            "train_symbols": train_store.n_symbols,
            "val_symbols": val_store.n_symbols,
            "train_sequences": train_store.n_sequences,
            "val_sequences": val_store.n_sequences,
        },
    )

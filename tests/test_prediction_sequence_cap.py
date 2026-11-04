"""预测阶段的 preview 上限：`max_predict_sequences`。

`max_train_sequences` 限制每折用于训练的窗口数量，但没有任何参数限制评分窗口数：`prepare_fold_sequence_stores` 用硬编码的 0 构造
验证索引，而 `sequence_validation_keys` 也没有接收上限。对于每个窗口的前向计算都很昂贵的架构，验证阶段会随 panel 扩大；这就是
`nasdaq100_microstructure` 的 patchtst 笔记本耗尽 600s 单元格预算，而另外三个同类笔记本只用 92-94s 的原因。

这些测试先分别固定两侧行为，再检查它们是否一致，因为关键故障并非“运行太慢”，而是两侧不一致：最终发布的 prediction set
与登记时对应的 keys 不匹配。
"""

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.sequence_dataset import (
    materialize_store_metadata,
    prepare_fold_sequence_stores,
    sequence_validation_keys,
)
from tests.test_sequence_dataset import _synthetic_fold_df

LOOKBACK = 20
FOLD = 3


def _fixture():
    df, train_mask, val_mask, val_start_ts, val_end_ts = _synthetic_fold_df()
    split = {
        "fold": FOLD,
        "train_start": pd.Timestamp("2020-01-01"),
        "train_end": pd.Timestamp("2020-12-31"),
        "val_start": val_start_ts,
        "val_end": val_end_ts,
    }
    return df, train_mask, val_mask, val_start_ts, split


def _declared(df, split, cap):
    return sequence_validation_keys(
        df,
        [split],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=LOOKBACK,
        max_predict_sequences=cap,
    )


def _stored(df, train_mask, val_mask, val_start_ts, cap):
    train_store, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=LOOKBACK,
        val_start=val_start_ts,
        max_predict_sequences=cap,
    )
    _, timestamps, symbols = materialize_store_metadata(val_store)
    keys = {
        (str(symbol), pd.Timestamp(timestamp), FOLD)
        for symbol, timestamp in zip(symbols, timestamps, strict=True)
    }
    return train_store, keys


class TestTheTwoHalvesAgree:
    """无论是否设置上限，声明的 keys 和评分窗口都必须是同一集合。"""

    @pytest.mark.parametrize("cap", [0, 12, 60])
    def test_declared_keys_equal_the_validation_store(self, cap):
        df, train_mask, val_mask, val_start_ts, split = _fixture()
        declared = set(_declared(df, split, cap).iter_rows())
        _, stored = _stored(df, train_mask, val_mask, val_start_ts, cap)
        assert declared == stored

    def test_a_cap_applied_to_only_one_half_desynchronises_them(self):
        """此测试防止的回归：只限制 keys，却不限制 store。"""
        df, train_mask, val_mask, val_start_ts, split = _fixture()
        declared = set(_declared(df, split, 12).iter_rows())
        _, stored_uncapped = _stored(df, train_mask, val_mask, val_start_ts, 0)
        assert declared != stored_uncapped


class TestTheCapActuallyBinds:
    def test_it_draws_no_more_than_the_cap(self):
        df, _, _, _, split = _fixture()
        assert _declared(df, split, 12).height == 12

    def test_it_draws_strictly_fewer_than_uncapped(self):
        df, _, _, _, split = _fixture()
        assert _declared(df, split, 12).height < _declared(df, split, 0).height

    def test_zero_means_uncapped(self):
        """canonical 运行传入 0，因此这项测试保证行为没有变化。"""
        df, _, _, _, split = _fixture()
        without = sequence_validation_keys(
            df,
            [split],
            label_col="y",
            date_col="timestamp",
            entity_col="symbol",
            lookback=LOOKBACK,
        )
        assert set(_declared(df, split, 0).iter_rows()) == set(without.iter_rows())


class TestWhatTheCapMustNotDo:
    def test_every_symbol_survives_the_cap(self):
        """若上限导致实体被丢弃，改变的就不只是横截面大小。"""
        df, _, _, _, split = _fixture()
        uncapped = {row[0] for row in _declared(df, split, 0).iter_rows()}
        capped = {row[0] for row in _declared(df, split, 12).iter_rows()}
        assert capped == uncapped
        assert len(capped) == 3

    def test_it_leaves_the_training_store_alone(self):
        """这是覆盖范围缩减，不是模型属性：拟合过程不能因此改变。"""
        df, train_mask, val_mask, val_start_ts, _ = _fixture()
        uncapped, _ = _stored(df, train_mask, val_mask, val_start_ts, 0)
        capped, _ = _stored(df, train_mask, val_mask, val_start_ts, 12)
        np.testing.assert_array_equal(capped.end_idx, uncapped.end_idx)
        np.testing.assert_array_equal(capped.symbol_idx, uncapped.symbol_idx)
        np.testing.assert_array_equal(capped.feature_mean, uncapped.feature_mean)

    def test_a_cap_below_the_symbol_count_is_refused(self):
        """为了满足数量而静默丢弃实体，比直接失败更糟。"""
        df, _, _, _, split = _fixture()
        with pytest.raises(ValueError, match="cannot preserve full universe coverage"):
            _declared(df, split, 2)

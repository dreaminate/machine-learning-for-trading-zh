"""扫描候选集不得包含发布者已退役的代次。

`superseded_members` 给出某个名称已不再采用哪些身份，但没有任何地方使用这一答案：
`load_prediction_index` 会从 `prediction_sets` 与 `training_runs` 的连接结果中构建 etfs 回测扫描；
这是 registry catalog，而 catalog 不包含 lineage。对 etfs registry 的测量（2026-08-27）显示，该索引中的 228 个
validation prediction set 有 11 个属于已退役代次——其中十个是 `latent_factors/cae`，一个是 `latent_factors/pca`——
并有一个占据了 shortlist 前十名席位，因此已退役代次挤掉了一个有效预测。这是选择缺陷，而非报告缺陷：
已退役行仍会被回测、排名，并传入 allocation。

`split_retired_members` 将两者连接起来。它刻意在 frame 层面处理，而不是再建一个 index loader：
notebook 仍会显示它扫描了哪个 index；被删除的内容也保留在可打印的 frame 中，而不是在查询里消失的计数。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from case_studies.research import (
    OfficialPopulation,
    split_retired_members,
    split_unpublished_members,
)
from case_studies.research.workspace import Study
from tests.test_research_workspace import _seed_release

GEN_A = ("aaaa11112222", "bbbb11112222")
GEN_B = ("bbbb11112222", "cccc33334444")


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, members, *, supersedes: str | None = None) -> OfficialPopulation:
    return OfficialPopulation.create(
        study,
        name="etfs-linear-validation-v1",
        member_kind="prediction",
        members=list(members),
        supersedes=supersedes,
    )


def _index(*hashes: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "prediction_hash": list(hashes),
            "family": ["linear"] * len(hashes),
            "ic_mean": [0.05] * len(hashes),
        }
    )


def test_a_retired_generation_leaves_the_candidate_set(study: Study) -> None:
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    split = split_retired_members(study, _index(*GEN_A, "cccc33334444"))

    assert split.retired["prediction_hash"].to_list() == ["aaaa11112222"]
    assert sorted(split.live["prediction_hash"].to_list()) == ["bbbb11112222", "cccc33334444"]


def test_a_member_the_refit_did_not_move_stays(study: Study) -> None:
    """退役是在名称范围内按成员执行的，因此未发生变更的 config 仍然有效。"""
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    split = split_retired_members(study, _index("bbbb11112222"))

    assert split.live.height == 1
    assert split.retired.is_empty()


def test_nothing_published_drops_nothing(study: Study) -> None:
    """空操作情形。干净 clone 没有 lineage，因此若筛选器在此处清空了整个扫描，情况会比不筛选更糟：运行会因 "no predictions" 失败，却没有任何说明。"""
    split = split_retired_members(study, _index(*GEN_A, "cccc33334444"))

    assert split.retired.is_empty()
    assert split.live.height == 3


def test_one_generation_with_no_supersedes_edge_drops_nothing(study: Study) -> None:
    """仅有一个已发布的 population，并不能证明任何成员已被退役。"""
    _publish(study, GEN_A)

    split = split_retired_members(study, _index(*GEN_A))

    assert split.retired.is_empty()
    assert split.live.height == 2


def test_the_split_is_a_partition(study: Study) -> None:
    """每个输入行都必须且只能落在其中一侧，而且两侧都保留 index 列。

    只断言数量，可能会让某个实现把同一行从两侧都删除，却仍然通过；错误配置的 anti-join 就会造成这种结果。
    """
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)
    index = _index(*GEN_A, "cccc33334444")

    split = split_retired_members(study, index)

    assert split.live.columns == index.columns
    assert split.retired.columns == index.columns
    rejoined = pl.concat([split.live, split.retired]).sort("prediction_hash")
    assert rejoined.equals(index.sort("prediction_hash"))


def test_an_empty_index_stays_empty_and_keeps_its_schema(study: Study) -> None:
    empty = _index().clear()

    split = split_retired_members(study, empty)

    assert split.live.is_empty()
    assert split.retired.is_empty()
    assert split.live.columns == empty.columns


def test_a_missing_identity_column_is_refused(study: Study) -> None:
    with pytest.raises(ValueError, match="prediction_hash"):
        split_retired_members(study, pl.DataFrame({"family": ["linear"]}))


# --- 成员关系能回答排除操作无法回答的问题 -----------------------------------------
#
# “未退役”与“已发布”之间的差别，在于有些身份从未被任何 population 列出。没有人退役实验性拟合，
# 因此 `split_retired_members` 会放行该结果，扫描也可能将其排入名额并传给下游，仿佛案例研究已发布它。
# 对 etfs registry 的测量（2026-08-30）显示，在 682 个 validation prediction set 中，有 134 个已被 supersede，
# 498 个已发布，另有 50 个虽然未被排除，却没有被任何 population 列出。

UNLISTED = "dddd55556666"


def test_a_prediction_no_population_lists_is_not_a_candidate(study: Study) -> None:
    _publish(study, GEN_A)

    split = split_unpublished_members(study, _index(*GEN_A, UNLISTED))

    assert split.live["prediction_hash"].to_list() == list(GEN_A)
    assert split.retired["prediction_hash"].to_list() == [UNLISTED]


def test_the_exclusion_split_admits_the_row_membership_rejects(study: Study) -> None:
    """两种处理得出的结果不同，这正是需要第二种处理的原因。

    本测试将同一 index 同时传给 `split_retired_members` 和成员关系划分进行断言，而不是只作描述；
    因此，如果排除划分以后被改成回答成员关系问题，二者的区别就不会悄然消失。
    """
    _publish(study, GEN_A)
    index = _index(*GEN_A, UNLISTED)

    assert UNLISTED in split_retired_members(study, index).live["prediction_hash"].to_list()
    assert UNLISTED not in split_unpublished_members(study, index).live["prediction_hash"].to_list()


def test_a_retired_generation_is_excluded_by_membership_too(study: Study) -> None:
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    live = split_unpublished_members(study, _index(*GEN_A, *GEN_B)).live["prediction_hash"]

    assert sorted(set(live.to_list())) == sorted(set(GEN_B))


def test_with_no_population_declared_every_candidate_survives(study: Study) -> None:
    """无法检查成员关系时，应使用排除划分作为替代，而不是拒绝所有候选项。

    fixture registry，或在 population 功能出现前创建的 study，都不会声明 population。此时若将范围缩小到空成员集合，
    就会拒绝所有候选项，并将其报告为案例研究没有发布任何内容。
    """
    index = _index(*GEN_A, UNLISTED)

    assert split_unpublished_members(study, index).live.height == index.height

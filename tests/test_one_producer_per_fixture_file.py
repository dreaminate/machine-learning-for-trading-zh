"""两个生产器写入了相同的四个夹具路径，后运行的生产器会覆盖前者。

``tests/generate_test_microstructure.py`` 会生成一个小型合成微观结构交易日。它写入的四个路径后来分别在生产环境中重新指定来源：2026-05-17 将 ITCH ``A``、``P`` 和 ``R`` 消息文件恢复为生产数据，以便 ``08_financial_features/02_microstructure_features`` 能够运行；2026-05-06 将 ``futures/market/individual/ES/data.parquet`` 恢复为生产数据，以符合当前期货数据 schema。生成器并未更新此信息。之后它会写入 20、3 和 3 行 ITCH 数据，对应被覆盖的 2,500、2,500 和 5 行生产数据；并以 345 根合成 ES bar 覆盖 19,361 根真实 bar。夹具最终取决于哪个生产器最后运行。

此前没有测试比较两个生产器，因此问题未被发现。本测试会分别读取生成器声明的生产数据路径以及 ``create_test_data.py`` 声明的相同四个路径，并要求两组声明对夹具形成互斥分区，而非彼此重叠。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))

import generate_test_microstructure as generator  # noqa: E402

from tests.create_test_data import DATASETS  # noqa: E402


def _declared_owners(relative: str) -> list[str]:
    """返回 create_test_data.py 中声明归属 ``relative`` 的数据集名称。"""
    return [
        dataset.name
        for dataset in DATASETS
        if any(
            relative == owned.as_posix() or relative.startswith(f"{owned.as_posix()}/")
            for owned in dataset.owns
        )
    ]


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> set[str]:
    """返回合成数据生成器写入的全部路径，以其根目录为基准。"""
    root = tmp_path_factory.mktemp("generated")
    return {path.relative_to(root).as_posix() for path in generator.generate_all(root, quiet=True)}


def test_the_generator_writes_nothing_production_owns(generated: set[str]) -> None:
    """直接检查缺陷本身：若两个生产器都写入同一路径，该路径便没有唯一归属者。"""
    contended = sorted(generated & generator.PRODUCTION_SOURCED)
    assert not contended, (
        f"{contended} are written by tests/generate_test_microstructure.py and also "
        "declared as production-sourced. Whichever producer runs last wins, which is "
        "how 19,361 real ES bars became 345 synthetic ones."
    )


@pytest.mark.parametrize("relative", sorted(generator.PRODUCTION_SOURCED))
def test_every_production_sourced_path_has_exactly_one_builder(relative: str) -> None:
    """仅将路径从生成器中移除，只解决了一半问题。

    若从生成器中移除后未在其他位置声明该路径，就会留下没有任何构建器能够重现的夹具文件，这是从相反方向产生的同一缺陷。
    """
    owners = _declared_owners(relative)
    assert len(owners) == 1, (
        f"{relative} is claimed by {owners or 'no dataset'} in create_test_data.py; "
        "it needs exactly one."
    )


def test_no_generated_path_is_also_claimed_in_create_test_data(generated: set[str]) -> None:
    """检查另一方向：两个生产器必须划分夹具路径，而不只是避免冲突。"""
    doubly_owned = {rel: owners for rel in sorted(generated) if (owners := _declared_owners(rel))}
    assert not doubly_owned, (
        f"tests/generate_test_microstructure.py writes {sorted(doubly_owned)}, which "
        f"create_test_data.py also claims: {doubly_owned}."
    )


def test_the_guard_is_what_stops_the_write(tmp_path, monkeypatch) -> None:
    """负向自检。

    若没有此项检查，即使生成器因其他原因（例如目录改名或代码块删除）停止写入那些路径，上方三个测试仍会通过，路径声明也会沦为装饰。清空声明后，这些写入必须重新出现。
    """
    monkeypatch.setattr(generator, "PRODUCTION_SOURCED", frozenset())
    written = {
        path.relative_to(tmp_path).as_posix()
        for path in generator.generate_all(tmp_path, quiet=True)
    }

    missing = sorted(
        path
        for path in (
            "equities/market/microstructure/nasdaq_itch/messages/A/part-000000.parquet",
            "equities/market/microstructure/nasdaq_itch/messages/P/part-000000.parquet",
            "equities/market/microstructure/nasdaq_itch/messages/R/part-000000.parquet",
            "futures/market/individual/ES/data.parquet",
        )
        if path not in written
    )
    assert not missing, (
        f"With the declaration emptied the generator still does not write {missing}, so "
        "the declaration is not what is holding those paths back and these tests prove "
        "nothing about it."
    )

"""ITCH 加载器需要解析一个解析器笔记本尚未写入的路径。

`03_market_microstructure/01_itch_parser` 会创建已解析的 `messages/` 目录。因此在初次运行时——已下载原始二进制文件，但尚未解析——必须在目录内容生成前指定写入位置。第 3 章其他笔记本都会读取该目录；若目录不存在，它们就会提示下载数据。
"""

import pytest

from data.equities import loader
from data.exceptions import DataNotFoundError


def _clean_start(tmp_path):
    """模拟下载脚本完成后的数据根目录：原始文件存在，messages 目录缺失。"""
    raw = tmp_path / "equities" / "market" / "microstructure" / "nasdaq_itch" / "raw"
    raw.mkdir(parents=True)
    (raw / "S013020-v50.txt.gz").write_bytes(b"")
    return raw.parent / "messages"


def test_absent_messages_is_the_download_instruction_for_a_reader(tmp_path, monkeypatch) -> None:
    messages = _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(get_base_path=True)

    assert not messages.exists()


def test_the_parser_notebook_is_told_where_to_write(tmp_path, monkeypatch) -> None:
    messages = _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    resolved = loader.load_nasdaq_itch(get_base_path=True, must_exist=False)

    assert resolved == messages
    resolved.mkdir(parents=True, exist_ok=True)
    assert (resolved.parent / "raw").exists()


def test_must_exist_false_without_get_base_path_is_refused(tmp_path, monkeypatch) -> None:
    _clean_start(tmp_path)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(ValueError, match="get_base_path"):
        loader.load_nasdaq_itch(must_exist=False)


def test_an_empty_messages_directory_still_refuses(tmp_path, monkeypatch) -> None:
    """若解析未写入任何内容，就不能因此隐藏后续笔记本的数据下载提示。

    `01_itch_parser` 此前会在解析路径时创建 `messages/`，而不是先检查原始二进制文件是否存在，因此没有数据源的读者会留下一个空目录。笔记本 02 至 07 只会请求路径；单独检查目录是否存在就会将空目录交给它们，随后因数据帧为空而失败，无法提示下载数据。空目录并不代表已经解析的数据。
    """
    messages = _clean_start(tmp_path)
    messages.mkdir(parents=True)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(get_base_path=True)
    with pytest.raises(DataNotFoundError):
        loader.load_nasdaq_itch(message_types=["A"])

    # 解析器仍须能够解析该路径，才能向其中写入文件。
    assert loader.load_nasdaq_itch(get_base_path=True, must_exist=False) == messages


def test_a_directory_holding_message_types_is_accepted(tmp_path, monkeypatch) -> None:
    """空目录规则不得拒绝真实存在的数据集目录。"""
    messages = _clean_start(tmp_path)
    (messages / "A").mkdir(parents=True)
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)

    assert loader.load_nasdaq_itch(get_base_path=True) == messages

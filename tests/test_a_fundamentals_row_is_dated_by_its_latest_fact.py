"""XBRL 基本面面板的日期不得早于该数据的申报日期。

`xbrl_download.py` 按（cik，财年季度）生成一行，并通过多次 SEC Frames 调用填充数据。Frames 会为每个事实返回该报告期*最新*申报中的内容，
因此同一季度的事实可能来自多份申报：资产负债表来自按时提交的原始报告，利润表则可能来自之后重新列报该数据的比较报告。

这些测试用于防止一类缺陷（读者于 2026-10-10 报告）：行日期取最先遇到的 accession，而非最后一个。这会把重述后的数值标在原始申报日期下，
形成 lookahead；而相关笔记本的主题正是 point-in-time 正确性。对默认的 20 个 CIK 测量后发现，118 组配对事实中有 109 组来自不同申报，
且更新后的申报时间最多晚了十二个月。

第二类缺陷是只读取 `filings.recent`。Submissions 会将大型申报者的旧申报分页放在 `filings.files` 中，因此默认 2022-2024 网格需要的 312 个 accession
中，有 53 个无法通过读取 `recent` 发现；它们进入面板时 `announcement_date` 为空，随后又被 as-of 查询静默丢弃。
"""

from __future__ import annotations

import importlib
import json

import polars as pl

downloader = importlib.import_module("data.equities.fundamentals.xbrl_download")


def _panel(accessions: list[str]) -> pl.DataFrame:
    """一行数据，形状与 `_build_fundamentals` 传给 `_add_filing_dates` 的数据相同。"""
    return pl.DataFrame(
        {
            "cik": [320193],
            "entity_name": ["Apple Inc."],
            "period_end": ["2024-09-28"],
            "accessions": [accessions],
            "assets": [364980000000.0],
        }
    )


def test_a_row_is_dated_by_its_latest_fact(tmp_path):
    """先提交的资产负债表不能决定之后被重述的营收数据的日期。"""
    original = "0000320193-24-000123"
    comparative = "0000320193-25-000456"
    downloader._save_cached_filing_dates(
        tmp_path,
        320193,
        {original: "2024-11-01", comparative: "2025-10-31"},
    )

    dated = downloader._add_filing_dates(_panel([original, comparative]), tmp_path)

    assert dated.height == 1, "the row must survive dating"
    assert dated["filing_date"][0] == "2025-10-31", (
        "dated by the earlier filing: the row would claim a 2025 restatement was public in 2024"
    )
    assert dated["accession"][0] == comparative, (
        "`accession` must name the filing that `announcement_date` came from"
    )


def test_the_latest_fact_wins_whatever_order_the_frames_arrive_in(tmp_path):
    """日期判定不能取决于 Frames 循环先处理哪个概念。"""
    early, late = "0000320193-24-000001", "0000320193-25-000002"
    downloader._save_cached_filing_dates(
        tmp_path, 320193, {early: "2024-11-01", late: "2025-10-31"}
    )

    forwards = downloader._add_filing_dates(_panel([early, late]), tmp_path)
    backwards = downloader._add_filing_dates(_panel([late, early]), tmp_path)

    assert forwards["filing_date"][0] == backwards["filing_date"][0] == "2025-10-31"


def test_an_unresolvable_accession_keeps_provenance_and_nulls_the_date(tmp_path):
    """若某行的申报日期无法解析，应明确表示未知，而不是猜测。"""
    downloader._save_cached_filing_dates(tmp_path, 320193, {"0000000000-00-000000": "2024-01-01"})

    dated = downloader._add_filing_dates(_panel(["0000320193-24-999999"]), tmp_path)

    assert dated["filing_date"][0] is None, "an unresolved accession must not invent a date"
    assert dated["accession"][0] == "0000320193-24-999999", (
        "the row must still record which filing it came from"
    )


def test_filing_dates_read_the_paged_submissions_documents(monkeypatch):
    """仅读取 `filings.recent` 会漏掉较早申报者的 accession。"""
    recent = {
        "filings": {
            "recent": {
                "accessionNumber": ["0000320193-25-000456"],
                "filingDate": ["2025-10-31"],
            },
            "files": [{"name": "CIK0000320193-submissions-001.json"}],
        }
    }
    paged = {
        "accessionNumber": ["0000320193-24-000123"],
        "filingDate": ["2024-11-01"],
    }

    class _Response:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return json.loads(json.dumps(self._payload))

    def fake_get(url, **_kwargs):
        return _Response(paged if "submissions-001" in url else recent)

    monkeypatch.setattr(downloader.requests, "get", fake_get)
    monkeypatch.setattr(downloader.time, "sleep", lambda _s: None)

    mapping = downloader._fetch_filing_dates(320193)

    assert mapping["0000320193-25-000456"] == "2025-10-31", "the recent block must still be read"
    assert mapping["0000320193-24-000123"] == "2024-11-01", (
        "the paged document was skipped: older accessions resolve to no filing date, "
        "and the panel drops those rows silently"
    )


def test_cik_732717_is_labelled_as_the_filer_that_files():
    """CIK 732717 对应 AT&T Inc.；该申报的标签是 COST。"""
    assert downloader.DEFAULT_CIK_TO_TICKER[732717] == "T"


def test_a_partly_resolved_row_is_not_dated_by_the_filing_that_did_resolve(tmp_path):
    """RoboRev 发现的问题：按最新*已解析*事实来确定日期会造成 lookahead。

    如果提供重述值的比较报告 accession 缺少申报日期，那么从其余可用记录中取最新日期，就会让该行使用原始申报日期，
    但仍保留重述后的数值。这正是本模块要防止的缺陷，只是从另一种情况体现出来。
    """
    original = "0000320193-24-000123"
    comparative = "0000320193-25-000456"
    # 只有原始申报日期能够解析。
    downloader._save_cached_filing_dates(tmp_path, 320193, {original: "2024-11-01"})

    dated = downloader._add_filing_dates(_panel([original, comparative]), tmp_path)

    assert dated["filing_date"][0] is None, (
        "dated 2024-11-01 while carrying a value from a 2025 filing: a row whose "
        "facts do not all resolve has no knowable knowledge time"
    )
    assert dated["accession"][0] in {original, comparative}, (
        "the row must still record provenance even when it cannot be dated"
    )

"""第 3 阶段：外部数据漂移在线 smoke test，每周运行，容忍偶发失败并自动建 issue。

每个免费数据源只执行一次极小的真实请求。测试断言数据源可访问、返回非空数据，且仍包含
下载脚本依赖的 schema。上游 provider 移动或重命名文件、改变 payload 结构时，对应测试
失败，每周 workflow 创建去重的 GitHub issue，以此检测数据漂移。

设计规则与 ``work/2026-07-06-public-test-suite/PLAN.md`` 一致：
- **只取极小样本**：2 个标的、短窗口或单个品种年度，绝不下载完整标的池或全历史；
- **不调用计费 API**：只运行免费数据源。FRED、OANDA 等免费 key 数据源在缺 key 时跳过；
  Kalshi、Polymarket 等受地区限制的数据源被阻断时跳过而非失败；
- **在 provider 层测试**：调用与 ``data/**/download.py`` 相同的 provider，使 API 变化
  在不写文件、不下载大数据的情况下暴露。

测试标记为 ``@pytest.mark.drift``，只由每周 ``drift`` job 收集，不在每个 PR 运行，
因为它们访问网络。

``DRIFT_SOURCES`` 是 ``tests/test_download_coverage.py`` 第 4 阶段约束的公开契约：
每个免费数据集都必须保留对应的 drift smoke test。
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.drift

# 本模块持续检查的免费数据源。第 4 阶段 coverage ratchet 要求每个免费
# ``data/**/download.py`` 都映射到这里，避免新数据集缺少 drift test
DRIFT_SOURCES: tuple[str, ...] = (
    "etf",  # data/etfs/market/download.py（Yahoo Finance）
    "crypto",  # data/crypto/market/download.py（Binance 公共接口）
    "fama_french",  # data/factors/ff_download.py（Ken French Library）
    "aqr",  # data/factors/aqr_download.py（AQR Research）
    "cot",  # data/futures/positioning/cot_download.py（CFTC）
    "fred",  # data/macro/download.py（FRED，免费 key）
    "firm_characteristics",  # 公司特征下载脚本（Google Drive）
    "fx",  # data/fx/market/download.py（OANDA，免费 key）
    "prediction_markets",  # 预测市场下载脚本（Kalshi 与 Polymarket）
)

# 使用近期短窗口，使每次请求足够小且规模确定
_START = "2024-01-02"
_END = "2024-01-10"


def _assert_schema(df, required: set[str], source: str) -> None:
    """只有返回非空数据且包含所需字段时，数据源才视为健康。"""
    import polars as pl

    assert isinstance(df, pl.DataFrame), f"{source}: expected a polars DataFrame"
    assert not df.is_empty(), f"{source}: reachable but returned zero rows (drift?)"
    missing = required - set(df.columns)
    assert not missing, f"{source}: missing expected column(s) {sorted(missing)} — schema drift"


# ---------------------------------------------------------------------------
# 无需 key 的免费数据源，每周任务始终运行
# ---------------------------------------------------------------------------


def test_etf_yahoo_reachable():
    """检查 ETF 标的池数据源 Yahoo Finance 的标准 OHLCV schema。"""
    from ml4t.data.providers.yahoo import YahooFinanceProvider

    provider = YahooFinanceProvider()
    try:
        df = provider.fetch_ohlcv("SPY", _START, _END, "daily")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp", "symbol", "open", "high", "low", "close"}, "etf/yahoo")


def test_crypto_binance_reachable():
    """检查 Binance 公共 premium index 数据源的标准 schema。"""
    from ml4t.data.providers.binance_public import BinancePublicProvider

    provider = BinancePublicProvider(market="futures")
    try:
        df = provider.fetch_premium_index(
            "BTCUSDT", start="2024-01-01", end="2024-01-05", interval="8h"
        )
    finally:
        provider.close()
    _assert_schema(df, {"timestamp", "symbol", "premium_index_close"}, "crypto/binance")


def test_fama_french_reachable():
    """检查 Ken French Library 可访问且包含 FF3 因子。"""
    from ml4t.data.providers.fama_french import FamaFrenchProvider

    provider = FamaFrenchProvider()
    try:
        df = provider.fetch("ff3", frequency="monthly", start="2023-01-01", end="2023-06-30")
    finally:
        provider.close()
    # Ken French 会不定期重命名或调整 CSV 压缩包格式，因此固定本书因子流水线读取的列。
    _assert_schema(df, {"timestamp", "Mkt-RF", "SMB", "HML", "RF"}, "fama_french")


def test_aqr_reachable(tmp_path):
    """AQR factor source — live download of the monthly QMJ workbook still parses.

    Unlike the other providers, ``AQRFactorProvider`` splits the live pull from
    the local read: ``download()`` fetches the Excel workbook from aqr.com, and
    ``__init__``/``fetch`` only read a pre-populated data directory. Mirror
    ``data/factors/aqr_download.py`` — a tiny one-dataset download into a temp
    dir, then read it back — so this smoke actually exercises AQR's website. A
    moved/renamed workbook or layout change surfaces here; a bare ``fetch`` would
    only read an ambient local cache and never touch the network.
    """
    from ml4t.data.providers.aqr import AQRFactorProvider

    # No date filter: the monthly QMJ panel is already small, and the provider's
    # date-string filter path is brittle. We only need reachability + that the
    # Excel workbook still parses to a timestamped frame.
    AQRFactorProvider.download(output_path=tmp_path, datasets=["qmj_factors"])
    provider = AQRFactorProvider(data_path=tmp_path)
    try:
        df = provider.fetch("qmj_factors")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp"}, "aqr")
    assert df.width >= 2, "aqr: QMJ workbook parsed but carries no factor columns — layout drift"


def test_cot_cftc_reachable(tmp_path, monkeypatch):
    """检查 CFTC 交易者持仓报告的单品种年度面板。"""
    from ml4t.data.cot import COTConfig, COTFetcher

    # cot_reports 会在当前工作目录写入临时 .txt 文件，因此将其隔离到仓库外。
    monkeypatch.chdir(tmp_path)
    fetcher = COTFetcher(COTConfig(products=["ES"], start_year=2024, end_year=2024))
    df = fetcher.fetch_product("ES")
    _assert_schema(df, {"report_date", "open_interest"}, "cot")


def test_firm_characteristics_gdrive_listing():
    """检查公司特征数据的 Google Drive 目录仍可列出。

    使用 ``skip_download=True`` 只列目录、不下载，可在极短时间内发现目录移动、重命名或
    gdown API 变化；这些问题曾导致公司特征下载失败，同时不会拉取约 1.5 GB 数据。
    """
    import os

    import gdown

    from data.equities.firm_characteristics.download import GDRIVE_FOLDER_URL

    listing = gdown.download_folder(GDRIVE_FOLDER_URL, skip_download=True, quiet=True)
    assert listing, "firm_characteristics: Google Drive folder listing is empty (moved/renamed?)"
    # raw 目录包含下载器获取并解压的源文件：RetChar.csv（转换器读取的约 1.1 GB
    # 特征表）和 datasets.zip（char/macro/RF 的 NumPy 切分）。任一文件重命名都会
    # 破坏下载，因此按 basename 固定其存在性，而不依赖解压后的目录结构。
    names = {os.path.basename(getattr(f, "path", str(f))) for f in listing}
    for required in ("RetChar.csv", "datasets.zip"):
        assert required in names, (
            f"firm_characteristics: '{required}' missing from Drive folder "
            f"(found {sorted(names)}) — upstream dataset renamed/moved"
        )


# ---------------------------------------------------------------------------
# 需要免费 key 的数据源；缺 key 时正常跳过，不产生费用
# ---------------------------------------------------------------------------


def test_fred_reachable():
    """检查 FRED 国债与宏观数据源；需要免费 API key，未设置时跳过。"""
    if not os.getenv("FRED_API_KEY"):
        pytest.skip("FRED_API_KEY not set — free-key source, nothing to charge")

    from ml4t.data.providers.fred import FREDProvider

    provider = FREDProvider()
    try:
        # DGS10 是 10 年期美国国债恒定期限收益率，属于稳定的免费序列。
        df = provider.fetch_ohlcv("DGS10", _START, _END, "daily")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp"}, "fred")


def test_fx_oanda_reachable():
    """检查 OANDA 外汇数据源；需要免费 API key，未设置时跳过。"""
    if not os.getenv("OANDA_API_KEY"):
        pytest.skip("OANDA_API_KEY not set — free-key source, nothing to charge")

    from ml4t.data.providers.oanda import OandaProvider

    provider = OandaProvider(api_key=os.environ["OANDA_API_KEY"])
    try:
        df = provider.fetch_ohlcv("EUR_USD", _START, _END, "daily")
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    _assert_schema(df, {"timestamp", "open", "high", "low", "close"}, "fx/oanda")


# ---------------------------------------------------------------------------
# 受地区限制的免费数据源；地区阻断时跳过而非失败
# ---------------------------------------------------------------------------


def test_prediction_markets_reachable():
    """检查 Kalshi 预测市场数据源；受地区限制时跳过。

    Kalshi 与 Polymarket 按司法辖区限制 API，因此端点正常时，部分地区的 listing 仍可能
    在网络层失败。该数据集为可选项；地区或网络阻断时跳过，避免受限 runner 触发虚假
    漂移 issue。
    """
    try:
        from ml4t.data.providers.kalshi import KalshiProvider
    except ImportError:
        pytest.skip("Kalshi provider not installed")

    provider = KalshiProvider()
    try:
        markets = provider.list_markets(limit=1)
    except Exception as exc:  # 网络或地区阻断；可选数据集
        pytest.skip(f"Kalshi unreachable from this runner (likely geo-restricted): {exc}")
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()

    if not markets:
        pytest.skip("Kalshi reachable but returned no markets (geo-filtered)")
    assert isinstance(markets, list) and markets[0].get("ticker"), (
        "prediction_markets: Kalshi listing shape changed (no 'ticker') — schema drift"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-m", "drift"]))

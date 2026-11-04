# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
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
# <a id="tick-data-dataset"></a>
#
# # 逐笔数据集
#
# 用于订单簿分析与市场微观结构研究的 逐订单（Market-by-Order）逐笔数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | Databento（MBO）、NASDAQ FTP（ITCH） |
# | **资产类别** | 美国股票 |
# | **频率** | 逐笔，微秒级 |
# | **覆盖方式** | 特定时点 |
# | **数据大小** | MBO 约 500 MB；ITCH 每日约 5 GB |
# | **API 密钥** | MBO 使用 `DATABENTO_API_KEY`，**付费**；ITCH 无需 |
# | **加载器** | `load_mbo_data()`、`load_nasdaq_itch()` |
#
# **说明**：MBO 数据费用较高，约每标的每日 0.50 美元；ITCH 免费，但需要自行解析。

# %%
"""逐笔数据的下载、探索与更新流程。"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 提供两类逐笔数据源：
#
# | 数据源 | 类型 | 费用 | 解析状态 |
# |--------|------|------|---------|
# | Databento MBO | 订单簿事件 | 每标的每日约 0.50 美元 | 已预处理 |
# | NASDAQ ITCH | 交易所原始数据流 | 免费 | 需要解析 |
#
# **MBO（Market-By-Order）**：已清洗的新增、修改、撤单与成交等订单簿事件。
# **ITCH**：原生 NASDAQ TotalView-ITCH 5.0 消息，需要解析二进制格式。

# %%
print("=== Tick Data Configuration ===")
print()
print("Databento MBO:")
print("  Provider: Databento API (XNAS.ITCH dataset)")
print("  Cost: ~$0.45-0.50 per symbol per day")
print("  Default symbols: NVDA, SPY, TSLA")
print("  Format: Pre-processed Parquet")
print()
print("NASDAQ ITCH:")
print("  Provider: NASDAQ FTP (free)")
print("  Cost: Free (requires parsing)")
print("  File size: 4-6 GB per day (compressed)")
print("  Format: Binary (requires parsing)")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# <a id="databento-mbo-paid"></a>
#
# ### Databento MBO（付费）
#
# Databento 需要付费 API 密钥，新账户可获得 125 美元免费额度。
#
# 1. 在 [Databento](https://databento.com/signup) 注册；
# 2. 在控制面板中进入 **API Keys**；
# 3. 将密钥写入 `.env` 文件：
#
# ```bash
# DATABENTO_API_KEY=db-your-api-key-here
# ```
#
# <a id="nasdaq-itch-free"></a>
#
# ### NASDAQ ITCH（免费）
#
# 无需 API 密钥，可从 NASDAQ FTP 服务器免费获取。

# %%
# 检查 Databento API 密钥是否已配置
databento_key = os.getenv("DATABENTO_API_KEY")
if databento_key:
    print(f"DATABENTO_API_KEY: {databento_key[:8]}... (configured)")
else:
    print("DATABENTO_API_KEY: Not configured")
    print("  Get key at: https://databento.com/signup ($125 free credit)")

print()
print("NASDAQ ITCH: No API key required (free FTP access)")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# **警告**：MBO 数据费用较高，下载前必须先估算费用。

# %%
# 默认配置
DEFAULT_MBO_SYMBOLS = ["NVDA", "SPY", "TSLA"]
DEFAULT_MBO_DAYS = 10


def get_trading_dates(start_date: str, end_date: str) -> list[str]:
    """生成起止日期之间的交易日列表，按周一至周五计算。"""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # 跳过周末
            dates.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)

    return dates


def estimate_mbo_cost(
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """估算 MBO 下载费用。

    参数：
        symbols: 标的列表，默认为 NVDA、SPY、TSLA。
        dates: YYYYMMDD 格式的日期列表。
        start_date: 未提供 dates 时使用的起始日期，格式为 YYYY-MM-DD。
        end_date: 未提供 dates 时使用的结束日期，格式为 YYYY-MM-DD。

    返回：
        费用估算字典。
    """
    if symbols is None:
        symbols = DEFAULT_MBO_SYMBOLS

    if dates is None and start_date and end_date:
        dates = get_trading_dates(start_date, end_date)
    elif dates is None:
        # 默认 10 个交易日
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=20)
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-DEFAULT_MBO_DAYS:]

    cost_per_symbol_day = 0.50
    total_symbol_days = len(symbols) * len(dates)
    estimated_cost = total_symbol_days * cost_per_symbol_day

    print("=== MBO Cost Estimate ===")
    print(f"Symbols: {symbols}")
    print(f"Days: {len(dates)} ({dates[0]} to {dates[-1]})")
    print(f"Total symbol-days: {total_symbol_days}")
    print(f"Cost per symbol-day: ${cost_per_symbol_day:.2f}")
    print("")
    print(f"ESTIMATED COST: ${estimated_cost:.2f}")

    return {
        "symbols": symbols,
        "num_days": len(dates),
        "total_symbol_days": total_symbol_days,
        "estimated_cost_usd": estimated_cost,
    }


def download_mbo_data(
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    dry_run: bool = True,  # 为避免误产生费用，默认只预览
    force: bool = False,
):
    """从 Databento 下载 MBO 逐笔数据。

    参数：
        symbols: 标的列表，默认为 NVDA、SPY、TSLA。
        dates: YYYYMMDD 格式的日期列表。
        start_date: 未提供 dates 时使用的起始日期，格式为 YYYY-MM-DD。
        end_date: 未提供 dates 时使用的结束日期，格式为 YYYY-MM-DD。
        dry_run: 为 True 时只显示费用估算，不执行下载；默认 True。
        force: 为 True 时即使数据已存在也重新下载。
    """
    import databento as db

    from utils import ML4T_DATA_PATH

    if symbols is None:
        symbols = DEFAULT_MBO_SYMBOLS

    if dates is None and start_date and end_date:
        dates = get_trading_dates(start_date, end_date)
    elif dates is None:
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=20)
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-DEFAULT_MBO_DAYS:]

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order"

    print("=== MBO Data Download ===")
    print(f"Symbols: {symbols}")
    print(f"Dates: {len(dates)} days ({dates[0]} to {dates[-1]})")
    print(f"Output: {output_dir}")

    # 始终显示费用估算
    estimate = estimate_mbo_cost(symbols, dates)

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}: {len(dates)} days")
        print("\nSet dry_run=False to actually download.")
        print(f"WARNING: This will cost ~${estimate['estimated_cost_usd']:.2f}")
        return

    # 检查 API 密钥
    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    client = db.Historical(api_key)

    print(f"\nDownloading {len(symbols)} symbols x {len(dates)} days...")
    for symbol in symbols:
        symbol_dir = output_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for date in dates:
            output_file = symbol_dir / f"{date}.parquet"

            if output_file.exists() and not force:
                print(f"  Skipping {symbol}/{date} (exists)")
                continue

            print(f"  {symbol}/{date}...", end=" ", flush=True)
            try:
                date_str = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
                data = client.timeseries.get_range(
                    dataset="XNAS.ITCH",
                    schema="mbo",
                    symbols=[symbol],
                    start=f"{date_str}T00:00:00",
                    end=f"{date_str}T23:59:59",
                )

                df = data.to_df()
                if len(df) > 0:
                    pl_df = pl.from_pandas(df.reset_index())
                    pl_df.write_parquet(output_file)
                    print(f"OK ({len(df):,} events)")
                else:
                    print("No data")
            except Exception as e:
                print(f"ERROR: {e}")

    print("\n=== Complete ===")
    print(f"Data saved to: {output_dir}")


def download_nasdaq_itch(date: str = "01302020", dry_run: bool = False):
    """下载 NASDAQ ITCH 样本数据。

    参数：
        date: MMDDYYYY 格式的日期，默认 01302020。
        dry_run: 为 True 时只显示待下载内容。
    """
    from ml4t.data.providers.nasdaq_itch import ITCHSampleProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "raw"

    print("=== NASDAQ ITCH Download ===")
    print("Source: NASDAQ TotalView-ITCH 5.0")
    print("URL: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/")
    print(f"Date: {date}")
    print(f"Output: {output_dir}")
    print()
    print("WARNING: Files are 4-6 GB each!")
    print("   Download may take 30-60 minutes.")
    print("   Requires parsing before use (see Chapter 4 notebooks)")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        print(f"  {date}.NASDAQ_ITCH50.gz (~5 GB)")
        print("\nSet dry_run=False to actually download.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = ITCHSampleProvider(download_path=output_dir)

    print(f"\nDownloading {date}.NASDAQ_ITCH50.gz...")
    output_path = provider.download(date_or_filename=date, output_path=output_dir)

    print("\n=== Complete ===")
    print(f"Data saved to: {output_path}")
    print("\nNext steps:")
    print("  1. Parse the binary data using the Rust parser or Python")
    print("  2. See Chapter 4 notebooks for parsing examples")


# %% [markdown]
# <a id="estimate-mbo-cost-always-do-this-first"></a>
#
# ### 估算 MBO 费用（必须先执行）

# %%
# 估算默认标的与日期的费用
estimate_mbo_cost()

# %% [markdown]
# <a id="download-mbo-data"></a>
#
# ### 下载 MBO 数据

# %%
# 默认试运行，只显示待下载内容
download_mbo_data(dry_run=True)

# %%
# 核对费用后，取消下一行注释执行实际下载
# download_mbo_data(dry_run=False)

# %% [markdown]
# <a id="download-nasdaq-itch"></a>
#
# ### 下载 NASDAQ ITCH

# %%
# 预览，不实际下载
download_nasdaq_itch(dry_run=True)

# %%
# 取消下一行注释即可下载；数据约 4-6 GB，耗时约 30-60 分钟
# download_nasdaq_itch(dry_run=False)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_mbo_data, load_nasdaq_itch

# %% [markdown]
# <a id="mbo-data-databento"></a>
#
# ### MBO 数据（Databento）

# %%
# 若数据可用，则加载 MBO
mbo = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-04")

print(f"Shape: {mbo.shape}")
print(f"Columns: {mbo.columns}")
print(f"Memory: {mbo.estimated_size('mb'):.1f} MB")

# %%
# 预览
mbo.head(10)

# %%
# 事件类型分布
if "action" in mbo.columns:
    print("Event types:")
    mbo.group_by("action").len().sort("len", descending=True)

# %% [markdown]
# <a id="nasdaq-itch"></a>
#
# ### NASDAQ ITCH 数据

# %%
# 若 ITCH 数据可用且已解析，则加载
itch = load_nasdaq_itch()

print(f"Shape: {itch.shape}")
print(f"Memory: {itch.estimated_size('mb'):.1f} MB")

# %%
# 消息类型分布
if "msg_type" in itch.columns:
    print("Message types:")
    itch.group_by("msg_type").len().sort("len", descending=True)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import get_profile_path, load_profile

from utils import ML4T_DATA_PATH

microstructure = ML4T_DATA_PATH / "equities" / "market" / "microstructure"

for name, data_path in [
    ("MBO", microstructure / "market_by_order"),
    ("ITCH", microstructure / "nasdaq_itch"),
]:
    profile_path = get_profile_path(data_path)
    profile = load_profile(profile_path)
    if profile is None:
        rel = profile_path.relative_to(ML4T_DATA_PATH)
        print(f"No {name} profile at $ML4T_DATA_PATH/{rel}")
    else:
        print(f"=== {name} Profile ===")
        print(f"Written by {profile.source}")
        print(profile.summary())

print(
    "\nThe two downloaders in this directory write raw vendor captures and do not go\n"
    "through ml4t.data.storage.data_profile, so neither dataset carries a profile today.\n"
    "Nothing in this notebook writes one either."
)

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 两个加载函数均支持按标的与日期筛选。

# %% [markdown]
# <a id="mbo-data"></a>
#
# ### MBO 数据

# %%
# 加载指定标的与日期
nvda = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-04")
print(f"NVDA Nov 4: {nvda.shape}")

# %%
# 加载多个标的
multi = load_mbo_data(symbols=["NVDA", "SPY"], start_date="2024-11-04", end_date="2024-11-04")
print(f"NVDA + SPY: {multi.shape}")

# %% [markdown]
# <a id="nasdaq-itch-1"></a>
#
# ### NASDAQ ITCH 数据

# %%
# 加载全部已解析消息
itch_day = load_nasdaq_itch()
print(f"ITCH messages: {itch_day.shape}")

# %%
# 加载指定消息类型
# trades = load_nasdaq_itch(message_types=["P", "Q"])

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### Databento MBO
#
# - [Databento 文档](https://databento.com/docs/)
# - [XNAS.ITCH 数据集](https://databento.com/docs/datasets/xnas-itch)
# - [MBO 数据结构](https://databento.com/docs/schemas/mbo)
#
# <a id="mbo-event-types"></a>
#
# ### MBO 事件类型
#
# | 动作 | 说明 |
# |--------|-------------|
# | `A` | 向订单簿新增订单 |
# | `M` | 修改已有订单 |
# | `C` | 撤销订单 |
# | `T` | 成交执行 |
# | `F` | 订单全部成交 |
#
# ### NASDAQ ITCH
#
# - [NASDAQ TotalView-ITCH](https://www.nasdaq.com/docs/TotalView-ITCH-5-0.pdf)
# - [NASDAQ FTP](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/)
#
# <a id="itch-message-types"></a>
#
# ### ITCH 消息类型
#
# | 类型 | 说明 |
# |------|-------------|
# | `S` | 系统事件 |
# | `R` | 证券目录 |
# | `A` | 新增订单，不含 MPID |
# | `F` | 新增订单，含 MPID |
# | `E` | 订单成交 |
# | `C` | 带成交价的订单成交 |
# | `X` | 撤单 |
# | `D` | 删除订单 |
# | `U` | 替换订单 |
# | `P` | 普通成交，非交叉成交 |
# | `Q` | 交叉成交（cross trade） |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **MBO**：已预处理，时间戳已清理，数据结构一致；
# - **ITCH**：原始二进制，需要解析并统一时间戳；
# - **MBO 费用**：每标的每日约 0.45-0.50 美元；
# - **ITCH 大小**：压缩后每日约 4-6 GB。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 逐笔数据通常针对特定分析区间，按**特定时点**下载。
#
# <a id="mbo-updates"></a>
#
# ### MBO 更新
#
# ```python
# # 下载指定日期，必须先估算费用
# estimate_mbo_cost(symbols=["AAPL"], start_date="2024-12-01", end_date="2024-12-05")
# download_mbo_data(symbols=["AAPL"], start_date="2024-12-01", end_date="2024-12-05", dry_run=False)
# ```
#
# <a id="itch-updates"></a>
#
# ### ITCH 更新
#
# ```python
# # 下载指定日期
# download_nasdaq_itch(date="01152025", dry_run=False)
# ```
#
# <a id="cost-considerations"></a>
#
# ### 费用考量
#
# | 数据类型 | 费用 | 建议 |
# |-----------|------|----------------|
# | MBO | 每标的每日约 0.50 美元 | 仅下载所需区间 |
# | ITCH | 免费 | 按需下载，每日约 5 GB |
#
# **最佳实践**：广泛市场分析使用 ITCH，特定标的分析使用 MBO。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 数据源 | 费用 | 格式 | 使用场景 |
# |--------|------|--------|----------|
# | Databento MBO | 每标的每日约 0.50 美元 | 预处理 Parquet | 特定标的分析 |
# | NASDAQ ITCH | 免费 | 原始二进制，每日约 5 GB | 广泛市场分析 |
#
# **加载器**：
# - `load_mbo_data(symbols, start_date, end_date)`：Databento MBO；
# - `load_nasdaq_itch(date)`：NASDAQ ITCH。
#
# **主要用途**：订单簿重建、市场微观结构研究与做市分析。
# **必须执行**：下载 MBO 数据前先运行 `estimate_mbo_cost()`。

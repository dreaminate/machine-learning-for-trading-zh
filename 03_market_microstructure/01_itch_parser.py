# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # NASDAQ TotalView-ITCH：订单簿数据解析
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 Notebook 演示如何解析 NASDAQ TotalView-ITCH 二进制协议。理解 MBO
# （message-by-order，逐笔委托）数据，是构建市场微观结构机器学习特征的基础。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 理解 ITCH 5.0 二进制消息格式；
# - 使用 Python `struct` 模块解析 ITCH 消息；
# - 加载预先解析的 ITCH 数据开展分析；
# - 根据学习或生产需求，在 Python 与 Rust 解析器之间作出选择。
#
# ## 相关内容
#
# - **后续内容**：`02_itch_lob_reconstruction`，使用这些消息重建订单簿。
# - **相关内容**：`09_databento_mbo_analysis`，介绍另一种 MBO 数据源。
#
# ## 数据要求
#
# 可使用以下命令下载 ITCH 样例数据：
# ```bash
# python data/equities/market/microstructure/nasdaq_itch_download.py --list   # 列出可用文件
# python data/equities/market/microstructure/nasdaq_itch_download.py          # 下载默认样例
# ```
#
# 压缩文件约 5 GB，来源：https://emi.nasdaq.com/ITCH/

# %% [markdown]
# ## ITCH 消息类型
#
# [ITCH v5.0 规范](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf)定义了 20 余种消息类型：
#
# | 类型 | 名称 | 含义 |
# |------|------|------|
# | **S** | System Event | 开市、闭市等系统事件 |
# | **R** | Stock Directory | 证券代码信息与属性 |
# | **H** | Trading Action | 停牌、暂停交易与恢复交易 |
# | **Y** | Reg SHO Restriction | 卖空价格测试限制 |
# | **L** | Market Participant | 做市商报价状态 |
# | **V** | MWCB Decline Level | 全市场熔断阈值 |
# | **W** | MWCB Status | 熔断阈值触发状态 |
# | **A** | Add Order | 新限价委托进入订单簿 |
# | **F** | Add Order (MPID) | 与 A 相同，并包含市场参与者 ID |
# | **E** | Order Executed | 订单部分或全部成交 |
# | **C** | Order Executed w/Price | 以不同价格成交，常涉及隐藏订单 |
# | **X** | Order Cancel | 部分撤单 |
# | **D** | Order Delete | 从订单簿中完全删除订单 |
# | **U** | Order Replace | 修改价格或数量，语义等同撤单后重报 |
# | **P** | Trade | 非展示成交 |
# | **Q** | Cross Trade | 开盘或收盘集合竞价成交 |
# | **B** | Broken Trade | 取消已报告成交 |
# | **I** | NOII | 集合竞价净委托失衡指标 |
# | **J** | LULD Auction Collar | 涨跌停机制的集合竞价价格区间 |
# | **K** | IPO Quoting Period | IPO 报价时段信息 |
#
# 按时间顺序组合这些消息，即可重建任意时点的订单簿状态。

# %%
"""解析 NASDAQ TotalView-ITCH 二进制协议，生成结构化订单消息。"""

import gzip
import os
import shutil
import struct
import warnings
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from time import time

warnings.filterwarnings("ignore")

import polars as pl
from itch_message_specs import (
    FMT_DICT,
    MESSAGE_SPECS,
    NT_DICT,
    flush_to_parquet,
    parse_price4,
    parse_timestamp,
    print_message_formats,
)
from tqdm.auto import tqdm

from data import load_nasdaq_itch

# %% tags=["parameters"]
SKIP_PARSING = False

# %%
# 数据路径。
# 解析后消息的标准目录，同时作为读写目标。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
MESSAGE_DIR.mkdir(parents=True, exist_ok=True)

# 下载脚本取得的原始 ITCH 二进制输入。
ITCH_RAW_DIR = MESSAGE_DIR.parent / "raw"

print(f"Raw ITCH data (input): {ITCH_RAW_DIR}")
print(f"Parsed messages (output): {MESSAGE_DIR}")
_raw_present = ITCH_RAW_DIR.exists() and next(ITCH_RAW_DIR.iterdir(), None) is not None
print(f"Raw data exists: {_raw_present}")
if not _raw_present:
    print("  (run NB00_itch_download.py first to fetch the ITCH binary)")

# %% [markdown]
# ## 1. 消息规范
#
# 每类 ITCH 消息都有固定的二进制结构。`itch_message_specs.py` 使用 Python
# `struct` 模块定义格式，主要格式代码如下：
# - `H`：unsigned short，2 字节；
# - `I`：unsigned int，4 字节；
# - `Q`：unsigned long long，8 字节；
# - `s`：char，1 字节；`Ns`：N 个字符；
# - `>`：大端字节序。

# %%
# 显示从 `itch_message_specs.py` 加载的消息格式。
print_message_formats()

# %% [markdown]
# ## 2. 二进制解析示例
#
# 使用一条 Add Order 消息演示二进制解析。

# %%
# 构造一条 Add Order 样例消息。
# 格式为 `>HH6sQsI8sI`，采用大端字节序。

sample_add_order = struct.pack(
    ">HH6sQsI8sI",
    1234,  # stock_locate
    5678,  # tracking_number
    b"\x00\x00\x00\x00\x00\x01",  # timestamp：午夜后 1 纳秒
    9876543210,  # order_reference_number
    b"B",  # buy_sell_indicator
    100,  # shares
    b"AAPL    ",  # stock：右侧补空格至 8 个字符
    1500000,  # price：price4 格式中的 150.0000
)

print(f"Raw Add Order message ({len(sample_add_order)} bytes):")
print(f"  Hex: {sample_add_order.hex()}")

# %%
# 使用已定义的 `struct` 格式解析二进制数据。
parsed = struct.unpack(FMT_DICT["A"], sample_add_order)
add_order = NT_DICT["A"]._make(parsed)

print("Parsed Add Order Message:")
print("-" * 40)
for field, value in add_order._asdict().items():
    if isinstance(value, bytes):
        value = value.decode("ascii").strip()
    print(f"  {field:25}: {value}")

# %%
# 使用 `itch_message_specs` 中的辅助函数转换字段。
ts_ns = parse_timestamp(add_order.timestamp)
price = parse_price4(add_order.price)

print(f"Timestamp: {ts_ns:,} nanoseconds = {ts_ns / 1e9:.9f} seconds after midnight")
print(f"Price: ${price:.4f}")

# %% [markdown]
# ## 3. 加载预先解析的 ITCH 数据
#
# 如果已经通过 Rust 或 Python 解析器处理过 ITCH 数据，可直接加载结构化消息。分析时
# 建议使用这种方法。

# %%
# 检查本地已有数据。
print("ITCH Data Pipeline Status:")
print("-" * 50)

# 第 1 步：检查下载所得的原始二进制文件。
raw_files = []
if ITCH_RAW_DIR.exists():
    raw_files = list(ITCH_RAW_DIR.glob("*.gz")) + list(ITCH_RAW_DIR.glob("*.bin"))
print(f"Raw binary files: {len(raw_files)}")
for f in raw_files:
    print(f"  {f.name} ({f.stat().st_size / 1e9:.2f} GB)")

# 第 2 步：检查已解析消息；单个大写字母表示消息类型。
parsed_types = (
    [
        d
        for d in sorted(MESSAGE_DIR.iterdir())
        if d.is_dir() and len(d.name) == 1 and d.name.isupper()
    ]
    if MESSAGE_DIR.exists()
    else []
)
parsed_with_data = [d for d in parsed_types if list(d.glob("*.parquet"))]
print(f"Parsed message types: {len(parsed_with_data)}")
for msg_dir in parsed_with_data:
    name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
    n_files = len(list(msg_dir.glob("*.parquet")))
    print(f"  {msg_dir.name} ({name}): {n_files} files")

# %%
# 继续运行前，至少需要存在已解析数据。
trade_dir = MESSAGE_DIR / "P"
assert trade_dir.exists() and list(trade_dir.glob("*.parquet")), (
    f"No parsed ITCH data at {MESSAGE_DIR}.\n"
    "To set up the data pipeline:\n"
    "  1. Download raw data:  uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse (this notebook, Section 4) or use Rust parser (Section 6)\n"
    "  3. Parsed messages go to: data/equities/market/microstructure/nasdaq_itch/messages/"
)

trades = pl.read_parquet(trade_dir / "*.parquet")
print(f"\nLoaded {len(trades):,} trade messages")
print(f"Columns: {trades.columns}")

# %% [markdown]
# ## 4. 完整解析器实现
#
# 该 Python 解析器用于理解协议和解析流程。处理生产环境的大文件时，应使用第 6 节的
# Rust 解析器，其速度通常高一个数量级。


# %% [markdown]
# ### 解析辅助函数
#
# 解析器拆分为三个函数：`_read_frame` 读取一个二进制消息帧，`_decode_message`
# 负责解包和字段转换，`parse_itch_file` 负责主循环与缓冲式 Parquet 写入。


# %%
def _read_frame(f, pbar) -> tuple[str, bytes] | None:
    """读取一个 ITCH 消息帧：2 字节长度、1 字节类型及 payload。

    成功时返回 `(msg_type, payload)`；遇到文件结束或消息截断时返回 `None`。
    """
    # 2 字节大端长度前缀；消息长度包含类型字节。
    length_bytes = f.read(2)
    if len(length_bytes) < 2:
        return None
    pbar.update(2)

    msg_size = int.from_bytes(length_bytes, "big")

    # 1 字节消息类型。
    msg_type_byte = f.read(1)
    if len(msg_type_byte) < 1:
        print(f"\nWarning: Truncated message at byte {f.tell()}, expected type byte")
        return None
    pbar.update(1)

    msg_type = msg_type_byte.decode("ascii")

    # payload 长度为 `msg_size - 1`，因为 `msg_size` 包含类型字节。
    payload = f.read(msg_size - 1)
    if len(payload) < msg_size - 1:
        print(f"\nWarning: Truncated payload for message type {msg_type}")
        return None
    pbar.update(msg_size - 1)

    return msg_type, payload


# %% [markdown]
# 将二进制 payload 解码为 Python 字典：原始时间戳字节转换为纳秒整数，字节字符串
# 解码为 ASCII 并去除两端空格。


# %%
def _decode_message(msg_type: str, payload: bytes) -> dict | None:
    """将二进制 payload 解包为字典，并转换时间戳与字符串字段。

    成功时返回解析后的消息字典；`struct` 解包失败时返回 `None`。
    """
    try:
        parsed = struct.unpack(FMT_DICT[msg_type], payload)
        msg = NT_DICT[msg_type]._make(parsed)._asdict()
    except struct.error:
        return None

    # 将时间戳转换为午夜以来的纳秒数。
    if "timestamp" in msg:
        msg["timestamp"] = int.from_bytes(msg["timestamp"], "big")

    # 解码字符串字段。
    for field, value in msg.items():
        if isinstance(value, bytes):
            msg[field] = value.decode("ascii").strip()

    return msg


# %% [markdown]
# 主解析器顺序读取二进制文件，缓冲解码后的消息，并定期写入 Parquet，以限制内存占用。


# %% — single function body, helpers already extracted
def parse_itch_file(
    itch_file: Path,
    trading_day: date,
    output_dir: Path,
    max_buffered_messages: int = 10_000_000,
    max_messages: int | None = None,
) -> dict[str, int]:
    """解析 ITCH 二进制文件，并将消息保存为 Parquet。

    参数：
        itch_file：ITCH 二进制文件路径，仅支持 `.bin`，不直接读取 `.gz`。
        trading_day：用于构造完整时间戳的交易日期。
        output_dir：Parquet 输出目录，每种消息类型使用一个子目录。
        max_buffered_messages：缓冲消息总数达到该阈值时写盘。
        max_messages：测试时可选的消息数量上限。

    返回：
        各消息类型对应数量的字典。
    """
    # 交易日午夜时间；ITCH 时间戳表示相对午夜的纳秒偏移。
    base_ts = datetime(trading_day.year, trading_day.month, trading_day.day)
    file_counters: dict[str, int] = defaultdict(int)

    buffers = defaultdict(list)
    counts = Counter()
    file_size = itch_file.stat().st_size
    start_time = time()

    with (
        itch_file.open("rb") as f,
        tqdm(total=file_size, desc="Parsing ITCH", unit="B", unit_scale=True) as pbar,
    ):
        while True:
            if max_messages and sum(counts.values()) >= max_messages:
                print(f"\nLimit reached: {max_messages:,} messages")
                break

            frame = _read_frame(f, pbar)
            if frame is None:
                break
            msg_type, payload = frame
            counts[msg_type] += 1

            if msg_type not in FMT_DICT:
                continue

            msg = _decode_message(msg_type, payload)
            if msg is None:
                continue

            # 检查消息流结束标志。
            if msg_type == "S" and msg.get("event_code") == "C":
                print("\nEnd of Messages")
                flush_to_parquet(buffers, output_dir, base_ts, file_counters)
                break

            buffers[msg_type].append(msg)

            # 定期写盘。
            if sum(len(v) for v in buffers.values()) >= max_buffered_messages:
                flush_to_parquet(buffers, output_dir, base_ts, file_counters)

    # 将剩余缓冲消息全部写盘。
    if any(buffers.values()):
        flush_to_parquet(buffers, output_dir, base_ts, file_counters)

    elapsed = time() - start_time
    total = sum(counts.values())
    print(f"Parsed {total:,} messages in {elapsed:.1f}s ({total / elapsed:,.0f} msg/s)")

    return dict(counts)


# %%
# 定位 ITCH 数据文件；设置 `SKIP_PARSING` 时跳过解析。
if SKIP_PARSING:
    print("SKIP_PARSING=True: skipping ITCH binary parsing (uses pre-parsed data)")
    itch_file = None
    counts = {}
else:
    # 清理已有解析结果，避免不同解析器版本生成的 schema 相互冲突。
    # 设置 `ITCH_KEEP_EXISTING=1` 可跳过清理并继续使用现有数据。
    clear_existing = os.environ.get("ITCH_KEEP_EXISTING", "0") != "1"
    if clear_existing and MESSAGE_DIR.exists() and list(MESSAGE_DIR.glob("*/part-*.parquet")):
        print(f"Clearing existing parsed data in {MESSAGE_DIR}")
        print("  (Set ITCH_KEEP_EXISTING=1 to keep existing data)")
        shutil.rmtree(MESSAGE_DIR)
        MESSAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 查找压缩或未压缩的 ITCH 文件。
    gz_files = list(ITCH_RAW_DIR.glob("*.gz")) if ITCH_RAW_DIR.exists() else []
    bin_files = list(ITCH_RAW_DIR.glob("*.bin")) if ITCH_RAW_DIR.exists() else []

    if not gz_files and not bin_files:
        raise FileNotFoundError(
            f"No raw ITCH binary found at {ITCH_RAW_DIR}.\n"
            "Download first:\n"
            "  uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
        )

# %%
# 必要时解压文件，并提取交易日期。
if not SKIP_PARSING and (gz_files or bin_files):
    # 优先使用未压缩文件，否则先执行解压。
    if bin_files:
        itch_file = bin_files[0]
        print(f"Found uncompressed: {itch_file.name}")
    else:
        gz_file = gz_files[0]
        itch_file = gz_file.with_suffix(".bin")

        if not itch_file.exists():
            print(f"Decompressing {gz_file.name}...")
            with gzip.open(gz_file, "rb") as f_in, open(itch_file, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            print(f"Created: {itch_file.name} ({itch_file.stat().st_size / 1e9:.1f} GB)")
        else:
            print(f"Found: {itch_file.name}")

    # 从文件名提取交易日期，格式为 `MMDDYYYY.NASDAQ_ITCH50.bin`。
    date_str = itch_file.stem.split(".")[0]
    if len(date_str) == 8 and date_str.isdigit():
        trading_day = date(int(date_str[4:8]), int(date_str[:2]), int(date_str[2:4]))
    else:
        trading_day = date(2020, 1, 30)  # 无法解析文件名时使用备用日期。

    print(f"Trading day: {trading_day}")

    # 解析 ITCH 文件；参考机器处理完整交易日约需 22 分钟。
    if itch_file and itch_file.exists():
        counts = parse_itch_file(
            itch_file=itch_file,
            trading_day=trading_day,
            output_dir=MESSAGE_DIR,
            # max_messages=1_000_000,  # 测试时取消注释；完整解析时保持不设上限。
        )

        print("\nMessage counts:")
        for msg_type, count in sorted(counts.items(), key=lambda x: -x[1]):
            name = MESSAGE_SPECS.get(msg_type, {}).get("name", "Unknown")
            print(f"  {msg_type} ({name:25}): {count:>10,}")

# %% [markdown]
# ## 5. 消息类型分析
#
# 解析完成后，统计各类消息的分布。

# %%
# 消息类型分布：使用 lazy scan 计数，避免将全部数据载入内存。
print("Parsed Message Types:")
print("-" * 50)
for msg_dir in sorted(MESSAGE_DIR.iterdir()):
    if (
        msg_dir.is_dir()
        and len(msg_dir.name) == 1
        and msg_dir.name.isupper()
        and list(msg_dir.glob("*.parquet"))
    ):
        count = pl.scan_parquet(msg_dir / "*.parquet").select(pl.len()).collect().item()
        name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
        print(f"  {msg_dir.name} ({name:25}): {count:>12,} messages")

# %%
# schema 兼容性检查：确认每类消息均可正常读取。
print("Schema Compatibility Check:")
print("-" * 50)
for msg_dir in sorted(MESSAGE_DIR.iterdir()):
    if (
        msg_dir.is_dir()
        and len(msg_dir.name) == 1
        and msg_dir.name.isupper()
        and list(msg_dir.glob("*.parquet"))
    ):
        try:
            sample = pl.scan_parquet(msg_dir / "*.parquet").head(5).collect()
            name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
            print(f"  [OK] {msg_dir.name} ({name:25}): cols={list(sample.columns)[:4]}...")
        except Exception as e:
            print(f"  [FAIL] {msg_dir.name}: {e}")

# %% [markdown]
# ## 6. 使用 Rust 进行生产级解析
#
# 上述 Python 解析器便于学习，但处理完整交易日文件较慢。生产环境可使用速度高一个
# 数量级的 **Rust 解析器**。
#
# **代码仓库**：[github.com/ml4t/itch-parser](https://github.com/ml4t/itch-parser)
#
# ### 性能特征
#
# | 维度 | Python | Rust |
# |------|--------|------|
# | 速度 | 基准 | **快 10–20 倍** |
# | 内存 | 较高，消息缓存在内存中 | 较低，采用 streaming |
# | 用途 | 学习、调试 | 生产管线 |
#
# 实际加速幅度取决于磁盘 I/O 和 CPU。Rust 解析器采用内存映射 I/O 与零拷贝解析，
# 在现代硬件上通常能显著缩短处理时间。
#
# ### 安装
#
# ```bash
# # 克隆仓库
# git clone https://github.com/ml4t/itch-parser.git
# cd itch-parser
#
# # 构建 release 二进制文件
# cargo build --release
# ```
#
# ### 使用方法
#
# ```bash
# # 解析 ITCH 文件，支持 .gz 或未压缩文件
# ./target/release/itch_parser <input_file> <output_dir> <MMDDYYYY>
#
# # 示例
# ./target/release/itch_parser data/01302020.NASDAQ_ITCH50.gz ./messages 01302020
# ```
#
# 输出为按消息类型分区的 Parquet 文件，与本 Notebook 的 Python 代码及后续分析兼容。
#
# ### 解析器选择
#
# | 场景 | 建议 |
# |------|------|
# | 学习协议 | Python，即本 Notebook |
# | 调试解析问题 | Python |
# | 处理单个交易日 | 两者均可 |
# | 多日回测 | **Rust** |
# | 生产管线 | **Rust** |

# %% [markdown]
# ## 要点
#
# 1. **ITCH 协议**：纳秒精度的二进制 message-by-order 格式。
# 2. **消息类型**：A/F 表示新增，E/C 表示成交，X 表示部分撤单，D 表示删除，
#    U 表示替换。
# 3. **价格格式**：整数隐含 4 位小数，例如 150.0000 编码为 1500000。
# 4. **解析器选择**：学习与调试使用 Python，生产环境使用速度可快约 20 倍的 Rust。
#
# ### 后续内容
#
# - **订单簿重建**：`02_itch_lob_reconstruction`。
# - **交易活动概览**：`05_itch_trading_activity`，包含 E/C 成交消息补全。
#
# ---
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)

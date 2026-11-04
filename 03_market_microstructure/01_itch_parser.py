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
# <a id="nasdaq-totalview-itch-order-book-data-parsing"></a>
#
# # NASDAQ TotalView-ITCH：订单簿数据解析
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 Notebook 演示如何解析 NASDAQ TotalView-ITCH 二进制协议。理解 MBO
# （message-by-order，逐笔委托）数据，是构建市场微观结构机器学习特征的基础。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 从二进制文件中读取一条 ITCH v5.0 消息，确定它的起始位置、长度，以及它属于二十余种消息类型中的哪一种；
# - 使用 Python 的 `struct` 模块拆解消息字段，并转换 ITCH 使用的两种编码：从午夜起算的纳秒偏移量，以及隐含四位
#   小数位、以整数存储的价格；
# - 对完整交易日执行解析，并将每种消息类型写入各自的 Parquet 分区，使无法装入内存的交易日也能写入磁盘；
# - 加载已解析的交易日，并检查所有消息类型是否都能读回；
# - 判断何时适合使用 Python 解析器，何时应使用 Rust 解析器。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 §3.3 节“从原始消息到限价订单簿”中的大规模二进制解析小节及表 3.1；§3.2 将 ITCH 放在其他数据 feed 中介绍。
#
# <a id="cross-references"></a>
#
# ## 相关内容
#
# - **后续内容**：`02_itch_lob_reconstruction`，使用这些消息重建订单簿。
# - **相关内容**：`09_databento_mbo_analysis`，介绍另一种 MBO 数据源。
#
# <a id="data-requirements"></a>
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
# <a id="itch-message-types"></a>
#
# ## ITCH 消息类型
#
# [ITCH v5.0 规范](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf)定义了 20 余种消息类型：
#
# | 类型 | 名称 | 含义 |
# |------|------|------|
# | **S** | System Event | 市场开市、闭市事件 |
# | **R** | Stock Directory | 证券代码信息与属性 |
# | **H** | Trading Action | 停牌、暂停交易与恢复交易 |
# | **Y** | Reg SHO Restriction | 卖空价格测试限制 |
# | **L** | Market Participant | 做市商的市场参与者身份 |
# | **V** | MWCB Decline Level | 全市场熔断阈值 |
# | **W** | MWCB Status | 熔断阈值触发状态 |
# | **A** | Add Order | 新限价委托进入订单簿 |
# | **F** | Add Order (MPID) | 与 A 相同，并包含市场参与者 ID |
# | **E** | Order Executed | 与簿上已有订单部分或全部成交 |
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
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from time import time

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
from utils.paths import display_path

# %% tags=["parameters"]
SKIP_PARSING = False
# 停止前要读取的消息数量。设为 None 会解析完整交易时段，这也是随仓库提供的结果所依据的方式；设置较小的数量可先试用解析器。
MAX_MESSAGES = None

# %% [markdown]
# 解析过程从一个目录读取数据，并写入另一个目录。`load_nasdaq_itch(get_base_path=True)` 会从仓库的数据配置中解析
# 已解析消息的根目录，而不是使用这里手写的路径，因此同一个 Notebook 可以在本地检出目录和 Docker 镜像中运行。原始
# 二进制文件位于旁边的 `raw/` 目录中，下载脚本会将其放在那里。
#
# `must_exist=False` 使首次运行能够正常启动。对于本章其他 Notebook，缺少 `messages/` 目录就表示需要下载数据，
# 加载器拒绝继续是正确行为；而本 Notebook 负责创建该目录，因此在其中尚无数据时也必须知道目录路径。目录本身会在
# 第 4 节、即解析即将写入时创建：若在这里创建，那么没有原始 feed 的机器上就会留下一个空目录；而空目录恰好会使
# 加载器不再拒绝继续运行。

# %%
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True, must_exist=False)
ITCH_RAW_DIR = MESSAGE_DIR.parent / "raw"

print(f"Raw ITCH binary (input):  {display_path(ITCH_RAW_DIR)}")
print(f"Parsed messages (output): {display_path(MESSAGE_DIR)}")
raw_present = ITCH_RAW_DIR.exists() and next(ITCH_RAW_DIR.iterdir(), None) is not None
print(f"Raw binary present: {raw_present}")
if not raw_present:
    print(
        "  Fetch it first: "
        "uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
    )


def message_type_dirs() -> list[Path]:
    """返回按消息类型划分的子目录，每个目录名是一个大写字母。

    第 4 节运行前该列表为空：从未执行过解析的机器上连 `messages/` 目录都不存在，因此所有列出消息类型的单元都通过
    此函数获取目录。
    """
    if not MESSAGE_DIR.exists():
        return []
    return [
        d
        for d in sorted(MESSAGE_DIR.iterdir())
        if d.is_dir() and len(d.name) == 1 and d.name.isupper()
    ]


# %% [markdown]
# <a id="1-message-specifications"></a>
#
# ## 1. 消息规范
#
# 每类 ITCH 消息都有固定的二进制结构。`itch_message_specs.py` 使用 Python
# `struct` 模块定义格式，主要格式代码如下：
# - `H`：unsigned short（无符号短整数，2 字节）；
# - `I`：unsigned int（无符号整数，4 字节）；
# - `Q`：unsigned long long（无符号长整数，8 字节）；
# - `s`：char（1 字节）；`Ns`：N 个字符；
# - `>`：大端字节序。

# %%
# 显示从 `itch_message_specs.py` 加载的消息格式。
print_message_formats()

# %% [markdown]
# <a id="2-binary-parsing-example"></a>
#
# ## 2. 二进制解析示例
#
# 手动构造并解析一条 Add Order 消息，演示二进制解析的过程。

# %% [markdown]
# 手动打包一条消息，可以最快看清它的布局。Add Order 消息使用格式 `>HH6sQsI8sI`：大端字节序、两个 unsigned
# short、一个 6 字节时间戳、一个 8 字节订单编号、一个字符的买卖方向、股数、补齐到 8 个字符的证券代码，以及价格。
# 下方解包后会得到这些字段。

# %%
sample_add_order = struct.pack(
    ">HH6sQsI8sI",
    1234,  # stock_locate
    5678,  # tracking_number
    b"\x00\x00\x00\x00\x00\x01",  # timestamp：午夜后 1 纳秒
    9876543210,  # order_reference_number
    b"B",  # buy_sell_indicator
    100,  # shares
    b"AAPL    ",  # stock（补齐到 8 个字符）
    1500000,  # price：隐含四位小数，因此数值代表 $150。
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
# <a id="3-what-the-pipeline-holds-right-now"></a>
#
# ## 3. 当前流程中的数据
#
# 开始解析前，先确认数据状态：输入是原始二进制文件，输出是按消息类型划分的 Parquet 目录，两者都可能不存在。首次
# 运行时，已解析的数据为空；直到第 4 节写入后才会有数据。第 5 节会在有数据可读之后加载解析结果。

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

# 第 2 步：检查已解析的消息（一个大写字母表示一种消息类型）。
parsed_types = message_type_dirs()
parsed_with_data = [d for d in parsed_types if list(d.glob("*.parquet"))]
print(f"Parsed message types: {len(parsed_with_data)}")
for msg_dir in parsed_with_data:
    name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
    n_files = len(list(msg_dir.glob("*.parquet")))
    print(f"  {msg_dir.name} ({name}): {n_files} files")

# %% [markdown]
# <a id="4-full-parser-implementation"></a>
#
# ## 4. 完整解析器实现
#
# 下方解析器的实现侧重清晰易读。它在 Python 中逐条处理消息，因此每个步骤都一目了然；但解析完整交易日也需要约
# 20 分钟。第 6 节介绍 Rust 解析器，它输出相同的 Parquet 模式，更适合处理多个交易日。


# %% [markdown]
# <a id="parser-helpers"></a>
#
# ### 解析辅助函数
#
# 解析过程拆分为三个函数。`read_frame` 从文件中读取下一条消息，并返回其类型和原始字节；`decode_message` 将
# 这些字节转换为由 Python 值组成的字典；`parse_itch_file` 则执行循环、缓冲已解码的消息，并分批写出。


# %%
def read_frame(f, pbar) -> tuple[str, bytes] | None:
    """读取一帧 ITCH 消息：2 字节长度 + 1 字节类型 + 消息负载。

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
def decode_message(msg_type: str, payload: bytes) -> dict | None:
    """将二进制消息负载解包为 Python 字典，并转换其中的时间戳和字符串。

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


# %%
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

            frame = read_frame(f, pbar)
            if frame is None:
                break
            msg_type, payload = frame
            counts[msg_type] += 1

            if msg_type not in FMT_DICT:
                continue

            msg = decode_message(msg_type, payload)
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
        # 在这里创建目录，而不是在解析路径时创建：若一次运行没有找到原始二进制文件，却留下空的 messages/ 目录，
        # 后续 Notebook 调用 load_nasdaq_itch 时就不会报错。
        MESSAGE_DIR.mkdir(parents=True, exist_ok=True)
        counts = parse_itch_file(
            itch_file=itch_file,
            trading_day=trading_day,
            output_dir=MESSAGE_DIR,
            max_messages=MAX_MESSAGES,
        )

        print("\nMessage counts:")
        for msg_type, count in sorted(counts.items(), key=lambda x: -x[1]):
            name = MESSAGE_SPECS.get(msg_type, {}).get("name", "Unknown")
            print(f"  {msg_type} ({name:25}): {count:>10,}")

# %% [markdown]
# <a id="5-message-type-analysis"></a>
#
# ## 5. 消息类型分析
#
# 解析过程已为每种消息类型写出一个 Parquet 目录，因此现在可以读回数据。下方单元会检查成交消息（`P`），因为后续
# 单元将加载这种消息。完整交易时段一定包含成交，因此空的 `P` 目录意味着解析未完成，而不是当天恰好没有成交。这个
# 判断只适用于完整解析：若设置了 `MAX_MESSAGES`，运行可能在第一笔成交出现前就停止；遇到这种情况会报告缺少 `P`，
# 其余单元则使用本次试运行实际写出的消息类型继续处理。

# %%
trade_dir = MESSAGE_DIR / "P"
trade_files = sorted(trade_dir.glob("*.parquet")) if trade_dir.exists() else []

if not trade_files and MAX_MESSAGES is not None:
    print(
        f"No trade messages under {display_path(trade_dir)}: the parse stopped after "
        f"{MAX_MESSAGES:,} messages and a `P` need not appear that early. "
        "Set MAX_MESSAGES to None to read the whole session."
    )
else:
    assert trade_files, (
        f"No parsed trade messages at {trade_dir}.\n"
        "Section 4 writes them from the raw binary. If SKIP_PARSING is True, it was skipped\n"
        "and the store has to have been written by an earlier run or by the Rust parser of\n"
        "Section 6. If the raw binary is missing, fetch it first:\n"
        "  uv run python data/equities/market/microstructure/nasdaq_itch_download.py"
    )

    trades = pl.read_parquet(trade_dir / "*.parquet")
    print(f"Loaded {len(trades):,} trade messages")
    print(f"Columns: {trades.columns}")

# %%
# 消息类型分布：使用惰性扫描计数，无需载入全部数据。
written = [d for d in message_type_dirs() if list(d.glob("*.parquet"))]
print("Parsed Message Types:")
print("-" * 50)
if not written:
    print("  Nothing parsed yet - Section 4 writes these from the raw binary.")
for msg_dir in written:
    count = pl.scan_parquet(msg_dir / "*.parquet").select(pl.len()).collect().item()
    name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
    print(f"  {msg_dir.name} ({name:25}): {count:>12,} messages")

# %%
# 模式兼容性检查：验证每种消息类型都可以读取。
written = [d for d in message_type_dirs() if list(d.glob("*.parquet"))]
print("Schema Compatibility Check:")
print("-" * 50)
if not written:
    print("  Nothing parsed yet - Section 4 writes these from the raw binary.")
for msg_dir in written:
    try:
        sample = pl.scan_parquet(msg_dir / "*.parquet").head(5).collect()
        name = MESSAGE_SPECS.get(msg_dir.name, {}).get("name", "Unknown")
        print(f"  [OK] {msg_dir.name} ({name:25}): cols={list(sample.columns)[:4]}...")
    except Exception as e:
        print(f"  [FAIL] {msg_dir.name}: {e}")

# %% [markdown]
# <a id="6-production-parsing-with-rust"></a>
#
# ## 6. 使用 Rust 进行生产级解析
#
# 上方的 Python 解析器每次循环解码一条消息，而一个交易日包含数亿条消息。Rust 解析器使用内存映射读取同一协议文件，
# 并在不预先复制消息的情况下解包，因此既省去了逐条消息的解释器开销，也无需将解码后的消息全部保存在内存中。
#
# **代码仓库**：[github.com/ml4t/itch-parser](https://github.com/ml4t/itch-parser)
#
# 书中表 3.1 对同一台机器、同一个 13 GB 文件的测量结果约为：Python 用时 23 分钟、内存约 8 GB；Rust 用时不到
# 5 分钟、内存不到 500 MB。墙钟时间会随磁盘和 CPU 而变化，因此应将其视为数量级对比，而不是精确比率：差距大到足以
# 影响解析器的选择，但又不稳定到可以精确到小数位引用。本 Notebook 上方打印的吞吐量，是在当前运行机器上测得的同一
# 比较中 Python 解析器的结果。
#
# <a id="installation"></a>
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
# <a id="usage"></a>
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
# <a id="when-to-use-which"></a>
#
# ### 解析器选择
#
# | 使用场景 | 建议 |
# |----------|------|
# | 学习协议 | Python（本 Notebook） |
# | 调试解析问题 | Python |
# | 处理单个交易日 | 两者均可 |
# | 多日回测 | **Rust** |
# | 生产流程 | **Rust** |
#
# 两种解析器写出的 Parquet 模式相同，因此无论使用哪种解析器处理交易日，后续 Notebook 都无需改动即可读取。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **该协议按订单逐条发送消息（message-by-order）。** 每条会改变订单簿的消息都会指出它作用于哪一笔具体订单，
#    并带有纳秒级时间戳，因此才能重建订单簿。时段级消息——市场事件 `S`、证券目录 `R`、集合竞价交叉成交 `Q`——
#    不带订单编号，描述的是交易场所，而非单笔订单。
# 2. **七种消息类型构成订单簿。** `A` 和 `F` 添加订单，`E` 和 `C` 执行订单，`X` 撤销部分订单，`D` 删除订单，
#    `U` 替换订单。
# 3. **数值采用编码格式。** 价格以隐含四位小数的整数表示，时间戳则是从午夜起算的纳秒数，使用前都需要转换。
# 4. **分批解析，不要一次性读入。** 按消息类型缓冲，并分批写入 Parquet，才能避免因交易日数据超出内存容量而无法处理。
# 5. **解析器的选择取决于需要处理多少个交易日。** Python 解析器易读，每天约需 20 分钟；Rust 解析器输出相同模式，
#    耗时只是其中一小部分。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 解析范围仅覆盖一个交易场所。NASDAQ ITCH 记录的是路由到 NASDAQ 的活动，而非综合行情，因此这里统计的是某一场所
#   在某标的交易中的份额，不是该标的的全部交易。
# - `FMT_DICT` 之外的消息类型只计数并跳过，不会解码。
# - 上方引用的 Rust 耗时来自其他机器上的测量；本 Notebook 只计时自身的 Python 解析过程。
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **订单簿重建**：`02_itch_lob_reconstruction`。
# - **交易活动概览**：`05_itch_trading_activity`，包含 E/C 成交消息补全。
#
# ---
#
# <a id="reference"></a>
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)

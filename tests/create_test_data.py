#!/usr/bin/env python3
"""Subsample production data into the CI fixture set in ml4t/third-edition-test-data.

This is step 1 of the two-step regeneration path; step 2 is
``tests/generate_intermediates.py``, which runs the case-study pipelines against
whatever this script produces. ``tests/generate_test_data.sh`` chains both.

Each dataset is declared once, in DATASETS, as a spec that names its source under
``--source``, its destination under ``--output``, and how it is reduced. The
subsample budgets are the ones recorded in ``data/manifest.json`` in the test-data
repo, which is rewritten from DATASETS on every run so the manifest cannot drift
from what was actually generated.

``tests/test_fixture_manifest_matches_builders.py`` checks each entry of the
manifest against a declaration and against the data on disk. What it cannot check
is a file no declaration mentions. A fixture in that state has no builder, no
recorded budget and nothing comparing it to the datasets it has to join against -
which is how the FNSPID news fixture came to sit entirely past the end of its own
price panel, and how an options panel built from a different universe than its
loader documents survived a year of green CI. ``UNPRODUCED`` in
``tests/test_every_fixture_file_has_a_producer.py`` is what is left of that backlog,
and it only shrinks.

It is also not a from-empty rebuild of the fixture repo: it operates on a checkout
of ml4t/third-edition-test-data and replaces the datasets it is asked for.

``--reconcile-manifest`` rewrites the manifest from those declarations and the
files that are there, building nothing. Use it when a declaration moves without
a regeneration; use a real regeneration when the data has to move.

Usage:
    # Every dataset declared below, over an existing test-data checkout
    uv run python tests/create_test_data.py \
        --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data

    # One dataset, which is the common case when a schema gate goes red
    uv run python tests/create_test_data.py \
        --source ~/Dropbox/ml4t/data --output ~/ml4t/test-data/data \
        --dataset firm_characteristics

    # Show what would be written, touching nothing
    uv run python tests/create_test_data.py --source ... --output ... --dry-run

Never set PLOTLY_RENDERER=json here or in any wrapper: notebooks executed with the
JSON renderer emit no image/png, and the resulting figures do not render on GitHub.
This script writes no notebooks, but the shell wrapper used to, which is how that
debt was created.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class Dataset:
    """一个 fixture 生成单元。

    属性：
        name: ``--dataset`` 的选择器。
        description: 精简后保留的内容，并同步记录到 manifest。
        build: 以 ``build(source, output)`` 调用的可调用对象；返回其写入的文件列表。传入的是根目录，
            而不是每个文件的路径，因为有些数据集会写入多个输出。
        owns: 此数据集独自负责的输出根目录下的路径，可以是文件或目录。``--clean`` 只会删除这些路径，
            不会删除其他内容；因此，如果某个数据集与其不负责生成的产物共用目录，就必须逐个列出文件，
            不能只写目录。
        budget: 描述精简方式的 manifest ``subsets`` 条目（例如 ``{"max_entities": 200}``），
            并按原样记录到 manifest。
        entities: 构建出的 fixture 必须包含的 ``{path: (column, count)}``，取自 builder 自身的常量。
            检查时会与磁盘上的数据对照，因为只有数据能反映出偏差：manifest 和
            ``nasdaq100_minute_bars`` builder 对六个 symbol 的数量达成一致，但 fixture 实际包含十二个，
            因此只比较两者并不能验证数据。
    """

    name: str
    description: str
    build: Callable[[Path, Path], list[Path]]
    owns: tuple[Path, ...]
    budget: dict[str, object] = field(default_factory=dict)
    entities: dict[str, tuple[str, int]] = field(default_factory=dict)


# --- 公司特征 -----------------------------------------------------
#
# 发布的 Chen-Pelger-Zhu 存档为每个 split 提供一个稠密的 (date, firm, variable) 张量。firm 轴在
# split 内按位置排列且保持稳定，这是匿名 firm 身份仍然存在的唯一位置——同一存档中的 RetChar.csv 不包含该信息。
# 因此，fixture 由张量经 data/equities/firm_characteristics/download.py 中的规范转换器生成，
# 而不是使用 CSV 或完整大小的 parquet（它们早于 symbol 模式：只有 `date`，没有 `symbol`，loader 会拒绝读取）。

FIRM_CHAR_SPLITS = (
    # (split, tensor filename, symbol namespace offset)——offset 与 convert_to_parquet 一致：存档没有发布
    # 跨 split 的 firm 映射，因此各命名空间保持分离，避免暗示可以按身份进行连接。
    ("train", "Char_train.npz", 0),
    ("valid", "Char_valid.npz", 1_000_000),
    ("test", "Char_test.npz", 2_000_000),
)
FIRM_CHAR_MAX_ENTITIES = 200


def _firm_char_tensor_dir(source: Path) -> Path:
    """在生产数据根目录下定位特征张量。

    实际存在两种目录布局：一种由 download.py 的解压器生成（会去掉多余的 ``datasets/`` 外层目录），
    另一种由手动 ``unzip`` 留下（不会去掉）。这里会读取两种布局，因为存档自带的说明指引读者手动解压。
    """
    base = source / "equities" / "firm_characteristics" / "dl_asset_pricing"
    for candidate in (base / "char", base / "datasets" / "char"):
        if all((candidate / filename).exists() for _, filename, _ in FIRM_CHAR_SPLITS):
            return candidate
    raise FileNotFoundError(
        f"Characteristic tensors not found under {base} (looked in char/ and "
        "datasets/char/). Fetch them with "
        "data/equities/firm_characteristics/download.py."
    )


def build_firm_characteristics(source: Path, output: Path) -> list[Path]:
    """按 firm 抽样，并写出四个规范的公司特征 parquet。

    每个 split 保留出现次数最多的 ``FIRM_CHAR_MAX_ENTITIES`` 个 firm，使每个保留的 firm 都包含完整时间序列。
    如果改为按日期抽样，就会破坏面板：同一个 firm 会在相邻月份间反复出现和消失，导致下游每个 fold、滞后项和
    截面排名都在不同且不稳定的截面上计算。
    """
    from data.equities.firm_characteristics.download import _characteristic_frame

    tensor_dir = _firm_char_tensor_dir(source)
    out_dir = output / "equities" / "firm_characteristics"
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    split_frames: list[pl.DataFrame] = []
    for split, filename, offset in FIRM_CHAR_SPLITS:
        frame = _characteristic_frame(tensor_dir / filename, split, offset)
        keep = (
            frame.group_by("symbol")
            .len()
            # 并列时按 symbol 决胜，确保 fixture 的结果逐字节可复现。
            .sort(["len", "symbol"], descending=[True, False])
            .head(FIRM_CHAR_MAX_ENTITIES)
            .get_column("symbol")
        )
        subsampled = frame.filter(pl.col("symbol").is_in(keep.implode()))
        path = out_dir / f"firm_characteristics_{split}.parquet"
        subsampled.write_parquet(path)
        split_frames.append(subsampled)
        written.append(path)
        print(
            f"    {split}: {len(subsampled):,} rows, "
            f"{subsampled['symbol'].n_unique()} firms, "
            f"{subsampled['timestamp'].n_unique()} dates "
            f"({path.stat().st_size / 1e6:.1f} MB)"
        )

    # load_firm_characteristics(split="all") 会直接读取此文件，而不是拼接各 split，因此必须生成该文件。
    all_path = out_dir / "firm_characteristics_all.parquet"
    pl.concat(split_frames).write_parquet(all_path)
    written.append(all_path)
    print(
        f"    all: {sum(len(f) for f in split_frames):,} rows ({all_path.stat().st_size / 1e6:.1f} MB)"
    )
    return written


# --- 机构持仓（13F） ---------------------------------------------

_13F_DIR = Path("equities") / "positioning" / "13f"

# 每个产物都必须包含 data/equities/positioning/13f_download.py 生成的规范列，以满足对应消费者的要求。
# 只验证一个产物并不够：三者由同一流程共同生成，任何一个副本过期都意味着模式不一致，而不只是 fixture 较小。
# 具体来说，22_rag/07 缺少 holdings.put_call 或 holdings.report_date 时会拒绝运行（report_date 是 SEC 的报告期，
# 与 filing_date 不同；put_call 标记出笔记本会与股票持仓分开处理的期权持仓），而
# 10_text_feature_engineering/02 会读取 stock_features.issuer_name；旧一代 producer 将其命名为 `issuer`。
#
# 按文件逐项列出，而不是合并成一个集合，以便错误信息指出具体哪个产物已过期。fixture 中故意不包含共同持有矩阵：
# 笔记本会根据持仓计算该矩阵，而生产环境中的 .npy 文件有 255MB。
_13F_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "institutional_holdings.parquet": (
        "cik",
        "accession_no",
        "cusip",
        "issuer",
        "shares",
        "value_thousands",
        "put_call",
        "report_date",
        "filing_date",
        "company_name",
    ),
    "institution_stock_edges.parquet": (
        "institution_id",
        "stock_id",
        "institution_name",
        "stock_name",
        "weight_value",
        "weight_shares",
        "report_date",
        "timestamp",
    ),
    # 列出 build_features_and_matrix 生成的每一列，而不只是消费者点名的列：22_rag/07 会重建此数据框，
    # 并使用 assert_frame_equal 比较完整模式；若此处只做部分检查，缺少衍生列的数据源可能通过，
    # 最终却在笔记本的对等性断言中失败。
    "stock_features.parquet": (
        "cusip",
        "issuer_name",
        "n_inst_holders",
        "total_inst_value_usd",
        "avg_position_size_usd",
        "position_size_std_usd",
        "timestamp",
        "ownership_hhi",
        "inst_coverage_pct",
        "position_cv",
        "inst_value_change_usd",
        "inst_pct_change",
    ),
}
_13F_FILES = tuple(_13F_REQUIRED_COLUMNS)


def _load_13f_producer():
    """按路径导入 data/equities/positioning/13f_download.py。

    该文件名以数字开头，无法通过 import 语句导入。
    """
    path = REPO_ROOT / "data" / "equities" / "positioning" / "13f_download.py"
    spec = importlib.util.spec_from_file_location("ml4t_13f_download", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"13F producer not found at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_derived_13f_matches_holdings(source_dir: Path) -> None:
    """根据持仓重建关系边和股票特征，并要求结果完全一致。

    只检查列名，无法发现产物的数据类型、列顺序或值来自旧一代 producer。22_rag/07 会重建两个数据框，
    再用 ``assert_frame_equal`` 检查上述所有内容，因此这里也应执行相同的比较——在过期副本进入 fixture 集之前，
    而不是等到章节任务因此报错后再处理。

    重建以 producer 配置的机构集合为键，而不是以持仓中碰巧出现的 CIK 为键。如果以持仓为准，缺少十家机构之一的文件
    在内部仍是一致的，会通过检查；但这正是此 builder 要防止的隐性覆盖缺口：笔记本会按 CIK 请求全部十家机构。
    传入配置集合也能复现 producer 自身的回退规则，因此尚未完整的季度不会进入所有权变化比较的任何一侧。
    """
    producer = _load_13f_producer()
    required_ciks = [cik for _, cik in producer.INSTITUTIONS]
    holdings = pl.read_parquet(source_dir / "institutional_holdings.parquet")
    if absent := sorted(set(required_ciks) - set(holdings["cik"].unique().to_list())):
        raise ValueError(
            f"Source 13F holdings at {source_dir} cover none of the filings of {absent}, "
            "which data/equities/positioning/13f_download.py requests by CIK. The fixture "
            "would be internally consistent and still miss an institution the notebook asks "
            "for; regenerate all three artifacts."
        )
    features, edges, *_ = producer.build_features_and_matrix(holdings, expected_ciks=required_ciks)
    for filename, rebuilt, keys in (
        ("institution_stock_edges.parquet", edges, ["institution_id", "stock_id"]),
        ("stock_features.parquet", features, ["cusip"]),
    ):
        stored = pl.read_parquet(source_dir / filename)
        try:
            assert_frame_equal(rebuilt.sort(keys), stored.sort(keys), check_row_order=True)
        except AssertionError as exc:
            raise ValueError(
                f"Source 13F artifact at {source_dir / filename} is not what the current "
                f"producer builds from institutional_holdings.parquet: {exc}. Regenerate "
                "all three artifacts with data/equities/positioning/13f_download.py."
            ) from exc


def build_institutional_holdings_13f(source: Path, output: Path) -> list[Path]:
    """将生产环境中的 13F 产物原样复制到 fixture 集。

    不进行精简。这些文件合计约 3 MB，而笔记本会按硬编码的 CIK 列表筛选；如果按机构抽样，可能会丢掉笔记本所需的 CIK，
    使原本用于校验模式的 fixture 变成隐性覆盖缺口。
    """
    source_dir = source / _13F_DIR
    for filename in _13F_FILES:
        src = source_dir / filename
        if not src.exists():
            raise FileNotFoundError(
                f"13F artifact not found at {src}. Fetch it with "
                "data/equities/positioning/13f_download.py."
            )

        names = set(pl.scan_parquet(src).collect_schema().names())
        if missing := sorted(set(_13F_REQUIRED_COLUMNS[filename]) - names):
            raise ValueError(
                f"Source 13F artifact at {src} is missing {missing}. It predates the "
                "canonical downloader; regenerate all three artifacts with "
                "data/equities/positioning/13f_download.py before building the fixture."
            )

    _require_derived_13f_matches_holdings(source_dir)

    written: list[Path] = []
    for filename in _13F_FILES:
        dst = output / _13F_DIR / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / filename, dst)
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
        print(f"    {filename}: {rows:,} rows ({dst.stat().st_size / 1e6:.1f} MB), copied verbatim")
        written.append(dst)
    return written


# --- Nasdaq 100 分钟线 ----------------------------------------------------
#
# 此 fixture 按 symbol 和 session 精简，绝不按时间间隔抽样。旧版保留了每个 session 和每个 symbol，
# 但每隔五分钟才取一条，因此 CI 使用的一分钟数据变成了五分钟间隔：所有声明的 horizon 都变成名义长度的五倍，
# `fwd_ret_5m` 只对应一根 bar，微观结构章节还分析了交易所从未发布过的 bar。horizon 表示时间长度，笔记本会根据网格
# 将其换算为 bar 数；fixture 改变网格就会改变所有消费者计算出的结果。
#
# 因此，数据按原生的一分钟分辨率保留完整 session，包括扩展交易时段；03_market_microstructure 会按 session 对数据进行分析。
# 数据按连续区间保留，而不是每六个 session 取一个，因为此案例研究中并非所有窗口都受 session 边界约束：
# 04_model_based_features 使用 120-bar 滚动窗口拟合 HAR，并在跨越隔夜间隔的 30-bar 窗口上计算签名；
# 该章节也在自己的说明中记录了由此产生的污染。若每六个 session 取一个，就会悄悄把每个隔夜间隔变为六个 session。
# 连续区间内部的间隔与生产数据一致。
#
# 这些区间均匀分布在两年内，而不是集中成一个区块，因为案例研究会在整个时间范围上划分两个交叉验证 fold 和一个 holdout；
# 若产物未覆盖任何一个 fold，validate_temporal_fold_coverage 就会失败。
#
# 最后一个日历季度不受 stride 限制，会完整保留。第 18 章有四本笔记本按名称配置 2021-10-01..2021-12-31，
# 并在其中使用 20-session 滚动窗口估计；如果按 stride 抽取该季度数据，它们就没有可用数据。各笔记本对该季度的要求及其位置如下：
#
#   02_spread_estimation           CS_WINDOW = ROLL_WINDOW = 20：每个 symbol 有 20 条日线数据，
#                                  且两个窗口中都至少保留 2 个 symbol。
#   03_market_impact_calibration   至少 4 个 symbol 的标准化 Huber 系数为正（`len(lambda_cross) < 4` 会报错）。
#                                  在 fixture 的六个 symbol 上测量：完整季度有 5 个，季度内任何更短窗口都恰好有 4 个，
#                                  因为 MSFT 的系数在整个季度为 +0.001，在任意较短区间内则为负。
#   07_ml4t_volume_participation   AAPL 在 `execution_sessions[0]` 之前需要 20 个已完成 session，
#                                  由 CALIBRATION_SESSIONS 指定。
#   11_cost_cliff                  SPREAD_START_DATE..SPREAD_END_DATE，仅覆盖 2021 年 12 月。
#
# 起决定作用的最低要求来自 03，且只有这一项无法通过只保留季度部分数据来满足。因此，64 个 session 是满足全部四项要求的最小样本。
# 截止日期之前的 session 按原样保留，所以微观结构案例研究读取的内容不会改变。

NASDAQ100_MINUTE_DIR = Path("equities") / "market" / "nasdaq100" / "minute_bars"
# 保留十二个，而不是六个。六个标的无法支持多空截面 sweep：signals.py 将每侧数量限制为 n_assets // 2，
# 因此 nasdaq100_microstructure 的 top_k_grid 中最小的 k——5——也需要十个不同标的；若只有六个，fixture 每侧最多只能交易三个，
# 但 CI 会登记一个实际未运行过的 top_k=5 身份。新增的六个标的是尚未入选的 Nasdaq 100 成交量最高成员，
# 因此扩大的截面能够体现分散度，而不是再加入六个相同市场状态的标的。
NASDAQ100_MINUTE_SYMBOLS = (
    "AAPL", "AMD", "AMZN", "CMCSA", "CSCO", "FB",
    "GOOGL", "INTC", "MSFT", "QCOM", "SIRI", "TSLA",
)  # fmt: skip
# GitHub 会拒绝超过 100 MB 的 blob，而扩展后的 year=2021 整年数据有 142 MB。因此，每年会按此数量的连续 session 区块写入。
# load_nasdaq100_bars 会在 hive 根目录下用 '**/*.parquet' 执行 glob，因此读取时会重新合并为一个面板。
NASDAQ100_MINUTE_PARTS_PER_YEAR = 2
NASDAQ100_MINUTE_MAX_BLOB_BYTES = 100_000_000
# 每跳过六个连续区间就保留六个连续 session：即每六周保留一周，使 fixture 中五分之一的 session 都有真实的前序 session。
NASDAQ100_MINUTE_RUN_SESSIONS = 6
NASDAQ100_MINUTE_RUN_STRIDE = 6
# 从此日期起的 session 全部保留，不按 stride 抽样。第 18 章会按名称引用这个季度，见上方说明。
NASDAQ100_MINUTE_DENSE_FROM = date(2021, 10, 1)


def _session_runs(sessions: pl.Series, run: int, stride: int, dense_from: date) -> pl.Series:
    """每隔 ``stride`` 组、每组 ``run`` 个 session 选取一个连续区间；之后从 ``dense_from`` 起保留每个 session。"""
    strided = sessions.filter(sessions < dense_from)
    keep: list = []
    for start in range(0, len(strided) - run + 1, run * stride):
        keep.extend(strided[start : start + run].to_list())
    keep.extend(sessions.filter(sessions >= dense_from).to_list())
    return pl.Series("date", keep, dtype=sessions.dtype)


def _contiguous_session_blocks(sessions: pl.Series, parts: int) -> list[pl.Series]:
    """将排序后的 session 划分为 ``parts`` 个连续且大小近似相等的区块。

    在日期轴上保持连续，使每个区块都是一个日期范围而不是零散切片：读者打开任一文件时都能看到面板的连续片段，
    并且仅凭 session 列表即可复现这种划分。
    """
    total = len(sessions)
    size = -(-total // parts)  # 向上取整，因此最后一个区块较短
    return [sessions[start : start + size] for start in range(0, total, size)]


def build_nasdaq100_minute_bars(source: Path, output: Path) -> list[Path]:
    """每六个星期保留一个星期的 session，并完整保留最后一个季度，时间间隔为一分钟。"""
    source_dir = source / NASDAQ100_MINUTE_DIR
    if not source_dir.exists() or not list(source_dir.glob("year=*")):
        raise FileNotFoundError(
            f"NASDAQ-100 minute bars not found at {source_dir}. Build them with "
            "data/equities/market/algoseek_convert.py."
        )

    # 不使用 hive_partitioning：生产目录布局为 year=/month=；若将其读作列，会多出 fixture 消费者未预期的两列。
    lf = pl.scan_parquet(source_dir / "**/*.parquet", hive_partitioning=False).filter(
        pl.col("symbol").is_in(NASDAQ100_MINUTE_SYMBOLS)
    )
    sessions = lf.select("date").unique().collect()["date"].sort()
    keep = _session_runs(
        sessions,
        NASDAQ100_MINUTE_RUN_SESSIONS,
        NASDAQ100_MINUTE_RUN_STRIDE,
        NASDAQ100_MINUTE_DENSE_FROM,
    )
    frame = lf.filter(pl.col("date").is_in(keep.implode())).collect().sort("symbol", "timestamp")

    # 只有保留下来的时间网格与生产网格一致时，这种精简才成立。
    # 按笔记本自身的方式测量：检查每个 symbol-session 内的连续时间间隔，必须恰好为一分钟。
    gap = pl.col("timestamp") - pl.col("timestamp").shift(1).over("symbol", "date")
    spacing = frame.select(gap.drop_nulls().unique().alias("gap"))["gap"].to_list()
    if spacing != [timedelta(minutes=1)]:
        raise ValueError(f"fixture grid is not one-minute within a session: {sorted(spacing)}")

    # 先写入暂存目录；只有所有分块都写完且未超出 blob 大小时，才会移动到正式位置。必须清空 hive 根目录——loader 会在其中 glob
    # '**/*.parquet'，上次生成时遗留的分块会被悄悄合并进面板，而不是替换旧数据。若在构建前先清空目录，
    # 一旦某个分块太大而无法推送，fixture 就可能完全没有 bar，或只剩半年的数据。
    root = output / NASDAQ100_MINUTE_DIR
    staging = root.parent / f"{root.name}.staging"
    if staging.is_dir():
        shutil.rmtree(staging)

    staged: list[Path] = []
    for year, year_frame in frame.group_by(pl.col("date").dt.year(), maintain_order=True):
        sessions_in_year = year_frame["date"].unique().sort()
        blocks = _contiguous_session_blocks(sessions_in_year, NASDAQ100_MINUTE_PARTS_PER_YEAR)
        for index, block in enumerate(blocks):
            part = year_frame.filter(pl.col("date").is_in(block.implode()))
            dst = staging / f"year={year[0]}" / f"data-{index:02d}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            part.write_parquet(dst)
            size = dst.stat().st_size
            if size > NASDAQ100_MINUTE_MAX_BLOB_BYTES:
                shutil.rmtree(staging)
                raise ValueError(
                    f"year={year[0]} part {index} is {size / 1e6:.1f} MB, above GitHub's "
                    f"100 MB blob limit. Raise NASDAQ100_MINUTE_PARTS_PER_YEAR above "
                    f"{NASDAQ100_MINUTE_PARTS_PER_YEAR}."
                )
            print(
                f"    year={year[0]} part {index}: {len(part):,} rows ({size / 1e6:.1f} MB), "
                f"{part['date'].n_unique()} sessions, {part['symbol'].n_unique()} symbols"
            )
            staged.append(dst)

    if root.is_dir():
        shutil.rmtree(root)
    staging.rename(root)
    return [root / path.relative_to(staging) for path in staged]


# --- S&P 500 股票 bar 与基于其构建的期权链 -------------------
#
# 这四种产物只有配套使用才有意义：股票 bar 提供 sp500_equity_option_analytics 每个窗口所依据的证券身份；
# 日频 straddle 面板列出 sp500_options 交易的合约；原始期权链则提供这些合约的权利金。分别生成这些产物，
# 曾导致 fixture 中 straddle 面板包含 22 个标的，但原始期权链只能为其中 8 个定价，另外 14 个的
# `ret_to_expiry` 为 null，且没有任何日期包含 stage-04 IC 筛选所需的十个标的。
#
# 标的集合由 fixture 原有的 23 个标的加上 7 个覆盖完整的大盘股组成。样本大小由两个下限决定，
# 且两者都按单日截面而不是总数测量：
#
#   sp500_options/04_model_based_features   MIN_SYMBOLS_PER_DATE = 10：某日必须有 10 个标的报价，
#                                           才会计入 IC。
#   sp500_equity_option_analytics/01        cross_sectional_persistence 的
#                                           min_entities = 20：一对决策日期之间需共有 20 个证券。
#
# 30 个标的使样本中每个日期的曲面都保留 26 至 28 个标的，因此两个下限都有余量，而不只是勉强多出一两个。
# 新增的 7 个标的覆盖完整，原有 23 个也全部保留，因此任何引用股票代码的内容都不需要改动。

SP500_DIR = Path("equities") / "market" / "sp500"
SP500_SYMBOLS = (
    "AAL", "AAPL", "AMD", "AMZN", "BA", "BAC", "C", "CHK", "CMCSA", "CSCO",
    "DIS", "F", "FB", "FCX", "FTR", "GE", "GOOG", "GOOGL", "INTC", "JPM",
    "MSFT", "MU", "NFLX", "NVDA", "PFE", "T", "TSLA", "UNH", "WFC", "XOM",
)  # fmt: skip
# 01_feasibility_analysis 使用此下限；在此断言，避免未来精简时悄悄使 fixture 低于该下限。
SP500_MIN_SURFACE_SYMBOLS_PER_DATE = 20

SP500_BARS = SP500_DIR / "daily_bars.parquet"
SP500_SURFACE = SP500_DIR / "options_surface_daily.parquet"
SP500_STRADDLES = SP500_DIR / "options_straddles_daily.parquet"
SP500_RAW_CHAIN = SP500_DIR / "options_straddles_raw"

# `_label_artifacts.py` 用此键查找持有的合约，原始期权链也按此键精简：只有日频面板选中的合约所对应的行才会保留。
_CONTRACT_KEYS = ["symbol", "strike", "expiration"]


def build_sp500_options(source: Path, output: Path) -> list[Path]:
    """写出 S&P 500 股票 bar、IV 曲面、straddle 面板和原始期权链。

    每种产物都从生产数据中过滤出 ``SP500_SYMBOLS`` 对应的数据，原始期权链还会进一步精简为 straddle 面板选中的合约。
    这样可以控制期权链的大小：生产数据包含从首次上市起 ATM 区间内的所有行权价，但实际读取的只有 straddle
    真正建仓的合约——``_label_artifacts`` 用它们读取入场和退出权利金，``_straddle_moves`` 用它们计算权利金路径，
    持有至到期的回测则用它们追踪合约生命周期。其余数据只会增加存储负担。
    """
    out_dir = output / SP500_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = list(SP500_SYMBOLS)
    written: list[Path] = []

    def _subset(rel: Path) -> pl.DataFrame:
        path = source / rel
        if not path.exists():
            raise FileNotFoundError(
                f"{rel} not found under {source}. Build it with "
                "data/equities/market/sp500/materialize_options.py."
            )
        return pl.scan_parquet(path).filter(pl.col("symbol").is_in(keep)).collect()

    bars = _subset(SP500_BARS)
    # sec_id 用于标识价格序列，股票期权分析案例研究中的每个后向窗口都由它界定。如果 fixture 给两个股票代码分配同一个
    # sec_id，就会把两家公司合并到本应只包含一家公司的窗口中；旧版曾将 AMZN、GOOG 和 GOOGL 的 sec_id 都设为 0。
    # 检查规则是“一个 sec_id 对应一个 symbol”，而不是“不能有两行共享 (sec_id, timestamp)”：两个历史记录不重叠的股票代码
    # 可以共享一个 ID，且不会在任一键上发生冲突，但仍会在窗口中混合两家公司。反过来则允许，而且这里确实存在——DIS 有两个
    # sec_id，因为它经历了证券身份变更，这正是该 ID 要表达的情况。
    collisions = (
        bars.group_by("sec_id")
        .agg(pl.col("symbol").unique().alias("symbols"))
        .filter(pl.col("symbols").list.len() > 1)
    )
    if collisions.height:
        raise ValueError(f"sec_id does not identify a price series: {collisions.to_dicts()}")
    bars.write_parquet(output / SP500_BARS)
    written.append(output / SP500_BARS)
    print(
        f"    daily_bars: {bars.height:,} rows, {bars['symbol'].n_unique()} symbols, "
        f"{bars['sec_id'].n_unique()} securities"
    )

    surface = _subset(SP500_SURFACE)
    per_date = (
        surface.drop_nulls("iv_30_atm").group_by("date").agg(pl.col("symbol").n_unique().alias("n"))
    )
    if (thin := per_date.filter(pl.col("n") < SP500_MIN_SURFACE_SYMBOLS_PER_DATE)).height:
        raise ValueError(
            f"{thin.height} dates carry fewer than {SP500_MIN_SURFACE_SYMBOLS_PER_DATE} "
            f"quoted surfaces, the floor 01_feasibility_analysis measures at "
            f"(thinnest {thin['n'].min()})"
        )
    surface.write_parquet(output / SP500_SURFACE)
    written.append(output / SP500_SURFACE)
    print(
        f"    options_surface_daily: {surface.height:,} rows, "
        f"{per_date['n'].min()} to {per_date['n'].max()} symbols per date"
    )

    straddles = _subset(SP500_STRADDLES)
    # straddle 的两条腿必须属于同一组合，否则就不是 straddle。当前 fixture 之前的构建版本早于配对修复，
    # 其中 11% 的行所报价的 put 与 call 行权价或到期日不同。
    unpaired = straddles.filter(
        (pl.col("strike") != pl.col("put_strike"))
        | (pl.col("expiration") != pl.col("put_expiration"))
    )
    if unpaired.height:
        raise ValueError(
            f"{unpaired.height} of {straddles.height} straddle rows pair legs at a "
            "different strike or expiration"
        )
    straddles.write_parquet(output / SP500_STRADDLES)
    written.append(output / SP500_STRADDLES)
    print(
        f"    options_straddles_daily: {straddles.height:,} rows, "
        f"{straddles['symbol'].n_unique()} underlyings"
    )

    contracts = straddles.select(_CONTRACT_KEYS).unique()
    chain = (
        pl.scan_parquet(source / SP500_RAW_CHAIN / "year=*.parquet", hive_partitioning=False)
        .join(contracts.lazy(), on=_CONTRACT_KEYS, how="semi")
        .collect()
        .sort("date", "symbol", "expiration", "call_put", "strike")
    )
    # 按合约和每条腿分别检查，而不是只按标的检查。`_label_artifacts` 会按精确的 (symbol, strike, expiration) 键连接，
    # 并读取 call 和 put；因此，即使某标的保留了一份合约、却丢失了另一份，丢失合约对应的每一行仍会得到 null 权利金，
    # 而标的级检查仍会通过。此前 22 对 8 的划分只是这种问题最粗略的表现。
    uncovered = contracts.join(chain.select(_CONTRACT_KEYS).unique(), on=_CONTRACT_KEYS, how="anti")
    if uncovered.height:
        raise ValueError(
            f"{uncovered.height} of {contracts.height} contracts the straddle panel "
            f"selects have no row in the raw chain, e.g. {uncovered.head(3).to_dicts()}"
        )
    one_legged = (
        chain.group_by(_CONTRACT_KEYS)
        .agg(pl.col("call_put").n_unique().alias("legs"))
        .filter(pl.col("legs") < 2)
    )
    if one_legged.height:
        raise ValueError(
            f"{one_legged.height} selected contracts carry only one leg in the raw "
            f"chain, e.g. {one_legged.head(3).to_dicts()}"
        )

    raw_dir = output / SP500_RAW_CHAIN
    raw_dir.mkdir(parents=True, exist_ok=True)
    for (year,), part in chain.group_by(pl.col("date").dt.year(), maintain_order=True):
        dst = raw_dir / f"year={year}.parquet"
        part.write_parquet(dst)
        written.append(dst)
        print(
            f"    options_straddles_raw year={year}: {len(part):,} rows "
            f"({dst.stat().st_size / 1e6:.1f} MB)"
        )
    return written


# --- ETF ---------------------------------------------------------------------
#
# 生产面板包含 100 个股票代码；fixture 包含以下 56 个。选取规则没有保留下来，因此这份列表就是规范。
# builder 需要复现的是日期列：生产数据将 `timestamp` 存为午夜时刻的 Datetime，而 fixture 存为 Date。
# 两者的差别仅在类型转换——从生产数据中过滤这 56 个代码后，恰好得到 fixture 的 274,037 行，且每个值都一致。

ETF_DIR = Path("etfs") / "market"
ETF_UNIVERSE = ETF_DIR / "etf_universe.parquet"
ETF_UNIVERSE_UNADJUSTED = ETF_DIR / "etf_universe_unadjusted.parquet"
ETF_METADATA = ETF_DIR / "etf_universe_metadata.json"
ETF_SYMBOLS = (
    "AGG",
    "BND",
    "DBC",
    "DIA",
    "DVY",
    "EEM",
    "EFA",
    "EMB",
    "EWA",
    "EWC",
    "EWG",
    "EWH",
    "EWI",
    "EWJ",
    "EWL",
    "EWN",
    "EWP",
    "EWQ",
    "EWT",
    "EWU",
    "EWW",
    "EWZ",
    "FXI",
    "GLD",
    "HYG",
    "IAU",
    "IEF",
    "IEFA",
    "IEMG",
    "IWM",
    "KRE",
    "LQD",
    "MDY",
    "QQQ",
    "SHY",
    "SLV",
    "SMH",
    "SPY",
    "TIP",
    "TLT",
    "USO",
    "VEA",
    "VNQ",
    "VTV",
    "VUG",
    "VWO",
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLRE",
    "XLU",
    "XLV",
    "XLY",
)


def build_etfs(source: Path, output: Path) -> list[Path]:
    """写出 ``ETF_SYMBOLS`` 对应的调整后和未调整 ETF 面板。

    `timestamp` 类型转换会影响比较结果：`utils.data_quality` 和第 2 章笔记本会将该列与 `date` 类型的交易日历比较；
    午夜的 Datetime 与其打印结果相同的 Date 比较时仍不相等。

    元数据 sidecar 会重新生成，而不是复制。仓库中没有文件读取它——只有 `data/etfs/market/download.py` 提及并写入它——
    但 fixture 附带的 sidecar 用生产环境已不再使用的类别模式描述了 50 个股票代码，与 fixture 实际包含 56 个代码不符。
    """
    keep = list(ETF_SYMBOLS)
    written: list[Path] = []
    (output / ETF_DIR).mkdir(parents=True, exist_ok=True)

    for rel in (ETF_UNIVERSE, ETF_UNIVERSE_UNADJUSTED):
        panel = (
            pl.scan_parquet(source / rel)
            .filter(pl.col("symbol").is_in(keep))
            .with_columns(pl.col("timestamp").cast(pl.Date))
            .collect()
        )
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        print(f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} symbols")

    # 从 fixture 中重新生成，而不是编辑生产环境的副本。生产数据附带的文件包含 `name`（统计的是另一个股票池）和
    # `dictionary_file`（指向 fixture 外部的绝对路径）；只缩小 `categories` 范围并不能移除这两项。
    source_categories = json.loads((source / ETF_METADATA).read_text()).get("categories", {})
    categories = {
        category: [ticker for ticker in tickers if ticker in set(keep)]
        for category, tickers in source_categories.items()
    }
    uncategorized = sorted(set(keep) - {t for tickers in categories.values() for t in tickers})
    (output / ETF_METADATA).write_text(
        json.dumps(
            {
                "name": f"ML4T {len(keep)}-ETF CI fixture",
                "version": "1.0",
                "description": (
                    "The ETF universe the test-data repository ships, written by "
                    "tests/create_test_data.py from the production panel."
                ),
                "total_tickers": len(keep),
                "range": {
                    "start": str(panel["timestamp"].min()),
                    "end": str(panel["timestamp"].max()),
                    "frequency": "daily",
                },
                "categories": {c: tickers for c, tickers in categories.items() if tickers},
                "uncategorized": uncategorized,
            },
            indent=2,
        )
        + "\n"
    )
    written.append(output / ETF_METADATA)
    return written


# --- 加密货币永续合约 --------------------------------------------------------
#
# 生产数据包含 19 个永续合约；fixture 从中保留 10 个，并覆盖小时线、8 小时溢价指数和资金费率。
#
# Ten is the smallest width that realizes what the case study declares, not a round
# number. `config/setup.yaml` sweeps `top_k_grid [3, 5, 10]` long-short and
# `quantile_grid [5]`, and `case_studies/utils/sweep_config.py::get_entry_schemes_for`
# drops a top-k whose two disjoint legs do not fit (`2k > tradeable`) or that holds
# the whole cross-section (`k >= tradeable`), and drops a quantile axis below
# `2 * n_quantiles` names. At five names every scheme fell to one of those and the
# sweep had nothing to run, which presented as
# `13_backtest` refusing and four notebooks failing downstream of it. At ten, k=3 and
# k=5 both seat and the quintile axis clears its floor exactly, so the fixture
# exercises the concentrated end, the diversified end and the quantile axis. Six
# would have satisfied the refusal with k=3 alone and left the fixture testing one
# scheme of the three a reader runs.
#
# 这 10 个是 19 个合约中存续时间最长的；其中倒数第五新的合约从 2020-08-13 开始，因此该面板在 fixture 时间范围内接近矩形，
# 不规则的开头也足够短，不会主导第一个 fold。
#
# The bars stop two days before the other two files and before production. That is
# where the fixture was cut, and the bound is declared rather than removed because
# `intermediates/crypto_perps_funding` was generated against these bars: extending
# them without regenerating it puts rows in the input that no label, feature or
# fold covers, as cme_futures' Saturday-dated rows once did. The premium index and
# the funding rate run to production's own last row, and the tail past the last bar
# joins to nothing.

CRYPTO_DIR = Path("crypto") / "market"
CRYPTO_PERPS = CRYPTO_DIR / "perps_1h.parquet"
CRYPTO_PREMIUM = CRYPTO_DIR / "premium_index_8h.parquet"
CRYPTO_FUNDING = CRYPTO_DIR / "funding_rate.parquet"
CRYPTO_SYMBOLS = (
    "ADAUSDT",
    "ATOMUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "COMPUSDT",
    "DOGEUSDT",
    "ETHUSDT",
    "LINKUSDT",
    "MKRUSDT",
    "XRPUSDT",
)
CRYPTO_PERPS_END = datetime(2025, 12, 29, 23, 0, tzinfo=UTC)


def build_crypto(source: Path, output: Path) -> list[Path]:
    """写出 ``CRYPTO_SYMBOLS`` 对应的永续合约 bar、溢价指数和资金费率。"""
    keep = list(CRYPTO_SYMBOLS)
    written: list[Path] = []
    (output / CRYPTO_DIR).mkdir(parents=True, exist_ok=True)

    for rel, end in (
        (CRYPTO_PERPS, CRYPTO_PERPS_END),
        (CRYPTO_PREMIUM, None),
        (CRYPTO_FUNDING, None),
    ):
        frame = pl.scan_parquet(source / rel).filter(pl.col("symbol").is_in(keep))
        if end is not None:
            frame = frame.filter(pl.col("timestamp") <= end)
        panel = frame.collect()
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        print(
            f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} symbols, "
            f"through {panel['timestamp'].max()}"
        )
    return written


# --- FX -----------------------------------------------------------------------
#
# 不沿任何轴精简：fixture 完整保留了生产数据中 20 个货币对的两种频率面板，行数也与生产数据完全一致。
# 该 fixture 用于固定面板内容，不用于衡量精简效果。仍在此明确列出货币对，而不是默认采用生产数据中的全部内容，
# 因为“生产环境当前包含什么”和“这 20 个货币对”含义不同，只有后一种声明会在生产数据变化时触发失败。
#
# 时间戳的存储方式不同：fixture 使用带 UTC 时区的微秒时间戳，生产环境的日频面板使用 Date，4 小时面板使用不带时区的毫秒 Datetime。
# `case_studies/fx_pairs` 会连接两种频率，因此两种表示都必须保留。

FX_DIR = Path("fx") / "market"
FX_4H = FX_DIR / "4h.parquet"
FX_DAILY = FX_DIR / "daily.parquet"
FX_PAIRS = (
    "AUD_JPY",
    "AUD_NZD",
    "AUD_USD",
    "CAD_JPY",
    "CHF_JPY",
    "EUR_AUD",
    "EUR_CAD",
    "EUR_CHF",
    "EUR_GBP",
    "EUR_JPY",
    "EUR_USD",
    "GBP_AUD",
    "GBP_CHF",
    "GBP_JPY",
    "GBP_USD",
    "NZD_JPY",
    "NZD_USD",
    "USD_CAD",
    "USD_CHF",
    "USD_JPY",
)


def build_fx(source: Path, output: Path) -> list[Path]:
    """为 ``FX_PAIRS`` 写出带 UTC 时区时间戳的 4 小时和日频外汇面板。"""
    keep = list(FX_PAIRS)
    written: list[Path] = []
    (output / FX_DIR).mkdir(parents=True, exist_ok=True)

    for rel in (FX_4H, FX_DAILY):
        panel = (
            pl.scan_parquet(source / rel)
            .filter(pl.col("symbol").is_in(keep))
            .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
            .collect()
        )
        missing = sorted(set(keep) - set(panel["symbol"].unique().to_list()))
        if missing:
            raise ValueError(f"{rel}: production carries no rows for {missing}")
        panel.write_parquet(output / rel)
        written.append(output / rel)
        print(f"    {rel.name}: {panel.height:,} rows, {panel['symbol'].n_unique()} pairs")
    return written


# --- 美国股票 --------------------------------------------------------------
#
# 覆盖面板完整的 1962-2018 年期间，生产数据共包含 3,199 个股票代码，其中 fixture 保留 56 个。
# 选取规则没有保留下来，因此此列表就是规范；它不是流动性排名——LBAI、MNTX、OCFC、PEBO 和 RDNT 与 AAPL、MSFT 并列，
# 因此样本覆盖了不同规模的股票，而非只取最大规模的一端。

US_EQUITIES = Path("equities") / "market" / "us_equities" / "us_equities.parquet"
US_EQUITIES_TICKERS = (
    "AAL",
    "AAPL",
    "AIG",
    "AMAT",
    "AMD",
    "BAC",
    "BRCD",
    "BRCM",
    "C",
    "CAR",
    "CHK",
    "CSCO",
    "DAL",
    "DELL",
    "EBAY",
    "EMC",
    "ETFC",
    "F",
    "FB",
    "FCX",
    "FOXA",
    "GE",
    "GM",
    "GOOGL",
    "GRPN",
    "HPE",
    "INTC",
    "JDSU",
    "JNPR",
    "JPM",
    "KMI",
    "LBAI",
    "LVLT",
    "LVS",
    "MNTX",
    "MS",
    "MSFT",
    "MSI",
    "MU",
    "NVDA",
    "OCFC",
    "ORCL",
    "PEBO",
    "PFE",
    "PYPL",
    "QCOM",
    "RDNT",
    "S",
    "SIRI",
    "T",
    "TWTR",
    "TWX",
    "TYC",
    "WFC",
    "YHOO",
    "ZNGA",
)


def build_us_equities(source: Path, output: Path) -> list[Path]:
    """写出精简为 ``US_EQUITIES_TICKERS`` 的美国股票面板。"""
    keep = list(US_EQUITIES_TICKERS)
    (output / US_EQUITIES.parent).mkdir(parents=True, exist_ok=True)
    panel = pl.scan_parquet(source / US_EQUITIES).filter(pl.col("ticker").is_in(keep)).collect()
    missing = sorted(set(keep) - set(panel["ticker"].unique().to_list()))
    if missing:
        raise ValueError(f"{US_EQUITIES}: production carries no rows for {missing}")
    panel.write_parquet(output / US_EQUITIES)
    print(
        f"    us_equities: {panel.height:,} rows, {panel['ticker'].n_unique()} tickers, "
        f"{panel['date'].min().date()} to {panel['date'].max().date()}"
    )
    return [output / US_EQUITIES]


# --- FNSPID 新闻 --------------------------------------------------------------
#
# 读取此数据集的笔记本只有 `10_text_feature_engineering/
# 07_news_return_signals` 一份；它会将新闻标题与 us_equities 的前向收益连接，
# 因此样本日期必须落在价格面板的时间范围内，否则连接结果为空。上界从 `build_us_equities` 写出的面板中读取，
# 而不是硬编码，因为 WIKI/Quandl 数据的终止日期取决于该数据集。
#
# The fixture this replaced was 209 synthetic headlines over 2020-2023, entirely
# past that wall: 07 joined 109 feature rows against zero overlapping trading
# dates, wrote an empty `news_features.parquet` and exited 0.
#
# 原样保留生产数据的列名。笔记本按名称识别文本、日期和股票代码列，并通过优先级跳过 `Textrank_summary`；
# 因此，若 fixture 整理了列名，就无法验证 CI 要执行的列识别逻辑。生产数据中的 `Author`、`Article` 和四个摘要列为空，
# 这里也保持为空，原因相同。

FNSPID_NEWS = Path("alternative") / "news" / "fnspid" / "fnspid_test.parquet"
FNSPID_SOURCE = Path("alternative") / "news" / "fnspid" / "fnspid_1000k.parquet"

# 下界由截面数据决定，而不是日历日期。07 会计算每日 rank IC，并跳过不足 10 个名称的日期。只限定上界时，这 28 个股票代码在
# 覆盖的 2,581 天中有 228 天达到 10 个名称，共有 30,649 条新闻标题；符合条件的日期集中在覆盖范围扩大的最后两年。
# 将下界设为 2017-01-01 后，保留了其中 93 个日期和 5,599 条标题：占可用截面的 41%，占文本量的 18%。
# 笔记本会在单个 kernel 线程上对每条标题运行两轮 transformer，因此这里实际权衡的是文本量。
FNSPID_START = date(2017, 1, 1)

# US_EQUITIES_TICKERS 中有 28 个股票代码在该时间范围内有生产新闻数据。其余 28 个代码分别有三种原因未覆盖，此处均不构成缺陷。
# 生产文件是 HuggingFace 数据集按股票代码排序后的前 1,000,000 行，截止于字母序中 PG 的中途；排在其后的 12 个代码
# （PYPL、QCOM、RDNT、S、SIRI、T、TWTR、TWX、TYC、WFC、YHOO、ZNGA）因此从未下载。另有 5 个代码排在 PG 之前，但完全没有记录——
# DELL、EMC、GE、HPE、MSFT——因此，仅靠前缀长度并不能解释全部情况；FNSPID 在此处根本没有覆盖这些代码。剩下 11 个代码的新闻日期
# 位于 2017-01-01 至价格面板结束日之外：AAPL、AMD、CAR、F、FB、GM、GOOGL、INTC、JDSU、JPM、LVS。
#
# 明确声明这些代码，而不是从下载结果推导；这样下载结果变化时，构建会指出缺失的股票代码，而不是悄悄缩小 fixture。
FNSPID_TICKERS = (
    "AAL",
    "AIG",
    "AMAT",
    "BAC",
    "BRCD",
    "BRCM",
    "C",
    "CHK",
    "CSCO",
    "DAL",
    "EBAY",
    "ETFC",
    "FCX",
    "FOXA",
    "GRPN",
    "JNPR",
    "KMI",
    "LBAI",
    "LVLT",
    "MNTX",
    "MS",
    "MSI",
    "MU",
    "NVDA",
    "OCFC",
    "ORCL",
    "PEBO",
    "PFE",
)


def build_fnspid(source: Path, output: Path) -> list[Path]:
    """写出日期落在 fixture 价格面板范围内的 FNSPID 新闻标题。"""
    keep = list(FNSPID_TICKERS)
    price_end = (
        pl.scan_parquet(source / US_EQUITIES)
        .filter(pl.col("ticker").is_in(list(US_EQUITIES_TICKERS)))
        .select(pl.col("date").max())
        .collect()
        .item()
    )
    (output / FNSPID_NEWS.parent).mkdir(parents=True, exist_ok=True)
    # FNSPID 将时间戳存储为 "YYYY-MM-DD HH:MM:SS UTC"；实际只读取日期，直接切片即可避免解析一百万行后再丢弃时间部分。
    day = pl.col("Date").str.slice(0, 10).str.to_date()
    news = (
        pl.scan_parquet(source / FNSPID_SOURCE)
        .filter(pl.col("Stock_symbol").is_in(keep))
        .filter(day.is_between(pl.lit(FNSPID_START), pl.lit(price_end)))
        .sort("Date", "Stock_symbol")
        .collect()
    )
    missing = sorted(set(keep) - set(news["Stock_symbol"].unique().to_list()))
    if missing:
        raise ValueError(f"{FNSPID_SOURCE}: production carries no in-window news for {missing}")
    news.write_parquet(output / FNSPID_NEWS)
    days = news["Date"].str.slice(0, 10)
    print(
        f"    fnspid: {news.height:,} headlines, {news['Stock_symbol'].n_unique()} tickers, "
        f"{days.min()} to {days.max()} (price panel ends {price_end.date()})"
    )
    return [output / FNSPID_NEWS]


# --- CME 期货 --------------------------------------------------------------
#
# Two halves reduced differently, and deliberately. The daily panel is production's
# whole 30 products: `case_studies/cme_futures/config/setup.yaml` declares thirty
# and sizes `initial_cash` and `top_k_grid` for them, and `05_evaluation` keeps a
# date only where ten products carry the feature, so a reduced panel scores nothing.
# The hourly bars are read by one notebook, `02_financial_data_universe/
# 04_cme_futures_eda`, and only for ES, so eight products is already generous there
# and 22 more would be 300 MB of weight. The contract symbol table that maps every
# bar's instrument id to its listed contract is 0.6 MB and goes whole, so the hourly
# bars of any product attach to their contracts.
#
# Nothing is transformed, so the builder copies rather than rewrites: every file is
# byte-identical to production's, and a parquet round-trip through polars would
# change their bytes while changing nothing a reader can see.

CME_CONTINUOUS = Path("futures") / "market" / "continuous"
CME_DAILY = CME_CONTINUOUS / "daily" / "continuous_daily.parquet"
CME_HOURLY = CME_CONTINUOUS / "hourly"
CME_SYMBOLS = CME_CONTINUOUS / "contract_symbols.parquet"
CME_HOURLY_PRODUCTS = ("6E", "CL", "ES", "GC", "NQ", "SI", "ZB", "ZN")


def build_cme_futures(source: Path, output: Path) -> list[Path]:
    """Copy the daily panel, the contract symbols and ``CME_HOURLY_PRODUCTS``' hourly bars."""
    written: list[Path] = []

    (output / CME_DAILY).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / CME_DAILY, output / CME_DAILY)
    written.append(output / CME_DAILY)
    shutil.copy2(source / CME_SYMBOLS, output / CME_SYMBOLS)
    written.append(output / CME_SYMBOLS)
    daily = pl.scan_parquet(output / CME_DAILY).select("product").collect()
    print(f"    continuous_daily: {daily.height:,} rows, {daily['product'].n_unique()} products")

    for product in CME_HOURLY_PRODUCTS:
        src_dir = source / CME_HOURLY / f"product={product}"
        if not src_dir.is_dir():
            raise FileNotFoundError(f"production carries no hourly bars for {product}: {src_dir}")
        parts = sorted(src_dir.glob("year=*/data.parquet"))
        if not parts:
            raise FileNotFoundError(f"no year partitions under {src_dir}")
        for part in parts:
            dst = output / CME_HOURLY / f"product={product}" / part.parent.name / part.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(part, dst)
            written.append(dst)
        print(f"    hourly product={product}: {len(parts)} year partitions")
    return written


# --- CFTC 交易者持仓报告（Commitment of Traders） -----------------------------------------------
#
# 整个目录只有 1.2 MB，且不做转换，因此 builder 直接复制：fixture 中每个文件都与生产文件逐字节相同；
# 通过 polars 读写一次 parquet 会改变字节内容，却不会改变读者可见的数据。
#
# 这里复制生产数据实际包含的所有产品，而不是使用预先声明的列表，因为 `data/futures/loader.py::list_cot_products` 会枚举该目录并返回结果：
# 若 fixture 只包含其中一部分，CI 中 loader 返回的产品列表就会与读者获得的列表不同。此处声明的是最低要求——
# `04_fundamental_alternative_data/08_futures_positioning` 按名称读取的产品——因此，如果生产目录缺少任何一个产品，
# 构建会在此失败，而不是发布笔记本无法读取的 fixture。

COT_DIR = Path("futures") / "positioning" / "cot"
COT_REQUIRED_PRODUCTS = ("CL", "ES", "GC")


def build_cot(source: Path, output: Path) -> list[Path]:
    """原样复制生产数据中每个产品对应的 COT parquet。"""
    source_dir = source / COT_DIR
    products = sorted(p.stem for p in source_dir.glob("*.parquet"))
    if missing := sorted(set(COT_REQUIRED_PRODUCTS) - set(products)):
        raise FileNotFoundError(
            f"Production carries no COT reports for {missing} at {source_dir}. "
            "08_futures_positioning loads those products by name. Fetch them with "
            f"data/futures/positioning/cot_download.py --products {','.join(missing)}."
        )

    written: list[Path] = []
    rows = 0
    for product in products:
        destination = output / COT_DIR / f"{product}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / f"{product}.parquet", destination)
        rows += pl.scan_parquet(destination).select(pl.len()).collect().item()
        written.append(destination)
    size = sum(path.stat().st_size for path in written) / 1e6
    print(f"    cot/: {len(written)} products, {rows:,} rows ({size:.1f} MB), copied verbatim")
    return written


# --- SEC 文件、XBRL 基本面和 Form 4 --------------------------------
#
# 这四种 fixture 由 `data/equities/fundamentals/` 和 `data/equities/positioning/form4_download.py` 中的 producer 生成，
# 并由 `data/equities/loader.py` 中的 loader 读取。
#
# 其中三种会原样复制生产数据。生产环境的 SEC 语料本身已经适合 fixture 使用（sp100 参考面板每份申报文件一行并附带文本，
# XBRL 面板覆盖 20 个 CIK），因此精简只会删除读者可见的行，并无实际收益。第四种是 sp500 10-Q 面板：
# 生产数据包含 477 个股票代码，fixture 则精简为其中 13 个。
#
# 此处不声明 `equities/fundamentals/xbrl/filing_dates/`。它是 `xbrl_download.py` 自用的 HTTP 缓存，保存 accession 到
# filing_date 的映射，且只由该脚本读写；没有 loader、笔记本或测试会打开它。因此会从 fixture 中删除，而不是声明为 fixture 内容。

SEC_10K_REFERENCE = (
    Path("equities") / "fundamentals" / "10k" / "sp100" / "reference" / "all_10k_filings.parquet"
)
SEC_8K_REFERENCE = (
    Path("equities") / "fundamentals" / "8k" / "sp100" / "reference" / "all_8k_filings.parquet"
)
SEC_10Q_REFERENCE = (
    Path("equities") / "fundamentals" / "10q" / "sp500" / "reference" / "all_10q_filings.parquet"
)
# fixture 保留的 13 个代码。`load_sp500_10q_mda` 接受可选的 symbol 筛选参数，默认返回全部代码，因此此列表决定了 fixture 读者能看到的内容。
SEC_10Q_SYMBOLS = (
    "AAPL",
    "AMZN",
    "GOOG",
    "GOOGL",
    "JNJ",
    "MSFT",
    "NVDA",
    "PG",
    "TSLA",
    "UNH",
    "V",
    "WMT",
    "XOM",
)
XBRL_FUNDAMENTALS = Path("equities") / "fundamentals" / "xbrl" / "fundamentals.parquet"
FORM4_DIR = Path("equities") / "positioning" / "form4"


def _copy_verbatim(source: Path, output: Path, relative: Path, download: str) -> Path:
    """将一个生产文件原样复制到 fixture。"""
    src = source / relative
    if not src.exists():
        raise FileNotFoundError(f"{relative} not found at {src}. Fetch it with {download}.")
    dst = output / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def build_sec_filing_references(source: Path, output: Path) -> list[Path]:
    """完整复制 sp100 的 10-K 和 8-K 面板；将 sp500 的 10-Q 面板精简为 13 个股票代码。"""
    download = "data/equities/fundamentals/filings_download.py"
    written: list[Path] = []
    for relative, form in ((SEC_10K_REFERENCE, "10-K"), (SEC_8K_REFERENCE, "8-K")):
        dst = _copy_verbatim(source, output, relative, f"{download} --form {form} --universe sp100")
        frame = pl.read_parquet(dst)
        print(
            f"    {relative.name}: {frame.height:,} filings, "
            f"{frame['symbol'].n_unique()} symbols, copied verbatim"
        )
        written.append(dst)

    src = source / SEC_10Q_REFERENCE
    if not src.exists():
        raise FileNotFoundError(
            f"{SEC_10Q_REFERENCE} not found at {src}. Fetch it with "
            f"{download} --form 10-Q --universe sp500."
        )
    frame = pl.read_parquet(src)
    missing = sorted(set(SEC_10Q_SYMBOLS) - set(frame["symbol"].unique().to_list()))
    if missing:
        raise ValueError(
            f"Production's sp500 10-Q panel carries no filings for {missing}. The fixture "
            "declares them, so a narrower panel would ship a fixture short of its own budget."
        )
    reduced = frame.filter(pl.col("symbol").is_in(SEC_10Q_SYMBOLS))
    dst = output / SEC_10Q_REFERENCE
    dst.parent.mkdir(parents=True, exist_ok=True)
    reduced.write_parquet(dst)
    print(
        f"    {SEC_10Q_REFERENCE.name}: {reduced.height:,} of {frame.height:,} filings, "
        f"{reduced['symbol'].n_unique()} of {frame['symbol'].n_unique()} symbols"
    )
    written.append(dst)
    return written


def build_xbrl_fundamentals(source: Path, output: Path) -> list[Path]:
    """原样复制 XBRL 季度基本面面板。"""
    dst = _copy_verbatim(
        source, output, XBRL_FUNDAMENTALS, "data/equities/fundamentals/xbrl_download.py"
    )
    frame = pl.read_parquet(dst)
    print(
        f"    fundamentals.parquet: {frame.height:,} rows, {frame['symbol'].n_unique()} symbols, "
        "copied verbatim"
    )
    return [dst]


def build_form4(source: Path, output: Path) -> list[Path]:
    """原样复制生产数据包含的所有 Form 4 XML 文件。

    `04_fundamental_alternative_data/03_sec_form4_insider_transactions` 会枚举股票代码目录，而不是指定某个代码，
    因此 fixture 会包含生产数据现有的全部文件；如果一个都没有，则会报错。
    """
    source_dir = source / FORM4_DIR
    filings = sorted(source_dir.rglob("*.xml")) if source_dir.is_dir() else []
    if not filings:
        raise FileNotFoundError(
            f"No Form 4 filings under {source_dir}. Fetch them with "
            "data/equities/positioning/form4_download.py --ticker TSLA --count 20."
        )
    written: list[Path] = []
    for filing in filings:
        dst = output / FORM4_DIR / filing.relative_to(source_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(filing, dst)
        written.append(dst)
    tickers = sorted({filing.relative_to(source_dir).parts[0] for filing in filings})
    print(f"    form4/: {len(written)} filings for {', '.join(tickers)}, copied verbatim")
    return written


# --- NASDAQ ITCH 消息和 ES 单独合约 ---------------------
#
# 这四个 fixture 文件位于 `tests/generate_test_microstructure.py` 原本会写入合成数据的路径下。它们在 2026-05-06（ES，
# 为适配 `timestamp`/`tenor`/`product` 模式）和 2026-05-17（ITCH `A`、`P`、`R`，用于恢复 08_financial_features/02_microstructure_features）
# 从生产数据扩充，但生成器未获知此变化，因此四个月来两个生产者向相同路径写入不同内容，最终内容取决于哪个最后运行。
# 生成器现在会在 `PRODUCTION_SOURCED` 集合中列出这些路径并拒绝处理；本处负责声明它们。

ITCH_MESSAGES = Path("equities") / "market" / "microstructure" / "nasdaq_itch" / "messages"
# fixture 中包含以下五个标的。继续扩充成本不高，但 02_microstructure_features 会断言 AAPL 有至少 100 条交易记录，并按名称读取其中三类消息，
# 因此缩小集合才会导致问题。
ITCH_SYMBOLS = ("AAPL", "GOOGL", "MSFT", "NVDA", "TSLA")
ITCH_ROWS_PER_SYMBOL = 500
# `R` 是股票目录，每个 symbol 一行，因此完整保留而不设上限。笔记本读取的消息类型是 `A` 和 `P`。
ITCH_MESSAGE_TYPES = ("A", "P", "R")

ES_INDIVIDUAL = Path("futures") / "market" / "individual" / "ES" / "data.parquet"


def build_nasdaq_itch_messages(source: Path, output: Path) -> list[Path]:
    """对生产数据中的每个 symbol，保留最前面的 ``ITCH_ROWS_PER_SYMBOL`` 条消息。

    生产数据按时间戳顺序将每种消息类型存为 43 个 parquet 分块。精简时按该顺序读取，保留每个 symbol 的开头部分，
    再按时间戳重新排序，从而得到交易日内连续的早期片段，而不是零散抽样：限价订单簿读取器需要事件发生前的新增消息，
    随机抽样无法保证有事件前后的数据。

    `R` 每个 symbol 只有一行，因此完整保留。
    """
    written: list[Path] = []
    for message_type in ITCH_MESSAGE_TYPES:
        source_dir = source / ITCH_MESSAGES / message_type
        parts = sorted(source_dir.glob("part-*.parquet"))
        if not parts:
            raise FileNotFoundError(
                f"No ITCH {message_type} messages at {source_dir}. Parse them with "
                "data/equities/market/microstructure/nasdaq_itch_download.py."
            )
        frame = pl.scan_parquet(parts).filter(pl.col("stock").is_in(ITCH_SYMBOLS)).collect()
        missing = sorted(set(ITCH_SYMBOLS) - set(frame["stock"].unique().to_list()))
        if missing:
            raise ValueError(
                f"Production ITCH {message_type} carries no messages for {missing}. "
                "The fixture's consumers read those symbols by name."
            )
        columns = frame.columns
        if message_type != "R":
            frame = (
                frame.group_by("stock", maintain_order=True)
                .head(ITCH_ROWS_PER_SYMBOL)
                .select(columns)
                .sort("timestamp")
            )
        destination = output / ITCH_MESSAGES / message_type / "part-000000.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(destination)
        print(f"    {message_type}/: {frame.height:,} rows, {frame['stock'].n_unique()} symbols")
        written.append(destination)
    return written


def build_individual_futures_es(source: Path, output: Path) -> list[Path]:
    """原样复制生产数据中的 ES 单独合约 bar。

    文件只有 290 KB，却覆盖十年内所有已上市合约月份。若精简就必须选择保留哪些月份；读取此文件的笔记本会在这些月份间滚动，
    因此删掉任何月份都会删去它要展示的内容。

    同目录下的 CL 和 NQ 是由 `tests/generate_test_microstructure.py` 生成的合成数据；生产数据中没有这两者。
    """
    src = source / ES_INDIVIDUAL
    if not src.exists():
        raise FileNotFoundError(
            f"ES individual contracts not found at {src}. Fetch them with "
            "data/futures/market/cme_download.py."
        )
    dst = output / ES_INDIVIDUAL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
    print(
        f"    ES/data.parquet: {rows:,} rows ({dst.stat().st_size / 1e6:.1f} MB), copied verbatim"
    )
    return [dst]


# --- 公开因子收益率、FRED 宏观数据和链上 TVL ---------------------
#
# 四种数据源均为下载所得，而非计算得出，合计约 9 MB，而 fixture 有 529 MB，因此四个 builder 都直接复制：
# fixture 文件与生产文件逐字节相同；通过 polars 读写一次 parquet 会改变字节内容，却不会改变读者可见的数据。
#
# 每个 builder 都复制生产数据实际包含的全部内容，而不维护固定文件清单；声明的是最低要求——loader 能按名称读取的文件，
# 或笔记本按路径打开的文件。如果生产目录缺少其中一项，就在这里失败，而不是发布笔记本无法读取的 fixture；
# 如果生产目录新增文件，则一并复制，避免悄悄遗漏。
#
# 这里补上的不是一个更小的 builder，而是此前完全没有 builder：test-data 仓库中的 51 个文件既没有生产者，
# 也不会从生产数据重新生成，更没有声明其应包含的内容。行数差异证明这些文件已经漂移：fixture 中每个 AQR parquet 都比生产数据
# 少 2 至 64 行，呈现出旧快照的特征；FRED 面板则同时向两个方向漂移——`fred_macro_initial_release` 比生产数据多 49 行，
# `fred_macro_raw` 少 27,132 行。

FF_DIR = Path("factors") / "fama-french"
AQR_DIR = Path("factors") / "aqr"
MACRO_DIR = Path("macro")
ONCHAIN_DIR = Path("crypto") / "onchain"

# `data/factors/loader.py::load_ff_factors` 能按名称读取的六个文件。其两个 Literal 参数构成全部可达集合，
# 因此从函数签名读取，而不另行维护：dataset 为 (ff3, ff5, mom)，frequency 为 (daily, monthly)。
# fixture 还包含另外四个文件——bp_me、ind_5、port_size、ff3_developed——只能直接按路径打开，因此会复制但不作为必需项。
FF_REQUIRED = tuple(
    f"{dataset}_{frequency}.parquet"
    for dataset in ("ff3", "ff5", "mom")
    for frequency in ("daily", "monthly")
)

# `load_aqr_factors` 可按名称读取四个文件，另有两个文件会被 01_process_is_edge/factor_regimes 和
# 17_portfolio_construction/05_factor_allocation_evidence 按路径打开。其余文件会复制，但不作为必需项。
AQR_REQUIRED = (
    "qmj_factors.parquet",
    "bab_factors.parquet",
    "hml_devil.parquet",
    "vme_factors.parquet",
    "century_premia.parquet",
    "tsmom.parquet",
)

# `fred_macro.parquet` 是对齐后的面板，三本教学笔记本会按路径读取；raw 和 metadata 文件则由 `data/macro/loader.py` 在输出中命名。
#
# 此处包含 `fred_macro_initial_release.parquet`，因为它由不同的下载脚本 `download_alfred.py`（而不是 `download.py`）生成；
# 因此生产目录可能包含此处其他所有文件，却不包含这一文件。`04_fundamental_alternative_data/
# 07_macro_data_alignment` 会无条件调用 `load_macro_initial_release()`；缺少该文件时，笔记本会报错，而构建本身可能已经成功。
# 三个非必需项——两个字典和
# `initial_release_raw`——也会复制，因为生产数据包含它们，但仓库中没有代码读取它们。
MACRO_REQUIRED = (
    "fred_macro.parquet",
    "fred_macro_raw.parquet",
    "fred_macro_metadata.parquet",
    "fred_macro_initial_release.parquet",
)

# 04_fundamental_alternative_data 会通过包含 chain 名称的 f-string 读取各链文件，因此四条链都是程序必需项，而非人工选择的结果。
ONCHAIN_REQUIRED = (
    "defillama_tvl_total.parquet",
    "defillama_tvl_arbitrum.parquet",
    "defillama_tvl_bsc.parquet",
    "defillama_tvl_ethereum.parquet",
    "defillama_tvl_solana.parquet",
    "coingecko_ethereum.parquet",
)


def _copy_flat_directory(
    source: Path,
    output: Path,
    directory: Path,
    required: tuple[str, ...],
    patterns: tuple[str, ...],
    label: str,
    fetch_hint: str,
) -> list[Path]:
    """原样复制某个已下载数据源的生产文件，并检查其最低要求。

    参数：
        source: 生产数据根目录。
        output: Fixture 数据根目录。
        directory: 两个根目录下存放此数据源文件的相对路径。
        required: loader 可按名称读取或笔记本会按路径打开的文件。生产目录缺少其中任何一项时，构建都会失败，
            而不会发布无法满足该要求的 fixture。
        patterns: 用于匹配此数据源文件的 glob。这里有意不使用 ``*``：AQR 目录还包含原始 15 份电子表格所在的
            ``source/`` 目录，共 95 MB，且没有 loader 会读取这些文件。
        label: 构建摘要中显示的名称。
        fetch_hint: 缺少必需文件时应运行的命令。

    返回值：
        写入的 fixture 路径。

    异常：
        FileNotFoundError: 生产数据中完全没有此来源，或缺少必需文件时抛出。
    """
    source_dir = source / directory
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Production carries no {label} at {source_dir}. {fetch_hint}")

    names = sorted({path.name for pattern in patterns for path in source_dir.glob(pattern)})
    if missing := sorted(set(required) - set(names)):
        raise FileNotFoundError(
            f"Production is missing {label} files {missing} at {source_dir}. {fetch_hint}"
        )

    written: list[Path] = []
    for name in names:
        destination = output / directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / name, destination)
        written.append(destination)
    size = sum(path.stat().st_size for path in written) / 1e6
    print(f"    {label}: {len(written)} files ({size:.1f} MB), copied verbatim")
    return written


def build_fama_french_factors(source: Path, output: Path) -> list[Path]:
    """原样复制生产数据中包含的所有 Fama-French 因子 parquet。"""
    return _copy_flat_directory(
        source,
        output,
        FF_DIR,
        FF_REQUIRED,
        ("*.parquet",),
        "fama-french/",
        "Fetch them with data/factors/ff_download.py.",
    )


def build_aqr_factors(source: Path, output: Path) -> list[Path]:
    """原样复制 AQR 发布的因子 parquet 及其元数据。

    不复制旁边的 ``source/`` 目录：其中是转换为 parquet 的 15 份原始电子表格，共 95 MB，且没有 loader 会打开它们。
    """
    return _copy_flat_directory(
        source,
        output,
        AQR_DIR,
        AQR_REQUIRED,
        ("*.parquet", "metadata.json"),
        "aqr/",
        "Fetch them with data/factors/aqr_download.py.",
    )


def build_fred_macro(source: Path, output: Path) -> list[Path]:
    """原样复制生产数据中包含的 FRED 宏观面板。

    只复制 ``fred_macro*`` 文件。生产目录还包含下载脚本、loader、README 和两个 profile JSON 文件，但笔记本不会通过
    ``ML4T_DATA_PATH`` 读取这些内容。
    """
    return _copy_flat_directory(
        source,
        output,
        MACRO_DIR,
        MACRO_REQUIRED,
        ("fred_macro*.parquet",),
        "macro/",
        "Fetch them with data/macro/download.py and data/macro/download_alfred.py.",
    )


def build_crypto_onchain(source: Path, output: Path) -> list[Path]:
    """原样复制 DefiLlama TVL 和 CoinGecko 链上时间序列。"""
    return _copy_flat_directory(
        source,
        output,
        ONCHAIN_DIR,
        ONCHAIN_REQUIRED,
        ("*.parquet",),
        "onchain/",
        "Fetch them with data/crypto/onchain/download.py.",
    )


# --- S&P 500 期权探索性分析 ------------------------------------------------------
#
# 这是与上方 `sp500_options` 分开的数据集，位于 `sp500/options_eda/`，由 `load_sp500_options_eda` 读取。
# 四本笔记本会使用它：02/07 分析期权链结构、波动率微笑和 IV 曲面；02/08 计算 AAPL 2020 年的 Greeks；
# 02/09 构建 AAPL 2019 年的恒定期限 straddle 序列；08/03 计算全部八个标的的跨品种特征。
#
# 下方预算取自这些笔记本自身声明的参数。此前的 fixture 比所有笔记本需要的数据范围都窄，却没有任何声明说明这一点；
# 它只包含 0.95-1.05 的 moneyness，且没有超过 45 天到期的数据。02/07 声明的参数如下：
#
#   CHAIN_BAND = (0.7, 1.3)   用于呈现 smile 形状；fixture 仅覆盖 0.95-1.05
#   SPREAD_BAND = (0.5, 1.5)  “关注的是两翼的表现”
#   WING_BAND = (0.9, 1.1)    区分平值附近与远离平值的合约
#   SURFACE_MAX_DAYS = 180    将远期到期合约单独绘制为一个区域
#
# 因此，微笑图没有微笑，wing 分析没有两翼，“远离平值”区域为空，远期到期区域也没有内容；但笔记本每次仍会通过，
# 因为这些区域只会渲染空框，不会抛出异常。股票代码列表也以同样隐蔽的方式出错：fixture 包含 AMD、GOOG 和 INTC，
# 却缺少 BA、JPM、KO 和 XOM，因此 `08_financial_features/03_structural_cross_instrument_features` 第 73 行列出的八个标的中，
# 有四个没有数据。
#
# 仍会进行精简，但选取的两个维度确保数据范围覆盖所有已声明参数：
#
#   - 精简 CHAIN_BAND 以外的合约。这样会截断范围更宽、延伸至 (0.5, 1.5) 的 SPREAD_BAND；但保留了 WING_BAND 两侧的真实两翼，
#     足以支撑对应分析，同时排除了报价过期且占据大部分行数的深度两翼。
#   - 精简最近几个到期日以外的合约。近期期权链和远期区域都会保留，因为 02/07 会分开绘制两者；如果只保留“最近 N 个”，
#     远期区域就会缺少数据：第六近的到期日最多也只有 120 天。
#
# session 永不精简。02/09 会在 25-35 天窗口内每天选取一个 straddle 来构建日频序列；按 session 间隔抽样会稀疏化该笔记本要分析的序列。

SP500_OPTIONS_EDA_DIR = SP500_DIR / "options_eda"
SP500_OPTIONS_EDA_YEARS = (2019, 2020)
SP500_OPTIONS_EDA_SYMBOLS = ("AAPL", "AMZN", "BA", "GOOGL", "JPM", "KO", "MSFT", "XOM")
# 声明 02/07 使用的 CHAIN_BAND、SURFACE_MAX_DAYS 和 WING_BAND，使预算与笔记本参数保持同步。
SP500_OPTIONS_EDA_BAND = (0.7, 1.3)
SP500_OPTIONS_EDA_FAR_DAYS = 180
SP500_OPTIONS_EDA_WING_BAND = (0.9, 1.1)
SP500_OPTIONS_EDA_NEAR_EXPIRATIONS = 6
SP500_OPTIONS_EDA_FAR_EXPIRATIONS = 2
# 声明 02/09 使用的 DTE_WINDOW、示例股票代码和年份。通过断言而不是假设进行验证：精简按到期日执行，
# 因此这类预算可能让该笔记本选不到所需合约，而其他消费者看起来仍然正常。
SP500_OPTIONS_EDA_DTE_WINDOW = (25, 35)
SP500_OPTIONS_EDA_DEMO = ("AAPL", 2019)


def build_sp500_options_eda(source: Path, output: Path) -> list[Path]:
    """按 moneyness 和到期日精简生产期权链，绝不按 session 精简。

    删除生产数据中包含的 ``year`` 列。``load_sp500_options_eda`` 扫描 ``year=*.parquet`` 时会使用
    ``hive_partitioning=True``，因此分区键来自路径；文件内部同名列会成为第二个数据来源。
    """
    out_dir = output / SP500_OPTIONS_EDA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = list(SP500_OPTIONS_EDA_SYMBOLS)
    low, high = SP500_OPTIONS_EDA_BAND
    written: list[Path] = []

    for year in SP500_OPTIONS_EDA_YEARS:
        src = source / SP500_OPTIONS_EDA_DIR / f"year={year}.parquet"
        if not src.exists():
            raise FileNotFoundError(
                f"{src} not found. Build it with data/equities/market/sp500/build_options_eda.py."
            )
        full = pl.scan_parquet(src).filter(pl.col("symbol").is_in(keep))
        if absent := sorted(
            set(keep) - set(full.select("symbol").unique().collect()["symbol"].to_list())
        ):
            raise ValueError(
                f"Production's {year} chain carries no rows for {absent}. The fixture "
                "declares all eight underlyings and a chapter-8 notebook asks for them "
                "by name, so a narrower source would reintroduce the gap this builder "
                "exists to close."
            )
        banded = full.filter((pl.col("strike") / pl.col("underlying_price")).is_between(low, high))

        def _nearest(frame: pl.LazyFrame, keep_ranks: int) -> pl.LazyFrame:
            return (
                frame.with_columns(
                    pl.col("expiration").rank("dense").over("symbol", "date").alias("_rank")
                )
                .filter(pl.col("_rank") <= keep_ranks)
                .drop("_rank")
            )

        near = _nearest(
            banded.filter(pl.col("days_to_maturity") <= SP500_OPTIONS_EDA_FAR_DAYS),
            SP500_OPTIONS_EDA_NEAR_EXPIRATIONS,
        )
        far = _nearest(
            banded.filter(pl.col("days_to_maturity") > SP500_OPTIONS_EDA_FAR_DAYS),
            SP500_OPTIONS_EDA_FAR_EXPIRATIONS,
        )
        reduced = (
            pl.concat([near, far])
            .collect()
            .drop("year", strict=False)
            .sort("date", "symbol", "expiration", "call_put", "strike")
        )
        _require_every_declared_band_reaches_data(reduced, year)
        written.append(_write_options_eda_part(reduced, out_dir, year))

    _require_constant_maturity_window(out_dir)
    return written


def _write_options_eda_part(frame: pl.DataFrame, out_dir: Path, year: int) -> Path:
    dst = out_dir / f"year={year}.parquet"
    frame.write_parquet(dst)
    print(
        f"    year={year}: {frame.height:,} rows, {frame['symbol'].n_unique()} symbols, "
        f"{frame['date'].n_unique()} sessions, {frame['expiration'].n_unique()} expirations "
        f"({dst.stat().st_size / 1e6:.1f} MB)"
    )
    return dst


def _require_every_declared_band_reaches_data(frame: pl.DataFrame, year: int) -> None:
    """02/07 声明的每个区间两侧都必须有数据行。

    这是此前 fixture 会漏掉的检查。如果区间完全落在数据范围内，或完全落在范围外，就会得到空数据框；无论哪种情况，
    笔记本都会报告运行成功。
    """
    moneyness = frame["strike"] / frame["underlying_price"]
    wing_low, wing_high = SP500_OPTIONS_EDA_WING_BAND
    checks = {
        f"below the {wing_low} wing": int((moneyness < wing_low).sum()),
        f"above the {wing_high} wing": int((moneyness > wing_high).sum()),
        f"beyond {SP500_OPTIONS_EDA_FAR_DAYS} days to maturity": int(
            (frame["days_to_maturity"] > SP500_OPTIONS_EDA_FAR_DAYS).sum()
        ),
    }
    if empty := sorted(name for name, count in checks.items() if not count):
        raise ValueError(
            f"{year}: the reduction leaves nothing {' or '.join(empty)}. "
            "02_financial_data_universe/07_sp500_options_eda declares WING_BAND and "
            "SURFACE_MAX_DAYS to separate those regions, and a section with nothing on "
            "one side of its own boundary renders empty rather than failing."
        )
    print(
        "      declared bands reached: "
        + ", ".join(f"{name} {count:,}" for name, count in checks.items())
    )


def _require_constant_maturity_window(out_dir: Path) -> None:
    """02/09 示例中的每个 session 都必须有合约落在 DTE 窗口内。

    笔记本每天选取最接近 30 天、50 delta 的 straddle，以此构建日频序列。如果到期日上限导致部分 session 在 25-35 天窗口内
    没有任何合约，笔记本不会报错，而是悄悄缩短整本笔记本所分析的序列。
    """
    symbol, year = SP500_OPTIONS_EDA_DEMO
    low, high = SP500_OPTIONS_EDA_DTE_WINDOW
    frame = pl.read_parquet(out_dir / f"year={year}.parquet").filter(pl.col("symbol") == symbol)
    in_window = frame.filter(pl.col("days_to_maturity").is_between(low, high))
    sessions = frame["date"].n_unique()
    missing = sessions - in_window["date"].n_unique()
    if missing:
        raise ValueError(
            f"{missing} of {sessions} {symbol} {year} sessions carry no contract with "
            f"{low}-{high} days to maturity, which is the window "
            "02_financial_data_universe/09_options_continuous selects in."
        )
    print(f"    {symbol} {year}: all {sessions} sessions offer a {low}-{high} DTE contract")


# --- 13F 批量持仓 --------------------------------------------------------
#
# 这是覆盖完整股票池的季度存档，与上方精选四家机构的面板不同。`04_fundamental_alternative_data/10_institutional_holdings_13f`
# 会读取一个季度，并按申报价值对管理机构排名，因此精简时必须保留完整申报文件，且保留的机构数必须多于笔记本排名的数量。
#
# 600 不是新的选择：按申报总价值筛选生产数据中最高的 600 个 CIK 后，逐行得到原有 fixture
# （1,327,852 行、743 份申报文件、21,388 个证券）。此前没有记录这一规则，此处声明的内容仅限于此。

_13F_BULK_QUARTER = "2024Q3"
_13F_BULK_MANAGERS = 600
_13F_BULK = (
    Path("equities")
    / "positioning"
    / "13f"
    / "bulk"
    / _13F_BULK_QUARTER
    / "institutional_holdings.parquet"
)
# 笔记本声明的 TOP_N 和 CO_OWNERSHIP_UNIVERSE。保留比排名数量更多的管理机构，才能得到真实排名，而不是受 fixture 大小影响的排名。
_13F_BULK_NOTEBOOK_TOP_N = 500


def build_13f_bulk_holdings(source: Path, output: Path) -> list[Path]:
    """保留申报总价值最高的 600 家管理机构的全部持仓。"""
    src = source / _13F_BULK
    if not src.exists():
        raise FileNotFoundError(
            f"{_13F_BULK} not found at {src}. Fetch it with "
            f"data/equities/positioning/13f_download.py --mode bulk --quarters {_13F_BULK_QUARTER}."
        )
    full = pl.read_parquet(src)
    ranked = (
        full.group_by("cik")
        .agg(pl.col("value_thousands").sum().alias("reported_value"))
        .sort(["reported_value", "cik"], descending=[True, False])
        .head(_13F_BULK_MANAGERS)
    )
    if ranked.height < _13F_BULK_MANAGERS:
        raise ValueError(
            f"Production's {_13F_BULK_QUARTER} archive carries {ranked.height} managers, "
            f"fewer than the {_13F_BULK_MANAGERS} this fixture declares."
        )
    reduced = full.filter(pl.col("cik").is_in(ranked["cik"].implode()))

    # 笔记本有两个部分依赖简单 top-N 可能丢弃的行；若缺少这些行，两部分都会渲染为空表，而不是报错。
    repeat_filers = (
        reduced.group_by("cik")
        .agg(pl.col("accession_no").n_unique().alias("filings"))
        .filter(pl.col("filings") > 1)
    )
    if not repeat_filers.height:
        raise ValueError(
            "No manager in the reduced set filed more than once in the window, so "
            "the 'one filing per manager' section has nothing to demonstrate."
        )
    implied = (
        reduced.filter(pl.col("shares") > 0)
        .with_columns((pl.col("value_thousands") / pl.col("shares")).alias("implied_price"))
        .group_by("accession_no")
        .agg(pl.col("implied_price").median().alias("median_implied_price"))
    )
    unbelievable = implied.filter(~pl.col("median_implied_price").is_between(1.0, 10_000.0))
    if not unbelievable.height:
        raise ValueError(
            "Every filing in the reduced set implies a believable price per share, so "
            "the screening section screens nothing out."
        )

    dst = output / _13F_BULK
    dst.parent.mkdir(parents=True, exist_ok=True)
    reduced.write_parquet(dst)
    print(
        f"    {_13F_BULK_QUARTER}: {reduced.height:,} of {full.height:,} positions, "
        f"{reduced['cik'].n_unique()} of {full['cik'].n_unique():,} managers "
        f"(notebook ranks {_13F_BULK_NOTEBOOK_TOP_N}), "
        f"{reduced['accession_no'].n_unique()} filings, {repeat_filers.height} of them "
        f"repeat filers, {unbelievable.height} failing the implied-price screen"
    )
    return [dst]


# --- 金融 Phrasebank -----------------------------------------------------
#
# `sentences_allagree.parquet` 是 Malo 等人（2014）语料中所有标注者意见一致的子集。fixture 曾包含 4,846 行，
# 即一致度为 50% 的完整语料，却使用了声称只有 2,264 行一致样本的文件名。`10_text_feature_engineering/04_bert_finetuning`
# 会基于此文件微调，因此 CI 实际上用 2,582 条标注者意见不一致的句子训练模型，每条都沿用了语料原先分配的标签。
#
# `load_financial_phrasebank(agreement=...)` 看似可以发现此问题，实际上并不能：它按 `agreement` 列筛选，但分发的文件中都没有该列，
# 因此该参数不会选中任何数据。现在它会按请求的一致度级别选择对应文件，并拒绝尚未下载的级别。生产数据本身已包含意见一致的子集，
# 因此这里通过复制即可修正问题，无须精简。

PHRASEBANK_DIR = Path("alternative") / "text" / "financial_phrasebank"
PHRASEBANK = PHRASEBANK_DIR / "sentences_allagree.parquet"
PHRASEBANK_ROWS = 2264
PHRASEBANK_LABELS = 3


def build_financial_phrasebank(source: Path, output: Path) -> list[Path]:
    """原样复制标注一致的子集。"""
    dst = _copy_verbatim(
        source,
        output,
        PHRASEBANK,
        "the download script in data/alternative/text/README.md",
    )
    frame = pl.read_parquet(dst)
    if frame.height != PHRASEBANK_ROWS:
        raise ValueError(
            f"Production's {PHRASEBANK.name} holds {frame.height:,} rows, not the "
            f"{PHRASEBANK_ROWS:,} unanimous sentences the filename promises. The corpus "
            "at lower agreement levels is a different dataset and belongs in a "
            "differently named file."
        )
    if (labels := frame["label"].n_unique()) != PHRASEBANK_LABELS:
        raise ValueError(
            f"{PHRASEBANK.name} carries {labels} distinct labels, not {PHRASEBANK_LABELS}; "
            "a sentiment fixture missing a class trains and scores on a different task."
        )
    print(f"    {PHRASEBANK.name}: {frame.height:,} sentences, {labels} labels, copied verbatim")
    return [dst]


# --- Polymarket 事件 --------------------------------------------------------
#
# 生产数据有 22 行，fixture 只有 3 行；后者甚至少于 `13_polymarket_prediction_markets` 按类别分组的数量。
# 改为完整复制：整个文件只有 5 KB。

POLYMARKET = Path("prediction_markets") / "polymarket_events.parquet"


def build_polymarket_events(source: Path, output: Path) -> list[Path]:
    """原样复制生产环境的 Polymarket 事件面板。"""
    dst = _copy_verbatim(
        source,
        output,
        POLYMARKET,
        "data/prediction_markets/download.py --provider polymarket",
    )
    frame = pl.read_parquet(dst)
    print(
        f"    {POLYMARKET.name}: {frame.height} events, "
        f"{frame['symbol'].n_unique()} markets, copied verbatim"
    )
    return [dst]


DATASETS: tuple[Dataset, ...] = (
    Dataset(
        name="etfs",
        description=(
            f"{len(ETF_SYMBOLS)} ETFs of the 100 production carries, adjusted and "
            "unadjusted, with the date column stored as a Date"
        ),
        build=build_etfs,
        owns=(ETF_UNIVERSE, ETF_UNIVERSE_UNADJUSTED, ETF_METADATA),
        budget={"symbols": list(ETF_SYMBOLS)},
        entities={
            ETF_UNIVERSE.as_posix(): ("symbol", len(ETF_SYMBOLS)),
            ETF_UNIVERSE_UNADJUSTED.as_posix(): ("symbol", len(ETF_SYMBOLS)),
        },
    ),
    Dataset(
        name="crypto",
        description=(
            f"{len(CRYPTO_SYMBOLS)} perpetual futures of the 19 production carries, "
            "hourly bars with their 8-hour premium index and funding rate"
        ),
        build=build_crypto,
        owns=(CRYPTO_PERPS, CRYPTO_PREMIUM, CRYPTO_FUNDING),
        budget={
            "symbols": list(CRYPTO_SYMBOLS),
            "bars_through": CRYPTO_PERPS_END.isoformat(),
        },
        entities={
            CRYPTO_PERPS.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
            CRYPTO_PREMIUM.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
            CRYPTO_FUNDING.as_posix(): ("symbol", len(CRYPTO_SYMBOLS)),
        },
    ),
    Dataset(
        name="fx",
        description=(
            f"the whole production FX panel, {len(FX_PAIRS)} major and cross pairs at "
            "4h and daily, with UTC-aware timestamps at both frequencies"
        ),
        build=build_fx,
        owns=(FX_4H, FX_DAILY),
        budget={"pairs": list(FX_PAIRS), "subsample": "none"},
        entities={
            FX_4H.as_posix(): ("symbol", len(FX_PAIRS)),
            FX_DAILY.as_posix(): ("symbol", len(FX_PAIRS)),
        },
    ),
    Dataset(
        name="us_equities",
        description=(
            f"{len(US_EQUITIES_TICKERS)} tickers of the 3,199 production carries, "
            "spanning the size distribution rather than the top of it, full date range"
        ),
        build=build_us_equities,
        owns=(US_EQUITIES,),
        budget={"tickers": list(US_EQUITIES_TICKERS)},
        entities={US_EQUITIES.as_posix(): ("ticker", len(US_EQUITIES_TICKERS))},
    ),
    Dataset(
        name="fnspid_news",
        description=(
            f"the production headlines for {len(FNSPID_TICKERS)} of the "
            f"{len(US_EQUITIES_TICKERS)} us_equities tickers, from {FNSPID_START.isoformat()} to "
            "that panel's last date, so the price join has dates to land on"
        ),
        build=build_fnspid,
        owns=(FNSPID_NEWS,),
        budget={
            "tickers": list(FNSPID_TICKERS),
            "news_from": FNSPID_START.isoformat(),
            "news_through": "the last date in equities/market/us_equities/us_equities.parquet",
        },
        entities={FNSPID_NEWS.as_posix(): ("Stock_symbol", len(FNSPID_TICKERS))},
    ),
    Dataset(
        name="cme_futures",
        description=(
            "the whole 30-product production daily panel, with the hourly bars "
            f"reduced to the {len(CME_HOURLY_PRODUCTS)} products a notebook reads"
        ),
        build=build_cme_futures,
        owns=(CME_DAILY, CME_HOURLY, CME_SYMBOLS),
        budget={
            "daily": "none - setup.yaml declares 30 products and sizes the backtest for them",
            "hourly_products": list(CME_HOURLY_PRODUCTS),
        },
        entities={
            CME_DAILY.as_posix(): ("product", 30),
            CME_HOURLY.as_posix(): ("product", len(CME_HOURLY_PRODUCTS)),
        },
    ),
    Dataset(
        name="sp500_options",
        description=(
            f"{len(SP500_SYMBOLS)} S&P 500 underlyings across the share bars, the "
            "IV surface and the daily straddle panel, with the raw option chains "
            "reduced to the contracts that panel selects"
        ),
        build=build_sp500_options,
        # 逐项列出：options_eda/ 位于同一目录，由其他流程生成，因此 --clean 不得删除它。
        owns=(SP500_BARS, SP500_SURFACE, SP500_STRADDLES, SP500_RAW_CHAIN),
        budget={
            "symbols": list(SP500_SYMBOLS),
            "raw_chain": "contracts entered by options_straddles_daily, full lifecycle",
            "min_surface_symbols_per_date": SP500_MIN_SURFACE_SYMBOLS_PER_DATE,
        },
        # 此处故意不包含 options_straddles_daily：没有符合配对规则的 straddle 的标的会从该面板中剔除，
        # 因此该面板按定义只是 roster 的子集，而不会与 roster 相同。
        entities={
            SP500_BARS.as_posix(): ("symbol", len(SP500_SYMBOLS)),
            SP500_SURFACE.as_posix(): ("symbol", len(SP500_SYMBOLS)),
        },
    ),
    Dataset(
        name="nasdaq100_minute_bars",
        description=(
            f"{len(NASDAQ100_MINUTE_SYMBOLS)} symbols, every "
            f"{NASDAQ100_MINUTE_RUN_STRIDE}th run of "
            f"{NASDAQ100_MINUTE_RUN_SESSIONS} consecutive sessions kept whole at "
            "native one-minute spacing including extended hours, and every session "
            f"from {NASDAQ100_MINUTE_DENSE_FROM.isoformat()} on"
        ),
        build=build_nasdaq100_minute_bars,
        owns=(NASDAQ100_MINUTE_DIR,),
        budget={
            "symbols": list(NASDAQ100_MINUTE_SYMBOLS),
            "session_run": NASDAQ100_MINUTE_RUN_SESSIONS,
            "run_stride": NASDAQ100_MINUTE_RUN_STRIDE,
            "dense_from": NASDAQ100_MINUTE_DENSE_FROM.isoformat(),
            "bar_spacing": "1m (unchanged from production)",
            "parts_per_year": NASDAQ100_MINUTE_PARTS_PER_YEAR,
        },
        entities={
            NASDAQ100_MINUTE_DIR.as_posix(): ("symbol", len(NASDAQ100_MINUTE_SYMBOLS)),
        },
    ),
    Dataset(
        name="firm_characteristics",
        description=(
            f"{FIRM_CHAR_MAX_ENTITIES} most-observed anonymous firms per published "
            "split, built from the char/*.npz tensors so symbol identity survives"
        ),
        build=build_firm_characteristics,
        owns=(Path("equities") / "firm_characteristics",),
        budget={"max_entities": FIRM_CHAR_MAX_ENTITIES},
        entities={
            f"equities/firm_characteristics/firm_characteristics_{split}.parquet": (
                "symbol",
                FIRM_CHAR_MAX_ENTITIES,
            )
            for split, _, _ in FIRM_CHAR_SPLITS
        },
    ),
    Dataset(
        name="institutional_holdings_13f",
        description=(
            "the whole production 13F artifacts, already small enough to ship "
            "intact and carrying the SEC provenance columns readers filter on"
        ),
        build=build_institutional_holdings_13f,
        # 逐项列出，而不使用 13f/ 目录：bulk/ 与它们并列，且由其他流程生成，因此 --clean 不得删除。
        owns=tuple(Path("equities") / "positioning" / "13f" / name for name in _13F_FILES),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="cot",
        description=(
            "the whole production CFTC Commitment of Traders directory, every "
            "product intact, so list_cot_products() enumerates under CI what it "
            "enumerates for a reader"
        ),
        build=build_cot,
        owns=(COT_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="sec_filing_references",
        description=(
            "the whole production sp100 10-K and 8-K reference panels, and the "
            f"sp500 10-Q panel cut to {len(SEC_10Q_SYMBOLS)} symbols"
        ),
        build=build_sec_filing_references,
        # 逐项列出：每个文件都位于 reference/ 目录，与 filings_download.py 写入的逐申报产物并列；--clean 不得删除那些产物。
        owns=(SEC_10K_REFERENCE, SEC_8K_REFERENCE, SEC_10Q_REFERENCE),
        budget={"sp100_10k_8k": "none", "sp500_10q_symbols": list(SEC_10Q_SYMBOLS)},
        entities={SEC_10Q_REFERENCE.as_posix(): ("symbol", len(SEC_10Q_SYMBOLS))},
    ),
    Dataset(
        name="xbrl_fundamentals",
        description=(
            "the whole production XBRL quarterly fundamentals panel, which covers "
            "20 CIKs and is already fixture-sized"
        ),
        build=build_xbrl_fundamentals,
        # 逐项列出：旁边的 filing_dates/ 是 xbrl_download.py 自用的 HTTP 缓存，不属于 fixture。
        owns=(XBRL_FUNDAMENTALS,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="form4",
        description=(
            "every Form 4 XML production carries, so the notebook that enumerates "
            "the ticker directories sees under CI what a reader sees"
        ),
        build=build_form4,
        owns=(FORM4_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="nasdaq_itch_messages",
        description=(
            f"the first {ITCH_ROWS_PER_SYMBOL} production ITCH add-order and trade "
            f"messages per symbol for {len(ITCH_SYMBOLS)} symbols, plus their stock "
            "directory rows, as a contiguous slice of the open rather than a sample"
        ),
        build=build_nasdaq_itch_messages,
        # 逐项列出，而不使用 messages/ 目录：其中另外七种消息类型是由 tests/generate_test_microstructure.py 生成的合成数据，
        # 因此 --clean 不得删除它们。
        owns=tuple(
            ITCH_MESSAGES / message_type / "part-000000.parquet"
            for message_type in ITCH_MESSAGE_TYPES
        ),
        budget={
            "symbols": list(ITCH_SYMBOLS),
            "rows_per_symbol": ITCH_ROWS_PER_SYMBOL,
            "message_types": list(ITCH_MESSAGE_TYPES),
        },
        entities={
            (ITCH_MESSAGES / message_type / "part-000000.parquet").as_posix(): (
                "stock",
                len(ITCH_SYMBOLS),
            )
            for message_type in ITCH_MESSAGE_TYPES
        },
    ),
    Dataset(
        name="individual_futures_es",
        description=(
            "the whole production ES individual-contract panel, small enough to "
            "ship intact and carrying every contract month the roll demonstrates"
        ),
        build=build_individual_futures_es,
        # 逐项列出：CL 和 NQ 位于同一目录，且为合成数据。
        owns=(ES_INDIVIDUAL,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="fama_french_factors",
        description=(
            "every Fama-French factor parquet production carries, copied verbatim, "
            f"with the {len(FF_REQUIRED)} load_ff_factors() can name required"
        ),
        build=build_fama_french_factors,
        owns=(FF_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="aqr_factors",
        description=(
            "AQR's published factor parquets and their metadata, copied verbatim, "
            "without the source/ spreadsheets they were converted from"
        ),
        build=build_aqr_factors,
        owns=(AQR_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="fred_macro",
        description=(
            "the FRED macro panels production carries - aligned, raw, initial-release "
            "and their dictionaries and metadata - copied verbatim"
        ),
        build=build_fred_macro,
        owns=(MACRO_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="crypto_onchain",
        description="the DefiLlama TVL and CoinGecko on-chain series, copied verbatim",
        build=build_crypto_onchain,
        owns=(ONCHAIN_DIR,),
        budget={"subsample": "none"},
    ),
    Dataset(
        name="sp500_options_eda",
        description=(
            f"the {len(SP500_OPTIONS_EDA_SYMBOLS)} production underlyings over "
            f"{SP500_OPTIONS_EDA_YEARS[0]}-{SP500_OPTIONS_EDA_YEARS[-1]}, every session, "
            f"moneyness {SP500_OPTIONS_EDA_BAND[0]}-{SP500_OPTIONS_EDA_BAND[1]}, the "
            f"nearest {SP500_OPTIONS_EDA_NEAR_EXPIRATIONS} expirations plus "
            f"{SP500_OPTIONS_EDA_FAR_EXPIRATIONS} beyond "
            f"{SP500_OPTIONS_EDA_FAR_DAYS} days"
        ),
        build=build_sp500_options_eda,
        owns=tuple(
            SP500_OPTIONS_EDA_DIR / f"year={year}.parquet" for year in SP500_OPTIONS_EDA_YEARS
        ),
        budget={
            "symbols": list(SP500_OPTIONS_EDA_SYMBOLS),
            "sessions": "none - every trading day is kept",
            "moneyness_band": list(SP500_OPTIONS_EDA_BAND),
            "near_expirations_per_session": SP500_OPTIONS_EDA_NEAR_EXPIRATIONS,
            "far_expirations_per_session": SP500_OPTIONS_EDA_FAR_EXPIRATIONS,
            "far_threshold_days": SP500_OPTIONS_EDA_FAR_DAYS,
            "dte_window_required": list(SP500_OPTIONS_EDA_DTE_WINDOW),
            "clips": (
                "07_sp500_options_eda's SPREAD_BAND (0.5, 1.5) is clipped to the "
                "moneyness band; the deep wings are stale quotes and most of the rows"
            ),
        },
        entities={
            (SP500_OPTIONS_EDA_DIR / f"year={year}.parquet").as_posix(): (
                "symbol",
                len(SP500_OPTIONS_EDA_SYMBOLS),
            )
            for year in SP500_OPTIONS_EDA_YEARS
        },
    ),
    Dataset(
        name="institutional_holdings_13f_bulk",
        description=(
            f"every position of the {_13F_BULK_MANAGERS} managers reporting the most "
            f"value in the {_13F_BULK_QUARTER} filing window, whole filings only"
        ),
        build=build_13f_bulk_holdings,
        owns=(_13F_BULK,),
        budget={
            "quarter": _13F_BULK_QUARTER,
            "managers": _13F_BULK_MANAGERS,
            "notebook_ranks": _13F_BULK_NOTEBOOK_TOP_N,
            "filings": "whole - a manager keeps every position it reported",
        },
        entities={_13F_BULK.as_posix(): ("cik", _13F_BULK_MANAGERS)},
    ),
    Dataset(
        name="financial_phrasebank",
        description=(
            f"the {PHRASEBANK_ROWS:,} sentences every annotator labelled the same way, "
            "copied verbatim - which is the whole of what the filename promises"
        ),
        build=build_financial_phrasebank,
        owns=(PHRASEBANK,),
        budget={"subsample": "none", "agreement": "100% (unanimous)"},
    ),
    Dataset(
        name="polymarket_events",
        description="the whole production Polymarket event panel, copied verbatim",
        build=build_polymarket_events,
        owns=(POLYMARKET,),
        budget={"subsample": "none"},
    ),
)

DATASETS_BY_NAME = {dataset.name: dataset for dataset in DATASETS}


# 这些 manifest 条目描述的是已归另一个数据集负责的 fixture，因此会删除，而不会在此声明。`sp500_daily` 描述的是
# equities/market/sp500/daily_bars.parquet，由 build_sp500_options 写入；`nasdaq100` 描述的是
# build_nasdaq100_minute_bars 写入的分钟线。二者仍使用重组前的路径和扩充前的预算——磁盘上实际有 30 个和 12 个代码，
# 清单中却分别只有 20 个和 3 个——因此读者查询 manifest 时会得到错误信息，尽管这些 fixture 实际有对应的 builder。
SUPERSEDED_SUBSETS = {
    "sp500_daily": "sp500_options",
    "nasdaq100": "nasdaq100_minute_bars",
}


def _owned_by(dataset: Dataset, rel: str) -> bool:
    """判断 ``rel``（manifest 键，POSIX 相对路径）是否属于该数据集。"""
    return any(
        rel == owned.as_posix() or rel.startswith(f"{owned.as_posix()}/") for owned in dataset.owns
    )


def write_manifest(output: Path, built: dict[str, list[Path]]) -> Path:
    """根据本次运行实际生成的内容重写 data/manifest.json。

    只刷新本次构建的数据集；未选择的数据集条目会保留，因此单独运行 ``--dataset`` 不会清空 manifest 其余部分。

    记录新条目之前，会先根据该数据集的 ``owns`` 路径删除旧条目。若改为合并，已重命名或停用的产物就会一直留在清单中；
    而 manifest 是唯一记录 fixture 集应包含哪些内容的地方。
    """
    manifest_path = output / "manifest.json"
    manifest: dict = {"version": "1", "subsets": {}, "files": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("subsets", {})
        manifest.setdefault("files", {})

    for name, paths in built.items():
        dataset = DATASETS_BY_NAME[name]
        manifest["subsets"][name] = {**dataset.budget, "description": dataset.description}
        manifest["files"] = {
            rel: entry for rel, entry in manifest["files"].items() if not _owned_by(dataset, rel)
        }
        for path in paths:
            rel = path.relative_to(output).as_posix()
            size = path.stat().st_size
            manifest["files"][rel] = {"size_bytes": size, "size_mb": round(size / 1e6, 2)}

    manifest["files"] = dict(sorted(manifest["files"].items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def declared_subsets() -> dict[str, dict]:
    """根据各项声明确定 ``manifest.json`` 的 ``subsets`` 区块应包含的内容。

    每个注册的 ``Dataset`` 对应一条，除此之外不应有其他内容。这项比较本应在 #652 合入当天就触发：manifest 仍声明
    sp500_options 保留 3 个 "most liquid" 标的，而 builder 已声明 30 个具名标的；直到某个案例研究花了一天检查五本笔记本，
    才发现它们失败的原因是 fixture 过期，而不是笔记本本身。
    """
    return {
        dataset.name: {**dataset.budget, "description": dataset.description} for dataset in DATASETS
    }


def reconcile_manifest(output: Path) -> tuple[Path, dict]:
    """重写 ``manifest.json``，使其描述磁盘上实际存在的 fixture 集。

    有两类内容会自行过期，但此前都没有检查。builder 变更而未重新生成时，``subsets`` 区块就会偏离实际声明。``files`` 区块会保留
    所有曾记录过的路径，因为 :func:`write_manifest` 只删除本次重建数据集对应的条目；因此，目录重组（例如 ``crypto/`` 改为
    ``crypto/market/``，equities、etfs、fx 和 futures 也发生相同变化）会让 manifest 列出磁盘上已不存在的文件，
    这与预算过期导致的错误没有区别。

    对仍存在的路径重新读取文件大小；不存在的路径会移除。随后记录声明数据集各自路径下的每个文件，使该区块完整描述已声明的 fixture 集，
    而不是只记录上次逐数据集运行碰巧写入的内容。未被任何声明覆盖的文件若仍存在，则保留但不新增到清单中，因为 fixture 集的内容应由声明决定，
    而不是由目录里碰巧有什么决定。
    """
    manifest_path = output / "manifest.json"
    manifest: dict = {"version": "1", "subsets": {}, "files": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    manifest["subsets"] = declared_subsets()

    def record(rel: str, path: Path) -> None:
        size = path.stat().st_size
        files[rel] = {"size_bytes": size, "size_mb": round(size / 1e6, 2)}

    files: dict[str, dict] = {}
    for rel in sorted(manifest.get("files", {})):
        path = output / rel
        if path.is_file():
            record(rel, path)
    dropped = sorted(set(manifest.get("files", {})) - set(files))

    declared_paths = [owned for dataset in DATASETS for owned in dataset.owns]
    added = []
    for declared in declared_paths:
        root = output / declared
        found = [root] if root.is_file() else sorted(f for f in root.rglob("*") if f.is_file())
        for path in found:
            rel = path.relative_to(output).as_posix()
            if rel not in files:
                added.append(rel)
            record(rel, path)

    manifest["files"] = dict(sorted(files.items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path, {"kept": len(files), "dropped": dropped, "added": sorted(added)}


def roots_overlap(source: Path, output: Path) -> str | None:
    """返回这两个根目录不能同时使用的原因；若可同时使用则返回 None。

    fixture 根目录和生产数据根目录必须是不同的目录树。使用 ``--clean`` 时，两个参数相同会在构建读取前删除生产张量和 13F 产物；
    不使用该选项时，复制操作会让文件复制到自身。无论哪种情况，目录互相嵌套都会在下一层产生同样的风险。
    """
    if source == output:
        return f"--source and --output are the same directory: {source}"
    if output in source.parents:
        return f"--output {output} contains --source {source}"
    if source in output.parents:
        return f"--output {output} is inside --source {source}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Production data root to subsample from (e.g. ~/Dropbox/ml4t/data). "
        "Required unless --reconcile-manifest, which reads no production data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fixture data root to write (the test-data repo's data/ directory)",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS_BY_NAME),
        help="Build only this dataset; repeatable. Default: all.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove each selected dataset's output directory before writing it",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report the plan, write nothing")
    parser.add_argument(
        "--reconcile-manifest",
        action="store_true",
        help=(
            "Rewrite data/manifest.json from the declarations and the files on disk, "
            "building nothing. --source is not read."
        ),
    )
    args = parser.parse_args()

    if args.reconcile_manifest:
        if args.dry_run:
            parser.error("--dry-run and --reconcile-manifest are mutually exclusive")
        output = args.output.expanduser().resolve()
        manifest_path, report = reconcile_manifest(output)
        print(f"Manifest: {manifest_path}")
        print(f"  subsets: {', '.join(sorted(declared_subsets()))}")
        print(
            f"  files: {report['kept']} recorded, {len(report['dropped'])} dropped as "
            f"not on disk, {len(report['added'])} added from a declared path"
        )
        for rel in report["dropped"]:
            print(f"  dropped, not on disk: {rel}")
        return 0

    if args.source is None:
        parser.error("--source is required unless --reconcile-manifest is given")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"--source is not a directory: {source}")
    if overlap := roots_overlap(source, output):
        parser.error(overlap)

    selected = [DATASETS_BY_NAME[name] for name in (args.dataset or sorted(DATASETS_BY_NAME))]

    print("=== ML4T test-data subsampler ===")
    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Datasets: {', '.join(d.name for d in selected)}")
    print()

    if args.dry_run:
        for dataset in selected:
            print(f"  [dry-run] {dataset.name}: {dataset.description}")
        return 0

    output.mkdir(parents=True, exist_ok=True)
    built: dict[str, list[Path]] = {}
    for dataset in selected:
        print(f"  {dataset.name}: {dataset.description}")
        if args.clean:
            for owned in dataset.owns:
                target = output / owned
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
        built[dataset.name] = dataset.build(source, output)
        print()

    manifest_path = write_manifest(output, built)
    print(f"Manifest: {manifest_path}")
    total = sum(path.stat().st_size for paths in built.values() for path in paths)
    print(f"Wrote {sum(len(p) for p in built.values())} files, {total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

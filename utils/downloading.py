"""ML4T 数据下载脚本共用工具。

主要功能：
- 统一解析 ``--dry-run``、``--data-path``、``--force``、``--verbose`` 参数；
- 通过 ``utils.config`` 统一解析路径；
- 为数据下载脚本提供 YAML 配置辅助函数；
- 检查导入，并给出有帮助的错误信息；
- 统一输出格式；
- 原子写入文件；
- 输出下载汇总；
- 要求用户确认 DataBento 成本。
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def resolve_data_dir(cli_arg: Path | None = None) -> Path:
    """按统一优先级解析数据目录。

    优先级：
    1. CLI 参数，优先级最高；
    2. ``utils.config`` 提供的 ``ML4T_DATA_PATH`` 环境变量；
    3. ``<repo>/data``，作为默认值。
    """
    if cli_arg is not None:
        path = Path(cli_arg).expanduser().resolve()
        print(f"Using data path (CLI): {path}")
        return path

    try:
        from utils.config import ML4T_DATA_PATH

        print(f"Using data path (ML4T_DATA_PATH): {ML4T_DATA_PATH}")
        return ML4T_DATA_PATH
    except (ImportError, FileNotFoundError):
        pass

    env_dir = os.environ.get("ML4T_DATA_PATH")
    if env_dir:
        path = Path(env_dir).expanduser().resolve()
        print(f"Using data path (env): {path}")
        return path

    default_path = _repo_root / "data"
    print(f"Using data path (default): {default_path}")
    default_path.mkdir(parents=True, exist_ok=True)
    return default_path


# ---------------------------------------------------------------------------
# 环境变量
# ---------------------------------------------------------------------------


def load_dotenv(env_file: Path | None = None):
    """从 ``.env`` 文件加载环境变量。"""
    if env_file is None:
        env_file = _repo_root / ".env"

    if not env_file.exists():
        return

    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if value and not os.getenv(key):
                os.environ[key] = value


def require_env(var: str, hint: str | None = None) -> str:
    """读取必需环境变量；缺失时输出说明并退出。"""
    value = os.getenv(var)
    if not value:
        print(f"ERROR: {var} not set")
        if hint:
            print(f"       {hint}")
        print(f"       Add to .env file: {var}=your-value")
        sys.exit(1)
    assert value is not None
    return value


def check_import(module: str, install_hint: str):
    """检查模块能否导入；失败时输出说明并退出。"""
    try:
        __import__(module)
    except ImportError as e:
        print(f"ERROR: {module} not available")
        print(f"       Run: {install_hint}")
        print(f"       ({e})")
        sys.exit(1)


# ---------------------------------------------------------------------------
# YAML 配置辅助函数，源自 book_config
# ---------------------------------------------------------------------------


def load_section(config_path: str | Path, section: str) -> dict[str, Any]:
    """从配置文件加载 YAML 顶层配置段。"""
    import yaml

    path = Path(config_path).expanduser()
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return raw.get(section, {})


def resolve_storage_path(data_root: Path, configured_path: str | None, fallback: str) -> Path:
    """相对于当前 ML4T 数据根目录解析存储路径。"""
    raw_path = configured_path or fallback
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else data_root / path


def flatten_group_values(groups: dict[str, Any], values_key: str) -> list[str]:
    """将 symbols、pairs 等分组配置值展平为保持顺序的唯一值列表。"""
    values: list[str] = []
    seen: set[str] = set()

    for group in groups.values():
        if not isinstance(group, dict):
            continue
        for value in group.get(values_key, []):
            if value not in seen:
                values.append(value)
                seen.add(value)

    return values


def save_dataset_profile(
    df,
    data_path: str | Path,
    *,
    source: str,
    timestamp_col: str = "timestamp",
    symbol_col: str | None = "symbol",
) -> Path:
    """生成数据集概况，并保存到数据文件旁。"""
    from ml4t.data.storage.data_profile import generate_profile, get_profile_path, save_profile

    path = Path(data_path)
    profile = generate_profile(
        df, source=source, timestamp_col=timestamp_col, symbol_col=symbol_col
    )
    profile_path = get_profile_path(path)
    save_profile(profile, profile_path)
    return profile_path


# ---------------------------------------------------------------------------
# DataBento
# ---------------------------------------------------------------------------


def patch_databento_symbology():
    """修补 databento 0.72.0 中 insert_metadata 要求 ``asset`` 键的问题。"""
    try:
        import databento.common.symbology as sym
    except ImportError:
        return

    if getattr(sym.InstrumentMap.insert_metadata, "_ml4t_patched", False):
        return

    _orig = sym.InstrumentMap.insert_metadata

    def _patched(self, metadata):
        mappings = metadata.mappings
        if mappings:
            for _symbol_in, entries in mappings.items():
                for entry in entries:
                    if "asset" not in entry and "symbol" in entry:
                        entry["asset"] = entry["symbol"]

        class _PatchedMeta:
            """返回修正后映射的轻量包装器。"""

            def __init__(self, orig, fixed_mappings):
                self._orig = orig
                self._fixed = fixed_mappings

            @property
            def mappings(self):
                return self._fixed

            def __getattr__(self, name):
                return getattr(self._orig, name)

        return _orig(self, _PatchedMeta(metadata, mappings))

    _patched._ml4t_patched = True
    sym.InstrumentMap.insert_metadata = _patched


DATABENTO_WARNING = """
================================================================================
                    DATABENTO API - PAID SERVICE WARNING
================================================================================

This download uses the DataBento API which is a PAID service.

IMPORTANT INFORMATION:
  - DataBento requires registration with a credit card on file
  - As of February 2026, DataBento offers a $125 sign-up credit for new accounts
  - This credit is sufficient to cover the ML4T book datasets:
    * CME Futures (continuous contracts): ~$75
    * MBO Tick Data (3 symbols, 10 days): ~$10-15

WARNINGS:
  - If you have already used your sign-up credit on other downloads,
    this download WILL BE CHARGED to your credit card
  - DataBento may change or remove the sign-up credit at any time
  - Cost estimates are approximate; actual costs may vary
  - YOU are responsible for managing your DataBento account and costs

ESTIMATED COST FOR THIS DOWNLOAD: ${estimated_cost:.2f}

================================================================================
"""


def databento_acknowledge(estimated_cost: float, force: bool = False) -> bool:
    """显示 DataBento 成本警告，并要求显式确认。"""
    print(DATABENTO_WARNING.format(estimated_cost=estimated_cost))

    if force:
        print("--force flag set: Proceeding without interactive confirmation.")
        print("By using --force, you acknowledge the above warnings.")
        return True

    print("To proceed with this download, type exactly: I UNDERSTAND")
    print("To cancel, press Ctrl+C or type anything else.")
    print()

    try:
        response = input("Your response: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nDownload cancelled.")
        return False

    if response == "I UNDERSTAND":
        print("\nAcknowledgment received. Proceeding with download...")
        return True
    else:
        print(f"\nResponse '{response}' does not match 'I UNDERSTAND'.")
        print("Download cancelled for your protection.")
        return False


def databento_estimate_only_notice(estimated_cost: float) -> None:
    """只输出成本估算，不询问是否下载。"""
    print("\n" + "=" * 70)
    print("DATABENTO COST ESTIMATE (No download - estimate only)")
    print("=" * 70)
    print(f"\n  Estimated cost: ${estimated_cost:.2f}")
    print()
    print("  Note: As of Feb 2026, new DataBento accounts receive $125 credit.")
    print("        If your credit is exhausted, this amount will be charged.")
    print()
    print("  To proceed with download, run without --estimate-only flag.")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# 输出格式
# ---------------------------------------------------------------------------


def print_section(title: str, char: str = "=", width: int = 60):
    """输出格式化的分段标题。"""
    print("\n" + char * width)
    print(title)
    print(char * width)


def atomic_write_parquet(df, path: Path):
    """通过原子重命名将 Polars DataFrame 写入 parquet。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_file = path.parent / f".{path.name}.tmp"

    try:
        df.write_parquet(tmp_file)
        tmp_file.replace(path)
    except Exception as e:
        if tmp_file.exists():
            tmp_file.unlink()
        raise e


def get_repo_root() -> Path:
    """返回仓库根目录。"""
    return _repo_root


def create_base_parser(description: str) -> argparse.ArgumentParser:
    """创建带 ML4T 标准下载参数的参数解析器。"""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )
    return parser


def print_download_summary(stats: dict, dry_run: bool = False) -> None:
    """输出标准化下载汇总。"""
    prefix = "[DRY RUN] " if dry_run else ""
    print_section(f"{prefix}SUMMARY")
    for key, value in stats.items():
        display_key = key.replace("_", " ").title()
        if isinstance(value, int) and value > 1000:
            print(f"  {display_key}: {value:,}")
        elif isinstance(value, float):
            print(f"  {display_key}: {value:.2f}")
        else:
            print(f"  {display_key}: {value}")


def print_dry_run_notice() -> None:
    """输出当前为试运行的提示。"""
    print("\n" + "=" * 60)
    print("DRY RUN - No data will be downloaded")
    print("Remove --dry-run to actually download")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# 日频增量更新
# ---------------------------------------------------------------------------


def last_complete_daily_bar(
    now: dt.datetime | None = None,
    exchange_tz: str = "America/New_York",
) -> dt.date:
    """日频获取应向供应商请求的最新日期。

    正在进行的交易时段，其日 K 线尚未形成。Yahoo 会将交易所当前日期发布为一行，
    其中成交量仍在累积，open/high/low/close 为空；ml4t-data 的数据提供方会拒绝价格为空的 K 线::

        DataValidationError: yahoo: Column 'open' contains 1 null values

    因此，值得请求的最新日期是交易所当前日期的前一天。这里使用交易所时间，而非 UTC：
    纽约时间 22:00 时，UTC 日期已经是次日，基于 UTC 推导的边界仍会请求刚刚结束的交易时段。
    若该日期是周末或节假日，供应商会返回它之前的最后一个交易时段，边界仍相同。

    这只是起点，并非保证，因此 :func:`update_through_last_complete_bar`
    会从这里向前回退，而不是直接相信这个日期。
    占位行通常在收盘几小时后变为有效数据：公开仓库的 `ch02-03` 任务，
    在 23:55Z 至 02:21Z 之间启动的运行失败，而从 2026-09-02 的 02:53Z 起通过。
    但并非总是如此：Yahoo 的 AAPL 2026-09-03 日 K 线，直到次日 04:20Z、
    即收盘八个半小时后，仍为 `NaN, NaN, NaN, NaN, 37197362`。
    没有日历规则能区分这两种情况。
    """
    from zoneinfo import ZoneInfo

    now = now or dt.datetime.now(dt.UTC)
    return now.astimezone(ZoneInfo(exchange_tz)).date() - dt.timedelta(days=1)


def _rejected_as_incomplete(error: BaseException) -> bool:
    """判断提供方是拒绝了数据窗口，还是未能访问到数据。

    `FetchManager.fetch_raw` 会将提供方错误重新抛出为普通 `Exception`，
    并附带原始异常，因此说明*原因*的异常类位于 `__cause__`。
    网络或标的错误不是请求更短窗口的理由。
    """
    try:
        from ml4t.data.core.exceptions import DataValidationError
    except ImportError:  # pragma: no cover - 此处必须依赖 ml4t-data
        return False
    return isinstance(error.__cause__ or error, DataValidationError)


# 放弃并重新抛出异常前，最多向前回退多少天。五天覆盖一个长周末再加一天假期；
# 若供应商滞后更久，调用方不应掩盖这种数据问题。
MAX_RETREAT_DAYS = 5


def update_through_last_complete_bar(
    manager: Any,
    storage: Any,
    symbol: str,
    *,
    provider: str,
    lookback_days: int = 7,
    asset_class: str = "equities",
    frequency: str = "daily",
    through: dt.date | None = None,
    max_retreat_days: int = MAX_RETREAT_DAYS,
) -> int:
    """将最后一根已保存 K 线之后的所有 K 线合并到存储中，返回行数。

    这与 ``DataManager.update()`` 执行的增量更新相同，但有一个决定能否运行的区别：
    ``update()`` 获取到 ``datetime.now(UTC)``，
    因而总会请求尚在进行的交易时段，遭到提供方拒绝。

    窗口终点靠查找，而非计算。它从 :func:`last_complete_daily_bar` 开始，
    只要提供方因数据不完整而拒绝该窗口，就逐日向前回退，最终获取到供应商实际发布的最新 K 线。
    日历规则无法完成这件事：占位行通常在收盘几小时后变为有效值，有时却始终不变，
    仅看日期无法区分。

    若错误并非提供方拒绝数据，例如网络失败或未知标的，就立即抛出；
    尝试全部候选窗口后仍被拒绝，也会抛出。
    回退不会进入无法扩展已存面板的窗口，
    否则供应商在窗口*内部*提供的错误行会被跳过，而非报告。

    重叠的 ``lookback_days`` 天会重新获取，并按 ``timestamp`` 去重，
    因此供应商在首次保存后修订的 K 线会替换旧行，而非重复添加。
    """
    import polars as pl

    key = f"{asset_class}/{frequency}/{symbol}"
    stored = storage.read(key).collect()
    if stored.is_empty():
        raise ValueError(f"No stored data for {key}; load it before updating")

    latest_stored = stored["timestamp"].max()
    last_stored = latest_stored.date()
    start = last_stored - dt.timedelta(days=lookback_days)
    newest = through or last_complete_daily_bar()

    if newest <= last_stored:
        return stored.height

    fresh = None
    refusal: BaseException | None = None
    for step in range(max_retreat_days + 1):
        end = newest - dt.timedelta(days=step)
        # 无法再新增 K 线时就停止回退。否则，回退会越过窗口*内部*的无效行，
        # 而它本来只应处理尾部无效行：较短窗口通过校验，却没有合并任何新增数据，
        # 还会写入宣称面板已更新的元数据。无法扩展已有数据的窗口不能解决数据被拒绝的问题，
        # 因此应保留该拒绝结果。
        if end <= last_stored:
            break
        try:
            fresh = manager.fetch(symbol, start.isoformat(), end.isoformat(), provider=provider)
            break
        except Exception as error:
            if not _rejected_as_incomplete(error):
                raise
            refusal = refusal or error

    if fresh is None:
        if refusal is not None:
            raise refusal
        return stored.height

    # 日期边界不能证明较短窗口包含新 K 线。若存储止于周五，周一有错误行，
    # 周日这个候选终点虽晚于最后保存日期，仍不会返回周五之后的数据，
    # 回退便可能越过错误行并报告成功。只有窗口实际返回的内容才能判断，
    # 而且这一检查只针对通过回退到达的窗口：若未发生拒绝，
    # 没有新时间戳的获取结果仍可能包含对已存数据的修订。
    extends = not fresh.is_empty() and fresh["timestamp"].max() > latest_stored
    if refusal is not None and not extends:
        raise refusal

    merged = (
        pl.concat([stored, fresh.select(stored.columns)], how="vertical")
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    if merged.equals(stored.sort("timestamp")):
        return stored.height
    first, last = merged["timestamp"].min(), merged["timestamp"].max()
    updated_at = dt.datetime.now(dt.UTC)
    # 与 ml4t-data 自身的 `update_manager._write_updated` 写入的区块逐字段一致。
    # `preserve_metadata=True` 保留加载区块的其余内容，因此这里遗漏的字段仍会描述首次加载：
    # `18_data_management` 打印 `last_updated`，`BulkManager.get_stale_symbols` 则读取嵌套的
    # `attributes.last_update`，并将缺少该值的标的视为过时。
    # 传入 `last_updated=None` 清除继承值，使读者获得本次存储提交新生成的 UTC 时间戳。
    storage.write(
        merged,
        key,
        metadata={
            "start_date": first,
            "end_date": last,
            "last_updated": None,
            "data_range": {"start": str(first), "end": str(last)},
            "attributes": {"last_update": updated_at.astimezone().replace(tzinfo=None).isoformat()},
        },
        preserve_metadata=True,
    )
    return merged.height

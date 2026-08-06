"""ML4T 数据下载脚本共用工具。

主要功能：
- 统一解析 ``--dry-run``、``--data-path``、``--force``、``--verbose`` 参数；
- 通过 ``utils.config`` 统一解析路径；
- 为数据下载脚本提供 YAML 配置辅助函数；
- 检查 import，并给出可操作的错误信息；
- 统一输出格式；
- 原子写入文件；
- 输出下载汇总；
- 要求用户确认 DataBento 成本。
"""

from __future__ import annotations

import argparse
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

    with open(env_file) as f:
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
    with open(path) as f:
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
    """生成数据集 profile，并保存到数据文件旁。"""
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
            """返回修正后映射的轻量 wrapper。"""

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
    """将 Polars DataFrame 原子写入 parquet。"""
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
    """创建带 ML4T 标准下载参数的 argument parser。"""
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
    """输出当前为 dry run 的提示。"""
    print("\n" + "=" * 60)
    print("DRY RUN - No data will be downloaded")
    print("Remove --dry-run to actually download")
    print("=" * 60 + "\n")

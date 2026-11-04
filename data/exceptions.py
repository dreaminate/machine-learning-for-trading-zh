"""ML4T 数据基础设施的自定义异常。

数据缺失或不可用时，提供清晰、可据以处理的错误信息。
所有异常都会将读者引导到对应文档。
"""

import os
from pathlib import Path

_DATA_ROOT_VARIABLE = "ML4T_DATA_PATH"


def _dotenv_data_path(repo_root: Path) -> str | None:
    """返回 .env 中设置的数据路径；未设置时返回 None。"""
    env_file = repo_root / ".env"
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(f"{_DATA_ROOT_VARIABLE}="):
            return stripped.split("=", 1)[1].strip().strip("\"'")
    return None


def _resolved_data_root() -> tuple[Path, str] | None:
    """返回各加载函数读取的数据根目录及其来源。

    `utils.config` 只解析一次根目录，依次检查环境变量、.env 和仓库自身的 `data/`。
    报告最终采用了哪个来源，才能区分“尚未下载数据”和“当前指向的目录不含数据”；
    这两种情况需要读者采取不同操作。
    """
    try:
        from utils.config import ML4T_DATA_PATH, REPO_ROOT
    except Exception:
        return None

    root = Path(ML4T_DATA_PATH)
    # utils.config 会把 .env 加载到环境变量中，因此变量已设置并不能说明它来自哪里。
    # 与 .env 比较才能区分。
    from_dotenv = _dotenv_data_path(Path(REPO_ROOT))
    if os.environ.get(_DATA_ROOT_VARIABLE) is None:
        return root, (
            f"{_DATA_ROOT_VARIABLE} is not set, so it defaults to the repository's own "
            f"data/ directory."
        )
    if from_dotenv is not None and Path(from_dotenv).expanduser() == root:
        return root, f"Set by {_DATA_ROOT_VARIABLE} in .env."
    return root, f"Set by the {_DATA_ROOT_VARIABLE} environment variable."


class DataNotFoundError(FileNotFoundError):
    """找不到必需数据集时抛出。

    异常信息包含获取缺失数据的明确步骤。

    参数：
        dataset_name: 便于阅读的数据集名称，例如 ``"ETF Universe"``。
        path: 预期数据路径。
        download_script: 下载脚本名称，例如 ``"yfinance_etfs.py"``。
        requires_api_key: 如适用，所需 API 密钥的名称。
        instructions: 自定义多行说明，会覆盖 download_script 模板。
        download_url: 托管下载 URL，例如 AlgoSeek S3 存储桶。
        derivation_notebook: 派生该数据集的 Notebook 路径或不含扩展名的文件名，供读者跟随计算。
        readme: 包含完整下载说明的数据集本地 README 仓库相对路径，例如
            ``"data/equities/fundamentals/README.md"``；未设置时回退到
            ``"data/README.md"``。

    示例：
        >>> raise DataNotFoundError(
        ...     dataset_name="ETF Universe",
        ...     path=Path("/data/etfs/market/etf_universe.parquet"),
        ...     download_script="yfinance_etfs.py"
        ... )
    """

    def __init__(
        self,
        dataset_name: str,
        path: Path | str,
        download_script: str | None = None,
        requires_api_key: str | None = None,
        instructions: str | None = None,
        download_url: str | None = None,
        derivation_notebook: str | None = None,
        readme: str | None = None,
    ):
        self.dataset_name = dataset_name
        self.path = Path(path)
        self.download_script = download_script
        self.requires_api_key = requires_api_key
        self.instructions = instructions
        self.download_url = download_url
        self.derivation_notebook = derivation_notebook
        self.readme = readme

        message = self._build_message()
        super().__init__(message)

    def _data_root_lines(self) -> list[str]:
        """指出解析预期文件位置时使用的数据根目录。

        如果缺少这项信息，数据位于其他磁盘上的读者会被要求重新下载，
        而错误信息中却没有指出哪个变量可以指向已有副本。
        """
        resolved = _resolved_data_root()
        if resolved is None:
            return []
        root, source = resolved
        try:
            if not self.path.is_relative_to(root):
                return []
        except (OSError, ValueError):
            return []
        return [
            f"Data root: {root}",
            f"  {source}",
            f"  If you already have this data elsewhere, point {_DATA_ROOT_VARIABLE} at",
            "  that directory - export it, or set it in .env - rather than downloading",
            "  it again.",
            "",
        ]

    def _build_message(self) -> str:
        lines = [
            "",
            "=" * 70,
            f"DATA NOT FOUND: {self.dataset_name}",
            "=" * 70,
            "",
            f"Expected location: {self.path}",
            "",
            *self._data_root_lines(),
        ]

        if self.instructions:
            lines.extend([self.instructions, ""])
        elif self.download_url:
            lines.extend(
                [
                    "Download from:",
                    f"  {self.download_url}",
                    "",
                    f"Extract to: {self.path.parent}",
                    "",
                ]
            )
        elif self.download_script:
            lines.extend(
                [
                    "To download this dataset (from repo root):",
                    f"  uv run python {self.download_script}",
                    "",
                ]
            )

        if self.derivation_notebook:
            lines.extend(
                [
                    f"How this dataset is built: {self.derivation_notebook}",
                    "",
                ]
            )

        if self.requires_api_key:
            lines.extend(
                [
                    f"Note: Requires {self.requires_api_key} in .env file",
                    "",
                ]
            )

        readme_path = self.readme or "data/README.md"
        lines.extend(
            [
                f"For complete instructions, see: {readme_path}",
                "=" * 70,
            ]
        )

        return "\n".join(lines)


class DownloadError(RuntimeError):
    """数据下载失败时抛出。

    下载脚本使用该异常给出明确失败信息，避免以空数据或不完整数据静默成功。

    参数：
        dataset_name: 便于阅读的数据集名称。
        reason: 下载失败原因。
        suggestion: 可选解决建议。
    """

    def __init__(
        self,
        dataset_name: str,
        reason: str,
        suggestion: str | None = None,
    ):
        self.dataset_name = dataset_name
        self.reason = reason
        self.suggestion = suggestion

        message = self._build_message()
        super().__init__(message)

    def _build_message(self) -> str:
        lines = [
            "",
            "=" * 70,
            f"DOWNLOAD FAILED: {self.dataset_name}",
            "=" * 70,
            "",
            f"Reason: {self.reason}",
            "",
        ]

        if self.suggestion:
            lines.extend(
                [
                    f"Suggestion: {self.suggestion}",
                    "",
                ]
            )

        lines.extend(
            [
                "For help, see: data/README.md",
                "=" * 70,
            ]
        )

        return "\n".join(lines)


class MissingDependencyError(ImportError):
    """未安装必需依赖时抛出。

    异常信息包含明确安装步骤。

    参数：
        package: 缺失软件包名称。
        install_command: 安装命令。
        purpose: 该软件包的用途。
    """

    def __init__(
        self,
        package: str,
        install_command: str | None = None,
        purpose: str | None = None,
    ):
        self.package = package
        self.install_command = install_command or f"pip install {package}"
        self.purpose = purpose

        message = self._build_message()
        super().__init__(message)

    def _build_message(self) -> str:
        lines = [
            "",
            f"Missing dependency: {self.package}",
        ]

        if self.purpose:
            lines.append(f"Required for: {self.purpose}")

        lines.extend(
            [
                "",
                f"Install with: {self.install_command}",
            ]
        )

        return "\n".join(lines)

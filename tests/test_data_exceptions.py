"""测试 ``data/exceptions.py`` 的公共契约。

``data/`` 下各 loader 会以特定关键字参数组合抛出 ``DataNotFoundError``，包括
``download_script``、``instructions``、``download_url`` 与 ``readme``。以下测试
固定消息结构，防止重排 ``_build_message`` 时静默丢失面向读者的下载说明。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from data.exceptions import DataNotFoundError, DownloadError, MissingDependencyError


def test_data_not_found_with_download_script_shows_command() -> None:
    err = DataNotFoundError(
        dataset_name="ETF Universe",
        path=Path("/data/etfs/market/etf_universe.parquet"),
        download_script="data/etfs/market/download.py",
    )
    msg = str(err)

    assert "DATA NOT FOUND: ETF Universe" in msg
    assert "/data/etfs/market/etf_universe.parquet" in msg
    assert "uv run python data/etfs/market/download.py" in msg
    assert "data/README.md" in msg  # 默认 README 回退


def test_data_not_found_with_custom_readme_overrides_default() -> None:
    err = DataNotFoundError(
        dataset_name="SEC Filings",
        path=Path("/data/equities/fundamentals/"),
        download_script="data/equities/fundamentals/filings_download.py",
        readme="data/equities/fundamentals/README.md",
    )
    msg = str(err)

    assert "data/equities/fundamentals/README.md" in msg
    # 设置自定义 README 后，不应再出现默认 README
    assert msg.count("README.md") == 1


def test_data_not_found_with_download_url_prefers_url_over_script() -> None:
    err = DataNotFoundError(
        dataset_name="AlgoSeek Options",
        path=Path("/data/options/sp500_options.parquet"),
        download_url="https://example.com/algoseek.zip",
        download_script="data/ignored/download.py",  # 应被忽略
        requires_api_key="ALGOSEEK_KEY",
    )
    msg = str(err)

    assert "https://example.com/algoseek.zip" in msg
    # elif 分支中 download_url 的优先级高于 download_script
    assert "uv run python data/ignored/download.py" not in msg
    assert "Extract to:" in msg
    assert "ALGOSEEK_KEY" in msg


def test_data_not_found_with_instructions_overrides_other_branches() -> None:
    err = DataNotFoundError(
        dataset_name="Derived Daily Bars",
        path=Path("/data/futures/market/continuous/daily/continuous_daily.parquet"),
        instructions="Run: python 02/05_futures_session_aggregation.py",
        download_script="should_not_appear.py",
    )
    msg = str(err)

    assert "02/05_futures_session_aggregation.py" in msg
    assert "should_not_appear.py" not in msg


def test_data_not_found_with_derivation_notebook_adds_pointer() -> None:
    err = DataNotFoundError(
        dataset_name="Derived Label",
        path=Path("/data/labels/fwd_ret_5d.parquet"),
        derivation_notebook="07_defining_the_learning_task/03_label_methods.py",
    )
    msg = str(err)

    assert "How this dataset is built" in msg
    assert "07_defining_the_learning_task/03_label_methods.py" in msg


def test_data_not_found_is_filenotfounderror() -> None:
    """调用方会统一捕获 ``FileNotFoundError``，因此固定该继承关系。"""
    err = DataNotFoundError(
        dataset_name="x",
        path=Path("/tmp/x"),
        download_script="x.py",
    )

    assert isinstance(err, FileNotFoundError)
    with pytest.raises(FileNotFoundError):
        raise err


def test_data_not_found_accepts_str_path() -> None:
    """部分调用方传入字符串路径，异常类必须将其标准化为 ``Path``。"""
    err = DataNotFoundError(
        dataset_name="x",
        path="/tmp/string_path.parquet",
        download_script="x.py",
    )

    assert isinstance(err.path, Path)
    assert "/tmp/string_path.parquet" in str(err)


def test_download_error_includes_reason_and_suggestion() -> None:
    err = DownloadError(
        dataset_name="Crypto Perps",
        reason="API returned 429",
        suggestion="Retry after backoff or check rate limits",
    )
    msg = str(err)

    assert "DOWNLOAD FAILED: Crypto Perps" in msg
    assert "API returned 429" in msg
    assert "Retry after backoff" in msg


def test_download_error_without_suggestion_still_valid() -> None:
    err = DownloadError(dataset_name="x", reason="unknown")
    msg = str(err)

    assert "DOWNLOAD FAILED: x" in msg
    assert "Suggestion:" not in msg


def test_download_error_is_runtime_error() -> None:
    err = DownloadError(dataset_name="x", reason="y")
    assert isinstance(err, RuntimeError)


def test_missing_dependency_error_defaults_install_command() -> None:
    err = MissingDependencyError(package="edgartools")
    msg = str(err)

    assert "edgartools" in msg
    assert "pip install edgartools" in msg


def test_missing_dependency_error_custom_install_and_purpose() -> None:
    err = MissingDependencyError(
        package="torch",
        install_command="uv sync --extra gpu",
        purpose="LSTM training in Ch13",
    )
    msg = str(err)

    assert "torch" in msg
    assert "uv sync --extra gpu" in msg
    assert "LSTM training in Ch13" in msg


def test_missing_dependency_is_import_error() -> None:
    """调用方通过捕获 ``ImportError`` 对可选后端进行门控。"""
    err = MissingDependencyError(package="x")
    assert isinstance(err, ImportError)


class TestDataRootProvenance:
    """The message must say which data root it looked under, and which of the three
    sources set it. Without that, a reader whose data sits on another drive is told to
    download 36G they already have, and nothing names the variable that would fix it.
    """

    @staticmethod
    def _error_under(root: Path) -> str:
        return str(
            DataNotFoundError(
                dataset_name="ETF Universe",
                path=root / "etfs" / "market" / "etf_universe.parquet",
                download_script="data/etfs/market/download.py",
            )
        )

    def test_environment_variable_is_named_as_the_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("utils.config.ML4T_DATA_PATH", tmp_path)
        monkeypatch.setattr("utils.config.REPO_ROOT", tmp_path / "repo")
        monkeypatch.setenv("ML4T_DATA_PATH", str(tmp_path))

        msg = self._error_under(tmp_path)

        assert f"Data root: {tmp_path}" in msg
        assert "Set by the ML4T_DATA_PATH environment variable." in msg

    def test_dotenv_is_distinguished_from_the_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """utils.config loads .env into the environment, so a set variable alone does
        not say which source won."""
        repo = tmp_path / "repo"
        repo.mkdir()
        data_root = tmp_path / "elsewhere"
        (repo / ".env").write_text(f"ML4T_DATA_PATH={data_root}\n", encoding="utf-8")

        monkeypatch.setattr("utils.config.ML4T_DATA_PATH", data_root)
        monkeypatch.setattr("utils.config.REPO_ROOT", repo)
        monkeypatch.setenv("ML4T_DATA_PATH", str(data_root))

        assert "Set by ML4T_DATA_PATH in .env." in self._error_under(data_root)

    def test_unset_variable_says_the_root_is_the_repository_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wave-1 worktree state: data/ exists, holds no payload, nothing set."""
        repo = tmp_path / "repo"
        repo.mkdir()
        data_root = repo / "data"

        monkeypatch.setattr("utils.config.ML4T_DATA_PATH", data_root)
        monkeypatch.setattr("utils.config.REPO_ROOT", repo)
        monkeypatch.delenv("ML4T_DATA_PATH", raising=False)

        msg = self._error_under(data_root)

        assert "ML4T_DATA_PATH is not set" in msg
        assert "the repository's own data/ directory" in msg
        assert "point ML4T_DATA_PATH at" in msg

    def test_a_path_outside_the_data_root_gets_no_root_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Naming a root the missing file does not live under would mislead."""
        monkeypatch.setattr("utils.config.ML4T_DATA_PATH", tmp_path / "root")
        monkeypatch.setattr("utils.config.REPO_ROOT", tmp_path / "repo")
        monkeypatch.setenv("ML4T_DATA_PATH", str(tmp_path / "root"))

        msg = self._error_under(tmp_path / "somewhere-else")

        assert "Data root:" not in msg

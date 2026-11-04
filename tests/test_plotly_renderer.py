"""Plotly 的默认渲染器不得依赖 Chrome。

这是 #432 的回归门控。`utils` 此前硬编码使用 `plotly_mimetype+png`；其中 `png` 会调用 kaleido，而 kaleido v1 又会调用其未内置的 Chrome；Docker 镜像不包含 Chrome。因此，所有生成图形的笔记本中的 `fig.show()` 都会因 ChromeNotFoundError 而失败。

该探测逻辑有意将*任何*失败都视为“没有 Chrome”，因为这段代码会在 `import utils` 时运行，不得因此导致导入失败。这些测试会注入假的 `choreographer`，而不依赖运行环境实际安装的内容。
"""

from __future__ import annotations

import sys
import types
from importlib.metadata import PackageNotFoundError

import pytest

from utils import _default_plotly_renderer

WITH_PNG = "plotly_mimetype+png"
WITHOUT_PNG = "plotly_mimetype"


@pytest.fixture
def fake_choreographer(monkeypatch):
    """安装一个替代用的 `choreographer.browsers.chromium`，并指定其返回结果。"""

    def install(find_browser):
        chromium = types.ModuleType("choreographer.browsers.chromium")
        chromium.Chromium = type("Chromium", (), {"find_browser": staticmethod(find_browser)})

        browsers = types.ModuleType("choreographer.browsers")
        browsers.chromium = chromium
        root = types.ModuleType("choreographer")
        root.browsers = browsers

        for name, module in {
            "choreographer": root,
            "choreographer.browsers": browsers,
            "choreographer.browsers.chromium": chromium,
        }.items():
            monkeypatch.setitem(sys.modules, name, module)

    return install


@pytest.fixture
def fake_kaleido(monkeypatch):
    """无论运行环境安装了哪个版本，都返回指定的 kaleido 版本。

    kaleido 版本决定是否运行 Chrome 探测，因此相关测试必须固定版本：test-unit 没有安装 kaleido，若不固定，版本查询会提前结束，根本不会调用模拟浏览器。
    """

    def install(version):
        def _version(name):
            if name == "kaleido":
                if version is None:
                    raise PackageNotFoundError(name)
                return version
            raise AssertionError(f"unexpected metadata lookup: {name}")

        monkeypatch.setattr("importlib.metadata.version", _version)

    return install


@pytest.fixture(autouse=True)
def _kaleido_v1(fake_kaleido):
    """将每项测试的默认 kaleido 版本设为 1.x，即本测试所覆盖探测逻辑对应的版本。"""
    fake_kaleido("1.3.0")


def test_png_requested_without_a_browser_on_kaleido_0x(fake_kaleido, fake_choreographer):
    """kaleido 0.x 自带 Chromium，因此系统未安装 Chrome 并不重要。

    py312 容器中的探测未找到 Chrome，因此 PNG 输出被移除；但 `fig.to_image()` 在该容器中始终可以正常工作。
    """
    fake_kaleido("0.2.1")
    fake_choreographer(lambda **_: None)
    assert _default_plotly_renderer() == WITH_PNG


def test_png_dropped_when_kaleido_is_absent(fake_kaleido):
    """未安装 kaleido 就无法请求 PNG 输出，无论系统安装了哪种浏览器。"""
    fake_kaleido(None)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_requested_when_chrome_is_found(fake_choreographer):
    fake_choreographer(lambda **_: "/usr/bin/google-chrome")
    assert _default_plotly_renderer() == WITH_PNG


def test_png_dropped_when_chrome_is_absent(fake_choreographer):
    """Docker 场景：已安装 kaleido，但未安装 Chrome。"""
    fake_choreographer(lambda **_: None)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_dropped_when_the_probe_raises(fake_choreographer):
    """choreographer API 发生变化时，应平稳降级，而不是导致 `import utils` 失败。"""

    def explode(**_):
        raise RuntimeError("choreographer changed its API")

    fake_choreographer(explode)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_dropped_when_choreographer_is_missing(monkeypatch):
    """Plotly 环境未安装 kaleido：探测函数中的导入会直接失败。"""
    for name in list(sys.modules):
        if name == "choreographer" or name.startswith("choreographer."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "choreographer", None)

    assert _default_plotly_renderer() == WITHOUT_PNG


def test_env_var_still_wins(monkeypatch):
    """CI 和 papermill 会通过 `PLOTLY_RENDERER=json` 强制使用无头渲染器。"""
    import importlib

    import plotly.io as pio

    monkeypatch.setenv("PLOTLY_RENDERER", "json")
    pio.renderers.default = "browser"

    import utils

    importlib.reload(utils)

    assert pio.renderers.default == "browser", (
        "utils must leave the renderer alone when PLOTLY_RENDERER is set, "
        "so the env var chosen by CI/papermill survives"
    )

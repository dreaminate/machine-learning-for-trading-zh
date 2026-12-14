"""`sitecustomize` makes UTF-8 the default for text files wherever the locale would not.

`open()`, `Path.open()`, `Path.read_text()` and `Path.write_text()` decode with the system
locale when no `encoding` is passed - `cp1252` on a default Windows install. The translated
`.env.example` and dataset `config.yaml` files carry Chinese comments, so `data/download_all.py`
stopped with `UnicodeDecodeError` on the first one in the Reader install walk.

The default is set once at interpreter startup rather than at each call site: the sites run
into the hundreds across runtime modules, tests and fifty-odd stamped notebooks, a stamped
notebook has to be executed again before it may change, and the site that finally stopped the
walk sits inside the installed `ml4t` library, which this repository cannot edit at all.

The subprocess checks are platform-independent: with locale coercion and UTF-8 mode switched
off, `LC_ALL=C` puts any POSIX interpreter on US-ASCII, which is the position a Windows
interpreter is in natively.
"""

from __future__ import annotations

import ast
import builtins
import io
import locale
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_sitecustomize_data_root import load_sitecustomize

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

_PRISTINE = (
    (builtins, "open", builtins.open),
    (io, "open", io.open),
    (pathlib.Path, "open", pathlib.Path.open),
    (pathlib.Path, "read_text", pathlib.Path.read_text),
    (pathlib.Path, "write_text", pathlib.Path.write_text),
    (subprocess.Popen, "__init__", subprocess.Popen.__init__),
)

sc = load_sitecustomize()

# A comment of the kind the translation put into `.env.example` and the dataset configs.
COMMENT = "# 数据根目录"

_NON_UTF8_ENV = {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}

# A raw string: it is written to a file and run as-is, so its own escapes have to survive.
_READ_AND_WRITE_WITH_THE_HOOK = r"""
import pathlib
import subprocess
import sys

config = pathlib.Path(sys.argv[1])
out = config.with_name("written.txt")
results = [
    open(config).readline().strip(),
    config.open().readline().strip(),
    config.read_text().splitlines()[0],
]
with open(out, "w") as handle:
    handle.write("写出")
results.append(out.read_bytes())
out.write_text("写出")
results.append(out.read_bytes())
results.append(open(config, "rb").read(3))
try:
    open(config, encoding="ascii").read()
    results.append("explicit encoding ignored")
except UnicodeDecodeError:
    results.append("explicit encoding honoured")
# The child also starts from a file: a command line cannot carry these characters here.
grandchild = pathlib.Path(__file__).with_name("grandchild.py")
grandchild.write_text(
    "import sys\nsys.stdout.reconfigure(encoding='utf-8')\nprint('子进程输出')\n",
    encoding="utf-8",
)
child = subprocess.run([sys.executable, str(grandchild)], capture_output=True, text=True)
results.append(child.stdout.strip())
print(ascii(results))
"""


def _flags(utf8_mode: bool) -> SimpleNamespace:
    """`sys.flags` with `utf8_mode` changed and every other flag left in place.

    pytest's own error reporting reads the other flags while a failing test is reported, so a
    namespace that holds only the one flag under test breaks the report of the failure.
    """
    kept = {name: getattr(sys.flags, name) for name in dir(sys.flags) if not name.startswith("_")}
    return SimpleNamespace(**{**kept, "utf8_mode": utf8_mode})


@pytest.fixture
def pristine(monkeypatch):
    """Start from the unwrapped built-ins, whether or not the hook already ran in this process."""
    for target, name, original in _PRISTINE:
        monkeypatch.setattr(target, name, original)


def _install(monkeypatch, *, encoding: str = "cp1252", utf8_mode: bool = False) -> None:
    """Run the hook as if this interpreter's locale were `encoding`, and undo it afterwards."""
    monkeypatch.setattr(sys, "flags", _flags(utf8_mode))
    monkeypatch.setattr(locale, "getencoding", lambda: encoding)
    sc._default_text_files_to_utf8()


def _run(
    script_dir: pathlib.Path, code: str, *args: str, hook: bool
) -> subprocess.CompletedProcess:
    # The code goes through a file, not `-c`: under `LC_ALL=C` on Linux an interpreter cannot
    # decode non-ASCII bytes on its command line at all, while a source file is always read as
    # UTF-8. The same holds for anything this script passes on a command line of its own.
    script = script_dir / "child.py"
    script.write_bytes(code.encode())
    # Without the hook the interpreter starts with `-S`, which skips `site` and therefore this
    # checkout's own `sitecustomize`. Started any other way, the fix would run first and the
    # test meant to reproduce the failure would pass by never reaching it.
    skip_site = () if hook else ("-S",)
    env = {**os.environ, **_NON_UTF8_ENV}
    if hook:
        env["PYTHONPATH"] = str(REPO_ROOT)
    # Decode explicitly: `text=True` alone would use this interpreter's locale encoding.
    return subprocess.run(
        [sys.executable, *skip_site, str(script), *args],
        capture_output=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def _config(tmp_path: pathlib.Path) -> pathlib.Path:
    config = tmp_path / "config.yaml"
    config.write_bytes((COMMENT + "\nkey: 值\n").encode())
    return config


def _recording_open(seen: list[str | None]):
    real_open = builtins.open

    def recording_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        seen.append(encoding)
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    return recording_open


# --- the defect and the fix, in a real interpreter ------------------------------------------------


def test_a_non_utf8_locale_cannot_read_a_translated_config_file(tmp_path):
    """The defect itself. Without this the hook below is a change with nothing behind it."""
    result = _run(
        tmp_path,
        "import sys\nopen(sys.argv[1]).read()",
        str(_config(tmp_path)),
        hook=False,
    )

    assert result.returncode != 0
    assert "UnicodeDecodeError" in result.stderr


def test_the_hook_lets_the_same_interpreter_read_and_write_utf8(tmp_path):
    result = _run(tmp_path, _READ_AND_WRITE_WITH_THE_HOOK, str(_config(tmp_path)), hook=True)

    assert result.returncode == 0, result.stderr
    observed = ast.literal_eval(result.stdout)
    assert observed[:3] == [COMMENT] * 3
    assert observed[3] == observed[4] == "写出".encode()
    assert observed[5] == COMMENT.encode()[:3]
    assert observed[6:] == ["explicit encoding honoured", "子进程输出"]


# --- when the hook stays out of the way -----------------------------------------------------------


@pytest.mark.parametrize("encoding", ["UTF-8", "utf-8", "utf8"])
def test_nothing_is_wrapped_when_the_locale_already_decodes_utf8(monkeypatch, pristine, encoding):
    _install(monkeypatch, encoding=encoding)

    assert not getattr(builtins.open, "_ml4t_text_default_utf8", False)


def test_nothing_is_wrapped_under_utf8_mode(monkeypatch, pristine):
    _install(monkeypatch, utf8_mode=True)

    assert not getattr(builtins.open, "_ml4t_text_default_utf8", False)


def test_a_second_run_does_not_wrap_the_wrappers(monkeypatch, pristine):
    _install(monkeypatch)
    installed = builtins.open

    sc._default_text_files_to_utf8()

    assert builtins.open is installed


# --- what gets wrapped, and what is left alone ----------------------------------------------------


def test_open_defaults_to_utf8_only_where_no_encoding_was_given(monkeypatch, pristine, tmp_path):
    seen: list[str | None] = []
    monkeypatch.setattr(builtins, "open", _recording_open(seen))
    _install(monkeypatch)
    config = _config(tmp_path)
    seen.clear()

    with open(config), open(config, "w"), open(config, mode="w"):
        pass
    with open(config, "rb"), open(config, encoding="latin-1"):
        pass
    # A descriptor opened through the pristine `open`, so that call itself is not recorded.
    with _PRISTINE[0][2](config, "rb") as binary, open(binary.fileno(), "rb", closefd=False):
        pass

    assert seen == ["utf-8", "utf-8", "utf-8", None, "latin-1", None]


def test_pathlib_text_methods_default_to_utf8(monkeypatch, pristine, tmp_path):
    seen: list[str | None] = []
    monkeypatch.setattr(builtins, "open", _recording_open(seen))
    _install(monkeypatch)
    config = _config(tmp_path)
    seen.clear()

    with config.open():
        pass
    text = config.read_text()
    with config.open("rb"):
        pass
    # Latin-1 cannot fail on any byte, so the explicit encoding shows up as mojibake.
    assert not config.read_text(encoding="latin-1").startswith(COMMENT)
    config.write_text("值")
    config.write_text("v", encoding="ascii")

    assert seen == ["utf-8", "utf-8", None, "latin-1", "utf-8", "ascii"]
    assert text.startswith(COMMENT)


def test_subprocess_text_mode_decodes_utf8_unless_an_encoding_was_given(monkeypatch, pristine):
    seen: list[str | None] = []

    def recording_init(self, *args, **kwargs):
        seen.append(kwargs.get("encoding"))

    monkeypatch.setattr(subprocess.Popen, "__init__", recording_init)
    _install(monkeypatch)

    subprocess.Popen(["command"], text=True)
    subprocess.Popen(["command"], universal_newlines=True)
    subprocess.Popen(["command"])
    subprocess.Popen(["command"], text=True, encoding="ascii")

    assert seen == ["utf-8", "utf-8", None, "ascii"]

"""将仓库章节导入路径和数据根目录锚定到仓库，而非 ``cwd``。

Python 启动解释器时，只要在路径中找到 ``sitecustomize``，就会自动导入它。
本模块会在两种受支持的环境中加载：

* Docker：仓库绑定挂载到 ``/app``，并设置 ``PYTHONPATH=/app``，
  因此 ``/app/sitecustomize.py`` 位于启动路径中。
* 本地 ``uv`` 安装：在 ``pyproject.toml`` 中声明为顶层 ``py-module``，
  因此可编辑安装查找器会将 ``sitecustomize`` 解析到本文件，``site`` 在启动时导入它。

Debian 和 Ubuntu 自带 ``/usr/lib/pythonX.Y/sitecustomize.py``。当 venv 基于系统解释器构建时，
标准库目录先于可编辑安装查找器，因此它会遮蔽本文件。为此，``pyproject.toml``
固定设置 ``python-preference = "only-managed"``，使 ``uv`` 下载自己的 CPython，
而非复用发行版的解释器。``scripts/verify_installation.py`` 会检查本模块是否实际加载，
因为其他地方不会报告它未加载。

这里设置两项内容，均锚定到本文件所在目录，因此不依赖工作目录：

**章节导入。**章节目录（如 ``25_live_trading``）带有数字前缀，以便仓库按阅读顺序排列它们，
但这使它们无法作为合法的 Python 包名。因此，只有章节目录位于 ``sys.path`` 时，
才能导入其中的辅助模块（``async_utils``、``limit_orderbook``、``rl_environments`` 等）。
每个 ``NN_*`` 目录都会追加到路径末尾，而非插入前部，从而不遮蔽标准库或已安装的包。
章节辅助模块名称互不冲突，因此平铺追加不会产生歧义。

**数据根目录。**未设置 ``ML4T_DATA_PATH`` 时，``resolve_data_root()`` 会回退到 ``cwd/data``，
因此结果取决于进程从哪里启动。Jupyter Lab 在 Notebook 所属章节目录中启动各个内核，
这曾使本地 ``uv`` 路径下所有加载数据的 Notebook 都失败。在这里设置变量，能让每个入口得到同一结果：
优先使用环境中显式设置的值，其次读取 ``.env``，最后使用 ``<repo>/data``。
在此读取 ``.env``，使两组 Notebook 的行为一致：一组导入 ``utils.config``，从而调用 ``load_dotenv``，
另一组不导入。当值来自 ``<repo>/data`` 默认位置，而非任何人的选择时，
``ML4T_DATA_PATH_IS_DEFAULT`` 会标明这一点，使 ``tests/conftest.py`` 仍能优先使用
已填充数据的测试数据检出目录，而不是受版本控制的源文件树。

这里的任何操作都不得抛出异常：本模块在环境中每个解释器启动时运行，
失败会破坏整套安装，而非仅一个 Notebook。失败时应让变量保持未设置，绝不能设一个猜测值：
``utils.config`` 调用的是 ``load_dotenv(override=False)``，因此在此设置的错误值无法被下游纠正。
"""

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent


def _force_utf8_console() -> None:
    """在 Windows 上将 stdout 和 stderr 改为 UTF-8；它们默认采用 ANSI 代码页。

    Windows 控制台解释器通过 ``cp1252`` 编码 ``print`` 输出，因此进度行中的首个非 ASCII 字符
    就会引发 ``UnicodeEncodeError``，并使进程终止。``data/futures/positioning/cot_download.py:135``
    使用真正的箭头打印 ``f" {len(df):,} rows -> {out_path.name}"``；在读者安装流程走查中，
    这使 CFTC 下载在七年数据全部获取并写入*之后*失败：数据已经在磁盘上，脚本却在报告时终止。
    ``data/`` 下另有二十多个脚本也会打印非 ASCII 字符，因此应在解释器层面处理，而非逐处修改 print。

    不采用 ``PYTHONUTF8=1``：它只能帮助每次运行命令前都设置该变量的读者，
    而 ``.env`` 读取得太晚，届时这些流已经创建。
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")


try:
    _force_utf8_console()
except Exception:  # noqa: BLE001 - 启动钩子：绝不能破坏解释器
    pass


def _default_text_files_to_utf8() -> None:
    """默认文本编码不是 UTF-8 时，让未指定 ``encoding`` 的文本读写按 UTF-8 进行。

    不带 ``encoding`` 的 ``open()``、``Path.open()``、``Path.read_text()`` 和 ``Path.write_text()``
    采用系统区域编码，在 Windows 上即 ANSI 代码页。``.env.example``、各数据集的 ``config.yaml``
    以及 Notebook 读取的配置和说明文件都含中文，按代码页解码时，第一个汉字就会引发
    ``UnicodeDecodeError``：读者安装流程中，``data/download_all.py`` 正是这样在 Windows 上停止的。
    以文本方式读取子进程输出的 ``subprocess`` 调用使用同一区域编码，一并处理。

    在这里统一设置，而不是逐处补上 ``encoding="utf-8"``：这样的读写点分布在运行模块、测试和
    50 余份 Notebook 中，而带来源戳的 Notebook 一旦改动源码，就必须重新执行才能通过门禁。
    读者安装流程中最后出错的那一处还在已安装的 ``ml4t`` 库里
    （``ETFDataManager.from_config`` 读数据集配置），不在本仓库的代码中，逐处修改够不到它。

    二进制模式、文件描述符以及显式给出的 ``encoding`` 不受影响；区域编码已是 UTF-8 时不做任何改动。
    不采用 ``PYTHONUTF8=1``，理由与 ``_force_utf8_console`` 相同。
    """
    import builtins
    import io
    import locale
    import pathlib
    import subprocess

    if getattr(builtins.open, "_ml4t_text_default_utf8", False):
        return
    if sys.flags.utf8_mode or locale.getencoding().replace("-", "").lower() == "utf8":
        return

    _open = builtins.open

    def _utf8_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if (
            encoding is None
            and not isinstance(file, int)
            and isinstance(mode, str)
            and "b" not in mode
        ):
            encoding = "utf-8"
        return _open(file, mode, buffering, encoding, *args, **kwargs)

    _path_open = pathlib.Path.open

    def _utf8_path_open(self, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding is None and isinstance(mode, str) and "b" not in mode:
            encoding = "utf-8"
        return _path_open(self, mode, buffering, encoding, *args, **kwargs)

    # ``read_text`` 和 ``write_text`` 先把 ``None`` 换成字符串 ``"locale"`` 再调用 ``Path.open``，
    # 上面那层因此看不到 ``None``，默认值要在这里补。
    _read_text = pathlib.Path.read_text

    def _utf8_read_text(self, encoding=None, *args, **kwargs):
        return _read_text(self, "utf-8" if encoding is None else encoding, *args, **kwargs)

    _write_text = pathlib.Path.write_text

    def _utf8_write_text(self, data, encoding=None, *args, **kwargs):
        return _write_text(self, data, "utf-8" if encoding is None else encoding, *args, **kwargs)

    _popen_init = subprocess.Popen.__init__

    def _utf8_popen_init(self, *args, **kwargs):
        if kwargs.get("encoding") is None and (
            kwargs.get("text") or kwargs.get("universal_newlines")
        ):
            kwargs["encoding"] = "utf-8"
        return _popen_init(self, *args, **kwargs)

    wrappers = (_utf8_open, _utf8_path_open, _utf8_read_text, _utf8_write_text, _utf8_popen_init)
    for wrapper in wrappers:
        wrapper._ml4t_text_default_utf8 = True

    builtins.open = io.open = _utf8_open
    pathlib.Path.open = _utf8_path_open
    pathlib.Path.read_text = _utf8_read_text
    pathlib.Path.write_text = _utf8_write_text
    subprocess.Popen.__init__ = _utf8_popen_init


try:
    _default_text_files_to_utf8()
except Exception:  # noqa: BLE001 - 启动钩子：绝不能破坏解释器
    pass

for _chapter_dir in sorted(_REPO_ROOT.glob("[0-9][0-9]_*")):
    if _chapter_dir.is_dir():
        _entry = str(_chapter_dir)
        if _entry not in sys.path:
            sys.path.append(_entry)


def _data_root_from_dotenv(repo_root: Path) -> str | None:
    """从 ``<repo>/.env`` 读取 ``ML4T_DATA_PATH``，或报告无法读取。

    返回配置的值；文件不存在或未设置该变量时，返回 ``None``。
    若存在 ``.env``，但无法按 ``load_dotenv`` 的方式读取其值，则抛出异常。
    此时调用者必须保持环境不变，因为 ``utils.config`` 调用 ``load_dotenv(override=False)``，
    无法纠正在此设置的错误值。

    ``python-dotenv`` 采用惰性导入，且只在存在待解析文件时导入。
    无条件导入会在环境中每次解释器启动时增加约 15 ms，几乎使空启动时间翻倍；
    手写解析器则会错误处理 ``export KEY=``、行内注释和 ``${VAR}`` 插值，
    而这些都是读者可能合理使用的写法。
    """
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return None
    from dotenv import dotenv_values

    return dotenv_values(env_file).get("ML4T_DATA_PATH") or None


def _has_datasets(data_root: Path) -> bool:
    """数据目录包含数据集，而非仅有受版本控制的目录骨架时，返回 True。

    ``data/`` 因 ``download.py``、各数据集的 ``config.yaml`` 和数据集说明卡而纳入版本控制，
    其下每个 parquet 却都被 gitignore 忽略。因此目录存在不能证明有数据，子目录存在也不能：
    ``data/etfs/market/`` 受版本控制，检出后为空。数据集位于 ``data/<domain>/*.parquet``
    或 ``data/<domain>/<source>/*.parquet``；两个 glob 都在首次匹配时停止，均不会遍历完整目录树。
    """
    return any(next(data_root.glob(p), None) for p in ("*/*.parquet", "*/*/*.parquet"))


def _main_worktree(repo_root: Path) -> Path | None:
    """仓库的主工作树；若 ``repo_root`` 不是链接工作树，则返回 ``None``。

    在主工作树中，``--git-dir`` 与 ``--git-common-dir`` 相同，在链接工作树中则不同；
    共享目录的父目录就是主工作树。两者都是具有稳定约定的 Git 底层命令。

    所有失败都返回 ``None``，而非向外传播，这一点至关重要：此函数在 ``ML4T_DATA_PATH``
    赋值前运行，若错误逸出，就会进入模块级保护分支，使变量完全未设置，比原本要改进的默认值更差。
    没有 Git、PATH 中没有 Git、以 tarball 安装，或调用挂起时，都会回退到默认值。
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001 - 启动钩子：此处 Git 缺失或挂起不算错误
        return None
    # 每行一个路径。若按空白分隔，路径含空格的检出目录就会出错：
    # 两个路径会被拆成三个或更多部分，无法通过长度检查，
    # 从而对最难知道原因的读者静默禁用回退。
    parts = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if out.returncode != 0 or len(parts) != 2 or parts[0] == parts[1]:
        return None
    return Path(parts[1]).parent


def _anchor_data_root(repo_root: Path) -> None:
    if os.environ.get("ML4T_DATA_PATH"):
        return
    configured = _data_root_from_dotenv(repo_root)
    # .env 中的相对路径以仓库为基准，而非进程 cwd；
    # 否则这一设置会重新引入它本要避免的缺陷。
    data_root = Path(configured).expanduser() if configured else repo_root / "data"
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    if configured is None and not _has_datasets(data_root):
        # 读者只有一份克隆，将数据下载到 <repo>/data，就永远不会进入此分支。
        # 链接的 `git worktree` 则会：它是同一仓库的第二个工作目录，只获得受版本控制的 data/ 骨架，
        # 不包含被 gitignore 忽略的数据集；这些数据集只存在于主工作树中。因此，默认使用工作树自身的 data/，
        # 就会指向一个存在却没有数据的目录，进而要求读者重新下载磁盘上已有的数十 GB 数据。
        #
        # 另一个显而易见的修复是将数据集通过符号链接接入工作树，但这样更糟：
        # data/ 下的目录符号链接不会被 gitignore 忽略，因此 `git add -A` 会将机器专属的绝对路径提交进仓库。
        main_tree = _main_worktree(repo_root)
        if main_tree is not None and _has_datasets(main_tree / "data"):
            data_root = main_tree / "data"
    os.environ["ML4T_DATA_PATH"] = str(data_root)
    if configured is None:
        # 此值是锚定到仓库的默认值，并非任何人显式选择的值。
        # tests/conftest.py 需要区分两者：受版本控制的 data/ 树永远不为空，
        # 因此未标记的默认值会遮蔽已填充数据的测试数据检出目录，
        # 并静默跳过所有依赖数据的 Notebook 测试。
        os.environ["ML4T_DATA_PATH_IS_DEFAULT"] = "1"


try:
    _anchor_data_root(_REPO_ROOT)
except Exception:  # noqa: BLE001 - 启动钩子：绝不能破坏解释器
    # 让 ML4T_DATA_PATH 保持未设置是安全的失败方式：load_dotenv 稍后仍可应用读者的 .env，
    # 而此处若设置错误值，就会阻止它生效。
    pass

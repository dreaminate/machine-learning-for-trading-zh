"""基于 python-dotenv 的集中配置入口。

本模块从仓库根目录的 .env 文件加载全部配置，并提供显式、fail-fast 的配置
校验；出错时给出清晰错误信息。

配置优先级：
1. .env file（唯一配置源，无 fallback）
2. Validation 确保路径存在，或给出明确修复说明

用法：
    from utils import ML4T_PATH, ML4T_DATA_PATH, REPO_ROOT
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 定位仓库根目录（.env 所在位置）
REPO_ROOT = Path(__file__).parent.parent.resolve()
ENV_FILE = REPO_ROOT / ".env"

# 如果缺少 .env，则从 .env.example 自动创建（CI、首次安装）
if not ENV_FILE.exists():
    example = REPO_ROOT / ".env.example"
    if example.exists():
        import contextlib
        import shutil

        with contextlib.suppress(OSError):
            shutil.copy(example, ENV_FILE)
    else:
        raise FileNotFoundError(
            f".env file not found at {ENV_FILE}\n\n"
            f"Copy .env.example to .env and configure paths:\n"
            f"  cd {REPO_ROOT}\n"
            f"  cp .env.example .env\n"
            f"  # Edit .env with your paths:\n"
            f"  #   ML4T_PATH={REPO_ROOT}\n"
            f"  #   ML4T_DATA_PATH=/path/to/data\n"
        )

# 从 .env 加载环境变量。
# override=False 表示真实环境变量优先于 .env 文件。
load_dotenv(ENV_FILE, override=False)

# ============================================================================
# 必需路径
# ============================================================================

# 优先级：1. 环境变量，2. .env 文件，3. 默认值
ML4T_PATH = Path(os.getenv("ML4T_PATH", str(REPO_ROOT))).expanduser().resolve()
data_path = os.getenv("ML4T_DATA_PATH")
if data_path is None:
    ML4T_DATA_PATH = ML4T_PATH / "data"
else:
    ML4T_DATA_PATH = Path(data_path).expanduser().resolve()

# 案例研究目录：全部策略的集中 artifact store。
# 默认：仓库根目录下的 case_studies/（configs 进 git；二进制产物 gitignored）
case_studies_path = os.getenv("CASE_STUDIES_DIR")
if case_studies_path is None:
    CASE_STUDIES_DIR = REPO_ROOT / "case_studies"
else:
    CASE_STUDIES_DIR = Path(case_studies_path).expanduser().resolve()

# ============================================================================
# 校验
# ============================================================================

# 校验 ML4T_PATH 存在
if not ML4T_PATH.exists():
    raise FileNotFoundError(
        f"ML4T_PATH does not exist: {ML4T_PATH}\n\n"
        f"Update ML4T_PATH in .env to point to the repository root."
    )

# 校验 ML4T_DATA_PATH 存在
if not ML4T_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Data directory not found: {ML4T_DATA_PATH}\n\n"
        f"Options:\n"
        f"  1. Download data:\n"
        f"       python data/download_all.py\n"
        f"  2. Update ML4T_DATA_PATH in .env to point to existing data\n"
    )

# ============================================================================
# CUDA 库路径（本地 uv 环境）
# ============================================================================

# PyTorch 自带 CUDA libraries，可能比系统 CUDA 更新。如果不设置这里，在系统
# libcudart.so 低于 torch 预期版本的机器上，导入 torch 会因 "undefined symbol"
# 失败。Docker 镜像不需要这段处理，因为 CUDA 已按系统方式安装。
if not os.environ.get("LD_LIBRARY_PATH", "").startswith("/usr/local/cuda"):
    try:
        import torch as _torch

        _torch_root = Path(_torch.__file__).parent
        _cuda_paths = [str(_torch_root / "lib")]
        _nvidia_dir = _torch_root.parent / "nvidia"
        if _nvidia_dir.exists():
            _cuda_paths.extend(str(p) for p in _nvidia_dir.glob("*/lib"))
        _existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            _cuda_paths + ([_existing_ld] if _existing_ld else [])
        )
        del _torch, _torch_root, _cuda_paths, _nvidia_dir, _existing_ld
    except ImportError:
        pass

# ============================================================================
# API Keys（可选，仅下载数据时需要）
# ============================================================================

# 这些 key 都是可选项，只在下载对应数据时需要。
DATABENTO_API_KEY = os.getenv("DATABENTO_API_KEY", "")
OANDA_API_KEY = os.getenv("OANDA_API_KEY", "")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")

#!/usr/bin/env python3
"""为测试数据仓库生成流水线中间产物。

通过 Papermill 与测试参数覆盖，运行 9 个案例的指定阶段，并把输出写入目标目录。

生成结果会提交到 ``ml4t/third-edition-test-data``，使第 11 章及后续章节能够直接
读取预先计算的标签、特征与预测，无需重复运行完整流水线。

用法：
    cd ~/ml4t/third_edition/code
    ML4T_DATA_PATH=~/ml4t/test-data/data \
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates

    # 只运行到特征阶段（01-03）
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 3

    # 包含深度学习阶段（耗时较长）
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 12 --no-skip-dl
"""

import argparse
import json
import os
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

try:
    from tests.pm_helpers import get_overrides, run_notebook
except ModuleNotFoundError:
    from pm_helpers import get_overrides, run_notebook

REPO_ROOT = Path(__file__).parent.parent

CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

# 启用 --skip-dl 时跳过的阶段模式（DL、latent 与 causal 阶段计算量较大）
DL_STAGE_PATTERNS = re.compile(
    r"\d{2}_("
    r"dl_|deep_learning|tabular_dl|latent_factors|pca|ipca|cae|sdf|sae|"
    r"autoencoder|term_structure_pca|causal_dml"
    r")"
)


# ---------------------------------------------------------------------------
# 配置播种：复现 conftest.py 中 seeded_output_dir 的逻辑
# ---------------------------------------------------------------------------

# 按模型类型修改复制后的 preset YAML。目标是在覆盖训练循环与 registry 的前提下，
# 尽量降低计算量。
_TEST_PRESET_PATCHES: dict[str, dict] = {
    "lgb": {"max_iterations": 2, "checkpoint_interval": 1},
    "lstm": {"n_epochs": 2, "checkpoint_interval": 1},
    "tsmixer": {"n_epochs": 2, "checkpoint_interval": 1},
    "tcn": {"n_epochs": 2, "checkpoint_interval": 1},
    "nlinear": {"n_epochs": 2, "checkpoint_interval": 1},
    "patchtst": {"n_epochs": 2, "checkpoint_interval": 1},
    "tabm": {"n_epochs": 2, "checkpoint_interval": 1},
    "cae": {"n_epochs": 2, "checkpoint_interval": 1},
    "sdf": {"n_epochs": 2, "checkpoint_interval": 1},
    "sae": {"n_epochs": 2, "checkpoint_interval": 1},
    "ipca": {"n_epochs": 2, "checkpoint_interval": 1},
}

_MAX_CONFIGS_PER_FAMILY = 2
_TRIM_FAMILIES = {"linear", "gbm"}


def _patch_presets_for_testing(config_dir: Path) -> None:
    """以低计算量参数修改复制后的 preset YAML，供测试使用。"""
    for model_type, overrides in _TEST_PRESET_PATCHES.items():
        model_dir = config_dir / model_type
        if not model_dir.exists():
            continue
        for preset_path in model_dir.glob("*.yaml"):
            preset = yaml.safe_load(preset_path.read_text())
            if preset is None:
                continue
            preset.update(overrides)
            with open(preset_path, "w") as f:
                yaml.dump(preset, f, default_flow_style=False)


def _trim_label_configs(cs_config_dir: Path) -> None:
    """将扫描模型族的标签配置裁剪到每族不超过 ``_MAX_CONFIGS_PER_FAMILY`` 个。"""
    for label_yaml in cs_config_dir.glob("fwd_*.yaml"):
        data = yaml.safe_load(label_yaml.read_text())
        if data is None or not isinstance(data, dict):
            continue
        trimmed = False
        for family, configs in data.items():
            if (
                family in _TRIM_FAMILIES
                and isinstance(configs, list)
                and len(configs) > _MAX_CONFIGS_PER_FAMILY
            ):
                data[family] = configs[:_MAX_CONFIGS_PER_FAMILY]
                trimmed = True
        if trimmed:
            with open(label_yaml, "w") as f:
                yaml.dump(data, f, default_flow_style=False)


def seed_configs(output_dir: Path) -> None:
    """把案例配置和全局模型 preset 复制到 ``output_dir``。

    该函数复现 ``conftest.py`` 中 ``seeded_output_dir`` fixture 的逻辑，使通过
    ``generate_intermediates.py`` 执行的 notebook 能找到测试版配置。
    """
    cs_root = REPO_ROOT / "case_studies"

    # 复制逐案例配置文件（setup.yaml、训练菜单、回测 preset 等）
    for cs_id in CASE_STUDIES:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型 preset，供 load_configs() 查找。其解析路径为
    # {case_dir.parent}/config/{model_type}/*.yaml
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists() and not global_config_dst.exists():
        shutil.copytree(global_config_src, global_config_dst)
        _patch_presets_for_testing(global_config_dst)

    print(f"Seeded configs into {output_dir}")


def discover_stages(cs_dir: Path, through_stage: int, skip_dl: bool) -> list[Path]:
    """自动发现案例目录中的流水线阶段。

    返回排序后的 ``.py`` notebook 路径，阶段编号不超过指定上限。
    ``skip_dl=True`` 时跳过 DL、latent 和 causal 阶段。
    """
    stages = []
    for notebook in sorted(cs_dir.glob("[0-9][0-9]_*.py")):
        if notebook.name.startswith("_"):
            continue

        stage_num = int(notebook.stem[:2])
        if stage_num > through_stage:
            continue

        if skip_dl and DL_STAGE_PATTERNS.match(notebook.stem):
            continue

        stages.append(notebook)

    return stages


def main():
    parser = argparse.ArgumentParser(description="Generate pipeline intermediates for CI")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for intermediates",
    )
    parser.add_argument(
        "--case-studies",
        nargs="+",
        default=CASE_STUDIES,
        help="Case studies to run (default: all)",
    )
    parser.add_argument(
        "--through-stage",
        type=int,
        default=8,
        help="Run stages up to this number (default: 8 = through GBM for all case studies including sp500_options/08_gbm)",
    )
    parser.add_argument(
        "--skip-dl",
        action="store_true",
        default=True,
        help="Skip DL/latent/causal stages (default: True)",
    )
    parser.add_argument(
        "--no-skip-dl",
        action="store_false",
        dest="skip_dl",
        help="Include DL/latent/causal stages",
    )
    args = parser.parse_args()

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 将 setup.yaml、标签配置和模型 preset 播种到输出目录，使 notebook 在设置
    # ML4T_OUTPUT_DIR 后能够找到测试版配置。
    seed_configs(output_dir)

    # 设置 ML4T_OUTPUT_DIR，使流水线的所有写入都落到目标输出目录
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PLOTLY_RENDERER"] = "json"

    results = {}
    total_start = time.time()

    for cs in args.case_studies:
        cs_dir = REPO_ROOT / "case_studies" / cs
        if not cs_dir.exists():
            print(f"\nSKIP {cs}: directory not found")
            continue

        stages = discover_stages(cs_dir, args.through_stage, args.skip_dl)
        if not stages:
            print(f"\nSKIP {cs}: no stages found")
            continue

        print(f"\n{'=' * 60}")
        print(f"Case study: {cs} ({len(stages)} stages)")
        print(f"{'=' * 60}")

        cs_failed = False
        for notebook in stages:
            stage = notebook.stem

            if cs_failed:
                print(f"  {stage}: SKIP (earlier stage failed)")
                results[f"{cs}::{stage}"] = "skipped"
                continue

            rel_path = notebook.relative_to(REPO_ROOT).with_suffix("")
            overrides = get_overrides(str(rel_path))

            # 参数覆盖标记跳过时，不执行该阶段
            if overrides.get("skip"):
                reason = overrides.get("skip_reason", "marked skip")
                print(f"  {stage}: SKIP ({reason})")
                results[f"{cs}::{stage}"] = "skipped"
                # 流水线前置阶段（01-05）被跳过后，后续阶段也应级联跳过
                stage_num = int(stage[:2])
                if stage_num <= 5:
                    cs_failed = True
                continue

            timeout = overrides.get("timeout", 300)
            parameters = overrides.get("parameters", {})

            print(f"  {stage}: running...", end="", flush=True)
            start = time.time()

            result = run_notebook(
                py_path=notebook,
                parameters=parameters,
                timeout=timeout,
                output_dir=output_dir,
            )

            elapsed = time.time() - start

            if result["status"] == "ok":
                print(f" OK ({elapsed:.0f}s)")
                results[f"{cs}::{stage}"] = "ok"
            else:
                print(f" FAILED ({elapsed:.0f}s)")
                print(f"    Error: {result['error']}")
                results[f"{cs}::{stage}"] = "failed"
                cs_failed = True

    total_elapsed = time.time() - total_start

    # 汇总结果
    print(f"\n{'=' * 60}")
    print(f"Summary ({total_elapsed:.0f}s total)")
    print(f"{'=' * 60}")
    ok = sum(1 for v in results.values() if v == "ok")
    failed = sum(1 for v in results.values() if v == "failed")
    skipped = sum(1 for v in results.values() if v == "skipped")
    print(f"  OK: {ok}  Failed: {failed}  Skipped: {skipped}")

    if failed:
        print("\nFailed stages:")
        for k, v in results.items():
            if v == "failed":
                print(f"  - {k}")

    # 显示输出大小
    total_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    print(f"\nOutput: {output_dir} ({total_bytes / 1e6:.1f} MB)")

    # 写入元数据，用于跟踪中间产物是否陈旧
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(),
        "through_stage": args.through_stage,
        "skip_dl": args.skip_dl,
        "results": results,
        "total_seconds": round(total_elapsed),
        "size_mb": round(total_bytes / 1e6, 1),
    }
    metadata_path = output_dir / "_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()

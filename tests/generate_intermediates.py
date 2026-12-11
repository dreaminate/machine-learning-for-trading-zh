#!/usr/bin/env python3
"""为 test-data 仓库生成流水线中间产物。

通过 Papermill 和测试专用 overrides 运行全部 9 个案例研究流水线，执行到指定阶段，并将输出保存到指定目录。

输出会提交到 ml4t/third-edition-test-data，使后续章节（Ch11+）可以读取预先计算的标签、特征和预测，而无须重新运行完整流水线。

用法：
    cd ~/ml4t/third_edition/code
    ML4T_DATA_PATH=~/ml4t/test-data/data \
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates

    # Run only through features (stages 01-03)
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 3

    # Include DL stages (slow)
    uv run python tests/generate_intermediates.py \
        --output ~/ml4t/test-data/intermediates \
        --through-stage 12 --no-skip-dl

仅当每个请求案例研究的所有阶段都已生成时，退出状态才为 0。阶段失败会以状态 1 退出；流水线阶段（01-05）如果被
``tests/overrides.yaml`` 标记为 ``skip``，导致其下游阶段都不再生成，也会以状态 1 退出：此时 fixture 保留的是之前运行写入的内容，
属于看似刚生成、实际已经过期的 fixture。``--ignore-skips`` 会强制执行这些阶段——跳过设置是为了让计时 CI 任务不超出预算，而生成过程本身不受该预算限制。
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

try:
    from tests.fixture_registry import prune_stale_training_runs, unbacktested_populations
    from tests.pm_helpers import get_overrides, invocations_for, run_notebook
    from tests.preset_patches import _patch_presets_for_testing, _trim_label_configs
except ModuleNotFoundError:
    from fixture_registry import prune_stale_training_runs, unbacktested_populations
    from pm_helpers import get_overrides, invocations_for, run_notebook
    from preset_patches import _patch_presets_for_testing, _trim_label_configs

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

# 启用 --skip-dl 时要跳过的阶段模式（DL/latent/causal 阶段耗时较长）
DL_STAGE_PATTERNS = re.compile(
    r"\d{2}_("
    r"dl_|deep_learning|tabular_dl|latent_factors|pca|ipca|cae|sdf|sae|"
    r"autoencoder|term_structure_pca|causal_dml"
    r")"
)


# ---------------------------------------------------------------------------
# 配置播种——复现 conftest.py 中 seeded_output_dir 的逻辑
# ---------------------------------------------------------------------------

# 从 tests/preset_patches.py 导入 _patch_presets_for_testing（及其读取的 _TEST_PRESET_PATCHES），而不在此重复实现：
# 同一份减负参数表若保留两份副本，一份修复而另一份未同步后就会产生偏差（例如 IPCA 的 factor_ridge/gamma_ridge 正则项），
# 导致 fixture 悄悄按过期参数重新生成。


def seed_configs(output_dir: Path, case_studies: Iterable[str] = CASE_STUDIES) -> None:
    """将案例研究配置和全局模型预设复制到 output_dir。

    复现 conftest.py 中 seeded_output_dir fixture 的逻辑，使通过 generate_intermediates.py 执行的笔记本能找到已调整的配置。

    只对 ``case_studies`` 中本次请求的案例研究播种。过去无论本次运行限定了哪些案例，都会对全部九个案例执行播种；
    一次 ``--case-studies cme_futures`` 运行就重写了其他八个案例下 51 个受 Git 跟踪的文件，导致 agent 无法在不修改自己无权处理的已提交状态下重生成 fixture。
    """
    cs_root = REPO_ROOT / "case_studies"

    # 复制每个案例研究的配置文件（setup.yaml、训练菜单、回测预设等）
    for cs_id in case_studies:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型预设，使 load_configs() 能找到它们。
    # load_configs() 会在 {case_dir.parent}/config/{model_type}/*.yaml 下解析预设。
    #
    # 与上方案例配置一样，每次运行都会刷新。如果添加 `not dst.exists()` 判断，复制只会在第一次、目标目录尚无 config/ 时执行；
    # 之后新增或修改的预设都无法进入 fixture。sp500_options/06_linear 在 2026-09-06 的重新生成中因
    # `Preset not found: lasso_f0.5.yaml` 失败；该预设自首次发布起就位于 case_studies/config/lasso/，但 fixture 中只有首次写入 config/ 时存在的五个 `lasso_a*` 预设。
    #
    # 刷新这些内容并不涉及 per-case-study 循环要防止的所有权问题。这些预设由全部九个案例共享，并不归本次限定的某一个案例所有；
    # 因此，限定范围的运行应当使它们与来源保持一致，而不是重写自己不拥有的状态。
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists():
        if global_config_dst.exists():
            shutil.rmtree(global_config_dst)
        shutil.copytree(
            global_config_src,
            global_config_dst,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        _patch_presets_for_testing(global_config_dst)

    print(f"Seeded configs into {output_dir} for: {', '.join(case_studies)}")


def discover_stages(cs_dir: Path, through_stage: int, skip_dl: bool) -> list[Path]:
    """自动发现案例研究目录中的流水线阶段。

    返回按顺序排列、编号不超过指定阶段的 .py 笔记本路径。
    skip_dl 为 True 时跳过 DL/latent/causal 阶段。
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


# 这些流水线阶段会生成训练运行按 sha256 固定的产物；之后的阶段才会注册基于这些产物训练的运行。
# 通过文件名主体判断边界，而不是按阶段编号，因为各案例研究的编号不同：`us_firm_characteristics` 没有 model-based 阶段，
# 从 `05_linear` 开始注册运行，其他八个案例则从 `06_linear` 开始。
PIPELINE_STAGE_STEMS = re.compile(
    r"\d{2}_(feasibility_analysis|labels|financial_features|model_based_features|evaluation)$"
)


def registers_training_runs(notebook: Path) -> bool:
    """判断该阶段是注册训练运行，还是生成其输入产物。"""
    return PIPELINE_STAGE_STEMS.match(notebook.stem) is None


# 阶段执行可能出现的结果。以前本脚本没有 `incomplete` 这个结果：阶段未运行，后续阶段也无法运行，因此磁盘上的 fixture 仍是上次运行留下的内容。
# 将这种情况算作 skip，导致默认重新生成在 cme_futures 的 04-08 阶段都没有产出时仍报告成功。
OK = "ok"
FAILED = "failed"
SKIPPED = "skipped"
INCOMPLETE = "incomplete"
NOT_RUN = "not_run"

# 除非每个阶段都已运行，或因合理原因跳过且不会导致下游阶段未构建，否则生成运行并未产出其声称生成的 fixture。
EARNS_NONZERO_EXIT = (FAILED, INCOMPLETE)


def resolve_case_studies(requested: Iterable[str]) -> list[str]:
    """返回请求的案例研究列表，并拒绝任何无效名称。

    过去，不匹配任何案例的名称会被跳过且不会记录到 ``results``，因此失败计数仍为零，程序以 0 退出；
    一个拼写错误就会让运行显示为通过，却没有生成任何内容。
    """
    requested = list(requested)
    unknown = [name for name in requested if name not in CASE_STUDIES]
    if unknown:
        raise ValueError(
            f"unknown case study {', '.join(sorted(unknown))} - "
            f"choose from {', '.join(CASE_STUDIES)}"
        )
    return requested


def exit_code(results: dict[str, str]) -> int:
    """仅当每个请求案例的每个阶段都有明确结果时返回 0。"""
    return 1 if any(v in EARNS_NONZERO_EXIT for v in results.values()) else 0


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
    parser.add_argument(
        "--ignore-skips",
        action="store_true",
        help=(
            "Run stages that overrides.yaml marks skip. Those skips exist to keep the "
            "timed CI job inside its budget; generation has no such budget and its whole "
            "purpose is to produce the artifact that job then consumes."
        ),
    )
    args = parser.parse_args()

    try:
        case_studies = resolve_case_studies(args.case_studies)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 将配置（setup.yaml、标签配置、模型预设）写入输出目录，使 ML4T_OUTPUT_DIR 设置后笔记本能找到已调整的配置。
    # 范围限定为本次请求的案例研究，见 seed_configs。
    seed_configs(output_dir, case_studies)

    # 设置 ML4T_OUTPUT_DIR，使流水线的所有写入都进入输出目录
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PLOTLY_RENDERER"] = "json"

    results = {}
    total_start = time.time()

    # 记录 fixture 已包含的样本总体，使摘要能列出本次新增的总体，而不是所有已有总体。
    populations_before = {
        cs: {
            population["population_hash"]
            for population in unbacktested_populations(output_dir / cs)
        }
        for cs in case_studies
    }

    for cs in case_studies:
        cs_dir = REPO_ROOT / "case_studies" / cs
        if not cs_dir.exists():
            # resolve_case_studies 已确认名称有效，因此这里是目录缺失而非名称拼错：该案例不会生成任何内容，运行也就没有完成请求的任务。
            print(f"\nINCOMPLETE {cs}: directory not found")
            results[cs] = INCOMPLETE
            continue

        stages = discover_stages(cs_dir, args.through_stage, args.skip_dl)
        if not stages:
            print(f"\nINCOMPLETE {cs}: no stages found through stage {args.through_stage}")
            results[cs] = INCOMPLETE
            continue

        print(f"\n{'=' * 60}")
        print(f"Case study: {cs} ({len(stages)} stages)")
        print(f"{'=' * 60}")

        cs_failed = False
        pruned = False
        for notebook in stages:
            stage = notebook.stem

            if cs_failed:
                print(f"  {stage}: NOT RUN (an earlier stage did not complete)")
                results[f"{cs}::{stage}"] = NOT_RUN
                continue

            # The last moment at which the fixture's own artifacts are final and nothing
            # has been registered against them yet. Stages 01-05 have just rewritten
            # `features/` and `labels/`, so any training run in the registry pinning an
            # older vintage describes a population this fixture no longer holds - and the
            # vintage guard refuses to let the stage about to run join it, which is what
            # stopped `06_linear` for sp500_options and us_equities_panel on 2026-09-07.
            if not pruned and registers_training_runs(notebook):
                pruned = True
                summary = prune_stale_training_runs(output_dir / cs)
                dropped = summary.get("training_runs_pruned", 0)
                if dropped:
                    example = summary["example"]
                    pins = ", ".join(
                        f"{name}={sha[:12]}" for name, sha in example["absent_pins"].items()
                    )
                    rows = ", ".join(
                        f"{table} {count}" for table, count in sorted(summary["deleted"].items())
                    )
                    print(
                        f"  pruned {dropped} training run(s) fitted on artifacts this fixture "
                        f"no longer ships (e.g. {example['training_hash'][:12]} pinned {pins})"
                    )
                    print(f"    rows removed: {rows}")
                if summary.get("run_dirs_removed"):
                    dirs = ", ".join(
                        f"{subdir} {count}"
                        for subdir, count in sorted(summary["run_dirs_removed"].items())
                    )
                    print(f"  removed run_log directories no registry row names: {dirs}")

            rel_path = notebook.relative_to(REPO_ROOT).with_suffix("")
            overrides = get_overrides(str(rel_path))

            # 除非操作员要求运行完整流水线，否则按 overrides 决定是否跳过。计时 CI 任务和本生成器都会读取 overrides.yaml 中的 `skip`，
            # 但两者对它的处理不同：CI 任务要守住时间预算，生成器则负责产出该任务要使用的文件。
            if overrides.get("skip") and not args.ignore_skips:
                reason = overrides.get("skip_reason", "marked skip")
                stage_num = int(stage[:2])
                # 若流水线阶段（01-05）未运行，该案例后续所有阶段都会缺失，fixture 只能保留上次运行的内容。这属于生成不完整，而非正常跳过，
                # 退出码必须体现这一点。
                if stage_num <= 5:
                    print(f"  {stage}: INCOMPLETE, skipped by overrides ({reason})")
                    print("    Nothing downstream of it is regenerated; the fixture keeps")
                    print("    whatever an earlier run left on disk. Re-run with --ignore-skips")
                    print("    to generate it anyway.")
                    results[f"{cs}::{stage}"] = INCOMPLETE
                    cs_failed = True
                else:
                    print(f"  {stage}: SKIP ({reason})")
                    results[f"{cs}::{stage}"] = SKIPPED
                continue

            timeout = overrides.get("timeout", 300)

            # 对入口声明的每个调用都生成，而不只生成第一个。若 CI 对每个标签分别运行一次笔记本，fixture 也必须为每个标签生成数据；
            # 否则 fixture 只包含一个标签的行，而消费它的任务会检查五个标签，另外四个因数据缺失而失败，问题出在 fixture 而不是笔记本。
            # 每个调用都会单独列在摘要中，因此五项只生成四项时可以指出缺少哪一项。
            for run in invocations_for(overrides, key=str(rel_path)):
                named = stage if run.id is None else f"{stage}[{run.id}]"
                print(f"  {named}: running...", end="", flush=True)
                start = time.time()

                result = run_notebook(
                    py_path=notebook,
                    parameters=run.parameters,
                    timeout=timeout,
                    output_dir=output_dir,
                    research_preview=False,
                )

                elapsed = time.time() - start

                if result["status"] == "ok":
                    print(f" OK ({elapsed:.0f}s)")
                    results[f"{cs}::{named}"] = OK
                else:
                    print(f" FAILED ({elapsed:.0f}s)")
                    print(f"    Error: {result['error']}")
                    results[f"{cs}::{named}"] = FAILED
                    cs_failed = True

    total_elapsed = time.time() - total_start

    # A population whose members carry no backtest is what `14_backtest` reads as an
    # empty ranking, and before public #849 what it read as `ZeroDivisionError`. The
    # model stages declare the population and the backtest stages are numbers 14 and up,
    # so `--through-stage 8` cannot avoid leaving one; what it can do is say so, rather
    # than let the next CI run be the thing that reports it fifteen minutes after the
    # fixture was committed.
    # Only the ones this run added. Eight of the nine committed fixtures already ship a
    # population in that state, so listing all of them on every run would be noise; a
    # run creating one is the event that landed test-data 4db8572f.
    unbacked = {}
    for cs in case_studies:
        added = [
            population
            for population in unbacktested_populations(output_dir / cs)
            if population["population_hash"] not in populations_before.get(cs, set())
        ]
        if added:
            unbacked[cs] = added
    if unbacked:
        print(f"\n{'=' * 60}")
        print("This run published a population with no backtested member")
        print(f"{'=' * 60}")
        print("  `14_backtest` scopes its baseline ranking to the members in force, so it")
        print("  has nothing to rank against this fixture and refuses. The backtest stages")
        print("  are numbers 14 and up, which this run did not reach. Either run them into")
        print("  the fixture, or do not commit these populations.")
        for cs, populations in sorted(unbacked.items()):
            for population in populations:
                print(
                    f"  {cs}: {population['name']} "
                    f"({population['members']} member(s), 0 backtested)"
                )

    # 摘要
    print(f"\n{'=' * 60}")
    print(f"Summary ({total_elapsed:.0f}s total)")
    print(f"{'=' * 60}")
    counts = {
        state: sum(1 for v in results.values() if v == state)
        for state in (OK, FAILED, INCOMPLETE, SKIPPED, NOT_RUN)
    }
    print(
        f"  OK: {counts[OK]}  Failed: {counts[FAILED]}  Incomplete: {counts[INCOMPLETE]}  "
        f"Skipped: {counts[SKIPPED]}  Not run: {counts[NOT_RUN]}"
    )

    for state, heading in ((FAILED, "Failed stages"), (INCOMPLETE, "Incomplete units")):
        if counts[state]:
            print(f"\n{heading}:")
            for k, v in results.items():
                if v == state:
                    print(f"  - {k}")

    # 显示输出大小及本次运行造成的变化。fixture 存在 Git 中，未精简的生产数据可能悄悄进入其中：重新生成 cme_futures 的阶段 03 时，
    # 一个 86,110 行、8 个产品、19.5 MB 的特征产物被替换为 310,947 行、30 个产品、75.9 MB 的文件，且内容摘要与生产文件完全相同，
    # 运行过程却没有任何提示。是否接受这种增长是一个需要作出的决定；只有运行报告了变化，才能作出判断。
    metadata_path = output_dir / "_metadata.json"
    previous = {}
    if metadata_path.is_file():
        try:
            previous = json.loads(metadata_path.read_text()).get("size_mb_by_case_study", {})
        except (OSError, json.JSONDecodeError):
            previous = {}

    total_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    sizes = {
        cs: round(
            sum(f.stat().st_size for f in (output_dir / cs).rglob("*") if f.is_file()) / 1e6, 1
        )
        for cs in case_studies
        if (output_dir / cs).is_dir()
    }
    print(f"\nOutput: {output_dir} ({total_bytes / 1e6:.1f} MB)")
    for cs, size in sizes.items():
        before = previous.get(cs)
        if before is None:
            print(f"  {cs}: {size:.1f} MB")
        else:
            change = size - before
            factor = f", {size / before:.1f}x" if before else ""
            print(f"  {cs}: {before:.1f} -> {size:.1f} MB ({change:+.1f} MB{factor})")

    # 写入用于过期状态跟踪的元数据
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(),
        "through_stage": args.through_stage,
        "skip_dl": args.skip_dl,
        "results": results,
        "total_seconds": round(total_elapsed),
        "size_mb": round(total_bytes / 1e6, 1),
        "size_mb_by_case_study": sizes,
        "populations_with_no_backtested_member": {
            cs: [population["name"] for population in populations]
            for cs, populations in sorted(unbacked.items())
        },
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata: {metadata_path}")

    # 阶段失败或跳过时会保留上次运行的文件；若此时退出码为 0，就会在 fixture 仍包含过期产物的情况下报告成功。
    # sp500_options 的时间特征产物因此缺少 `fold` 列：阶段超时后，外层脚本在 `set -e` 模式下执行，却没有发现失败。
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())

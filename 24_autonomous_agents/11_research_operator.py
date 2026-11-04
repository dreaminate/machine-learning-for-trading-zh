# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="the-ml4t-research-operator-one-autonomous-iteration-on-a-real-case-study"></a>
#
# # ML4T 研究操作器：在真实案例研究上进行一次自主迭代
#
# **Docker 镜像**：`ml4t`
#
# Notebook 04 至 09 的预测工作流向 LLM 提供了严格类型化的动作界面，即 `search` 查询和 `forecast`
# 概率；智能体返回经过校准的数值后便会停止。当实验空间由库作者限定时，这种界面是合适的。针对真实
# 案例研究进行研究迭代则有所不同：每个后续操作都是少量代码，用本章的库连接真实运行日志注册表；若
# 为九个案例逐一预先枚举这些操作，要么会无限膨胀，要么会阻碍重要操作。
#
# 本 Notebook 采用生产级编码智能体常用的**操作器**形态：用一个精简编排器向 LLM 提供少量**通用**工具，
# 以读取、写入和编辑文件、运行 bash、查询 SQLite 注册表、检查 Parquet。之后由 LLM 决定下一步操作。
# 特定任务的功能位于操作器之外：**ml4t-data / ml4t-engineer / ml4t-diagnostic / ml4t-backtest**
# 库提供运行环境，配套的 **[ml4t/skills](https://github.com/ml4t/skills)** 仓库（版本化的
# `SKILL.md` 文件，包含 `WRONG/CORRECT` 模式和库调用说明）提供方法规范。
# 技能是本书的一项核心特性：它们将前面章节以长篇文字讲授的方法提炼成语料，供智能体按需查阅。操作器
# 将 LLM、各库和技能连接起来。
#
# 操作器以 ETF 案例研究为目标，并被要求逐字执行**§20.9 下一步建议**：
#
# > *Ensemble GBM, tabular deep learning, and the CAE configuration, and
# > evaluate whether the combined signal stabilizes holdout Sharpe.*
#
# **学习目标**：
# - 检查操作器提供的十种工具，以及智能体如何通过 `list_skills`/`read_skill` 按需发现技能。
# - 针对 ETF 案例研究注册表端到端重放捕获的操作器运行，包括智能体对 §20.9 集成后续实验中 IC 与
#   Sharpe 背离的诊断。
# - 在 Notebook 中并列查看两次运行的摘要（ETF 的负面结果，以及 `us_firm_characteristics` 中量化的
#   容量损失）。
# - 了解操作器、技能和库如何分工：操作器是精简循环，技能承载方法，库负责计算。
#
# **前置条件**：[`04_research_agent`](04_research_agent.ipynb)（智能体循环）、
# [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb)（评估）、第 20 章 §20.9
#（案例研究的下一步建议）。了解 `ml4t-diagnostic` API（`cross_sectional_ic_series`、
# `compute_ic_hac_stats`）会有所帮助，但并非必需。智能体轨迹会展示这些 API 的使用上下文。
#
# 本 Notebook 默认重新显示已保存的轨迹。`RUN_LIVE = False` 是发布模式，不会发起 API 调用，也不会
# 执行模型提供的 shell 命令。

# %%
"""重放或运行 ML4T Research Operator 在 ETF §20.9 上的一轮迭代。"""

from __future__ import annotations

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
import re

import matplotlib.pyplot as plt
import polars as pl
import research_operator as ro
from IPython.display import Markdown, display

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `RUN_LIVE` 保持为 `False` 时会重放两次捕获的操作器运行，不发起 API 调用，也不执行模型提供的 shell
# 命令。设为 `True` 时会实时运行操作器，需要配置 `OPENROUTER_API_KEY`，并会执行模型决定发出的命令；
# 下方安全说明只适用于此实时路径。
#
# `PRICE_IN_PER_MTOK` 和 `PRICE_OUT_PER_MTOK` 是截至 2026 年 5 月 OpenRouter 上 DeepSeek v4 Pro
# 的费率，单位为每百万 token 的美元价格。它们将记录的 token 数转换为估算成本。模型定价变化速度快于
# 本章其他内容，因此应将该数值视为量级参考；要调整成本估算，应修改这两个参数，而非计算方法。

# %% tags=["parameters"]
RUN_LIVE = False
PRICE_IN_PER_MTOK = 0.50
PRICE_OUT_PER_MTOK = 1.50

# %%
NOTEBOOK_DIR = get_chapter_dir(24)
ARTIFACTS_DIR = NOTEBOOK_DIR / "operator_artifacts"
ETFS_TRACE = ARTIFACTS_DIR / "run_etfs_20260504T223150.json"
US_FIRMS_TRACE = ARTIFACTS_DIR / "run_us_firm_characteristics_20260504T225521.json"
DEFAULT_TRACE = ETFS_TRACE

# %% [markdown]
# <a id="tool-surface"></a>
#
# ## 工具界面
#
# 十种工具组成一个精简操作器。其中七种是通用的文件、bash、SQL 和 Parquet 基础操作，任何编码智能体
# 都可以提供。两种工具（`list_skills`、`read_skill`）使运行时能够发现独立技能仓库。另一种工具
#（`done`）会用结构化摘要终止循环。

# %%
for schema in ro.TOOL_SCHEMAS:
    fn = schema["function"]
    desc = " ".join(fn["description"].split())
    print(f"  {fn['name']:18s}: {desc[:96]}")

# %% [markdown]
# <a id="skills-as-task-specific-knowledge"></a>
#
# ## 将技能作为任务专用知识
#
# 技能仓库是**任务专用层**。每个 `SKILL.md` 都是一篇简短、概念优先的教学文档（问题陈述 →
# WRONG/CORRECT 示例 → 指向相应 `ml4t-*` 库函数的 `## Production Implementation` 部分）。
# 操作器不会将技能嵌入提示词；智能体会在需要时自行*发现*它们。
#
# 技能库是单独的配套仓库。可以将其克隆到代码仓库旁边（操作器的默认位置）或任意目录，再通过
# `RESEARCH_OPERATOR_SKILLS_ROOT` 环境变量指定路径：
#
# ```bash
# git clone https://github.com/ml4t/skills    # alongside the code repo
# # or: export RESEARCH_OPERATOR_SKILLS_ROOT=/path/to/skills
# ```
#
# 如果缺少技能库，`list_skills`/`read_skill` 会返回明确提示，而不是失败。Notebook 的其余部分仍可运行。

# %%
res = ro.tool_list_skills(category="validation")
if "error" in res:
    print(res["error"])
    print(res.get("hint", ""))
else:
    print(f"validation skills ({res['n_skills']}):")
    for s in res["skills"]:
        print(
            f"  {s['name']:32s} | library: {s['library'] or '(none)':18s} | {s['description'][:60]}"
        )

# %%
out = ro.tool_read_skill("walk-forward-cv")
if "error" in out:
    print(out["error"])
    print(out.get("hint", ""))
else:
    display(Markdown(out["content"][:1200] + "\n\n*…(truncated)*"))

# %% [markdown]
# <a id="the-task"></a>
#
# ## 任务
#
# 系统提示词会将 §20.9 的建议原样交给智能体，并提供它必须超越的基线：下方打印的 LSTM 验证集和留出集
# Sharpe 及其区间与智能体收到的内容一致。提示词还会说明一个决定实验设计的事实：注册表中只有 LSTM
# 有留出预测；并要求智能体在仅比较验证集和重新训练三个模型系列以生成其余模型的留出预测之间作出选择。
# 提供约束和选项，而不是直接给出答案，才使智能体的决策值得阅读。

# %%
print(ro.CASE_STUDY_TASKS["etfs"])

# %% [markdown]
# <a id="run-vs-replay"></a>
#
# ## 实时运行与重放
#
# 默认情况下，本 Notebook 会重放 2026 年 5 月 4 日保存的轨迹。设置 `RUN_LIVE = True` 会启动新的运行
#（需要在环境中配置 `OPENROUTER_API_KEY`；使用 DeepSeek v4 Pro 的预算约为 1 美元）。
#
# **仅针对实时运行的安全警告。** 实时运行允许模型在主机上通过 `shell=True` 发出任意 `bash` 命令。
# `ML4T_OUTPUT_DIR` 重定向和目录允许列表只是为配合使用的模型提供的便利防护，并非沙箱。被越狱或
# 误导的模型可以通过 shell 重定向（`> ~/anything`、`rm -rf …`、网络外连）以主机用户的权限逃逸。
# 实时运行时应隔离主机：在容器或 firejail 中运行，并限制文件系统和网络。轨迹重放路径
#（`RUN_LIVE = False`）绝不执行模型提供的命令，是唯一完全安全的选项。

# %%
if not RUN_LIVE:
    trace_path = DEFAULT_TRACE
    print(f"Replaying saved trace: {trace_path.name}")
    result = json.loads(trace_path.read_text())
else:
    print("Running the operator live. This will spend money.")
    result = ro.run_operator()
    # 按固定轨迹相同、可提交的格式持久化记录：将主机 home 目录规范为 ``~``，使捕获轨迹能够作为重放
    # 产物提交，而不会泄露捕获主机的用户名。
    out_path = ARTIFACTS_DIR / "run_etfs_live.json"
    out_path.write_text(
        json.dumps(ro.sanitize_operator_trace_for_commit(result), indent=2, default=str)
    )
    print(f"Trace saved to: {out_path}")

# %% [markdown]
# 下方数值直接从轨迹读取，而不是抄写到 Notebook 中。操作器自己的比较脚本会为每个模型打印固定格式的
# 内容块；解析该内容块可以确保表格与捕获运行始终一致：重新捕获轨迹会更新表格，而若新轨迹不再包含该
# 内容块，此处会明确失败，而不是静默显示旧数字。


# %%
_METRIC_BLOCK = re.compile(
    r"^\s*(?P<model>\S.*?):\s*\n"
    r"\s*IC=(?P<ic>-?[\d.]+), IC_IR=(?P<ic_ir>-?[\d.]+), t\(HAC\)=(?P<t>-?[\d.]+), p=[\d.]+\s*\n"
    r"\s*IC CI95=\[(?P<ic_lo>-?[\d.]+), (?P<ic_hi>-?[\d.]+)\], pct_pos=[\d.]+\s*\n"
    r"\s*Sharpe=(?P<sharpe>-?[\d.]+), CI95=\[(?P<sr_lo>-?[\d.]+), (?P<sr_hi>-?[\d.]+)\], "
    r"PSR p=(?P<psr>[\d.]+)\s*\n"
    r"\s*MaxDD=(?P<mdd>-?[\d.]+),",
    re.MULTILINE,
)


def _matched_comparison(trace: dict) -> tuple[str, dict[str, dict[str, float]]]:
    """返回最近一次同时评估两个模型的运行标题和数据块。

    操作器在一次会话中使用不同配置评估了几组模型。只有一组同时包含基线模型和集成模型，并且两者采用
    同一资产配置进行评分，因此只有这一组可用于比较；若从完整轨迹中分别取每个模型最后一个数据块，
    就会把不同配置器的 Sharpe 数值放在同一张表中。
    """
    matched: tuple[str, dict[str, dict[str, float]]] | None = None
    for entry in trace["trace"]:
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        stdout = result.get("stdout_tail") or ""
        blocks: dict[str, dict[str, float]] = {}
        for match in _METRIC_BLOCK.finditer(stdout):
            row = match.groupdict()
            model = row.pop("model")
            blocks[model] = {k: float(v) for k, v in row.items()}
        has_pair = any(k.startswith("LSTM") for k in blocks) and any(
            k.startswith("ENSEMBLE") for k in blocks
        )
        if has_pair:
            header = next(
                (line.strip() for line in stdout.splitlines() if line.startswith("===")),
                "(allocation not recorded in the captured output)",
            )
            matched = (header, blocks)
    if matched is None:
        raise RuntimeError("the trace holds no run that scored both models under one allocation")
    return matched


# %%
allocation_header, etf_blocks = _matched_comparison(result)
baseline_key = next(k for k in etf_blocks if k.startswith("LSTM"))
ensemble_key = next(k for k in etf_blocks if k.startswith("ENSEMBLE"))
baseline, ensemble = etf_blocks[baseline_key], etf_blocks[ensemble_key]
print(f"Comparison scored under: {allocation_header}")


# %% [markdown]
# <a id="run-summary"></a>
#
# ## 运行摘要


# %%
def _run_cost(run: dict) -> float:
    """按参数单元中声明的费率估算一次运行的成本。"""
    cost = (
        run["total_in_tokens"] * PRICE_IN_PER_MTOK + run["total_out_tokens"] * PRICE_OUT_PER_MTOK
    ) / 1e6
    return round(cost, 2)


def _human_money(run: dict) -> str:
    """格式化 `_run_cost` 的结果，用于打印摘要。"""
    return f"~${_run_cost(run):.2f}"


print(f"model:          {result['model']}")
print(f"case study:     {result.get('case_study', '(unset)')}")
print(f"turns:          {result['iterations']}")
print(f"tokens (in):    {result['total_in_tokens']:>12,}")
print(f"tokens (out):   {result['total_out_tokens']:>12,}")
print(f"elapsed:        {result['elapsed_s']:.0f}s")
print(f"approx cost:    {_human_money(result)}")
# %% [markdown]
# 智能体自己的结尾摘要将此验证窗口实验描述成留出集结论，但事实并非如此。原始产物会原样保留该文本，
# 因为被编辑过的审计记录就不再是原始记录。下方的说明会在本次运行实际产生的证据范围内重述相同结果；
# 两者之间的差异说明了为什么人在采取行动前仍需阅读摘要。

# %%
display(
    Markdown(
        "### What the captured run established\n\n"
        "The z-score ensemble raises mean cross-sectional IC from "
        f"{baseline['ic']:.4f} to {ensemble['ic']:.4f} and lowers validation Sharpe from "
        f"{baseline['sharpe']:.3f} to {ensemble['sharpe']:.3f}. Several ensemble folds carry "
        "negative IC where the baseline's stay positive. That is an association the run "
        "observed, not a mechanism it isolated, and the experiment produced no ensemble "
        "holdout result at all."
    )
)

# %% [markdown]
# <a id="where-the-turns-went"></a>
#
# ## 轮次花在了哪里
#
# 轨迹会记录每次工具调用，因此下方直方图反映的是运行实际耗费，而非主观印象。值得关注的是整体形状：
# 检查注册表和文件、发现并阅读技能，然后循环编写、编辑和运行一个实验脚本。若一次运行大多在阅读，
# 说明还没开始动手；若大多在执行，说明已经停止检查产物。
#
# 对于这类计数，应当追问其中有多少是智能体自身的特征。这些计数反映的是智能体在操作器提供的界面上
# 作出的选择：只有十种工具；每次 `read_skill` 调用读取一种技能，因此查阅五种技能需要调用五次；而
# bash 工具足够通用，整个实验只需调用一次。相同智能体若使用不同界面，会得到不同直方图。因此，这些
# 计数只能用于比较在此界面上的运行，不能概括智能体通常如何分配精力。

# %%
calls = [
    {"turn": e["turn"], "tool": e["name"]} for e in result["trace"] if e.get("type") == "tool_call"
]
hist = (
    pl.DataFrame(calls)
    .group_by("tool")
    .agg(pl.len().alias("n_calls"))
    .sort("n_calls", descending=True)
)

fig, ax = plt.subplots()
ax.barh(
    hist["tool"].to_list(),
    hist["n_calls"].to_list(),
    color=COLORS["blue"],
)
ax.invert_yaxis()
ax.bar_label(ax.containers[0], padding=3)
ax.set_xlabel("Tool calls")
ax.set_ylabel("Operator tool")
add_message_title(
    ax,
    "Tool calls by operator tool, in the pinned ETFs replay",
    subtitle="One bar per tool, sorted by call count; each bar carries its own count",
)
show_with_alt(
    fig,
    "Horizontal bar chart of how many times the run called each operator tool, sorted longest "
    "bar first and labelled with its own count. The top three bars are "
    + ", ".join(row["tool"] for row in hist.head(3).iter_rows(named=True))
    + ", and the remaining tools trail well behind them.",
)

# %%
skill_reads = [
    e["args"].get("name_or_path")
    for e in result["trace"]
    if e.get("type") == "tool_call" and e.get("name") == "read_skill"
]
print("Skills consulted:")
for s in skill_reads:
    print(f"  {s}")

# %% [markdown]
# <a id="result-vs-the-209-baseline"></a>
#
# ## 与 §20.9 基线结果比较
#
# 第 20 章根据留出集 Sharpe 对案例研究模型进行排名，LSTM 排名最高。智能体只在验证窗口上运行集成模型，
# 并说明了原因：注册表中只有 LSTM 有留出预测；要为其他三个模型系列生成留出预测，就必须全部重新训练，
# 成本比它实际运行的实验高出一个数量级。随后它匹配 LSTM 基线的回测规范，因此两行结果仅在所用信号上
# 不同，并使用 `ml4t.diagnostic.api` 计算 IC 和 Sharpe。该规范采用的资产配置已打印在上方表格之前。

# %%
comparison = pl.DataFrame(
    [
        {
            "model": name,
            "eval_basis": "validation",
            "ic_mean": row["ic"],
            "ic_ir": row["ic_ir"],
            "val_sharpe": row["sharpe"],
            "val_sharpe_ci_lo": row["sr_lo"],
            "val_sharpe_ci_hi": row["sr_hi"],
            "psr_pvalue": row["psr"],
            "max_drawdown": row["mdd"],
        }
        for name, row in etf_blocks.items()
    ]
)
comparison

# %% [markdown]
# 该表中的区间是回测产生的 Sharpe 区间，沿用运行本身的结果。IC 列还存在表中没有体现的不确定性问题。
# 操作器脚本使用五阶滞后 HAC 修正计算 IC t 统计量，而标签是 21 日前瞻收益，因此连续观测之间有 20 个
# 交易日重叠；五阶滞后无法覆盖这种重叠。若 HAC 修正未覆盖其要处理的依赖性，就不足以完成修正；本次
# 运行并未测量其偏差程度。
#
# 注册表为基线模型保存了 20 阶滞后结果，下方会与操作器结果并列打印；但轨迹中没有集成模型的 20 阶
# 滞后结果。因此无法比较两个模型的 IC 不确定性，比较只能依据点估计。

# %%
registry_lstm = next(
    row
    for entry in result["trace"]
    if entry.get("name") == "query_registry"
    for row in (entry.get("result") or {}).get("rows", [])
    if isinstance(row, dict)
    and row.get("config_name") == "lstm_h64"
    and row.get("split") == "validation"
    and "ic_t_hac" in row
)
print(f"Registry LSTM, 20-lag HAC:  t = {registry_lstm['ic_t_hac']:.4f}")
print(
    f"                            95% CI [{registry_lstm['ic_ci_lo']:.5f}, "
    f"{registry_lstm['ic_ci_hi']:.5f}]"
)
print(f"Operator script, 5-lag HAC: t = {baseline['t']:.4f}")

# %% [markdown]
# 两个面板将秩相关与投资组合表现分开，这正是本次运行要展示的重点。Sharpe 误差线表示操作器脚本记录的区间。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])
model_labels = [name.split(" (")[0].split("_")[0] for name in comparison["model"].to_list()]
axes[0].bar(
    model_labels,
    comparison["ic_mean"].to_list(),
    color=COLORS["blue"],
)
axes[0].set_ylabel("Mean cross-sectional IC")
axes[0].set_ylim(bottom=0)
axes[1].bar(
    model_labels,
    comparison["val_sharpe"].to_list(),
    color=COLORS["amber"],
)
axes[1].errorbar(
    model_labels,
    comparison["val_sharpe"].to_list(),
    yerr=[
        (comparison["val_sharpe"] - comparison["val_sharpe_ci_lo"]).to_list(),
        (comparison["val_sharpe_ci_hi"] - comparison["val_sharpe"]).to_list(),
    ],
    fmt="none",
    color=COLORS["neutral"],
    capsize=3,
)
axes[1].set_ylabel("Validation Sharpe ratio")
# 绘制 Sharpe 区间的目的就是显示下界是否低于零；若坐标轴从零开始，就会将这部分裁掉。
zero_line(axes[1])
axes[1].set_ylim(bottom=min(comparison["val_sharpe_ci_lo"].min(), 0) - 0.1)
for ax in axes:
    ax.tick_params(axis="x", labelrotation=30)
add_message_title(
    axes[0],
    "Rank correlation and validation Sharpe, by model",
    subtitle="Validation window only; Sharpe bars carry the intervals the run recorded",
)
show_with_alt(
    fig,
    "Two bar charts over the same models. On the left, mean cross-sectional IC, where the "
    "ensemble bar is the taller of the two. On the right, validation Sharpe ratio with "
    "confidence intervals against a dashed line at zero, where the ensemble bar is the shorter "
    "and its interval crosses that line while the baseline's stays above it.",
)

# %%
display(
    Markdown(
        f"**What the run found.** The ensemble reaches the higher rank correlation, "
        f"{ensemble['ic']:.4f} against the baseline's {baseline['ic']:.4f}, and the "
        f"lower Sharpe, {ensemble['sharpe']:.2f} "
        f"against {baseline['sharpe']:.2f}, a difference of "
        f"{ensemble['sharpe'] - baseline['sharpe']:+.2f}. Its Sharpe interval "
        f"[{ensemble['sr_lo']:.2f}, {ensemble['sr_hi']:.2f}] spans zero; the baseline's does "
        f"not."
    )
)

# %% [markdown]
# 轨迹中记录的智能体诊断是：集成模型的逐折 IC 在负值和显著正值之间波动，而基线模型的 IC 虽然较小，
# 但保持为正；`score_weighted_top_k` 配置器根据分数设定仓位，将这种不稳定性转化为投资组合损失。这是
# 运行观察到的相关关系，而不是被单独识别的机制；它也印证了第 20 章已经指出的现象：秩相关最高的模型
# 系列不一定有最高的投资组合 Sharpe，两者会在配置器环节分道扬镳。操作器并未被告知这些结论。
#
# **本次运行未能证明什么。** 这是验证窗口结果，而本章模型排名依据留出集，因此不能用它取代原排名。若要
# 生成集成模型的留出结果，需要注册表中包含所有三个组成模型的留出预测；目前并不具备。另一种方式是重新
# 训练三个模型系列，成本比操作器实际运行的实验高出一个数量级。智能体选择了较低成本的方案，明确说明了
# 这一点，并报告负面结果而非声称取得改善；这正是值得保留的行为。

# %% [markdown]
# <a id="second-case-study-us-firm-characteristics-209-mcap-quartile-filter"></a>
#
# ## 第二个案例研究：美国公司特征，§20.9 市值四分位筛选
#
# 在另一个案例研究上运行第二次操作器。使用相同操作器、技能仓库和库接口，只修改
# `RESEARCH_OPERATOR_CASE_STUDY` 和 `CASE_STUDY_TASKS` 条目。美国公司案例的 §20.9 下一步建议是：
#
# > *Filter the universe to the top three quartiles by market capitalization
# > and re-run to see how the Sharpe behaves under realistic capacity.*
#
# §20.1 指出，该策略中 Sharpe 最高的多头和空头部分都集中于小盘股，而且验证集和留出集上都如此；
# 因此，其主要指标涉及的股票可能无法按相应规模交易。待检验假设是：移除市值最低四分位的股票会显著
# 降低 Sharpe。

# %%
us_firms = json.loads(US_FIRMS_TRACE.read_text())

print(f"model:          {us_firms['model']}")
print(f"case study:     {us_firms.get('case_study', '(unset)')}")
print(f"turns:          {us_firms['iterations']}")
print(f"tokens (in):    {us_firms['total_in_tokens']:>12,}")
print(f"tokens (out):   {us_firms['total_out_tokens']:>12,}")
print(f"elapsed:        {us_firms['elapsed_s']:.0f}s")
print(f"approx cost:    {_human_money(us_firms)}")

# %% [markdown]
# 原始操作器产物会保持不变，以供审计。其解读夸大了信号层面股票池筛选所能识别的内容，因此面向读者的
# 重放说明会按实际评估范围标注实验。

# %%
display(
    Markdown(
        "### Captured validation sensitivity\n\n"
        "The pinned operator filtered existing validation predictions to the "
        "top three market-cap quartiles and reran the same backtest specification. "
        "It did not retrain the model or estimate market impact. The following "
        "results therefore measure sensitivity to a capacity-oriented signal "
        "screen, not the return of a scalable implementation."
    )
)

# %% [markdown]
# 智能体摘要以 Markdown 表格报告比较结果。解析该表格可使下方图表与捕获记录保持一致：操作器脚本的
# 完整输出超出了捕获的 stdout 范围，因此摘要是唯一完整记录；若将数值重新输入 Notebook，就会在产物
# 旁边创建第二份副本，而且没有任何机制保证两者同步。


# %%
def _summary_table(summary: str) -> dict[str, tuple[float, float]]:
    """将智能体的 Markdown 结果表解析为 {metric: (baseline, filtered)}。"""
    parsed: dict[str, tuple[float, float]] = {}
    for line in summary.splitlines():
        cells = [c.replace("*", "").replace("\u2212", "-").strip() for c in line.split("|")]
        if len(cells) < 5:
            continue
        numbers = [re.match(r"-?[\d,.]+", c) for c in cells[2:4]]
        if all(numbers) and cells[1]:
            parsed[cells[1]] = tuple(float(m.group().replace(",", "")) for m in numbers)
    return parsed


# %%
us_metrics = _summary_table(us_firms["final_summary"])
us_firms_comparison = pl.DataFrame(
    [
        {
            "metric": metric,
            "baseline_full_universe": before,
            "top3_quartile_mcap": after,
            "change_pct": round((after - before) / abs(before) * 100, 1) if before else None,
        }
        for metric, (before, after) in us_metrics.items()
    ]
)
us_firms_comparison

# %%
us_panels = ["Sharpe", "IC mean (HAC)", "Assets/period"]
fig, axes = plt.subplots(len(us_panels), 1, figsize=FIGSIZE["grid_3x2"])
for ax, metric in zip(axes, us_panels, strict=True):
    before, after = us_metrics[metric]
    ax.barh(
        ["Full universe", "Top 3 quartiles"],
        [before, after],
        color=[COLORS["neutral"], COLORS["blue"]],
    )
    ax.bar_label(ax.containers[0], padding=3)
    ax.set_xlabel(metric)
    ax.set_xlim(left=0)
    ax.invert_yaxis()
add_message_title(
    axes[0],
    "Full universe against the top three market-cap quartiles",
    subtitle="Validation-window signal filter; no retraining and no impact-cost estimate",
)
show_with_alt(
    fig,
    "Three stacked panels, each comparing the full universe against the top three market-cap "
    "quartiles on one measure: " + ", ".join(us_panels) + ". In each panel the filtered bar is "
    "the shorter of the two, and both bars carry their own value as a label.",
)

# %%
display(
    Markdown(
        "**What the filter did.** Removing the smallest quartile takes "
        f"{abs((us_metrics['Assets/period'][1] - us_metrics['Assets/period'][0]) / us_metrics['Assets/period'][0]):.0%}"
        f" of the universe with it. Sharpe falls from {us_metrics['Sharpe'][0]:.2f} to "
        f"{us_metrics['Sharpe'][1]:.2f}, mean IC from {us_metrics['IC mean (HAC)'][0]:.3f} to "
        f"{us_metrics['IC mean (HAC)'][1]:.3f}, and maximum drawdown deepens from "
        f"{us_metrics['Max Drawdown'][0]:.0%} to {us_metrics['Max Drawdown'][1]:.0%}. Turnover "
        "barely moves."
    )
)

# %% [markdown]
# 策略的验证结果会显著受到其不再允许持有的股票影响。这正是 §20.9 建议试图检验的发现，同时还要注意
# 智能体指出的两项限制。
#
# 筛选作用于信号，而不是重新训练的模型，因此此处无法说明在大盘股范围上拟合的模型会有什么表现。此处
# 也没有估算市场冲击，所以衡量的是对容量筛选的敏感性，而非可扩展实现能够获得的收益。换手率几乎不变
# 就是线索：信号筛选不会改变投资组合构建方式，只会改变哪些股票符合条件。
#
# 此处容易联想到基本定律，但应仔细理解它的含义。它将投资组合信息比率与信号 IC 及独立下注次数联系
# 起来，因此在 IC *固定*时，缩小股票池会降低信息比率。它并不预测 IC 本身会下降，也没有说明回撤会
# 如何变化。本次实验中两者都发生了变化，且都是独立的经验结果：筛选不仅缩小了股票池，也改变了其中
# 包含的公司；本实验无法将这两种影响分开。
#
# 智能体提出的自然后续实验是：**在筛选后的股票池上重新训练**，而不是只对现有预测进行信号筛选，
# 以检验模型能否在原始训练股票池中被小盘信号稀释的大盘股中找到 alpha。

# %% [markdown]
# <a id="two-case-studies-side-by-side"></a>
#
# ## 并列比较两个案例研究
#
# 两个案例研究都使用相同的操作器循环、技能和库。只修改了 `RESEARCH_OPERATOR_CASE_STUDY` 和任务配置。
# 两个结果各不相同，操作器都予以记录。

# %% [markdown]
# 每行的 Sharpe 对应于该运行进行改动前后的验证 Sharpe：ETF 案例比较基线与集成，美国公司案例比较
# 完整股票池与筛选后股票池。两组数值都来自上方章节所用的同一份解析记录，因此表格中没有手动输入的
# 第二份数值副本。

# %%
us_sharpe_before, us_sharpe_after = us_metrics["Sharpe"]
runs = [
    {
        "case_study": "etfs",
        "next_step": "Ensemble GBM+TabDL+CAE",
        "turns": result["iterations"],
        "tokens_in": result["total_in_tokens"],
        "tokens_out": result["total_out_tokens"],
        "elapsed_s": result["elapsed_s"],
        "cost_usd": _run_cost(result),
        "val_sharpe_before": round(baseline["sharpe"], 2),
        "val_sharpe_after": round(ensemble["sharpe"], 2),
        "outcome": "no improvement; diagnosed the gap between IC and Sharpe",
    },
    {
        "case_study": "us_firm_characteristics",
        "next_step": "Top-3-quartile mcap filter",
        "turns": us_firms["iterations"],
        "tokens_in": us_firms["total_in_tokens"],
        "tokens_out": us_firms["total_out_tokens"],
        "elapsed_s": us_firms["elapsed_s"],
        "cost_usd": _run_cost(us_firms),
        "val_sharpe_before": round(us_sharpe_before, 2),
        "val_sharpe_after": round(us_sharpe_after, 2),
        "outcome": "Sharpe falls once the smallest quartile is excluded",
    },
]
pl.DataFrame(runs)

# %% [markdown]
# <a id="what-this-demonstrates-for-chapter-24"></a>
#
# ## 本例对第 24 章的说明
#
# 1. **库本身就是工具。** 操作器不会直接导入任何 `ml4t.*` 内容。LLM 认为合适时，会通过 `run_bash`
#    调用库函数。智能体阅读 `validation/evaluate-factor` 和 `concepts/information-coefficient`，
#    并遵循 `## Production Implementation` 部分后，调用了 `cross_sectional_ic_series` 和
#    `compute_ic_hac_stats`。
# 2. **技能是任务专用知识，而非智能体运行框架。** `list_skills` 为每个文件返回一行摘要；智能体选了
#    五个并分别调用 `read_skill`。系统提示词中不包含技能内容，所有内容均按需提取。
# 3. **操作器是精简循环。** `ro.run_operator()` 主要负责分派模式并记录结果；领域逻辑保留在技能和库中。
#    在明确的任务和工具约束下，LLM 会利用注册表、技能和库作为依据，自主选择运行哪个实验、如何构建
#    集成，以及匹配哪种回测规范。
# 4. **负面结果也是一等结果。** 智能体没有臆造改善，而是诊断了 IC 与 Sharpe 的差距，并通过
#    `done()` 报告了有依据的“没有改善”，符合 §20.9 规定的实践工作流纪律。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **操作器是通用的，知识则不是。** 同一个循环处理了两个案例研究，只有任务描述发生变化。技能承载
#    方法，库负责计算，两者都不放在操作器提示词中。
# 2. **当实验空间开放时，通用工具胜过预先枚举动作。** 本章前面的预测智能体只有两个动作，因为两种
#    已经足够。一个研究后续操作通常是小程序；要为九个案例研究预先枚举所有值得编写的程序是不可能的。
# 3. **按需提取的知识可以扩展，提示词中的知识则不行。** 智能体列出可用技能，选择其中少数并只阅读
#    这些内容。技能语料可以增长，而系统提示词无需同步增长。
# 4. **应该检查智能体是否如实报告负面结果。** 两次运行都发现结果不如预期，并明确说明。臆造改善的
#    智能体比没有智能体更糟，因为它的输出看起来正是你想要的结果。
# 5. **应将智能体自己的结论与其证据对照阅读。** ETF 摘要把验证实验描述成留出集结论。数字是正确的，
#    但其上的主张不正确；这种过度声称可以通过所有自动检查，只有人阅读时才能发现。
# 6. **轨迹才是交付物。** 每条命令、输出和决策都记录在磁盘上，因此自主运行不只是可重复，还可以复核。
#
# **当前实现的已知局限。** 两次运行、一个模型、两个案例研究：无法据此知道操作器有多大概率产出有用
# 结果。两个实验都没有重新训练模型，因此衡量的都是现有信号的敏感性，而非针对新设置拟合的模型表现。
# 实时运行会以主机用户的权限执行模型提供的 shell 命令；上文提到的防护措施只是便利限制，并非沙箱。
#
# **读者可尝试的后续操作**：
#
# - **尝试其他案例研究。** 设置 `RESEARCH_OPERATOR_CASE_STUDY=us_firm_characteristics`（或九个
#   案例研究中的任意一个），并向 `CASE_STUDY_TASKS` 添加一段 §20.9 任务说明。
# - **尝试其他模型。** 将 `RESEARCH_OPERATOR_MODEL` 设为任意兼容 OpenAI 的端点；此处模型成本只是
#   示例，很快会过时。
# - **添加技能。** 在 `~/ml4t/skills/{category}/` 下添加带标准 frontmatter 的 `SKILL.md`；
#   `list_skills` 会在运行时发现它，无需修改代码。
# - **推广有效模式。** 若实验得到了经验证的改善（本例没有），智能体轨迹可作为设计记录，用于升级
#   案例研究注册表中的主配置。
#
# **书中对应内容**：第 24 章 §24.8 将此操作器定位为 §24.6–§24.7 预测工作流在生产端的对应形式。

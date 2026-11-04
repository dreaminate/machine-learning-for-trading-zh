"""How many merges back each job's last completed conclusion on `main` sits.

The run-level conclusion is the wrong instrument for "is `main` green", and this
script exists because reading it that way was wrong for eleven hours on
2026-09-12. `Tests` collapses a burst of merges to the newest tree
(`.github/workflows/test.yml`), so a superseded run ends `cancelled` and carries no
verdict. When merges land faster than the slowest jobs finish, every run in the
list reads `cancelled` and the newest run that *does* carry a conclusion can be
many merges old - on that night it was a `failure` ten merges back, on one job,
already superseded by a pass. A summary that reads the top of the run list sees
either nothing or that stale red, and neither is the state of `main`.

The jobs are the instrument. A job that completed on the current tip has reported
on it whatever its run did afterwards, and a job whose newest completed conclusion
belongs to an older commit has reported on nothing since - which is a coverage
gap, not a failure, and it is invisible in every view that reports colours.

Lag is counted in merges rather than in hours on purpose: a quiet weekend is not a
gap, and an hour of heavy merging is.

    gh auth status && python .github/scripts/ci_job_lag.py --max-lag 4

Exit status: 0 when every job is within the threshold, 1 when one is not, 2 when
the data could not be read.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass

REPO = "stefan-jansen/machine-learning-for-trading"
WORKFLOW = "Tests"
BRANCH = "main"

# 在矩阵展开前被跳过的矩阵任务，会按未展开表达式而非任务名报告。
# 它没有指定任何实际任务，因此计入它会为从未运行的东西报告永久缺口。
UNEXPANDED = ("${{", "matrix.")

# `cancelled` 表示没有结论，这正是此处要讨论的问题。`skipped` 则是一种结论，
# 但仅因为这里读取的是 `main`。
#
# `test.yml` 的 `Build dynamic matrices` 步骤会在 `main` 上强制运行整个矩阵：
# `main_push` 和 `after_docker` 都设置 `all="true"`，绕过路径过滤器。其注释解释了原因：
# “路径过滤器是为 PR 节省资源：跳过 PR 差异不可能破坏的任务。在 `main` 上，这种节省
# 没有收益，却会丢失信号……十个 Notebook 任务曾在 `main` 上长期失败，却无处报告。”
# 因此，`main` 上的跳过很少见，而且反映真实情况；同样的跳过若发生在拉取请求上，
# 则意味着过滤器判断差异不可能影响该任务，只是节省资源，并非对目录树状态作出判断。
#
# 量级如下：`case_studies/utils/` 下的差异会匹配 `shared` 过滤器，将矩阵扩展到 37 个任务；
# 仅限某个章节目录的差异只运行 1 个任务。若报告将两者都视为完整覆盖，就会把 36 个缺口
# 读成零，这正是那条注释要记录的失败。
NO_VERDICT = {"cancelled", None, "", "null"}


@dataclass(frozen=True)
class JobRow:
    sha: str
    name: str
    status: str
    conclusion: str | None
    completed_at: str | None


def newest_verdicts(rows: list[JobRow], main_shas: list[str]) -> dict[str, tuple[str, str, int]]:
    """按任务返回最近一次已完成且未取消的结论，以及它落后的合并次数。

    “最近”按 `main_shas` 中的位置判断，而非时间戳：较早启动的运行可能较晚完成，
    此处要回答的是结论对应哪个提交。
    """
    depth = {sha: i for i, sha in enumerate(main_shas)}
    best: dict[str, tuple[str, str, int]] = {}
    for row in rows:
        if any(token in row.name for token in UNEXPANDED):
            continue
        if row.status != "completed" or row.conclusion in NO_VERDICT:
            continue
        lag = depth.get(row.sha)
        if lag is None:
            # 不在 `main` 上。这是防止计入拉取请求运行的第二道防护，也是关键的一道：
            # PR 只运行其差异涉及的任务，因此跳过表示“这份差异不需要此任务”，
            # 绝不表示“此任务已经测试了这棵目录树”。在 PR 上，两种理解一致，
            # 合并后却会分离；本报告要展示的正是这一缺口。造成该缺口的五次合并中，
            # 有四次在 PR 阶段正确地跳过了这六个任务。
            continue
        if row.name not in best or lag < best[row.name][2]:
            best[row.name] = (row.sha, row.conclusion, lag)
    return best


def _gh_lines(path: str, jq: str) -> list[str]:
    """为 `gh api --paginate` 添加 jq 投影，并按行读取结果。

    不按 JSON 读取：`--paginate` 为每页拼接一个文档，调用者若重新组装，
    就必须按同样可能出现在字符串值中的花括号边界分割。
    在 `gh` 中投影为行，可以避免另写这样的解析器。
    """
    out = subprocess.run(
        ["gh", "api", path, "--paginate", "-q", jq],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"gh api {path} failed: {out.stderr.strip()[:400]}")
    return [line for line in out.stdout.splitlines() if line.strip()]


def fetch_rows(runs_to_scan: int) -> tuple[list[JobRow], list[str]]:
    """`main` 的 `Tests` 运行及其任务。

    `branch=main` 是防止计入拉取请求运行的两道防护中的第一道：
    PR 运行带有自己的头部分支，API 过滤器会将其排除。
    2026-09-12 的验证显示，过滤后的页面中 100 条记录全部位于 `main`，
    未过滤的页面则大多来自功能分支。
    """
    runs = [
        line.split("\t")
        for line in _gh_lines(
            f"repos/{REPO}/actions/runs?branch={BRANCH}&per_page=100",
            r'.workflow_runs[] | select(.name=="' + WORKFLOW + r'") | "\(.id)\t\(.head_sha)"',
        )
    ][:runs_to_scan]

    rows: list[JobRow] = []
    for run_id, sha in runs:
        for line in _gh_lines(
            f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100",
            r'.jobs[] | "\(.name)\t\(.status)\t\(.conclusion)\t\(.completed_at)"',
        ):
            name, status, conclusion, completed_at = line.split("\t")
            rows.append(
                JobRow(
                    sha=sha,
                    name=name,
                    status=status,
                    conclusion=None if conclusion == "null" else conclusion,
                    completed_at=None if completed_at == "null" else completed_at,
                )
            )
    return rows, [sha for _id, sha in runs]


def main_history(depth: int) -> list[str]:
    """`main` 的提交，按从新到旧排列。

    按顺序尝试，因为脚本运行的三种上下文对同一历史使用不同名称：
    正常工作目录中有 `origin/main`，通过 `actions/checkout` 检出 main 时有本地 `main`，
    而分离检出时只有 `HEAD`。错误的引用不是值得采用的回退，
    因此三者必须属于同一分支，否则运行失败。
    """
    for ref in (f"origin/{BRANCH}", BRANCH, "HEAD"):
        out = subprocess.run(
            ["git", "log", ref, "--format=%H", f"-{depth}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0 and out.stdout.split():
            return out.stdout.split()
    raise RuntimeError(f"no git history for {BRANCH} (tried origin/{BRANCH}, {BRANCH}, HEAD)")


def report(verdicts: dict[str, tuple[str, str, int]], max_lag: int) -> int:
    if not verdicts:
        print("no completed job conclusions found on main in the scanned window")
        return 1

    # 报告所覆盖语料的广度。`main` 强制运行整个矩阵，因此数量明显低于通常的 37 本身就是信号。
    # 这与同一注释记录的情况一致：“28 个任务中约 26 个被跳过，绿色徽章反映的只是实际运行的一两个。”
    print(f"{len(verdicts)} jobs on main, lag in merges behind the tip\n")
    width = max(len(name) for name in verdicts)
    over = []
    for name in sorted(verdicts):
        sha, conclusion, lag = verdicts[name]
        flag = "  <-- stale" if lag > max_lag else ""
        print(f"{name:<{width}}  {conclusion:<8} {lag:>3} merges back  {sha[:8]}{flag}")
        if lag > max_lag:
            over.append((name, lag))

    failing = sorted(
        (name, v[0]) for name, v in verdicts.items() if v[1] not in {"success", "skipped"}
    )
    print()
    if failing:
        print(f"{len(failing)} job(s) whose newest verdict is not a pass:")
        for name, sha in failing:
            print(f"  {name} on {sha[:8]}")
    if over:
        print(f"{len(over)} job(s) more than {max_lag} merges behind main's tip:")
        for name, lag in sorted(over, key=lambda pair: -pair[1]):
            print(f"  {name} at {lag}")
        print("Nothing has run these on the trees merged since. See ml4t/agent-workspace#1166.")
        return 1
    print(f"every job has reported within {max_lag} merges of main's tip")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # 阈值 4 来自 2026-09-12 的实测：在一个繁忙晚间，37 个任务中有 31 个落后 1 次合并，
    # 最耗时的六个落后 5 次，因此 4 可以区分“矩阵运行期间又有合并”与“这些任务一直跟不上”。
    parser.add_argument("--max-lag", type=int, default=4)
    parser.add_argument("--runs", type=int, default=25, help="how many main Tests runs to scan")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows, run_shas = fetch_rows(args.runs)
        history = main_history(max(len(run_shas) * 2, 40))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    return report(newest_verdicts(rows, history), args.max_lag)


if __name__ == "__main__":
    raise SystemExit(main())

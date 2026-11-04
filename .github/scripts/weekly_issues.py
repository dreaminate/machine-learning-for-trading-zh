#!/usr/bin/env python3
"""File, reopen and close one issue per failing weekly notebook or data source.

The repository carried a single permanently open ``weekly-flake`` issue for weeks,
for two reasons that have nothing to do with each other.

The title was the test class. Both weekly jobs parsed their JUnit report with
``new RegExp(`${name}="([^"]*)"`)`` applied to the whole ``<testcase ...>`` tag, and
``classname="`` contains the substring ``name="``. Every failure deduped onto
``weekly-flake: tests.test_chapter_notebooks``, so no issue ever named the notebook
that failed.

Nothing ever closed an issue. Both jobs only created and commented, so a flake that
got fixed left a standing open issue with no path back to closed.

Parsing and the transitions live here, in one module with tests, rather than as two
copies of a regex and two copies of an issue loop inside workflow YAML. The YAML
regex is what produced the wrong titles, and nothing in a workflow file can be run
against a case.

What must stay true, and what the tests pin:

- A failure opens one issue, or comments on the one that exists, or reopens the one
  that was closed. It never opens a second issue for the same id.
- A notebook that *executed and passed* closes its issue.
- A skip is not a pass. A missing report is not a pass. A failure to list the
  existing issues is not a pass. None of them closes anything, and the last two
  exit non-zero so the job surfaces them.
- An unchanged failure comments once per run and does not duplicate the issue. A
  re-run of the same workflow run does not comment twice, because a comment already
  reporting that run's URL is not repeated.
- The issues filed under the old class-name titles are retired once, by this code
  rather than by hand. They are closed as `not_planned`, never as `completed`: a
  title repair is not an executed successful run, and conflating the two would
  record that a notebook passed when nothing ran.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree

ID_STYLES = ("notebook", "drift")
API = "https://api.github.com"

# 有缺陷的解析器为每个失败都将测试类放进标题。数周以来，每个前缀下的一个议题
# 吸收了每周的所有失败（章节任务对应 #1046）。没有任何 Notebook 或来源 ID 会匹配这些标题，
# 因此关闭路径无法触及它们，它们会一直保持打开，与准确议题并存。
LEGACY_IDS = {
    "weekly-flake": "tests.test_chapter_notebooks",
    "external-drift": "tests.test_external_drift",
}


class ReportMissing(RuntimeError):
    """pytest 步骤未写入 JUnit 报告，因此无法获知任何 Notebook 的情况。"""


def testcase_id(name: str, style: str) -> str:
    """将 pytest 测试用例名称缩减为议题标题所用的 ID。

    ``test_chapter_notebook[22_rag/02_x.py]`` -> ``22_rag/02_x.py``
    ``test_etf_yahoo_reachable``              -> ``etf_yahoo``
    """
    if style == "notebook":
        start = name.find("[")
        if start == -1 or not name.endswith("]"):
            return name
        return name[start + 1 : -1]
    if style == "drift":
        return name.removeprefix("test_").removesuffix("_reachable")
    msg = f"unknown id style {style!r}; expected one of {ID_STYLES}"
    raise ValueError(msg)


def classify(xml: str, style: str) -> dict[str, list[str]]:
    """将 JUnit 报告中的每个测试用例划分为失败、通过或跳过的 ID。"""
    root = ElementTree.fromstring(xml)
    outcomes: dict[str, list[str]] = {"failed": [], "passed": [], "skipped": []}
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            continue
        case_id = testcase_id(name, style)
        if case.find("failure") is not None or case.find("error") is not None:
            bucket = "failed"
        elif case.find("skipped") is not None:
            bucket = "skipped"
        else:
            bucket = "passed"
        if case_id not in outcomes[bucket]:
            outcomes[bucket].append(case_id)
    # 某个参数化用例若先失败、重运行后通过，仍应报告为失败：pytest-rerunfailures
    # 将失败尝试与成功重试写成独立测试用例，而同一个 ID 不能落入两类。
    outcomes["passed"] = [i for i in outcomes["passed"] if i not in outcomes["failed"]]
    outcomes["skipped"] = [
        i
        for i in outcomes["skipped"]
        if i not in outcomes["failed"] and i not in outcomes["passed"]
    ]
    return outcomes


def read_outcomes(junit: Path, style: str) -> dict[str, list[str]]:
    if not junit.exists():
        msg = (
            f"{junit} does not exist. The pytest step wrote no report, so no notebook "
            f"can be said to have passed and nothing is closed."
        )
        raise ReportMissing(msg)
    return classify(junit.read_text(), style)


def owned_issue(issues: list[dict], title: str) -> dict | None:
    """某个标题对应的唯一议题。

    排除拉取请求，因为 ``GET /issues`` 也会返回它们。
    同名议题中，打开的优先于已关闭的；若有两个打开的，则较新的优先，
    使历史重复议题不会导致评论被发到无人阅读的讨论中。
    """
    candidates = [i for i in issues if i.get("title") == title and not i.get("pull_request")]
    if not candidates:
        return None
    return max(candidates, key=lambda i: (i.get("state") == "open", i.get("number", 0)))


def already_reported(comments: list[str], run_url: str) -> bool:
    """是否已在此议题中评论过本次运行？

    失败任务重新运行时保持相同运行 ID；若不检查，任务重运行就会在每个尚未关闭的议题中
    再次发布同一条“再次失败”的消息。

    匹配需要边界。运行 URL 以运行 ID 结尾，普通子串测试会让 `.../runs/1`
    匹配讨论 `.../runs/10` 的评论，从而抑制真实通知，而非重复通知。
    错误抑制是两种错误中更糟的一种，因此 URL 后的字符必须为非数字。
    """
    if not run_url:
        return False
    for body in comments:
        start = 0
        while (at := body.find(run_url, start)) != -1:
            after = at + len(run_url)
            if after >= len(body) or not body[after].isdigit():
                return True
            start = after
    return False


def reconcile(
    outcomes: dict[str, list[str]],
    issues: list[dict],
    prefix: str,
    run_url: str,
    intro: str = "",
    comments: dict[int, list[str]] | None = None,
) -> list[dict]:
    """将本次运行应执行的写入表示为数据，供测试读取。

    返回 ``{"action", ...}`` 列表，顺序即必须执行的顺序：重新打开先于解释原因的评论，
    关闭说明评论先于关闭操作。``comments`` 将议题编号映射到已有评论正文；
    条目为空或缺失，意味着没有已知评论，不抑制任何内容。
    """
    actions: list[dict] = []
    comments = comments or {}

    for case_id in outcomes["failed"]:
        title = f"{prefix}: {case_id}"
        existing = owned_issue(issues, title)
        if existing is None:
            actions.append(
                {
                    "action": "create",
                    "title": title,
                    "labels": [prefix],
                    "body": (
                        f"{intro}\n\n`{case_id}`\n\nRun: {run_url}\n\n"
                        f"This issue is opened, commented and closed by the weekly "
                        f"workflow. It closes on the first run in which this executes "
                        f"and passes, so an open one means a standing failure. A skipped "
                        f"run does not close it."
                    ).strip(),
                }
            )
            continue
        seen = already_reported(comments.get(existing["number"], []), run_url)
        if existing["state"] == "closed":
            actions.append({"action": "reopen", "number": existing["number"]})
            if not seen:
                actions.append(
                    {
                        "action": "comment",
                        "number": existing["number"],
                        "body": f"Failed again after closing: {run_url}",
                    }
                )
        elif not seen:
            actions.append(
                {
                    "action": "comment",
                    "number": existing["number"],
                    "body": f"Failed again in the weekly run: {run_url}",
                }
            )

    for case_id in outcomes["passed"]:
        existing = owned_issue(issues, f"{prefix}: {case_id}")
        if existing is None or existing["state"] != "open":
            continue
        actions.append(
            {
                "action": "comment",
                "number": existing["number"],
                "body": f"Passed in the weekly run: {run_url}. Closing; it reopens if it fails again.",
            }
        )
        actions.append({"action": "close", "number": existing["number"]})

    actions += retire_legacy(issues, prefix, run_url, outcomes["failed"])
    return actions


def retire_legacy(issues: list[dict], prefix: str, run_url: str, failed: list[str]) -> list[dict]:
    """一次性关闭本解析器所替代的、以类名命名的议题，并保留其讨论历史。

    以 ``not_planned`` 关闭：标题有误与 Notebook 执行并通过不是同一事件，
    ``completed`` 只用于后者。关闭而非重命名议题，使评论历史仍留在关注者能够找到的地方，
    并在评论中说明准确议题的位置。
    """
    legacy_id = LEGACY_IDS.get(prefix)
    if legacy_id is None:
        return []
    existing = owned_issue(issues, f"{prefix}: {legacy_id}")
    if existing is None or existing["state"] != "open":
        return []
    if failed:
        where = "The failures it collected are now tracked per id: " + ", ".join(
            f"`{prefix}: {case_id}`" for case_id in failed
        )
    else:
        where = (
            "Nothing failed in this run, so there is no accurate issue to point at yet. "
            "One opens per failing id from here on."
        )
    return [
        {
            "action": "comment",
            "number": existing["number"],
            "body": (
                f"Retiring this issue. Its title is the pytest class rather than the "
                f'notebook, because the workflow read the `name="` inside '
                f'`classname="`, so every weekly failure deduped onto this one thread '
                f"and none of them named what failed.\n\n{where}\n\nClosing as not "
                f"planned rather than completed: the title was wrong, which is not the "
                f"same thing as a notebook running and passing. Nothing here is "
                f"deleted, and the comments above stay as the record.\n\nRun: {run_url}"
            ),
        },
        {"action": "close_not_planned", "number": existing["number"]},
    ]


class Issues(Protocol):
    def list_by_label(self, label: str) -> list[dict]: ...
    def comments(self, number: int) -> list[str]: ...
    def create(self, title: str, body: str, labels: list[str]) -> int: ...
    def comment(self, number: int, body: str) -> None: ...
    def set_state(self, number: int, state: str, reason: str | None = None) -> None: ...


class RestIssues:
    """通过 urllib 使用 GitHub 议题 API，使任务无需额外依赖。"""

    def __init__(self, repo: str, token: str) -> None:
        self.repo = repo
        self.token = token

    def _call(self, method: str, path: str, payload: dict | None = None) -> object:
        request = urllib.request.Request(  # noqa: S310 - 固定的 HTTPS API 主机
            f"{API}{path}",
            method=method,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return json.loads(response.read() or "null")

    def list_by_label(self, label: str) -> list[dict]:
        # 使用 state=all，并列举而非搜索：搜索索引最多滞后一分钟，因此任务刚创建的议题
        # 可能返回为不存在，进而被重复创建。也列出已关闭议题，因为反复出现失败与恢复的 Notebook
        # 应对应一个可重新打开的讨论，而非每个星期一都创建新议题。
        out: list[dict] = []
        page = 1
        while True:
            batch = self._call(
                "GET",
                f"/repos/{self.repo}/issues?state=all&labels={label}&per_page=100&page={page}",
            )
            if not batch:
                return out
            out.extend(batch)
            page += 1

    # 评论端点按从旧到新返回，且不接受排序参数，因此第 1 页是最早的一百条评论。
    # 对超过一百条评论的讨论，只读此页会漏掉所有近期运行 URL，任务重运行就会发布重复评论，
    # 而此查询正是为了防止重复。应分页读取至末尾，同时设定上限，
    # 避免异常讨论使一次去重检查变成数百次请求。
    COMMENT_PAGE_CAP = 20

    def comments(self, number: int) -> list[str]:
        out: list[str] = []
        for page in range(1, self.COMMENT_PAGE_CAP + 1):
            batch = self._call(
                "GET",
                f"/repos/{self.repo}/issues/{number}/comments?per_page=100&page={page}",
            )
            if not batch:
                return out
            out.extend(c.get("body") or "" for c in batch)
            if len(batch) < 100:
                return out
        print(
            f"::warning::#{number} has more than {self.COMMENT_PAGE_CAP * 100} comments; "
            f"only the first were read, so a duplicate comment is possible"
        )
        return out

    def create(self, title: str, body: str, labels: list[str]) -> int:
        created = self._call(
            "POST", f"/repos/{self.repo}/issues", {"title": title, "body": body, "labels": labels}
        )
        return created["number"]

    def comment(self, number: int, body: str) -> None:
        self._call("POST", f"/repos/{self.repo}/issues/{number}/comments", {"body": body})

    def set_state(self, number: int, state: str, reason: str | None = None) -> None:
        payload: dict = {"state": state}
        if reason:
            payload["state_reason"] = reason
        self._call("PATCH", f"/repos/{self.repo}/issues/{number}", payload)


def apply(actions: list[dict], client: Issues) -> list[str]:
    """执行计划中的写入，并为每项返回一行日志。"""
    log = []
    for action in actions:
        kind = action["action"]
        if kind == "create":
            number = client.create(action["title"], action["body"], action["labels"])
            log.append(f"opened #{number} {action['title']}")
        elif kind == "comment":
            client.comment(action["number"], action["body"])
            log.append(f"commented #{action['number']}")
        elif kind == "reopen":
            client.set_state(action["number"], "open")
            log.append(f"reopened #{action['number']}")
        elif kind == "close":
            client.set_state(action["number"], "closed", "completed")
            log.append(f"closed #{action['number']} as completed")
        elif kind == "close_not_planned":
            client.set_state(action["number"], "closed", "not_planned")
            log.append(f"closed #{action['number']} as not planned")
        else:
            msg = f"unknown action {kind!r}"
            raise ValueError(msg)
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--id-style", choices=ID_STYLES, required=True)
    parser.add_argument("--prefix", required=True, help="issue title prefix and label")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run-url", default="")
    parser.add_argument("--intro", default="")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the planned writes and make none"
    )
    args = parser.parse_args(argv)

    try:
        outcomes = read_outcomes(args.junit, args.id_style)
    except ReportMissing as exc:
        # 不算通过。以非零状态退出，让任务显示问题，
        # 而非依据一份从未写入的报告声称本周没有失败。
        print(f"::error::{exc}")
        return 2
    print(json.dumps(outcomes, indent=2))

    if args.dry_run:
        for action in reconcile(outcomes, [], args.prefix, args.run_url, args.intro):
            print(f"would {action['action']}: {action.get('title') or action.get('number')}")
        return 0

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token or not args.repo:
        print("::error::GITHUB_TOKEN and --repo are required to touch issues")
        return 2

    client = RestIssues(args.repo, token)
    try:
        issues = client.list_by_label(args.prefix)
    except (OSError, ValueError) as exc:
        # 捕获 OSError，而非仅 URLError：urlopen 的套接字超时或 DNS 失败会以普通 OSError 到达；
        # ValueError 则覆盖响应正文不是 API 承诺的 JSON 的情况。任一情况都会使议题状态未知。
        # 若按“议题不存在”采取行动，就会为每个已有议题创建重复项，因此不写入任何内容。
        print(f"::error::could not list `{args.prefix}` issues, so nothing was changed: {exc}")
        return 2

    # 只为本次运行可能写入的议题获取评论：标题与失败 ID 匹配的议题，以及旧讨论。
    # 因此，没有问题的一周不会产生额外请求。
    wanted = {f"{args.prefix}: {case_id}" for case_id in outcomes["failed"]}
    legacy = LEGACY_IDS.get(args.prefix)
    if legacy:
        wanted.add(f"{args.prefix}: {legacy}")
    comments: dict[int, list[str]] = {}
    for issue in issues:
        if issue.get("title") in wanted and not issue.get("pull_request"):
            try:
                comments[issue["number"]] = client.comments(issue["number"])
            except (OSError, ValueError) as exc:
                # 不知道是否报告过，并不等于知道尚未报告；但此处判断错误的代价只是一条重复评论，
                # 因此继续运行，而非因一条通知而失败。
                print(f"::warning::could not read comments on #{issue['number']}: {exc}")

    plan = reconcile(outcomes, issues, args.prefix, args.run_url, args.intro, comments)
    for line in apply(plan, client):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

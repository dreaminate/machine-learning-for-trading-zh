#!/usr/bin/env python3
"""Refresh the courses, workshops, and free lessons block in README.md.

Every offering this repository advertises is scheduled on Maven, and a date in
a README goes stale silently. The July 30, 2026 reader's guide sat at the top of
this file for four weeks after it ran, and readers kept signing up for it.

So the offerings are not written by hand. The public instructor profile at
https://maven.com/stefan-jansen embeds the schedule as JSON in its Next.js
payload, needs no authentication, and is the same record the Maven pages
themselves render. This script reads it, drops everything already past, and
rewrites one marked region of README.md:

    <!-- offerings:all start -->  ... <!-- offerings:all end -->

There used to be a second region, a one-line "Next free session" callout under the
intro. A cron that runs daily cannot keep a callout about a session that starts at
11:00 ET honest: it reads as "next" for about twenty hours after it has happened,
which it did on the Sep 30 session. The courses section carries the same sessions
with their dates attached, where a past one is visibly past.

Outside those markers, only tracking queries on existing marketing URLs change;
the visible copy and affiliate links stay hand-edited.

    update_offerings.py            # rewrite README.md in place
    update_offerings.py --check    # exit 1 if the block is out of date
    update_offerings.py --print    # render to stdout, touch nothing

The block also carries the free sessions that have already run, because their
Maven pages keep taking registrations and send the recording: the same payload
holds a moving window of recent ones, so they stay current with no second
source and no hand-maintained list to go stale.

Times come back as UTC instants and are rendered in both US Eastern, which is
what every other channel says, and UTC, which a reader in any timezone can
convert without knowing US daylight-saving rules. A past session renders as a
date alone, since the clock time of something that has happened says nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

PROFILE_URL = "https://maven.com/stefan-jansen"
COURSES_URL = "https://ml4trading.io/courses/"
README = Path(__file__).resolve().parents[2] / "README.md"
_tag_spec = importlib.util.spec_from_file_location(
    "marketing_links", Path(__file__).with_name("marketing_links.py")
)
marketing_links = importlib.util.module_from_spec(_tag_spec)
_tag_spec.loader.exec_module(marketing_links)
EASTERN = ZoneInfo("America/New_York")
RESEARCH_SERIES_ID = "4a6aef"
RESEARCH_SERIES_LESSONS = {"cf69b8", "b7d06f", "bb56cd"}
TRADING_OFFER_START = datetime(2026, 11, 1, tzinfo=EASTERN)
# ML4T-WS-50 was paused Dec 1 and resumed Dec 4 for the run's last week (Stefan).
TRADING_OFFER_END = datetime(2026, 12, 13, tzinfo=EASTERN)
USER_AGENT = "ml4t-readme-offerings"

NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S
)

# 按 Maven 课程 slug 指定读者实际需要比较的主题。Maven 没有主题字段，
# 它按形式和日期分组，原来的三张表也采用这种划分。读者关心的并不是
# “哪些有固定日程、哪些可以自学”，而是“这是交易课程还是智能体课程”，
# 因此在这里定义主题，再由日程填入内容。
#
# 此映射中没有的 slug 归入 OTHER_THEME，而非丢弃：不能因为无人更新字典，
# 就让新开设的课程从首页消失；#1130 和 #1132 都属于这种失败。
THEMES = {
    "ml4t-foundations": "ml4t",
    "research-to-production": "ml4t",
    "ml4t-ai-agents": "ml4t",
    "agent-engineering": "agents",
    "loop-engineering": "coding-agents",
}
OTHER_THEME = "ml4t"

# 按此顺序呈现，每项带有标题及其下方的一行文字。
THEME_ORDER = ["ml4t", "agents", "coding-agents"]
THEME_HEADINGS = {
    "ml4t": (
        "Machine Learning for Trading",
        "从头到尾讲解本仓库实现的工作流。",
    ),
    "agents": (
        "智能体系统",
        "设计推理过程可以审计的多智能体系统。",
    ),
    "coding-agents": (
        "编程智能体",
        "让编程智能体可靠地完成开发任务。",
    ),
}

# 显示名称。Maven 的 course_name 带有 "ML for Trading:" 前缀，而表格上方的章节标题已有该信息。
# 同一页面重复四次这个前缀，是课程区块显得像一整堵文字墙的主要原因。
DISPLAY_NAMES = {
    "ml4t-foundations": "Foundations",
    "research-to-production": "Research to Production",
}

LESSON_TITLES = {
    "Open-Source Tools for ML Trading Research": "机器学习交易研究的开源工具",
    "Build an ML for Trading Research Workflow with AI Agents": "用 AI 智能体构建机器学习交易研究工作流",
    "ML for Trading, 3rd Edition: From Data to AI Agents": "《机器学习与交易》第 3 版：从数据到 AI 智能体",
    "Build ML for Trading Strategies with AI Agents": "用 AI 智能体构建机器学习交易策略",
    "How to Evaluate AI Agents: From Traces to Release Decisions": "如何评估 AI 智能体：从执行轨迹到发布决策",
    "How to Build AI Agents with ReAct, Reflection and Planning": "如何用 ReAct、反思和规划构建 AI 智能体",
}

# 按 Maven 课程 slug 为每门课程提供一句定位说明，用于其 course_description
# 属于营销页面长文、无法放入表格行的课程。未列于此处的课程回退到自身的 course_description，
# 使新开班的课程不会在首页显示空单元格；参见 blurb_for()。
BLURBS = {
    "research-to-production": "将一个研究想法从问题推进为已核算成本、可监控的策略，并保留让结果可以核查的证据记录。",
    "agent-engineering": "从智能体基础知识出发，构建可运行的多智能体系统，并通过评估框架判断系统是否有效。",
    "loop-engineering": "为编程智能体设计运行框架，验证执行结果，并在运行出错后恢复。",
    "ml4t-foundations": "亲自搭建完整的 ML for Trading 流水线，并形成证据，说明它能证明什么、不能证明什么。",
    "ml4t-ai-agents": "完整实践一项 ETF 策略，从构想到贴近现实的交易仿真。",
}


def fetch_profile(url: str = PROFILE_URL) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", "ignore")
    match = NEXT_DATA_RE.search(body)
    if not match:
        raise SystemExit(f"no __NEXT_DATA__ payload in {url}; the page layout changed")
    return json.loads(match.group(1))["props"]["pageProps"]


def parse_instant(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def when(start: datetime, *, long: bool = False) -> str:
    """以中文显示美东日期、星期及 ET、UTC 两地时间；长格式包含年份。"""
    local = start.astimezone(EASTERN)
    year = f"{local.year} 年 " if long else ""
    weekday = "一二三四五六日"[local.weekday()]
    return f"{year}{local.month} 月 {local.day} 日周{weekday}，{local:%H:%M} ET / {start.astimezone(UTC):%H:%M} UTC"


def span(start: datetime, end: datetime | None) -> str:
    """显示班次的美东起止日期，跨年时列出两个年份。"""
    first = start.astimezone(EASTERN).date()
    label = f"{first.year} 年 {first.month} 月 {first.day} 日"
    if end is None:
        return label
    last = end.astimezone(EASTERN).date()
    if last == first:
        return label
    year = f"{last.year} 年 " if last.year != first.year else ""
    return f"{label}至 {year}{last.month} 月 {last.day} 日"


def collect(props: dict, now: datetime) -> tuple[list[dict], list[dict], list[dict]]:
    """返回（即将举行的免费课程、即将开班的直播班、常设课程）。

    前两类带有日期，按最近的日期优先排序。第三类是读者今天即可购买、但没有日期的课程。
    之所以需要它，是因为按开课日期组织的表格不会显示无日期课程：
    `ml4t-foundations` 出售自学课程名额，却曾完全未出现在 README 中；
    `research-to-production` 也会在两期课程之间消失。
    2026-09-24，这导致两门完整课程同时从页面上缺失。
    """
    lessons = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start <= now:
            continue
        lessons.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
                "minutes": item.get("duration_minutes"),
            }
        )

    # 从 `course_cohorts` 获取每个已安排的班次，而非从 `next_live_cohort` 为每门课程获取一个班次。
    # 后者只保存一个班次，因此日历上有两个日期的课程只宣传了较近的一个：
    # `agent-engineering` 在 Maven 上列有 2026 年 10 月 3 日和 11 月 21 日，README 却只显示 10 月 3 日。
    # 当某班次正在进行、尚未安排后续班次时，该字段也为 None，
    # 导致 `research-to-production` 完全从表格中消失。`course_cohorts` 以 `course_id` 为键，
    # 因此课程记录提供名称、slug 和描述，班次记录提供日期。
    courses_by_id = {
        course.get("course_id") or course.get("id"): course
        for course in props.get("courses", []) + props.get("paid_workshop_courses", [])
    }

    cohorts = []
    for cohort in props.get("course_cohorts", []):
        # 自学课程没有开课日期，不应列入日程；未上架的班次不在销售中。
        # 两者都不是读者可以据以行动的日期。
        if cohort.get("visibility") != "listed" or cohort.get("type") != "live":
            continue
        if (cohort.get("attrs") or {}).get("is_live") is False:
            continue
        course = courses_by_id.get(cohort.get("course_id"))
        if course is None:
            continue
        start = parse_instant(cohort.get("start_date"))
        if start is None or start <= now:
            continue
        slug = course["course_slug"]
        url = f"https://maven.com/stefan-jansen/{slug}"
        if (
            slug == "ml4t-ai-agents"
            and start.astimezone(EASTERN).date() == date(2026, 12, 12)
            and TRADING_OFFER_START <= now < TRADING_OFFER_END
        ):
            url += "?promoCode=ML4T-WS-50"
        cohorts.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": url,
                "start": start,
                "end": parse_instant(cohort.get("end_date")),
                "format": course.get("course_format"),
                "description": (course.get("course_description") or "").strip(),
            }
        )

    # 无须附带日期，读者也能选择的内容。一类是已上架的自学课程：名额正在销售，读者随时可以开始。
    # 另一类是尚无日程安排的完整课程，因为某班次进行时，课程页面仍会销售并收集候补报名。
    # 工作坊不属于此类：它是单次活动，没有日期就没有可供读者选择的安排。
    scheduled = {c["slug"] for c in cohorts}
    standing = []
    for course in courses_by_id.values():
        slug = course.get("course_slug")
        self_paced = any(
            cohort.get("course_id") == (course.get("course_id") or course.get("id"))
            and cohort.get("type") == "self_paced"
            and cohort.get("visibility") == "listed"
            for cohort in props.get("course_cohorts", [])
        )
        if self_paced:
            mode = "Self-paced, start any time"
        elif slug not in scheduled and course.get("course_format") == "full_course":
            mode = "Next cohort not yet scheduled"
        else:
            continue
        standing.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": f"https://maven.com/stefan-jansen/{slug}",
                "mode": mode,
                "description": (course.get("course_description") or "").strip(),
            }
        )

    return (
        sorted(lessons, key=lambda x: x["start"]),
        sorted(cohorts, key=lambda x: x["start"]),
        sorted(standing, key=lambda x: x["title"]),
    )


def recent_lessons(
    props: dict, now: datetime, *, within_days: int = 120, limit: int = 3
) -> list[dict]:
    """The free sessions that have already run and still take registrations.

    A past lesson page keeps taking registrations and sends the recording, so the
    sessions that already happened are a signup route and not dead weight. Maven's
    profile payload carries a moving window of free items, upcoming and recent
    together, so this list stays current on the same daily refresh as the rest of
    the block and never needs a second source.

    Bounded twice, because an unbounded list would grow into a wall of links and an
    old session's page sells a cohort that has since run: `within_days` drops the
    stale ones, `limit` keeps the line readable.
    """
    out = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start > now:
            continue
        if (now - start).days > within_days:
            continue
        out.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
            }
        )
    return sorted(out, key=lambda x: x["start"], reverse=True)[:limit]


# A free lesson has no course slug to key on - Maven gives it an opaque one
# (`efe730`) - so its theme is read off the title. Most specific first: a session
# about coding agents says so, a session that names trading belongs with the
# trading material however many times it says "agent", and what is left that
# mentions an agent at all is agentic systems.
LESSON_THEME_KEYWORDS = [
    ("coding agent", "coding-agents"),
    ("trading", "ml4t"),
    ("agent", "agents"),
]


def theme_for_lesson(title: str) -> str:
    lowered = title.lower()
    for keyword, theme in LESSON_THEME_KEYWORDS:
        if keyword in lowered:
            return theme
    return OTHER_THEME


def display_name(slug: str, course_name: str) -> str:
    return DISPLAY_NAMES.get(slug, course_name)


def blurb_for(cohort: dict) -> str:
    """`What you leave with` 单元格的内容，绝不为空。

    优先使用手写的 BLURBS 条目。若不存在——每个新开班的课程都是如此，因为表格手工编辑，
    日程却不是——则回退到课程资料自身的 course_description，只取第一句。
    PR #887 就曾因此在仓库首页为 `ml4t-ai-agents` 发布了一个空单元格。
    """
    written = BLURBS.get(cohort["slug"])
    if written:
        return written
    description = cohort.get("description", "")
    if not description:
        raise SystemExit(
            f"{cohort['slug']}: no BLURBS entry and no course_description on the Maven "
            "profile, so the offerings table would ship an empty cell. Add a BLURBS entry."
        )
    first, _, _ = description.partition(". ")
    return first.rstrip(".") + "."


def render_all(
    lessons: list[dict],
    cohorts: list[dict],
    standing: list[dict],
    recent: list[dict] | None = None,
) -> str:
    """One table per theme, each followed by that theme's free sessions.

    被替换的三张表按日程机制划分：有日期的班次、无日期的课程、免费课。
    这属于生成器自身的区分，并不是读者带来的问题。它也埋没了自学课程：
    本仓库大多数读者想要的是 `Foundations`，它却单独放在标题“日历上没有日期的课程”之下，
    让人以为没有任何安排。

    因此，“时间”单元格会显示日期范围、“自定进度”或“候补报名”，
    常设课程排在最前面，使读者无需阅读日期列就能知道可以今天开始。
    """
    by_theme: dict[str, dict[str, list]] = {
        theme: {"offerings": [], "lessons": [], "recent": []} for theme in THEME_ORDER
    }

    for item in standing:
        theme = THEMES.get(item["slug"], OTHER_THEME)
        by_theme[theme]["offerings"].append(
            {
                "sort": (0, item["title"]),
                "when": "自定进度" if "Self-paced" in item["mode"] else "候补报名",
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "campaign": marketing_links.campaign_for_url(item["url"]),
                "content": "readme_offering_" + item["slug"].replace("-", "_"),
                "blurb": blurb_for(item),
            }
        )
    # 每门课程一行，包含其所有已安排日期。两个班次只宣传较近一个的问题见 #1130；
    # 若为两个班次各列一行，标题和简介又相同，就会将相同信息重复两遍。
    merged: dict[str, dict] = {}
    for item in cohorts:
        row = merged.get(item["slug"])
        if row is None:
            theme = THEMES.get(item["slug"], OTHER_THEME)
            row = merged[item["slug"]] = {
                "theme": theme,
                "sort": (1, item["start"].isoformat()),
                "spans": [],
                "starts": [],
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "blurb": blurb_for(item),
            }
        # 合并同一课程的多个开课日期时，要保留当前班次的限时优惠链接。
        if "promoCode" in parse_qs(urlsplit(item["url"]).query):
            row["url"] = item["url"]
        row["spans"].append(span(item["start"], item["end"]))
        row["starts"].append(item["start"])
    for row in merged.values():
        theme = row.pop("theme")
        row["when"] = " · ".join(row.pop("spans"))
        starts = set(row.pop("starts"))
        row["campaign"] = marketing_links.campaign_for_url(
            row["url"], next(iter(starts)) if len(starts) == 1 else None
        )
        slug = urlsplit(row["url"]).path.rsplit("/", 1)[-1]
        row["content"] = "readme_offering_" + slug.replace("-", "_")
        by_theme[theme]["offerings"].append(row)
    for lesson in lessons:
        by_theme[theme_for_lesson(lesson["title"])]["lessons"].append(lesson)
    for lesson in recent or []:
        by_theme[theme_for_lesson(lesson["title"])]["recent"].append(lesson)

    has_upcoming_series_lesson = any(
        urlsplit(lesson["url"]).path.rsplit("/", 1)[-1] in RESEARCH_SERIES_LESSONS
        for lesson in lessons
    )
    out: list[str] = []
    for theme in THEME_ORDER:
        group = by_theme[theme]
        if not group["offerings"] and not group["lessons"] and not group["recent"]:
            continue
        heading, standfirst = THEME_HEADINGS[theme]
        if theme == "agents" or theme == "coding-agents":
            anchor = "agentic-systems" if theme == "agents" else "coding-agents"
            out += [f'<a id="{anchor}"></a>', ""]
        out += [f"### {heading}", "", standfirst, ""]

        if group["offerings"]:
            out += [
                "| 时间 | 课程 | 学习收获 |",
                "|------|----------|---------------------|",
            ]
            for item in sorted(group["offerings"], key=lambda x: x["sort"]):
                url = marketing_links.build(
                    item["url"], "github", "readme", item["campaign"], item["content"]
                )
                out.append(f"| {item['when']} | [{item['title']}]({url}) | {item['blurb']} |")
            out.append("")

        if group["lessons"]:
            session_links = []
            for lesson in group["lessons"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_lesson_" + lesson_id,
                )
                title = LESSON_TITLES.get(lesson["title"], lesson["title"])
                session_links.append(f"[{title}]({url})（{when(lesson['start'])}）")
            sessions = " · ".join(session_links)
            out += [
                f"**免费直播课程**，录像将发送给所有报名者：{sessions}",
                "",
            ]

        if group["recent"]:
            past_links = []
            for lesson in group["recent"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_recording_" + lesson_id,
                )
                local = lesson["start"].astimezone(EASTERN)
                day = f"{local.month} 月 {local.day} 日"
                title = LESSON_TITLES.get(lesson["title"], lesson["title"])
                past_links.append(f"[{title}]({url})（{day}）")
            out += [
                "**近期课程录像**，注册后免费获取：" + " · ".join(past_links),
                "",
            ]

    if has_upcoming_series_lesson:
        series_url = marketing_links.build(
            f"https://maven.com/lls/{RESEARCH_SERIES_ID}",
            "github",
            "readme",
            f"lesson_{RESEARCH_SERIES_ID}",
            f"readme_lesson_{RESEARCH_SERIES_ID}",
        )
        out += [
            f"**免费系列课**：[构建研究智能体：决策、工作流与工具]({series_url})",
            "",
        ]

    if not out:
        out += [
            f"目前没有已排期的课程。新日期将在[课程与工作坊]({COURSES_URL})公布。",
            "",
        ]

    out.append(
        "*班课之间，[**Insights** 通讯](https://insights.ml4trading.io/)每周围绕相同主题，逐一介绍相关来源。*"
    )
    return "\n".join(out)


def tag_readme_urls(text: str, rendered_block: str) -> str:
    """为直接目标链接添加标记，同时保留每个可见字词。"""
    url_pattern = re.compile(r'https://[^\s)<>"\']+')
    planned = {}
    for url in url_pattern.findall(rendered_block):
        parts = urlsplit(url)
        tags = parse_qs(parts.query)
        if "utm_campaign" in tags and "utm_content" in tags:
            planned[(parts.hostname, parts.path)] = (
                tags["utm_campaign"][0],
                tags["utm_content"][0],
            )

    def tagged(match):
        url = match.group()
        parts = urlsplit(url)
        if parts.hostname not in {"maven.com", "ml4trading.io", "insights.ml4trading.io"}:
            return url
        path_id = re.sub(r"[^a-z0-9]+", "_", parts.path.lower()).strip("_") or "home"
        # A placement tag written by hand outside the generated block is the only record of
        # where a link sits, and two links to one path are two placements. Keep an explicit
        # utm_content when the rendered block has no tag for this path, or every link to
        # /primer/ reports as readme_resources_primer and the placements become one row.
        own_content = parse_qs(parts.query).get("utm_content", [None])[0]
        campaign, content = planned.get(
            (parts.hostname, parts.path),
            (
                marketing_links.campaign_for_url(url),
                own_content or "readme_resources_" + path_id,
            ),
        )
        return marketing_links.build(url, "github", "readme", campaign, content)

    return url_pattern.sub(tagged, text)


def splice(text: str, name: str, body: str) -> str:
    start, end = f"<!-- offerings:{name} start -->", f"<!-- offerings:{name} end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise SystemExit(f"markers {start} / {end} not found in {README}")
    return pattern.sub(f"{start}\n{body}\n{end}", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if README is out of date")
    ap.add_argument("--print", dest="show", action="store_true", help="render to stdout only")
    ap.add_argument(
        "--tag-only", action="store_true", help="Update URLs without changing copy or dates"
    )
    args = ap.parse_args()

    try:
        props = fetch_profile()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"could not read {PROFILE_URL}: {exc}", file=sys.stderr)
        return 2

    now = datetime.now(UTC)
    lessons, cohorts, standing = collect(props, now)
    allblock = render_all(lessons, cohorts, standing, recent_lessons(props, now))
    allblock = tag_readme_urls(allblock, allblock)

    if args.show:
        print(allblock)
        return 0

    original = README.read_text()
    updated = tag_readme_urls(
        original if args.tag_only else splice(original, "all", allblock), allblock
    )

    if updated == original:
        print("README offerings are current")
        return 0
    if args.check:
        print(
            "README offerings are stale; run .github/scripts/update_offerings.py", file=sys.stderr
        )
        return 1

    README.write_text(updated)
    print(
        f"README updated: {len(cohorts)} cohorts, {len(standing)} without a date, "
        f"{len(lessons)} free lessons"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

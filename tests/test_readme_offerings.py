"""`collect` 会读取所有已排期的批次，以及所有未标注日期的课程。

README 中的批次表由 Maven profile 生成。直到 2026-09-24，它都只根据每门课程的 `next_live_cohort` 构建，而该字段仅存一个批次。因此，日历上有两个日期的课程只显示较近的日期；当前批次已开课且没有后续批次的课程则完全不显示。这两种情况都存在于线上数据载荷中，但渲染的表格都看不出来，所以问题持续数月无人发现。

对于没有开课日期的课程，同一张表也完全不显示。2026-09-24 时，两门完整课程都属于这种情况：`ml4t-foundations` 提供自定进度课程，而 `research-to-production` 有一个正在进行且没有后续批次的课程。这些课程通过 `collect` 返回的第三个列表渲染。
"""

import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "update_offerings", REPO / ".github" / "scripts" / "update_offerings.py"
)
offerings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offerings)

NOW = datetime(2026, 9, 24, tzinfo=UTC)


def test_closed_future_workshop_is_not_advertised_as_an_upcoming_offering():
    props = json.loads((REPO / "tests/fixtures/maven_closed_workshop_2026_10_19.json").read_text())
    _, cohorts, standing = offerings.collect(props, datetime(2026, 10, 19, tzinfo=UTC))
    assert {row["slug"] for row in cohorts} == {
        "agent-engineering",
        "research-to-production",
        "ml4t-ai-agents",
    }
    assert all(row["slug"] != "loop-engineering" for row in standing)
    rendered = offerings.render_all([], cohorts, standing)
    assert "loop-engineering" not in rendered
    assert "2026 年 11 月 21 日" in rendered


def _course(
    course_id: int,
    slug: str,
    name: str,
    next_live: dict | None = None,
    fmt: str = "workshop",
) -> dict:
    return {
        "course_id": course_id,
        "course_slug": slug,
        "course_name": name,
        "course_description": f"{name}. Second sentence.",
        "course_format": fmt,
        "next_live_cohort": next_live,
    }


def _cohort(course_id: int, start: str, **over) -> dict:
    base = {
        "course_id": course_id,
        "start_date": start,
        "end_date": start,
        "visibility": "listed",
        "type": "live",
        "name": "Cohort",
    }
    base.update(over)
    return base


def _props(courses: list[dict], cohorts: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": courses,
        "course_cohorts": cohorts,
        "free_items": {"items": []},
    }


def test_two_future_cohorts_of_one_course_both_render():
    """复现隐藏 `agent-engineering` 第 4 批次（2026 年 11 月 21 日）的数据结构。"""
    props = _props(
        [_course(1, "agent-engineering", "Agents", {"start_date": "2026-10-03T14:00:00Z"})],
        [
            _cohort(1, "2026-10-03T14:00:00Z"),
            _cohort(1, "2026-11-21T15:00:00Z"),
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-10-03", "2026-11-21"]


def test_a_course_with_no_next_live_cohort_still_renders_its_scheduled_one():
    """当前批次正在进行且未安排后续批次时，`next_live_cohort` 为 None。"""
    props = _props(
        [_course(2, "research-to-production", "R2P", None)],
        [_cohort(2, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]


def test_past_unlisted_and_self_paced_cohorts_are_dropped():
    """负向对照：读取 `course_cohorts` 不得扩大实际发布的课程范围。"""
    props = _props(
        [_course(3, "workshop", "Workshop", None)],
        [
            _cohort(3, "2026-06-27T14:00:00Z"),  # 已过期
            _cohort(3, "2026-12-01T14:00:00Z", visibility="unlisted"),
            _cohort(3, None, type="self_paced"),
            _cohort(3, "2026-12-08T14:00:00Z"),  # 读者唯一能报名的课程
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-12-08"]


def test_a_cohort_whose_course_is_absent_is_dropped():
    """`course_cohorts` 覆盖整个学校的课程，但只有已列出的课程有 URL。"""
    props = _props([_course(4, "kept", "Kept", None)], [_cohort(99, "2026-12-01T14:00:00Z")])
    _, cohorts, _ = offerings.collect(props, NOW)
    assert cohorts == []


def test_a_self_paced_course_is_advertised_although_it_has_no_date():
    """`ml4t-foundations` 的数据结构：列出一个 self_paced 类型的课程，不含日期。"""
    props = _props(
        [_course(5, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(5, None, type="self_paced")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("ml4t-foundations", "Self-paced, start any time")
    ]


def test_a_full_course_between_cohorts_is_advertised_without_a_date():
    """`research-to-production` 的数据结构：NOW 时点有正在进行的课程，之后没有排期。"""
    props = _props(
        [_course(6, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(6, "2026-09-16T04:00:00Z", end_date="2026-12-02T21:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("research-to-production", "Next cohort not yet scheduled")
    ]


def test_a_full_course_with_a_date_is_not_also_listed_as_standing():
    """对常设课程清单的负向对照：不得与表格内容重复。"""
    props = _props(
        [_course(7, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(7, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]
    assert standing == []


def test_a_workshop_between_cohorts_is_not_advertised():
    """工作坊是单次活动：没有日期就无法向读者指出活动时间。"""
    props = _props(
        [_course(8, "loop-engineering", "Loop", None)],
        [_cohort(8, "2026-07-18T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert standing == []


def test_an_undated_offering_shares_the_dated_table():
    """每种主题只对应一张表，因此自定进度课程和批次课程会列在同一张表中。

    被替换的两张表依照排期机制拆分，导致本仓库多数读者最需要的课程被归到“日历上没有日期”的标题下。现在改由 `When` 列说明课程类型。
    """
    props = _props(
        [_course(9, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(9, None, type="self_paced")],
    )
    lessons, cohorts, standing = offerings.collect(props, NOW)
    block = offerings.render_all(lessons, cohorts, standing)
    assert "| 时间 | 课程 | 学习收获 |" in block
    assert "| 自定进度 | [Foundations](" in block
    target = urlsplit(re.search(r"\[Foundations\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/ml4t-foundations"
    assert "| 课程 | 授课形式 | 学习收获 |" not in block
    assert "目前没有已排期的课程" not in block


def test_an_undated_offering_sorts_above_a_dated_one():
    """今天即可开始的课程，不应要求读者翻看日期列才能发现。"""
    props = _props(
        [
            _course(9, "ml4t-foundations", "Foundations", None, fmt="full_course"),
            _course(10, "research-to-production", "R2P", None, fmt="full_course"),
        ],
        [_cohort(9, None, type="self_paced"), _cohort(10, "2026-12-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert block.index("| 自定进度 |") < block.index("| 2026 年 12 月 3 日 |")


def test_two_cohorts_of_one_course_render_as_one_row_carrying_both_dates():
    """#1130 要求两个日期都显示出来，但不能通过重复两行来实现。

    标题和简介来自课程本身，因此第二个批次会重复除日期以外的所有单元格。应将两个日期合并到同一行中。
    """
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "| 2026 年 10 月 3 日 · 2026 年 11 月 21 日 |" in block
    assert block.count("[Agent Engineering]") == 1


def test_an_unmapped_slug_still_renders():
    """不能因为字典未更新，就让新课程从首页消失。

    #1130 和 #1132 都出现过此类问题，而主题映射字典会以另一种方式重新引入它。此处是 OTHER_THEME 回退规则的负向对照：即使 slug 不在 THEMES 中，该课程行仍会显示在页面上。
    """
    assert "brand-new-course" not in offerings.THEMES
    props = _props(
        [_course(12, "brand-new-course", "Brand New", None)],
        [_cohort(12, "2026-10-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Brand New\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/brand-new-course"


def test_a_theme_with_nothing_scheduled_renders_no_heading():
    """空主题标题会让读者误以为对应课程已取消。"""
    props = _props(
        [_course(13, "loop-engineering", "Loop", None)],
        [_cohort(13, "2026-10-24T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "### 编程智能体" in block
    assert "### 智能体系统" not in block


def test_display_names_drop_the_prefix_the_heading_already_carries():
    assert (
        offerings.display_name("ml4t-foundations", "ML for Trading: Foundations") == "Foundations"
    )
    assert (
        offerings.display_name(
            "research-to-production", "ML for Trading: From Research to Production"
        )
        == "Research to Production"
    )
    # 未显式登记的课程沿用 Maven 为其指定的名称。
    assert (
        offerings.display_name("agent-engineering", "Engineering a Thing") == "Engineering a Thing"
    )


def test_a_free_lesson_is_themed_by_title_most_specific_first():
    """关键词有意设置为重叠，因此本测试检查的是匹配顺序。"""
    theme = offerings.theme_for_lesson
    # 只匹配到“coding agents”这一项：应优先应用更具体的规则。
    assert theme("How to Be Productive with Coding Agents, Beyond Code") == "coding-agents"
    # “agents”出现两次，“trading”出现一次；先检查 trading，因此它优先匹配。
    assert theme("How AI Agents Change the ML for Trading Workflow") == "ml4t"
    assert theme("Why Multi-Agent Systems Break, and How To Fix It") == "agents"
    # 负向对照：完全没有关键词时，应使用回退规则，而非直接丢弃。
    assert theme("A session about nothing in particular") == offerings.OTHER_THEME


def test_generated_paid_links_preserve_the_direct_course_and_campaign_across_refreshes():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Research to Production\]\(([^)]+)\)", block).group(1))
    assert (target.netloc, target.path) == ("maven.com", "/stefan-jansen/research-to-production")
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["r2p_20261203"],
        "utm_content": ["readme_offering_research_to_production"],
    }
    assert offerings.tag_readme_urls(block, block) == offerings.tag_readme_urls(
        offerings.tag_readme_urls(block, block), block
    )


def test_a_multicohort_row_does_not_claim_its_single_link_promotes_one_specific_cohort():
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agent Engineering\]\(([^)]+)\)", block).group(1))
    assert parse_qs(target.query)["utm_campaign"] == ["agent_workshop"]


def test_a_tag_only_refresh_cannot_change_the_copy_discount_destination_or_affiliate():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    original = (
        "[Course](https://maven.com/stefan-jansen/research-to-production?promoCode=R2P-OCT) "
        "[Primer](https://ml4trading.io/primer/) [Book](https://amzn.to/4eigy2F)\n"
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    refreshed = offerings.tag_readme_urls(original, block)
    target = urlsplit(re.search(r"\[Course\]\(([^)]+)\)", refreshed).group(1))
    assert parse_qs(target.query)["promoCode"] == ["R2P-OCT"]
    assert parse_qs(target.query)["utm_campaign"] == ["r2p_20261203"]
    assert "[Book](https://amzn.to/4eigy2F)" in refreshed
    pattern = r"https://[^\s)]+"
    assert re.sub(pattern, "URL", original) == re.sub(pattern, "URL", refreshed)
    primer = urlsplit(re.search(r"\[Primer\]\(([^)]+)\)", refreshed).group(1))
    assert primer.path == "/primer/"
    assert parse_qs(primer.query)["utm_source"] == ["github"]


def test_a_generated_free_lesson_has_its_native_campaign_and_stays_a_direct_signup_link():
    props = _props([], [])
    props["free_items"] = {
        "items": [
            {
                "title": "Agents for research",
                "slug": "166231",
                "start_datetime": "2026-10-21T15:00:00Z",
                "duration_minutes": 30,
            }
        ]
    }
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agents for research\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/p/166231"
    assert parse_qs(target.query)["utm_campaign"] == ["agent_ll_20261021"]
    assert parse_qs(target.query)["utm_content"] == ["readme_lesson_166231"]


def test_research_series_links_to_the_series_while_members_are_upcoming():
    props = _props([], [])
    props["free_items"]["items"] = [
        {
            "slug": "4a6aef",
            "title": "Build a Research Agent",
            "start_datetime": "2026-11-12T16:00:00Z",
        },
        {"slug": "bb56cd", "title": "Open-Source Tools", "start_datetime": "2026-11-25T16:00:00Z"},
    ]
    now = datetime(2026, 11, 12, 20, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(props, now))
    target = urlsplit(re.search(r"https://maven.com/lls/4a6aef[^)]+", block).group())
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["lesson_4a6aef"],
        "utm_content": ["readme_lesson_4a6aef"],
    }
    assert "/p/4a6aef" not in block
    assert "/p/bb56cd" in block
    after = datetime(2026, 11, 25, 17, tzinfo=UTC)
    assert "/lls/4a6aef" not in offerings.render_all(*offerings.collect(props, after))


def test_december_trading_workshop_offer_keeps_tracking_inside_its_eastern_window():
    props = _props(
        [_course(1, "ml4t-ai-agents", "Trading workshop")],
        [_cohort(1, "2026-12-12T15:00:00Z")],
    )
    before_cutoff = datetime(2026, 12, 12, 14, 59, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(props, before_cutoff))
    target = urlsplit(re.search(r"\[Trading workshop\]\(([^)]+)\)", block).group(1))
    assert parse_qs(target.query) == {
        "promoCode": ["ML4T-WS-50"],
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["trading_workshop_20261212"],
        "utm_content": ["readme_offering_ml4t_ai_agents"],
    }
    before_start = datetime(2026, 11, 1, 3, 59, tzinfo=UTC)  # Oct 31, 23:59 Eastern
    assert "promoCode" not in offerings.render_all(*offerings.collect(props, before_start))
    props["course_cohorts"] = [_cohort(1, "2027-01-23T15:00:00Z")]
    assert "promoCode" not in offerings.render_all(*offerings.collect(props, before_cutoff))


def test_hand_written_placement_tag_survives_a_refresh():
    """Two links to one path are two placements, and the refresh must not merge them.

    ``tag_readme_urls`` keyed its replacement on ``(hostname, path)`` alone and fell back
    to a path-derived ``utm_content``, so a placement tag written by hand outside the
    generated block was overwritten. Both README links to ``/primer/`` then reported as
    ``readme_resources_primer`` and the edition-guidance clicks were counted under
    Companion Resources.
    """
    text = (
        "- [primers](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme"
        "&utm_campaign=ml4t_resources&utm_content=readme_reading_path) up top\n"
        "- [primers](https://ml4trading.io/primer/) further down\n"
    )
    out = offerings.tag_readme_urls(text, "")

    assert "utm_content=readme_reading_path" in out, (
        "the hand-written placement tag was overwritten by the path-derived default"
    )
    assert "utm_content=readme_resources_primer" in out, (
        "the untagged link should still receive the path-derived default"
    )


def _free(slug: str, title: str, start: str) -> dict:
    return {"slug": slug, "title": title, "start_datetime": start, "duration_minutes": 60}


def _free_props(items: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": [],
        "course_cohorts": [],
        "free_items": {"items": items},
    }


def test_a_session_that_already_ran_is_advertised_for_its_recording():
    """`collect` drops every past free item, so the README advertised none of them.

    A past lesson page keeps taking registrations and sends the recording, which is
    the signup route the README was throwing away: on 2026-12-02 the live payload
    held two sessions that had run in the previous fortnight and the generated block
    named neither.
    """
    props = _free_props(
        [
            _free("bb56cd", "Open-Source Tools for ML Trading Research", "2026-11-25T16:00:00Z"),
            _free("71e502", "ML for Trading: From Data to AI Agents", "2026-12-23T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["slug"] if "slug" in r else r["url"] for r in recent] == [
        "https://maven.com/p/bb56cd"
    ]
    assert [lesson["title"] for lesson in offerings.collect(props, now)[0]] == [
        "ML for Trading: From Data to AI Agents"
    ]


def test_an_old_session_is_not_advertised_and_the_newest_come_first():
    """A session whose page sells a cohort that has since run is worse than silence."""
    props = _free_props(
        [
            _free("aaaaaa", "Trading Research Workflow", "2026-01-05T16:00:00Z"),
            _free("bbbbbb", "ML Trading Costs", "2026-11-04T16:00:00Z"),
            _free("cccccc", "ML Trading Labels", "2026-11-18T16:00:00Z"),
            _free("dddddd", "ML Trading Backtests", "2026-11-25T16:00:00Z"),
            _free("eeeeee", "ML Trading Features", "2026-10-28T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["url"].rsplit("/", 1)[-1] for r in recent] == ["dddddd", "cccccc", "bbbbbb"]
    assert all("aaaaaa" not in r["url"] for r in recent), "a January session is stale copy"


def test_the_lesson_series_is_excluded_from_the_recordings_line():
    """`RESEARCH_SERIES_ID` is the series landing page, not a session with a recording."""
    props = _free_props(
        [_free(offerings.RESEARCH_SERIES_ID, "Build a Research Agent", "2026-11-20T16:00:00Z")]
    )
    assert offerings.recent_lessons(props, datetime(2026, 12, 2, tzinfo=UTC)) == []


def test_a_recording_renders_with_its_date_alone_and_its_own_placement_tag():
    """A past session's clock time says nothing, and a recording click is not a signup.

    The placement tag has to differ from the live-session one, or the two kinds of
    click land in the same `utm_content` bucket and neither can be read.
    """
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "**近期课程录像**" in rendered
    assert "（11 月 25 日）" in rendered
    assert "11:00 AM ET" not in rendered
    assert "utm_content=readme_recording_bb56cd" in rendered


def test_a_theme_with_only_a_recording_still_renders_its_heading():
    """The group filter dropped a theme whose only entry was a past session."""
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "### Machine Learning for Trading" in rendered
    assert "Nothing is on the calendar" not in rendered

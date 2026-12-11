"""分诊报告必须指出真实问题，无事时保持静默，且不得发布任何内容。

若拉取请求只包含一个缺陷，报告却要求拆分，就会让维护者学会忽略报告。因此，下方每项测试都会固定验证正反两面：符合问题形态时会触发发现；符合规范时则不会触发。

最后一组测试检查的是权限，而非文本内容。分诊只提供建议：它会为维护者保存发现结果，却不持有可用于发布评论、提交审查、添加标签或关闭 PR 的凭据。早期版本曾在 `workflow_run` 作业中自行发布并编辑评论，因此本组测试会断言该能力已移除，而非仅仅闲置。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "pr_triage.py"
_spec = importlib.util.spec_from_file_location("pr_triage", SCRIPT)
assert _spec and _spec.loader
pr_triage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr_triage)

COMPLIANT_BODY = "Fixes the 16min buffer. Closes #1145. Written with Claude's help."
COMPLIANT_FILES = [
    "09_model_based_features/13_regime_as_feature.py",
    "09_model_based_features/13_regime_as_feature.ipynb",
    "tests/test_label_horizon_guards.py",
]


def ids(files: list[str], body: str) -> set[str]:
    return {f["id"] for f in pr_triage.find(files, body)}


def test_a_compliant_pull_request_gets_no_findings() -> None:
    assert pr_triage.find(COMPLIANT_FILES, COMPLIANT_BODY) == []
    assert "checks pass" in pr_triage.render(1, [])


def test_two_chapters_in_one_pull_request_asks_for_a_split() -> None:
    bundled = COMPLIANT_FILES + ["08_financial_features/01_price_volume_features.py"]
    assert "one-change-per-pr" in ids(bundled, COMPLIANT_BODY)


def test_a_fix_plus_its_test_is_not_a_bundle() -> None:
    """`tests/` 和 `utils/` 属于共享目录，因此修复及其对应测试算作同一范围。"""
    with_shared = COMPLIANT_FILES + ["utils/modeling.py", ".github/workflows/test.yml"]
    assert "one-change-per-pr" not in ids(with_shared, COMPLIANT_BODY)


def test_a_body_that_only_mentions_an_issue_does_not_close_it() -> None:
    assert "no-owning-issue" in ids(COMPLIANT_FILES, "See #1145 for context.")
    assert "no-owning-issue" not in ids(COMPLIANT_FILES, "Closes #1145")
    assert "no-owning-issue" not in ids(COMPLIANT_FILES, "fixed #1145")
    assert "no-owning-issue" not in ids(
        COMPLIANT_FILES,
        "Resolves https://github.com/stefan-jansen/machine-learning-for-trading/issues/1145",
    )


def test_an_ipynb_without_its_py_is_flagged_as_a_hand_edit() -> None:
    hand_edited = ["09_model_based_features/13_regime_as_feature.ipynb", "tests/test_x.py"]
    found = [
        f for f in pr_triage.find(hand_edited, COMPLIANT_BODY) if f["id"] == "ipynb-without-py"
    ]
    assert found and found[0]["level"] == "block"
    assert "13_regime_as_feature.ipynb" in found[0]["text"]
    # 配对情形必须保持静默，否则每个笔记本修复都会触发报告。
    assert "ipynb-without-py" not in ids(COMPLIANT_FILES, COMPLIANT_BODY)


def test_a_code_change_with_no_test_is_asked_for_one() -> None:
    no_test = ["09_model_based_features/13_regime_as_feature.py"]
    assert "no-test" in ids(no_test, COMPLIANT_BODY)
    assert "no-test" not in ids(COMPLIANT_FILES, COMPLIANT_BODY)


def test_silence_about_ai_tools_is_a_note_not_a_blocker() -> None:
    quiet = [
        f for f in pr_triage.find(COMPLIANT_FILES, "Closes #1145") if f["id"] == "no-ai-disclosure"
    ]
    assert quiet and quiet[0]["level"] == "note"
    assert "no-ai-disclosure" not in ids(COMPLIANT_FILES, "Closes #1145. No AI was used.")


def test_the_report_states_every_finding_and_drafts_a_reply_for_a_person_to_send() -> None:
    findings = pr_triage.find(["a_chapter/x.py"], "")
    rendered = pr_triage.render(7, findings)
    assert "## Triage: PR #7" in rendered
    assert "Needs a change" in rendered or "Please fix" in rendered
    # 每项发现都必须保留在草稿中，否则分析结果会在维护者阅读报告和撰写回复之间丢失。
    draft = rendered.split("### Suggested reply", 1)[1]
    for f in findings:
        assert f["text"] in draft
    assert "Paste this if you want to send it" in rendered


def test_the_report_does_not_claim_to_post_itself() -> None:
    """报告结果是构建制品中的一个文件；若文字承诺会执行其他操作，就是错误的。"""
    rendered = pr_triage.render(7, pr_triage.find(["a_chapter/x.py"], ""))
    assert "<!-- pr-triage -->" not in rendered, "the comment-dedup marker has no job now"
    for stale in ("this comment updates itself", "Push a change and this comment"):
        assert stale not in rendered


# ---------------------------------------------------- 检查权限，而非措辞

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
TRIAGE = WORKFLOWS / "pr-triage.yml"


def _workflow(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def test_triage_runs_with_no_write_permission_at_all() -> None:
    """权限授予即为上限，提示词或脚本都不能超出该上限。"""
    wf = _workflow(TRIAGE)
    assert wf["permissions"] == {"contents": "read"}
    assert "permissions" not in wf["jobs"]["report"], (
        "a job-level grant would override the read-only workflow grant"
    )


def test_no_workflow_publishes_the_triage_findings() -> None:
    """`workflow_run` 发布器已删除，而非仅被禁用。

    发布器若只是被禁用，只需一次编辑就能再次发布；而删除它的提交是唯一记录原因的地方。任何由此工作流完成事件触发、且拥有 pull-requests: write 权限的工作流都应拒绝。
    """
    import yaml

    for path in sorted(WORKFLOWS.glob("*.yml")):
        wf = yaml.safe_load(path.read_text())
        triggers = wf.get(True) or wf.get("on") or {}
        if not isinstance(triggers, dict):
            continue
        downstream = triggers.get("workflow_run") or {}
        assert "PR triage" not in (downstream.get("workflows") or []), (
            f"{path.name} runs off PR triage and can publish its findings"
        )


def test_the_triage_job_calls_no_publishing_api() -> None:
    text = "\n".join(
        line for line in TRIAGE.read_text().splitlines() if not line.lstrip().startswith("#")
    )
    for forbidden in (
        "createComment",
        "updateComment",
        "createReview",
        "addLabels",
        "github-script",
        "pull-requests: write",
        "issues: write",
        "pull_request_target",
    ):
        assert forbidden not in text, f"pr-triage.yml reaches for {forbidden}"


def test_triage_skips_maintainers_and_runs_on_outside_contributions() -> None:
    """实际评估 `if` 条件。对于本仓库自身的 PR，该分诊报告按构造就会产生错误结果。

    这里只实现了门控实际使用的一种表达式形式，其他形式都会抛出异常；若将无法识别的条件读作 False，下方整张表就会空洞地通过。
    """
    import json
    import re

    condition = " ".join(str(_workflow(TRIAGE)["jobs"]["report"]["if"]).split())
    match = re.fullmatch(
        r"!contains\(fromJSON\('(\[.*\])'\), github\.event\.pull_request\.author_association\)",
        condition,
    )
    assert match, f"the gate is no longer the shape this test can evaluate: {condition}"
    excluded = json.loads(match.group(1))
    assert set(excluded) == {"OWNER", "MEMBER", "COLLABORATOR"}
    for association in ("CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "NONE"):
        assert association not in excluded, f"{association} would be skipped"

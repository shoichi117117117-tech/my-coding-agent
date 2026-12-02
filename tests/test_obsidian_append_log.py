from pathlib import Path

import yaml

from my_coding_agent.tools.obsidian import ObsidianAdapter


def test_append_log_creates_frontmatter_and_appends_native_callouts(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    adapter = ObsidianAdapter(str(vault))

    log_path = adapter.append_log(
        task_description="Repair the parser",
        status="FAILED",
        execution_history=[
            {"attempt": 1, "success": False, "output": "Traceback line 1\nline < 1"},
            {"attempt": 2, "success": True, "output": "All checks passed\nsecond line"},
        ],
    )

    assert log_path.parent == vault / "50_Logs" / "AgentLogs"
    assert log_path.name.startswith("agent_log_") and log_path.name.endswith(".md")
    content = log_path.read_text(encoding="utf-8")
    frontmatter, body = content.split("---\n", 2)[1:]
    metadata = yaml.safe_load(frontmatter)
    assert metadata["created"]
    assert metadata["type"] == "agent_log"
    assert metadata["area"] == "my-coding-agent"
    assert metadata["tags"] == ["agent-log", "my-coding-agent"]
    assert body.count("type: agent_log") == 0

    assert "> [!failure]- Attempt 1: ❌ Error" in content
    assert "> [!success]- Attempt 2: ✅ Pass" in content
    assert "> ```text\n> Traceback line 1\n> line < 1\n> ```" in content
    assert "> ```text\n> All checks passed\n> second line\n> ```" in content
    assert "<details>" not in content

    adapter.append_log("Second run", "SUCCESS", [])
    appended_content = log_path.read_text(encoding="utf-8")
    assert appended_content.count("\ntype: agent_log\n") == 1
    assert appended_content.count("# Agent Execution Logs") == 1
    assert "_No attempts executed._" in appended_content
    assert "- **Total Attempts**: `0`" in appended_content


def test_append_log_summarizes_long_task_and_preserves_full_prompt(tmp_path: Path) -> None:
    adapter = ObsidianAdapter(str(tmp_path / "vault"))
    task_description = "Fix parser formatting " + ("without losing output " * 10)

    log_path = adapter.append_log(task_description, "SUCCESS", [])
    content = log_path.read_text(encoding="utf-8")

    heading = next(line for line in content.splitlines() if line.startswith("### "))
    assert len(heading.split("Task: ", 1)[1]) <= 100
    assert heading.endswith("...")
    assert f"> {task_description.strip()}" in content
    assert "_No attempts executed._" in content

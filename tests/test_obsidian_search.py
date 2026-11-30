"""Unit tests for Pydantic-driven query extraction in BaseAgent and relevance-scored Obsidian search."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from my_coding_agent.agents.base import BaseAgent, SearchQueryExtraction
from my_coding_agent.agents.coder import CoderAgent
from my_coding_agent.agents.planner import PlannerAgent
from my_coding_agent.agents.tester import TesterAgent
from my_coding_agent.tools.obsidian import ObsidianAdapter


class MockAgent(BaseAgent):
    """Mock agent inheriting from BaseAgent to test structured query extraction behavior."""

    def __init__(self, mocked_keywords: list[str]) -> None:
        """Initialize mock agent with predefined keyword responses."""
        self.mocked_keywords = mocked_keywords
        self.logger = MagicMock()  # Mock Logger to avoid file/UI dependencies

    def call_llm_structured(
        self, messages: list, response_format: type[BaseModel]
    ) -> SearchQueryExtraction:
        """Simulate LLM response returning SearchQueryExtraction instance directly."""
        return SearchQueryExtraction(keywords=self.mocked_keywords)


@pytest.fixture
def temp_vault(tmp_path: Path) -> Path:
    """Set up a temporary Obsidian Vault structure with sample troubleshooting notes."""
    vault_dir = tmp_path / "ObsidianVault"
    trouble_dir = vault_dir / "resources" / "Troubleshooting"
    trouble_dir.mkdir(parents=True)

    # High-relevance note (Title + Tags match)
    note_1 = trouble_dir / "Pydantic_ValidationError.md"
    note_1.write_text(
        "---\n"
        "type: troubleshooting\n"
        "tags:\n"
        "  - pydantic\n"
        "  - validation\n"
        "---\n\n"
        "# [Issue] Pydantic ValidationError Fix\n\n"
        "Use model_validate_json to parse structured outputs safely.",
        encoding="utf-8",
    )

    # Low-relevance note (Body match only)
    note_2 = trouble_dir / "General_Python_Tips.md"
    note_2.write_text(
        "---\n"
        "type: resource\n"
        "tags:\n"
        "  - python\n"
        "---\n\n"
        "# [Guide] Python Best Practices\n\n"
        "When handling errors, log tracebacks clearly. pydantic is useful here.",
        encoding="utf-8",
    )

    return vault_dir


def _write_python_schema_guide(vault_dir: Path) -> tuple[Path, str]:
    """Create a long schema guide whose important pitfall occurs beyond snippet limits."""
    guide_dir = vault_dir / "resources" / "ProjectSchemas"
    guide_dir.mkdir(parents=True, exist_ok=True)
    filler = "\n".join(f"Reference detail {index}: keep project configuration consistent." for index in range(75))
    guide_content = (
        "---\n"
        "title: Python Project Configuration Guide\n"
        "type: schema_guide\n"
        "tags: [python, pyproject, pytest, uv]\n"
        "aliases: [pyproject.toml, Python Project Configuration]\n"
        "---\n\n"
        "# Python Project Setup Guide\n\n"
        "## Initialization\n"
        "Use `uv init --app` to bootstrap the project and `uv add --dev pytest` for development tools.\n\n"
        f"{filler}\n\n"
        "## Pitfalls & Anti-patterns\n\n"
        "### Pitfall #6: Test Import Paths with `pythonpath = [\"src\"]`\n"
        "When `pythonpath = [\"src\"]` is configured, tests must import `from string_tools import slugify`, "
        "not `from src.string_tools import slugify`.\n\n"
        "## Complete Guide Marker\n"
        "This closing section proves the full note was injected.\n"
    )
    guide_path = guide_dir / "Python Project Configuration Guide.md"
    guide_path.write_text(guide_content, encoding="utf-8")
    return guide_path, guide_content


def test_short_query_bypass() -> None:
    """Verify that short queries bypass LLM structured extraction within BaseAgent."""
    agent = MockAgent(mocked_keywords=["unused"])
    
    # Short query under 40 chars and <= 3 words should bypass call_llm_structured
    keywords = agent._extract_search_keywords("pydantic validation")
    assert keywords == ["pydantic", "validation"]


def test_noisy_query_extraction() -> None:
    """Verify that noisy long queries are converted to clean keywords using SearchQueryExtraction."""
    agent = MockAgent(mocked_keywords=["pydantic", "validationerror"])

    noisy_stacktrace = (
        'Traceback (most recent call last):\n'
        '  File "/usr/local/lib/python3.11/site-packages/pydantic/main.py", line 341, in __init__\n'
        'pydantic.errors.ValidationError: 1 validation error for TroubleshootingAnalysis'
    )

    keywords = agent._extract_search_keywords(noisy_stacktrace)
    assert keywords == ["pydantic", "validationerror"]


def test_relevance_scoring_priority(temp_vault: Path) -> None:
    """Verify that ObsidianAdapter ranks notes with title/tag matches higher in search results."""
    adapter = ObsidianAdapter(vault_path=temp_vault)
    
    # Pass clean keywords list extracted by BaseAgent
    content, sources = adapter.search_with_sources(query=["pydantic"])

    assert len(sources) == 2
    # The note with title and tag matches must be ranked first
    assert "Pydantic_ValidationError.md" in sources[0]
    assert "Relevance Score: 17" in content

def test_search_returns_matching_schema_guide_without_truncating_sections(tmp_path: Path) -> None:
    """Verify schema guides match metadata/aliases and are returned in full beyond snippet limits."""
    vault_dir = tmp_path / "vault"
    guide_path, guide_content = _write_python_schema_guide(vault_dir)
    archive_dir = vault_dir / "archives"
    logs_dir = vault_dir / "logs"
    archive_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    (archive_dir / "old_python_guide.md").write_text(
        "python pytest uv pyproject archived-only-marker", encoding="utf-8"
    )
    (logs_dir / "old_agent_log.md").write_text(
        "python pytest uv pyproject logged-only-marker", encoding="utf-8"
    )
    adapter = ObsidianAdapter(vault_path=vault_dir)

    result, sources = adapter.search_with_sources(
        "Create a Python project managed with uv and pytest using pyproject.toml"
    )

    assert len(guide_content.splitlines()) > 60
    assert len(guide_content) > 2500
    assert guide_path.name in result
    assert guide_content.strip() in result
    assert "Pitfall #6" in result
    assert 'pythonpath = ["src"]' in result
    assert "Complete Guide Marker" in result
    assert "archived-only-marker" not in result
    assert "logged-only-marker" not in result
    assert all("old_python_guide.md" not in source for source in sources)
    assert all("old_agent_log.md" not in source for source in sources)
    assert any("resources/ProjectSchemas/Python Project Configuration Guide.md" in source for source in sources)


def test_schema_guide_context_reaches_planner_coder_and_tester(tmp_path: Path, mocker) -> None:
    """Verify all agents receive complete vault schema guidance in their LLM input."""
    vault_dir = tmp_path / "vault"
    _, guide_content = _write_python_schema_guide(vault_dir)
    task = "Set up a Python project using uv, pytest, and pyproject.toml."
    expected_guidance = "Pitfall #6: Test Import Paths"

    planner = PlannerAgent(workspace_root=tmp_path, obsidian_vault_path=vault_dir)
    planner_call = mocker.patch.object(
        planner,
        "call_llm",
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"steps": []}'))]
        ),
    )
    planner.create_plan(task_instruction=task, auto_fetch_vault_rules=True)
    planner_context = planner_call.call_args.kwargs["messages"][0]["content"]

    coder = CoderAgent(workspace_root=tmp_path, obsidian_vault_path=vault_dir)
    coder_call = mocker.patch.object(
        coder,
        "call_llm",
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Implementation complete.", tool_calls=None))]
        ),
    )
    coder.execute_task(task_description=task, auto_fetch_vault_rules=True)
    coder_context = coder_call.call_args.kwargs["messages"][0]["content"]

    tester = TesterAgent(workspace_root=tmp_path, obsidian_vault_path=vault_dir)
    tester_call = mocker.patch.object(
        tester,
        "call_llm",
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="def test_example(): pass"))]
        ),
    )
    tester.generate_test_code(
        target_file="src/string_tools.py",
        code_content="def slugify(value): return value",
        test_requirements=task,
        auto_fetch_vault_rules=True,
    )
    tester_context = tester_call.call_args.kwargs["messages"][0]["content"]

    for context in (planner_context, coder_context, tester_context):
        assert expected_guidance in context
        assert 'from string_tools import slugify' in context
        assert "Complete Guide Marker" in context
        assert guide_content.strip() in context


def test_score_formatting_in_matched_sources(temp_vault: Path) -> None:
    """Verify that search_with_sources formats relative paths with scores for UI tree logging."""
    adapter = ObsidianAdapter(vault_path=temp_vault)
    _, sources = adapter.search_with_sources(query=["pydantic"])

    assert len(sources) == 2
    # Check that score annotation is correctly appended to relative path strings
    assert "Pydantic_ValidationError.md (Score: 17)" in sources[0]
    assert "General_Python_Tips.md (Score: 1)" in sources[1]


def test_ui_logger_tool_result_formatting(capsys: pytest.CaptureFixture) -> None:
    """Verify that ui_logger's tool_result renders tree structure with scores correctly."""
    from my_coding_agent.utils.ui import AgentLogger

    ui_logger = AgentLogger(agent_name="TesterAgent")
    
    mock_sources = [
        "resources/Troubleshooting/Pydantic_ValidationError.md (Score: 17)",
        "resources/Guides/General_Python_Tips.md (Score: 2)",
    ]

    # Execute UI logging
    ui_logger.tool_result(detail=mock_sources)

    captured = capsys.readouterr().out

    output_lines = [line.strip() for line in captured.splitlines() if line.strip()]
    
    assert "Read (2 files):" in captured
    assert "Pydantic_ValidationError.md" in captured
    assert "17" in captured
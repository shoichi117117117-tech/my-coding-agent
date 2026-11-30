"""Regression tests for Python src-layout pytest imports and repair feedback."""

import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from my_coding_agent import cli
from my_coding_agent.config import Config
from my_coding_agent.tools.terminal import ExecutionResult


def test_src_layout_pytest_config_uses_direct_package_imports(tmp_path: Path) -> None:
    """Run pytest in a minimal src-layout project with the required import convention."""
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")

    (tmp_path / "src" / "task_cli").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "task_cli" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "task_cli" / "main.py").write_text(
        "def list_tasks():\n    return ['write tests']\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_tasks.py").write_text(
        "from task_cli.main import list_tasks\n\n\n"
        "def test_list_tasks():\n    assert list_tasks() == ['write tests']\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "task-cli-src-layout-check"\nversion = "0.1.0"\n'
        'requires-python = ">=3.13"\n\n'
        '[tool.uv]\npackage = false\n\n'
        '[dependency-groups]\ndev = ["pytest>=9.1.1"]\n\n'
        '[tool.pytest.ini_options]\npythonpath = ["src"]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )

    config = tomllib.loads((tmp_path / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]
    assert "from src." not in (tmp_path / "tests" / "test_tasks.py").read_text(encoding="utf-8")

    result = subprocess.run(
        ["uv", "run", "pytest", "tests/test_tasks.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "1 passed" in result.stdout


def test_module_not_found_pytest_failure_reaches_coder_for_repair(tmp_path: Path, mocker) -> None:
    """Verify pytest stderr and Tester RCA reach Coder and trigger import repair on retry."""
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    mocker.patch.object(Config, "OBSIDIAN_VAULT_PATH", vault_dir)
    mocker.patch.object(Config, "MAX_RETRIES", 2)
    mocker.patch.object(Config, "validate", return_value=None)
    mocker.patch("my_coding_agent.cli.setup_file_logging")
    mocker.patch("my_coding_agent.cli.Prompt.ask", return_value="Build a Python task CLI")

    mock_planner = mocker.MagicMock()
    mock_planner.suggest_project_structure.return_value = {
        "folder_name": "task_cli",
        "main_file": "src/task_cli/main.py",
    }
    mock_planner.analyze_verification_strategy.return_value = {
        "target_file": "src/task_cli/main.py",
        "test_file": "tests/test_tasks.py",
        "test_command": "uv run pytest tests/test_tasks.py",
        "mode": "unit_test",
    }
    mock_planner.create_plan.return_value = json.dumps({"steps": []})
    mocker.patch("my_coding_agent.cli.PlannerAgent", return_value=mock_planner)

    workspace = tmp_path / "task_cli"
    pytest_error = "ModuleNotFoundError: No module named 'src'"
    tester_rca = (
        "The tests import src.task_cli.main while pytest pythonpath is src; "
        "use from task_cli.main and retain pythonpath = ['src']."
    )
    coder_calls = []

    def implement_or_repair(**kwargs):
        coder_calls.append(kwargs)
        if len(coder_calls) == 1:
            (workspace / "pyproject.toml").write_text(
                '[project]\nname = "task-cli"\nversion = "0.1.0"\n\n'
                '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
                encoding="utf-8",
            )
            (workspace / "src" / "task_cli").mkdir(parents=True)
            (workspace / "src" / "task_cli" / "__init__.py").write_text("", encoding="utf-8")
            (workspace / "src" / "task_cli" / "main.py").write_text(
                "def list_tasks():\n    return []\n", encoding="utf-8"
            )
            return

        context = kwargs["error_context"]
        assert pytest_error in context
        assert tester_rca in context
        assert "Exit Code: 2" in context
        test_file = workspace / "tests" / "test_tasks.py"
        test_file.write_text(
            "from task_cli.main import list_tasks\n\n\n"
            "def test_list_tasks():\n    assert list_tasks() == []\n",
            encoding="utf-8",
        )

    mock_coder = mocker.MagicMock()
    mock_coder.execute_task.side_effect = implement_or_repair
    mocker.patch("my_coding_agent.cli.CoderAgent", return_value=mock_coder)

    mock_tester = mocker.MagicMock()
    mock_tester.generate_test_code.return_value = (
        "from src.task_cli.main import list_tasks\n\n\n"
        "def test_list_tasks():\n    assert list_tasks() == []\n"
    )
    mock_tester.execute_task.return_value = tester_rca
    mocker.patch("my_coding_agent.cli.TesterAgent", return_value=mock_tester)

    mock_terminal = mocker.MagicMock()
    mock_terminal.run.side_effect = [
        ExecutionResult(
            success=False,
            returncode=2,
            stdout="",
            stderr=pytest_error,
            command="uv run pytest tests/test_tasks.py",
        ),
        ExecutionResult(
            success=True,
            returncode=0,
            stdout="1 passed",
            stderr="",
            command="uv run pytest tests/test_tasks.py",
        ),
    ]
    mocker.patch("my_coding_agent.cli.TerminalRunner", return_value=mock_terminal)

    mock_obsidian = mocker.MagicMock()
    mock_obsidian.read_rules.return_value = ""
    mocker.patch("my_coding_agent.cli.ObsidianAdapter", return_value=mock_obsidian)

    cli.run_agent_workflow(base_projects_dir=tmp_path)

    assert len(coder_calls) == 2
    repaired_import = (workspace / "tests" / "test_tasks.py").read_text(encoding="utf-8")
    assert "from task_cli.main import list_tasks" in repaired_import
    assert "from src." not in repaired_import
    assert tomllib.loads((workspace / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["pytest"]["ini_options"]["pythonpath"] == ["src"]
    assert mock_terminal.run.call_count == 2
    assert mock_tester.execute_task.call_args.kwargs["execution_log"].find(pytest_error) >= 0

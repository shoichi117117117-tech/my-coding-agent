# AGENTS.md — my-coding-agent

## Obsidian Vault Paths & Structure
- **Vault root:** `/home/shoichi-hatano/obsidian-vault`
- **PARA folders (lowercase):** `inbox/`, `projects/`, `areas/`, `resources/`, `archives/`, `logs/`
- **Language & tool rules:** Store reusable language/tooling rules and `type: schema_guide` documents under `resources/` (with core agent rules in `resources/AgentRules/`).
- **Exclusions:** Exclude `archives/` and `logs/` from vault retrieval searches so old post-mortems do not pollute active context.

## Architecture & Separation of Concerns
- **Do NOT hardcode domain rules into agent prompts:** Python, `uv`, `pytest`, and packaging rules live in `/home/shoichi-hatano/obsidian-vault/resources/` and are injected dynamically via `ObsidianAdapter.read_rules()` and `search_with_sources()`. Keep `Planner`, `Coder`, and `Tester` system prompts generic.
- **Preserve full `schema_guide` injection:** Never re-introduce line or character truncation on matched `type: schema_guide` notes, and ensure retrieved vault rules are passed to `Planner`, `Coder`, and `Tester`.
- **Principles:** Follow KISS, DRY, and SOLID. Use Pydantic v2 at data boundaries and inject configuration/paths rather than hardcoding them.

## Python, `uv` & `pytest` Conventions
- **Package layout & imports:** This project uses a `src/` layout with `pythonpath = ["src"]` in `[tool.pytest.ini_options]`. Never write `from src.<module> import ...` in `tests/` or application code—import the package directly from the `src/` root.
- **Manifest & dependencies:** Manage dependencies via `uv` (`uv add`, `uv add --dev`) or top-level PEP 735 `[dependency-groups]` in `pyproject.toml`—never nest `dependency-groups.dev` inside `[project]`.
- **Verification:** Run `uv run pytest` after every code change and ensure all tests pass before finishing.

## Post-Mortem Logging
- After resolving non-trivial bugs or architectural issues, log a concise note in `/home/shoichi-hatano/obsidian-vault/logs/YYYY-MM-DD-<slug>.md` with YAML frontmatter (`created`, `type`, `area`, `status`, `tags`).
import re
from datetime import datetime
from pathlib import Path
from typing import Any

_EXCLUDED_VAULT_PARTS = frozenset(
    {".obsidian", ".git", "archives", "logs", "40_archives", "50_logs"}
)


# --- Tool / Obsidian Adapter Implementation ---
class ObsidianAdapter:
    """Safe adapter for reading rules, searching knowledge notes, writing logs, 
    and saving troubleshooting notes in an existing PARA Obsidian Vault.
    """

    def __init__(self, vault_path: str):
        """Initialize the Obsidian adapter with the vault base path.

        :param vault_path: Absolute path to your Obsidian Vault.
        """
        self.vault_path = Path(vault_path)

        # Core rule filenames (stored in lowercase for fast matching)
        self.core_rule_files = {
            "general_rules.md",
            "python_style.md",
        }

        # Keyword mapping for conditional domain-specific rule loading
        self.domain_keywords = {
            "http_requests.md": ["http", "api", "request", "rest", "endpoint", "fetch", "axios"],
            "security_auth.md": ["auth", "security", "token", "jwt", "login", "password", "oauth"],
            "database.md": ["db", "database", "sql", "sqlite", "orm", "query", "postgres"],
        }

    def search_with_sources(
        self, query: str | list[str], max_results: int = 5
    ) -> tuple[str, list[str]]:
        """Search across all Markdown notes in Obsidian Vault with relevance scoring.

        :param query: Raw search query string or pre-extracted clean keyword list.
        :param max_results: Maximum number of non-schema notes to return; matching schema guides are always included in full.
        :return: Tuple containing (formatted_result_text, list_of_relative_file_paths)
        """
        if not self.vault_path.exists():
            return "Obsidian Vault directory does not exist.", []

        if isinstance(query, (str, list)):
            query_parts = [query] if isinstance(query, str) else query
            keywords = list(
                dict.fromkeys(
                    token
                    for part in query_parts
                    if isinstance(part, str)
                    for token in re.findall(r"[a-z0-9][a-z0-9_+-]*", part.lower())
                    if len(token) > 2 and token not in {"the", "and", "for", "with", "using", "from", "into"}
                )
            )[:30]
        else:
            return "Invalid search query type provided.", []

        if not keywords:
            return "Empty or invalid search query provided.", []

        scored_matches = []  # Tuples: (score, match block, relative path, is schema guide)

        for md_file in self.vault_path.rglob("*.md"):
            # Ignore configuration, git, archive, and log directories in current and legacy layouts.
            relative_parts = md_file.relative_to(self.vault_path).parts
            if any(part.casefold() in _EXCLUDED_VAULT_PARTS for part in relative_parts):
                continue

            try:
                content = md_file.read_text(encoding="utf-8")
                rel_path = md_file.relative_to(self.vault_path)
                rel_path_str = str(rel_path).replace("\\", "/")
                filename_lower = md_file.stem.lower()

                score = 0
                lines = content.splitlines()
                frontmatter_lines: list[str] = []
                if lines and lines[0].strip() == "---":
                    frontmatter_end = next(
                        (idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"),
                        len(lines),
                    )
                    frontmatter_lines = lines[1:frontmatter_end]

                is_schema_guide = any(
                    re.match(r"^type:\s*['\"]?schema_guide(?:['\"])?\s*$", line, re.IGNORECASE)
                    for line in frontmatter_lines
                )

                # Score title, full YAML metadata (including aliases/tags), and body matches.
                for kw in keywords:
                    if kw in filename_lower:
                        score += 10
                for line in frontmatter_lines:
                    if any(kw in line.lower() for kw in keywords):
                        score += 5

                matching_indices = [
                    idx for idx, line in enumerate(lines)
                    if any(kw in line.lower() for kw in keywords)
                ]
                score += len(matching_indices)
                if is_schema_guide and score:
                    score += 20

                if score > 0:
                    if is_schema_guide or (len(lines) <= 60 and len(content) <= 2500):
                        # Schema guides are injected whole so later policy sections are never lost.
                        snippet = content.strip()
                    elif matching_indices:
                        included_indices: set[int] = set()
                        for match_idx in matching_indices[:6]:
                            start = max(0, match_idx - 2)
                            end = min(len(lines), match_idx + 8)
                            included_indices.update(range(start, end))
                        ordered = sorted(included_indices)[:60]
                        snippet = "\n".join(lines[i] for i in ordered)
                    else:
                        snippet = "\n".join(lines[:30])

                    match_block = f"--- Note: [[{rel_path_str}]] (Relevance Score: {score}) ---\n{snippet}"
                    scored_matches.append((score, match_block, rel_path_str, is_schema_guide))

            except (OSError, UnicodeError):
                continue

        if not scored_matches:
            return (
                f"No relevant notes found in Obsidian Vault for query: '{query}'.",
                [],
            )

        # Always include every relevant schema guide, then fill remaining slots with other notes.
        scored_matches.sort(key=lambda x: x[0], reverse=True)
        schema_guides = [match for match in scored_matches if match[3]]
        other_matches = [match for match in scored_matches if not match[3]][:max_results]
        top_matches = schema_guides + other_matches
        formatted_text = "\n\n".join([match[1] for match in top_matches])
        matched_sources = [f"{match[2]} (Score: {match[0]})" for match in top_matches]
        
        return formatted_text, matched_sources

    def search(self, query: str, max_results: int = 5) -> str:
        """Search across all Markdown notes in the Obsidian Vault for matching keywords.
        Backward-compatible wrapper returning only the formatted text string.
        """
        result_text, _ = self.search_with_sources(query, max_results=max_results)
        return result_text

    def read_rules(
        self,
        task_instruction: str = "",
        relative_rules_folder: str = "resources/AgentRules",
    ) -> str:
        """Read core rules and append relevant vault notes, including complete matching schema guides."""
        if not self.vault_path.exists():
            return "No specific rules found."

        target_dir = self.vault_path / relative_rules_folder

        # Create default rules structure if directory does not exist
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            default_rule = target_dir / "general_rules.md"
            default_rule.write_text(
                "# Core Principles\n- Keep It Simple, Stupid (KISS).\n- Don't Repeat Yourself (DRY).\n- Ensure proper error handling.\n",
                encoding="utf-8",
            )

        task_lower = task_instruction.lower()
        rule_texts = []

        for md_file in target_dir.glob("*.md"):
            filename = md_file.name.lower()
            should_include = False

            # 1. Check if it is a core rule
            if filename in self.core_rule_files:
                should_include = True
            else:
                # 2. Check if it matches any registered domain rule pattern
                for domain_file, keywords in self.domain_keywords.items():
                    if domain_file in filename:
                        if any(kw in task_lower for kw in keywords):
                            should_include = True
                        break

            # 3. Read and append allowed rule files
            if should_include:
                try:
                    content = md_file.read_text(encoding="utf-8")
                    rule_texts.append(f"--- Rule: {md_file.name} ---\n{content}")
                except Exception as e:
                    rule_texts.append(f"--- Rule: {md_file.name} (Read Error: {e}) ---")

        if task_instruction.strip():
            relevant_notes, _ = self.search_with_sources(task_instruction, max_results=5)
            if not relevant_notes.startswith("No relevant notes found"):
                rule_texts.append(f"--- Relevant Vault Notes ---\n{relevant_notes}")

        return "\n\n".join(rule_texts) if rule_texts else "No specific rules found."

    def append_log(
        self,
        task_description: str,
        status: str,
        execution_history: list[dict[str, Any]],
        relative_log_folder: str = "50_Logs/AgentLogs",
    ) -> Path:
        """Append detailed execution logs including intermediate attempt errors to Obsidian."""
        target_dir = self.vault_path / relative_log_folder
        target_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now()
        log_file_name = f"agent_log_{now.strftime('%Y-%m')}.md"
        log_file_path = target_dir / log_file_name

        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        task_lines = [line.rstrip() for line in task_description.strip().splitlines()]
        task_text = "\n".join(task_lines)
        first_line = re.sub(r"\s+", " ", task_lines[0]).strip() if task_lines else "(no task description)"
        task_title = first_line if len(first_line) <= 100 else f"{first_line[:97].rstrip()}..."

        log_entry = [
            f"### [{timestamp}] Task: {task_title}",
        ]
        if task_text and task_text != task_title:
            log_entry.extend(f"> {line}" if line else ">" for line in task_lines)

        log_entry.extend(
            [
                f"- **Final Status**: `{status}`",
                f"- **Total Attempts**: `{len(execution_history)}`",
                "",
                "#### 🔄 Execution History & Self-Correction Trail:",
                "",
            ]
        )

        if not execution_history:
            log_entry.append("_No attempts executed._")

        for item in execution_history:
            attempt_num = item.get("attempt", 1)
            is_pass = item.get("success", False)
            output = str(item.get("output") or "").strip() or "No output returned."

            callout_type = "success" if is_pass else "failure"
            icon = "✅ Pass" if is_pass else "❌ Error"
            log_entry.append(f"> [!{callout_type}]- Attempt {attempt_num}: {icon}")
            log_entry.append("> ```text")
            log_entry.extend(f"> {line}" for line in output.splitlines())
            log_entry.append("> ```")
            log_entry.append("")

        log_entry.append("---")

        if not log_file_path.exists():
            frontmatter = (
                f"---\ncreated: {now.strftime('%Y-%m-%d')}\n"
                "type: agent_log\n"
                "area: my-coding-agent\n"
                "tags: [agent-log, my-coding-agent]\n"
                "---\n\n"
            )
            header = f"# Agent Execution Logs ({now.strftime('%Y-%m')})\n\n"
            log_file_path.write_text(frontmatter + header, encoding="utf-8")

        with log_file_path.open("a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(log_entry) + "\n")

        return log_file_path

    def save_troubleshooting_note(
        self,
        title: str,
        content: str,
        relative_folder: str = "30_Resources/Troubleshooting",
    ) -> Path:
        """Saves a troubleshooting markdown note into the designated Vault directory.

        :param title: Clean title of the note for file naming.
        :param content: Full Markdown content with YAML frontmatter.
        :param relative_folder: Relative path inside Obsidian Vault.
        :return: Absolute Path object of the saved file.
        """
        target_dir = self.vault_path / relative_folder
        target_dir.mkdir(parents=True, exist_ok=True)

        date_prefix = datetime.now().strftime("%Y-%m-%d")

        # Sanitize title for file system compatibility
        clean_title = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")
        clean_title = re.sub(r"_+", "_", clean_title)
        filename = f"{date_prefix}_{clean_title}.md"

        # Strip redundant outer markdown code block wrappers
        cleaned_content = content.strip()
        match = re.search(
            r"^```(?:markdown)?\s*([\s\S]*?)\s*```$", cleaned_content, re.IGNORECASE
        )
        if match:
            cleaned_content = match.group(1).strip()

        # Normalize YAML frontmatter indentation to prevent Obsidian parsing errors
        if cleaned_content.startswith("---"):
            parts = cleaned_content.split("---", 2)
            if len(parts) >= 3:
                yaml_part = "\n".join(
                    line.rstrip() for line in parts[1].strip().splitlines()
                )
                body_part = parts[2].lstrip()
                cleaned_content = f"---\n{yaml_part}\n---\n\n{body_part}"

        file_path = target_dir / filename
        file_path.write_text(cleaned_content, encoding="utf-8")
        return file_path
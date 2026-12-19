# Working with Claude Code

## The building blocks

| Tool | What it does | Where it lives | In this project |
|---|---|---|---|
| `CLAUDE.md` | Rules loaded in every session | Project root | [CLAUDE.md](../CLAUDE.md) |
| Skills (slash commands) | A reusable workflow, started with `/name` | `.claude/skills/<name>/SKILL.md` | `/log-day`, `/check-phase` |
| Subagents | A separate Claude with its own context that returns a summary | `.claude/agents/<name>.md` | `ml-reviewer` |
| Hooks | A command that always runs at a certain event | `.claude/settings.json` | None yet, see below |
| MCP servers | Connections to external tools and data | `claude mcp add` | None needed yet |

Older guides describe custom commands in `.claude/commands/`. They still work, but skills are now the recommended form.

**How to choose:** a rule that always applies goes in `CLAUDE.md`. A workflow you repeat becomes a skill. Something that must happen every time without exception becomes a hook. A long investigation goes to a subagent.

## A good working loop

1. **Start small.** Open Claude Code in this folder and name the phase and the task.
2. **Plan first** for anything that touches several files. Use plan mode, read the plan and correct it.
3. **Write the key part yourself.** Ask for an explanation or a hint before asking for the solution.
4. **Run it.** Ask Claude to run the tests and to show the real output.
5. **Review the changes** with `/code-review`, and ask about every line you do not understand.
6. **Commit** one idea at a time.
7. **Close the day** with `/log-day`.

Use `/clear` between unrelated tasks, so that old context does not confuse the new one.

## Prompts that help you learn

- "Explain what this training loop does line by line, and compare it with gradient descent in IPOPT terms."
- "Give me a hint, not the solution."
- "Here is my explanation of overfitting. What is wrong or missing?"
- "Ask me five questions about phase 2 and correct my answers."
- "What would make this result misleading? Check the train/test split."

## Useful skills by phase

Some of these are already installed on this computer. Type `/` in Claude Code to see the list.

| Phase | Skills |
|---|---|
| 1 | `python-patterns`, `python-testing` |
| 2 and 3 | `pytorch-patterns`, `mle-workflow`, `pdf-extract` for papers |
| 4 | `tdd-workflow` |
| 5 | `dashboard-builder`, `dataviz` |
| Any | `code-review`, `simplify`, `git-workflow` |

## Creating your own skill

Create `.claude/skills/<name>/SKILL.md`:

```markdown
---
name: my-skill
description: What it does and when to use it.
---

Steps that Claude must follow.
```

## Example hook: run the tests after each edit

Add this to `.claude/settings.json` when the tests are stable. Hooks run commands automatically, so read any hook before enabling it.

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [{ "type": "command", "command": "python -m pytest -q" }]
      }
    ]
  }
}
```

It uses the `python` that is active when Claude Code starts, so activate the virtual environment first.

## Good habits

- Never paste passwords or API keys into a prompt. Keep them in `.env`, which is not committed.
- Ask for sources when a number matters, such as a separation minimum.
- Claude can be wrong with confidence. Tests, plots and baselines are the judge.

Documentation: [skills](https://code.claude.com/docs/en/skills), [subagents](https://code.claude.com/docs/en/sub-agents), [hooks](https://code.claude.com/docs/en/hooks-guide), [overview](https://code.claude.com/docs/en/features-overview).

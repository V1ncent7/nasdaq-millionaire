# Contributing to nasdaq-millionaire

Thank you for your interest in contributing. This document covers how to set up a development environment, branch conventions, commit style, and the PR process.

## Development Setup

```bash
git clone https://github.com/V1ncent7/nasdaq-millionaire.git
cd nasdaq-millionaire
bash setup.sh
source .venv/bin/activate
cp .env.example .env   # edit with your API keys
```

Run the test suite to verify the environment is working:

```bash
pytest
```

## Branch Naming

| Prefix | Use |
|--------|-----|
| `feat/` | New feature or capability |
| `fix/` | Bug fix |
| `docs/` | Documentation only |
| `refactor/` | Code restructuring without behaviour change |
| `test/` | Adding or improving tests |
| `chore/` | Dependency updates, CI, tooling |

Examples: `feat/deepseek-v5-provider`, `fix/feishu-signing-secret`, `docs/backtest-guide`

## Commit Conventions

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>: <short description>

<optional body — what and why>
```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`

Examples:

```
feat(llm): add Gemini provider via OpenAI-compatible endpoint
fix(feishu): handle missing signing secret gracefully
docs(readme): add architecture diagram
```

## Before Submitting a PR

Run both checks and make sure they pass:

```bash
pytest            # all tests must pass
ruff check .      # no lint errors
```

If you are adding a new feature, add or update tests to maintain coverage.

## Pull Request Process

1. Fork the repository and create a branch from `main`.
2. Make your changes following the conventions above.
3. Push your branch and open a PR against `main`.
4. Fill in the PR description: what changed, why, and how you tested it.
5. A maintainer will review and may request changes before merging.

## Using Claude Code

The project ships with a `CLAUDE.md` that gives Claude Code full project context — commands, architecture, and key files.

```bash
claude    # reads CLAUDE.md automatically
```

Claude Code is useful for exploring the codebase, adding a new LLM provider, writing tests, or debugging agent output.

## Issue Reporting

Use the GitHub issue templates:

- **Bug report** — describe what happened, steps to reproduce, expected vs actual behaviour, and your environment (Python version, OS, LLM provider).
- **Feature request** — describe the use case and the proposed solution.

Before opening an issue, search existing issues to avoid duplicates.

## Code of Conduct

Be respectful and constructive. Critique ideas, not people. Harassment or personal attacks of any kind will not be tolerated.

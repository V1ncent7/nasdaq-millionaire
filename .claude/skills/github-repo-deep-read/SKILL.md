---
name: github-repo-deep-read
description: Deeply read a GitHub open-source project — judge its real value, summarize architecture and contracts, and extract concrete components/patterns that can be ported into the Nasdaq-Millionaire quant trading framework. Use when evaluating any third-party repo as a potential dependency, reference, or inspiration source.
origin: project
project: Nasdaq-Millionaire
---

# GitHub Repo Deep Read (Quant Framework Lens)

A disciplined process for reading an open-source GitHub project so we walk away with:

1. **A defensible value judgment** — is it worth depending on, porting from, or ignoring?
2. **An architecture summary** — modules, data flow, extension points, public contracts.
3. **A reusable-asset list** — concrete files, functions, patterns we can adopt for our quant framework.
4. **A risk register** — license traps, maintenance health, lock-in, security smells.

The skill is opinionated for our context: a Python multi-LLM agent quant trading system that already has data pipelines, ML models, a Feishu bot, and a backtest layer. Every read should answer: *what does this give us that we don't already have, and at what cost?*

## When to Use

- Evaluating a candidate library before adding it to `requirements.txt`.
- Surveying an ecosystem (e.g. "best open-source backtesters") and need ranked recommendations.
- Porting a specific subsystem (e.g. portfolio optimizer, alpha factor zoo) from another project.
- Diligence on a viral / hyped repo before committing engineering time.
- Building an internal **library catalog** that the team can consult later.

## Skill Output Contract

Every deep read MUST produce a markdown report with these eight sections, in this order:

```
1. Identity & Snapshot       (one paragraph + a fact table)
2. Value Verdict             (Adopt / Port-Parts / Reference-Only / Skip + justification)
3. Architecture Map          (modules, data flow, extension surfaces)
4. Public Contracts          (key classes/functions, signatures, invariants)
5. Reusable Assets for Us    (concrete files/patterns to copy or wrap)
6. Integration Plan          (how it slots into our stack, effort estimate)
7. Risks & Red Flags         (license, maintenance, security, lock-in)
8. Sources Read              (URLs and what each gave us)
```

Reports go under `docs/library-research/<repo-slug>.md` so the project accumulates a permanent catalog. A cross-repo synthesis goes in `docs/library-research/_index.md`.

## The Eight-Step Read

### Step 1 — Identity & Snapshot (5 min)

Pull these facts before reading any code. Use `gh repo view <owner>/<repo>` and the README:

| Field | Source |
|---|---|
| Stars / forks / open issues / open PRs | `gh repo view` JSON |
| Primary language(s) and % | repo languages endpoint |
| License | LICENSE file |
| First commit / last commit / commit cadence | `gh api repos/<o>/<r>/commits` |
| Latest release tag and date | `gh release list` |
| Maintainer entity (individual / org / company) | repo profile |
| Stated purpose (one sentence) | README hero / about |
| Install command | README install section |

**Stop-loss rule:** if last commit is >12 months old AND open issues outnumber closed last year, downgrade to Reference-Only by default.

### Step 2 — Read the README Like an Adversary (10 min)

Don't believe the README. Specifically look for:

- **What problem does it claim to solve?** Restate in one sentence in your own words.
- **What is conspicuously absent?** A backtester with no slippage docs is suspect. An LLM-agent framework with no eval section is suspect.
- **Who is the audience?** Academia, retail, institutional, course material. Audience predicts code quality and gotchas.
- **Marketing tells.** Phrases like "professional grade", "used by hedge funds", "200x faster" need verification, not trust.

### Step 3 — Map the Top-Level Layout (10 min)

Use `gh api repos/<o>/<r>/contents` or clone shallow. Produce a tree of the top 2 levels with one-line annotations:

```
src/
  core/         ← engine: order routing, event loop
  data/         ← OHLCV loaders, fundamental loaders
  strategies/   ← user-extensible strategy base class
  brokers/      ← IBKR, Alpaca, paper adapters
examples/       ← entry points worth reading first
tests/          ← coverage signal
docs/           ← API reference depth
```

Annotations come from skim-reading folder `__init__.py` / index files, not from clicking each file.

### Step 4 — Read the Examples Folder First (15 min)

Examples reveal the *intended* mental model faster than source. For each canonical example:

1. Transcribe the example to a 10-line shape (the steps a user takes).
2. Identify the API surface used (classes, methods).
3. Note what is hidden vs. explicit (data fetching, slippage, position sizing).

If examples are missing or trivially toy, that's a strong negative signal for production use.

### Step 5 — Read the Public Contracts (20 min)

Walk the top-level `__init__.py` (or equivalent export point). For each exported symbol that matters:

- Read its docstring and signature.
- Read the function body if it's <100 lines; otherwise just enter/exit logic.
- Capture invariants and assumptions (e.g. "assumes UTC timestamps", "DataFrame must be sorted").

Output a **Public Contracts** table:

| Symbol | Kind | Signature | Invariant / Gotcha |
|---|---|---|---|

### Step 6 — Probe the Failure Modes (15 min)

Open `tests/` and `issues`. Specifically:

- Search issues for `survivorship`, `lookahead`, `leak`, `slippage`, `commission`, `nan`, `timezone`, `memory`. These are the canonical quant correctness traps.
- Check whether tests exercise edge cases or just happy paths.
- Note any CVE, security advisory, or "this is unmaintained" issue thread.

A clean issue tracker with no quant-correctness threads on a backtest library is **suspicious, not reassuring** — it usually means low usage.

### Step 7 — Decide the Verdict (10 min)

Apply this decision rubric. Pick the **lowest** tier that any criterion forces:

| Tier | Criteria |
|---|---|
| **Adopt** | License compatible, active maintenance, solves a problem we have today, lower TCO than building, no major lock-in. |
| **Port-Parts** | Has 1-3 components clearly worth lifting, but full adoption has friction (heavy deps, conflicting style, partial overlap). |
| **Reference-Only** | Useful as a design reference or teaching artifact, but we won't take code. |
| **Skip** | Stale, license-incompatible, security risk, or strictly inferior to what we have. |

Justification must reference at least three specific files or facts.

### Step 8 — Write the Integration Plan (15 min)

For Adopt / Port-Parts verdicts only. Be concrete:

- **Where it plugs in.** Name the existing module under `Nasdaq-Millionaire/` it would touch.
- **What we wrap.** Always wrap third-party code behind our own interface so we can swap it.
- **Effort estimate.** Story-point bucket: XS (<2h), S (<1d), M (<3d), L (<1w), XL (>1w).
- **Test plan.** What invariants must hold after integration.
- **Rollback plan.** How we revert if it fails in shadow mode.

## Quant-Specific Reading Filters

When the repo is in our domain, apply these extra checks. These are the bugs that quietly destroy P&L:

1. **Lookahead bias.** Does the API let you "use future data by accident"? Look for `shift()`, `lag`, label leakage in feature pipelines.
2. **Survivorship bias.** Does the universe include delisted tickers? If not, all backtests are inflated.
3. **Slippage and commission realism.** Are these configurable, defaulted to zero, or hardcoded?
4. **Timezone handling.** Mixing exchange-local and UTC is the #1 source of "phantom alpha".
5. **Corporate actions.** Splits, dividends, mergers — is adjustment automatic or manual?
6. **Point-in-time fundamentals.** Restated data leaks the future. Does the loader expose `as_of`?
7. **Position sizing transparency.** Order ≠ fill. Are partial fills, limits, and rejects modeled?
8. **Data licensing.** A "free" data source is often free for non-commercial only — read the ToS, not just the README.

Flag every "no" in the report's Risks section.

## Tool Recipes

### Pull repo metadata fast

```bash
gh repo view <owner>/<repo> --json name,description,stargazerCount,forkCount,licenseInfo,pushedAt,createdAt,openIssuesCount,defaultBranchRef
```

### Skim repo structure without cloning

```bash
gh api "repos/<owner>/<repo>/contents/?ref=HEAD" --jq '.[] | "\(.type) \(.name)"'
```

### Sample the README and a key file

Prefer `WebFetch` to `raw.githubusercontent.com/<owner>/<repo>/HEAD/README.md` with a focused extraction prompt. Ask explicitly for: install command, minimal example, supported brokers/data sources, license, last-release date.

### Probe issues for quant traps

```bash
gh search issues "repo:<owner>/<repo> lookahead OR survivorship OR slippage" --limit 20
```

### Local clone only if porting

Don't clone unless you've already passed the Adopt / Port-Parts gate. Cloning costs more time than reading the web view.

## Anti-Patterns to Avoid

- **Don't grade on stars.** Stars correlate with marketing, not correctness. A 50k-star repo with no tests is still Skip-tier.
- **Don't trust benchmarks in the README.** Reproduce or discount them.
- **Don't read everything.** A deep read is bounded — ~90 minutes total. If you can't decide in that budget, the answer is Reference-Only.
- **Don't import without wrapping.** Direct imports from third-party libs into our domain code create migration debt.
- **Don't catalog without verdicts.** A library catalog with no Adopt/Skip column is just bookmarks.

## Output Template

Save reports to `docs/library-research/<slug>.md` using this template:

```markdown
# <Repo Name> — Deep Read

**Slug:** `<owner>/<repo>` • **Read date:** YYYY-MM-DD • **Reader:** Claude

## 1. Identity & Snapshot
<one paragraph + fact table>

## 2. Value Verdict
**Tier:** Adopt | Port-Parts | Reference-Only | Skip
**Justification:** <3+ specific facts>

## 3. Architecture Map
<top-level tree with one-line annotations>

## 4. Public Contracts
<table of key exported symbols + invariants>

## 5. Reusable Assets for Us
- <file or pattern> — <how we'd use it>

## 6. Integration Plan
- **Where:** <module in Nasdaq-Millionaire>
- **Wrap:** <our interface>
- **Effort:** XS | S | M | L | XL
- **Tests:** <invariants>
- **Rollback:** <how>

## 7. Risks & Red Flags
- License: <SPDX> + compatibility
- Maintenance: <commit cadence, bus factor>
- Quant traps: <which of the 8 it fails>
- Security: <known CVEs, deps>

## 8. Sources Read
- <URL> — <what it gave us>
```

## Index Maintenance

After each deep read, append a one-line row to `docs/library-research/_index.md`:

```
| <repo> | <tier> | <one-line takeaway> | <date> |
```

The index is the team's at-a-glance map of what we've evaluated and what to revisit.

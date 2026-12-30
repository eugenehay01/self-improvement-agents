# Roadmap

Ratchet is developed in small, shippable increments (roughly one milestone every
2–3 days). Each milestone lands as a pull request with tests.

## Phase 0 — Foundations
- [x] Package skeleton, MIT license, pytest suite
- [ ] Enable GitHub Actions CI (workflow ready in `ci/`; needs `workflows` permission or a manual copy)
- [x] Core types: `Message`, `ToolCall`, `LLMResponse`, serializable `Episode`
- [x] Tool registry with JSON-schema derivation from Python signatures
- [x] Agent loop with tool calling, step budget, error capture, episode hooks
- [x] `ScriptedLLM` deterministic backend (tests + replay)

## Phase 1 — Lineage & skills
- [x] **M1.1 Lineage store**: content-addressed, append-only version store for
      agent artifacts (skills, prompts, memory) with parent links, named refs
      (`HEAD`), history, diff, rollback, and on-disk persistence
- [x] **M1.2 Skills**: `SKILL.md` format (agentskills.io-compatible frontmatter),
      a skill library backed by the lineage store, skill injection into the
      agent's system prompt, and a `use_skill` / `list_skills` tool pair
  - [x] `SKILL.md` parser/serializer (stdlib-only frontmatter subset) and
        `SkillLibrary` with candidate vs. promoted skills
  - [x] System-prompt skill index and `list_skills` / `use_skill` tools
- [x] **M1.3 Real LLM backend**: OpenAI-compatible chat-completions adapter
      (works with OpenRouter, vLLM, Ollama, Nous Portal) using only the stdlib

## Phase 2 — The Improvement Ratchet (core differentiator)
- [x] **M2.1 Regression cases**: harvest successful episodes into replayable
      cases; checkers (exact, contains, regex, Python predicate, LLM-as-judge)
  - [x] `RegressionCase`, serialisable `Check` specs (exact / contains / regex /
        named predicate), and `case_from_episode` harvesting
  - [x] LLM-as-judge checker and a persistent regression suite
- [x] **M2.2 Evaluator**: run a suite against a candidate configuration, with
      per-case results, pass-rate, cost, and caching by (case, version) hash
  - [x] `Evaluator` replaying a suite through a candidate runner, with
        `EvaluationReport` (per-case results, pass-rate, steps, errors, timing)
  - [x] Verdict cache keyed by `(case.id, snapshot_id)` and persisted reports
- [x] **M2.3 Improvement Gate**: promote a candidate only if it has no
      regressions on previously-passing cases and meets improvement criteria;
      otherwise reject and keep the last known-good `HEAD`; record the verdict
      on the lineage node
  - [x] `GatePolicy`, `GateVerdict`, and `compare_reports` non-regression comparison
  - [x] `ImprovementGate` runner integrating `LineageStore` promotion/rejection and verdict `Note`s
- [ ] **M2.4 Reflector**: after an episode, the LLM proposes a new or revised
      skill as a gate candidate (Hermes-style learning, but gated)
  - [x] Part 1: reflection prompt, SKILL.md parser, and `Reflector` that commits
        the proposal as an unpromoted candidate tagged with its source episode
  - [ ] Part 2: wire the reflector to `ImprovementGate.review` and hide
        gate-rejected versions from `SkillLibrary.candidates()`

## Phase 3 — Memory, persistence, and CLI
- [ ] **M3.1 Gated memory**: memory writes as lineage candidates; contradiction
      checks against the regression suite
- [ ] **M3.2 Session store**: SQLite + FTS5 episode archive and search tool
- [ ] **M3.3 CLI**: `ratchet run`, `ratchet log`, `ratchet diff`,
      `ratchet rollback`, `ratchet eval`

## Phase 4 — Audit & visualization
- [ ] **M4.1 Lineage graph export** (Mermaid / DOT / JSON) with eval verdicts
- [ ] **M4.2 Improvement report**: "what did my agent learn this week and what
      did it reject, and why"
- [ ] **M4.3 Tamper-evident lineage**: hash-chained records, optional signing

## Phase 5 — Scale & safety
- [ ] Sandboxed tool execution (subprocess / Docker backends)
- [ ] MCP tool support
- [ ] Population search: evaluate several candidates in parallel and promote
      the best (ADAS-style, but with the same non-regression gate)
- [ ] Budget controls for eval cost; sampling strategies for large suites
- [ ] Benchmarks: show measured improvement over time vs. ungated learning

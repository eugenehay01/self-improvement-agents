# Ratchet — self-improving agents that can't get worse

> **Every self-improvement is a hypothesis. Ratchet tests it before it ships.**

Ratchet is a Python framework for building AI agents that learn from experience,
in the spirit of [Hermes Agent](https://github.com/NousResearch/hermes-agent):
the agent writes reusable skills after hard tasks, refines its own prompts, and
accumulates memory. The difference is what happens *before* a learned change is
allowed to affect future behavior.

## The unique feature: the Improvement Ratchet

Most self-improving agents let the model edit its own skills, prompts, or memory
directly. That works until a "helpful" rewrite silently breaks something that
used to work — and nobody notices, because there is no record of what changed or
any check that it still works.

In Ratchet, **every self-modification is a versioned candidate that must pass a
regression gate before it is promoted**:

1. **Episodes become tests.** When the agent completes a task successfully (and
   the outcome is confirmed by a checker or the user), the episode is harvested
   into a replayable *regression case*. The agent's own track record becomes its
   test suite, growing automatically with use.
2. **Changes are candidates, not edits.** A new skill, a rewritten skill, a
   prompt tweak, or a memory write is proposed as a new version in a
   content-addressed **lineage store** (think: git for agent behavior).
3. **The gate decides.** The candidate configuration is evaluated against the
   regression suite. It is promoted only if it **does not break anything that
   previously passed** and meets the improvement criteria (e.g. fixes the case
   that motivated it). Otherwise it is rejected and the agent stays on the last
   known-good version.
4. **Everything is auditable and reversible.** Every version records its parent,
   author (agent or human), motivation, and eval results. You can inspect the
   lineage graph, diff any two versions, and roll back with one command.

The name comes from the mechanism: like a ratchet, measured capability only
moves in one direction.

## How it differs from similar projects

| Project | Self-improvement mechanism | What's missing that Ratchet adds |
|---|---|---|
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | Creates skills after complex tasks, improves them during use, curated memory, session search | Skill/memory edits are applied directly: no regression check, no version lineage, no automatic rollback |
| [Voyager](https://github.com/MineDojo/Voyager) | Skill library of code, self-verification per task | Verifies only the new skill on its own task; doesn't re-check previously solved tasks when skills change; Minecraft-specific |
| [Letta / MemGPT](https://github.com/letta-ai/letta) | Agent-managed tiered memory | Memory writes are unvalidated; no notion of a regression suite for behavior |
| [DSPy](https://github.com/stanfordnlp/dspy) optimizers | Offline prompt/program optimization against a metric and dataset | Needs a hand-built dataset and runs offline; Ratchet harvests its dataset from live use and gates changes online |
| [ADAS](https://github.com/ShengranHu/ADAS) / [Gödel Agent](https://github.com/Arvid-pku/Godel_Agent) | Meta-agent searches over / rewrites agent designs and code | Research prototypes optimizing a benchmark score; no persistent lineage, production gating, or rollback for a deployed agent |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands) | Strong coding agent | Not self-improving across sessions |

Ratchet is complementary to these: it's the safety/verification layer that makes
continuous self-improvement trustworthy enough to leave running.

## Status

Early development — see [ROADMAP.md](ROADMAP.md). What exists today:

- A provider-agnostic agent loop with tool calling and step budgets
- A tool registry that derives JSON schemas from Python signatures
- Deterministic `ScriptedLLM` backend for tests and replay
- `OpenAICompatibleLLM`: stdlib-only chat-completions adapter for OpenAI,
  OpenRouter, vLLM, Ollama, Nous Portal and other compatible servers
- Serializable `Episode` trajectories (the raw material for regression cases)
- `LineageStore`: content-addressed, append-only versioning of agent artifacts
  (skills, prompts, memory) with candidates, promotion, rollback, snapshots,
  diffs, annotations, a reflog, and tamper-evident on-disk persistence
- Skills: agentskills.io-style `SKILL.md` files in a lineage-backed `SkillLibrary`,
  surfaced to the agent as a name+description index in the system prompt plus
  `list_skills` / `use_skill` tools that load full instructions on demand

## Quickstart

```bash
git clone https://github.com/eugenehay01/self-improvement-agents.git
cd self-improvement-agents
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

```python
from ratchet import Agent, LLMResponse, ScriptedLLM, ToolCall, ToolRegistry

tools = ToolRegistry()

@tools.register
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

# ScriptedLLM is a deterministic stand-in. For a real model, use e.g.
# OpenAICompatibleLLM("llama3.1", base_url="http://localhost:11434/v1")  # Ollama
# OpenAICompatibleLLM("gpt-4o-mini")  # reads OPENAI_API_KEY
llm = ScriptedLLM([
    LLMResponse(tool_calls=[ToolCall(name="multiply", arguments={"a": 6, "b": 7})]),
    "6 × 7 = 42",
])

episode = Agent(llm=llm, tools=tools).run("What is 6 times 7?")
print(episode.final_answer)   # 6 × 7 = 42
print(episode.succeeded)      # True
```

### Versioning a learned skill

```python
from ratchet import LineageStore

store = LineageStore(".ratchet/lineage")        # or LineageStore() for in-memory
v1 = store.commit("skill", "web-research", "Search, then cite sources.", message="learned")
cand = store.commit("skill", "web-research", "Search twice, cite sources.",
                    move_head=False, message="proposed refinement")
store.content("skill", "web-research")          # still v1: candidate not promoted
store.annotate(cand.id, "gate", {"verdict": "promoted", "regressions": 0})
store.promote(cand.id, reason="gate passed")
store.rollback("skill", "web-research")         # back to v1; history is kept
print(store.diff(v1.id, cand.id))
```

### Giving the agent skills

```python
from ratchet import Agent, ScriptedLLM, Skill, SkillLibrary

skills = SkillLibrary()                         # or SkillLibrary(LineageStore(path))
skills.add(Skill(name="csv-clean", description="Normalize CSV headers.",
                 body="Lowercase headers and strip whitespace."))
agent = Agent(llm=ScriptedLLM(["ok"]), skills=skills)
print(agent.build_system_prompt())              # ends with "- csv-clean: Normalize CSV headers."
# The agent can call use_skill(name="csv-clean") to load the full body.
```

## Architecture (target)

```
            ┌──────────── Agent loop ────────────┐
 task ───▶  │ system prompt + active skills/memory│ ──▶ Episode
            │ LLM ⇄ tools                         │
            └─────────────────────────────────────┘
                                │
          harvest successes     ▼                 propose change
   ┌──────────────────┐   ┌───────────┐   ┌─────────────────────┐
   │ Regression suite │◀──│ Reflector │──▶│ Candidate version   │
   └──────────────────┘   └───────────┘   │ (lineage store)     │
            │                              └─────────────────────┘
            └──────────────▶  Improvement Gate  ◀────────┘
                         promote ✔ / reject + rollback ✘
```

## License

MIT — see [LICENSE](LICENSE).

from ratchet import (
    Agent,
    AgentConfig,
    LLMResponse,
    ScriptedLLM,
    Skill,
    SkillLibrary,
    ToolCall,
    ToolRegistry,
    register_skill_tools,
    skill_index,
)


def make_library():
    lib = SkillLibrary()
    lib.add(Skill(name="pdf-extract", description="Extract text and tables from PDF files.", body="# Steps\n1. Open the file."))
    lib.add(Skill(name="csv-clean", description="Normalize CSV headers.", body="Lowercase all headers."))
    return lib


def test_skill_index_lists_active_skills_sorted():
    index = skill_index(make_library())
    lines = index.splitlines()
    assert lines[0] == "## Skills"
    assert lines[-2:] == ["- csv-clean: Normalize CSV headers.", "- pdf-extract: Extract text and tables from PDF files."]
    assert "Steps" not in index  # bodies are disclosed only via use_skill


def test_skill_index_empty_library_is_empty_string():
    assert skill_index(SkillLibrary()) == ""


def test_skill_index_excludes_candidates_and_retired():
    lib = make_library()
    lib.add(Skill(name="draft-skill", description="Not yet promoted."), candidate=True)
    lib.remove("csv-clean")
    index = skill_index(lib)
    assert "draft-skill" not in index and "csv-clean" not in index
    assert "pdf-extract" in index


def test_system_prompt_includes_index_and_is_live():
    lib = make_library()
    agent = Agent(llm=ScriptedLLM(["ok"]), config=AgentConfig(system_prompt="BASE"), skills=lib)
    prompt = agent.build_system_prompt()
    assert prompt.startswith("BASE\n\n## Skills")
    lib.add(Skill(name="new-skill", description="Learned later."))
    assert "- new-skill: Learned later." in agent.build_system_prompt()


def test_agent_without_skills_keeps_plain_prompt_and_tools():
    agent = Agent(llm=ScriptedLLM(["ok"]), config=AgentConfig(system_prompt="BASE"))
    assert agent.build_system_prompt() == "BASE"
    assert len(agent.tools) == 0


def test_empty_library_keeps_plain_prompt_but_registers_tools():
    agent = Agent(llm=ScriptedLLM(["ok"]), config=AgentConfig(system_prompt="BASE"), skills=SkillLibrary())
    assert agent.build_system_prompt() == "BASE"
    assert "list_skills" in agent.tools and "use_skill" in agent.tools


def test_list_and_use_skill_tools():
    reg = ToolRegistry()
    lib = make_library()
    register_skill_tools(reg, lib)
    assert '"name": "csv-clean"' in reg.execute("list_skills", {})
    body = reg.execute("use_skill", {"name": "pdf-extract"})
    assert body.startswith("# Skill: pdf-extract\nExtract text and tables from PDF files.\n\n# Steps")
    err = reg.execute("use_skill", {"name": "nope"})
    assert err.startswith("ERROR: unknown skill 'nope'") and "csv-clean, pdf-extract" in err


def test_use_skill_sees_promoted_candidate():
    reg, lib = ToolRegistry(), SkillLibrary()
    register_skill_tools(reg, lib)
    v = lib.add(Skill(name="late", description="Promoted later.", body="v2 body"), candidate=True)
    assert reg.execute("use_skill", {"name": "late"}).startswith("ERROR")
    lib.store.promote(v.id)
    assert "v2 body" in reg.execute("use_skill", {"name": "late"})


def test_register_skill_tools_does_not_clobber_existing():
    reg = ToolRegistry()

    @reg.register
    def use_skill(name: str) -> str:
        """Custom loader."""
        return "custom"

    register_skill_tools(reg, make_library())
    assert reg.execute("use_skill", {"name": "pdf-extract"}) == "custom"
    assert "list_skills" in reg


def test_agent_loop_loads_skill_via_tool():
    lib = make_library()
    seen = {}

    def answer(messages, tools):
        seen["tools"] = {t["function"]["name"] for t in tools}
        seen["system"] = messages[0].content
        return LLMResponse(content=f"done: {messages[-1].content.splitlines()[0]}")

    llm = ScriptedLLM([LLMResponse(tool_calls=[ToolCall(name="use_skill", arguments={"name": "pdf-extract"})]), answer])
    ep = Agent(llm=llm, skills=lib).run("Extract the PDF")
    assert ep.final_answer == "done: # Skill: pdf-extract"
    assert {"list_skills", "use_skill"} <= seen["tools"]
    assert "- pdf-extract:" in seen["system"]

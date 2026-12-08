from ratchet import Agent, AgentConfig, Episode, LLMResponse, ScriptedLLM, ToolCall, ToolRegistry


def calculator_registry():
    reg = ToolRegistry()

    @reg.register
    def multiply(a: int, b: int) -> int:
        """Multiply two integers."""
        return a * b

    return reg


def test_direct_answer_without_tools():
    agent = Agent(llm=ScriptedLLM(["42"]))
    ep = agent.run("What is the answer?")
    assert ep.final_answer == "42"
    assert ep.succeeded
    assert ep.steps == 1
    assert [m.role for m in ep.messages] == ["system", "user", "assistant"]


def test_tool_use_loop_feeds_results_back():
    def answer_from_tool(messages, tools):
        assert tools and tools[0]["function"]["name"] == "multiply"
        tool_msg = messages[-1]
        assert tool_msg.role == "tool" and tool_msg.name == "multiply"
        return LLMResponse(content=f"The product is {tool_msg.content}.")

    llm = ScriptedLLM(
        [LLMResponse(tool_calls=[ToolCall(name="multiply", arguments={"a": 6, "b": 7})]), answer_from_tool]
    )
    ep = Agent(llm=llm, tools=calculator_registry()).run("6*7?")
    assert ep.final_answer == "The product is 42."
    assert ep.steps == 2
    assert [tc.name for tc in ep.tool_calls] == ["multiply"]
    assert llm.exhausted


def test_max_steps_stops_runaway_loops():
    looping = [LLMResponse(tool_calls=[ToolCall(name="multiply", arguments={"a": 1, "b": 1})])] * 5
    agent = Agent(llm=ScriptedLLM(looping), tools=calculator_registry(), config=AgentConfig(max_steps=3))
    ep = agent.run("loop")
    assert ep.stop_reason == "max_steps"
    assert ep.steps == 3
    assert not ep.succeeded
    assert ep.final_answer is None


def test_backend_error_is_recorded_not_raised():
    ep = Agent(llm=ScriptedLLM([])).run("anything")
    assert ep.stop_reason == "error"
    assert "exhausted" in ep.error
    assert not ep.succeeded


def test_on_episode_hooks_receive_episode():
    seen = []
    agent = Agent(llm=ScriptedLLM(["ok"]), on_episode=[seen.append])
    ep = agent.run("hi")
    assert seen == [ep]


def test_custom_system_prompt_is_first_message():
    llm = ScriptedLLM(["ok"])
    Agent(llm=llm, config=AgentConfig(system_prompt="Be terse.")).run("hi")
    assert llm.calls[0][0].content == "Be terse."


def test_episode_round_trips_through_dict():
    llm = ScriptedLLM(
        [LLMResponse(tool_calls=[ToolCall(name="multiply", arguments={"a": 2, "b": 3})]), "6"]
    )
    ep = Agent(llm=llm, tools=calculator_registry()).run("2*3")
    clone = Episode.from_dict(ep.to_dict())
    assert clone.to_dict() == ep.to_dict()

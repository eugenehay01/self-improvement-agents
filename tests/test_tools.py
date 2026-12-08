import json

import pytest

from ratchet import ToolRegistry


def make_registry():
    reg = ToolRegistry()

    @reg.register
    def add(a: int, b: int = 0) -> int:
        """Add two integers."""
        return a + b

    @reg.register(name="shout", description="Uppercase text.")
    def _shout(text: str) -> str:
        return text.upper()

    @reg.register
    def boom() -> None:
        """Always fails."""
        raise ValueError("nope")

    return reg


def test_schema_derived_from_signature():
    reg = make_registry()
    schema = reg.get("add").schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "add"
    assert fn["description"] == "Add two integers."
    assert fn["parameters"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert fn["parameters"]["required"] == ["a"]


def test_custom_name_and_description():
    reg = make_registry()
    assert "shout" in reg
    assert reg.get("shout").description == "Uppercase text."
    assert len(reg) == 3
    assert {s["function"]["name"] for s in reg.schemas()} == {"add", "shout", "boom"}


def test_execute_serializes_results_and_errors():
    reg = make_registry()
    assert reg.execute("add", {"a": 2, "b": 3}) == "5"
    assert reg.execute("shout", {"text": "hi"}) == "HI"
    assert reg.execute("boom", {}) == "ERROR: ValueError: nope"
    assert reg.execute("missing", {}).startswith("ERROR: unknown tool")


def test_execute_json_for_structures():
    reg = ToolRegistry()

    @reg.register
    def info() -> dict:
        return {"x": [1, 2]}

    assert json.loads(reg.execute("info", {})) == {"x": [1, 2]}


def test_duplicate_registration_rejected():
    reg = make_registry()
    with pytest.raises(ValueError):
        reg.register(lambda: 1, name="add")


def test_unknown_tool_get_raises():
    with pytest.raises(KeyError):
        ToolRegistry().get("nope")

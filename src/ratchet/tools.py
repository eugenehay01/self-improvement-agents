"""Tool definitions and a registry that exposes them to the model.

Tools are plain Python callables. A JSON-schema description is derived from the
function signature and docstring, in the OpenAI function-calling format.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, get_type_hints

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict[str, Any] = field(default_factory=dict)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def _schema_from_signature(func: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:  # pragma: no cover - unresolvable annotations
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        hint = hints.get(pname, str)
        origin = getattr(hint, "__origin__", hint)
        props[pname] = {"type": _JSON_TYPES.get(origin, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    """A named collection of tools the agent may call."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Any:
        """Register a function as a tool. Usable as ``@registry.register``."""

        def _wrap(f: Callable[..., Any]) -> Callable[..., Any]:
            tool = Tool(
                name=name or f.__name__,
                description=(description or inspect.getdoc(f) or "").strip(),
                func=f,
                parameters=_schema_from_signature(f),
            )
            if tool.name in self._tools:
                raise ValueError(f"tool {tool.name!r} already registered")
            self._tools[tool.name] = tool
            return f

        return _wrap(func) if func is not None else _wrap

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(f"unknown tool {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool and return its result serialized as a string.

        Errors are caught and returned as text so the model can recover.
        """
        if name not in self._tools:
            return f"ERROR: unknown tool {name!r}"
        try:
            result = self._tools[name](**arguments)
        except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
            return f"ERROR: {type(exc).__name__}: {exc}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result)
        except TypeError:
            return str(result)

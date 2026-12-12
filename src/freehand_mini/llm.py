"""Provider-agnostic LLM client (LiteLLM) plus a scripted mock backend for tests."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Protocol

from .meter import TurnUsage


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TurnUsage = field(default_factory=TurnUsage)

    def to_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in self.tool_calls
            ]
        return msg


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


class LiteLLMClient:
    """Thin wrapper over `litellm.completion` (supports Gemini, Claude, OpenAI, Ollama)."""

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        try:
            import litellm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "litellm is required for live API calls. "
                "Install it with: pip install 'freehand-mini[llm]'"
            ) from exc

        resp = litellm.completion(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
        )
        choice = resp.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in getattr(choice, "tool_calls", None) or []:
            raw_args = tc.function.arguments or "{}"
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed = {"command": raw_args}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=parsed))

        usage_obj = getattr(resp, "usage", None)
        prompt_details = getattr(usage_obj, "prompt_tokens_details", None)
        cached = getattr(prompt_details, "cached_tokens", 0) or 0
        usage = TurnUsage(
            input_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            cached_input_tokens=cached,
            output_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
        )
        return LLMResponse(
            content=choice.content or "",
            tool_calls=tool_calls,
            usage=usage,
        )


class ScriptedMockLLM:
    """Deterministic mock LLM for offline tests and `--dry-run` demos."""

    def __init__(
        self,
        model: str,
        handler: Callable[[list[dict[str, Any]], list[dict[str, Any]], int], LLMResponse],
    ) -> None:
        self.model = model
        self._handler = handler
        self._call_count = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self._call_count += 1
        return self._handler(messages, tools, self._call_count)

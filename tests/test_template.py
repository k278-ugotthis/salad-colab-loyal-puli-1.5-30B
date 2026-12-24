"""Verify our prepared messages render cleanly against Loyal Puli 1.5's real chat_template.jinja."""
from __future__ import annotations

from pathlib import Path

import pytest
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import SandboxedEnvironment

from app.parser import prepare_messages_for_template

SCRATCH_TEMPLATE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "576163a3-3bd9-4ecb-8786-55107303c2bc/scratch/puli_hf/chat_template.jinja"
)


class _NoopGenerationExtension(Extension):
    """Minimal stand-in for transformers' AssistantTracker ({% generation %}...{% endgeneration %})."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def _raise_exception(msg: str):
    raise RuntimeError(msg)


@pytest.mark.skipif(not SCRATCH_TEMPLATE.is_file(), reason="HF chat_template.jinja not staged in scratch")
def test_real_chat_template_renders_efforts_and_tools():
    env = SandboxedEnvironment(extensions=[_NoopGenerationExtension])
    env.globals["raise_exception"] = _raise_exception
    tpl = env.from_string(SCRATCH_TEMPLATE.read_text(encoding="utf-8"))

    for effort, strength in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)]:
        rendered = tpl.render(
            bos_token="<|begin_of_text|>",
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort=effort,
            add_generation_prompt=True,
        )
        assert f"Reasoning strength: {strength}." in rendered
        assert rendered.endswith("<|start|>assistant")

    raw_messages = [
        {"role": "user", "content": "Check Hanoi weather"},
        {
            "role": "assistant",
            "reasoning_content": "Call get_weather.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Hanoi", "metric": true}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 26}'},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    # Raw JSON string arguments must raise inside the real Jinja template
    with pytest.raises(Exception, match="dict"):
        tpl.render(bos_token="<|begin_of_text|>", messages=raw_messages, tools=tools, add_generation_prompt=True)

    # After our normalization, rendering succeeds with ATEM XML and <tool_output>
    fixed = prepare_messages_for_template(raw_messages)
    rendered = tpl.render(
        bos_token="<|begin_of_text|>",
        messages=fixed,
        tools=tools,
        reasoning_effort="low",
        add_generation_prompt=True,
    )
    assert '<atem:invoke name="get_weather">' in rendered
    assert '<atem:parameter name="city">Hanoi</atem:parameter>' in rendered
    assert '<atem:parameter name="metric">true</atem:parameter>' in rendered
    assert '<tool_output name="get_weather">' in rendered

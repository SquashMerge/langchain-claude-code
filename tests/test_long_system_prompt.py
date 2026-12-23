"""A system prompt longer than Linux's 128 KiB per-argument limit reaches the CLI."""

import asyncio
import os
import stat

import pytest
from claude_agent_sdk import ResultMessage
from langchain_core.messages import HumanMessage, SystemMessage

from langchain_claude_code import claude_chat_model as module
from langchain_claude_code import ChatClaudeCode

LIMIT = module._MAX_SYSTEM_PROMPT_ARGUMENT_BYTES
RESULT = ResultMessage(
    subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
    num_turns=1, session_id="s", total_cost_usd=0.0, usage={},
)


class Client:
    """Record what the CLI would receive while its session is open."""

    seen: list[dict] = []
    fail = False

    def __init__(self, options):
        self.options = options

    async def __aenter__(self):
        prompt = self.options.system_prompt
        record = {"prompt": prompt}
        if isinstance(prompt, dict):
            record["path"] = prompt["path"]
            record["mode"] = stat.S_IMODE(os.stat(prompt["path"]).st_mode)
            with open(prompt["path"], "rb") as handle:
                record["content"] = handle.read().decode("utf-8")
        Client.seen.append(record)
        if Client.fail:
            raise RuntimeError("the CLI did not start")
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, prompt):
        pass

    async def receive_response(self):
        path = Client.seen[-1].get("path")
        Client.seen[-1]["present_during_session"] = path is None or os.path.exists(path)
        yield RESULT


@pytest.fixture(autouse=True)
def client(monkeypatch):
    Client.seen, Client.fail = [], False
    monkeypatch.setattr(module, "ClaudeSDKClient", Client)


def run(prompt, stream=False):
    messages = [SystemMessage(prompt), HumanMessage("hi")]

    async def call():
        model = ChatClaudeCode(model="sonnet")
        if stream:
            return [chunk async for chunk in model.astream(messages)]
        return await model.ainvoke(messages)

    asyncio.run(call())
    return Client.seen[-1]


@pytest.mark.parametrize("stream", [False, True])
def test_long_prompt_is_passed_in_a_private_file(stream):
    prompt = "é" * LIMIT  # over the limit in bytes, not in characters
    seen = run(prompt, stream)
    assert seen["prompt"] == {"type": "file", "path": seen["path"]}
    assert seen["content"] == prompt
    assert seen["mode"] == 0o600
    assert seen["present_during_session"]
    assert not os.path.exists(seen["path"])


@pytest.mark.parametrize("size, in_file", [(LIMIT, False), (LIMIT + 1, True)])
def test_only_a_prompt_over_the_limit_uses_a_file(size, in_file):
    seen = run("x" * size)
    assert isinstance(seen["prompt"], dict) is in_file


@pytest.mark.parametrize("stream", [False, True])
def test_file_is_removed_when_the_cli_fails_to_start(stream):
    Client.fail = True
    with pytest.raises(RuntimeError, match="did not start"):
        run("x" * (LIMIT + 1), stream)
    assert not os.path.exists(Client.seen[-1]["path"])


def test_model_level_prompt_is_covered_and_left_unchanged():
    prompt = "x" * (LIMIT + 1)
    model = ChatClaudeCode(model="sonnet", system_prompt=prompt)
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    assert Client.seen[-1]["content"] == prompt
    assert model.system_prompt == prompt

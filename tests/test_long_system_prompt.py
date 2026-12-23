"""The CLI gets the system prompt in a private file: Linux limits an argument to 128 KiB, and others can see it."""

import asyncio
import os
import stat
import subprocess
import sys

import pytest
from claude_agent_sdk import ResultMessage
from langchain_core.messages import HumanMessage, SystemMessage

from langchain_claude_code import claude_chat_model as module
from langchain_claude_code import ChatClaudeCode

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
@pytest.mark.parametrize("prompt", ["Be kind.", "é" * 100_000])
def test_the_prompt_is_passed_in_a_private_file(prompt, stream):
    seen = run(prompt, stream)
    assert seen["prompt"] == {"type": "file", "path": seen["path"]}
    assert seen["content"] == prompt
    assert seen["mode"] == 0o600
    assert seen["present_during_session"]
    assert not os.path.exists(seen["path"])


def test_the_file_is_utf_8_whatever_the_locale():
    code = """if True:
        from langchain_claude_code.claude_chat_model import ClaudeAgentOptions, _system_prompt_transport
        options = ClaudeAgentOptions(system_prompt="caf\\xe9 \\u2026")
        with _system_prompt_transport(options), open(options.system_prompt["path"], "rb") as file:
            print(ascii(file.read().decode("utf-8")))"""
    plain = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run([sys.executable, "-c", code], env=plain, capture_output=True, text=True)
    assert done.stdout.strip() == ascii("caf\xe9 \u2026"), done.stderr


def test_a_byte_that_is_not_utf_8_goes_through():
    options = module.ClaudeAgentOptions(system_prompt=os.fsdecode(b"caf\xe9"))  # as a program reads a file name
    with module._system_prompt_transport(options), open(options.system_prompt["path"], "rb") as file:
        assert file.read() == b"caf\xe9"


@pytest.mark.parametrize("stream", [False, True])
def test_file_is_removed_when_the_cli_fails_to_start(stream):
    Client.fail = True
    with pytest.raises(RuntimeError, match="did not start"):
        run("Be kind.", stream)
    assert not os.path.exists(Client.seen[-1]["path"])


def test_model_level_prompt_is_covered_and_left_unchanged():
    prompt = "Be kind."
    model = ChatClaudeCode(model="sonnet", system_prompt=prompt)
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    assert Client.seen[-1]["content"] == prompt
    assert model.system_prompt == prompt

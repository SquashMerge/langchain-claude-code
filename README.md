# langchain-claude-code

[![PyPI version](https://badge.fury.io/py/langchain-claude-code.svg)](https://badge.fury.io/py/langchain-claude-code)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

LangChain chat model wrapper for the Claude Code Agent SDK. Use Claude Code as a drop-in LangChain `BaseChatModel` with full tool support, streaming, and LangGraph compatibility.

## Prerequisites

**Claude Code CLI** (required):

```bash
npm install -g @anthropic-ai/claude-code
```

## Installation

```bash
pip install langchain-claude-code
```

With example dependencies:

```bash
pip install langchain-claude-code[examples]
```

## Authentication

### Option 1: API Key (for Anthropic API users)

```python
from langchain_claude_code import ClaudeCodeChatModel

model = ClaudeCodeChatModel(api_key="sk-ant-...")
```

Or set the environment variable:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### Option 2: OAuth Token (for Claude Max subscribers)

```python
from langchain_claude_code import ClaudeCodeChatModel

model = ClaudeCodeChatModel(oauth_token="...")
```

Or set the environment variable:

```bash
export CLAUDE_CODE_OAUTH_TOKEN="..."
```

## Quick Start

### Basic Usage

```python
import asyncio
from langchain_claude_code import ClaudeCodeChatModel
from langchain_core.messages import HumanMessage

async def main():
    model = ClaudeCodeChatModel(model="sonnet")
    response = await model.ainvoke([HumanMessage(content="What is 2 + 2?")])
    print(response.content)

asyncio.run(main())
```

### With Tool Binding

```python
from langchain_claude_code import ClaudeCodeChatModel
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchTool

model = ClaudeCodeChatModel(model="haiku")
model = model.bind_tools([DuckDuckGoSearchTool()])

response = await model.ainvoke([
    HumanMessage(content="Search for the latest news about AI")
])
```

### Using Claude Code's Built-in Tools

```python
from langchain_claude_code import ClaudeCodeChatModel, ClaudeTool

model = ClaudeCodeChatModel(
    model="sonnet",
    allowed_tools=[
        ClaudeTool.WEB_SEARCH,
        ClaudeTool.WEB_FETCH,
        ClaudeTool.BASH,
        ClaudeTool.READ,
        ClaudeTool.WRITE,
    ],
)
```

### Handing Tool Calls Back

By default Claude Code runs bound tools itself, and your agent sees only the final answer.
With `hand_back_tools=True` the model returns `tool_calls` like other chat models. Your agent
runs the tools, with its own middleware, runtime arguments and limits, while Claude Code waits
for the results.

```python
from langchain.agents import create_agent
from langchain_claude_code import ClaudeCodeChatModel, hand_back_scope

agent = create_agent(ClaudeCodeChatModel(model="sonnet", hand_back_tools=True), tools=[...])

async with hand_back_scope():
    result = await agent.ainvoke({"messages": [("user", "...")]})
```

Put `hand_back_scope()` around each agent run. One Claude Code process then answers all steps
of the run, and every process is stopped when the block ends. Without it each step starts a new
process that reads the conversation as text; this is also what happens if earlier messages,
tools, the system prompt or model options change during the run. Lines added to the end of the
system prompt are passed on to the waiting process. The object that `async with` returns counts
the processes in `started` and lists calls to tools that were not offered in `refused`, also
those of sub-agents.

A conversation that is read as text, and everything added during a run, is written as one JSON
object per message, with its role and its text. So no text in a message can pass for another
message. A short note at the end of the system prompt explains this to the model.

This mode needs `mcp` 2 and Claude Code 2.1.296 or newer; older versions are refused with an
error. `define_tools(tools)` tells you which tools cannot be offered, and why.

What is different in this mode:

- Only bound tools are offered, and none with `tool_choice="none"`. Built-in tools, settings
  files, `CLAUDE.md`, memory, hooks, plugins and other MCP servers are off.
- Of the options of `ClaudeAgentOptions`, a caller can set `model`, `fallback_model`,
  `system_prompt`, `thinking`, `max_thinking_tokens`, `effort`, `betas`, `max_turns`,
  `max_budget_usd`, `task_budget`, `disallowed_tools`, `cwd`, `cli_path`, `env`,
  `max_buffer_size`, `stderr`, `debug_stderr` and `client_app`. All others are ignored, for
  example `hooks`, `plugins`, `settings`, `skills`, `agents`, `add_dirs`, `resume`, `extra_args`,
  `user`, `permission_mode` and `allowed_tools`.
- Each step arrives as one whole message; there is no partial text while the model writes.
- The model reads the result of a failed tool as text that begins with "The tool call failed:".
- `usage_metadata` counts each step once. `total_cost_usd` comes only with the final answer and
  covers all steps of that process.
- Every failure of a model call raises `ClaudeCodeError`, with the original error as its cause
  and the HTTP status in `status_code` if there is one. If a
  usage limit of the subscription is used up, `resets_at` has the Unix time at which it resets.
- Claude Code does not shorten a long conversation by itself, because its summary could leave out
  text that was added to the instructions during the run. Use LangChain's `SummarizationMiddleware`
  with a trigger below the context window of the model. If the conversation does not fit anyway,
  the error is also LangChain's `ContextOverflowError`.
- If the model calls a tool that was not offered, Claude Code tells the model so itself. The
  name is logged and listed in `response_metadata["refused_tool_calls"]`.
- If the model's answer ends with a refusal, none of its tool calls is handed back.
- Claude Code does not save the conversation to disk. The one exception is in the known limits.
  Claude Code logs the name, time and duration of each tool call in its cache folder, but not the
  arguments or the result.

Known limits:

- Claude Code saves a tool result of more than 500,000 characters in its configuration folder, and
  the model gets only a note about it. Shorten such results in your agent.
- Without summarization in your agent, a conversation that fills the context window ends with an
  error.
- Each waiting process needs about 130 MB of memory.
- If the host program is killed so that it cannot clean up, Claude Code goes on by itself for a
  moment: it tells the model that the tools fail until the model gives up. No tool runs.
- On Python 3.11 and 3.12 a program can hang if `asyncio.run` ends in the few milliseconds in
  which a process is being created. This is a fault of asyncio.
- With a Claude Code older than 2.1.323 (set with `cli_path`), `resets_at` can be missing although
  a usage limit is used up.
- Claude Code adds a short note about its environment (folder, system, model, date) to the
  instructions.
- Images in user messages reach the model only as `[image]`. Images in tool results arrive, but
  not again after a new process has read the conversation as text. Other files, such as PDFs,
  reach the model only as `[file]` in a user message and as JSON text in a tool result.

### Streaming

```python
async for chunk in model.astream([HumanMessage(content="Write a poem")]):
    print(chunk.content, end="", flush=True)
```

## Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `str` | `"opus"` | Model to use: `opus`, `sonnet`, `haiku` |
| `permission_mode` | `str` | `"default"` | Permission mode: `default`, `acceptEdits`, `plan`, `bypassPermissions` |
| `allowed_tools` | `list` | `[]` | List of allowed Claude Code tools |
| `disallowed_tools` | `list` | `[]` | List of disallowed tools |
| `system_prompt` | `str` | `None` | Custom system prompt |
| `max_turns` | `int` | `None` | Maximum conversation turns |
| `max_budget_usd` | `float` | `None` | Maximum budget in USD |
| `cwd` | `str` | `None` | Working directory for file operations |
| `api_key` | `str` | `None` | Anthropic API key |
| `oauth_token` | `str` | `None` | Claude Code OAuth token |
| `hand_back_tools` | `bool` | `False` | Return tool calls to the caller instead of running them in Claude Code |

## Permission Modes

| Mode | Description |
|------|-------------|
| `default` | Prompts for confirmation on potentially dangerous operations |
| `acceptEdits` | Automatically accepts file edits without confirmation |
| `plan` | Planning mode - generates plans without executing |
| `bypassPermissions` | Bypasses all permission checks (use with caution) |

> **Security Note**: When using `acceptEdits` or `bypassPermissions`, Claude Code will modify your filesystem without confirmation. Use these modes only in sandboxed environments or when you trust the input.

## Available Tools

```python
from langchain_claude_code import ClaudeTool

# File operations
ClaudeTool.READ
ClaudeTool.WRITE
ClaudeTool.EDIT
ClaudeTool.GLOB
ClaudeTool.GREP

# Shell
ClaudeTool.BASH
ClaudeTool.BASH_OUTPUT

# Web
ClaudeTool.WEB_SEARCH
ClaudeTool.WEB_FETCH

# Other
ClaudeTool.TASK
ClaudeTool.TODO_WRITE
```

## Examples

See the [examples/](examples/) directory for complete examples:

- `bind_tools_example.py` - Using LangChain tools with Claude Code
- `deepagents_example.py` - Integration with DeepAgents/LangGraph

## License

MIT License - see [LICENSE](LICENSE) for details.

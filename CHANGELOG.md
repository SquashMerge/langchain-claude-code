# Changelog

## 0.1.7

### Added

- `hand_back_tools=True`: the model returns `tool_calls` and Claude Code waits while the calling
  agent runs them. Tools with injected runtime arguments work, and agent middleware sees every
  call. Off by default. See "Handing Tool Calls Back" in the README.
- `hand_back_scope()`, `define_tools()` and `ClaudeCodeError` for this mode. The error says when a
  used-up usage limit resets, and is LangChain's `ContextOverflowError` if the conversation does
  not fit. Claude Code's own shortening of long conversations is off in this mode.

### Changed for everybody

- The system prompt always goes to Claude Code in a private temporary file. Until now a short one
  was on the command line, where other users of the computer can read it. This needs a writable
  temporary folder. If the program is killed during a call, the file stays there. The file is
  UTF-8 whatever the locale is. The SDK option `user` no longer works together with a system prompt
  if it names another user, because that user cannot read the file.
- Optional tool arguments stay optional. Until now the model was told that every argument is
  required.
- Prompts are sent as they are. Until now Claude Code added the content of a file to the prompt
  wherever it read `@/path`.
- Needs `claude-agent-sdk` 0.2.181 or newer (`<0.3`), which sends prompts unchanged and brings
  Claude Code 2.1.323.
- Needs `langchain-core` 1.2.10 or newer, which has `ContextOverflowError`.

Nothing else changes for callers that do not turn the new mode on.

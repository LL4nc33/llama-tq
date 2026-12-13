# Web UI

`llama-server` serves a chat interface on the same port as its API. Its look is experimental.

![The llama-tq web UI: a coding answer, an explanation in the light theme, then an agent that fixes a failing test](images/llama-tq-ui.svg)

## Start

Start the server with a model:

```sh
llama-server -m model.gguf
```

Then open http://localhost:8080 in a browser. `--host` and `--port` change the address, `--no-webui` turns the
interface off and leaves the API.

## Chat

The interface keeps your conversations in the browser. It has search, an archive, groups and tabs, slash commands and
@mentions, Mermaid and SVG previews, voice messages and dictation. A gauge shows how much of the context a conversation
uses, and a long conversation can be compacted. The model manager searches Hugging Face and downloads models. A reply
keeps generating when the connection drops, and the page picks it up again.

Settings come in two parts: the essentials and an advanced list. The About page shows the version, the sources and the
license.

## Agent mode

With tools the model can read and search files, run shell commands and edit files. This starts the server with all
built-in tools and the MCP proxy of the interface:

```sh
llama-server -m model.gguf --agent
```

The chat form then shows the working folder of the conversation; tools that take a path start there. Each tool call
asks first: allow it once, always allow the tool, or deny it. Settings → Tools lists every tool with an "Always allow"
switch, and the agent trace shows each call with its result.

The tools run where the server runs, or in a container or over SSH with `--tools-runtime`. `--ui-agent` turns on the
agent mode without server tools: the model then only gets the tools that run in the browser and MCP servers the browser
reaches itself. Details and the MCP configuration: [server README](../tools/server/README.md#agent-mode-tool-runtimes-and-mcp-servers).

## Access from other machines

On an address other than localhost the server refuses to start with tools or MCP servers unless an API key is set:

```sh
llama-server -m model.gguf --agent --host 0.0.0.0 --api-key-file key.txt
```

The interface asks for the key and keeps it in the browser.

## Defaults

`--webui-config` sets the defaults of the settings, for example how many rounds of tool calls the agent may run before it stops:

```sh
llama-server -m model.gguf --agent --webui-config '{"agenticMaxTurns":100}'
```

`--webui-config-file` reads the same JSON from a file.

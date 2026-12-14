# Floo MCP

Build and run production web apps from a dspy-go agent through Floo's remote
MCP server. [Floo](https://getfloo.com) gives agents hosting, Postgres, auth,
scheduled jobs and storage, managed through MCP. This example connects to the
Streamable HTTP endpoint at `https://api.getfloo.com/mcp`, discovers its tools
with `tools.RegisterMCPTools`, and either lists them or selects one with
`registry.Get` and calls `tool.Execute`. It does not require an LLM. See the
[Floo MCP docs](https://getfloo.com/docs/guides/mcp) for the full tool list.

The pinned `mcp-go` client supports stdio. The example uses the documented
`mcp-remote` bridge to connect it to Streamable HTTP, sending
`Authorization: Bearer <FLOO_KEY>` (expanded by the bridge from its
environment, so the key never appears in command-line arguments) and a
`User-Agent: dspy-go/floo-mcp-example` header. It does not change the
library's provider defaults or existing configuration.

## Run

Install the Go version required by the root `go.mod`, Node.js 20 or newer, and
the bridge:

```sh
npm install --global mcp-remote@0.14.3
```

Get a Floo API key from your Floo account (Floo offers a 7-day free trial),
then from the repository root:

```sh
export FLOO_KEY=your-floo-api-key
# List the tools Floo exposes:
go run ./examples/floo_mcp
# Call one tool with JSON arguments:
go run ./examples/floo_mcp -tool <tool-name> -args '{"key": "value"}'
```

Results are printed as the text returned by the MCP tool, or as JSON for
non-text results. `-timeout` bounds the whole run (default: one minute);
Ctrl+C also cancels it and stops the bridge. MCP tool errors produce a nonzero
exit status. The bridge honors `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY`
when set.

The example sets `MCP_REMOTE_CONFIG_DIR` to a temporary directory and removes
it on exit, isolating the bridge from any saved OAuth credentials.

With the bridge installed, run the local HTTP fixture tests (no live Floo
requests) using `go test -race ./examples/floo_mcp`. They check tool
registration, listing and execution, the bearer and user-agent headers, and
tool errors.

To use these discovered tools in an agent, pass the same registry to
`modules.NewReAct(signature, registry, maxIterations)` and configure its LLM
separately, so the agent can deploy and run apps on Floo as part of a program.

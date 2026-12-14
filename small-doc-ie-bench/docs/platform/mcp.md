# MCP server

The ADBI platform ships an [MCP](https://modelcontextprotocol.io) server. Claude, Claude Code, Cursor or any other MCP client can then hand document, privacy and workflow tasks to the small models running on your own servers. The server is a thin proxy: each tool calls one platform route with your API key, and nothing runs on the agent's machine.

## Tools

| Tool | Platform route | Use it to |
|---|---|---|
| `extract_document` | `POST /v1/extract/text` or `/v1/extract/file` | Get schema-shaped JSON (invoice, claim, a saved custom schema) from one document |
| `parse_document` | `POST /v1/documents/parse` | Turn a PDF or image into markdown, page by page (optional strategy, page range, language) |
| `detect_pii` | `POST /v1/security/pii/detect` | Find personal data spans in text (pattern rules, plus a deployed encoder when `model` is set) |
| `anonymize_text` | `POST /v1/security/anonymize` | Mask personal data, optionally reversibly (returns a `vault_token`) |
| `deanonymize_text` | `POST /v1/security/deanonymize` | Restore masked values with the `vault_token` |
| `check_prompt` | `POST /v1/security/guardrails/check` | Screen untrusted text for injection, jailbreaks, secrets, PII and denylisted topics (optional classifier `model`) |
| `search_collection` | `POST /v1/documents/collections/{name}/search` | Retrieve passages (hybrid keyword + vector, optional reranker) from an indexed collection |
| `ask_collection` | `POST /v1/documents/collections/{name}/ask` | Get a cited answer from an indexed collection, written by the chat `model` you name; `refused` when nothing relevant is indexed |
| `run_workflow` | `POST /v1/workflows/{name}/runs` | Start a saved workflow (returns `run_id`, `status`, `mode`); optionally wait up to 120 s |
| `get_run` | `GET /v1/workflows/runs/{id}` | Read a run's status and step outputs |
| `chat_small_model` | `POST /v1/chat/completions` | Delegate a short text task to a deployed small model |
| `embed_texts` | `POST /v1/embeddings` | Embed up to 256 texts |
| `list_capabilities` | `GET /v1/platform/products`, `/v1/models`, `/openapi.json` | See which tools this platform serves, its product lines and deployed models |

Resources: `adbi://schemas` (saved custom schemas), `adbi://schemas/{name}` (one schema), `adbi://workflows` (saved workflows), `adbi://workflows/{name}` (one workflow with its steps).

Failures come back as tool errors (`isError: true`) the agent can act on. If a route isn't deployed on your platform, the agent is told the capability isn't available and is pointed to `list_capabilities`, which reports each tool as `available` or `not deployed`. A real 404, such as an unknown run, keeps the platform's message. An agent also gets a clear message for a rejected key, a model that is still loading (with its ETA), a rate limit or an unreachable platform.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ADBI_BASE_URL` | `http://127.0.0.1:8000` | Platform API base URL |
| `ADBI_API_KEY` | none | Platform API key, sent as `X-API-Key` |

The server needs the `mcp` extra (`pip install "small-doc-ie-bench[mcp]"`).

## Local: stdio

The agent starts the server as a subprocess. Documents can be passed by `file_path` on the same machine, or as `content_base64` + `filename`.

Claude Code:

```bash
claude mcp add --transport stdio \
  --env ADBI_BASE_URL=https://adbi.example.com \
  --env ADBI_API_KEY=sk-... \
  adbi -- python -m docie_bench.platform.mcp --stdio
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "adbi": {
      "command": "python",
      "args": ["-m", "docie_bench.platform.mcp", "--stdio"],
      "env": {
        "ADBI_BASE_URL": "https://adbi.example.com",
        "ADBI_API_KEY": "sk-..."
      }
    }
  }
}
```

Use the absolute path to the Python interpreter of the environment where the package is installed if `python` on `PATH` is a different one.

## Shared: streamable HTTP

```bash
ADBI_BASE_URL=https://adbi.example.com python -m docie_bench.platform.mcp --http --host 127.0.0.1 --port 8765
```

The endpoint is `http://<host>:8765/mcp` (stateless, JSON responses, documents up to 50 MB). Each caller sends its own platform key, and the server forwards it on every tool call and resource read:

```bash
claude mcp add --transport http adbi https://mcp.adbi.example.com/mcp \
  --header "X-API-Key: sk-..."
```

`Authorization: Bearer sk-...` works too. Notes for a shared deployment:

- **Keys.** A caller that sends no key falls back to `ADBI_API_KEY`. If you set that variable on a shared server, everyone who can reach the port acts with that key. Leave it unset unless the port is private.
- **Host check.** Only loopback `Host` headers are accepted by default (DNS-rebinding protection). Behind a reverse proxy with TLS, add each public name with `--allowed-host mcp.adbi.example.com` (repeatable). Any other `Host` gets HTTP 421.
- **Files.** `file_path` is turned off over HTTP, because it would read files on the server host. Callers send `content_base64` + `filename` instead. `--allow-local-files` turns it back on for a trusted single-user setup.

# Using Vectoria from an AI client (MCP)

Vectoria ships an MCP server, so Claude Desktop, Cursor, OpenCode, Zed, Continue.dev or any other MCP client can search, filter and analyse the dataset you have open in the browser.

```
AI client (stdio) → ~/.vectoria-mcp/index.js → local relay (ws://127.0.0.1:3700)
                                                       ↕
                                         SharedWorker in the Vectoria tab
                                                       ↕
                                         window.browserMLFetch() (same pipeline the UI uses)
```

The relay only listens on `127.0.0.1`. Your dataset stays in the browser tab, and the client only gets what its tool calls return, like search hits, excerpts or cluster exemplars. Those results then go to whichever model provider the client uses.

## Requirements

- **Node.js 20+** ([nodejs.org](https://nodejs.org))
- **macOS/Linux:** Python 3. The shell installer uses it to edit client config files. On macOS, run `xcode-select --install`.
- **Windows:** PowerShell 5.1+. Python isn't needed.

## Install

The installer downloads the MCP bundle to `~/.vectoria-mcp`, installs its dependencies and adds a `vectoria` entry to every client it finds.

macOS / Linux:

```bash
curl -fsSL https://vectoria.app/static/install-mcp.sh | bash
```

Windows PowerShell:

```powershell
$script = Invoke-RestMethod 'https://vectoria.app/static/install-mcp.ps1'; & ([scriptblock]::Create($script))
```

Example output:

```
✅ Configured:  Claude Desktop, Cursor
⏭  Not found:   OpenCode, Zed, Continue.dev
```

If you run Vectoria yourself, point the installer at it with `--base-url http://localhost:5050` (PowerShell: `-BaseUrl`).

## Connect

1. Fully quit your AI client and reopen it, so it starts the Vectoria server.
2. Open Vectoria and load a dataset.
3. Go to **Settings → MCP integration** and turn on **MCP Bridge**.
4. If the browser asks for local network access, choose **Allow**.
5. The status should read **● Connected · Claude Desktop**, or whichever client you use.

## Two ways to get answers

- **Local browser model**: Ask answers inside Vectoria, using your GPU.
- **AI client via MCP**: Vectoria unloads its local model but keeps the cached files. It still does the retrieval, and your AI client writes the answer in its own chat via `query_rag_external`. In this mode the Ask pane in the browser is read-only.

Tool calls always start from the AI client. Vectoria can't push a prompt into your client, so buttons in the UI that hand work to the client give you an instruction to paste there.

## Tools (33)

| Category | Tools |
|---|---|
| Search | `search`, `hybrid_search`, `get_document`, `get_documents_by_cluster` |
| RAG | `query_rag_local` (answered by the browser model), `query_rag_external` (answered by your client) |
| Data | `get_visualization_data`, `get_cluster_summary`, `get_dataset_stats`, `get_point_neighbors` |
| Metadata | `get_metadata_schema`, `set_metadata_filters`, `clear_metadata_filters` |
| Config | `get_config`, `set_config` |
| Dataset | `list_datasets`, `get_dataset_info` |
| Analysis | `summarize_cluster`, `get_outliers`, `cross_tabulate`, `aggregate`, `compare_clusters`, `multi_vector_search`, `query_with_citations`, `filter_to_subset` |
| Annotations | `annotate_documents`, `list_annotations` |
| Cluster labels | `set_cluster_label` |
| Metrics | `register_metric`, `list_metrics` |
| Sessions | `save_analysis_session`, `list_sessions`, `load_analysis_session` |

### Metadata filters

- `set_metadata_filters` validates filters and keeps them for the active dataset until it changes or is cleared.
- Filters passed inline to a tool call override the stored ones for those fields. Stored filters on other fields still apply.
- Filters apply *before* ranking in BM25, semantic, hybrid, RAG and multi-vector search.
- Responses report the active filters and how many documents matched out of the total.
- An invalid field returns an error. A filter that matches nothing returns an empty result, never unfiltered data.
- Filters set over MCP are separate from the filters in the browser UI.

### Scope and cluster labels

- `query_rag_external` takes `scope: "current"` to search only the current lasso selection or filtered view.
- To label a cluster from your client: call `summarize_cluster` with `summarizer: "external"`, write a label from the exemplars it returns, then save it with `set_cluster_label`. The map shows where each label came from.
- Ask conversations in the browser aren't exposed over MCP, and your client keeps its own history.

## Manual config

Use this if the installer can't find your client. `command` must be an absolute path to `node`.

Claude Desktop / Cursor:

```json
{
  "mcpServers": {
    "vectoria": {
      "command": "/absolute/path/to/node",
      "args": ["/Users/you/.vectoria-mcp/index.js", "--allowed-origin", "https://vectoria.app"]
    }
  }
}
```

OpenCode (`~/.config/opencode/config.json`):

```json
{
  "mcp": {
    "vectoria": {
      "type": "local",
      "command": ["/absolute/path/to/node", "/Users/you/.vectoria-mcp/index.js", "--allowed-origin", "https://vectoria.app"]
    }
  }
}
```

Zed (`~/.config/zed/settings.json`):

```json
{
  "context_servers": {
    "vectoria": {
      "command": {
        "path": "/absolute/path/to/node",
        "args": ["/Users/you/.vectoria-mcp/index.js", "--allowed-origin", "https://vectoria.app"]
      }
    }
  }
}
```

Continue.dev (`~/.continue/config.json`):

```json
{
  "mcpServers": [
    {
      "name": "vectoria",
      "command": "/absolute/path/to/node",
      "args": ["/Users/you/.vectoria-mcp/index.js", "--allowed-origin", "https://vectoria.app"]
    }
  ]
}
```

| Client | Config file |
|---|---|
| Claude Desktop | macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`<br>Windows: `%APPDATA%\Claude\claude_desktop_config.json` |
| Cursor | `~/.cursor/mcp.json` |
| OpenCode | `~/.config/opencode/config.json` |
| Zed | macOS/Linux: `~/.config/zed/settings.json`<br>Windows: `%APPDATA%\Zed\settings.json` |
| Continue.dev | `~/.continue/config.json` |

## Troubleshooting

**Stuck on "Waiting for local MCP client"**
- Fully quit the AI client, including any background process, and reopen it.
- Check that the client config has a `vectoria` entry pointing at `~/.vectoria-mcp/index.js` (Windows: `%USERPROFILE%\.vectoria-mcp\index.js`).
- Keep the Vectoria tab open with **MCP Bridge** turned on.

**"Local relay not reachable"**
- Allow local network access for `vectoria.app` in the browser's site settings, then turn **MCP Bridge** off and on again.
- Your AI client starts the relay. If the client isn't running, there's nothing to connect to.

**"MCP relay update required"**
- Re-run the installer, fully restart the AI client, reload Vectoria and turn the bridge on again.

## Uninstall

```bash
curl -fsSL https://vectoria.app/static/install-mcp.sh | bash -s -- --uninstall
```

```powershell
$script = Invoke-RestMethod 'https://vectoria.app/static/install-mcp.ps1'; & ([scriptblock]::Create($script)) -Uninstall
```

This deletes `~/.vectoria-mcp` and removes the `vectoria` entry from every client config it finds.

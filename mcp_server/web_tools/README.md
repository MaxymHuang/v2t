# MCP Web Tools Server

Python MCP server that gives models access to:

- `web_search` (DuckDuckGo text results)
- `news_search` (DuckDuckGo news results)
- `weather_lookup` (wttr.in weather data)
- `browse_url` (fetch and clean webpage text)

## Setup

From repo root:

```bash
uv sync
```

## Run

```bash
uv run python -m mcp_server.web_tools.server
```

## Optional Environment Variables

- `WEB_TOOLS_TIMEOUT_SEC` (default `10`)
- `WEB_TOOLS_USER_AGENT` (default `v2chat-mcp-web-tools/1.0 (+https://github.com/MaxymHuang/v2chat)`)
- `TEST_MAX_TOKENS` and app-level model settings are unrelated to this MCP server

## Cursor MCP Configuration Example

Add this server to your MCP settings:

```json
{
  "mcpServers": {
    "web-tools": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/home/gaga/v2chat/v2t",
        "python",
        "-m",
        "mcp_server.web_tools.server"
      ]
    }
  }
}
```

## Quick Sanity Checks

After connecting the MCP server in Cursor, call:

- `web_search` with query `latest ai model release`
- `news_search` with query/topic `technology`
- `weather_lookup` with location `Singapore`
- `browse_url` with URL `https://example.com`

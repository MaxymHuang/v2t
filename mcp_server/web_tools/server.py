from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from .providers import (
    browse_url as browse_url_provider,
    news_search as news_search_provider,
    weather_lookup as weather_lookup_provider,
    web_search as web_search_provider,
)
from .schemas import BrowseInput, NewsInput, SearchInput, WeatherInput


mcp = FastMCP("web-tools")


def _validation_error_payload(exc: ValidationError) -> dict:
    return {"error": "validation_error", "details": exc.errors()}


def _upstream_error_payload(exc: Exception) -> dict:
    return {"error": "upstream_error", "message": str(exc)}


@mcp.tool(name="web_search")
async def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web via DuckDuckGo and return top text results."""
    try:
        parsed = SearchInput(query=query, max_results=max_results)
        return await web_search_provider(parsed.query, parsed.max_results)
    except ValidationError as exc:
        return _validation_error_payload(exc)
    except Exception as exc:  # noqa: BLE001
        return _upstream_error_payload(exc)


@mcp.tool(name="news_search")
async def news_search(query_or_topic: str, max_results: int = 5) -> dict:
    """Search recent news headlines via DuckDuckGo News."""
    try:
        parsed = NewsInput(query_or_topic=query_or_topic, max_results=max_results)
        return await news_search_provider(parsed.query_or_topic, parsed.max_results)
    except ValidationError as exc:
        return _validation_error_payload(exc)
    except Exception as exc:  # noqa: BLE001
        return _upstream_error_payload(exc)


@mcp.tool(name="weather_lookup")
async def weather_lookup(location: str) -> dict:
    """Get current weather and short forecast for a location."""
    try:
        parsed = WeatherInput(location=location)
        return await weather_lookup_provider(parsed.location)
    except ValidationError as exc:
        return _validation_error_payload(exc)
    except Exception as exc:  # noqa: BLE001
        return _upstream_error_payload(exc)


@mcp.tool(name="browse_url")
async def browse_url(url: str, max_chars: int = 6000) -> dict:
    """Fetch and return cleaned text content from a URL."""
    try:
        parsed = BrowseInput(url=url, max_chars=max_chars)
        return await browse_url_provider(str(parsed.url), parsed.max_chars)
    except ValidationError as exc:
        return _validation_error_payload(exc)
    except Exception as exc:  # noqa: BLE001
        return _upstream_error_payload(exc)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

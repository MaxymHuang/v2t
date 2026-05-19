from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS


DEFAULT_TIMEOUT_SEC = float(os.getenv("WEB_TOOLS_TIMEOUT_SEC", "10"))
DEFAULT_UA = os.getenv(
    "WEB_TOOLS_USER_AGENT",
    "v2chat-mcp-web-tools/1.0 (+https://github.com/MaxymHuang/v2chat)",
)


def _run_ddg_text(query: str, max_results: int) -> list[dict[str, Any]]:
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


def _run_ddg_news(query: str, max_results: int) -> list[dict[str, Any]]:
    with DDGS() as ddgs:
        return list(ddgs.news(query, max_results=max_results))


async def web_search(query: str, max_results: int) -> dict[str, Any]:
    rows = await asyncio.to_thread(_run_ddg_text, query, max_results)
    items = [
        {
            "title": row.get("title"),
            "url": row.get("href"),
            "snippet": row.get("body"),
        }
        for row in rows
    ]
    return {"query": query, "count": len(items), "results": items}


async def news_search(query: str, max_results: int) -> dict[str, Any]:
    rows = await asyncio.to_thread(_run_ddg_news, query, max_results)
    items = [
        {
            "title": row.get("title"),
            "url": row.get("url"),
            "source": row.get("source"),
            "published": row.get("date"),
            "snippet": row.get("body"),
        }
        for row in rows
    ]
    return {"query": query, "count": len(items), "results": items}


async def weather_lookup(location: str) -> dict[str, Any]:
    encoded = location.strip().replace(" ", "+")
    url = f"https://wttr.in/{encoded}?format=j1"
    headers = {"User-Agent": DEFAULT_UA}
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SEC, headers=headers) as client:
        response = await client.get(url)
        response.raise_for_status()
        payload = response.json()

    current = (payload.get("current_condition") or [{}])[0]
    forecast_days = payload.get("weather") or []
    forecast = []
    for day in forecast_days[:3]:
        hourly = (day.get("hourly") or [{}])[0]
        forecast.append(
            {
                "date": day.get("date"),
                "min_c": day.get("mintempC"),
                "max_c": day.get("maxtempC"),
                "description": ((hourly.get("weatherDesc") or [{}])[0]).get("value"),
            }
        )

    return {
        "location": location,
        "current": {
            "temp_c": current.get("temp_C"),
            "feels_like_c": current.get("FeelsLikeC"),
            "humidity": current.get("humidity"),
            "wind_kmph": current.get("windspeedKmph"),
            "description": ((current.get("weatherDesc") or [{}])[0]).get("value"),
        },
        "forecast": forecast,
    }


async def browse_url(url: str, max_chars: int) -> dict[str, Any]:
    headers = {"User-Agent": DEFAULT_UA}
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SEC, headers=headers, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        html = response.text

    soup = BeautifulSoup(html, "html.parser")
    for noisy in soup(["script", "style", "noscript", "svg", "img", "footer", "nav", "aside"]):
        noisy.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""
    text = " ".join(soup.get_text(separator=" ").split())
    excerpt = text[:max_chars]
    truncated = len(text) > max_chars

    return {
        "url": str(response.url),
        "title": title,
        "status_code": response.status_code,
        "content_type": response.headers.get("content-type"),
        "text": excerpt,
        "truncated": truncated,
        "total_chars": len(text),
    }

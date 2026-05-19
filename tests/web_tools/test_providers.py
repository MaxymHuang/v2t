import asyncio

from mcp_server.web_tools import providers


def test_web_search_normalizes_results(monkeypatch):
    def fake_ddg_text(query: str, max_results: int):
        assert query == "cursor ide"
        assert max_results == 2
        return [
            {"title": "A", "href": "https://a.example", "body": "alpha"},
            {"title": "B", "href": "https://b.example", "body": "beta"},
        ]

    monkeypatch.setattr(providers, "_run_ddg_text", fake_ddg_text)
    result = asyncio.run(providers.web_search("cursor ide", 2))

    assert result["count"] == 2
    assert result["results"][0]["url"] == "https://a.example"


def test_news_search_normalizes_results(monkeypatch):
    def fake_ddg_news(query: str, max_results: int):
        assert query == "tech"
        assert max_results == 1
        return [
            {
                "title": "Headline",
                "url": "https://news.example/1",
                "source": "Example",
                "date": "2026-05-18",
                "body": "snippet",
            }
        ]

    monkeypatch.setattr(providers, "_run_ddg_news", fake_ddg_news)
    result = asyncio.run(providers.news_search("tech", 1))

    assert result["count"] == 1
    assert result["results"][0]["source"] == "Example"


class _FakeResponse:
    def __init__(self, json_data=None, text="", status_code=200, headers=None, url="https://example.com"):
        self._json_data = json_data or {}
        self.text = text
        self.status_code = status_code
        self.headers = headers or {"content-type": "text/html"}
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data


class _FakeAsyncClient:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, _url):
        return self._response


def test_weather_lookup_shapes_response(monkeypatch):
    fake_payload = {
        "current_condition": [
            {
                "temp_C": "30",
                "FeelsLikeC": "34",
                "humidity": "70",
                "windspeedKmph": "12",
                "weatherDesc": [{"value": "Partly cloudy"}],
            }
        ],
        "weather": [
            {
                "date": "2026-05-18",
                "mintempC": "26",
                "maxtempC": "33",
                "hourly": [{"weatherDesc": [{"value": "Sunny"}]}],
            }
        ],
    }

    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **_kwargs: _FakeAsyncClient(_FakeResponse(json_data=fake_payload)),
    )
    result = asyncio.run(providers.weather_lookup("Singapore"))

    assert result["current"]["temp_c"] == "30"
    assert result["forecast"][0]["description"] == "Sunny"


def test_browse_url_cleans_and_truncates(monkeypatch):
    html = """
    <html><head><title>Example</title></head>
    <body>
      <script>console.log("x")</script>
      <nav>menu</nav>
      <main>Hello world from article content.</main>
    </body></html>
    """
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **_kwargs: _FakeAsyncClient(_FakeResponse(text=html)),
    )
    result = asyncio.run(providers.browse_url("https://example.com", max_chars=10))

    assert result["title"] == "Example"
    assert "Example" in result["text"]
    assert result["truncated"] is True

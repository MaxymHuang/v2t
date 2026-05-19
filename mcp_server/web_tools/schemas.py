from __future__ import annotations

from pydantic import BaseModel, Field, HttpUrl


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=400)
    max_results: int = Field(default=5, ge=1, le=10)


class NewsInput(BaseModel):
    query_or_topic: str = Field(min_length=1, max_length=200)
    max_results: int = Field(default=5, ge=1, le=10)


class WeatherInput(BaseModel):
    location: str = Field(min_length=1, max_length=100)


class BrowseInput(BaseModel):
    url: HttpUrl
    max_chars: int = Field(default=6000, ge=500, le=12000)

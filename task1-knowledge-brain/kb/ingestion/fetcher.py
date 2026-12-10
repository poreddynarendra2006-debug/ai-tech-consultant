"""Polite HTTP fetching: limited parallelism, a pause between requests, retries with backoff."""

from __future__ import annotations

import asyncio
import random

import httpx

from kb.config import settings

RETRYABLE = {429, 500, 502, 503, 504}


class FetchError(Exception):
    pass


class PageGone(FetchError):
    """404/410: the page no longer exists, even if the sitemap still lists it."""


class PoliteFetcher:
    def __init__(self, concurrency: int | None = None, delay_s: float | None = None, max_attempts: int | None = None):
        self._sem = asyncio.Semaphore(concurrency or settings.crawl_concurrency)
        self._delay = settings.crawl_delay_s if delay_s is None else delay_s
        self._attempts = max_attempts or settings.crawl_max_attempts
        self._client = httpx.AsyncClient(
            headers={"User-Agent": settings.user_agent},
            timeout=httpx.Timeout(20.0),
            follow_redirects=True,
        )

    async def __aenter__(self) -> PoliteFetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def get(self, url: str) -> httpx.Response:
        last_error = ""
        for attempt in range(1, self._attempts + 1):
            async with self._sem:
                try:
                    resp = await self._client.get(url)
                except httpx.HTTPError as e:
                    last_error = f"{type(e).__name__}: {e}"
                    resp = None
                finally:
                    # Hold the slot for the delay so the site never sees more than `concurrency` req per delay.
                    await asyncio.sleep(self._delay)
            if resp is not None:
                if resp.status_code == 200:
                    return resp
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code in (404, 410):
                    raise PageGone(f"{url}: {last_error}")
                if resp.status_code not in RETRYABLE:
                    break
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    await asyncio.sleep(min(int(retry_after), 60))
                    continue
            await asyncio.sleep(min(2**attempt + random.random(), 30))
        raise FetchError(f"{url}: {last_error}")

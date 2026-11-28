"""Rate-limited, retrying HTTP client for public exchange endpoints."""
from __future__ import annotations

import threading
import time

import requests

from qal.core import get_logger

log = get_logger("http")


class RateLimiter:
    def __init__(self, per_sec: float):
        self.min_interval = 1.0 / per_sec
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            now = time.monotonic()
            dt = self._last + self.min_interval - now
            if dt > 0:
                time.sleep(dt)
            self._last = time.monotonic()


_LIMITERS: dict[str, RateLimiter] = {}
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "qal-research/0.1"})

DEFAULT_RATES = {
    "www.okx.com": 8, "api.hyperliquid.xyz": 0.7, "www.deribit.com": 10, "api.bitget.com": 8,
    "api.gateio.ws": 8, "api.kraken.com": 1, "futures.kraken.com": 4, "api.kucoin.com": 6,
    "api-futures.kucoin.com": 6, "api.mexc.com": 8, "contract.mexc.com": 8,
    "api.exchange.coinbase.com": 5, "data.binance.vision": 20, "public.bybit.com": 10,
}


class HttpError(RuntimeError):
    pass


def _limiter(url: str) -> RateLimiter:
    host = url.split("/")[2]
    if host not in _LIMITERS:
        _LIMITERS[host] = RateLimiter(DEFAULT_RATES.get(host, 4))
    return _LIMITERS[host]


def request(method: str, url: str, *, params=None, json=None, retries: int = 5, timeout: float = 30,
            raw: bool = False):
    """GET/POST with per-host rate limiting and exponential backoff on 429/5xx/network errors.
    4xx other than 429 are raised immediately (no point retrying a bad request / geo block)."""
    lim = _limiter(url)
    backoff = 1.0
    for attempt in range(retries):
        lim.wait()
        try:
            r = _SESSION.request(method, url, params=params, json=json, timeout=timeout)
        except requests.RequestException as e:
            log.warning(f"net error {url} attempt {attempt}: {e}")
            time.sleep(backoff)
            backoff *= 2
            continue
        if r.status_code == 200:
            return r.content if raw else r.json()
        if r.status_code == 404 and raw:
            return None
        if r.status_code in (429, 418) or r.status_code >= 500:
            ra = float(r.headers.get("Retry-After", backoff))
            log.warning(f"{r.status_code} {url}; backing off {ra:.1f}s")
            time.sleep(ra)
            backoff *= 2
            continue
        raise HttpError(f"{r.status_code} {url} {r.text[:200]}")
    raise HttpError(f"retries exhausted: {url}")


def get(url, **kw):
    return request("GET", url, **kw)


def post(url, **kw):
    return request("POST", url, **kw)

"""Tiny TTL cache: Redis when QB_REDIS_URL is set, in-process dict otherwise.

Used to avoid hammering the free data source (e.g. repeated dashboard
scans). Failure of the cache never breaks functionality.
"""
from __future__ import annotations

import json
import logging
import threading
import time

from quantbot.config import get_settings

log = logging.getLogger(__name__)

_local: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()
_redis_client = None
_redis_checked = False


def _redis():
    global _redis_client, _redis_checked
    if _redis_checked:
        return _redis_client
    _redis_checked = True
    url = get_settings().redis_url
    if url:
        try:
            import redis

            _redis_client = redis.Redis.from_url(url, socket_timeout=2)
            _redis_client.ping()
            log.info("Redis cache connected")
        except Exception as exc:
            log.warning("Redis unavailable (%s) — using in-process cache", exc)
            _redis_client = None
    return _redis_client


def get(key: str):
    r = _redis()
    try:
        if r is not None:
            raw = r.get("qb:" + key)
            return json.loads(raw) if raw else None
    except Exception:
        pass
    with _lock:
        item = _local.get(key)
        if item and item[0] > time.time():
            return json.loads(item[1])
        _local.pop(key, None)
    return None


def put(key: str, value, ttl_seconds: int = 60) -> None:
    raw = json.dumps(value)
    r = _redis()
    try:
        if r is not None:
            r.setex("qb:" + key, ttl_seconds, raw)
            return
    except Exception:
        pass
    with _lock:
        _local[key] = (time.time() + ttl_seconds, raw)

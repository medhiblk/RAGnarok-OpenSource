# cache_system.py (Enhanced Version)

import json
import os
import hashlib
import re
from typing import Optional, List
from datetime import datetime, timedelta, timezone
import threading

CACHE_DIR = ".cache"
CACHE_FILE = os.path.join(CACHE_DIR, "rag_cache.json")
CACHE_TTL_HOURS = 12
_HEX64 = re.compile(r"^[a-fA-F0-9]{64}$")

_lock = threading.Lock()

# Ensure cache directory exists
os.makedirs(CACHE_DIR, exist_ok=True)


def _get_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_expired(entry: dict) -> bool:
    try:
        timestamp = datetime.fromisoformat(entry.get("timestamp", ""))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - timestamp > timedelta(hours=CACHE_TTL_HOURS)
    except Exception:
        return True


def _normalize_query(query: str) -> str:
    return (query or "").strip().lower()


def _hash_query(query: str) -> str:
    return hashlib.sha256(_normalize_query(query).encode("utf-8")).hexdigest()


def _is_hash_key(value: str) -> bool:
    return bool(_HEX64.match((value or "").strip()))


def _candidate_lookup_keys(query_or_key: str) -> List[str]:
    raw = (query_or_key or "").strip()
    if not raw:
        return []
    if _is_hash_key(raw):
        return [raw.lower()]

    keys = [_hash_query(raw)]
    # Legacy key format support: raw sha256 without normalization.
    legacy = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if legacy not in keys:
        keys.append(legacy)
    return keys


def _resolve_store_key(query_or_key: str) -> Optional[str]:
    raw = (query_or_key or "").strip()
    if not raw:
        return None
    if _is_hash_key(raw):
        return raw.lower()
    return _hash_query(raw)


def load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_cache(cache: dict):
    with _lock:
        tmp_file = f"{CACHE_FILE}.tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
        os.replace(tmp_file, CACHE_FILE)


def get_cached_answer(query_or_key: str) -> Optional[str]:
    cache = load_cache()
    if not cache:
        return None

    expired_keys = []
    for key in _candidate_lookup_keys(query_or_key):
        entry = cache.get(key)
        if not entry:
            continue
        if _is_expired(entry):
            expired_keys.append(key)
            continue
        answer = entry.get("answer")
        if isinstance(answer, str) and answer:
            return answer
        return None

    if expired_keys:
        for key in expired_keys:
            cache.pop(key, None)
        save_cache(cache)
    return None



def cache_answer(query_or_key: str, answer: str):
    if not isinstance(answer, str) or not answer:
        return
    key = _resolve_store_key(query_or_key)
    if not key:
        return

    cache = load_cache()
    raw = (query_or_key or "").strip()
    cache[key] = {
        "query": "" if _is_hash_key(raw) else raw,
        "answer": answer,
        "timestamp": _get_now(),
    }
    save_cache(cache)

def clear_expired_entries():
    cache = load_cache()
    updated = {k: v for k, v in cache.items() if not _is_expired(v)}
    save_cache(updated)


def clear_cache():
    with _lock:
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)


# Optional: clear expired entries on import
clear_expired_entries()

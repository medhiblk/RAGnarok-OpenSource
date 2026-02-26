import hashlib
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import cache_system as cache


class CacheSystemTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        cache.CACHE_DIR = self._tmp_dir.name
        cache.CACHE_FILE = os.path.join(self._tmp_dir.name, "rag_cache.json")
        os.makedirs(cache.CACHE_DIR, exist_ok=True)
        cache.clear_cache()

    def tearDown(self) -> None:
        cache.clear_cache()
        self._tmp_dir.cleanup()

    def test_cache_miss_returns_none(self) -> None:
        self.assertIsNone(cache.get_cached_answer("tesla revenue"))

    def test_plaintext_store_supports_hashed_lookup(self) -> None:
        query = "What was Tesla revenue in Q4 2024?"
        answer = '{"response":"ok"}'
        cache.cache_answer(query, answer)

        hashed_key = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()
        self.assertEqual(cache.get_cached_answer(hashed_key), answer)

    def test_hashed_store_supports_plaintext_lookup(self) -> None:
        query = "gross margin 2023"
        answer = '{"response":"margin"}'
        hashed_key = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()
        cache.cache_answer(hashed_key, answer)

        self.assertEqual(cache.get_cached_answer(query), answer)

    def test_expired_entry_is_not_returned(self) -> None:
        key = hashlib.sha256("expired query".encode("utf-8")).hexdigest()
        stale_entry = {
            "query": "expired query",
            "answer": '{"response":"stale"}',
            "timestamp": (datetime.now(timezone.utc) - timedelta(hours=cache.CACHE_TTL_HOURS + 1)).isoformat(),
        }
        cache.save_cache({key: stale_entry})

        self.assertIsNone(cache.get_cached_answer(key))


if __name__ == "__main__":
    unittest.main()

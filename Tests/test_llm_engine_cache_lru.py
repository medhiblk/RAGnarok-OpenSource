import os
import unittest

from api import main as api_main


class LLMEngineCacheLRUTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._original_limit = os.environ.get("LLM_ENGINE_CACHE_MAX")
        api_main._llm_engine_cache.clear()

    def tearDown(self) -> None:
        api_main._llm_engine_cache.clear()
        if self._original_limit is None:
            os.environ.pop("LLM_ENGINE_CACHE_MAX", None)
        else:
            os.environ["LLM_ENGINE_CACHE_MAX"] = self._original_limit

    def test_cache_key_normalization_is_stable(self) -> None:
        key = api_main._normalize_engine_cache_key(vector_engine="Qdrant", provider="OpenAI", model=" GPT-4o ")
        self.assertEqual(key, "qdrant:openai:gpt-4o")

    def test_lru_eviction_respects_max_size(self) -> None:
        os.environ["LLM_ENGINE_CACHE_MAX"] = "2"

        key_a = api_main._normalize_engine_cache_key(vector_engine="qdrant", provider="mistral", model="mistral-small")
        key_b = api_main._normalize_engine_cache_key(vector_engine="zilliz", provider="deepseek", model="deepseek-chat")
        key_c = api_main._normalize_engine_cache_key(vector_engine="qdrant", provider="openai", model="gpt-4o-mini")

        api_main._store_cached_query_engine(key_a, object())
        api_main._store_cached_query_engine(key_b, object())
        self.assertEqual(len(api_main._llm_engine_cache), 2)

        # Touch A so B becomes least-recently-used.
        self.assertIsNotNone(api_main._get_cached_query_engine(key_a))
        api_main._store_cached_query_engine(key_c, object())

        self.assertIn(key_a, api_main._llm_engine_cache)
        self.assertIn(key_c, api_main._llm_engine_cache)
        self.assertNotIn(key_b, api_main._llm_engine_cache)


if __name__ == "__main__":
    unittest.main()

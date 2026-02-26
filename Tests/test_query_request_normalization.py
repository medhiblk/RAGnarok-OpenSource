import unittest

from api.main import QueryRequest, _normalize_query_request_fields


class QueryRequestNormalizationTestCase(unittest.TestCase):
    def test_prefers_modern_fields_when_both_present(self) -> None:
        request = QueryRequest(
            session_id="abc",
            question="test",
            provider="mistral",
            llm_provider="openai",
            model="mistral-small",
            llm_model="gpt-4o-mini",
            vector_engine="qdrant",
            analysis_engine="zilliz",
        )
        normalized = _normalize_query_request_fields(request, request_id="r1")
        self.assertEqual(normalized["provider"], "mistral")
        self.assertEqual(normalized["model"], "mistral-small")
        self.assertEqual(normalized["vector_engine"], "qdrant")

    def test_legacy_fields_are_used_when_modern_missing(self) -> None:
        request = QueryRequest(
            session_id="abc",
            question="test",
            llm_provider="deepseek",
            llm_model="deepseek-chat",
            analysis_engine="zilliz",
        )
        normalized = _normalize_query_request_fields(request, request_id="r2")
        self.assertEqual(normalized["provider"], "deepseek")
        self.assertEqual(normalized["model"], "deepseek-chat")
        self.assertEqual(normalized["vector_engine"], "zilliz")

    def test_default_analysis_engine_does_not_override_vector_engine(self) -> None:
        request = QueryRequest(
            session_id="abc",
            question="test",
        )
        normalized = _normalize_query_request_fields(request, request_id="r3")
        self.assertIsNone(normalized["vector_engine"])


if __name__ == "__main__":
    unittest.main()

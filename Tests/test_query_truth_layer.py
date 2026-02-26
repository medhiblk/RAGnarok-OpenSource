import os
import tempfile
import unittest

from Query_Engine.query_interface import QueryEngine, QueryProcessor
from Query_Engine.query_types import QueryInfo, QueryIntent, TimePeriod
from src.core.truth import MetricRow, TruthStore


class DummyVectorStore:
    def semantic_search(self, *args, **kwargs):
        return []


class DummyLLM:
    def simple_completion(self, prompt, max_tokens=300):
        return {"text": ""}


class ReflectionVectorStore:
    def semantic_search(self, *args, **kwargs):
        return [
            {
                "content": "Revenue reached USD 25.5B in 2024-Q4.",
                "metadata": {"source": "10_k_2024"},
                "score": 0.9,
            }
        ]


class QueryTruthLayerTestCase(unittest.TestCase):
    def test_structured_docs_pull_from_truth_store(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "truth.sqlite")
            writer = TruthStore(db_path)
            writer.upsert_metrics(
                [
                    MetricRow(
                        ticker="TSLA",
                        period="2023-Q4",
                        metric="revenue",
                        value=25500.0,
                        unit="USD_M",
                        currency="USD",
                        raw_text="Revenue reached $25.5B",
                        source_type="SEC",
                        source_doc="2023_Q4_10K",
                    )
                ]
            )
            writer.close()

            config = type("Cfg", (), {"structured_db_path": db_path, "max_documents": 5})
            processor = QueryProcessor(
                config=config,
                vector_store=DummyVectorStore(),
                llm_client=DummyLLM(),
                structured_store=TruthStore(db_path, read_only=True),
            )

            query_info = QueryInfo(
                original_text="What was revenue in Q4 2023?",
                intent=QueryIntent("metric_value", "Metric Value"),
                metrics=["revenue"],
                time_periods=[TimePeriod(type="quarter", value=(2023, 4), formatted="2023 Q4")],
                comparison=None,
                vehicle_models=None,
            )

            docs = processor._build_structured_docs(query_info)
            self.assertTrue(docs, "Expected structured docs from truth store")
            payload = docs[0]["metadata"]["structured_payload"]
            self.assertEqual(payload["metric"], "revenue")
            self.assertAlmostEqual(payload["value"], 25500.0)
            self.assertEqual(payload["period"], "2023-Q4")
            self.assertEqual(query_info.missing_metrics, [])

    def test_hydration_hook_records_missing_metric_period_pairs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "truth.sqlite")
            writer = TruthStore(db_path)
            writer.upsert_metrics(
                [
                    MetricRow(
                        ticker="TSLA",
                        period="2023-Q4",
                        metric="revenue",
                        value=25500.0,
                        unit="USD_M",
                        currency="USD",
                        source_type="10_k",
                        source_doc="2023_Q4_10K",
                    )
                ]
            )
            writer.close()

            config = type("Cfg", (), {"structured_db_path": db_path, "max_documents": 5})
            processor = QueryProcessor(
                config=config,
                vector_store=DummyVectorStore(),
                llm_client=DummyLLM(),
                structured_store=TruthStore(db_path, read_only=True),
            )

            query_info = QueryInfo(
                original_text="Compare revenue and gross margin for Q4 2024",
                intent=QueryIntent("comparison", "Comparison"),
                metrics=["revenue", "gross_margin"],
                time_periods=[TimePeriod(type="quarter", value=(2024, 4), formatted="2024-Q4")],
                comparison={"type": "direct_comparison"},
                vehicle_models=None,
            )

            docs = processor._build_structured_docs(query_info)
            self.assertEqual(docs, [])
            self.assertCountEqual(
                query_info.missing_metrics,
                [("gross_margin", "2024-Q4"), ("revenue", "2024-Q4")],
            )

    def test_intent_router_falls_back_to_regex_path(self):
        config = type("Cfg", (), {"structured_db_path": "", "max_documents": 5})
        processor = QueryProcessor(
            config=config,
            vector_store=DummyVectorStore(),
            llm_client=DummyLLM(),
            structured_store=None,
        )

        query_info = processor.process_query("Compare revenue vs gross margin in 2024 Q4")
        self.assertEqual(query_info.intent.intent_type, "comparison")
        self.assertFalse(query_info.router_used)
        self.assertEqual(query_info.router_fallback_reason, "llm_generate_unavailable")

    def test_reflection_triggers_once_for_high_risk_audit(self):
        class ReflectionLLM:
            def __init__(self):
                self.calls = 0
                self.timeout = 5
                self.model = "stub"

            def generate(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
                self.calls += 1
                if self.calls == 1:
                    return {"text": "Draft answer [S1].", "usage": {"total_tokens": 10}}
                return {"text": "Corrected final answer [S1].", "usage": {"total_tokens": 8}}

            def simple_completion(self, prompt, max_tokens=300):
                return {"text": ""}

        class HighRiskAudit:
            @staticmethod
            def analyze(docs, metrics_details):
                return {
                    "risk_score": 80,
                    "risk_level": "high",
                    "findings_count": 1,
                    "findings": [{"severity": "high", "metric": "revenue", "period": "2024-Q4", "message": "conflict"}],
                    "database_summary": {},
                    "database_rows_preview": [],
                }

        config = type(
            "Cfg",
            (),
            {
                "structured_db_path": "",
                "max_documents": 5,
                "enable_cache": False,
                "default_max_tokens": 256,
                "enable_llm_rerank": False,
                "reflection_timeout_seconds": 2,
            },
        )

        llm = ReflectionLLM()
        engine = QueryEngine(config, ReflectionVectorStore(), llm)
        engine.audit_engine = HighRiskAudit()

        result = engine.run("What was revenue in 2024 Q4?")
        self.assertEqual(result.get("response"), "Corrected final answer [S1].")
        self.assertTrue(result.get("backend_metrics", {}).get("reflection_triggered"))
        self.assertEqual(llm.calls, 1)


if __name__ == "__main__":
    unittest.main()

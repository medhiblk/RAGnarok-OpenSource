import unittest

from src.tesla_rag.financial_audit import FinancialAuditEngine


class FinancialAuditEngineTestCase(unittest.TestCase):
    def test_analyze_detects_conflicts_anomalies_and_db_preview(self) -> None:
        engine = FinancialAuditEngine(conflict_tolerance=0.03, anomaly_threshold=0.5)

        docs = [
            {
                "metadata": {
                    "source": "shareholder_letter_q4",
                    "structured_payload": {
                        "metric": "revenue",
                        "period": "2024-Q4",
                        "value": 29000,
                        "unit": "USD_M",
                        "currency": "USD",
                        "source": "shareholder_letter_q4",
                        "raw_text": "Revenue reached $29.0B in Q4 2024.",
                    },
                }
            }
        ]

        metrics_details = {
            "2024-Q3": {
                "revenue": {
                    "value": 16000,
                    "unit": "USD_M",
                    "currency": "USD",
                    "source": "10Q_q3",
                    "raw_text": "Revenue $16.0B",
                }
            },
            "2024-Q4": {
                "revenue": {
                    "value": 25500,
                    "unit": "USD_M",
                    "currency": "USD",
                    "source": "10Q_q4",
                    "raw_text": "Revenue $25.5B",
                },
                "operating margin": {
                    "value": 135,
                    "unit": "PERCENT",
                    "source": "10Q_q4",
                    "raw_text": "Operating margin 135%",
                },
            },
        }

        report = engine.analyze(docs, metrics_details)
        finding_types = {item.get("type") for item in report.get("findings", [])}

        self.assertIn("value_conflict", finding_types)
        self.assertIn("percent_out_of_range", finding_types)
        self.assertIn("trend_anomaly", finding_types)

        summary = report.get("database_summary", {})
        self.assertGreater(summary.get("rows_ready_for_db", 0), 0)
        self.assertGreaterEqual(summary.get("quality_score", 0), 1)

        preview = report.get("database_rows_preview", [])
        self.assertTrue(preview)
        self.assertTrue(all("metric" in row for row in preview))

    def test_analyze_returns_default_for_empty_inputs(self) -> None:
        engine = FinancialAuditEngine()
        report = engine.analyze([], {})

        self.assertEqual(report.get("risk_score"), 0)
        self.assertEqual(report.get("risk_level"), "low")
        self.assertEqual(report.get("findings_count"), 0)
        self.assertEqual(report.get("database_summary", {}).get("rows_detected"), 0)

    def test_detects_sign_flip_anomaly(self) -> None:
        engine = FinancialAuditEngine(anomaly_threshold=10.0)
        metrics_details = {
            "2023": {
                "free cash flow": {
                    "value": 5000,
                    "unit": "USD_M",
                    "source": "10K_2023",
                }
            },
            "2024": {
                "free cash flow": {
                    "value": -4200,
                    "unit": "USD_M",
                    "source": "10K_2024",
                }
            },
        }

        report = engine.analyze([], metrics_details)
        finding_types = [item.get("type") for item in report.get("findings", [])]
        self.assertIn("sign_flip_anomaly", finding_types)


if __name__ == "__main__":
    unittest.main()

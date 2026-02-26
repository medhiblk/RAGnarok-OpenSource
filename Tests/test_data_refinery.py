import os
import unittest
import tempfile

from Data_Refinery.data_refinery import DataRefinery, RefinedDataStore


class DataRefineryTestCase(unittest.TestCase):
    def test_process_chunk_extracts_metric(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "structured.sqlite3")
            store = RefinedDataStore(db_path)
            refinery = DataRefinery(store)

            chunk = {
                "chunk_id": "chunk-1",
                "chunk_text": "Revenue: $25.5 billion\nGross margin was 18.2%",
                "metadata": {
                    "source": "2023_Q4_10K",
                    "document_type": "SEC_Filings",
                    "document_subtype": "10-K",
                    "year": 2023,
                    "quarter": "Q4",
                },
            }

            refinery.process_chunk(chunk)

            records = store.fetch_metrics(["revenue"], years=[2023])
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["normalized_metric"], "revenue")
            self.assertAlmostEqual(record["value"], 25500, delta=1)
            self.assertEqual(record["unit"], "USD_M")
            self.assertEqual(record["currency"], "USD")
            self.assertEqual(record["period_quarter"], "Q4")

            refinery.close()


if __name__ == "__main__":
    unittest.main()

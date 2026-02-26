import os
import unittest

from fastapi.testclient import TestClient

import api.main as api_main


class APIIngestionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = {
            "INGEST_API_KEY": os.getenv("INGEST_API_KEY"),
            "INGEST_STORAGE_MODE": os.getenv("INGEST_STORAGE_MODE"),
            "INGEST_MAX_FILE_MB": os.getenv("INGEST_MAX_FILE_MB"),
            "INGEST_WORKER_COUNT": os.getenv("INGEST_WORKER_COUNT"),
        }

        os.environ["INGEST_API_KEY"] = "test-ingest-key"
        os.environ["INGEST_STORAGE_MODE"] = "ephemeral"
        os.environ["INGEST_MAX_FILE_MB"] = "5"
        os.environ["INGEST_WORKER_COUNT"] = "1"

        if api_main._load_ingestion_service.cache_info().currsize > 0:
            api_main._load_ingestion_service().close()
        api_main._load_ingestion_service.cache_clear()

        self.client = TestClient(api_main.app)

    def tearDown(self) -> None:
        if api_main._load_ingestion_service.cache_info().currsize > 0:
            api_main._load_ingestion_service().close()
        api_main._load_ingestion_service.cache_clear()

        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_ingestion_requires_api_key(self) -> None:
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
        response = self.client.post(
            "/v1/documents",
            files={"file": ("demo.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(response.status_code, 401)

    def test_upload_and_track_job(self) -> None:
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
        headers = {"x-ingest-key": "test-ingest-key"}

        upload = self.client.post(
            "/v1/documents",
            headers=headers,
            files={"file": ("demo.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(upload.status_code, 200)
        payload = upload.json()

        self.assertIn("document_id", payload)
        self.assertIn("job_id", payload)
        self.assertEqual(payload.get("file_name"), "demo.pdf")
        self.assertEqual(payload.get("storage_mode"), "ephemeral")

        job = self.client.get(f"/v1/jobs/{payload['job_id']}", headers=headers)
        self.assertEqual(job.status_code, 200)
        job_payload = job.json()
        self.assertEqual(job_payload.get("job_id"), payload["job_id"])
        self.assertIn(job_payload.get("status"), {"queued", "processing", "succeeded", "failed"})

        doc = self.client.get(f"/v1/documents/{payload['document_id']}", headers=headers)
        self.assertEqual(doc.status_code, 200)
        doc_payload = doc.json()
        self.assertEqual(doc_payload.get("document_id"), payload["document_id"])
        self.assertEqual(doc_payload.get("file_name"), "demo.pdf")
        self.assertIn(doc_payload.get("status"), {"queued", "processing", "indexed", "failed"})

        metrics = self.client.get("/metrics").json()
        ingestion = metrics.get("ingestion", {})
        self.assertTrue(ingestion.get("initialized"))
        self.assertGreaterEqual(ingestion.get("jobs_total", 0), 1)


if __name__ == "__main__":
    unittest.main()

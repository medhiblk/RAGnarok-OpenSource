import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict

from src.tesla_rag.ingestion.service import IngestionService


def _fake_processing(file_path: Path, _doc: Dict[str, Any], _job: Dict[str, Any]) -> Dict[str, Any]:
    if not file_path.exists():
        raise RuntimeError("Expected uploaded file to exist before processing")
    return {
        "indexed_text_chunks": 2,
        "indexed_image_chunks": 0,
        "image_count": 0,
    }


class IngestionServiceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        cfg = type("Cfg", (), {"output_dir": self.tmp.name, "chunk_size": 500, "chunk_overlap": 50})
        self.cfg = cfg
        self.service = IngestionService(
            config=self.cfg,
            vector_engine="faiss",
            max_file_mb=2,
            storage_mode="ephemeral",
            worker_count=1,
            processing_fn=_fake_processing,
        )

    def tearDown(self) -> None:
        self.service.close()
        self.tmp.cleanup()

    def _wait_job(self, job_id: str, timeout_seconds: float = 4.0) -> Dict[str, Any]:
        started = time.time()
        while time.time() - started < timeout_seconds:
            job = self.service.get_job(job_id)
            if job and job.get("status") in {"succeeded", "failed"}:
                return job
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not finish before timeout")

    def test_submit_and_process_pdf_job(self) -> None:
        payload = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
        submission = self.service.submit_bytes(
            filename="tesla_q4_2024.pdf",
            content_type="application/pdf",
            payload=payload,
            metadata={"tenant_id": "demo"},
        )

        self.assertEqual(submission["status"], "queued")
        job = self._wait_job(submission["job_id"])
        self.assertEqual(job.get("status"), "succeeded")
        self.assertEqual(job.get("result", {}).get("indexed_text_chunks"), 2)

        doc = self.service.get_document(submission["document_id"])
        self.assertIsNotNone(doc)
        self.assertEqual(doc.get("status"), "indexed")
        self.assertEqual(doc.get("storage_mode"), "ephemeral")
        self.assertIsNone(doc.get("stored_path"))

    def test_reject_invalid_pdf_signature(self) -> None:
        with self.assertRaises(ValueError):
            self.service.submit_bytes(
                filename="bad.pdf",
                content_type="application/pdf",
                payload=b"not-a-pdf",
            )

    def test_reject_oversized_upload(self) -> None:
        tiny_service = IngestionService(
            config=self.cfg,
            vector_engine="faiss",
            max_file_mb=1,
            storage_mode="secure",
            worker_count=1,
            processing_fn=_fake_processing,
        )
        try:
            payload = b"%PDF-1.4\n" + (b"A" * (1024 * 1024 + 128))
            with self.assertRaises(ValueError):
                tiny_service.submit_bytes(
                    filename="too_big.pdf",
                    content_type="application/pdf",
                    payload=payload,
                )
        finally:
            tiny_service.close()


if __name__ == "__main__":
    unittest.main()

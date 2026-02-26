import os
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from Config_And_Entry.config import TeslaFinanceConfig
from Document_Processing.document_processor import ShareholderLetterProcessorPost2019
from clients.gpt4_client import GPT4TurboClient

PDF_FOLDER_ENV = os.getenv("TESLA_TEST_SHAREHOLDER_PDF_DIR", "").strip()
if PDF_FOLDER_ENV:
    PDF_FOLDER = Path(PDF_FOLDER_ENV)
else:
    PDF_FOLDER = BASE_DIR / "Tesla_Financial_Reports" / "Shareholder_Letters" / "2024"

RUN_INTEGRATION = os.getenv("RUN_GPT_INTEGRATION_TESTS", "false").strip().lower() == "true"
if not RUN_INTEGRATION:
    pytest.skip(
        "Set RUN_GPT_INTEGRATION_TESTS=true to run GPT integration tests.",
        allow_module_level=True,
    )

config = TeslaFinanceConfig()
api_key = os.getenv("OPENAI_API_KEY") or getattr(config, "openai_api_key", None)
if not api_key:
    pytest.skip("Missing OPENAI_API_KEY for GPT integration tests.", allow_module_level=True)

if not PDF_FOLDER.exists():
    pytest.skip(f"Missing PDF folder: {PDF_FOLDER}", allow_module_level=True)


@pytest.mark.integration
def test_shareholder_post2019_slide_chunking() -> None:
    llm_client = GPT4TurboClient(
        api_key=api_key,
        model_text="gpt-4o",
        model_vision="gpt-4o",
    )
    processor = ShareholderLetterProcessorPost2019(config=config, llm_client=llm_client)

    pdf_files = [path for path in PDF_FOLDER.iterdir() if path.suffix.lower() == ".pdf"]
    assert pdf_files, f"No PDFs found in {PDF_FOLDER}"

    for pdf_path in pdf_files:
        chunks = processor.extract_chunks_from_pdf(str(pdf_path))
        assert isinstance(chunks, list), f"Chunks must be a list for {pdf_path.name}"
        if chunks:
            first_chunk = chunks[0]
            assert isinstance(first_chunk, dict), f"First chunk must be dict for {pdf_path.name}"
            assert "chunk_text" in first_chunk, f"Missing chunk_text for {pdf_path.name}"
            assert "metadata" in first_chunk, f"Missing metadata for {pdf_path.name}"

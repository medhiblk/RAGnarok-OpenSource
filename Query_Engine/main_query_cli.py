# Query_Engine/main_query_cli.py
"""
Optimized TeslaFinanceRAG Query CLI
- Improved error handling
- Better performance
- Enhanced logging
- Configurable chunking
- Progress tracking
"""

import os
import sys
import importlib.util
import logging
from typing import List
from datetime import datetime
from PyPDF2 import PdfReader
from concurrent.futures import ThreadPoolExecutor, as_completed
from Vector_Storage.vector_store_loader import VectorStoreLoader  # Changement ici : Charger VectorStoreLoader

from Config_And_Entry.config import get_default_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("tesla_rag_query.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def dynamic_import(module_name: str, relative_path: str) -> object:
    """Safely import a module from a relative path with error handling."""
    try:
        full_path = os.path.abspath(os.path.join(os.path.dirname(__file__), relative_path))
        spec = importlib.util.spec_from_file_location(module_name, full_path)
        if spec is None:
            raise ImportError(f"Could not find module at {full_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        if spec.loader is None:
            raise ImportError(f"No loader found for module '{module_name}' at '{relative_path}'")
        spec.loader.exec_module(module)
        return module
    except Exception as e:
        logger.error(f"Failed to import {module_name} from {relative_path}: {str(e)}")
        raise

    # CLASS DocumentProcessor
class DocumentProcessor:
    """Enhanced PDF document processor with configurable chunking"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        """
        Args:
            chunk_size: Size of each text chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _clean_text(text: str) -> str:
        """Clean extracted PDF text"""
        # Remove excessive whitespace and normalize newlines
        text = " ".join(text.split())
        return text.strip()

    def extract_chunks_from_pdf(self, file_path: str) -> List[str]:
        """
        Extract and chunk text from PDF with error handling

        Args:
            file_path: Path to PDF file

        Returns:
            List of text chunks

        Raises:
            ValueError: If file cannot be read
        """
        try:
            with open(file_path, "rb") as f:
                reader = PdfReader(f)
                full_text = []

                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        full_text.append(self._clean_text(page_text))

                if not full_text:
                    logger.warning(f"No text extracted from {file_path}")
                    return []

                combined_text = "\n".join(full_text)
                return self._chunk_text(combined_text)

        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            raise ValueError(f"Could not process PDF: {file_path}") from e

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunks.append(text[start:end])
            start = end - self.chunk_overlap

        return chunks


def process_single_file(file_path: str, processor: DocumentProcessor, vector_store: object) -> bool:
    """
    Process and index a single PDF file

    Args:
        file_path: Path to PDF file
        processor: DocumentProcessor instance
        vector_store: Vector store instance

    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Processing: {os.path.basename(file_path)}")
        start_time = datetime.now()

        chunks = processor.extract_chunks_from_pdf(file_path)
        if not chunks:
            logger.warning(f"No content extracted from {file_path}")
            return False

        metadatas = [
            {
                "source": file_path,
                "timestamp": datetime.now().isoformat(),
                "page_num": i // 3,  # Approximate page grouping
            }
            for i in range(len(chunks))
        ]

        ids = [f"{os.path.basename(file_path)}_{hash(chunk)}" for chunk in chunks]

        success = vector_store.add_chunks(chunks=chunks, metadatas=metadatas, ids=ids)

        duration = (datetime.now() - start_time).total_seconds()
        if success:
            logger.info(f"Processed {len(chunks)} chunks from {file_path} in {duration:.2f}s")
        else:
            logger.error(f"Failed to index {file_path}")

        return success

    except Exception as e:
        logger.error(f"Error processing {file_path}: {str(e)}")
        return False

def find_pdf_files(input_dir: str) -> List[str]:
    """
    Recursively find all PDF files in directory

    Args:
        input_dir: Directory to search

    Returns:
        List of absolute file paths
    """
    pdf_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_files.append(os.path.abspath(os.path.join(root, file)))
    return pdf_files


def main():
    """Main execution function with parallel processing"""
    try:
        # Initialize components
        logger.info("🚀 Starting TeslaFinanceRAG Batch Indexing")

        # Dynamic imports with error handling
        try:
            config = dynamic_import("config", "../Config_And_Entry/config.py").get_default_config()
            VectorStoreLoader = dynamic_import("vector_store_loader", "../Vector_Storage/vector_store_loader.py").VectorStoreLoader
        except ImportError as e:
            logger.critical(f"Failed to load required modules: {str(e)}")
            sys.exit(1)

        # Initialize components
        processor = DocumentProcessor(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
        vector_store = VectorStoreLoader(engine="qdrant", config=config).load()  # Dynamic loading of vector store

        # Find and validate PDF files
        pdf_files = find_pdf_files(config.input_dir)
        if not pdf_files:
            logger.warning(f"No PDF files found in {config.input_dir}")
            sys.exit(0)

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        # Process files in parallel
        success_count = 0
        start_time = datetime.now()

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = {executor.submit(process_single_file, file, processor, vector_store): file for file in pdf_files}

            for future in as_completed(futures):
                file_path = futures[future]
                try:
                    if future.result():
                        success_count += 1
                except Exception as e:
                    logger.error(f"Processing failed for {file_path}: {str(e)}")

        # Print summary
        total_time = (datetime.now() - start_time).total_seconds()
        logger.info(
            f"\n📊 Processing complete\n"
            f"✅ Successful: {success_count}\n"
            f"❌ Failed: {len(pdf_files) - success_count}\n"
            f"⏱ Total time: {total_time:.2f} seconds\n"
            f"📈 Files/sec: {len(pdf_files)/total_time:.2f}"
        )

    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"Unexpected error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

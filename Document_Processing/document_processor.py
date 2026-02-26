# Document_Processing/document_processor.py : PDF extraction and chunking logic

# ========== 📦 Standard Library ==========
import os
import re
import io
from pathlib import Path
from typing import List, Dict, Any, Optional

# ========== 🧩 Third-Party Libraries ==========
import logging
import pandas as pd
from PIL import Image
try:
    import fitz  # PyMuPDF
except Exception:  # pragma: no cover
    fitz = None
try:
    import pdfplumber
except Exception:  # pragma: no cover
    pdfplumber = None

# Keep logs readable during large batch indexing.
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logging.getLogger("pdfminer.pdfpage").setLevel(logging.ERROR)

# ========== 🧠 Internal Modules ==========
from Config_And_Entry.llm_interface import LLMInterface
from Config_And_Entry.config import TeslaFinanceConfig
from Document_Processing.vision_ocr_cleaner import extract_clean_ocr_text_from_pdf, extract_clean_text_from_slide
from Document_Processing.vision_extractor import VisionExtractor

try:  # Optional dependency (pypdfium2) for PDF → image rendering
    from Document_Processing.pdf_renderer import render_pdf_to_disk, render_pdf_to_pil_images
except ImportError:  # pragma: no cover - handled gracefully during runtime
    render_pdf_to_disk = None
    render_pdf_to_pil_images = None


#----------- Prompt Selection depending on slide -----

class DocumentProcessor:
    """
    Main processing class for extracting text, tables, images and metadata from PDF financial reports.
    Supports OCR fallback, chunking, and classification using LLMs.
    """

    def __init__(self, config, llm_client: Optional[LLMInterface] = None):
        self.config = config
        self.llm_client: Optional[LLMInterface] = llm_client
        self.logger = logging.getLogger("tesla_rag.document_processor")
        # DocumentProcessor stays stateless; downstream pipelines manage persistence.
        self.vision_extractor: Optional[VisionExtractor] = (
            VisionExtractor(llm_client) if llm_client else None
        )


    # =======================
    # 📁 PDF Directory Scanner
    # =======================

    def process_directory(self, directory_path: str) -> Dict[str, Any]:
        """
        Full Pipeline:
            Find all PDF files in a directory and its subdirectories.
        Returns:
            Dictionary with "pdf_files": [list of file paths], and "stats": {found, invalid}
        """
        results = {"found": 0, "invalid": 0}
        if not os.path.exists(directory_path):
            self.logger.error(f"Directory not found: {directory_path}")
            return results

        pdf_files = []
        for root, _, files in os.walk(directory_path):
            for file in files:
                if file.lower().endswith(".pdf"):
                    pdf_files.append(os.path.join(root, file))
        results["found"] = len(pdf_files)
        self.logger.info(f"Found {len(pdf_files)} PDF files in {directory_path}")
        return {"pdf_files": pdf_files, "stats": results}

    # =======================
    # 📄 Text Extraction
    # =======================

    def extract_text_with_ocr(self, file_path: str) -> str:
        # Hybrid extraction: prefer native text, fallback to OCR when quality is poor.
        native_text = self.extract_native_text(file_path)
        if self._is_text_quality_sufficient(native_text):
            self.logger.info("✅ Native PDF text extraction used for %s", Path(file_path).name)
            return native_text

        self.logger.info("⚠️ Native text insufficient, using OCR for %s", Path(file_path).name)
        try:
            return extract_clean_ocr_text_from_pdf(
                file_path,
                min_confidence=getattr(self.config, "ocr_min_confidence", 60),
                min_words=getattr(self.config, "ocr_min_words", 4),
                dpi=getattr(self.config, "ocr_dpi", 220),
            )
        except Exception as e:
            self.logger.error(f"OCR failed on {file_path}: {e}")
            return ""    

    def extract_native_text(self, file_path: str) -> str:
        """Extract embedded text when PDF already contains selectable text."""
        pages_text: List[str] = []

        # Fast path: PyMuPDF is substantially faster and more stable on large SEC filings.
        if fitz is not None:
            try:
                with fitz.open(file_path) as pdf_doc:  # type: ignore[arg-type]
                    for page in pdf_doc:
                        text = page.get_text("text") or ""
                        if text.strip():
                            pages_text.append(text.strip())
                if pages_text:
                    return "\n\n".join(pages_text).strip()
            except Exception as err:
                self.logger.warning("PyMuPDF text extraction failed for %s: %s", file_path, err)

        if pdfplumber is None:
            return ""

        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    if text.strip():
                        pages_text.append(text.strip())
        except Exception as err:
            self.logger.warning("Native extraction failed for %s: %s", file_path, err)
            return ""

        return "\n\n".join(pages_text).strip()

    @staticmethod
    def _is_text_quality_sufficient(text: str) -> bool:
        if not text:
            return False
        compact = re.sub(r"\s+", "", text)
        if len(compact) < 300:
            return False
        alpha_chars = sum(1 for ch in compact if ch.isalpha())
        ratio = alpha_chars / max(len(compact), 1)
        return ratio >= 0.35

    def clean_text_spacing(self, text: str) -> str:
        return re.sub(r'(?<=\w)\s+(?=\w)', '', text)
    
    # =======================
    # 🧩 Chunking
    # =======================
    
    def chunk_text(self, text: str, model_name: str = "default") -> List[str]:
        """
        Split text into overlapping chunks based on the specified model's optimal settings.
        """
        settings = self.config.model_chunk_settings.get(model_name.lower(), self.config.model_chunk_settings["default"])
        max_tokens = settings["max_tokens"]
        overlap = settings["overlap"]

        if not text:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks, current_chunk, current_length = [], [], 0

        for para in paragraphs:
            para_len = len(para.split())
            if current_length + para_len <= max_tokens:
                current_chunk.append(para)
                current_length += para_len
            else:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                if overlap > 0 and current_chunk:
                    # Copy the trailing words from the previous chunk to preserve context.
                    overlap_words = " ".join(current_chunk).split()[-overlap:]
                    current_chunk = [" ".join(overlap_words), para]
                    current_length = len(overlap_words) + para_len
                else:
                    current_chunk = [para]
                    current_length = para_len

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    # =======================
    # 🗂️ Metadata
    # =======================

    def extract_document_metadata(self, file_path: str) -> Dict[str, str]:
        filename = Path(file_path).stem
        parent_folder = Path(file_path).parent.name
        grandparent_folder = Path(file_path).parent.parent.name

        return {
            "source": filename,
            "document_type": grandparent_folder,      # SEC_Filings ou Shareholder_Letters
            "document_subtype": parent_folder,        # Ex : 10-K ou année (2023, etc.)
        }

    @staticmethod
    def infer_period_from_chunk(text: str) -> dict:
        # Try to tag each chunk with a period so TruthStore queries can filter by year/quarter later.
        period_meta = {}

        # Ex: "Q3 2023" ou "Q3-2023"
        quarter_match = re.search(r"\bQ([1-4])[\s\-]?(20\d{2})\b", text, re.IGNORECASE)
        if quarter_match:
            period_meta["quarter"] = f"Q{quarter_match.group(1)}"
            period_meta["year"] = int(quarter_match.group(2))
            return period_meta

        # Ex: "2023"
        year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match:
            period_meta["year"] = int(year_match.group(1))

        return period_meta
    
    # =======================
    # 📊 Table Extraction & Classification
    # =======================

    def extract_tables_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extract tables from PDF pages using OCR + GPT-4 Vision.
        Assumes tables are embedded as images and not easily extractable via libraries like pdfplumber.
        
        Returns:
            A list of table dicts, one per detected image analyzed by vision.
        """
        table_results: List[Dict[str, Any]] = []

        # 1) Preferred path: native table extraction with pdfplumber.
        if pdfplumber is not None:
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page_idx, page in enumerate(pdf.pages):
                        tables = page.extract_tables() or []
                        for table_idx, table in enumerate(tables):
                            if not table or len(table) < 2:
                                continue
                            processed = self._process_table(table, page_idx, table_idx)
                            if processed:
                                table_results.append(processed)
            except Exception as err:
                self.logger.warning("⚠️ pdfplumber table extraction failed: %s", err)

        if table_results:
            return table_results

        # 2) Fallback path: vision on extracted images.
        if not self.llm_client:
            self.logger.warning("⚠️ No LLM client available for vision-based table extraction.")
            return []

        image_paths = self.extract_images_from_pdf(file_path)

        for i, image_path in enumerate(image_paths):
            try:
                # Vision client summarises each page image into text chunks the downstream pipeline can reuse.
                vision_response = self.llm_client.analyze_slide_with_vision(image_path)
                table_text = vision_response.get("table_text") or vision_response.get("text", "")

                if not table_text.strip():
                    continue

                # Optionally reprocess into structured format
                table_type = self.identify_table_type_smart(table_text)

                table_results.append({
                    "page": i + 1,
                    "table_num": 1,
                    "headers": [],
                    "data": [],
                    "dataframe": None,
                    "table_text": table_text,
                    "table_type": table_type
                })

            except Exception as e:
                self.logger.warning(f"⚠️ Error extracting table from image {image_path}: {e}")

        return table_results

    def _process_table(self, table: List[List[str]], page_num: int, table_num: int) -> Optional[Dict[str, Any]]:
        """
        Process and clean an extracted table.

        Args:
            table: Raw table data
            page_num: Page number (0-based)
            table_num: Table number on the page

        Returns:
            Dictionary with processed table data
        """
        try:
            # Extract headers and data
            headers = table[0]
            data = table[1:]

            # Clean up headers and data
            clean_headers = [str(h).strip() if h else f"Col{i}" for i, h in enumerate(headers)]
            clean_data = [[str(cell).strip() if cell else "" for cell in row] for row in data]

            # Create DataFrame for easier handling
            table_df = pd.DataFrame(clean_data, columns=clean_headers)

            # Generate plain text for classification
            table_text = table_df.to_string(index=False)

            # Identify table type using smart logic (LLM + fallback)
            table_type = self.identify_table_type_smart(table_text)

            return {
                "page": page_num + 1,
                "table_num": table_num + 1,
                "headers": clean_headers,
                "data": clean_data,
                "dataframe": table_df,
                "table_text": table_text,
                "table_type": table_type,
            }
        except Exception as e:
            self.logger.error(f"Error processing table: {e}")
            return None

    def _identify_table_type_fallback(self, table_text: str) -> str:  # Ancien nom: identify_table_type
        """
        Guess the type of a financial table based on keywords in the table text.
        Returns one of: 'Income Statement', 'Balance Sheet', 'Cash Flow Statement',
        'Deliveries', or 'Unknown'.
        """
        text = table_text.lower()

        income_keywords = [
            "revenue",
            "gross profit",
            "net income",
            "operating income",
            "cost of goods",
        ]
        balance_keywords = [
            "assets",
            "liabilities",
            "equity",
            "accounts receivable",
            "inventory",
        ]
        cashflow_keywords = [
            "cash flow",
            "net cash",
            "operating activities",
            "investing activities",
            "financing activities",
        ]
        deliveries_keywords = [
            "deliveries",
            "vehicles",
            "model s",
            "model 3",
            "units delivered",
        ]

        if any(word in text for word in income_keywords):
            return "Income Statement"
        elif any(word in text for word in balance_keywords):
            return "Balance Sheet"
        elif any(word in text for word in cashflow_keywords):
            return "Cash Flow Statement"
        elif any(word in text for word in deliveries_keywords):
            return "Deliveries / KPIs"
        else:
            return "Unknown"

    def identify_table_type_smart(self, table_text: str) -> str:
        try:
            if self.llm_client:
                return self._identify_table_type_with_llm(table_text)
            else:
                raise ValueError("No LLM client")
        except Exception as e:
            self.logger.warning(f"LLM failed. Falling back. Reason: {e}")
            return self._identify_table_type_fallback(table_text)

    # Identify Table
    def _identify_table_type_with_llm(self, table_text: str) -> str:
        prompt = (
            "You are a financial analyst. Classify the type of this table into one of:\n"
            "- income_statement\n- balance_sheet\n- cash_flow\n- other\n\n"
            "Table:\n" + table_text
        )

        if not self.llm_client:
            return "unknown"

        try:
            response = self.llm_client.simple_completion(prompt)
            return response.get("text", response.get("response", "unknown")).strip().lower()
        except Exception as e:
            self.logger.warning(f"⚠️ LLM classification failed: {e}")
            return "unknown"

    # =======================
    # 🖼️ Image Extraction
    # =======================
        
    # INTERPRETEUR DIMAGE ET GRAPHIQUE
    def extract_images_from_pdf(self, file_path: str, output_dir: Optional[str] = None) -> List[str]:
        """
        Extract and save all images from the PDF.
        Returns a list of file paths to saved images.
        """
        image_paths = []
        if fitz is not None and bool(getattr(self.config, "use_pymupdf", False)):
            try:
                pdf_doc = fitz.open(file_path)  # type: ignore
                for i in range(len(pdf_doc)):
                    page = pdf_doc[i]
                    images = page.get_images(full=True)
                    for j, img in enumerate(images):
                        xref = img[0]
                        base_image = pdf_doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        ext = base_image["ext"]
                        img_filename = f"{Path(file_path).stem}_page{i+1}_img{j+1}.{ext}"
                        img_output_path = os.path.join(output_dir or self.config.output_dir, "images")
                        os.makedirs(img_output_path, exist_ok=True)
                        full_path = os.path.join(img_output_path, img_filename)
                        with open(full_path, "wb") as img_file:
                            img_file.write(image_bytes)
                        image_paths.append(full_path)
                self.logger.info(f"🖼️ Extracted {len(image_paths)} embedded images from {file_path}")
                if image_paths:
                    return image_paths
            except Exception as e:
                self.logger.warning(f"⚠️ Embedded image extraction failed ({file_path}): {e}")

        # Fallback: render full pages when embedded extraction is unavailable.
        if render_pdf_to_disk is None:
            self.logger.error("❌ No PDF renderer available (install pypdfium2).")
            return image_paths
        try:
            img_output_path = Path(output_dir or self.config.output_dir) / "images"
            rendered = render_pdf_to_disk(file_path, img_output_path, dpi=getattr(self.config, "ocr_dpi", 220))
            image_paths.extend([str(path) for path in rendered])
            self.logger.info(f"🖼️ Rendered {len(rendered)} page images from {file_path}")
        except Exception as e:
            self.logger.error(f"❌ Failed to render page images from {file_path}: {e}")

        return image_paths

    # =======================
    # 🧠 Full Pipeline
    # =======================

    ### THE LAST VERSION GIVEN BY GPT IS NOT INCLUDING THESE ONES:
    def extract_chunks_from_pdf(
        self,
        file_path: str,
        max_tokens: Optional[int] = None,
        overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:

        """
        Full pipeline: extract raw text and tables from PDF, convert to chunks, and attach metadata.

        Args:
            file_path: Path to PDF
            max_tokens: Max tokens per chunk
            overlap: Overlap in tokens

        Returns:
            List of all text and table chunks with metadata
        """

        # === Fallback: pdfplumber classic ===
        all_chunks = []
        model_name = getattr(self.config, 'llm_model_name', 'default')

        # === TEXT CHUNKS ===
        raw_text = self.extract_text_with_ocr(file_path)
        if raw_text:
            text_chunks = self.chunk_text(raw_text, model_name=model_name)
            metadata = self.extract_document_metadata(file_path)

            for i, chunk in enumerate(text_chunks):
                period_meta = DocumentProcessor.infer_period_from_chunk(chunk)
                chunk_id = f"{metadata['source']}_{metadata['document_subtype']}_{model_name}_text_{i+1}"

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "chunk_text": chunk,
                    "metadata": {
                        **metadata,
                        **period_meta,
                        "chunk_type": "text",
                        "chunk_index": i + 1,
                        "model_used": model_name
                    },
                })
        else:
            self.logger.warning(f"No text extracted from {file_path}")

        # === TABLE CHUNKS (optional; disabled by default for fast/stable bootstrap indexing) ===
        if bool(getattr(self.config, "enable_table_extraction", False)):
            tables = self.extract_tables_from_pdf(file_path)
            for t_index, table in enumerate(tables):
                table_chunks = self.convert_table_to_chunks(table, model_name=model_name)
                for j, chunk in enumerate(table_chunks):
                    period_meta = DocumentProcessor.infer_period_from_chunk(chunk["chunk_text"])
                    chunk["metadata"].update(period_meta)
                    chunk["chunk_id"] = f"{chunk['metadata']['source']}_{model_name}_tablechunk_{t_index+1}_{j+1}"
                    chunk["metadata"]["chunk_type"] = "table"
                    chunk["metadata"]["table_index"] = t_index + 1
                    chunk["metadata"]["chunk_index"] = j + 1
                    chunk["metadata"]["model_used"] = model_name
                    all_chunks.append(chunk)

        # === VISION SLIDE CHUNKS (optional; disabled by default for stable indexing) ===
        if bool(getattr(self.config, "enable_vision_ingestion", False)):
            vision_chunks = self.extract_vision_chunks_from_pdf(file_path)
            all_chunks.extend(vision_chunks)

        return all_chunks

    def extract_vision_chunks_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        if not self.vision_extractor:
            return []
        if render_pdf_to_disk is None:
            self.logger.error(
                "pypdfium2 is required for slide rendering. Install via 'pip install pypdfium2'."
            )
            return []

        base_metadata = self.extract_document_metadata(file_path)
        chunks: List[Dict[str, Any]] = []
        image_output_dir = Path(self.config.output_dir) / "images"

        try:
            image_paths = render_pdf_to_disk(file_path, image_output_dir)
        except Exception as err:
            self.logger.error(f"❌ Failed to render PDF slides for vision: {err}")
            return []

        for index, image_path in enumerate(image_paths, start=1):
            metadata = {
                **base_metadata,
                "image_index": index,
                "image_path": str(image_path),
            }

            vision_chunk = self.vision_extractor.process_image(str(image_path), metadata)
            if vision_chunk:
                chunks.append(
                    {
                        "chunk_id": vision_chunk.chunk_id,
                        "chunk_text": vision_chunk.chunk_text,
                        "metadata": vision_chunk.metadata,
                    }
                )
                continue

            self.logger.warning(
                f"⚠️ Vision failed on slide {index} of {Path(file_path).name}, falling back to OCR + LLM."
            )

            try:
                with Image.open(image_path) as pil_image:
                    fallback_text = extract_clean_text_from_slide(
                        pil_image,
                        min_confidence=getattr(self.config, "ocr_min_confidence", 60),
                        min_words=getattr(self.config, "ocr_min_words", 4),
                    )
            except Exception as err:
                self.logger.error(f"❌ Unable to open image {image_path}: {err}")
                fallback_text = ""

            if not fallback_text or len(fallback_text.strip()) < 20:
                self.logger.warning(
                    f"⚠️ OCR fallback empty on slide {index} ({Path(file_path).name})."
                )
                continue

            text_chunk = self.vision_extractor.process_text(fallback_text, metadata)
            if text_chunk:
                chunks.append(
                    {
                        "chunk_id": text_chunk.chunk_id,
                        "chunk_text": text_chunk.chunk_text,
                        "metadata": text_chunk.metadata,
                    }
                )
                continue

            # Last resort: store raw OCR text so it can at least be indexed / inspected.
            chunk_id = f"{metadata['source']}_slide_{index}_ocr_raw"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "chunk_text": fallback_text.strip(),
                    "metadata": {
                        **metadata,
                        "chunk_type": "slide_ocr_fallback",
                        "processing_method": "ocr",
                    },
                }
            )

        return chunks

    def convert_table_to_chunks(self, table_dict: Dict[str, Any], model_name: str = "default") -> List[Dict[str, Any]]:
        """
        Convert a table (as text) into RAG chunks with metadata.

        Args:
            table_dict: dict output from `_process_table`
            max_tokens: max words per chunk
            overlap: number of overlapping words

        Returns:
            List of enriched chunks (dict with chunk_id, chunk_text, metadata)
        """
        table_text = table_dict.get("table_text", "")
        if not table_text.strip():
            return []

        raw_chunks = self.chunk_text(table_text, model_name=model_name)

        source = self.config.source_name if hasattr(self.config, "source_name") else "unknown"
        enriched_chunks = []
        for i, chunk in enumerate(raw_chunks):
            enriched_chunks.append({
                "chunk_id": f"{table_dict.get('table_type', 'table')}_{model_name}_table_chunk_{table_dict['page']}_{table_dict['table_num']}_{i+1}",
                "chunk_text": chunk,
                "metadata": {
                    "type": "table",
                    "table_type": table_dict.get("table_type", "unknown"),
                    "source": source,
                    "page": table_dict.get("page"),
                    "table_num": table_dict.get("table_num"),
                    "chunk_index": i + 1,
                    "model_used": model_name
                }
            })
        return enriched_chunks
    


# -------------------------------
# 🔹  Base SEC Processor (inherits default behavior)
# 🧩 Hérite du processor principal avec un simple override loggé.
# -------------------------------
class SECProcessorBase(DocumentProcessor):
    def extract_chunks_from_pdf(
        self,
        file_path: str,
        max_tokens: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        self.logger.info("📄 Using SECProcessor for SEC Filing")
        return super().extract_chunks_from_pdf(file_path, max_tokens, overlap)


# -------------------------------
# 🔹 SECProcessorLLM
# 🧠 LLM-Based SEC Processor (for SEC 10-K PDFs)
# -----------------------------------------# -------------------------------
class SECProcessorLLM(DocumentProcessor):
    def __init__(self, config: TeslaFinanceConfig, llm_client: Optional[LLMInterface] = None):
        super().__init__(config, llm_client)
        self.config = config
        self.llm_client: Optional[LLMInterface] = llm_client
        self.logger = logging.getLogger("tesla_rag.sec_processor")

    # -----------------------------------------
    # 🔖 Extract metadata from the file path
    # -----------------------------------------
    def extract_document_metadata(self, file_path: str) -> Dict[str, str]:
        filename = Path(file_path).stem
        parent_folder = Path(file_path).parent.name
        grandparent_folder = Path(file_path).parent.parent.name

        return {
            "source": filename,
            "document_type": grandparent_folder,
            "document_subtype": parent_folder,
        }

    # --------------------------------------
    # ✂️ Split plain text into overlapping chunks
    # --------------------------------------
    def chunk_text(self, text: str, model_name: str = "default") -> List[str]:
        settings = self.config.model_chunk_settings.get(model_name.lower(), self.config.model_chunk_settings["default"])
        max_tokens = settings["max_tokens"]
        overlap = settings["overlap"]

        if not text:
            return []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks, current_chunk, current_length = [], [], 0

        for para in paragraphs:
            para_len = len(para.split())
            if current_length + para_len <= max_tokens:
                current_chunk.append(para)
                current_length += para_len
            else:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                if overlap > 0 and current_chunk:
                    overlap_words = " ".join(current_chunk).split()[-overlap:]
                    current_chunk = [" ".join(overlap_words), para]
                    current_length = len(overlap_words) + para_len
                else:
                    current_chunk = [para]
                    current_length = para_len

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    # --------------------------------------
    # 📅 Infer year or quarter from chunk content
    # --------------------------------------
    @staticmethod
    def infer_period_from_chunk(text: str) -> dict:
        period_meta = {}

        # Match quarters like "Q3 2023"
        quarter_match = re.search(r"\bQ([1-4])[\s\-]?(20\d{2})\b", text, re.IGNORECASE)
        if quarter_match:
            period_meta["quarter"] = f"Q{quarter_match.group(1)}"
            period_meta["year"] = int(quarter_match.group(2))
            return period_meta

        # Match years like "2023"
        year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match:
            period_meta["year"] = int(year_match.group(1))

        return period_meta

    # -----------------------------------------
    # 🔁 Full SEC 10-K text extraction pipeline (OCR → Chunking → Metadata)
    # -----------------------------------------

    def extract_chunks_from_pdf(
        self,
        file_path: str,
        max_tokens: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        self.logger.info("📄 Using SECProcessor for SEC 10-K PDF file")

        all_chunks = []
        model_name = getattr(self.config, 'llm_model_name', 'default')
        metadata = self.extract_document_metadata(file_path)

        # Extract text via OCR (cleaned)
        try:
            raw_text = extract_clean_ocr_text_from_pdf(
                file_path,
                min_confidence=getattr(self.config, "ocr_min_confidence", 60),
                min_words=getattr(self.config, "ocr_min_words", 4),
                dpi=getattr(self.config, "ocr_dpi", 220),
            )
        except Exception as e:
            self.logger.error(f"OCR failed for {file_path}: {e}")
            return []

        chunks = self.chunk_text(raw_text, model_name=model_name)

        for i, chunk in enumerate(chunks):
            period_meta = self.infer_period_from_chunk(chunk)
            chunk_id = f"{metadata['source']}_{metadata['document_subtype']}_{model_name}_sec_text_{i+1}"

            all_chunks.append({
                "chunk_id": chunk_id,
                "chunk_text": chunk,
                "metadata": {
                    **metadata,
                    **period_meta,
                    "chunk_type": "text",
                    "chunk_index": i + 1,
                    "model_used": model_name,
                },
            })

        return all_chunks


# ----------------------------------------
# 📊 ShareholderLetterProcessorPost2019
# Processes Tesla Shareholder Letters (after Q3 2019) structured as PDF slides
# Uses GPT-4 Vision to analyze and extract meaningful financial content
# ----------------------------------------

class ShareholderLetterProcessorPost2019(DocumentProcessor):
    def extract_chunks_from_pdf(
        self,
        file_path: str,
        max_tokens: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract and summarize slide content from a post-2019 Tesla Shareholder Letter PDF.

        Each page is treated as a slide (typically a PowerPoint export).
        Each slide is converted to an image and analyzed with GPT-4 Vision to extract:
            - insights (narrative)
            - metrics (financial figures)
            Falls back to OCR if GPT-4 Vision fails.

        Returns:
            A list of chunk dictionaries with:
                - chunk_id
                - chunk_text (summary or OCR text)
                - metadata (slide index, model used, etc.)
        """

        self.logger.info("📄 Using ShareholderLetterProcessorPost2019 with GPT-4 Vision")

        chunks = []
        model_name = getattr(self.config, 'llm_model_name', 'default')
        metadata = self.extract_document_metadata(file_path)

        if not self.vision_extractor:
            self.logger.warning("⚠️ No vision extractor available; defaulting to OCR only.")

        try:
            if render_pdf_to_pil_images is None:
                raise RuntimeError("pypdfium2 renderer unavailable")
            pages = render_pdf_to_pil_images(file_path, dpi=getattr(self.config, "ocr_dpi", 220))
            for i, img in enumerate(pages):
                try:
                    # ➤ Save slide image to file
                    slide_filename = f"{Path(file_path).stem}_slide_{i+1}.png"
                    slide_path = os.path.join(self.config.output_dir, "images", slide_filename)
                    os.makedirs(os.path.dirname(slide_path), exist_ok=True)
                    img.save(slide_path)

                    if self.vision_extractor:
                        vision_chunk = self.vision_extractor.process_image(
                            slide_path,
                            {
                                **metadata,
                                "slide_page": i + 1,
                                "image_index": i + 1,
                                "slide_image_path": slide_path,
                                "model_used": model_name,
                            },
                        )
                        if vision_chunk:
                            chunks.append(
                                {
                                    "chunk_id": vision_chunk.chunk_id,
                                    "chunk_text": vision_chunk.chunk_text,
                                    "metadata": vision_chunk.metadata,
                                }
                            )
                            continue

                    # Vision unavailable or failed: fallback to OCR on the slide image.
                    self.logger.warning(f"⚠️ Vision unavailable for slide {i+1}, using OCR fallback")
                    fallback_text = extract_clean_text_from_slide(
                        img,
                        min_confidence=getattr(self.config, "ocr_min_confidence", 60),
                        min_words=getattr(self.config, "ocr_min_words", 4),
                    )

                    if fallback_text and len(fallback_text.strip()) > 50:
                        chunks.append(
                            {
                                "chunk_id": f"{metadata['source']}_slide_{i+1}_ocr_fallback",
                                "chunk_text": fallback_text.strip(),
                                "metadata": {
                                    **metadata,
                                    "chunk_type": "slide_ocr_fallback",
                                    "processing_method": "ocr",
                                    "slide_page": i + 1,
                                    "model_used": "tesseract",
                                    "slide_image_path": slide_path,
                                },
                            }
                        )
                    else:
                        self.logger.warning(f"⚠️ OCR fallback empty on slide {i+1}")

                except Exception as slide_error:
                    self.logger.error(f"❌ Slide {i+1} failed in {file_path}: {slide_error}")
                    continue

        except Exception as e:
            self.logger.error(f"❌ Failed to convert PDF to images: {e}")

        return chunks


#--------------------
#    BEFORE 2019 
# 🧾 Processor for Pre-2019 Shareholder Letters (Text-based)
# -------------------------------

# ----------------------------------------
# 🧾 ShareholderLetterProcessorPre2019
# Processes Tesla Shareholder Letters (before Q3 2019) with raw text-based extraction
# Performs OCR + paragraph reconstruction + chunking
# ----------------------------------------

class ShareholderLetterProcessorPre2019(DocumentProcessor):

    def extract_chunks_from_pdf(
        self,
        file_path: str,
        max_tokens: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Extracts clean, structured text chunks from early Shareholder Letters (text-based PDF).

        Steps:
            1. Extract raw OCR text
            2. Clean and filter lines (remove headers/footers)
            3. Rebuild paragraphs
            4. Chunk the content
            5. Enrich each chunk with metadata

        Returns:
            List of chunks with:
                - cleaned text
                - time period info
                - model used
                - optional section titles
        """
        self.logger.info("📄 Using ShareholderLetterProcessorPre2019 (pure text)")

        all_chunks = []

        # Detect LLM model name from config
        model_name = getattr(self.config, 'llm_model_name', 'default')

        # Extract base document metadata (source, year, etc.)
        metadata = self.extract_document_metadata(file_path)

        # -------------------------------------
        # Step 1: OCR extraction (fallback if PDF text is encoded poorly)
        # -------------------------------------
        raw_text = self.extract_text_with_ocr(file_path)
        if not raw_text or len(raw_text.strip()) < 300:
            self.logger.warning(f"⚠️ Extracted text too short for {file_path}")
            return []

        # -------------------------------------
        # Step 2: Clean spacing artifacts (fix split characters due to OCR)
        # -------------------------------------
        cleaned = self.clean_text_spacing(raw_text)

        # -------------------------------------
        # Step 3: Remove headers, footers, page markers, etc.
        # -------------------------------------
        lines = cleaned.split("\n")
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line or len(line) < 4:
                continue
            if re.match(r"^Page\s+\d+\s+of\s+\d+", line, re.IGNORECASE):
                continue
            if "Tesla" in line or "Inc" in line:
                continue
            cleaned_lines.append(line)

        # -------------------------------------
        # Step 4: Rebuild paragraphs
        # - Merge lines until we hit a sentence end or reach a word threshold
        # -------------------------------------
        paragraphs = []
        buffer = ""
        for line in cleaned_lines:
            buffer += " " + line if buffer else line
            if line.endswith(".") or len(buffer.split()) > 60:
                paragraphs.append(buffer.strip())
                buffer = ""
        if buffer:
            paragraphs.append(buffer.strip())

        # -------------------------------------
        # Step 5: Chunk long text into pieces for embedding
        # -------------------------------------
        full_text = "\n\n".join(paragraphs)
        chunks = self.chunk_text(full_text, model_name=model_name)

        # -------------------------------------
        # Step 6: Attach metadata and optionally detect section titles
        # -------------------------------------
        for i, chunk in enumerate(chunks):
            period_meta = self.infer_period_from_chunk(chunk)

            # Optionally extract a section heading (only if short enough)
            first_line = chunk.strip().split("\n")[0]
            section_title = first_line if len(first_line.split()) <= 12 else None

            # Construct final chunk structure
            chunk_data = {
                "chunk_id": f"{metadata['source']}_{metadata['document_subtype']}_{model_name}_text_{i+1}",
                "chunk_text": chunk,
                "metadata": {
                    **metadata,
                    **period_meta,
                    "chunk_type": "text",
                    "chunk_index": i + 1,
                    "model_used": model_name,
                },
            }

            if section_title:
                chunk_data["metadata"]["section_title"] = section_title

            all_chunks.append(chunk_data)

        return all_chunks

# ---------------------------
# 🧠 Smart Document Processor Router
# ---------------------------

def get_document_processor(file_path: str, config, llm_client) -> DocumentProcessor:
    path = Path(file_path)
    path_lower = str(path).lower()

    # --- Strategy 1: Check if it's an SEC Filing ---
    if "sec" in path_lower or "10-k" in path_lower or "10q" in path_lower:
        return SECProcessorLLM(config, llm_client)

    # --- Strategy 2: Check if it's a Shareholder Letter by year ---
    year_match = re.search(r"(\d{4})", path.name)
    if year_match:
        year = int(year_match.group(1))
        if year < 2019:
            return ShareholderLetterProcessorPre2019(config, llm_client)
        else:
            return ShareholderLetterProcessorPost2019(config, llm_client)

    # --- Strategy 3: Fallback on filename conventions ---
    if "update" in path_lower and "202" in path_lower:
        return ShareholderLetterProcessorPost2019(config, llm_client)

    # --- Final fallback: Assume modern shareholder letter ---
    config.logger.warning(f"⚠️ Could not classify {file_path}. Defaulting to Post-2019 processor.")
    return ShareholderLetterProcessorPost2019(config, llm_client)

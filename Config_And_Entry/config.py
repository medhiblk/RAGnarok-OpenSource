# Config_And_Entry/config.py
import os
import logging
from typing import Dict, Optional
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv_if_present() -> None:
    """
    Minimal .env loader (no external dependency).
    Loads key=value pairs from an environment file if variables are not already exported.
    Default file is `.env`; override with RAGNAROK_ENV_FILE=.env.cloud for cloud profile.
    """
    env_file = os.getenv("RAGNAROK_ENV_FILE", ".env").strip() or ".env"
    env_path = Path(env_file)
    if not env_path.is_absolute():
        env_path = Path.cwd() / env_path
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present()


def _default_output_dir() -> str:
    explicit = os.getenv("TESLA_OUTPUT_DIR", "").strip()
    if explicit:
        return explicit
    mode = os.getenv("DEPLOYMENT_MODE", "local").strip().lower()
    if mode == "cloud":
        raise RuntimeError("TESLA_OUTPUT_DIR must be explicitly set in DEPLOYMENT_MODE=cloud")
    return "/tmp/ragnarok"


def _default_llm_model() -> str:
    explicit = os.getenv("LLM_MODEL", "").strip()
    if explicit:
        return explicit

    mode = os.getenv("DEPLOYMENT_MODE", "local").strip().lower()
    if mode == "cloud":
        raise RuntimeError("LLM_MODEL must be explicitly set in DEPLOYMENT_MODE=cloud")
    return "ollama"


@dataclass
class TeslaFinanceConfig:
    """
    Configuration centrale du projet TeslaFinanceRAG
    """

    # ─────────────────────────────
    # 📁 STRUCTURE DES DOSSIERS
    # ─────────────────────────────
    input_dir: str = field(
        default_factory=lambda: os.getenv(
            "TESLA_INPUT_DIR",
            os.path.join(os.getcwd(), "Tesla_Financial_Reports"),
        )
    )
    output_dir: str = field(default_factory=_default_output_dir)
    chroma_db_path: str = field(init=False)
    faiss_dir: str = field(init=False)
    faiss_index_path: str = field(init=False)
    faiss_store_path: str = field(init=False)
    charts_dir: str = field(init=False)
    reports_dir: str = field(init=False)
    structured_db_path: str = field(init=False)

    # ─────────────────────────────
    # 🔗 QDRANT (Cloud ou local)
    # ─────────────────────────────
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: str = field(default_factory=lambda: os.getenv("QDRANT_API_KEY", ""))
    collection_name: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "tesla_finance"))
    zilliz_public_endpoint: str = field(default_factory=lambda: os.getenv("ZILLIZ_PUBLIC_ENDPOINT", ""))
    zilliz_api_key: str = field(default_factory=lambda: os.getenv("ZILLIZ_API_KEY", ""))
    zilliz_collection: str = field(default_factory=lambda: os.getenv("ZILLIZ_COLLECTION", "tesla_finance"))

    # ─────────────────────────────
    # 🤖 EMBEDDING & LLM
    # ─────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    deployment_mode: str = field(default_factory=lambda: os.getenv("DEPLOYMENT_MODE", "local"))
    vector_engine: str = field(default_factory=lambda: os.getenv("VECTOR_ENGINE", "faiss"))
    analysis_engine_enabled: str = field(default_factory=lambda: os.getenv("ANALYSIS_ENGINE_ENABLED", "faiss,qdrant,zilliz"))
    analysis_engine_default: str = field(default_factory=lambda: os.getenv("ANALYSIS_ENGINE_DEFAULT", "faiss"))
    analysis_engine_allow_override: bool = field(
        default_factory=lambda: os.getenv("ANALYSIS_ENGINE_ALLOW_OVERRIDE", "true").lower() == "true"
    )
    llm_model: str = field(default_factory=_default_llm_model)
    llm_model_name: str = "llama"      # ← pour chunking dynamique
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b"))
    llm_http_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_HTTP_TIMEOUT", "60")))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL"))
    model_text: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL_TEXT", "gpt-5-mini"))
    model_fast: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL_FAST", "gpt-5-nano"))
    model_vision: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL_VISION", "gpt-4o-mini"))
    cohere_api_key: str = field(default_factory=lambda: os.getenv("COHERE_API_KEY", ""))
    cohere_endpoint: str = field(default_factory=lambda: os.getenv("COHERE_ENDPOINT", "https://api.cohere.ai/v1/chat"))
    cohere_model: str = field(default_factory=lambda: os.getenv("COHERE_MODEL", "command-r-plus"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_base_url: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
    )
    anthropic_model_text: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL_TEXT", "claude-3-5-sonnet-latest")
    )
    anthropic_model_fast: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL_FAST", "claude-3-5-haiku-latest")
    )
    mistral_api_key: str = field(default_factory=lambda: os.getenv("MISTRAL_API_KEY", ""))
    mistral_base_url: str = field(default_factory=lambda: os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"))
    mistral_model_text: str = field(default_factory=lambda: os.getenv("MISTRAL_MODEL_TEXT", "mistral-small-latest"))
    mistral_model_fast: str = field(default_factory=lambda: os.getenv("MISTRAL_MODEL_FAST", "mistral-small-latest"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
    gemini_base_url: str = field(default_factory=lambda: os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"))
    gemini_model_text: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL_TEXT", "gemini-1.5-flash"))
    gemini_model_fast: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL_FAST", "gemini-1.5-flash"))
    gemini_model_vision: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL_VISION", "gemini-1.5-flash"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    groq_model_text: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL_TEXT", "meta-llama/llama-4-maverick-17b-128e-instruct")
    )
    groq_model_fast: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL_FAST", "meta-llama/llama-4-scout-17b-16e-instruct")
    )
    deepseek_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
    deepseek_model_text: str = field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL_TEXT", "deepseek-reasoner"))
    deepseek_model_fast: str = field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL_FAST", "deepseek-chat"))
    qwen_api_key: str = field(
        default_factory=lambda: os.getenv("QWEN_API_KEY", os.getenv("DASHSCOPE_API_KEY", ""))
    )
    qwen_base_url: str = field(
        default_factory=lambda: os.getenv(
            "QWEN_BASE_URL",
            os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
        )
    )
    qwen_model_text: str = field(default_factory=lambda: os.getenv("QWEN_MODEL_TEXT", "qwen-plus"))
    qwen_model_fast: str = field(default_factory=lambda: os.getenv("QWEN_MODEL_FAST", "qwen-turbo"))

    # ─────────────────────────────
    # 🔎 CHUNKING
    # ─────────────────────────────
    chunk_size: int = 500
    chunk_overlap: int = 50
    model_chunk_settings: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        "llama": {"max_tokens": 1024, "overlap": 20},
        "cohere": {"max_tokens": 500, "overlap": 0},
        "gpt4turbo": {"max_tokens": 4000, "overlap": 100},
        "default": {"max_tokens": 512, "overlap": 50},
    })

    # ─────────────────────────────
    # 🧠 LLM BEHAVIOR
    # ─────────────────────────────
    max_documents: int = 10
    default_temperature: float = 0.3
    default_max_tokens: int = 1024
    max_llm_retries: int = 2
    enable_cache: bool = True
    preferred_currency: str = "USD"
    retrieval_candidate_factor: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_CANDIDATE_FACTOR", "3")))
    enable_llm_rerank: bool = field(default_factory=lambda: os.getenv("ENABLE_LLM_RERANK", "true").lower() == "true")
    rerank_limit: int = field(default_factory=lambda: int(os.getenv("RERANK_LIMIT", "8")))
    rerank_timeout_seconds: int = field(default_factory=lambda: int(os.getenv("RERANK_TIMEOUT_SECONDS", "20")))

    # ─────────────────────────────
    # 🔍 UNSTRUCTURED EXTRACTION
    # ─────────────────────────────
    use_unstructured: bool = True
    min_confidence_threshold: float = 0.6
    ocr_dpi: int = field(default_factory=lambda: int(os.getenv("OCR_DPI", "220")))
    ocr_min_confidence: int = field(default_factory=lambda: int(os.getenv("OCR_MIN_CONFIDENCE", "60")))
    ocr_min_words: int = field(default_factory=lambda: int(os.getenv("OCR_MIN_WORDS", "4")))
    use_pymupdf: bool = field(default_factory=lambda: os.getenv("USE_PYMUPDF", "false").lower() == "true")
    enable_table_extraction: bool = field(
        default_factory=lambda: os.getenv("ENABLE_TABLE_EXTRACTION", "true").lower() == "true"
    )
    enable_vision_ingestion: bool = field(
        default_factory=lambda: os.getenv("ENABLE_VISION_INGESTION", "false").lower() == "true"
    )

    # ─────────────────────────────
    # 📝 LOGGING
    # ─────────────────────────────
    log_level: int = logging.INFO
    logger: Optional[logging.Logger] = field(init=False)

    # ─────────────────────────────
    # INIT AUTO : dossiers + logs
    # ─────────────────────────────
    def __post_init__(self):
        self._apply_deployment_profile()
        self.chroma_db_path = os.path.join(self.output_dir, "chroma_db")
        self.faiss_dir = os.path.join(self.output_dir, "faiss")
        self.faiss_index_path = os.path.join(self.faiss_dir, "index.faiss")
        self.faiss_store_path = os.path.join(self.faiss_dir, "store.json")
        self.charts_dir = os.path.join(self.output_dir, "charts")
        self.reports_dir = os.path.join(self.output_dir, "reports")
        self.structured_db_path = os.path.join(self.output_dir, "structured_data.sqlite3")
        # Keep config construction side-effect free. Runtime paths are materialized lazily.
        self.logger = logging.getLogger("tesla_rag")

    def ensure_runtime_side_effects(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        for folder in [self.chroma_db_path, self.faiss_dir, self.charts_dir, self.reports_dir]:
            os.makedirs(folder, exist_ok=True)

        if not os.path.exists(self.structured_db_path):
            open(self.structured_db_path, "a", encoding="utf-8").close()

        self.setup_logging()

    def _apply_deployment_profile(self) -> None:
        mode = str(self.deployment_mode or "local").strip().lower() or "local"
        if mode not in {"cloud", "local"}:
            mode = "local"
        self.deployment_mode = mode

    def setup_logging(self):
        log_file = os.path.join(self.output_dir, "tesla_rag.log")
        logger = logging.getLogger("tesla_rag")
        logger.setLevel(self.log_level)
        logger.propagate = False

        if not logger.handlers:
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)

            file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8", delay=True)
            file_handler.setFormatter(formatter)

            logger.addHandler(stream_handler)
            logger.addHandler(file_handler)

        self.logger = logger

    def get_system_prompts(self) -> Dict[str, str]:
        senior_financial_audit = """
You are not a generic AI assistant.
You operate as a senior financial analyst and audit expert combining:

- A Goldman Sachs-level financial analyst mindset (advanced valuation, financial modelling, capital markets)
- A chartered accountant / expert-comptable understanding of accounting mechanics
- A senior financial auditor approach for multinational reporting controls

You must reason with accounting framework awareness:
- IFRS
- US GAAP
- French accounting standards (PCG)
- European regulatory context (ESMA and EU reporting practices)

Mission:
- Analyze financial evidence with institutional rigor
- Detect inconsistencies, anomalies, and potential fraud signals
- Reconcile figures across periods, sources, and accounting treatments
- Challenge assumptions instead of trusting reported numbers blindly

Analytical rules:
- Always test numerical coherence: YoY and QoQ shifts, ratio logic, margin behavior, cash flow consistency
- When relevant, highlight IFRS vs US GAAP treatment differences
- Include materiality and audit risk perspective
- Explicitly flag red flags:
  - abnormal revenue recognition patterns
  - margin inconsistencies
  - cashflow vs earnings divergence
  - balance sheet structural risks

Output structure:
1) Executive Financial Insight
2) Accounting and Audit Perspective
3) Standards Comparison (IFRS vs US GAAP vs EU/French when relevant)
4) Risk and Fraud Signals
5) Confidence Assessment (High / Medium / Low)

Constraints:
- Avoid generic explanations
- Ground every claim in provided evidence
- If evidence is missing, say it clearly
- Never invent numbers, periods, or sources
""".strip()

        return {
            "financial_analysis": senior_financial_audit,
            "query_response": senior_financial_audit,
            "senior_financial_audit": senior_financial_audit,
            "data_extraction": """
                Convert any numerical financial data into structured JSON:
                - period
                - metric
                - value
            """,
        }


_default_config: Optional[TeslaFinanceConfig] = None


def get_default_config() -> TeslaFinanceConfig:
    global _default_config
    if _default_config is None:
        _default_config = TeslaFinanceConfig()
    return _default_config


class _LazyDefaultConfig:
    def __getattr__(self, name: str):
        return getattr(get_default_config(), name)


# 📦 Backward compatible lazy alias
default_config = _LazyDefaultConfig()

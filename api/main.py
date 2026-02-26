from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from Config_And_Entry.config import TeslaFinanceConfig
from Config_And_Entry.llm_loader import get_provider_status_map, load_llm
from Vector_Storage.vector_store_loader import VectorStoreLoader

if TYPE_CHECKING:
    from src.tesla_rag.ingestion.service import IngestionService
    from src.tesla_rag.query_engine import QueryEngine

logger = logging.getLogger("tesla_rag.core_api")

CORE_VECTOR_ENGINE = "faiss"
CORE_SUPPORTED_PROVIDER = "mistral"
DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]
DEFAULT_TRUSTED_HOSTS = [
    "127.0.0.1",
    "localhost",
    "testserver",
]


class RuntimeAPIError(Exception):
    def __init__(self, *, category: str, message: str, status_code: int, details: Dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class QueryRequest(BaseModel):
    session_id: str = Field(..., min_length=3, max_length=120)
    question: str = Field(..., min_length=2, max_length=4000)
    provider: str | None = Field(default=None, max_length=40)
    llm_provider: str | None = Field(default=None, max_length=40)
    llm_model: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=120)
    analysis_role: str | None = Field(default=None, max_length=80)
    analysis_engine: str | None = Field(default="optimized", max_length=20)
    vector_engine: str | None = Field(default=None, max_length=20)
    cluster_id: str | None = Field(default=None, max_length=120)
    query_mode: str | None = Field(default=None, max_length=20)
    include_citations: bool = False
    compare_models: list[str] | None = None


class QueryResponse(BaseModel):
    query: str
    response: str
    request_id: str | None = None
    duration_ms: float | None = None
    intent: str | None = None
    metrics: list[str] | None = None
    periods: list[str] | None = None
    sources: list[str] | None = None
    evidence: list[Dict[str, Any]] | None = None
    metrics_data: Dict[str, Dict[str, Any]] | None = None
    metrics_details: Dict[str, Dict[str, Any]] | None = None
    audit_report: Dict[str, Any] | None = None
    backend_metrics: Dict[str, Any] | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    analysis_role: str | None = None
    error: str | None = None
    dataset_context: Dict[str, Any] | None = None
    query_mode: str | None = None
    deterministic_analytics: Dict[str, Any] | None = None
    accounting_reasoning: Dict[str, Any] | None = None
    analyst_signals: Dict[str, Any] | None = None
    audit_insights: list[Dict[str, Any]] | None = None
    citations: list[Dict[str, Any]] | None = None


class IngestionResponse(BaseModel):
    document_id: str
    job_id: str
    status: str
    file_name: str
    size_bytes: int
    sha256: str
    storage_mode: str


class IngestionJobResponse(BaseModel):
    job_id: str
    document_id: str
    status: str
    queued_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    attempts: int | None = None
    error: str | None = None
    result: Dict[str, Any] | None = None


class IngestionDocumentResponse(BaseModel):
    document_id: str
    file_name: str
    content_type: str
    size_bytes: int
    sha256: str
    status: str
    storage_mode: str
    uploaded_at: str
    indexed_at: str | None = None
    error: str | None = None


class LLMOption(BaseModel):
    provider: str
    configured: bool
    available: bool
    configured_via: str | None = None
    default_model: str | None = None
    missing_env: list[str] = Field(default_factory=list)
    notes: str | None = None


class LLMModelOption(BaseModel):
    model_key: str
    label: str
    provider: str
    model_name: str
    context_length: int
    supports_json: bool
    supports_tools: bool
    local_or_cloud: str
    cost_tier: str = "paid"
    configured: bool
    configured_via: str | None = None
    available: bool
    missing_env: list[str] = Field(default_factory=list)
    notes: str | None = None


class LLMProviderAvailability(BaseModel):
    provider: str
    configured: bool
    available: bool
    ready: bool
    configured_via: str | None = None
    required_env: list[str] = Field(default_factory=list)
    optional_env: list[str] = Field(default_factory=list)
    missing_env: list[str] = Field(default_factory=list)
    default_model: str | None = None
    notes: str | None = None
    last_error: str | None = None
    checked_at: str | None = None


class LLMOptionsResponse(BaseModel):
    active_provider: str | None = None
    active_model: str | None = None
    options: list[LLMOption]
    providers: list[LLMProviderAvailability]
    primary: list[LLMModelOption]
    advanced: list[LLMModelOption]


class ConfigStatusProvider(BaseModel):
    provider: str
    available: bool
    configured: bool
    missing_env: list[str] = Field(default_factory=list)
    required_env: list[str] = Field(default_factory=list)
    optional_env: list[str] = Field(default_factory=list)
    reason: str | None = None
    last_error: str | None = None
    checked_at: str | None = None


class ConfigStatusResponse(BaseModel):
    deployment_mode: str
    vector: Dict[str, Any]
    providers: list[ConfigStatusProvider]
    timestamp_utc: str


def _parse_csv_env(var_name: str, default: list[str]) -> list[str]:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return list(default)
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or list(default)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _error_response(
    *,
    request: Request,
    category: str,
    message: str,
    status_code: int,
    request_id: str | None = None,
    details: Dict[str, Any] | None = None,
) -> JSONResponse:
    payload: Dict[str, Any] = {
        "error": {
            "category": category,
            "message": message,
            "request_id": request_id,
        }
    }
    if details:
        payload["error"]["details"] = details

    headers = getattr(request.state, "cors_headers", None)
    response = JSONResponse(status_code=status_code, content=payload)
    if isinstance(headers, dict):
        for key, value in headers.items():
            response.headers[key] = value
    return response


def _normalize_query_request_fields(request: QueryRequest, *, request_id: str) -> Dict[str, str | None]:
    fields_set = set(getattr(request, "model_fields_set", set()) or getattr(request, "__fields_set__", set()) or set())
    provider = str(request.provider or "").strip() or None
    llm_provider_legacy = str(request.llm_provider or "").strip() or None
    model = str(request.model or "").strip() or None
    llm_model_legacy = str(request.llm_model or "").strip() or None
    vector_engine = str(request.vector_engine or "").strip() or None
    analysis_engine_legacy = str(request.analysis_engine or "").strip() or None
    if "analysis_engine" not in fields_set:
        analysis_engine_legacy = None

    if llm_provider_legacy:
        logger.warning("Deprecated query field `llm_provider` received (request_id=%s); prefer `provider`.", request_id)
        if not provider:
            provider = llm_provider_legacy
        elif provider.lower() != llm_provider_legacy.lower():
            logger.warning(
                "Conflicting query provider fields (request_id=%s): provider=%s overrides llm_provider=%s",
                request_id,
                provider,
                llm_provider_legacy,
            )

    if llm_model_legacy:
        logger.warning("Deprecated query field `llm_model` received (request_id=%s); prefer `model`.", request_id)
        if not model:
            model = llm_model_legacy
        elif model.lower() != llm_model_legacy.lower():
            logger.warning(
                "Conflicting query model fields (request_id=%s): model=%s overrides llm_model=%s",
                request_id,
                model,
                llm_model_legacy,
            )

    if analysis_engine_legacy:
        logger.warning(
            "Deprecated query field `analysis_engine` received (request_id=%s); prefer `vector_engine`.",
            request_id,
        )
        if not vector_engine:
            vector_engine = analysis_engine_legacy
        elif vector_engine.lower() != analysis_engine_legacy.lower():
            logger.warning(
                "Conflicting query engine fields (request_id=%s): vector_engine=%s overrides analysis_engine=%s",
                request_id,
                vector_engine,
                analysis_engine_legacy,
            )

    return {
        "provider": provider,
        "model": model,
        "vector_engine": vector_engine,
    }


def _llm_engine_cache_max_size() -> int:
    raw = os.getenv("LLM_ENGINE_CACHE_MAX", "32").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 32
    return max(value, 1)


def _normalize_engine_cache_key(*, vector_engine: str, provider: str | None, model: str | None) -> str:
    vector = (vector_engine or "_default_vector_").strip().lower() or "_default_vector_"
    normalized_provider = (provider or "_default_provider_").strip().lower() or "_default_provider_"
    normalized_model = (model or "_default_").strip().lower() or "_default_"
    return f"{vector}:{normalized_provider}:{normalized_model}"


def _get_cached_query_engine(cache_key: str) -> Any | None:
    engine = app.state.llm_engine_cache.get(cache_key)
    if engine is None:
        return None
    app.state.llm_engine_cache.move_to_end(cache_key, last=True)
    return engine


def _store_cached_query_engine(cache_key: str, engine: Any) -> None:
    app.state.llm_engine_cache[cache_key] = engine
    app.state.llm_engine_cache.move_to_end(cache_key, last=True)
    max_size = _llm_engine_cache_max_size()
    while len(app.state.llm_engine_cache) > max_size:
        app.state.llm_engine_cache.popitem(last=False)


def _resolve_provider_and_model(config: TeslaFinanceConfig, normalized_fields: Dict[str, str | None]) -> tuple[str, str | None]:
    provider = (normalized_fields.get("provider") or CORE_SUPPORTED_PROVIDER).strip().lower()
    if provider != CORE_SUPPORTED_PROVIDER:
        raise RuntimeAPIError(
            category="MODEL_UNAVAILABLE",
            status_code=503,
            message="Only mistral provider is available in public-core mode.",
            details={"code": "PROVIDER_NOT_SUPPORTED_PUBLIC_CORE", "provider": provider},
        )

    model = (normalized_fields.get("model") or os.getenv("CORE_LLM_MODEL", "")).strip() or None
    if model is None:
        model = str(getattr(config, "mistral_model_text", "mistral-small-latest") or "mistral-small-latest")

    return provider, model


def _resolve_query_engine(model: str | None) -> "QueryEngine":
    from src.tesla_rag.query_engine import QueryEngine

    cache_key = _normalize_engine_cache_key(
        vector_engine=CORE_VECTOR_ENGINE,
        provider=CORE_SUPPORTED_PROVIDER,
        model=model,
    )

    with app.state.llm_engine_lock:
        cached_engine = _get_cached_query_engine(cache_key)
        if cached_engine is not None:
            return cached_engine

        cfg = TeslaFinanceConfig()
        cfg.vector_engine = CORE_VECTOR_ENGINE
        cfg.ensure_runtime_side_effects()

        vector_store = VectorStoreLoader(engine=CORE_VECTOR_ENGINE, config=cfg).load()
        llm_client = load_llm(cfg, mode=CORE_SUPPORTED_PROVIDER, model_override=model, strict=True)

        engine = QueryEngine(cfg, vector_store, llm_client)
        _store_cached_query_engine(cache_key, engine)
        return engine


def _build_provider_status(config: TeslaFinanceConfig) -> Dict[str, Any]:
    status_map = get_provider_status_map(
        config,
        providers=[CORE_SUPPORTED_PROVIDER],
        include_connectivity_checks=False,
    )
    return dict(status_map.get(CORE_SUPPORTED_PROVIDER, {}))


def _build_citation_pack(result: Dict[str, Any], *, include_citations: bool) -> list[Dict[str, Any]]:
    if not include_citations:
        return []
    citations: list[Dict[str, Any]] = []
    for item in list(result.get("evidence") or []):
        source = str(item.get("source") or "").strip()
        excerpt = str(item.get("excerpt") or item.get("text") or "").strip()
        if not source and not excerpt:
            continue
        citations.append(
            {
                "source": source or None,
                "excerpt": excerpt or None,
                "score": item.get("score"),
                "page": item.get("page"),
            }
        )
    return citations


def _get_ingestion_service() -> "IngestionService":
    from src.tesla_rag.ingestion.service import IngestionService

    with app.state.ingestion_lock:
        svc = app.state.ingestion_service
        if svc is not None:
            return svc

        cfg = TeslaFinanceConfig()
        cfg.vector_engine = CORE_VECTOR_ENGINE
        cfg.ensure_runtime_side_effects()
        svc = IngestionService(
            config=cfg,
            vector_engine=CORE_VECTOR_ENGINE,
            worker_count=max(int(os.getenv("INGESTION_WORKERS", "1")), 1),
            storage_mode="secure",
            enable_vision=False,
        )
        app.state.ingestion_service = svc
        return svc


@asynccontextmanager
async def app_lifespan(fastapi_app: FastAPI):
    fastapi_app.state.llm_engine_cache = OrderedDict()
    fastapi_app.state.llm_engine_lock = threading.Lock()
    fastapi_app.state.ingestion_lock = threading.Lock()
    fastapi_app.state.ingestion_service = None

    logger.info(
        "startup-profile mode=%s provider=%s vector=%s",
        str(os.getenv("DEPLOYMENT_MODE", "local")).strip().lower() or "local",
        CORE_SUPPORTED_PROVIDER,
        CORE_VECTOR_ENGINE,
    )
    try:
        yield
    finally:
        svc = fastapi_app.state.ingestion_service
        if svc is not None:
            svc.close()


def create_app() -> FastAPI:
    fastapi_app = FastAPI(
        title="TESLA RAGNAROK CORE – Financial RAG Engine",
        version="1.0.0-core",
        lifespan=app_lifespan,
    )

    allowed_origins = _parse_csv_env("API_ALLOW_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    trusted_hosts = _parse_csv_env("API_TRUSTED_HOSTS", DEFAULT_TRUSTED_HOSTS)

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    fastapi_app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)

    @fastapi_app.middleware("http")
    async def cors_header_passthrough(request: Request, call_next):
        request.state.cors_headers = {
            "Access-Control-Allow-Origin": request.headers.get("origin", "*"),
            "Access-Control-Allow-Credentials": "true",
        }
        return await call_next(request)

    @fastapi_app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "tesla-ragnarok-core-api",
            "provider": CORE_SUPPORTED_PROVIDER,
            "vector_engine": CORE_VECTOR_ENGINE,
            "timestamp_utc": _utc_now_iso(),
        }

    @fastapi_app.get("/ready")
    async def ready() -> JSONResponse:
        cfg = TeslaFinanceConfig()
        provider_status = _build_provider_status(cfg)
        ready_flag = bool(provider_status.get("configured", False))
        payload = {
            "status": "ok" if ready_flag else "degraded",
            "provider": CORE_SUPPORTED_PROVIDER,
            "provider_ready": ready_flag,
            "missing_env": list(provider_status.get("missing_env", [])),
            "vector_engine": CORE_VECTOR_ENGINE,
            "timestamp_utc": _utc_now_iso(),
        }
        return JSONResponse(status_code=200 if ready_flag else 503, content=payload)

    @fastapi_app.get("/v1/config/status", response_model=ConfigStatusResponse)
    async def config_status() -> ConfigStatusResponse:
        cfg = TeslaFinanceConfig()
        provider_status = _build_provider_status(cfg)
        provider = ConfigStatusProvider(
            provider=CORE_SUPPORTED_PROVIDER,
            available=bool(provider_status.get("ready", False)),
            configured=bool(provider_status.get("configured", False)),
            missing_env=list(provider_status.get("missing_env", [])),
            required_env=list(provider_status.get("required_env", [])),
            optional_env=list(provider_status.get("optional_env", [])),
            reason=str(provider_status.get("reason", "") or "") or None,
            last_error=str(provider_status.get("last_error", "") or "") or None,
            checked_at=str(provider_status.get("checked_at", "") or "") or None,
        )
        return ConfigStatusResponse(
            deployment_mode=str(getattr(cfg, "deployment_mode", os.getenv("DEPLOYMENT_MODE", "local"))).strip().lower(),
            vector={
                "vector_engine": CORE_VECTOR_ENGINE,
                "analysis_engine_enabled": [CORE_VECTOR_ENGINE],
                "analysis_engine_default": CORE_VECTOR_ENGINE,
            },
            providers=[provider],
            timestamp_utc=_utc_now_iso(),
        )

    @fastapi_app.get("/v1/llm/options", response_model=LLMOptionsResponse)
    async def llm_options() -> LLMOptionsResponse:
        cfg = TeslaFinanceConfig()
        provider_status = _build_provider_status(cfg)
        default_model = str(getattr(cfg, "mistral_model_text", "mistral-small-latest") or "mistral-small-latest")

        configured = bool(provider_status.get("configured", False))
        available = bool(provider_status.get("ready", False))
        missing_env = list(provider_status.get("missing_env", []))
        configured_via = str(provider_status.get("configured_via", "") or "") or None

        options = [
            LLMOption(
                provider=CORE_SUPPORTED_PROVIDER,
                configured=configured,
                available=available,
                configured_via=configured_via,
                default_model=default_model,
                missing_env=missing_env,
                notes=str(provider_status.get("reason", "") or "") or None,
            )
        ]
        providers = [
            LLMProviderAvailability(
                provider=CORE_SUPPORTED_PROVIDER,
                configured=configured,
                available=available,
                ready=available,
                configured_via=configured_via,
                required_env=list(provider_status.get("required_env", [])),
                optional_env=list(provider_status.get("optional_env", [])),
                missing_env=missing_env,
                default_model=default_model,
                notes=str(provider_status.get("reason", "") or "") or None,
                last_error=str(provider_status.get("last_error", "") or "") or None,
                checked_at=str(provider_status.get("checked_at", "") or "") or None,
            )
        ]
        primary = [
            LLMModelOption(
                model_key="mistral-default",
                label="Mistral Default",
                provider=CORE_SUPPORTED_PROVIDER,
                model_name=default_model,
                context_length=32000,
                supports_json=True,
                supports_tools=False,
                local_or_cloud="cloud",
                cost_tier="paid",
                configured=configured,
                configured_via=configured_via,
                available=available,
                missing_env=missing_env,
                notes="single-provider public core profile",
            )
        ]

        return LLMOptionsResponse(
            active_provider=CORE_SUPPORTED_PROVIDER,
            active_model=default_model,
            options=options,
            providers=providers,
            primary=primary,
            advanced=[],
        )

    @fastapi_app.post("/query", response_model=QueryResponse)
    async def query_endpoint(http_request: Request, request: QueryRequest) -> QueryResponse:
        request_id = uuid.uuid4().hex
        session_id = str(request.session_id or "").strip()
        question = str(request.question or "").strip()

        if not session_id:
            return _error_response(
                request=http_request,
                category="UPLOAD_CONTEXT_ERROR",
                message="session_id is required.",
                status_code=400,
                request_id=request_id,
            )
        if not question:
            return _error_response(
                request=http_request,
                category="EMPTY_RESPONSE",
                message="Question cannot be empty.",
                status_code=400,
                request_id=request_id,
            )

        cfg = TeslaFinanceConfig()
        normalized_fields = _normalize_query_request_fields(request, request_id=request_id)
        provider, model = _resolve_provider_and_model(cfg, normalized_fields)

        requested_engine = (normalized_fields.get("vector_engine") or CORE_VECTOR_ENGINE).strip().lower()
        if requested_engine not in {"", "optimized", "default", CORE_VECTOR_ENGINE}:
            logger.warning(
                "Unsupported vector engine '%s' requested (request_id=%s); forcing %s.",
                requested_engine,
                request_id,
                CORE_VECTOR_ENGINE,
            )

        started = time.perf_counter()
        try:
            engine = await run_in_threadpool(_resolve_query_engine, model)
        except ValueError as exc:
            return _error_response(
                request=http_request,
                category="MODEL_UNAVAILABLE",
                message="Provider configuration is missing or invalid.",
                status_code=503,
                request_id=request_id,
                details={
                    "code": "PROVIDER_CONFIGURATION_ERROR",
                    "provider": provider,
                    "reason": str(exc),
                },
            )
        except RuntimeAPIError as exc:
            return _error_response(
                request=http_request,
                category=exc.category,
                message=exc.message,
                status_code=exc.status_code,
                request_id=request_id,
                details=exc.details,
            )
        except Exception as exc:
            logger.exception("Query engine initialization failed: %s", exc)
            return _error_response(
                request=http_request,
                category="API_UNAVAILABLE",
                message="Query engine is unavailable.",
                status_code=503,
                request_id=request_id,
                details={"code": "ENGINE_INIT_FAILED", "reason": str(exc)},
            )

        try:
            result = await run_in_threadpool(
                engine.run,
                question,
                analysis_role=(request.analysis_role or "").strip() or None,
                cluster_id=(request.cluster_id or "").strip() or None,
                session_id=session_id,
                query_mode=(request.query_mode or "").strip().lower() or None,
            )
        except Exception as exc:
            logger.exception("Query execution failed: %s", exc)
            return _error_response(
                request=http_request,
                category="INTERNAL_SERVER_ERROR",
                message="The query failed to execute.",
                status_code=500,
                request_id=request_id,
                details={"code": "QUERY_EXECUTION_FAILED", "reason": str(exc)},
            )

        response_text = str(result.get("response") or "").strip()
        if not response_text:
            return _error_response(
                request=http_request,
                category="EMPTY_RESPONSE",
                message="No reliable answer could be produced from the available evidence.",
                status_code=502,
                request_id=request_id,
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        citations = _build_citation_pack(result, include_citations=bool(request.include_citations))
        backend_metrics = dict(result.get("backend_metrics") or {})
        backend_metrics["request_id"] = request_id
        backend_metrics["vector_engine"] = CORE_VECTOR_ENGINE

        payload = {
            "query": result.get("query", question),
            "response": response_text,
            "request_id": request_id,
            "duration_ms": duration_ms,
            "intent": result.get("intent"),
            "metrics": result.get("metrics"),
            "periods": result.get("periods"),
            "sources": result.get("sources"),
            "evidence": result.get("evidence"),
            "metrics_data": result.get("metrics_data"),
            "metrics_details": result.get("metrics_details"),
            "audit_report": result.get("audit_report"),
            "backend_metrics": backend_metrics,
            "llm_provider": provider,
            "llm_model": model,
            "analysis_role": (request.analysis_role or "").strip() or None,
            "error": result.get("error"),
            "dataset_context": result.get("dataset_context"),
            "query_mode": result.get("query_mode"),
            "deterministic_analytics": result.get("deterministic_analytics"),
            "accounting_reasoning": result.get("accounting_reasoning"),
            "analyst_signals": result.get("analyst_signals"),
            "audit_insights": result.get("audit_insights"),
            "citations": citations,
        }
        return QueryResponse(**payload)

    @fastapi_app.post("/v1/documents", response_model=IngestionResponse)
    async def submit_document(file: UploadFile = File(...)) -> IngestionResponse:
        try:
            payload = await file.read()
        finally:
            await file.close()

        ingestion = _get_ingestion_service()
        try:
            result = ingestion.submit_bytes(
                filename=file.filename or "document.pdf",
                content_type=file.content_type,
                payload=payload,
                metadata={},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"message": str(exc)}) from exc

        return IngestionResponse(**result)

    @fastapi_app.get("/v1/jobs/{job_id}", response_model=IngestionJobResponse)
    async def get_job(job_id: str) -> IngestionJobResponse:
        ingestion = _get_ingestion_service()
        job = ingestion.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail={"message": "Job not found"})
        return IngestionJobResponse(**job)

    @fastapi_app.get("/v1/documents/{document_id}", response_model=IngestionDocumentResponse)
    async def get_document(document_id: str) -> IngestionDocumentResponse:
        ingestion = _get_ingestion_service()
        document = ingestion.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail={"message": "Document not found"})
        return IngestionDocumentResponse(**document)

    return fastapi_app


app = create_app()

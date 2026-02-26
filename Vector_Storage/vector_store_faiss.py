from __future__ import annotations

import inspect
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Literal

import numpy as np
from sentence_transformers import SentenceTransformer

from Config_And_Entry.config import get_default_config

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - handled at runtime
    faiss = None

try:
    import torch
except Exception:  # pragma: no cover - handled by CPU fallback
    torch = None


include_fields: Sequence[Literal["documents", "metadatas", "distances"]] = ["documents", "metadatas", "distances"]


def resolve_device(preferred: Optional[str] = None) -> str:
    requested = str(preferred or "").strip().lower()
    if requested in {"mps", "cuda", "cpu"}:
        if requested == "mps":
            if torch is not None and hasattr(torch, "backends") and hasattr(torch.backends, "mps"):
                try:
                    if bool(torch.backends.mps.is_available()):
                        return "mps"
                except Exception:
                    pass
            return "cpu"
        if requested == "cuda":
            if torch is not None:
                try:
                    if bool(torch.cuda.is_available()):
                        return "cuda"
                except Exception:
                    pass
            return "cpu"
        return "cpu"

    if torch is not None and hasattr(torch, "backends") and hasattr(torch.backends, "mps"):
        try:
            if bool(torch.backends.mps.is_available()):
                return "mps"
        except Exception:
            pass

    if torch is not None:
        try:
            if bool(torch.cuda.is_available()):
                return "cuda"
        except Exception:
            pass

    return "cpu"


def _supports_sentence_transformer_kwarg(param_name: str) -> bool:
    try:
        signature = inspect.signature(SentenceTransformer.__init__)
        return param_name in signature.parameters
    except Exception:
        return False


def _has_meta_tensors(model: Any) -> bool:
    if torch is None:
        return False

    named_parameters = getattr(model, "named_parameters", None)
    if callable(named_parameters):
        try:
            for _, parameter in model.named_parameters(recurse=True):
                device = getattr(parameter, "device", None)
                if getattr(device, "type", "") == "meta":
                    return True
        except Exception:
            pass

    named_buffers = getattr(model, "named_buffers", None)
    if callable(named_buffers):
        try:
            for _, buffer in model.named_buffers(recurse=True):
                device = getattr(buffer, "device", None)
                if getattr(device, "type", "") == "meta":
                    return True
        except Exception:
            pass

    return False


def _infer_model_device(model: Any, fallback: str) -> str:
    named_parameters = getattr(model, "named_parameters", None)
    if callable(named_parameters):
        try:
            for _, parameter in model.named_parameters(recurse=True):
                device = getattr(parameter, "device", None)
                device_type = getattr(device, "type", "")
                if device_type and device_type != "meta":
                    return str(device_type)
        except Exception:
            return fallback
    return fallback


def _move_model_to_device(model: Any, device: str, logger: logging.Logger) -> None:
    if torch is None:
        return

    target = torch.device(device)
    try:
        model.to(target)
        return
    except NotImplementedError as exc:
        message = str(exc).lower()
        if "meta tensor" not in message:
            raise
    except Exception:
        raise

    to_empty = getattr(model, "to_empty", None)
    if callable(to_empty):
        try:
            model.to_empty(device=target)
            model.to(target)
            return
        except Exception as move_exc:
            logger.warning("to_empty fallback failed while materializing embeddings model: %s", move_exc)

    raise RuntimeError("MODEL_UNAVAILABLE: embedding model remained on meta device")


def _load_sentence_transformer(model_name: str, device: str, logger: logging.Logger) -> SentenceTransformer:
    constructor_kwargs: Dict[str, Any] = {}
    if _supports_sentence_transformer_kwarg("device"):
        constructor_kwargs["device"] = device

    if _supports_sentence_transformer_kwarg("model_kwargs") and torch is not None:
        constructor_kwargs["model_kwargs"] = {
            "torch_dtype": torch.float32,
            "low_cpu_mem_usage": False,
        }

    try:
        model = SentenceTransformer(model_name, **constructor_kwargs)
    except TypeError:
        constructor_kwargs.pop("model_kwargs", None)
        model = SentenceTransformer(model_name, **constructor_kwargs)

    if _has_meta_tensors(model):
        logger.warning(
            "Embedding model initialized with meta tensors. Reloading with explicit materialization on '%s'.",
            device,
        )
        reloaded_kwargs = dict(constructor_kwargs)
        if _supports_sentence_transformer_kwarg("device"):
            reloaded_kwargs["device"] = "cpu"
        reloaded_kwargs.pop("model_kwargs", None)
        if _supports_sentence_transformer_kwarg("model_kwargs") and torch is not None:
            reloaded_kwargs["model_kwargs"] = {
                "torch_dtype": torch.float32,
                "low_cpu_mem_usage": False,
            }

        try:
            model = SentenceTransformer(model_name, **reloaded_kwargs)
        except TypeError:
            reloaded_kwargs.pop("model_kwargs", None)
            model = SentenceTransformer(model_name, **reloaded_kwargs)

        if device != "cpu":
            _move_model_to_device(model, device, logger)

        if _has_meta_tensors(model):
            raise RuntimeError("MODEL_UNAVAILABLE: embedding model tensors are not materialized")

    return model


class FAISSVectorStore:
    """Local FAISS-backed vector store with simple metadata filtering."""

    def __init__(self, config: Any = None) -> None:
        if faiss is None:  # pragma: no cover - import guard
            raise ImportError("faiss is not installed. Install dependency: faiss-cpu")
        if config is None:
            config = get_default_config()

        self.config = config
        self.collection_name = getattr(config, "collection_name", "tesla_finance")
        self.logger = logging.getLogger("tesla_rag.vector_store_faiss")

        self.index_path = getattr(
            config,
            "faiss_index_path",
            os.path.join(getattr(config, "output_dir", os.getcwd()), "faiss", "index.faiss"),
        )
        self.store_path = getattr(
            config,
            "faiss_store_path",
            os.path.join(getattr(config, "output_dir", os.getcwd()), "faiss", "store.json"),
        )
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

        self.model_name = str(getattr(config, "embedding_model", "all-MiniLM-L6-v2") or "all-MiniLM-L6-v2")
        requested_device = str(getattr(config, "embedding_device", "auto") or "auto")
        self.device = resolve_device(requested_device)
        self.model: Optional[SentenceTransformer] = None

        self.embedding_dim: int = int(getattr(config, "embedding_dim", 0) or 0)
        self.index: Any = None
        self.safe_mode = os.getenv("FAISS_SAFE_MODE", "true").strip().lower() == "true"

        self._documents: Dict[int, str] = {}
        self._metadatas: Dict[int, Dict[str, Any]] = {}
        self._embeddings: Dict[int, List[float]] = {}
        self._ext_to_int: Dict[str, int] = {}
        self._int_to_ext: Dict[int, str] = {}
        self._next_internal_id = 1

        self._load_or_initialize()

    def _ensure_model_loaded(self) -> None:
        if self.model is not None and not _has_meta_tensors(self.model):
            return

        self.model = _load_sentence_transformer(self.model_name, self.device, self.logger)
        self.device = _infer_model_device(self.model, self.device)
        self.logger.info("FAISS embeddings model ready on device '%s'", self.device)

    def _load_or_initialize(self) -> None:
        loaded = False
        if os.path.exists(self.index_path) and os.path.exists(self.store_path):
            try:
                self.index = faiss.read_index(self.index_path)
                self._load_store()
                self.embedding_dim = int(self.index.d)
                loaded = True
                self.logger.info("Loaded FAISS index from %s", self.index_path)
            except Exception as exc:
                self.logger.warning("Failed to load FAISS index, recreating store: %s", exc)

        if not loaded:
            self.embedding_dim = self.embedding_dim or self._resolve_embedding_dim()
            base_index = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIDMap2(base_index)
            self._persist()
            self.logger.info("Initialized new FAISS index (dim=%s)", self.embedding_dim)

    def _resolve_embedding_dim(self) -> int:
        self._ensure_model_loaded()
        if self.model is None:
            raise RuntimeError("MODEL_UNAVAILABLE: embeddings model not initialized")

        probe = self.model.encode(
            ["dimension probe"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if probe.ndim == 1:
            return int(probe.shape[0])
        return int(probe.shape[1])

    def _load_store(self) -> None:
        with open(self.store_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self._documents = {int(k): str(v) for k, v in (payload.get("documents") or {}).items()}
        self._metadatas = {int(k): dict(v or {}) for k, v in (payload.get("metadatas") or {}).items()}
        self._embeddings = {int(k): list(v or []) for k, v in (payload.get("embeddings") or {}).items()}
        self._ext_to_int = {str(k): int(v) for k, v in (payload.get("external_to_internal") or {}).items()}
        self._int_to_ext = {int(k): str(v) for k, v in (payload.get("internal_to_external") or {}).items()}
        self._next_internal_id = int(payload.get("next_internal_id") or 1)
        self.embedding_dim = int(payload.get("embedding_dim") or self.embedding_dim or 0)

    def _persist(self) -> None:
        faiss.write_index(self.index, self.index_path)
        payload = {
            "embedding_dim": self.embedding_dim,
            "documents": {str(k): v for k, v in self._documents.items()},
            "metadatas": {str(k): v for k, v in self._metadatas.items()},
            "embeddings": {str(k): v for k, v in self._embeddings.items()},
            "external_to_internal": self._ext_to_int,
            "internal_to_external": {str(k): v for k, v in self._int_to_ext.items()},
            "next_internal_id": self._next_internal_id,
        }
        with open(self.store_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)

    def _generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 100,
        _parallel: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        self._ensure_model_loaded()
        if self.model is None:
            raise RuntimeError("MODEL_UNAVAILABLE: embeddings model not initialized")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if embeddings.ndim == 1:
            embeddings = np.expand_dims(embeddings, axis=0)

        vectors = embeddings.astype(np.float32, copy=False)
        if vectors.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dim mismatch: got {vectors.shape[1]}, expected {self.embedding_dim}")
        return vectors

    def _next_available_internal_id(self) -> int:
        candidate = self._next_internal_id
        while candidate in self._documents:
            candidate += 1
        self._next_internal_id = candidate + 1
        return candidate

    def add_chunks(
        self,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
        batch_size: int = 100,
        parallel: bool = True,
    ) -> bool:
        if not chunks:
            return False
        if not (len(chunks) == len(metadatas) == len(ids)):
            self.logger.error("Input length mismatch for add_chunks")
            return False

        try:
            internal_ids: List[int] = []
            to_replace: List[int] = []
            normalized_metas: List[Dict[str, Any]] = []

            for raw_id, metadata in zip(ids, metadatas):
                external_id = str(raw_id)
                existing = self._ext_to_int.get(external_id)
                if existing is not None:
                    to_replace.append(existing)
                    internal_id = existing
                else:
                    internal_id = self._next_available_internal_id()

                internal_ids.append(internal_id)
                self._ext_to_int[external_id] = internal_id
                self._int_to_ext[internal_id] = external_id
                normalized_metas.append({k: self._normalize_metadata_value(v) for k, v in (metadata or {}).items()})

            if to_replace and self.index.ntotal > 0:
                remove_array = np.asarray(list(set(to_replace)), dtype=np.int64)
                self.index.remove_ids(remove_array)

            vectors = self._generate_embeddings(chunks, batch_size=batch_size, _parallel=parallel)
            id_array = np.asarray(internal_ids, dtype=np.int64)
            self.index.add_with_ids(vectors, id_array)

            for row_idx, (internal_id, text, metadata) in enumerate(zip(internal_ids, chunks, normalized_metas)):
                self._documents[internal_id] = text
                self._metadatas[internal_id] = metadata
                self._embeddings[internal_id] = vectors[row_idx].astype(np.float32, copy=False).tolist()

            self._persist()
            return True
        except Exception as exc:
            self.logger.error("Failed to add chunks to FAISS: %s", exc, exc_info=True)
            return False

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        include: Sequence[Literal["documents", "metadatas", "distances"]] = include_fields,
    ) -> Dict[str, Any]:
        if self.index is None or self.index.ntotal == 0:
            return {"query": query_text, "count": 0, "results": []}

        if self.safe_mode:
            return self._query_bruteforce(query_text=query_text, n_results=n_results, filters=filters, include=include)

        try:
            effective_filters = self._unwrap_filters(filters)
            query_vec = self._generate_embeddings([query_text], batch_size=1)
            candidate_count = max(int(n_results), 1) * 4
            distances, ids = self.index.search(query_vec, candidate_count)

            formatted_results: List[Dict[str, Any]] = []
            for raw_id, raw_score in zip(ids[0].tolist(), distances[0].tolist()):
                if raw_id == -1:
                    continue
                internal_id = int(raw_id)
                metadata = self._metadatas.get(internal_id, {})
                if not self._matches_filters(metadata, effective_filters):
                    continue

                formatted: Dict[str, Any] = {
                    "id": self._int_to_ext.get(internal_id, str(internal_id)),
                    "content": self._documents.get(internal_id, ""),
                    "metadata": metadata,
                    "score": float(raw_score),
                }
                if "distances" in include:
                    formatted["distance"] = float(1.0 - raw_score)
                formatted_results.append(formatted)
                if len(formatted_results) >= n_results:
                    break

            return {
                "query": query_text,
                "count": len(formatted_results),
                "results": formatted_results,
            }
        except Exception as exc:
            self.logger.error("FAISS query failed: %s", exc, exc_info=True)
            return {"query": query_text, "error": str(exc), "results": [], "count": 0}

    def _query_bruteforce(
        self,
        *,
        query_text: str,
        n_results: int,
        filters: Optional[Dict[str, Any]],
        include: Sequence[Literal["documents", "metadatas", "distances"]],
    ) -> Dict[str, Any]:
        if not self._embeddings:
            return {"query": query_text, "count": 0, "results": []}

        effective_filters = self._unwrap_filters(filters)
        query_vec = self._generate_embeddings([query_text], batch_size=1)[0]

        scored_rows: List[tuple[int, float]] = []
        for internal_id, emb in self._embeddings.items():
            metadata = self._metadatas.get(internal_id, {})
            if not self._matches_filters(metadata, effective_filters):
                continue
            score = float(np.dot(query_vec, np.asarray(emb, dtype=np.float32)))
            scored_rows.append((internal_id, score))

        scored_rows.sort(key=lambda item: item[1], reverse=True)
        top_rows = scored_rows[: max(int(n_results), 1)]

        formatted_results: List[Dict[str, Any]] = []
        for internal_id, score in top_rows:
            formatted: Dict[str, Any] = {
                "id": self._int_to_ext.get(internal_id, str(internal_id)),
                "content": self._documents.get(internal_id, ""),
                "metadata": self._metadatas.get(internal_id, {}),
                "score": score,
            }
            if "distances" in include:
                formatted["distance"] = float(1.0 - score)
            formatted_results.append(formatted)

        return {"query": query_text, "count": len(formatted_results), "results": formatted_results}

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: float = -1.0,
    ) -> List[Dict[str, Any]]:
        results = self.query(
            query_text=query,
            n_results=max(top_k, 1) * 4,
            filters=filters,
            include=include_fields,
        )
        return [row for row in results.get("results", []) if float(row.get("score", 0.0)) >= float(score_threshold)][
            :top_k
        ]

    def get_collection_stats(self) -> Dict[str, Any]:
        doc_types: Dict[str, int] = {}
        for meta in self._metadatas.values():
            dtype = str(meta.get("document_type") or meta.get("doc_type") or meta.get("chunk_type") or "unknown")
            doc_types[dtype] = doc_types.get(dtype, 0) + 1

        return {
            "name": self.collection_name,
            "backend": "faiss",
            "total_documents": len(self._documents),
            "embedding_dim": self.embedding_dim,
            "document_types": doc_types,
        }

    def count_documents(self) -> int:
        return len(self._documents)

    def optimize_collection(self) -> bool:
        # No-op: FAISS FlatIP does not require explicit optimization.
        return True

    def delete_by_ids(self, ids: List[str]) -> bool:
        internal_to_remove: List[int] = []
        for raw_id in ids:
            internal_id = self._ext_to_int.get(str(raw_id))
            if internal_id is not None:
                internal_to_remove.append(internal_id)

        if not internal_to_remove:
            return True

        try:
            remove_array = np.asarray(internal_to_remove, dtype=np.int64)
            if self.index.ntotal > 0:
                self.index.remove_ids(remove_array)

            for internal_id in internal_to_remove:
                external_id = self._int_to_ext.pop(internal_id, None)
                if external_id:
                    self._ext_to_int.pop(external_id, None)
                self._documents.pop(internal_id, None)
                self._metadatas.pop(internal_id, None)
                self._embeddings.pop(internal_id, None)

            self._persist()
            return True
        except Exception as exc:
            self.logger.error("Failed to delete FAISS ids: %s", exc, exc_info=True)
            return False

    @staticmethod
    def _normalize_metadata_value(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [item if isinstance(item, (str, int, float, bool)) else str(item) for item in value]
        return str(value)

    @staticmethod
    def _unwrap_filters(filters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not filters:
            return {}
        where = filters.get("where")
        if isinstance(where, dict):
            return where
        return dict(filters)

    @staticmethod
    def _matches_filters(metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        for field, expected in (filters or {}).items():
            if expected is None:
                continue
            actual = metadata.get(field)

            if isinstance(expected, dict):
                if "gte" in expected or "lte" in expected:
                    try:
                        actual_float = float(actual)
                    except (TypeError, ValueError):
                        return False
                    if "gte" in expected and actual_float < float(expected["gte"]):
                        return False
                    if "lte" in expected and actual_float > float(expected["lte"]):
                        return False
                    continue

                if "in" in expected:
                    allowed = expected.get("in") or []
                    if isinstance(actual, list):
                        if not any(item in allowed for item in actual):
                            return False
                    elif actual not in allowed:
                        return False
                    continue

            if isinstance(expected, (list, tuple, set)):
                if isinstance(actual, list):
                    if not any(item in expected for item in actual):
                        return False
                elif actual not in expected:
                    return False
                continue

            if actual != expected:
                return False

        return True


_VECTOR_STORE_SINGLETON: Optional[FAISSVectorStore] = None
_VECTOR_STORE_SINGLETON_LOCK = threading.Lock()


def initialize_vector_store(config: Any = None) -> FAISSVectorStore:
    return FAISSVectorStore(config=config)


def get_vector_store(config: Any = None) -> FAISSVectorStore:
    global _VECTOR_STORE_SINGLETON
    with _VECTOR_STORE_SINGLETON_LOCK:
        if _VECTOR_STORE_SINGLETON is None:
            _VECTOR_STORE_SINGLETON = initialize_vector_store(config=config)
        return _VECTOR_STORE_SINGLETON


def reset_vector_store_singleton() -> None:
    global _VECTOR_STORE_SINGLETON
    with _VECTOR_STORE_SINGLETON_LOCK:
        _VECTOR_STORE_SINGLETON = None


__all__ = [
    "FAISSVectorStore",
    "resolve_device",
    "initialize_vector_store",
    "get_vector_store",
    "reset_vector_store_singleton",
]

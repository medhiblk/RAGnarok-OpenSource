"""Factory loader for supported vector stores (public-core profile)."""

from __future__ import annotations

import logging
from typing import Any, Literal

from Config_And_Entry.config import get_default_config

logger = logging.getLogger("tesla_rag.vector_store_loader")

VectorStoreType = Literal["faiss"]


class VectorStoreLoader:
    def __init__(self, engine: VectorStoreType = "faiss", config: Any = None) -> None:
        self.engine = engine.lower()
        self.config = config or get_default_config()

    def load(self) -> Any:
        if self.engine == "faiss":
            logger.info("Loading FAISSVectorStore")
            from Vector_Storage.vector_store_faiss import get_vector_store

            return get_vector_store(self.config)

        raise ValueError(f"Unsupported vector store engine for public-core: {self.engine}")


__all__ = ["VectorStoreLoader", "VectorStoreType"]

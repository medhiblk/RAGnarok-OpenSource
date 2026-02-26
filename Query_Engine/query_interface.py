"""Backward-compatible exports for query orchestration.

Legacy code imports QueryEngine/QueryProcessor from this module.
The implementation now lives in src.tesla_rag.query_engine.
"""

from src.tesla_rag.query_engine import QueryEngine, QueryProcessor

__all__ = ["QueryEngine", "QueryProcessor"]

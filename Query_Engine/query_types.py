"""Backward-compatible query type exports.

Legacy modules import query dataclasses from this location.
Canonical definitions now live in src.tesla_rag.query_types.
"""

from src.tesla_rag.query_types import QueryInfo, QueryIntent, TimePeriod

__all__ = ["TimePeriod", "QueryIntent", "QueryInfo"]

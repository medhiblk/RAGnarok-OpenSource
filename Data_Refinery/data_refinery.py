import logging
import os
import re
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nlu_preprocessing.metric_mappings import METRIC_MAPPINGS
from src.core.truth import TruthStore, bulk_upsert as truth_bulk_upsert, upsert_metrics as truth_upsert_metrics

logger = logging.getLogger("tesla_rag.data_refinery")

VALUE_MULTIPLIERS = {
    "billion": 1e9,
    "billions": 1e9,
    "b": 1e9,
    "million": 1e6,
    "millions": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "thousands": 1e3,
    "k": 1e3,
}

CURRENCY_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
}

METRIC_REGEX = re.compile(
    r"(?P<metric>[A-Za-z][A-Za-z0-9%&/\-\s\(\)\.]{2,}?)\s*[:\-]\s*"
    r"(?P<value>[\$€£]?[\s]*[\d.,]+(?:\s?(?:million|millions|billion|billions|thousand|thousands|m|b|k))?(?:\s?%)?)",
    re.IGNORECASE,
)

INLINE_REGEX = re.compile(
    r"(?P<metric>[A-Za-z][A-Za-z0-9%&/\-\s\(\)\.]{2,})\s+(?:was|is|at|to|of|reached)\s+"
    r"(?P<value>[\$€£]?[\s]*[\d.,]+(?:\s?(?:million|millions|billion|billions|thousand|thousands|m|b|k))?(?:\s?%)?)",
    re.IGNORECASE,
)

TREND_TO_REGEX = re.compile(
    r"(?P<metric>[A-Za-z][A-Za-z0-9%&/\-\s\(\)\.]{2,}?)\s+"
    r"(?:increased|decreased|grew|declined|rose|fell|improved|reduced|expanded|contracted)"
    r"[\w\s,()%\-]{0,120}?\b(?:to|at|of)\s+"
    r"(?P<value>[\$€£]?[\s]*[\d.,]+(?:\s?(?:million|millions|billion|billions|thousand|thousands|m|b|k))?(?:\s?%)?)",
    re.IGNORECASE,
)

VALUE_TOKEN_REGEX = re.compile(
    r"[\$€£]?\s*\(?-?\d[\d,]*(?:\.\d+)?\)?\s*(?:million|millions|billion|billions|thousand|thousands|m|b|k)?\+?\s*%?",
    re.IGNORECASE,
)

_ALIASES_BY_LENGTH: Tuple[Tuple[str, str], ...] = tuple(
    sorted(METRIC_MAPPINGS.items(), key=lambda item: len(item[0]), reverse=True)
)
_ALIAS_REGEX_BY_NAME: Dict[str, re.Pattern[str]] = {
    alias: re.compile(rf"\b{re.escape(alias)}\b")
    for alias, _ in _ALIASES_BY_LENGTH
}
_ALIASES_BY_FIRST_TOKEN: Dict[str, Tuple[Tuple[str, str], ...]] = {}
_tmp_aliases_by_first_token: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
for alias, canonical in _ALIASES_BY_LENGTH:
    first_token = alias.split(" ", 1)[0].strip().lower()
    if first_token:
        _tmp_aliases_by_first_token[first_token].append((alias, canonical))
_ALIASES_BY_FIRST_TOKEN = {
    key: tuple(value) for key, value in _tmp_aliases_by_first_token.items()
}

MONETARY_METRIC_HINTS = (
    "revenue",
    "income",
    "profit",
    "cash",
    "asset",
    "liabilit",
    "equity",
    "debt",
    "ebitda",
    "capital_expenditures",
    "operating_cash_flow",
    "free_cash_flow",
)

UNITS_METRIC_HINTS = (
    "deliveries.",
    "production.",
)


def normalize_metric_name(name: str) -> str:
    lower = name.lower().strip()
    if not lower:
        return ""
    direct = METRIC_MAPPINGS.get(lower)
    if direct:
        return direct

    # Longest aliases first to reduce partial false matches.
    for alias, canonical in _ALIASES_BY_LENGTH:
        if _ALIAS_REGEX_BY_NAME[alias].search(lower):
            return canonical
    return ""


def _coerce_quarter(value: str) -> int:
    cleaned = value.strip().upper()
    if cleaned.startswith("Q"):
        cleaned = cleaned[1:]
    return int(cleaned)


@dataclass
class MetricRecord:
    chunk_id: str
    metric: str
    normalized_metric: str
    value: Optional[float]
    unit: str
    currency: Optional[str]
    raw_value: str
    raw_text: str
    confidence: float
    period_year: Optional[int]
    period_quarter: Optional[str]
    source: Optional[str]
    document_type: Optional[str]
    document_subtype: Optional[str]


class RefinedDataStore:
    """SQLite-backed storage for structured financial data."""

    def __init__(self, db_path: str, read_only: bool = False):
        self.db_path = db_path
        self.read_only = read_only
        missing_store = read_only and not os.path.exists(db_path)
        if missing_store:
            logger.warning("Structured database not found at %s", db_path)
        self._conn = self._connect(read_only)
        if not read_only:
            self._ensure_schema()
        self.truth_store = None if missing_store else TruthStore(db_path, read_only=read_only)

    def _connect(self, read_only: bool) -> sqlite3.Connection:
        if read_only:
            uri = f"file:{self.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_schema(self) -> None:
        with self.transaction() as cursor:
            cursor.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS refined_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT,
                    document_type TEXT,
                    document_subtype TEXT,
                    chunk_type TEXT,
                    model_used TEXT,
                    period_year INTEGER,
                    period_quarter TEXT,
                    raw_text TEXT,
                    created_at TEXT NOT NULL
                );

                """
            )

    @contextmanager
    def transaction(self):
        cursor = self._conn.cursor()
        try:
            yield cursor
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            cursor.close()

    def upsert_chunk(self, chunk_id: str, metadata: Dict[str, Any], text: str) -> None:
        if self.read_only:
            raise RuntimeError("Cannot upsert chunk in read-only mode")
        self.upsert_chunks_batch([(chunk_id, metadata, text)])

    def upsert_chunks_batch(self, chunks: Sequence[Tuple[str, Dict[str, Any], str]]) -> int:
        if self.read_only:
            raise RuntimeError("Cannot upsert chunks in read-only mode")
        if not chunks:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        payloads = [self._prepare_chunk_row(chunk_id, metadata, text, now_iso) for chunk_id, metadata, text in chunks]

        with self.transaction() as cursor:
            cursor.executemany(
                """
                INSERT INTO refined_chunks (
                    chunk_id, source, document_type, document_subtype,
                    chunk_type, model_used, period_year, period_quarter,
                    raw_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    source=excluded.source,
                    document_type=excluded.document_type,
                    document_subtype=excluded.document_subtype,
                    chunk_type=excluded.chunk_type,
                    model_used=excluded.model_used,
                    period_year=excluded.period_year,
                    period_quarter=excluded.period_quarter,
                    raw_text=excluded.raw_text,
                    created_at=excluded.created_at
                """,
                payloads,
            )
        return len(payloads)

    @staticmethod
    def _prepare_chunk_row(
        chunk_id: str,
        metadata: Dict[str, Any],
        text: str,
        now_iso: str,
    ) -> Tuple[Any, ...]:
        trimmed = text.strip()
        if len(trimmed) > 5000:
            trimmed = trimmed[:5000]
        return (
            chunk_id,
            metadata.get("source"),
            metadata.get("document_type"),
            metadata.get("document_subtype"),
            metadata.get("chunk_type"),
            metadata.get("model_used"),
            metadata.get("year"),
            metadata.get("quarter"),
            trimmed,
            now_iso,
        )

    def store_metrics(self, records: Iterable[MetricRecord]) -> int:
        return self.store_metrics_batch(list(records))

    def store_metrics_batch(self, records: Sequence[MetricRecord], chunk_size: int = 500) -> int:
        if self.read_only:
            raise RuntimeError("Cannot store metrics in read-only mode")
        if not self.truth_store:
            logger.warning("Truth store unavailable; metrics not persisted.")
            return 0

        payloads: List[Dict[str, Any]] = []
        for record in records:
            payloads.append(
                {
                    "ticker": "TSLA",
                    "metric": record.normalized_metric,
                    "value": record.value,
                    "unit": record.unit,
                    "currency": record.currency,
                    "year": record.period_year,
                    "quarter": record.period_quarter,
                    "raw_text": record.raw_text,
                    "segment": record.document_subtype,
                    "source_doc": record.source,
                    "source_type": record.document_type,
                    "source_page": None,
                    "source_chunk_id": record.chunk_id,
                    "confidence": record.confidence,
                }
            )

        if not payloads:
            return 0

        return truth_bulk_upsert(self.truth_store, payloads, chunk_size=max(int(chunk_size), 1))

    def fetch_metrics(
        self,
        metrics: Iterable[str],
        years: Optional[Iterable[int]] = None,
        quarters: Optional[Iterable[str]] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        metric_list = [normalize_metric_name(m) for m in metrics]
        metric_list = [m for m in metric_list if m]
        if not metric_list:
            return []

        if not self.truth_store:
            logger.warning("Truth store unavailable; fetch_metrics returning empty result.")
            return []

        period_filters: Optional[List[str]] = None
        if years and quarters:
            year_list = [int(y) for y in years if y is not None]
            quarter_list = [str(q).upper() for q in quarters if q]
            period_filters = [f"{year}-Q{_coerce_quarter(q)}" for year in year_list for q in quarter_list]

        truth_rows = self.truth_store.query_metrics(
            metrics=metric_list,
            ticker="TSLA",
            periods=period_filters,
            segment=None,
            limit=limit,
        )

        formatted = [self._format_truth_row(row) for row in truth_rows]

        if years:
            years_set = {int(y) for y in years if y is not None}
            formatted = [row for row in formatted if row.get("period_year") in years_set]
        if quarters:
            quarters_set = {str(q).upper() for q in quarters if q}
            formatted = [row for row in formatted if (row.get("period_quarter") or "").upper() in quarters_set]

        return formatted

    def close(self) -> None:
        if self._conn:
            self._conn.close()
        if hasattr(self, "truth_store") and self.truth_store:
            self.truth_store.close()

    def _format_truth_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        period = row.get("period") or ""
        period_year: Optional[int] = None
        period_quarter: Optional[str] = None
        if "-Q" in period:
            year_part, quarter_part = period.split("-Q", 1)
            try:
                period_year = int(year_part)
            except ValueError:
                period_year = None
            period_quarter = f"Q{quarter_part}" if quarter_part else None
        elif period.isdigit():
            period_year = int(period)

        return {
            "chunk_id": row.get("source_chunk_id"),
            "metric": row.get("metric"),
            "normalized_metric": row.get("metric"),
            "value": row.get("value"),
            "unit": row.get("unit"),
            "currency": row.get("currency"),
            "raw_value": row.get("raw_text") or row.get("value"),
            "raw_text": row.get("raw_text") or "",
            "confidence": row.get("confidence"),
            "period_year": period_year,
            "period_quarter": period_quarter,
            "source": row.get("source_doc"),
            "document_type": row.get("source_type"),
            "document_subtype": row.get("segment"),
            "period": period,
        }


class DataRefinery:
    """Transforms extracted chunks into structured entries and stores them."""

    def __init__(self, store: RefinedDataStore, default_currency: str = "USD"):
        self.store = store
        self.default_currency = default_currency

    @classmethod
    def from_config(cls, config: Any) -> "DataRefinery":
        store = RefinedDataStore(getattr(config, "structured_db_path"))
        currency = getattr(config, "preferred_currency", "USD")
        return cls(store, currency)

    def process_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        prepared_chunks: List[Tuple[str, Dict[str, Any], str]] = []
        all_records: List[MetricRecord] = []
        structured_metrics_payloads: List[Tuple[List[Dict[str, Any]], Dict[str, Any], str]] = []

        for chunk in chunks:
            try:
                prepared = self._prepare_chunk(chunk)
                if prepared is None:
                    continue
                chunk_id, metadata, text = prepared
                prepared_chunks.append((chunk_id, metadata, text))

                table_records = self._extract_metrics_from_table_chunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=metadata,
                )
                regex_records = self._extract_metrics(chunk_id, text, metadata)
                all_records.extend(table_records)
                all_records.extend(regex_records)

                structured_metrics = metadata.get("metrics_structured")
                if structured_metrics:
                    structured_metrics_payloads.append((structured_metrics, metadata, chunk_id))
            except Exception as exc:
                chunk_id = chunk.get("chunk_id") if isinstance(chunk, dict) else "unknown"
                logger.error("Failed to refine chunk %s: %s", chunk_id, exc, exc_info=True)

        if prepared_chunks:
            self.store.upsert_chunks_batch(prepared_chunks)
        if all_records:
            inserted = self.store.store_metrics_batch(all_records)
            if inserted:
                logger.debug("Stored %d metrics from %d chunks", inserted, len(prepared_chunks))
        for structured_metrics, metadata, chunk_id in structured_metrics_payloads:
            self._store_structured_metrics(structured_metrics, metadata, chunk_id)

    def process_chunk(self, chunk: Dict[str, Any]) -> None:
        self.process_chunks([chunk])

    def _prepare_chunk(self, chunk: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any], str]]:
        chunk_id = chunk.get("chunk_id")
        metadata = dict(chunk.get("metadata", {}))
        text = chunk.get("chunk_text", "")

        if not chunk_id or not text.strip():
            return None

        inferred_year, inferred_quarter = self._infer_period_from_metadata(metadata, text)
        if metadata.get("year") is None and inferred_year is not None:
            metadata["year"] = inferred_year
        if metadata.get("quarter") is None and inferred_quarter is not None:
            metadata["quarter"] = inferred_quarter
        metadata.setdefault("source_chunk_id", chunk_id)

        return str(chunk_id), metadata, str(text)

    def _store_structured_metrics(
        self,
        metrics: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        chunk_id: Optional[str] = None,
    ) -> None:
        if not self.store.truth_store:
            logger.warning("Truth store unavailable; cannot store structured metrics from metadata.")
            return

        payloads: List[Dict[str, Any]] = []

        for item in metrics:
            metric_name_raw = item.get("metric") or item.get("name")
            normalized_name = normalize_metric_name(str(metric_name_raw or ""))
            if not normalized_name:
                continue

            value, unit, currency = self._interpret_structured_value(
                item.get("value"),
                item.get("unit"),
                item.get("currency"),
            )
            if value is None:
                continue

            period_label = self._normalize_period(item.get("period"), metadata)
            if period_label is None:
                continue

            confidence_raw = item.get("confidence", 0.9)
            try:
                confidence = float(confidence_raw)
            except (TypeError, ValueError):
                confidence = 0.9
            confidence = max(0.0, min(1.0, confidence))

            payloads.append(
                {
                    "ticker": "TSLA",
                    "metric": normalized_name,
                    "value": value,
                    "unit": unit,
                    "currency": currency,
                    "period": period_label,
                    "raw_text": item.get("raw_text") or str(item.get("value")),
                    "segment": metadata.get("document_subtype") or "",
                    "source_doc": metadata.get("source"),
                    "source_type": metadata.get("document_type"),
                    "source_page": metadata.get("image_index"),
                    "source_chunk_id": chunk_id or metadata.get("source_chunk_id"),
                    "confidence": confidence,
                }
            )

        if payloads:
            truth_upsert_metrics(self.store.truth_store, payloads)

    def _extract_metrics_from_table_chunk(
        self,
        *,
        chunk_id: str,
        text: str,
        metadata: Dict[str, Any],
    ) -> List[MetricRecord]:
        chunk_type = str(metadata.get("chunk_type") or metadata.get("type") or "").strip().lower()
        table_type = str(metadata.get("table_type") or "").strip().lower()
        if chunk_type != "table" and not table_type:
            return []

        try:
            import pandas as pd  # type: ignore
        except Exception:
            return []

        try:
            from Financial_Utilities.table_processors import TableProcessorFactory
        except Exception:
            return []

        table_df = self._table_text_to_dataframe(text)
        if table_df is None or table_df.empty or len(table_df.columns) < 2:
            return []

        table_payload: Dict[str, Any] = {"dataframe": table_df}
        resolved_table_type = table_type or TableProcessorFactory.identify_table_type(table_payload)
        processor = TableProcessorFactory.create(resolved_table_type)
        try:
            extracted = processor.extract(table_payload)
        except Exception as exc:
            logger.debug("TableProcessorFactory extraction failed for chunk %s: %s", chunk_id, exc)
            return []

        base_year, base_quarter = self._infer_period_from_metadata(metadata, text)
        records: List[MetricRecord] = []
        for period_label, metric_map in extracted.items():
            if not isinstance(metric_map, dict):
                continue

            year, quarter = self._extract_year_quarter(str(period_label))
            period_year, period_quarter = self._validate_period_candidate(
                metadata_period=(base_year, base_quarter),
                content_period=(year, quarter),
            )

            for metric_name, raw_value in metric_map.items():
                normalized = normalize_metric_name(str(metric_name))
                if not normalized:
                    continue
                if raw_value is None:
                    continue

                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    continue

                unit = "percent" if self._is_percent_metric(normalized) else "absolute"
                currency = None if unit == "percent" else self.default_currency
                value, unit, currency = self._coerce_metric_semantics(
                    normalized_metric=normalized,
                    value=value,
                    unit=unit,
                    currency=currency,
                )
                if value is None:
                    continue

                records.append(
                    MetricRecord(
                        chunk_id=chunk_id,
                        metric=str(metric_name),
                        normalized_metric=normalized,
                        value=value,
                        unit=unit,
                        currency=currency,
                        raw_value=str(raw_value),
                        raw_text=f"{metric_name}: {raw_value}",
                        confidence=0.88,
                        period_year=period_year,
                        period_quarter=period_quarter,
                        source=metadata.get("source"),
                        document_type=metadata.get("document_type"),
                        document_subtype=metadata.get("document_subtype"),
                    )
                )
        return records

    @staticmethod
    def _table_text_to_dataframe(text: str) -> Optional[Any]:
        try:
            import pandas as pd  # type: ignore
        except Exception:
            return None

        content = (text or "").strip()
        if not content:
            return None
        try:
            return pd.read_fwf(StringIO(content))
        except Exception:
            return None

    def _interpret_structured_value(
        self,
        value: Any,
        unit: Optional[str],
        currency: Optional[str],
    ) -> Tuple[Optional[float], str, Optional[str]]:
        if isinstance(value, (int, float)):
            numeric = float(value)
        elif isinstance(value, str):
            numeric, inferred_unit, inferred_currency = self._parse_value(value)
            if unit is None:
                unit = inferred_unit
            if currency is None:
                currency = inferred_currency
        else:
            return None, "absolute", currency

        if numeric is None:
            return None, "absolute", currency

        unit_clean = (unit or "").strip().lower()
        if unit_clean in {"percent", "%"}:
            return numeric, "percent", None

        # Truth normalizer expects absolute currency values and converts them to USD_M.
        multiplier = 1.0
        if unit_clean in {"usd_b", "usd_billion", "billion usd", "usd (billion)", "billion", "billions", "b"}:
            multiplier = 1e9
        elif unit_clean in {"usd_m", "million usd", "usd million", "million", "millions", "m"}:
            multiplier = 1e6
        elif unit_clean in {"usd_k", "thousand usd", "usd thousand", "thousand", "thousands", "k"}:
            multiplier = 1e3
        elif unit_clean in {"usd", "dollar", "dollars", "absolute", ""}:
            multiplier = 1.0

        numeric *= multiplier
        currency_code = (currency or self.default_currency).upper()
        return numeric, "absolute", currency_code

    def _normalize_period(self, period: Optional[str], metadata: Dict[str, Any]) -> Optional[str]:
        if period:
            year, quarter = self._extract_year_quarter(str(period))
            if year is not None:
                return f"{year}-Q{quarter}" if quarter else str(year)

        year, quarter = self._infer_period_from_metadata(metadata)
        if year is None:
            return None
        return f"{year}-Q{quarter}" if quarter else str(year)

    def _infer_period_from_metadata(
        self,
        metadata: Dict[str, Any],
        text: str = "",
    ) -> Tuple[Optional[int], Optional[str]]:
        # Candidate periods from multiple sources.
        source_period = self._extract_year_quarter(str(metadata.get("source") or ""))
        source_doc_period = self._extract_year_quarter(str(metadata.get("source_doc") or ""))
        subtype_period = self._extract_year_quarter(str(metadata.get("document_subtype") or ""))
        text_period = self._extract_year_quarter(text[:2000] if text else "")

        meta_year: Optional[int] = None
        meta_quarter: Optional[str] = None
        raw_year = metadata.get("year")
        if raw_year is not None:
            try:
                meta_year = int(str(raw_year).strip())
            except ValueError:
                meta_year = None

        raw_quarter = metadata.get("quarter")
        if raw_quarter:
            q = str(raw_quarter).strip().upper()
            match = re.search(r"Q([1-4])", q)
            if match:
                meta_quarter = f"Q{match.group(1)}"

        metadata_period = (meta_year, meta_quarter)
        source_candidate = source_period if source_period[0] is not None else source_doc_period
        resolved_year, resolved_quarter = self._validate_period_candidate(
            metadata_period=metadata_period,
            content_period=text_period,
            source_period=source_candidate,
        )
        if resolved_year is not None:
            return resolved_year, resolved_quarter

        # Fall back to subtype hints or any available year.
        for year, _quarter in (subtype_period, text_period, source_period, source_doc_period, metadata_period):
            if year is not None:
                return year, None

        return None, None

    @staticmethod
    def _validate_period_candidate(
        *,
        metadata_period: Tuple[Optional[int], Optional[str]],
        content_period: Tuple[Optional[int], Optional[str]],
        source_period: Tuple[Optional[int], Optional[str]] = (None, None),
    ) -> Tuple[Optional[int], Optional[str]]:
        # Prefer explicit metadata when present.
        meta_year, meta_quarter = metadata_period
        if meta_year is not None and meta_quarter is not None:
            return meta_year, meta_quarter

        source_year, source_quarter = source_period
        content_year, content_quarter = content_period

        # If filename/source conflicts with content, trust content.
        if (
            source_year is not None
            and source_quarter is not None
            and content_year is not None
            and content_quarter is not None
            and (source_year != content_year or source_quarter != content_quarter)
        ):
            return content_year, content_quarter

        # Then prefer content quarter/year over source-derived values.
        if content_year is not None and content_quarter is not None:
            return content_year, content_quarter
        if source_year is not None and source_quarter is not None:
            return source_year, source_quarter

        # If we only have year-level data, prefer metadata year, then content, then source.
        if meta_year is not None:
            return meta_year, None
        if content_year is not None:
            return content_year, None
        if source_year is not None:
            return source_year, None

        return None, None

    @staticmethod
    def _extract_year_quarter(text: str) -> Tuple[Optional[int], Optional[str]]:
        qy_match = re.search(r"\bQ([1-4])[\s\-_]?(20\d{2})\b", text, re.IGNORECASE)
        if qy_match:
            return int(qy_match.group(2)), f"Q{qy_match.group(1)}"

        yq_match = re.search(r"\b(20\d{2})[\s\-_]?Q([1-4])\b", text, re.IGNORECASE)
        if yq_match:
            return int(yq_match.group(1)), f"Q{yq_match.group(2)}"

        year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match:
            return int(year_match.group(1)), None

        return None, None

    def _extract_metrics(
        self,
        chunk_id: str,
        text: str,
        metadata: Dict[str, Any],
    ) -> List[MetricRecord]:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        period_year, period_quarter = self._infer_period_from_metadata(metadata, text)
        records: List[MetricRecord] = []
        seen_keys = set()

        for line in lines:
            # Fast prefilter: skip expensive regex work for lines without numeric content.
            if not any(ch.isdigit() for ch in line):
                continue

            matches = list(METRIC_REGEX.finditer(line))
            if not matches:
                matches = list(INLINE_REGEX.finditer(line))
            if not matches:
                matches = list(TREND_TO_REGEX.finditer(line))

            extracted_pairs: List[Tuple[str, str]] = []
            for match in matches:
                metric_name = match.group("metric").strip()
                value_token = match.group("value").strip()
                extracted_pairs.append((metric_name, value_token))

            # Fallback for table-like lines: metric alias + nearest numeric token.
            if not extracted_pairs:
                extracted_pairs.extend(self._extract_alias_value_pairs(line))

            for metric_name, value_token in extracted_pairs:
                normalized = normalize_metric_name(metric_name)
                if not normalized:
                    continue

                value, unit, currency = self._parse_value(value_token)
                if value is None:
                    continue

                value, unit, currency = self._coerce_metric_semantics(
                    normalized_metric=normalized,
                    value=value,
                    unit=unit,
                    currency=currency,
                )
                if value is None:
                    continue

                dedupe_key = (
                    normalized,
                    period_year,
                    period_quarter,
                    round(float(value), 8),
                    unit,
                    currency or "",
                    metadata.get("source"),
                )
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)

                confidence = 0.62
                if unit == "percent":
                    confidence += 0.08
                if currency:
                    confidence += 0.08
                if normalized != metric_name.lower():
                    confidence += 0.05
                confidence = min(confidence, 0.95)

                records.append(
                    MetricRecord(
                        chunk_id=chunk_id,
                        metric=metric_name,
                        normalized_metric=normalized,
                        value=value,
                        unit=unit,
                        currency=currency,
                        raw_value=value_token,
                        raw_text=line,
                        confidence=confidence,
                        period_year=period_year,
                        period_quarter=period_quarter,
                        source=metadata.get("source"),
                        document_type=metadata.get("document_type"),
                        document_subtype=metadata.get("document_subtype"),
                    )
                )
        return records

    def _extract_alias_value_pairs(self, line: str) -> List[Tuple[str, str]]:
        lowered = line.lower()
        if not any(ch.isdigit() for ch in lowered):
            return []

        numeric_candidates = [m.group(0).strip() for m in VALUE_TOKEN_REGEX.finditer(line)]
        if not numeric_candidates:
            return []

        extracted: List[Tuple[str, str]] = []
        used_metrics = set()
        tokens_in_line: Set[str] = set(re.findall(r"[a-z0-9_]+", lowered))
        candidate_aliases: List[Tuple[str, str]] = []
        seen_aliases: Set[str] = set()

        for token in tokens_in_line:
            for alias, canonical in _ALIASES_BY_FIRST_TOKEN.get(token, ()):
                if alias in seen_aliases:
                    continue
                seen_aliases.add(alias)
                candidate_aliases.append((alias, canonical))

        # Preserve longest-first behavior for semantic compatibility.
        candidate_aliases.sort(key=lambda item: len(item[0]), reverse=True)

        for alias, canonical in candidate_aliases:
            if canonical in used_metrics:
                continue
            alias_match = _ALIAS_REGEX_BY_NAME[alias].search(lowered)
            if not alias_match:
                continue

            expected_percent = self._is_percent_metric(canonical)
            expected_monetary = self._is_monetary_metric(canonical)

            value_token = self._pick_best_value_token(
                numeric_candidates=numeric_candidates,
                expected_percent=expected_percent,
                expected_monetary=expected_monetary,
            )
            if not value_token:
                continue
            extracted.append((alias, value_token))
            used_metrics.add(canonical)

        return extracted

    @staticmethod
    def _pick_best_value_token(
        *,
        numeric_candidates: List[str],
        expected_percent: bool,
        expected_monetary: bool,
    ) -> Optional[str]:
        if not numeric_candidates:
            return None

        cleaned = [token.strip() for token in numeric_candidates if token and token.strip()]
        if not cleaned:
            return None

        percent_tokens = [token for token in cleaned if "%" in token]
        monetary_tokens = [
            token
            for token in cleaned
            if any(symbol in token for symbol in CURRENCY_SYMBOLS) or re.search(r"(billion|million|thousand|\bb\b|\bm\b|\bk\b)", token, re.IGNORECASE)
        ]

        # Table-like rows frequently have historical columns then current period at end.
        if len(cleaned) >= 3:
            if expected_percent and percent_tokens:
                return percent_tokens[-1]
            if expected_monetary and monetary_tokens:
                return monetary_tokens[-1]
            if expected_monetary:
                return cleaned[-1]
            return cleaned[-1]

        if expected_percent and percent_tokens:
            return percent_tokens[0]
        if expected_monetary:
            if monetary_tokens:
                return monetary_tokens[0]
            # Avoid tagging lone non-monetary numbers as revenue/profit.
            return None
        return cleaned[0]

    @staticmethod
    def _is_percent_metric(metric: str) -> bool:
        lower = metric.lower()
        return "margin" in lower or "ratio" in lower or lower.startswith("return_on_")

    @staticmethod
    def _is_monetary_metric(metric: str) -> bool:
        lower = metric.lower()
        if any(lower.startswith(prefix) for prefix in UNITS_METRIC_HINTS):
            return False
        return any(hint in lower for hint in MONETARY_METRIC_HINTS)

    def _coerce_metric_semantics(
        self,
        *,
        normalized_metric: str,
        value: Optional[float],
        unit: str,
        currency: Optional[str],
    ) -> Tuple[Optional[float], str, Optional[str]]:
        if value is None:
            return None, unit, currency

        metric_lower = normalized_metric.lower()
        if metric_lower.startswith(UNITS_METRIC_HINTS):
            return value, "units", None
        if self._is_percent_metric(metric_lower):
            # Keep explicit percent when present; don't invent percent otherwise.
            return value, unit, None if unit == "percent" else currency
        if self._is_monetary_metric(metric_lower):
            return value, unit, currency or self.default_currency
        return value, unit, currency

    def _parse_value(self, value_token: str) -> Tuple[Optional[float], str, Optional[str]]:
        token = value_token.replace(",", "").strip()
        token = token.rstrip(".,;:").strip()
        token = token.replace("+", "").strip()
        is_negative_parentheses = token.startswith("(") and token.endswith(")")
        if is_negative_parentheses:
            token = token[1:-1].strip()
        currency = None
        for symbol, code in CURRENCY_SYMBOLS.items():
            if symbol in token:
                currency = code
                token = token.replace(symbol, "").strip()
                break

        unit = "absolute"
        multiplier = 1.0
        lower = token.lower()
        for suffix, value in VALUE_MULTIPLIERS.items():
            if lower.endswith(suffix):
                multiplier = value
                token = lower[: -len(suffix)].strip()
                break
        if token.endswith("%"):
            unit = "percent"
            token = token[:-1].strip()
            currency = None

        try:
            # Avoid false positives where the captured "value" is actually a year.
            if re.fullmatch(r"\d{4}", token):
                year_candidate = int(token)
                if 1900 <= year_candidate <= 2100 and multiplier == 1.0:
                    return None, unit, currency
            value = float(token) * multiplier
            if is_negative_parentheses:
                value = -value
        except ValueError:
            return None, unit, currency
        return value, unit, currency

    def close(self) -> None:
        self.store.close()

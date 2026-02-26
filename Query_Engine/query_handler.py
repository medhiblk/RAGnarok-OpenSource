# Query_Engine/query_handler.py

from typing import List, Dict, Any, Optional, Tuple
from Query_Engine.query_types import QueryInfo
import langdetect

class QueryHandler:
    def __init__(self, llm_client, chart_generator=None, config=None):
        self.llm = llm_client
        self.chart_generator = chart_generator
        self.config = config

    def detect_language(self, text: str) -> str:
        try:
            return langdetect.detect(text)
        except Exception:
            return "en"  # Fallback to English

    def handle(
        self,
        user_query: str,
        docs: List[Dict[str, Any]],
        query_info: Optional[QueryInfo] = None,
    ) -> Dict[str, Any]:
        """
        Route the query to the appropriate handler based on the intent.
        """
        intent = query_info.intent.intent_type if query_info else "general_information"
        handler_map = {
            "metric_value": self._handle_metric,
            "trend_analysis": self._handle_trend,
            "comparison": self._handle_comparison,
            "ratio_analysis": self._handle_ratio,
            "vehicle_metrics": self._handle_vehicle,
            "capabilities": self._handle_capabilities,
            "general_information": self._handle_general,
        }
        handler = handler_map.get(intent, self._handle_general)
        return handler(user_query, docs, query_info)

    # region ────── INTENT HANDLERS ──────
    def _handle_metric(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo, intent_override="Metric Value")

    def _handle_trend(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo, intent_override="Trend Analysis")

    def _handle_comparison(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo, intent_override="Comparison")

    def _handle_ratio(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo, intent_override="Ratio Analysis")

    def _handle_vehicle(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo, intent_override="Vehicle Metrics")

    def _handle_general(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        return self._generic_llm_response(query, docs, qinfo)

    def _handle_capabilities(self, query: str, docs: List[Dict], qinfo: Optional[QueryInfo]) -> Dict[str, Any]:
        """Return a deterministic description of the project data coverage."""
        lang = self.detect_language(query)
        config = getattr(self, "config", None)
        input_dir = getattr(config, "input_dir", "local dataset") if config else "local dataset"
        collection = getattr(config, "collection_name", "tesla_finance") if config else "tesla_finance"
        reports_dir = getattr(config, "reports_dir", None)

        if lang.startswith("fr"):
            segments = [
                "J'analyse les documents financiers de Tesla indexés dans ce projet.",
                f"Le vector store Qdrant utilise la collection `{collection}`.",
                f"Les fichiers proviennent principalement du dossier `{input_dir}`.",
            ]
            if reports_dir:
                segments.append(f"Les rapports structurés générés sont sauvegardés dans `{reports_dir}`.")
            response = "\n".join(segments) + "\nSi tu as besoin d'autres données, il faudra d'abord les ingérer."
        else:
            segments = [
                "I analyse the Tesla financial documents that were indexed for this project.",
                f"The Qdrant vector store relies on the `{collection}` collection.",
                f"Source files are primarily ingested from `{input_dir}`.",
            ]
            if reports_dir:
                segments.append(f"Structured outputs are saved under `{reports_dir}`.")
            response = " ".join(segments) + " If you need additional material, make sure it is ingested first."

        return {
            "response": response,
            "query": query,
            "intent": "capabilities",
            "metrics": [],
            "periods": [],
            "sources": [
                f"Qdrant collection: {collection}",
                f"Input directory: {input_dir}",
            ],
            "metrics_data": {},
            "metrics_details": {},
        }
    # endregion


    # region ────── CORE LLM RESPONSE ──────

    def _generic_llm_response(
        self,
        user_query: str,
        docs: List[Dict],
        query_info: Optional[QueryInfo],
        intent_override: Optional[str] = None
    ) -> Dict[str, Any]:
        metrics_simple, metrics_details = self._collect_structured_metrics(docs)
        top_docs = sorted(
            docs,
            key=lambda x: (x.get("rerank_score", x.get("hybrid_score", x.get("score", 0))) or 0),
            reverse=True,
        )[:5]
        context, evidence = self._build_evidence_context(top_docs)

        if not context.strip():
            return {
                "response": "⚠️ No relevant document found to answer this query.",
                "sources": [],
                "query": user_query,
            }

        lang = self.detect_language(user_query)
        is_fr = lang.startswith("fr")
        intent_desc = intent_override or (query_info.intent.description if query_info else "analyse financière")
        metric_str = ", ".join(query_info.metrics) if query_info and query_info.metrics else "N/A"
        period_str = ", ".join([p.formatted for p in query_info.time_periods]) if query_info else ("non précisé" if is_fr else "unspecified")

        # 🌐 Prompt dynamique
        if is_fr:
            prompt = f"""Tu es un analyste financier expert de Tesla.

Ta mission est de répondre à la question suivante de manière claire, chiffrée et professionnelle :

🔎 Question : {user_query}
🧠 Intention : {intent_desc}
📊 Métriques : {metric_str}
📅 Période(s) : {period_str}

Voici les extraits des documents financiers :
{context}

Réponds en français, de façon synthétique (6 phrases max).
Ajoute des citations courtes comme [S1], [S2] pour chaque chiffre important.
Si l'information est absente, dis-le clairement."""
        else:
            prompt = f"""You are a financial analyst specialized in Tesla.

Your mission is to answer the following query clearly, with numbers and professionalism:

🔎 Question: {user_query}
🧠 Intent: {intent_desc}
📊 Metrics: {metric_str}
📅 Period(s): {period_str}

Here are the document excerpts:
{context}

Reply concisely in English (maximum 6 sentences).
Use short evidence tags like [S1], [S2] when you mention numbers.
If information is missing, say so clearly."""

        try:
            result = (
                self.llm.generate(prompt)
                if hasattr(self.llm, "generate")
                else self.llm.simple_completion(prompt)
            )
            text = result.get("text") or result.get("response") or str(result)
        except Exception as e:
            text = f"❌ LLM error: {e}"

        return {
            "response": text.strip(),
            "query": user_query,
            "intent": query_info.intent.intent_type if query_info else "unknown",
            "metrics": query_info.metrics if query_info else [],
            "periods": [p.formatted for p in query_info.time_periods] if query_info else [],
            "sources": [doc.get("metadata", {}).get("source") for doc in top_docs],
            "metrics_data": metrics_simple,
            "metrics_details": metrics_details,
            "evidence": evidence,
        }

    # endregion

    def _collect_structured_metrics(
        self, docs: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        metrics_simple: Dict[str, Dict[str, Any]] = {}
        metrics_details: Dict[str, Dict[str, Any]] = {}
        for doc in docs:
            metadata = doc.get("metadata", {})
            payload = metadata.get("structured_payload")
            if not payload:
                continue
            period = payload.get("period") or "unspecified"
            metric_name = payload.get("metric") or payload.get("raw_metric")
            if not metric_name:
                continue

            value_numeric = payload.get("value")
            value_display = payload.get("value_display")

            metrics_simple.setdefault(period, {})[metric_name] = (
                value_numeric if value_numeric is not None else value_display
            )
            metrics_details.setdefault(period, {})[metric_name] = {
                "value": value_numeric,
                "display": value_display,
                "unit": payload.get("unit"),
                "currency": payload.get("currency"),
                "source": payload.get("source"),
                "raw_text": payload.get("raw_text"),
            }
        return metrics_simple, metrics_details

    def _build_evidence_context(
        self, docs: List[Dict[str, Any]]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        blocks: List[str] = []
        evidence: List[Dict[str, Any]] = []

        for idx, doc in enumerate(docs, start=1):
            content = (doc.get("content") or "").strip()
            if not content:
                continue
            source = (doc.get("metadata", {}) or {}).get("source") or "unknown"
            block_id = f"S{idx}"
            evidence.append({"id": block_id, "source": source})
            blocks.append(f"[{block_id}] Source={source}\n{content}")

        return "\n\n---\n\n".join(blocks), evidence

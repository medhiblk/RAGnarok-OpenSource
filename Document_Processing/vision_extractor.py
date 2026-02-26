"""Utility module for extracting structured information from PDF slides using vision-capable LLMs."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from Config_And_Entry.llm_interface import LLMInterface
from Document_Processing.prompt_selector import get_prompt_by_type

logger = logging.getLogger("tesla_rag.vision_extractor")


@dataclass
class VisionMetrics:
    metric: str
    value: Optional[float]
    unit: Optional[str]
    currency: Optional[str]
    period: Optional[str]
    raw_text: Optional[str]


@dataclass
class VisionChunk:
    chunk_id: str
    chunk_text: str
    metadata: Dict[str, Any]
    metrics: List[VisionMetrics]


class VisionExtractor:
    """Wraps a vision-enabled LLM client to turn slide images into structured chunks + metrics."""

    def __init__(self, llm_client: LLMInterface):
        self.llm_client = llm_client

    def process_image(self, image_path: str, base_metadata: Dict[str, Any]) -> Optional[VisionChunk]:
        prompt = get_prompt_by_type(image_path)
        try:
            response = self.llm_client.analyze_slide_with_vision(image_path, custom_prompt=prompt)
        except TypeError:
            # Backward compatibility for clients that still expose analyze_slide_with_vision(image_path)
            response = self.llm_client.analyze_slide_with_vision(image_path)
        except Exception as exc:
            logger.error("Vision call failed on %s: %s", image_path, exc)
            return None

        payload = self._parse_response(response)
        if not payload:
            return None

        chunk_id = f"vision_{uuid.uuid4()}"
        chunk_text = self._compose_chunk_text(payload)
        metrics = self._build_metrics(payload)

        metadata = {
            **base_metadata,
            "chunk_type": "vision_slide",
            "slide_type": payload.get("slide_type"),
            "quarter": payload.get("quarter"),
            "year": payload.get("year"),
            "metrics_structured": [asdict(metric) for metric in metrics],
            "insights": payload.get("insights", []),
            "summary": payload.get("summary"),
            "raw_payload": payload,
        }

        return VisionChunk(chunk_id=chunk_id, chunk_text=chunk_text, metadata=metadata, metrics=metrics)

    def process_text(self, text: str, base_metadata: Dict[str, Any]) -> Optional[VisionChunk]:
        """Fallback path when vision fails: analyse slide text via LLM and return structured output."""
        cleaned_text = text.strip()
        if not cleaned_text:
            return None

        prompt = _TEXT_PROMPT_TEMPLATE.replace("{text}", cleaned_text)
        try:
            response = self.llm_client.simple_completion(prompt, max_tokens=800)
        except Exception as exc:
            logger.error("Text fallback LLM call failed: %s", exc)
            return None

        payload = self._parse_response(response)
        if not payload:
            return None

        metrics = self._build_metrics(payload)
        chunk_id = f"vision_text_{uuid.uuid4()}"
        chunk_text = self._compose_chunk_text(payload)

        metadata = {
            **base_metadata,
            "chunk_type": "slide_text_llm",
            "processing_method": "llm_text",
            "metrics_structured": [asdict(metric) for metric in metrics],
            "insights": payload.get("insights", []),
            "summary": payload.get("summary"),
            "raw_payload": payload,
        }

        return VisionChunk(chunk_id=chunk_id, chunk_text=chunk_text, metadata=metadata, metrics=metrics)

    def _parse_response(self, response: Dict[str, Any] | str | None) -> Optional[Dict[str, Any]]:
        """Try to extract JSON payload from the vision response."""
        if not response:
            return None

        if isinstance(response, dict):
            for key in ("json", "payload"):
                candidate = response.get(key)
                parsed = self._decode_candidate(candidate)
                if parsed:
                    return parsed
            parsed = self._decode_candidate(response.get("text") or response.get("response"))
            if parsed:
                return parsed
            if "metrics" in response or "insights" in response:
                return response
            raw_text = (response.get("text") or response.get("response") or "").strip()
            if raw_text:
                logger.warning("Vision response missing valid JSON payload. Raw text: %s", raw_text[:240])
            return None

        return self._decode_candidate(response)

    def _decode_candidate(self, candidate: Any) -> Optional[Dict[str, Any]]:
        if not candidate:
            return None
        if isinstance(candidate, dict):
            return candidate
        if not isinstance(candidate, str):
            return None

        text = candidate.strip()
        if not text:
            return None

        # Strip markdown fences if present.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        # Direct JSON
        try:
            decoded = json.loads(text)
            return decoded if isinstance(decoded, dict) else None
        except json.JSONDecodeError:
            pass

        # JSON object embedded in text
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                decoded = json.loads(text[start : end + 1])
                return decoded if isinstance(decoded, dict) else None
            except json.JSONDecodeError:
                return None
        return None

    def _compose_chunk_text(self, payload: Dict[str, Any]) -> str:
        insights = payload.get("insights") or []
        metrics = payload.get("metrics") or {}
        summary = payload.get("summary")

        lines: List[str] = []
        if summary:
            lines.append(f"Summary: {summary}")

        if insights:
            lines.append("Insights:")
            lines.extend([f"- {item}" for item in insights if str(item).strip()])

        if metrics:
            lines.append("Metrics:")
            if isinstance(metrics, dict):
                for key, value in metrics.items():
                    lines.append(f"- {key}: {value}")
            elif isinstance(metrics, list):
                for item in metrics:
                    lines.append(f"- {item}")

        if not lines:
            lines.append("Slide processed with no structured output.")

        return "\n".join(lines)

    def _build_metrics(self, payload: Dict[str, Any]) -> List[VisionMetrics]:
        metrics_payload = payload.get("metrics") or {}
        results: List[VisionMetrics] = []
        period = payload.get("period")

        if isinstance(metrics_payload, list):
            iterable = []
            for item in metrics_payload:
                if not isinstance(item, dict):
                    continue
                metric_name = item.get("metric") or item.get("name")
                if metric_name:
                    iterable.append((str(metric_name), item))
        elif isinstance(metrics_payload, dict):
            iterable = list(metrics_payload.items())
        else:
            iterable = []

        for key, value in iterable:
            metric_name = str(key).strip()
            if not metric_name:
                continue
            value_entry = value if isinstance(value, dict) else {"value": value}

            parsed_value = value_entry.get("value")
            if isinstance(parsed_value, str):
                parsed_value = parsed_value.strip().replace(",", "")
                try:
                    parsed_value = float(parsed_value)
                except ValueError:
                    parsed_value = None

            results.append(
                VisionMetrics(
                    metric=metric_name,
                    value=parsed_value if isinstance(parsed_value, (int, float)) else None,
                    unit=value_entry.get("unit"),
                    currency=value_entry.get("currency"),
                    period=value_entry.get("period") or period,
                    raw_text=value_entry.get("raw_text") or value_entry.get("raw"),
                )
            )

        return results


_TEXT_PROMPT_TEMPLATE = """
You are a meticulous financial analyst. Analyse the following slide text extracted from a Tesla report.
Return strict JSON with the following schema:
{
  "summary": "short summary",
  "insights": ["short bullet", ...],
  "metrics": {
      "metric_name": {
          "value": number or null,
          "unit": "USD" | "USD_M" | "USD_B" | "percent" | null,
          "currency": "USD" | null,
          "period": "YYYY" or "YYYY-Q#" or null,
          "raw_text": "original snippet"
      }, ...
  }
}
Only output JSON. Slide text:\n\n{text}
"""

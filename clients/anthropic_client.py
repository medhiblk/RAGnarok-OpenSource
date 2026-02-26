from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import requests

from Config_And_Entry.llm_interface import LLMInterface


class AnthropicClient(LLMInterface):
    """Anthropic Claude API client implementing the shared LLM interface."""

    def __init__(self, config: Any):
        self.config = config
        self.api_key = getattr(config, "anthropic_api_key", "")
        self.base_url = getattr(config, "anthropic_base_url", "https://api.anthropic.com/v1").rstrip("/")
        self.model_text = getattr(config, "anthropic_model_text", "claude-3-5-sonnet-latest")
        self.model_fast = getattr(config, "anthropic_model_fast", "claude-3-5-haiku-latest")
        self.timeout = int(getattr(config, "llm_http_timeout", 60))
        self.logger = logging.getLogger("tesla_rag.llm.anthropic")

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._messages_completion(
            prompt=prompt,
            model=self.model_text,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

    def simple_completion(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        model = self.model_fast if len(prompt) < 1200 else self.model_text
        return self._messages_completion(
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

    def answer_with_context(self, query: str, context: List[str]) -> Dict[str, Any]:
        if not context:
            return {"text": "", "error": "No context provided."}
        prompt = self._format_prompt(query, context)
        return self.generate(prompt=prompt, system_prompt=self.config.get_system_prompts().get("query_response"))

    def complete_financial_analysis(self, text: str) -> Dict[str, Any]:
        return self.generate(
            prompt=f"Analyze this Tesla financial passage:\n\n{text}",
            system_prompt=self.config.get_system_prompts().get("financial_analysis"),
            max_tokens=1200,
        )

    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        result = self.generate(
            prompt=f"Extract structured financial data from this text:\n\n{text}",
            system_prompt=self.config.get_system_prompts().get("data_extraction"),
            max_tokens=1200,
        )
        parsed = self._safe_parse_json(result.get("text", ""))
        result["parsed_data"] = parsed
        if parsed is None:
            result["parse_error"] = "No valid JSON found in response."
        return result

    def rerank(self, query: str, documents: List[str]) -> List[Dict[str, Any]]:
        if not documents:
            return []

        docs_blob = "\n\n".join([f"Document {idx}:\n{doc}" for idx, doc in enumerate(documents)])
        prompt = (
            f"Query: {query}\n\n{docs_blob}\n\n"
            "Return ONLY JSON like [{\"index\":0,\"score\":0.91}] sorted by relevance."
        )
        response = self.simple_completion(prompt=prompt, temperature=0.0, max_tokens=600)
        parsed = self._safe_parse_json(response.get("text", ""))
        if not isinstance(parsed, list):
            return [{"text": doc, "score": 0.0} for doc in documents]

        ranked: List[Dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            score = item.get("score", 0.0)
            if isinstance(index, int) and 0 <= index < len(documents):
                try:
                    score_value = float(score)
                except Exception:
                    score_value = 0.0
                ranked.append({"text": documents[index], "score": max(0.0, min(score_value, 1.0))})
        return sorted(ranked, key=lambda row: row["score"], reverse=True)

    def analyze_slide_with_vision(self, image_path: str) -> Dict[str, Any]:
        return {"error": "Vision not enabled for AnthropicClient.", "slide_path": image_path}

    def vision_extract_text(self, image: str, prompt: Optional[str] = None) -> Dict[str, Any]:
        return {"error": "Vision not enabled for AnthropicClient.", "slide_path": image}

    def _messages_completion(
        self,
        prompt: str,
        model: str,
        temperature: Optional[float],
        max_tokens: Optional[int],
        system_prompt: Optional[str],
    ) -> Dict[str, Any]:
        if not self.api_key:
            return {"text": "", "error": "Missing ANTHROPIC_API_KEY"}

        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens if max_tokens is not None else self.config.default_max_tokens,
            "temperature": temperature if temperature is not None else self.config.default_temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = str(system_prompt)

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        try:
            response = requests.post(
                f"{self.base_url}/messages",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            body = response.json()
            text = self._extract_text_from_response(body)
            return {"text": text, "model": model}
        except Exception as exc:
            self.logger.error("Anthropic completion failed: %s", exc)
            return {"text": "", "error": str(exc), "model": model}

    @staticmethod
    def _extract_text_from_response(body: Dict[str, Any]) -> str:
        chunks = body.get("content") or []
        if not isinstance(chunks, list):
            return ""
        texts: List[str] = []
        for item in chunks:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                texts.append(str(item.get("text", "")))
        return "".join(texts).strip()

    @staticmethod
    def _format_prompt(query: str, context: List[str]) -> str:
        formatted_context = "\n\n---\n\n".join([f"Context {i + 1}:\n{ctx}" for i, ctx in enumerate(context)])
        return f"Question: {query}\n\nContext:\n{formatted_context}"

    @staticmethod
    def _safe_parse_json(text: str) -> Optional[Any]:
        if not text:
            return None
        raw = text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        array_match = re.search(r"\[\s*{.*}\s*\]", raw, re.DOTALL)
        if array_match:
            try:
                return json.loads(array_match.group(0))
            except json.JSONDecodeError:
                pass

        object_match = re.search(r"{(?:[^{}]|{[^{}]*})*}", raw, re.DOTALL)
        if object_match:
            try:
                return json.loads(object_match.group(0))
            except json.JSONDecodeError:
                return None
        return None

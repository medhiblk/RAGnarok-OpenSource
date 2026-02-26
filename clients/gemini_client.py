from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Dict, List, Optional

import requests

from Config_And_Entry.llm_interface import LLMInterface


class GeminiClient(LLMInterface):
    """Google Gemini API client implementing the shared LLM interface."""

    def __init__(self, config: Any):
        self.config = config
        self.api_key = getattr(config, "gemini_api_key", "")
        self.base_url = getattr(
            config,
            "gemini_base_url",
            "https://generativelanguage.googleapis.com/v1beta",
        ).rstrip("/")
        self.model_text = getattr(config, "gemini_model_text", "gemini-1.5-flash")
        self.model_fast = getattr(config, "gemini_model_fast", self.model_text)
        self.model_vision = getattr(config, "gemini_model_vision", self.model_text)
        self.timeout = int(getattr(config, "llm_http_timeout", 60))
        self.logger = logging.getLogger("tesla_rag.llm.gemini")

    def _safe_error_message(self, exc: Exception) -> str:
        message = str(exc)
        if self.api_key:
            message = message.replace(self.api_key, "***")
        return message

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._text_completion(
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
        return self._text_completion(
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
                    score_f = float(score)
                except Exception:
                    score_f = 0.0
                ranked.append({"text": documents[index], "score": max(0.0, min(score_f, 1.0))})
        return sorted(ranked, key=lambda row: row["score"], reverse=True)

    def analyze_slide_with_vision(self, image_path: str) -> Dict[str, Any]:
        prompt = (
            "Extract slide insights and key financial metrics as JSON:\n"
            "{\"summary\":str,\"insights\":[...],\"metrics\":{...}}"
        )
        return self._vision_completion(image_path=image_path, prompt=prompt)

    def vision_extract_text(self, image: str, prompt: Optional[str] = None) -> Dict[str, Any]:
        final_prompt = prompt or (
            "Extract slide insights and key financial metrics as JSON:\n"
            "{\"summary\":str,\"insights\":[...],\"metrics\":{...}}"
        )
        return self._vision_completion(image_path=image, prompt=final_prompt)

    def _text_completion(
        self,
        prompt: str,
        model: str,
        temperature: Optional[float],
        max_tokens: Optional[int],
        system_prompt: Optional[str],
    ) -> Dict[str, Any]:
        if not self.api_key:
            return {"text": "", "error": "Missing GEMINI_API_KEY"}

        url = f"{self.base_url}/models/{model}:generateContent"
        parts = [{"text": prompt}]
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature if temperature is not None else self.config.default_temperature,
                "maxOutputTokens": max_tokens if max_tokens is not None else self.config.default_max_tokens,
            },
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": str(system_prompt)}]}

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
            text = self._extract_text_from_gemini(body)
            return {"text": text, "model": model}
        except Exception as exc:
            safe_error = self._safe_error_message(exc)
            self.logger.error("Gemini completion failed: %s", safe_error)
            return {"text": "", "error": safe_error, "model": model}

    def _vision_completion(self, image_path: str, prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            return {"error": "Missing GEMINI_API_KEY", "slide_path": image_path}
        try:
            with open(image_path, "rb") as img_handle:
                image_data = base64.b64encode(img_handle.read()).decode("utf-8")
        except Exception as exc:
            return {"error": str(exc), "slide_path": image_path}

        model = self.model_vision
        url = f"{self.base_url}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": image_data}},
                    ],
                }
            ]
        }
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
            text = self._extract_text_from_gemini(body)
            parsed = self._safe_parse_json(text)
            if isinstance(parsed, dict):
                return parsed
            return {"error": "No valid JSON object found in vision response.", "raw_output": text}
        except Exception as exc:
            safe_error = self._safe_error_message(exc)
            self.logger.error("Gemini vision failed: %s", safe_error)
            return {"error": safe_error, "slide_path": image_path}

    def _extract_text_from_gemini(self, payload: Dict[str, Any]) -> str:
        candidates = payload.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        text_fragments = [part.get("text", "") for part in parts if isinstance(part, dict)]
        return "\n".join([frag for frag in text_fragments if frag]).strip()

    def _format_prompt(self, query: str, context: List[str]) -> str:
        formatted_context = "\n\n---\n\n".join([f"Context {i + 1}:\n{ctx}" for i, ctx in enumerate(context)])
        return f"Question: {query}\n\nContext:\n{formatted_context}"

    def _safe_parse_json(self, text: str) -> Optional[Any]:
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

        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        match = re.search(r"{(?:[^{}]|{[^{}]*})*}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None

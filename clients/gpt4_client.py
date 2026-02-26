# clients/gpt4_client.py

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Dict, List, Optional

import openai
from openai.types.chat import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
)

from Config_And_Entry.llm_interface import LLMInterface


class GPT4TurboClient(LLMInterface):
    """
    OpenAI client for text + vision with cost-aware routing.

    - `model_fast` is used for lightweight tasks (classification / rerank).
    - `model_text` is used for main answer generation.
    - `model_vision` is used for slide analysis.
    """

    def __init__(
        self,
        api_key: str,
        model_text: str = "gpt-5-mini",
        model_fast: str = "gpt-5-nano",
        model_vision: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        timeout: int = 60,
    ):
        self.api_key = api_key
        self.model_text = model_text
        self.model_fast = model_fast
        self.model_vision = model_vision
        self.timeout = int(timeout)
        self.logger = logging.getLogger("tesla_rag.llm.openai")
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
        )  # type: ignore[attr-defined]

    @classmethod
    def from_config(cls, config: Any) -> "GPT4TurboClient":
        return cls(
            api_key=config.openai_api_key,
            model_text=getattr(config, "model_text", "gpt-5-mini"),
            model_fast=getattr(config, "model_fast", "gpt-5-nano"),
            model_vision=getattr(config, "model_vision", "gpt-4o-mini"),
            base_url=getattr(config, "openai_base_url", None),
            timeout=int(getattr(config, "llm_http_timeout", 60)),
        )

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = 0.3,
        max_tokens: Optional[int] = 1024,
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
        temperature: Optional[float] = 0.3,
        max_tokens: Optional[int] = 1024,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Route short/simple prompts to cheaper model.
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
        system_prompt = (
            "You are a financial analyst assistant specializing in Tesla's financial data.\n"
            "Answer the user's question based ONLY on the provided context.\n"
            "Cite metrics and be precise. If context is insufficient, say so."
        )
        prompt = self._format_prompt(query=query, context=context)
        return self.generate(prompt=prompt, system_prompt=system_prompt)

    def complete_financial_analysis(self, text: str) -> Dict[str, Any]:
        system_prompt = (
            "You are a financial analyst specializing in Tesla reports.\n"
            "Analyze the passage and return:\n1) SUMMARY\n2) KEY METRICS\n3) OBSERVATIONS"
        )
        return self.generate(
            prompt=f"Text to analyze:\n\n{text}",
            system_prompt=system_prompt,
            max_tokens=1200,
        )

    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        system_prompt = (
            "Extract financial facts from the text as strict JSON.\n"
            "Output either an object or an array. No markdown."
        )
        result = self.generate(
            prompt=f"Extract financial data:\n\n{text}",
            system_prompt=system_prompt,
            max_tokens=1200,
        )
        raw = result.get("text", "")
        json_str = self._extract_json_from_text(raw)
        if not json_str:
            result["parsed_data"] = None
            result["parse_error"] = "No JSON structure detected."
            return result
        try:
            result["parsed_data"] = json.loads(json_str)
        except json.JSONDecodeError as exc:
            result["parsed_data"] = None
            result["parse_error"] = f"JSON parsing failed: {exc}"
            result["raw_response"] = raw
        return result

    def rerank(self, query: str, documents: List[str]) -> List[Dict[str, Any]]:
        if not documents:
            return []
        system_prompt = (
            "You are ranking document excerpts by relevance to a financial query.\n"
            "Respond ONLY JSON: [{\"index\": int, \"score\": float}]"
        )
        formatted_docs = "\n\n".join([f"Document {i}:\n{doc.strip()}" for i, doc in enumerate(documents)])
        prompt = f"Query: {query}\n\n{formatted_docs}\n\nReturn ranking JSON."

        response = self._text_completion(
            prompt=prompt,
            model=self.model_fast,
            temperature=0.0,
            max_tokens=600,
            system_prompt=system_prompt,
        )
        raw = response.get("text", "")
        ranking_json = self._extract_json_from_text(raw)
        if not ranking_json:
            return [{"text": doc, "score": 0.0} for doc in documents]
        try:
            ranking = json.loads(ranking_json)
        except json.JSONDecodeError:
            return [{"text": doc, "score": 0.0} for doc in documents]

        results = []
        for item in ranking:
            index = item.get("index")
            score = item.get("score", 0.0)
            if isinstance(index, int) and 0 <= index < len(documents):
                score = max(0.0, min(float(score), 1.0))
                results.append({"text": documents[index], "score": score})
        return sorted(results, key=lambda x: x["score"], reverse=True)

    def analyze_slide_with_vision(
        self,
        image_path: str,
        custom_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            prompt = custom_prompt
            if not prompt:
                with open("prompts/vision_prompt_post2019_slide.txt", "r", encoding="utf-8") as handle:
                    prompt = handle.read()
            return self._vision_json_completion(image_path=image_path, prompt=prompt)
        except FileNotFoundError:
            return {"error": "Prompt file not found.", "slide_path": image_path}
        except Exception as exc:
            self.logger.error("[analyze_slide_with_vision] failed: %s", exc)
            return {"error": str(exc), "slide_path": image_path}

    def vision_extract_text(self, image: str, prompt: Optional[str] = None) -> Dict[str, Any]:
        return self.analyze_slide_with_vision(image_path=image, custom_prompt=prompt)

    def get_token_usage(self, response: Any) -> Dict[str, int]:
        try:
            usage = getattr(response, "usage", None)
            if usage:
                return {
                    "prompt": int(getattr(usage, "prompt_tokens", 0)),
                    "completion": int(getattr(usage, "completion_tokens", 0)),
                    "total": int(getattr(usage, "total_tokens", 0)),
                }
        except Exception:
            pass
        return {"prompt": 0, "completion": 0, "total": 0}

    def _text_completion(
        self,
        prompt: str,
        model: str,
        temperature: Optional[float],
        max_tokens: Optional[int],
        system_prompt: Optional[str],
    ) -> Dict[str, Any]:
        try:
            messages: List[Dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": str(system_prompt)})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature if temperature is not None else 0.3,
                max_tokens=max_tokens if max_tokens is not None else 1024,
                timeout=self.timeout,
            )
            text = response.choices[0].message.content or ""
            return {"text": text, "model": model}
        except Exception as exc:
            self.logger.error("[text_completion] %s failed: %s", model, exc)
            return {"text": f"ERROR: {exc}", "model": model}

    def _vision_json_completion(self, image_path: str, prompt: str) -> Dict[str, Any]:
        with open(image_path, "rb") as img_file:
            base64_img = base64.b64encode(img_file.read()).decode()

        content_parts: List[ChatCompletionContentPartTextParam | ChatCompletionContentPartImageParam] = [
            ChatCompletionContentPartTextParam(type="text", text=prompt),
            ChatCompletionContentPartImageParam(
                type="image_url",
                image_url={"url": f"data:image/png;base64,{base64_img}"},
            ),
        ]

        messages: List[ChatCompletionMessageParam] = [{"role": "user", "content": content_parts}]
        response = self.client.chat.completions.create(
            model=self.model_vision,
            messages=messages,
            max_tokens=1500,
            timeout=self.timeout,
        )
        raw_output = response.choices[0].message.content or ""
        json_str = self._extract_json_from_text(raw_output)
        if json_str:
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {
            "error": "No valid JSON object found in vision response.",
            "raw_output": raw_output,
            "slide_path": image_path,
        }

    def _format_prompt(self, query: str, context: List[str]) -> str:
        formatted_context = "\n\n---\n\n".join([f"Context {i + 1}:\n{item}" for i, item in enumerate(context)])
        return f"Question: {query}\n\nContext:\n{formatted_context}"

    def _extract_json_from_text(self, text: str) -> Optional[str]:
        if not text:
            return None
        clean = text.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*", "", clean)
            clean = re.sub(r"\s*```$", "", clean)

        # Prefer arrays if present, else object.
        array_match = re.search(r"\[\s*{.*?}\s*\]", clean, re.DOTALL)
        if array_match:
            return array_match.group(0)

        object_match = re.search(r"{(?:[^{}]|{[^{}]*})*}", clean, re.DOTALL)
        if object_match:
            return object_match.group(0)
        return None
